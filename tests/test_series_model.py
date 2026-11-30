"""The series model: locked mode that reads the series as a whole.

Four additions to locked mode (``model/series_model.py``): each voxel
followed through time, the channels denoised together, mixed voxels read at
boundaries, and the boundaries of a new class re-priced. The tests pin each
piece on its own and then the run as the application makes it.
"""

import numpy as np
import pytest

from model import ClassLibrary, MaterialClass, run_health_check
from model.health_check import Status
from model.likelihood import match_table
from model.histogram_cache import build_histogram_cache
from model.registration import displacement_between, series_displacement
from model.series_model import (
    IMPOSSIBLE,
    EvidenceVolumes,
    SeriesModelSettings,
    SeriesSegmenter,
    fill_unlabelled,
    mixture_scores,
    noise_level,
    presence,
    reprice_new_classes,
    run_series_model,
    score_volume,
    temporal_marginals,
    temporal_pass,
    touching_pairs,
    transition_matrix,
    unclassified_score,
    voxel_scores,
)
from model.spatial_prior import ROIDerivedMRF
from validation import methods
from validation.phantom import NOISE, PhantomDataset, make_phantom
from validation.scoring import score_series, summarise

skimage = pytest.importorskip("skimage")

CONTROLS = ("Air", "Aluminium")


def _library():
    return ClassLibrary([
        MaterialClass("Casing", mu=(0.0, 10.0), sigma=np.eye(2), inert=True,
                      weight=0.5, defined_at=0),
        MaterialClass("Anode", mu=(10.0, 0.0), sigma=np.eye(2), weight=0.4,
                      defined_at=0),
        MaterialClass("Product", mu=(5.0, 5.0), sigma=np.eye(2), weight=0.1,
                      defined_at=3),
    ])


# ── 1: time ──────────────────────────────────────────────────────────────────

def test_the_transition_keeps_controls_and_never_leaves_a_formed_class():
    names = ["Casing", "Anode", "Product"]
    matrix = np.exp(transition_matrix(names, ["Casing"], ["Product"], 0.05))
    np.testing.assert_allclose(matrix.sum(axis=1), 1.0)
    assert matrix[0, 0] == 1.0                    # a control never changes
    assert matrix[2, 2] == 1.0                    # a formed class is not left
    assert matrix[1, 1] == pytest.approx(0.95)
    assert matrix[1, 0] == 0.0                    # nothing turns into a control
    assert matrix[1, 2] == pytest.approx(0.025)   # Anode → Product or Unclassified
    assert matrix[3, 0] == 0.0 and matrix[3, 3] == pytest.approx(0.95)


def test_one_bad_timepoint_does_not_move_a_control_material():
    names = ["Casing", "Anode", "Product"]
    log_transition = transition_matrix(names, ["Casing"], ["Product"], 0.05)
    # One voxel, five timepoints: Casing every time except a noisy third one
    scores = np.full((5, 1, 4), -8.0, dtype=np.float32)
    scores[:, 0, 0] = -1.0
    scores[2, 0] = [-6.0, -1.0, -8.0, -8.0]       # looks like Anode at t = 2
    alone = np.argmax(scores, axis=-1).ravel()
    together = np.argmax(temporal_marginals(scores.copy(), log_transition),
                         axis=-1).ravel()
    assert list(alone) == [0, 0, 1, 0, 0]
    assert list(together) == [0, 0, 0, 0, 0]


def test_a_formed_class_is_absent_at_the_reference_and_stays_once_entered():
    names = ["Casing", "Anode", "Product"]
    log_transition = transition_matrix(names, ["Casing"], ["Product"], 0.05)
    # Anode, then Product, then a timepoint that looks like Anode again
    scores = np.full((4, 1, 4), -9.0, dtype=np.float32)
    scores[0, 0, [1, 2]] = [-2.0, -1.0]           # Product-like at t = 0 too
    scores[1, 0, [1, 2]] = [-4.0, -1.0]
    scores[2, 0, [1, 2]] = [-1.0, -3.0]
    scores[3, 0, [1, 2]] = [-6.0, -1.0]
    alone = np.argmax(scores, axis=-1).ravel()
    result = temporal_marginals(scores.copy(), log_transition, absent=[(0, 2)])
    together = np.argmax(result, axis=-1).ravel()
    assert list(alone) == [2, 2, 1, 2]
    assert together[0] == 1                       # cannot be Product at t = 0
    assert list(together[1:]) == [2, 2, 2]        # entered, and not left
    np.testing.assert_allclose(np.exp(result).sum(axis=-1), 1.0, rtol=1e-5)


def test_the_pass_through_time_does_not_depend_on_the_block_size():
    rng = np.random.default_rng(0)
    names = ["Casing", "Anode", "Product"]
    log_transition = transition_matrix(names, ["Casing"], ["Product"], 0.05)
    scores = rng.normal(-5, 2, size=(4, 6, 5, 5, 4)).astype(np.float32)
    whole = temporal_marginals(scores.copy(), log_transition, absent=[(0, 2)])
    pieces = [scores[t].copy() for t in range(4)]
    temporal_pass(pieces, log_transition, absent=[(0, 2)], block_bytes=1)
    np.testing.assert_allclose(np.stack(pieces), whole, rtol=1e-5, atol=1e-5)


# ── 2: neighbourhood ─────────────────────────────────────────────────────────

def test_the_noise_level_is_read_despite_edges():
    rng = np.random.default_rng(1)
    volume = np.zeros((8, 40, 40), dtype=np.float32)
    volume[:, :, 20:] = 500.0                     # a sharp edge
    volume += rng.normal(0, 7.0, volume.shape)
    assert noise_level(volume) == pytest.approx(7.0, rel=0.1)


def test_denoising_narrows_the_classes_and_keeps_the_edge():
    phantom = make_phantom(noise=(NOISE[0] * 2.5, NOISE[1] * 2.5))
    volumes = EvidenceVolumes(PhantomDataset(phantom), SeriesModelSettings())
    smooth_n, smooth_x = volumes.at(0)
    inside = phantom.roi_masks(0)["Electrolyte"]
    assert smooth_n[inside].std() < 0.6 * phantom.neutron[0][inside].std()
    assert smooth_x[inside].std() < 0.6 * phantom.xray[0][inside].std()
    # The class centre does not move
    assert smooth_n[inside].mean() == pytest.approx(
        phantom.neutron[0][inside].mean(), rel=0.01)
    # The same arrays come back the second time (denoised once)
    assert volumes.at(0)[0] is smooth_n
    volumes.close()


def test_voxels_that_are_not_numbers_stay_out_of_the_denoising():
    from model.series_model import denoise_pair

    phantom = make_phantom()
    neutron = phantom.neutron[0].copy()
    neutron[0, :5, :5] = np.nan
    smooth_n, smooth_x = denoise_pair(neutron, phantom.xray[0])
    assert np.isnan(smooth_n[0, :5, :5]).all()
    assert np.isfinite(smooth_n[1:]).all() and np.isfinite(smooth_x).all()


def test_slab_denoising_is_close_to_whole_volume_denoising():
    from model.series_model import denoise_pair

    phantom = make_phantom(shape=(40, 32, 32))
    whole = denoise_pair(phantom.neutron[0], phantom.xray[0])
    slabs = denoise_pair(phantom.neutron[0], phantom.xray[0],
                         slab_voxels=12 * 32 * 32, halo=4)
    scale = noise_level(phantom.neutron[0])
    assert np.abs(whole[0] - slabs[0]).max() < 0.5 * scale
    assert np.abs(whole[0] - slabs[0]).mean() < 0.02 * scale


# ── per-voxel scores ─────────────────────────────────────────────────────────

def test_voxel_scores_are_the_bin_scores_at_the_voxel_values():
    """One voxel per bin: the per-voxel score is the match table's score."""
    library = _library()
    neutron = np.array([[[0.0, 9.5, 5.2]]], dtype=np.float32)
    xray = np.array([[[10.2, 0.3, 4.9]]], dtype=np.float32)
    edges = np.linspace(-20.0, 20.0, 4001)
    cache = build_histogram_cache(neutron, xray, edges, edges,
                                  store_bin_index=True)
    table = match_table(library, cache)
    rows = cache.row_index_volume()
    per_voxel = voxel_scores(neutron, xray, library)
    np.testing.assert_allclose(per_voxel[0, 0], table.scores[rows[0, 0]],
                               rtol=1e-5, atol=1e-5)
    assert unclassified_score(edges, edges) == pytest.approx(
        table.unclassified_score)


def test_scores_do_not_depend_on_the_chunking_and_blank_out_bad_voxels():
    rng = np.random.default_rng(2)
    library = _library()
    neutron = rng.normal(5, 4, size=(9, 12, 12)).astype(np.float32)
    xray = rng.normal(5, 4, size=(9, 12, 12)).astype(np.float32)
    neutron[4, 3, 3] = np.nan
    valid = np.ones(neutron.shape, dtype=bool)
    valid[0, 0, 0] = False
    pairs = [(0, 2), (2, 0), (1, 2), (2, 1)]
    whole = np.empty(neutron.shape + (4,), dtype=np.float32)
    pieces = np.empty_like(whole)
    score_volume(neutron, xray, library, -20.0, whole, pairs=pairs, valid=valid)
    score_volume(neutron, xray, library, -20.0, pieces, pairs=pairs,
                 valid=valid, chunk_voxels=2 * 12 * 12)
    np.testing.assert_array_equal(whole, pieces)
    assert (whole[4, 3, 3] == 0).all() and (whole[0, 0, 0] == 0).all()
    assert (whole[1, 1, 1, 3] == -20.0)


# ── 3: mixed voxels at boundaries ────────────────────────────────────────────

def _two_class_scene():
    """Casing | Anode side by side, with one column of half-and-half voxels."""
    library = ClassLibrary([
        MaterialClass("Casing", mu=(0.0, 10.0), sigma=0.04 * np.eye(2),
                      weight=0.5),
        MaterialClass("Anode", mu=(10.0, 0.0), sigma=0.04 * np.eye(2),
                      weight=0.5),
    ])
    neutron = np.zeros((3, 9, 9), dtype=np.float32)
    xray = np.full((3, 9, 9), 10.0, dtype=np.float32)
    neutron[:, :, 5:], xray[:, :, 5:] = 10.0, 0.0
    neutron[:, :, 4], xray[:, :, 4] = 6.0, 4.0            # 60 % Anode
    return library, neutron, xray


def test_a_mixed_boundary_voxel_goes_to_the_larger_share():
    library, neutron, xray = _two_class_scene()
    floor = -20.0
    plain = voxel_scores(neutron, xray, library)
    assert plain[1, 4, 4].max() < floor               # unexplained on its own
    near = presence(plain, floor)
    mixed = mixture_scores(neutron, xray, library, plain, [(0, 1), (1, 0)],
                           2.0, near)
    assert mixed[1, 4, 4].max() > floor
    assert np.argmax(mixed[1, 4, 4]) == 1             # Anode holds more of it
    # Pure voxels keep their plain scores
    np.testing.assert_array_equal(mixed[1, 4, 0], plain[1, 4, 0])


def test_no_mixture_is_read_away_from_the_boundary():
    """An odd voxel deep inside one material is not explained by a mixture
    with a material that is nowhere near."""
    library, neutron, xray = _two_class_scene()
    neutron[1, 4, 0], xray[1, 4, 0] = 6.0, 4.0        # inside the Casing side
    plain = voxel_scores(neutron, xray, library)
    near = presence(plain, -20.0)
    mixed = mixture_scores(neutron, xray, library, plain, [(0, 1), (1, 0)],
                           2.0, near)
    np.testing.assert_array_equal(mixed[1, 4, 0], plain[1, 4, 0])


def test_only_classes_that_touch_are_mixed():
    cost = np.array([[0.0, 2.0, 5.0], [2.0, 0.0, 5.0], [5.0, 5.0, 0.0]])
    assert touching_pairs(cost, 3, 5.0) == [(0, 1), (1, 0)]
    assert len(touching_pairs(None, 3, 5.0)) == 6


# ── 4: boundaries of a new class, and the seams ──────────────────────────────

def test_a_new_class_is_priced_like_the_boundaries_that_exist():
    cost = np.array([
        [0.0, 1.0, 3.0, 5.0],
        [1.0, 0.0, 5.0, 5.0],     # 1–2 never touch: at the cap
        [3.0, 5.0, 0.0, 5.0],
        [5.0, 5.0, 5.0, 0.0],     # class 3 formed later: all at the cap
    ])
    priced = reprice_new_classes(cost, [3], max_cost=5.0)
    assert priced[3, 3] == 0.0
    np.testing.assert_allclose(priced[3, :3], 2.0)    # median of 1 and 3
    np.testing.assert_allclose(priced[:3, 3], 2.0)
    np.testing.assert_array_equal(priced[:3, :3], cost[:3, :3])
    np.testing.assert_array_equal(reprice_new_classes(cost, [], 5.0), cost)


def test_a_seam_of_unlabelled_voxels_is_filled_from_its_neighbours():
    labels = np.zeros((1, 1, 7), dtype=np.int32)
    known = np.zeros((1, 1, 7), dtype=bool)
    labels[0, 0, :3], known[0, 0, :3] = 1, True
    labels[0, 0, 4:], known[0, 0, 4:] = 2, True       # index 3 is the seam
    filled = fill_unlabelled(labels, known)
    assert filled[0, 0, 3] in (1, 2)
    assert list(filled[0, 0, :3]) == [1, 1, 1]
    # Without the fill, 1 and 2 would both touch class 0 and never each other
    prior = ROIDerivedMRF()
    assert prior.adjacency_counts(labels, 3)[1, 2] == 0
    assert prior.adjacency_counts(filled, 3)[1, 2] > 0


# ── the run ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def noisy():
    return make_phantom(seed=1, noise=(NOISE[0] * 2.5, NOISE[1] * 2.5))


@pytest.fixture(scope="module")
def noisy_run(noisy):
    return methods.run_bits(noisy, return_details=True, series_model=True,
                            controls=CONTROLS)


def _present(phantom):
    """The regions of the materials that exist at the first timepoint."""
    return {name: mask for name, mask in phantom.roi_masks(0).items()
            if mask.any()}


def _mean(labels, phantom):
    return summarise(score_series(labels, phantom.labels, phantom.classes))


def test_the_series_model_helps_on_noisy_data(noisy, noisy_run):
    labels, details = noisy_run
    standard = methods.run_bits(noisy)
    assert _mean(labels, noisy)["mean"] > _mean(standard, noisy)["mean"] + 0.05
    # The guards and the smoothing search run on it as on any locked result
    assert details["segmenter"].check_guards(details["outcome"]) == []
    assert details["outcome"].smoothing_report["reason"]
    assert all(entry.budget_closes() for entry in details["outcome"].timepoints)


def test_no_product_before_the_product_exists(noisy, noisy_run):
    labels, details = noisy_run
    product = noisy.classes.index("Product") + 1
    assert not (noisy.labels[0] == product).any()
    assert not (labels[0] == product).any()
    standard = methods.run_bits(noisy)
    assert (standard[0] == product).any()             # what it replaces
    record = details["outcome"].series_model
    assert record["time_model"] is True
    assert [name for name, _t in record["new_classes"]] == ["Product"]


def test_each_addition_can_be_switched_off(noisy):
    plain = SeriesModelSettings(time=False, neighbourhood=False,
                                mixtures=False, reprice=False)
    labels, details = methods.run_bits(noisy, return_details=True,
                                       series_model=plain, controls=CONTROLS,
                                       smoothing=0.0)
    assert details["outcome"].series_model["time_model"] is False
    # Per-voxel scores alone are locked mode without the histogram bins:
    # nearly the same labels as the standard run at the same strength
    standard = methods.run_bits(noisy, smoothing=0.0, bins=256)
    assert np.mean(labels != standard) < 0.02


def test_scores_kept_on_disk_give_the_same_result(noisy, noisy_run):
    labels, _details = noisy_run
    on_disk = SeriesModelSettings(memory_budget_gb=0.0)
    again, details = methods.run_bits(noisy, return_details=True,
                                      series_model=on_disk, controls=CONTROLS)
    np.testing.assert_array_equal(labels, again)
    # ... and the temporary folder is gone afterwards
    assert not details["segmenter"].on_disk


def test_a_preview_reads_its_timepoint_alone(noisy):
    defs = methods.definitions(noisy)
    edges = methods.histogram_edges(noisy, 128)
    segmenter, outcome, _library_ = run_series_model(
        PhantomDataset(noisy), defs, 0, *edges, controls=CONTROLS,
        timepoints=[4], smoothing=0.5)
    assert [entry.timepoint for entry in outcome.timepoints] == [4]
    assert outcome.series_model["time_model"] is False
    assert "alignment" not in outcome.series_model


def test_a_cost_near_zero_is_not_mistaken_for_a_cycle():
    """With scores normalised over the series the total cost is small, and a
    rise worth a voxel or two is not the spatial pass cycling."""
    from model.series_model import _settled

    trace = [909.6, 895.0, 891.7, 891.5, 891.5, 892.3]     # measured
    assert _settled(trace, voxels=49152)
    assert not _settled(trace, voxels=1000)
    assert not _settled([900.0, 880.0, 960.0, 880.0, 960.0], voxels=49152)

    phantom = make_phantom(seed=1, noise=(NOISE[0] * 4, NOISE[1] * 4))
    _labels, details = methods.run_bits(phantom, return_details=True,
                                        series_model=True, controls=CONTROLS)
    assert details["segmenter"].check_guards(details["outcome"]) == []


def test_segmenting_before_preparing_is_refused(noisy):
    library = ClassLibrary.from_masks(noisy.neutron[0], noisy.xray[0],
                                      _present(noisy))
    segmenter = SeriesSegmenter(
        library, ROIDerivedMRF(), settings=SeriesModelSettings(
            neighbourhood=False))
    segmenter.set_grid(*methods.histogram_edges(noisy, 64))
    with pytest.raises(RuntimeError, match="prepare"):
        segmenter.segment_timepoint(noisy.neutron[2], noisy.xray[2],
                                    timepoint=2)


def test_the_storage_needed_is_known_beforehand(noisy):
    library = ClassLibrary.from_masks(noisy.neutron[0], noisy.xray[0],
                                      _present(noisy))
    segmenter = SeriesSegmenter(library, ROIDerivedMRF())
    voxels = noisy.neutron[0].size
    # 4 bytes per state (classes + Unclassified) and 8 for the denoised pair
    assert segmenter.estimate_bytes(noisy.neutron[0].shape, 6) == (
        voxels * (4 * (len(library) + 1) + 8) * 6)


# ── are the timepoints registered? ───────────────────────────────────────────

def test_the_displacement_between_timepoints_is_measured():
    from scipy import ndimage

    phantom = make_phantom(timepoints=1)
    moved = ndimage.shift(phantom.xray[0], (0, 0.6, -1.3), order=3,
                          mode="nearest")
    found = displacement_between(phantom.xray[0], moved)
    np.testing.assert_allclose(found[1:], [0.6, -1.3], atol=0.1)
    # The phantom is extruded along z: nothing to measure there, so 0
    assert found[0] == 0.0


def test_the_health_check_says_when_the_timepoints_do_not_line_up(noisy_run):
    _labels, details = noisy_run
    outcome = details["outcome"]
    aligned = run_health_check(outcome, control_materials=CONTROLS,
                               series_alignment=[(1, (0, 0.05, 0.02))])
    assert [f.status for f in aligned.findings
            if f.check == "timepoints aligned"] == [Status.PASS]
    moved = run_health_check(outcome, control_materials=CONTROLS,
                             series_alignment=[(1, (0, 0.05, 0.02)),
                                               (4, (0, 0.8, 0.3))])
    finding = [f for f in moved.findings if f.check == "timepoints aligned"][0]
    assert finding.status is Status.WARN
    assert "Timepoint 4" in finding.message
    # The assumption about the product is stated, not hidden
    assert any(f.check == "series model" and "Product" in f.message
               for f in aligned.findings)


def test_a_registered_series_passes_the_alignment_check(noisy):
    shifts = series_displacement(PhantomDataset(noisy), reference=0)
    assert [t for t, _s in shifts] == [1, 2, 3, 4, 5]
    assert max(np.hypot(s[1], s[2]) for _t, s in shifts) < 0.25
