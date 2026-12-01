"""GUI wiring for the model-based segmentation, drift and spatial metrics."""

import csv
import os

import numpy as np
import pytest

pytest.importorskip("PyQt5")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import (  # noqa: E402
    QApplication, QDialog, QFileDialog, QInputDialog, QMessageBox,
)


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _build_window(drift_per_step=0.0):
    from gui import BiTS4DMainWindow
    from data import Dataset4D
    from histograms import HistogramEngine4D

    rng = np.random.default_rng(0)
    timepoints, shape = 4, (4, 16, 16)
    neutron = np.zeros((timepoints,) + shape)
    xray = np.zeros((timepoints,) + shape)

    # Two materials; the second shrinks over time. *drift_per_step* moves
    # both of them together, which is an instrument effect rather than a
    # sample one — locked mode is explicitly not built to absorb it.
    for timepoint in range(timepoints):
        drift = drift_per_step * timepoint
        matrix = np.zeros(shape, dtype=bool)
        matrix[:, :, :10] = True
        blob = np.zeros(shape, dtype=bool)
        blob[:, :, 10:10 + max(6 - timepoint, 2)] = True
        matrix |= ~(matrix | blob)
        for mask, (mean_n, mean_x) in (
            (matrix, (500.0, 500.0)), (blob, (1100.0, 1100.0))
        ):
            count = int(mask.sum())
            neutron[timepoint][mask] = np.clip(
                rng.normal(mean_n + drift, 50, count), 20, 2180
            )
            xray[timepoint][mask] = np.clip(
                rng.normal(mean_x + drift, 50, count), 20, 2180
            )

    w = BiTS4DMainWindow()
    w.dataset = Dataset4D(neutron, xray)
    w.histogram_engine = HistogramEngine4D(bins=64, use_gpu=False)
    hist = w.histogram_engine.compute_global_histogram(neutron, xray)
    w.global_histogram = hist
    w.dual_histogram.set_global_histogram(hist)
    w._update_current_timepoint(0)
    return w


@pytest.fixture()
def window(qapp):
    """A stable instrument: only the sample changes."""
    return _build_window(drift_per_step=0.0)


@pytest.fixture()
def drifting_window(qapp):
    """An instrument that moves under the sample."""
    return _build_window(drift_per_step=60.0)


def _segment_two_classes(window, monkeypatch):
    """Draw and save two ROIs, then segment the current timepoint."""
    roi_manager = window.dual_histogram.get_roi_manager()
    monkeypatch.setattr(
        QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes)
    )
    monkeypatch.setattr(
        QMessageBox, "information", staticmethod(lambda *a, **k: None)
    )
    # Problems are reported through warning(); unstubbed it blocks forever
    monkeypatch.setattr(
        QMessageBox, "warning", staticmethod(lambda *a, **k: None)
    )
    for name, (low, high) in (
        ("Matrix", (300, 700)), ("Deposit", (900, 1300))
    ):
        roi_manager.set_rectangle_roi(low, low, high, high)
        monkeypatch.setattr(
            QInputDialog, "getText", staticmethod(lambda *a, **k: (name, True))
        )
        window.dual_histogram._save_current_as_class()
    window._segment_current_volume()
    return [name for _m, _c, name in window._visible_layers(0)]


# ── model-based segmentation ─────────────────────────────────────────────────

def _configure_panel(window, controls=("Matrix",), smoothing="Auto",
                    mixed=False, locked=True):
    """Set the panel the way a user would before pressing Run."""
    window._refresh_material_panel()
    for name in controls:
        window.material_panel.set_behaviour(name, "Stays unchanged")
    window.material_panel.smoothing_combo.setCurrentText(smoothing)
    window.material_panel.mixed_check.setChecked(mixed)
    window.material_panel.lock_check.setChecked(locked)
    return window.material_panel.settings()


def test_model_segmentation_labels_every_timepoint(window, monkeypatch):
    names = _segment_two_classes(window, monkeypatch)
    assert len(names) == 2

    _configure_panel(window)
    window._on_model_segmentation()

    assert window.model_result is not None
    assert len(window.model_result) == window.dataset.num_timepoints

    # Every timepoint now carries layers named after the user's classes
    for timepoint in range(window.dataset.num_timepoints):
        layers = {name for _m, _c, name in window.segmentation_masks[timepoint]}
        assert layers <= set(names)
        assert layers


def test_the_surroundings_option_runs_the_series_model(window, monkeypatch):
    pytest.importorskip("skimage")
    _segment_two_classes(window, monkeypatch)
    _configure_panel(window)
    window.material_panel.neighbourhood_check.setChecked(True)
    window._on_model_segmentation()

    result = window.model_result
    assert result is not None
    assert len(result) == window.dataset.num_timepoints
    assert result.series_model["time_model"] is False
    counts = [entry.voxel_counts["Deposit"] for entry in result.timepoints]
    assert counts[0] > counts[-1]


def test_a_control_that_gains_voxels_is_refused_when_followed_through_time(
        window, monkeypatch):
    """Here the control material takes over the voxels the deposit leaves.
    Followed through the series, a control keeps exactly its voxels, so
    those voxels match nothing — and the run says so instead of applying."""
    pytest.importorskip("skimage")
    _segment_two_classes(window, monkeypatch)
    _configure_panel(window)
    window.material_panel.neighbourhood_check.setChecked(True)
    window.material_panel.time_check.setChecked(True)
    window.model_result = None
    window._on_model_segmentation()

    assert window.model_result is None
    assert "not reliable" in window.material_panel.status_label.text()


def test_a_phase_segmented_twice_is_defined_at_its_last_segmentation(
        window, monkeypatch):
    """Where it first appears a phase is thin and mostly shared voxels; the
    material is measured where it is most developed."""
    names = _segment_two_classes(window, monkeypatch)
    shape = window.dataset.get_volume_at_time(0)[0].shape
    colour = window._OVERLAY_COLORS[2]
    thin = np.zeros(shape, dtype=bool)
    thin[:, :2, 14:] = True
    thick = np.zeros(shape, dtype=bool)
    thick[:, :6, 13:] = True
    window.segmentation_masks[1] = [(thin, colour, "Product")]
    window.segmentation_masks[3] = [(thick, colour, "Product")]

    definitions = window._material_definitions(0)
    assert list(definitions) == names + ["Product"]
    assert all(definitions[name][0] == 0 for name in names)
    timepoint, mask = definitions["Product"]
    assert timepoint == 3 and mask.sum() == thick.sum()

    rows = {row["name"]: row for row in window._refresh_material_panel()}
    assert rows["Product"]["source"].endswith("(T1, T3)")
    assert "(T" not in rows["Matrix"]["source"]


def test_a_run_keeps_the_voxels_the_user_segmented(window, monkeypatch):
    """Only the user's own segmentations, also after a run replaced them
    with its result, and never the result of a run."""
    pytest.importorskip("skimage")
    _segment_two_classes(window, monkeypatch)
    block = np.zeros(window.dataset.get_volume_at_time(3)[0].shape, dtype=bool)
    block[:, :4, :3] = True            # matrix, segmented as deposit on purpose
    window.segmentation_masks[3] = [
        (block, window._OVERLAY_COLORS[1], "Deposit")]
    _configure_panel(window, controls=())
    panel = window.material_panel
    panel.neighbourhood_check.setChecked(True)
    panel.time_check.setChecked(True)

    def deposit_at(timepoint):
        return {name: mask for mask, _c, name
                in window.segmentation_masks[timepoint]}["Deposit"]

    # Not asked to keep them: the run decides, and the block is matrix
    window._on_model_segmentation()
    assert window.model_result is not None
    assert not deposit_at(3)[block].any()
    assert window.model_result.series_model["held"] == []
    # The result replaced the user's layers, which are remembered
    assert all(not layers for layers in window._user_layers().values())
    assert window.segmentation_memory.summary() == {
        "Matrix": [0], "Deposit": [0, 3]}

    panel.hold_check.setChecked(True)
    window._refresh_material_panel()
    assert "Deposit (T0, T3)" in panel.kept_label.text()
    window._on_model_segmentation()
    assert deposit_at(3)[block].all()          # kept, right or wrong
    assert not deposit_at(2)[block].any()      # ... at that timepoint only
    kept = window.model_result.series_model["held"]
    assert ("Deposit", 3) in [(e["name"], e["timepoint"]) for e in kept]
    assert any("kept as you segmented" in finding.message
               for finding in window.health_report.findings)

    # Forgotten, only what is on screen counts: results, which are not kept
    panel.forget_btn.click()
    assert window.segmentation_memory.summary() == {}
    window._on_model_segmentation()
    assert window.model_result.series_model["held"] == []
    assert not deposit_at(3)[block].any()


def test_model_segmentation_follows_a_shrinking_material(window, monkeypatch):
    """A real change in the sample has to come through as a real change."""
    _segment_two_classes(window, monkeypatch)
    _configure_panel(window)
    window._on_model_segmentation()

    counts = [
        entry.voxel_counts["Deposit"] for entry in window.model_result.timepoints
    ]
    assert counts[0] > counts[-1]
    assert all(count > 0 for count in counts)

    # The control material was declared unchanging, and stays so
    control = [
        entry.voxel_counts["Matrix"] for entry in window.model_result.timepoints
    ]
    assert max(control) - min(control) < 0.25 * max(control)


def test_results_are_the_same_run_backwards(window, monkeypatch):
    """Timepoints are independent, so order cannot matter."""
    from model import ClassLibrary, LockedSegmenter
    from model.spatial_prior import ROIDerivedMRF
    from model.validity import build_valid_mask

    _segment_two_classes(window, monkeypatch)
    masks = window._model_class_masks(0)
    neutron, xray = window.dataset.get_volume_at_time(0)
    valid = build_valid_mask(neutron, xray)

    library = ClassLibrary.from_masks(
        neutron, xray, masks, valid_mask=valid, inert=["Matrix"]
    )
    segmenter = LockedSegmenter(library, prior=ROIDerivedMRF(beta=1.0, n_sweeps=3))
    segmenter.set_grid(
        window.global_histogram.x_edges, window.global_histogram.y_edges
    )
    order = list(range(window.dataset.num_timepoints))
    forwards = segmenter.segment_series(window.dataset, timepoints=order)
    backwards = segmenter.segment_series(
        window.dataset, timepoints=order[::-1]
    )
    for entry in forwards.timepoints:
        other = next(
            e for e in backwards.timepoints if e.timepoint == entry.timepoint
        )
        assert np.array_equal(entry.labels, other.labels)


def test_model_segmentation_needs_classes_first(window, monkeypatch):
    shown = []
    monkeypatch.setattr(
        QMessageBox, "information",
        staticmethod(lambda *a, **k: shown.append(a[-1])),
    )
    window._on_model_segmentation()
    assert shown and "Draw and segment at least one material first" in shown[-1]


def test_drift_makes_locked_mode_refuse_and_say_why(drifting_window, monkeypatch):
    """Locked definitions cannot absorb a moving instrument — and say so.

    The refusal is the feature: the alternative is a results screen full of
    numbers that quietly describe the wrong voxels.
    """
    window = drifting_window
    _segment_two_classes(window, monkeypatch)

    warned = []
    monkeypatch.setattr(
        QMessageBox, "warning",
        staticmethod(lambda *a, **k: warned.append(a[-1])),
    )
    _configure_panel(window)
    window._on_model_segmentation()

    assert warned, "a drifting series should not produce a silent result"
    message = warned[-1]
    assert "not reliable" in message
    assert "have not been applied" in message
    # It must distinguish drift from a missing material, and name the remedy
    assert "drifted" in message
    assert "Check Instrument Stability" in message
    assert window.model_result is None


def test_model_run_is_scriptable_without_the_gui(window, monkeypatch):
    """The engine must not depend on the widgets around it."""
    from model import (
        DriftTracker, ROIAnchoredMixture, ROIDerivedMRF, SequentialSegmenter,
    )
    from model.temporal import DriftTransition

    _segment_two_classes(window, monkeypatch)
    masks = window._model_class_masks(0)
    neutron, xray = window.dataset.get_volume_at_time(0)

    segmenter = SequentialSegmenter(
        mixture=ROIAnchoredMixture(),
        mrf=ROIDerivedMRF(beta=1.0, n_sweeps=2),
        temporal=DriftTransition(memory=0.5),
        drift_tracker=DriftTracker(anchor_classes=["Matrix"]),
    )
    segmenter.prepare(
        neutron, xray, masks,
        window.global_histogram.x_edges, window.global_histogram.y_edges,
    )
    outcome = segmenter.run(window.dataset)
    assert len(outcome) == window.dataset.num_timepoints
    assert set(outcome.class_names) == set(masks)


# ── drift ────────────────────────────────────────────────────────────────────

def test_drift_export_writes_one_row_per_timepoint(window, monkeypatch, tmp_path):
    from gui import main_window as mw

    _segment_two_classes(window, monkeypatch)
    target = tmp_path / "drift.csv"

    class FakeAnchors(mw.AnchorSelectionDialog):
        def exec_(self):
            self.anchor_classes = ["Matrix"]
            self.estimate_scale = False
            return QDialog.Accepted

    monkeypatch.setattr(mw, "AnchorSelectionDialog", FakeAnchors)
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName",
        staticmethod(lambda *a, **k: (str(target), "")),
    )
    window._on_estimate_drift()

    assert target.exists()
    with open(target, newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    assert len(records) == window.dataset.num_timepoints
    assert float(records[0]["magnitude"]) < float(records[-1]["magnitude"])
    assert set(records[0]) >= {
        "timepoint", "shift_neutron", "shift_xray", "magnitude", "residual",
    }


def test_drift_needs_anchor_classes(window, monkeypatch):
    shown = []
    monkeypatch.setattr(
        QMessageBox, "information",
        staticmethod(lambda *a, **k: shown.append(a[-1])),
    )
    window._on_estimate_drift()
    assert shown and "should not change during the experiment" in shown[-1]


# ── spatial metrics ──────────────────────────────────────────────────────────

def test_spatial_metrics_export(window, monkeypatch, tmp_path):
    _segment_two_classes(window, monkeypatch)
    window._segment_all_volumes()

    target = tmp_path / "spatial.csv"
    from gui.figure_save_dialog import FigureSaveDialog
    monkeypatch.setattr(FigureSaveDialog, "exec_", lambda self: QDialog.Accepted)
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName",
        staticmethod(lambda *a, **k: (str(target), "")),
    )
    window._on_export_spatial_metrics()

    assert target.exists()
    with open(target, newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    metrics = {record["metric"] for record in records}
    assert {"com_z_k", "rg_k", "n_components_k", "sa_vol_k"} <= metrics
    classes = {record["class"] for record in records if record["class"]}
    assert {"Matrix", "Deposit"} <= classes
    assert (tmp_path / "spatial.svg").exists()


def test_spatial_metrics_need_a_segmentation(window, monkeypatch):
    shown = []
    monkeypatch.setattr(
        QMessageBox, "information",
        staticmethod(lambda *a, **k: shown.append(a[-1])),
    )
    window._on_export_spatial_metrics()
    assert shown and "Segment at least one timepoint" in shown[-1]


def test_materials_placed_from_coefficients_are_tracked(window, monkeypatch):
    from gui.physics_dialog import PhysicsMaterialsDialog

    _segment_two_classes(window, monkeypatch)

    def fill_in(dialog):
        # Grey = 500 · μ in both modalities for this synthetic data
        dialog.set_reference("Matrix", 1.0, 1.0)
        dialog.set_reference("Deposit", 2.2, 2.2)
        dialog.add_target("Film", 3.0, 3.0)
        return QDialog.Accepted

    monkeypatch.setattr(PhysicsMaterialsDialog, "exec_", fill_in)
    window._on_physics_materials()
    assert window.physics_materials["targets"] == {"Film": (3.0, 3.0)}
    np.testing.assert_allclose(window.physics_calibration.gain, (500, 500),
                               rtol=0.05)
    assert "Film" in window.material_panel.material_names()

    _configure_panel(window)
    window._on_model_segmentation()
    assert "Film" in window.model_result.class_names
    library = window.model_result.library
    assert library[library.index_of("Film")].source == "physics"
