"""The user's segmentations: where a material is defined, what a run keeps.

``model/segmentations.py`` decides two things from the layers on screen:
the timepoint each material is defined at, and which layers are the user's
own (a run writes its result back as layers, and those must never be kept
by a later run).
"""

import gc

import numpy as np

from model.segmentations import (
    MINIMUM_REGION,
    SegmentationMemory,
    SelectedRegions,
    defined_on_regions,
    region_definitions,
    region_interiors,
    same_selection,
    selection_volume,
    appears_at,
    describe_timepoints,
    first_segmented,
    group_layers,
    held_segmentations,
    latest_definitions,
)

SHAPE = (2, 3, 4)


def _mask(*voxels):
    mask = np.zeros(SHAPE, dtype=bool)
    for voxel in voxels:
        mask[voxel] = True
    return mask


def _layers():
    """Casing and Anode at T0; the product segmented at T1, T3 and T5."""
    return {
        0: [(_mask((0, 0, 0), (0, 0, 1)), "red", "Casing"),
            (_mask((1, 1, 1)), "blue", "Anode")],
        1: [(_mask((0, 2, 2)), "green", "Product")],
        2: [(_mask(), "green", "Product")],                 # empty: no layer
        3: [(_mask((0, 2, 2), (0, 2, 3)), "green", "Product")],
        5: [(_mask((0, 2, 1), (0, 2, 2), (0, 2, 3)), "green", "Product"),
            (_mask((1, 1, 1)), "blue", "Anode")],
    }


# ── where a material is defined ──────────────────────────────────────────────

def test_layers_are_grouped_by_material_in_panel_order():
    grouped = group_layers(_layers(), first=0)
    assert list(grouped) == ["Casing", "Anode", "Product"]
    assert [t for t, _m in grouped["Product"]] == [1, 3, 5]
    assert [t for t, _m in grouped["Anode"]] == [0, 5]
    # With another reference its materials come first
    assert list(group_layers(_layers(), first=5)) == ["Product", "Anode", "Casing"]
    assert list(group_layers(_layers(), names=["Anode"])) == ["Anode"]


def test_two_layers_of_one_material_at_one_timepoint_are_joined():
    layers = {0: [(_mask((0, 0, 0)), "red", "Casing"),
                  (_mask((0, 0, 1)), "red", "Casing")]}
    (timepoint, mask), = group_layers(layers)["Casing"]
    assert timepoint == 0 and mask.sum() == 2
    # The same from {name: mask} per timepoint
    assert group_layers({0: {"Casing": _mask((0, 0, 0))}})["Casing"][0][1].sum() == 1


def test_a_material_is_defined_at_the_reference_when_it_is_there():
    definitions = latest_definitions(group_layers(_layers(), first=0), 0)
    assert list(definitions) == ["Casing", "Anode", "Product"]
    assert definitions["Casing"][0] == 0
    # Segmented again later, and still defined at the reference
    assert definitions["Anode"][0] == 0


def test_a_phase_that_forms_later_is_defined_at_its_last_segmentation():
    definitions = latest_definitions(group_layers(_layers(), first=0), 0)
    timepoint, mask = definitions["Product"]
    assert timepoint == 5 and mask.sum() == 3      # where it is most developed
    assert first_segmented(group_layers(_layers()))["Product"] == 1
    # One segmentation is both the first and the last
    one = {0: _layers()[0], 3: _layers()[3]}
    assert latest_definitions(group_layers(one, first=0), 0)["Product"][0] == 3


def test_a_phase_is_expected_from_where_it_was_first_segmented():
    """Not from where it is defined: that is its last segmentation."""
    grouped = group_layers(_layers(), first=0)
    assert appears_at(grouped, 0) == {"Casing": 0, "Anode": 0, "Product": 1}
    # A material segmented at the reference is expected from the reference
    assert appears_at(grouped, 5) == {"Casing": 0, "Anode": 5, "Product": 5}


def test_the_segmentations_to_keep_are_listed_one_by_one():
    held = held_segmentations(group_layers(_layers(), first=0),
                              names=["Anode", "Product"])
    assert [(name, t) for name, t, _m in held] == [
        ("Anode", 0), ("Anode", 5), ("Product", 1), ("Product", 3),
        ("Product", 5)]
    assert all(mask.dtype == bool for _n, _t, mask in held)
    assert describe_timepoints([1, 3, 5]) == "T1, T3, T5"


# ── the user's segmentations and the results of runs ─────────────────────────

def test_the_users_segmentations_are_remembered_after_a_run_replaces_them():
    memory = SegmentationMemory()
    layers = _layers()
    memory.collect(layers)
    assert memory.summary() == {"Casing": [0], "Anode": [0, 5],
                                "Product": [1, 3, 5]}

    # A run writes every material at every timepoint
    result = {t: [(np.ones(SHAPE, dtype=bool), "c", name)
                  for name in ("Casing", "Anode", "Product")]
              for t in range(6)}
    for timepoint, entries in result.items():
        for mask, _colour, name in entries:
            memory.mark_result(timepoint, name, mask)

    # Starting the next run remembers nothing new, and forgets nothing
    memory.collect(result)
    assert memory.summary(result) == {"Casing": [0], "Anode": [0, 5],
                                      "Product": [1, 3, 5]}
    kept = memory.segmentations()
    np.testing.assert_array_equal(kept["Product"][1][1], layers[3][0][0])
    assert kept["Product"][1][1].dtype == bool
    assert len(memory) == 6


def test_a_new_segmentation_replaces_the_remembered_one():
    memory = SegmentationMemory()
    memory.collect(_layers())
    result = np.ones(SHAPE, dtype=bool)
    memory.mark_result(3, "Product", result)
    again = _mask((1, 0, 0))
    # The user segments the product again where the run had written it
    assert memory.is_result(3, "Product", result)
    assert not memory.is_result(3, "Product", again)
    memory.collect({3: [(again, "green", "Product")]})
    np.testing.assert_array_equal(
        dict(memory.segmentations()["Product"])[3], again)
    # ... and one at a new timepoint is added
    assert memory.summary({4: [(again, "green", "Product")]})["Product"] == [
        1, 3, 4, 5]
    assert memory.summary()["Product"] == [1, 3, 5]      # summary stores nothing


def test_a_result_that_is_gone_is_not_confused_with_a_new_array():
    memory = SegmentationMemory()
    result = np.ones(SHAPE, dtype=bool)
    memory.mark_result(0, "Casing", result)
    del result
    gc.collect()
    assert not memory.is_result(0, "Casing", np.ones(SHAPE, dtype=bool))


def test_what_is_remembered_can_be_forgotten():
    memory = SegmentationMemory()
    memory.collect(_layers())
    memory.forget(name="Product", timepoint=3)
    assert memory.summary()["Product"] == [1, 5]
    memory.forget(name="Product")
    assert "Product" not in memory.summary()
    assert memory.summary(names=["Casing"]) == {"Casing": [0]}
    memory.forget()
    assert len(memory) == 0
    memory.collect(_layers())
    memory.clear()
    assert memory.summary() == {} and memory.segmentations() == {}


# ── regions selected in the volume ───────────────────────────────────────────

def _block(shape=(6, 20, 20), z=slice(None), y=slice(4, 14), x=slice(3, 15)):
    mask = np.zeros(shape, dtype=bool)
    mask[z, y, x] = True
    return mask


def test_a_selection_in_the_slice_viewer_becomes_a_volume_mask():
    shape = (4, 6, 8)
    grown = _block(shape, y=slice(1, 3), x=slice(2, 5))
    assert np.array_equal(selection_volume(shape, grown), grown)

    in_slice = np.zeros((4, 8), dtype=bool)          # a slice across y
    in_slice[1:3, 2:6] = True
    volume = selection_volume(shape, in_slice, "y", 3)
    assert volume.sum() == in_slice.sum()
    assert np.array_equal(volume[:, 3, :], in_slice)

    box = selection_volume(shape, (5.7, 4.1, 1.2, 1.9), "z", 2)
    assert box.sum() == box[2].sum() == 3 * 4        # rows 1-3, columns 1-4
    assert box[2, 1:4, 1:5].all()
    assert not selection_volume(shape, (2, 2, 2.4, 5), "z", 0).any()


def test_the_box_selects_the_voxels_the_histogram_roi_was_made_from():
    """The remembered region and the values behind the ROI are one set."""
    import contextlib
    import io

    from utils.value_extractor import ValueExtractor

    rng = np.random.default_rng(0)
    neutron, xray = rng.normal(size=(2, 5, 12, 14))
    rectangle = (2.6, 9.9, 11.2, 3.1)
    for axis, index in (("z", 1), ("y", 7), ("x", 4)):
        with contextlib.redirect_stderr(io.StringIO()):
            values, _x = ValueExtractor.extract_from_rectangle(
                neutron, xray, rectangle, axis, index)
        region = selection_volume(neutron.shape, rectangle, axis, index)
        assert np.array_equal(np.sort(neutron[region]), np.sort(values))


def test_a_class_is_recognised_by_the_shape_of_its_histogram_roi():
    polygon = {"roi_type": "polygon", "points": [[0, 1], [2, 3], [4, 0]]}
    saved = {"roi_type": "polygon", "name": "Lithium",
             "points": np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 0.0]])}
    assert same_selection(saved, polygon)
    moved = dict(saved, points=saved["points"] + [0.0, 0.5])
    assert not same_selection(moved, polygon)
    rectangle = {"roi_type": "rectangle", "rectangle": (0, 1, 2, 3)}
    assert same_selection(rectangle, dict(rectangle))
    assert not same_selection(rectangle, polygon)
    assert not same_selection(None, polygon)
    assert not same_selection({"roi_type": "polygon", "points": []},
                              {"roi_type": "polygon", "points": []})


def test_regions_are_remembered_per_class_and_timepoint():
    regions = SelectedRegions()
    first, second = _block(), _block(y=slice(0, 3))
    assert regions.add(3, 0, first)
    assert regions.add(7, 5, second)
    assert regions.add(7, 1, first)
    assert not regions.add(7, 2, np.zeros_like(first))     # nothing selected
    assert len(regions) == 3

    names = {3: "Lithium", 7: "Product"}
    found = regions.segmentations(names)
    assert list(found) == ["Lithium", "Product"]
    assert [t for t, _m in found["Product"]] == [1, 5]
    assert np.array_equal(found["Product"][1][1], second)
    assert regions.summary(names) == {"Lithium": [0], "Product": [1, 5]}

    # A renamed class keeps its regions; a class that is gone has none
    assert regions.summary({3: "Li metal"}) == {"Li metal": [0]}
    regions.add(7, 5, first)                               # selected again
    assert np.array_equal(regions.segmentations(names)["Product"][1][1], first)
    regions.forget(key=7, timepoint=1)
    assert regions.summary(names)["Product"] == [5]
    regions.keep_only([3])
    assert regions.summary(names) == {"Lithium": [0]}
    regions.clear()
    assert len(regions) == 0


def test_a_material_is_measured_on_the_region_selected_for_it():
    layer = np.ones((6, 20, 20), dtype=bool)
    region = _block()
    assert region.sum() >= MINIMUM_REGION
    definitions = {"Casing": (0, layer), "Anode": (0, layer),
                   "Product": (5, layer)}
    regions = {"Casing": [(0, region)],
               "Product": [(1, region), (5, region & _block(y=slice(4, 9)))]}
    result = region_definitions(definitions, regions)
    assert list(result) == list(definitions)
    assert np.array_equal(result["Casing"][1], region)
    assert result["Anode"][1] is layer                     # no region: the layer
    assert result["Product"][0] == 5
    assert result["Product"][1].sum() == 6 * 5 * 12
    assert defined_on_regions(definitions, regions) == ["Casing", "Product"]


def test_a_region_never_moves_the_timepoint_a_material_is_defined_at():
    """Defined away from the reference, a material is a phase that is
    absent there: a region selected elsewhere must not cause that."""
    layer = np.ones((6, 20, 20), dtype=bool)
    definitions = {"Casing": (2, layer)}
    result = region_definitions(definitions, {"Casing": [(0, _block())]})
    assert result["Casing"][0] == 2 and result["Casing"][1] is layer
    assert defined_on_regions(definitions, {"Casing": [(0, _block())]}) == []


def test_a_region_too_small_to_measure_a_class_on_is_not_used():
    layer = np.ones((6, 20, 20), dtype=bool)
    small = _block(z=slice(0, 1), y=slice(0, 5), x=slice(0, 5))
    assert small.sum() < MINIMUM_REGION
    result = region_definitions({"Anode": (0, layer)}, {"Anode": [(0, small)]})
    assert result["Anode"][1] is layer
    assert region_definitions({"Anode": (0, layer)}, {"Anode": [(0, small)]},
                              minimum=10)["Anode"][1].sum() == small.sum()


def test_only_the_interior_of_a_region_is_kept():
    region = _block()                       # through the whole stack in z
    inner = region_interiors({"Anode": [(0, region)]})["Anode"][0][1]
    # One voxel in from every edge of the region; the top and bottom of
    # the volume are not edges of the region
    assert np.array_equal(inner, _block(y=slice(5, 13), x=slice(4, 14)))
    assert not (inner & ~region).any()

    thin = _block(y=slice(4, 6))            # two voxels thick: no interior
    kept = region_interiors({"Product": [(1, thin), (5, region)],
                             "Anode": [(0, region)]}, names=["Product"])
    assert list(kept) == ["Product"]
    assert [t for t, _m in kept["Product"]] == [5]
    assert region_interiors({"Product": [(1, thin)]}) == {}
    assert np.array_equal(
        region_interiors({"A": [(0, region)]}, margin=0)["A"][0][1], region)

