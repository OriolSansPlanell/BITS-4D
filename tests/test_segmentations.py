"""The user's segmentations: where a material is defined, what a run keeps.

``model/segmentations.py`` decides two things from the layers on screen:
the timepoint each material is defined at, and which layers are the user's
own (a run writes its result back as layers, and those must never be kept
by a later run).
"""

import gc

import numpy as np

from model.segmentations import (
    SegmentationMemory,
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
