"""The segmentations a user made, and what a run takes from them.

A material can be segmented at more than one timepoint: a phase that forms
during the series is drawn where it is thin, where it is thick, and perhaps
in between. Two things follow from those segmentations.

**Where a material is defined.** A material with a segmentation at the
reference timepoint is defined there. One without (a phase that forms
later) is defined at the *last* timepoint it was segmented at, where it is
most developed: at its first appearance a layer is a voxel or two thick,
most of its voxels are shared with a neighbour, and a class measured there
is not the material. On 100 simulated cells the definition from the first
segmentation cost 0.028 mean Dice at 128 voxels across the cell and 0.010
at 256 against the definition from the last (``docs/validation.md``, "More
than one segmentation of a material").

**Regions selected in the volume.** A class made with Region Grow or the
box has two shapes. The *region* is the set of voxels the user selected.
The *layer* is every voxel of the volume whose two values fall inside the
histogram selection made from that region: the material's whole extent as
the histogram sees it, and with noise also voxels of other materials whose
values scatter into the selection. With the series model a material is
measured on the region where one was selected at the timepoint the material
is defined at (:func:`region_definitions`, :class:`SelectedRegions`); on
100 simulated cells the layer instead cost 0.018 and 0.023 mean Dice at 128
and 256 voxels. The standard run uses the layers, as before.

**Which voxels are kept.** With the series model, voxels can be kept as a
material at a timepoint (:func:`held_segmentations`, used by
:func:`model.series_model.run_series_model`). The application keeps the
regions selected in the volume without the voxels at their edge
(:func:`region_interiors`), and never a layer. A kept voxel that is wrong
stays wrong. Taken from the exact labels, kept voxels gained 0.004 on 100
cells. Through the application on the same cells the regions without their
edge voxels gained 0.002 on average, from a few cells in which a leaked
region had cost a material; the median cell lost 0.001. On a pilot of six
cells the regions as selected cost 0.010 to 0.019 and the layers 0.033.

**Which layers are the user's.** The result of a run is written back as
layers at every timepoint. :class:`SegmentationMemory` records which layers
a run produced and remembers the user's layers that a run replaced, so that
the panel can still say where each material was segmented.

Nothing here depends on the GUI.
"""

from __future__ import annotations

import weakref
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

#: ``{name: [(timepoint, mask), ...]}``, timepoints ascending
Segmentations = Dict[str, List[Tuple[int, np.ndarray]]]


def group_layers(layers_by_timepoint, names: Optional[Iterable[str]] = None,
                 first: Optional[int] = None) -> Segmentations:
    """Layers per timepoint as segmentations per material.

    *layers_by_timepoint* is ``{timepoint: [(mask, colour, name), ...]}`` as
    the application stores them, or ``{timepoint: {name: mask}}``. Empty
    masks are dropped; two layers of one material at one timepoint are
    joined. The order of the materials is the order they are first met:
    timepoint *first* (the reference) if given, then the others ascending.
    """
    wanted = None if names is None else set(names)
    grouped: Dict[str, Dict[int, np.ndarray]] = {}
    visit = sorted(layers_by_timepoint)
    if first is not None and first in layers_by_timepoint:
        visit = [first] + [t for t in visit if t != first]
    for timepoint in visit:
        layers = layers_by_timepoint[timepoint]
        pairs = (layers.items() if isinstance(layers, dict)
                 else [(layer[2], layer[0]) for layer in layers])
        for name, mask in pairs:
            if wanted is not None and name not in wanted:
                continue
            mask = np.asarray(mask, dtype=bool)
            if not mask.any():
                continue
            at = grouped.setdefault(name, {})
            at[int(timepoint)] = (mask if int(timepoint) not in at
                                  else at[int(timepoint)] | mask)
    return {name: sorted(at.items()) for name, at in grouped.items()}


def latest_definitions(segmentations: Segmentations, reference: int
                       ) -> Dict[str, Tuple[int, np.ndarray]]:
    """``{name: (timepoint, mask)}``: where each material is defined.

    At *reference* when it was segmented there, otherwise at the last
    timepoint it was segmented at. Materials segmented at the reference come
    first, in their order, as the boundary costs are learned from them.
    """
    reference = int(reference)
    at_reference, later = {}, {}
    for name, entries in segmentations.items():
        entries = [(int(t), mask) for t, mask in entries
                   if np.asarray(mask).any()]
        if not entries:
            continue
        by_time = dict(entries)
        if reference in by_time:
            at_reference[name] = (reference, by_time[reference])
        else:
            timepoint = max(by_time)
            later[name] = (timepoint, by_time[timepoint])
    return {**at_reference, **later}


def first_segmented(segmentations: Segmentations) -> Dict[str, int]:
    """The first timepoint each material was segmented at."""
    return {name: min(int(t) for t, _mask in entries)
            for name, entries in segmentations.items() if entries}


def appears_at(segmentations: Segmentations, reference: int) -> Dict[str, int]:
    """The timepoint from which each material is expected to be there.

    The reference when it was segmented there, otherwise the first timepoint
    it was segmented at. The health check counts a material as missing only
    from here on; it is not the timepoint the material is defined at, which
    for a phase that forms later is its last segmentation.
    """
    reference = int(reference)
    result = {}
    for name, entries in segmentations.items():
        timepoints = [int(t) for t, _mask in entries]
        if timepoints:
            result[name] = (reference if reference in timepoints
                            else min(timepoints))
    return result


def held_segmentations(segmentations: Segmentations,
                       names: Optional[Iterable[str]] = None
                       ) -> List[Tuple[str, int, np.ndarray]]:
    """Segmentations as the list of ``(name, timepoint, mask)`` to keep."""
    wanted = None if names is None else set(names)
    return [
        (name, int(timepoint), np.asarray(mask, dtype=bool))
        for name, entries in segmentations.items()
        if wanted is None or name in wanted
        for timepoint, mask in entries
    ]


#: A selected region smaller than this many voxels does not define a class:
#: a covariance fitted to fewer voxels is not the material's.
MINIMUM_REGION = 100


def selection_volume(shape, selection, axis: str = "z",
                     slice_index: int = 0) -> np.ndarray:
    """A selection made in the slice viewer as a 3-D mask of *shape*.

    *selection* is a 3-D mask (Region Grow through the volume), a 2-D mask
    (Region Grow in the slice shown), or a rectangle ``(x1, y1, x2, y2)`` in
    the slice shown; *axis* (``"z"``, ``"y"`` or ``"x"``) and *slice_index*
    say which slice that is. The rectangle follows
    ``utils.value_extractor.ValueExtractor.extract_from_rectangle``.
    """
    shape = tuple(int(n) for n in shape)
    volume = np.zeros(shape, dtype=bool)
    position = {"z": 0, "y": 1, "x": 2}[axis]
    where = [slice(None)] * 3
    where[position] = int(slice_index)
    plane = volume[tuple(where)]
    given = np.asarray(selection)
    if given.ndim == 3:
        if given.shape != shape:
            raise ValueError(f"selection {given.shape} is not the volume {shape}")
        return given.astype(bool)
    if given.ndim == 2:
        if given.shape != plane.shape:
            raise ValueError(f"selection {given.shape} is not the slice {plane.shape}")
        plane[...] = given.astype(bool)
        return volume
    x1, y1, x2, y2 = (float(v) for v in given)
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    height, width = plane.shape
    x1, x2 = (max(0, min(int(v), width - 1)) for v in (x1, x2))
    y1, y2 = (max(0, min(int(v), height - 1)) for v in (y1, y2))
    if x2 > x1 and y2 > y1:
        plane[y1:y2, x1:x2] = True
    return volume


def same_selection(first, second) -> bool:
    """Whether two histogram selections have the same shape.

    Each is a ``{roi_type, points | rectangle}`` dictionary as
    ``utils.roi_manager`` keeps them. This is how a class is recognised as
    the one saved from a selection made in the volume.
    """
    if not first or not second or first.get("roi_type") != second.get("roi_type"):
        return False
    key = "points" if first["roi_type"] == "polygon" else "rectangle"
    a = np.asarray(first.get(key, ()), dtype=float)
    b = np.asarray(second.get(key, ()), dtype=float)
    return a.size > 0 and a.shape == b.shape and bool(np.allclose(a, b))


def region_definitions(definitions, regions: Segmentations,
                       minimum: int = MINIMUM_REGION) -> dict:
    """The definitions, with a selected region in place of the layer.

    *definitions* is ``{name: (timepoint, mask)}`` from the layers
    (:func:`latest_definitions`) and *regions* ``{name: [(timepoint, mask),
    ...]}`` (:meth:`SelectedRegions.segmentations`). Where the user selected
    a region of at least *minimum* voxels for a material at the timepoint
    the material is defined at, the region replaces the layer.

    The timepoint of a definition is never changed: the series model takes
    a material defined away from the reference timepoint to be a phase that
    is absent there, and a region selected at another timepoint must not
    turn a material into one.
    """
    result = {}
    for name, (timepoint, mask) in definitions.items():
        for where, region in regions.get(name, ()):
            if (int(where) == int(timepoint)
                    and int(np.count_nonzero(region)) >= minimum):
                mask = np.asarray(region, dtype=bool)
        result[name] = (timepoint, mask)
    return result


def defined_on_regions(definitions, regions: Segmentations,
                       minimum: int = MINIMUM_REGION) -> List[str]:
    """The materials :func:`region_definitions` defines on a region."""
    return [
        name for name, (timepoint, _mask) in definitions.items()
        if any(int(where) == int(timepoint)
               and int(np.count_nonzero(region)) >= minimum
               for where, region in regions.get(name, ()))
    ]


def region_interiors(regions: Segmentations, margin: int = 1,
                     names: Optional[Iterable[str]] = None) -> Segmentations:
    """Every region without the voxels within *margin* of its edge.

    The edge of a selected region is where it is least certain: Region Grow
    stops in the voxels shared with the neighbouring material, or a little
    beyond them. The edge of the volume is not an edge of the region. A
    region with no interior (a layer one or two voxels thick) is left out.
    """
    from scipy import ndimage

    wanted = None if names is None else set(names)
    result: Segmentations = {}
    for name, entries in regions.items():
        if wanted is not None and name not in wanted:
            continue
        for timepoint, mask in entries:
            inner = np.asarray(mask, dtype=bool)
            if margin > 0:
                inner = ndimage.binary_erosion(
                    inner, iterations=int(margin), border_value=1)
            if inner.any():
                result.setdefault(name, []).append((timepoint, inner))
    return result


class SelectedRegions:
    """The regions the user selected in the volume, per class and timepoint.

    Classes are known by a key that survives renaming (the class number of
    the selection panel); :meth:`segmentations` takes the names the keys
    have now. A region selected again for the same class at the same
    timepoint replaces the earlier one. One bit per voxel is stored.
    """

    def __init__(self) -> None:
        self._regions: Dict[Tuple[object, int], Tuple[tuple, np.ndarray]] = {}

    def add(self, key, timepoint: int, mask: np.ndarray) -> bool:
        """Remember *mask* for class *key* at *timepoint*; False if empty."""
        mask = np.asarray(mask, dtype=bool)
        if not mask.any():
            return False
        self._regions[(key, int(timepoint))] = (mask.shape, np.packbits(mask))
        return True

    def segmentations(self, names) -> Segmentations:
        """``{name: [(timepoint, mask), ...]}`` for ``names = {key: name}``.

        Regions of classes that are not in *names* are left out.
        """
        grouped: Segmentations = {}
        for (key, timepoint) in sorted(self._regions, key=lambda k: (k[1], str(k[0]))):
            if key not in names:
                continue
            shape, packed = self._regions[(key, timepoint)]
            mask = np.unpackbits(packed, count=int(np.prod(shape)))
            grouped.setdefault(names[key], []).append(
                (timepoint, mask.reshape(shape).astype(bool)))
        return grouped

    def summary(self, names) -> Dict[str, List[int]]:
        """``{name: [timepoints]}`` for ``names = {key: name}``."""
        grouped: Dict[str, List[int]] = {}
        for (key, timepoint) in sorted(self._regions, key=lambda k: (k[1], str(k[0]))):
            if key in names:
                grouped.setdefault(names[key], []).append(timepoint)
        return grouped

    def forget(self, key=None, timepoint: Optional[int] = None) -> None:
        """Drop the regions of *key* and/or *timepoint* (or all of them)."""
        self._regions = {
            k: value for k, value in self._regions.items()
            if not ((key is None or k[0] == key)
                    and (timepoint is None or k[1] == int(timepoint)))
        }

    def keep_only(self, keys) -> None:
        """Drop the regions of classes that no longer exist."""
        keys = set(keys)
        self._regions = {k: v for k, v in self._regions.items() if k[0] in keys}

    def clear(self) -> None:
        self._regions.clear()

    def __len__(self) -> int:
        return len(self._regions)


class SegmentationMemory:
    """Which segmentations are the user's own, across runs.

    The application keeps one list of layers per timepoint and a run
    replaces it with its result. This object keeps the two apart:

    * :meth:`mark_result` is called for every layer a run writes, so that
      :meth:`is_result` can tell it from a segmentation the user made
      afterwards at the same place;
    * :meth:`collect` is called when a run starts and remembers every layer
      that is not a result, packed to one bit per voxel, so that it is still
      known after the run has replaced it.

    A segmentation made again at the same timepoint replaces the remembered
    one. :meth:`forget` drops a material, a timepoint, or everything.
    """

    def __init__(self) -> None:
        self._kept: Dict[Tuple[int, str], Tuple[tuple, np.ndarray]] = {}
        self._results: Dict[Tuple[int, str], weakref.ref] = {}

    # ── results of runs ──────────────────────────────────────────────────
    def mark_result(self, timepoint: int, name: str, mask: np.ndarray) -> None:
        """*mask* is the layer a run wrote for *name* at *timepoint*."""
        self._results[(int(timepoint), name)] = weakref.ref(mask)

    def is_result(self, timepoint: int, name: str, mask: np.ndarray) -> bool:
        reference = self._results.get((int(timepoint), name))
        return reference is not None and reference() is mask

    # ── the user's segmentations ─────────────────────────────────────────
    def collect(self, layers_by_timepoint) -> None:
        """Remember every layer that is not the result of a run.

        *layers_by_timepoint* is ``{timepoint: [(mask, colour, name), ...]}``.
        """
        fresh: Dict[Tuple[int, str], np.ndarray] = {}
        for timepoint, layers in layers_by_timepoint.items():
            for layer in layers:
                mask, name = layer[0], layer[2]
                if self.is_result(timepoint, name, mask):
                    continue
                mask = np.asarray(mask, dtype=bool)
                if not mask.any():
                    continue
                key = (int(timepoint), name)
                fresh[key] = mask if key not in fresh else fresh[key] | mask
        for key, mask in fresh.items():
            self._kept[key] = (mask.shape, np.packbits(mask))

    def segmentations(self, names: Optional[Iterable[str]] = None
                      ) -> Segmentations:
        """What is remembered, as ``{name: [(timepoint, mask), ...]}``."""
        wanted = None if names is None else set(names)
        grouped: Dict[str, List[Tuple[int, np.ndarray]]] = {}
        for (timepoint, name) in sorted(self._kept):
            if wanted is not None and name not in wanted:
                continue
            shape, packed = self._kept[(timepoint, name)]
            mask = np.unpackbits(packed, count=int(np.prod(shape)))
            grouped.setdefault(name, []).append(
                (timepoint, mask.reshape(shape).astype(bool)))
        return grouped

    def summary(self, layers_by_timepoint=None,
                names: Optional[Iterable[str]] = None) -> Dict[str, List[int]]:
        """``{name: [timepoints]}`` of what a run started now would keep.

        Nothing is stored: the layers given are only looked at.
        """
        wanted = None if names is None else set(names)
        keys = set(self._kept)
        for timepoint, layers in (layers_by_timepoint or {}).items():
            for layer in layers:
                mask, name = layer[0], layer[2]
                if (not self.is_result(timepoint, name, mask)
                        and np.asarray(mask).any()):
                    keys.add((int(timepoint), name))
        grouped: Dict[str, List[int]] = {}
        for timepoint, name in sorted(keys):
            if wanted is None or name in wanted:
                grouped.setdefault(name, []).append(timepoint)
        return grouped

    def forget(self, name: Optional[str] = None,
               timepoint: Optional[int] = None) -> None:
        """Drop what is remembered for *name* and/or *timepoint* (or all)."""
        self._kept = {
            key: value for key, value in self._kept.items()
            if not ((name is None or key[1] == name)
                    and (timepoint is None or key[0] == int(timepoint)))
        }

    def clear(self) -> None:
        """A new dataset: nothing is remembered and nothing is a result."""
        self._kept.clear()
        self._results.clear()

    def __len__(self) -> int:
        return len(self._kept)


def describe_timepoints(timepoints: Sequence[int]) -> str:
    """``[0, 2, 4]`` as ``"T0, T2, T4"``, the way the interface names them."""
    return ", ".join(f"T{int(t)}" for t in timepoints)
