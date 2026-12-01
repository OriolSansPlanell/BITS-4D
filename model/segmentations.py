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

**Which voxels are kept.** With the series model, the voxels of a
segmentation can be kept as that material at that timepoint
(:func:`held_segmentations`, used by
:func:`model.series_model.run_series_model`). Only the user's own
segmentations qualify. The result of a run is written back as layers at
every timepoint, and keeping those would freeze the previous result, so
:class:`SegmentationMemory` records which layers a run produced and
remembers the user's segmentations that a run replaced.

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
