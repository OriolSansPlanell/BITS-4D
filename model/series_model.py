"""The series model: locked mode that reads the series as a whole.

Locked mode as it stands decides each voxel from its two values at one
timepoint, and nothing else. That is what makes it order-independent and
hard to break, and it is also what a pixel classifier with neighbourhood
features beats on noisy data: two numbers per voxel against a dozen. The
four additions here keep the fixed class definitions and give the decision
more to work with. Each can be switched on its own
(:class:`SeriesModelSettings`), and with all four off the result is locked
mode evaluated per voxel instead of per histogram bin.

1. **Time.** Every voxel's series is read as one material history
   (forward–backward over the classes plus Unclassified). A material marked
   *Stays unchanged* keeps its class at every timepoint, so its evidence
   adds up over the series. A class defined after the reference timepoint is
   absent at the reference, can be entered later and is not left. Any other
   class is left with a small probability per step.
   **This assumes the timepoints are registered**: a voxel must be the same
   place in the sample throughout. :func:`model.registration.series_displacement`
   measures whether it is.
2. **Neighbourhood.** The two channels are denoised together (total
   variation with edges shared between the channels, strength set from the
   measured noise) and the classes are defined on the denoised volumes, so
   their spread narrows.
3. **Mixed voxels at boundaries.** Where two classes that touch are both
   present nearby, a voxel may be read as a mixture of the two and goes to
   the larger share. The mixture carries the weight of the smaller class, so
   a large class cannot take a small one's voxels by way of a mixture.
4. **Boundaries of a new class.** The boundary costs are learned at the
   reference, where a class that forms later touches nothing, so its
   boundaries were priced at the cap for "never seen". They are priced at
   the median cost of the boundaries that do exist.

One more, off unless segmentations are passed in:

5. **Segmentations kept.** The voxels of a segmentation the user made can
   be kept as that material at that timepoint (*held*, in the code). With
   the time model on, the rest of the series is then read around them: a
   kept voxel of a material that stays unchanged fixes that voxel at every
   timepoint, and a phase segmented at several timepoints is followed
   between them. A kept voxel that is wrong stays wrong, so this is for
   segmentations that were made with care.

Where this comes from
─────────────────────
The four were developed and measured outside the application on 100
simulated cells (``docs/validation.md``, "The series model"). This module is
that prototype moved into the application; ``tests/test_series_model.py``
pins the pieces. The smoothing search, the guards and the health check run
on its results unchanged, because :class:`SeriesSegmenter` only replaces how
a timepoint's class scores are obtained.

Cost
────
The scores are per voxel, not per histogram bin: ``4 · (K + 1)`` bytes per
voxel and timepoint, for every timepoint at once when the time model is on,
plus 8 bytes per voxel and timepoint for the denoised volumes. They are kept
in memory up to ``memory_budget_gb`` and in a temporary folder beyond it;
:meth:`SeriesSegmenter.estimate_bytes` says how much before anything runs.
"""

from __future__ import annotations

import math
import os
import shutil
import tempfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from model.likelihood import ClassLibrary, _regularise
from model.locked import LockedSegmenter, _with_unclassified_row
from model.validity import build_valid_mask

_LOG_2PI = math.log(2.0 * math.pi)

#: Score of a state that cannot be occupied.
IMPOSSIBLE = -1e30

#: Voxels scored at a time; bounds the temporaries of the mixture reading.
SCORE_CHUNK_VOXELS = 4_000_000

#: Above this many voxels a volume is denoised in z-slabs with a halo.
DENOISE_SLAB_VOXELS = 48_000_000
DENOISE_HALO = 16

#: Working memory of one block of the pass through time, in bytes.
TIME_BLOCK_BYTES = 256 * 1024 ** 2


@dataclass
class SeriesModelSettings:
    """Which additions are on, and their constants.

    The constants are the ones the validation was run with. They are here so
    that a script can vary them, not because they need tuning per dataset.
    """

    #: 1 — read each voxel's series as a whole (needs registered timepoints)
    time: bool = True
    #: 2 — denoise the two channels together and define the classes on that
    neighbourhood: bool = True
    #: 3 — read mixed voxels where two touching classes are both present
    mixtures: bool = True
    #: 4 — price a new class's boundaries like the boundaries that exist
    reprice: bool = True
    #: A class with no region at the reference is absent there
    absent_at_reference: bool = True
    #: Fill the seams between the reference regions before the boundary
    #: costs are learned (see :func:`fill_unlabelled`)
    fill_seams: bool = True

    #: Probability per step that a changing class is left
    leave: float = 0.05
    #: Total-variation weight, in units of the measured noise
    denoise_weight: float = 1.0
    #: Cost of an even mixture, in the units of the class score
    mixture_penalty: float = 2.0
    #: "Nearby": this share of a (z, y, x) box around the voxel
    presence_box: Tuple[int, int, int] = (3, 5, 5)
    presence_share: float = 0.1
    #: Scores and denoised volumes beyond this go to a temporary folder
    memory_budget_gb: float = 4.0

    def describe(self) -> str:
        parts = [name for name, on in (
            ("each voxel followed through the series", self.time),
            ("channels denoised together", self.neighbourhood),
            ("mixed voxels read at boundaries", self.mixtures),
            ("boundaries of new materials re-priced", self.reprice),
        ) if on]
        return ", ".join(parts) if parts else "per-voxel scores only"


# ─────────────────────────────────────────────────────────────────────────────
# 2 — neighbourhood
# ─────────────────────────────────────────────────────────────────────────────


def noise_level(volume) -> float:
    """Robust noise standard deviation of a volume.

    From each voxel's difference to the mean of its six face neighbours
    (variance ``7/6`` of the noise for white noise), through the median
    absolute deviation so that edges do not count.
    """
    volume = np.asarray(volume, dtype=np.float32)
    kernel = np.zeros((3, 3, 3))
    kernel[1, 1, 0] = kernel[1, 1, 2] = kernel[1, 0, 1] = 1.0 / 6.0
    kernel[1, 2, 1] = kernel[0, 1, 1] = kernel[2, 1, 1] = 1.0 / 6.0
    residual = volume - ndimage.convolve(volume, kernel, mode="nearest")
    residual = residual[np.isfinite(residual)]
    if residual.size == 0:
        return 1.0
    spread = 1.4826 * np.median(np.abs(residual - np.median(residual)))
    return float(spread / np.sqrt(7.0 / 6.0)) or 1.0


def _finite(volume):
    """Float32 copy with non-finite voxels at the median, and where they were."""
    volume = np.asarray(volume, dtype=np.float32)
    bad = ~np.isfinite(volume)
    if bad.any():
        fill = float(np.median(volume[~bad])) if (~bad).any() else 0.0
        volume = np.where(bad, np.float32(fill), volume)
    return volume, bad


def denoise_pair(neutron, xray, weight: float = 1.0,
                 slab_voxels: int = DENOISE_SLAB_VOXELS,
                 halo: int = DENOISE_HALO, cancel_check=None):
    """Both channels denoised together, each scaled to its own noise.

    Vector total variation (Chambolle): an edge in either channel is an edge
    in both, so a boundary that one modality sees clearly is kept sharp in
    the other. *weight* is in units of the noise. Volumes above
    *slab_voxels* are processed in z-slabs with *halo* slices of padding;
    the slab result is close to, not identical with, the whole-volume one.

    Needs scikit-image.
    """
    try:
        from skimage.restoration import denoise_tv_chambolle
    except ImportError as error:              # optional dependency
        raise RuntimeError(
            "Denoising the two channels together needs scikit-image "
            "(pip install scikit-image)."
        ) from error

    neutron, bad_n = _finite(neutron)
    xray, bad_x = _finite(xray)
    if neutron.shape != xray.shape or neutron.ndim != 3:
        raise ValueError("neutron and xray must be 3-D volumes of one shape")
    scale = (noise_level(neutron), noise_level(xray))
    depth = neutron.shape[0]
    per_slice = int(np.prod(neutron.shape[1:]))
    if depth * per_slice <= slab_voxels:
        thickness = depth
    else:
        thickness = max(halo, int(slab_voxels // per_slice) - 2 * halo)

    out_n = np.empty(neutron.shape, dtype=np.float32)
    out_x = np.empty(xray.shape, dtype=np.float32)
    for start in range(0, depth, thickness):
        if cancel_check:
            cancel_check()
        stop = min(start + thickness, depth)
        low = max(0, start - halo) if thickness < depth else 0
        high = min(depth, stop + halo) if thickness < depth else depth
        stack = np.stack(
            [neutron[low:high] / scale[0], xray[low:high] / scale[1]], axis=-1
        ).astype(np.float64)
        try:
            smooth = denoise_tv_chambolle(stack, weight=weight, channel_axis=-1)
        except TypeError:                     # scikit-image before 0.19
            smooth = denoise_tv_chambolle(stack, weight=weight, multichannel=True)
        core = slice(start - low, stop - low)
        out_n[start:stop] = (smooth[core][..., 0] * scale[0]).astype(np.float32)
        out_x[start:stop] = (smooth[core][..., 1] * scale[1]).astype(np.float32)
    if bad_n.any():
        out_n[bad_n] = np.nan
    if bad_x.any():
        out_x[bad_x] = np.nan
    return out_n, out_x


class _Store:
    """Arrays in memory up to a budget, in a temporary folder beyond it."""

    def __init__(self, budget_gb: float) -> None:
        self.budget = float(budget_gb) * 1024 ** 3
        self.used = 0
        self.folder: Optional[str] = None
        self._count = 0

    def empty(self, shape, dtype=np.float32) -> np.ndarray:
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        if self.used + nbytes <= self.budget:
            self.used += nbytes
            return np.empty(shape, dtype=dtype)
        if self.folder is None:
            self.folder = tempfile.mkdtemp(prefix="bits4d_series_")
        self._count += 1
        path = os.path.join(self.folder, f"{self._count:04d}.npy")
        return np.lib.format.open_memmap(path, mode="w+", dtype=dtype,
                                         shape=tuple(shape))

    @property
    def on_disk(self) -> bool:
        return self.folder is not None

    def close(self) -> None:
        if self.folder is not None:
            shutil.rmtree(self.folder, ignore_errors=True)
            self.folder = None
        self.used = 0


class EvidenceVolumes:
    """The volumes the classes are defined on and scored against.

    With ``settings.neighbourhood`` these are the jointly denoised volumes,
    computed once per timepoint and kept; otherwise the volumes as loaded.
    The class definitions must come from the same volumes the scores do, so
    build the :class:`~model.likelihood.ClassLibrary` from :meth:`at`.
    """

    def __init__(self, dataset, settings: Optional[SeriesModelSettings] = None,
                 cancel_check=None) -> None:
        self.dataset = dataset
        self.settings = settings or SeriesModelSettings()
        self.cancel_check = cancel_check
        self._store = _Store(self.settings.memory_budget_gb)
        self._kept: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def at(self, timepoint: int) -> Tuple[np.ndarray, np.ndarray]:
        timepoint = int(timepoint)
        if not self.settings.neighbourhood:
            return self.dataset.get_volume_at_time(timepoint)
        if timepoint not in self._kept:
            neutron, xray = self.dataset.get_volume_at_time(timepoint)
            smooth_n, smooth_x = denoise_pair(
                neutron, xray, self.settings.denoise_weight,
                cancel_check=self.cancel_check,
            )
            kept_n = self._store.empty(smooth_n.shape)
            kept_x = self._store.empty(smooth_x.shape)
            kept_n[...] = smooth_n
            kept_x[...] = smooth_x
            self._kept[timepoint] = (kept_n, kept_x)
        return self._kept[timepoint]

    def close(self) -> None:
        self._kept.clear()
        self._store.close()


# ─────────────────────────────────────────────────────────────────────────────
# Per-voxel class scores
# ─────────────────────────────────────────────────────────────────────────────


def _log_gaussian(neutron, xray, mu, sigma):
    covariance = _regularise(sigma)
    determinant = float(np.linalg.det(covariance))
    if determinant <= 0 or not np.isfinite(determinant):
        return np.full(neutron.shape, -np.inf)
    inverse = np.linalg.inv(covariance)
    dn, dx = neutron - mu[0], xray - mu[1]
    quadratic = (inverse[0, 0] * dn * dn + 2.0 * inverse[0, 1] * dn * dx
                 + inverse[1, 1] * dx * dx)
    return -0.5 * (2.0 * _LOG_2PI + math.log(determinant) + quadratic)


def voxel_scores(neutron, xray, library: ClassLibrary) -> np.ndarray:
    """``[..., K]``: log density of every voxel under every class, plus the
    log of the class weight — what :func:`~model.likelihood.match_table`
    gives a histogram bin, evaluated at the voxel's own two values."""
    neutron = np.asarray(neutron, dtype=np.float64)
    xray = np.asarray(xray, dtype=np.float64)
    scores = np.empty(neutron.shape + (len(library),), dtype=np.float32)
    for k, material in enumerate(library):
        if material.components:
            parts = np.stack([
                math.log(max(weight, 1e-12)) + _log_gaussian(neutron, xray, mu, sigma)
                for weight, mu, sigma in material.components
            ])
            peak = np.max(parts, axis=0)
            safe = np.where(np.isfinite(peak), peak, 0.0)
            density = safe + np.log(np.sum(np.exp(parts - safe), axis=0))
            density = np.where(np.isfinite(peak), density, -np.inf)
        else:
            density = _log_gaussian(neutron, xray, material.mu, material.sigma)
        scores[..., k] = density + math.log(max(material.weight, 1e-12))
    return scores


def unclassified_score(neutron_edges, xray_edges, floor: float = 1e-4) -> float:
    """The Unclassified floor of :func:`~model.likelihood.match_table`: a
    uniform density over the histogram's range, weighted by *floor*."""
    area = float((neutron_edges[-1] - neutron_edges[0])
                 * (xray_edges[-1] - xray_edges[0]))
    return (-math.log(area) if area > 0 else 0.0) + math.log(max(floor, 1e-30))


# ─────────────────────────────────────────────────────────────────────────────
# 3 — mixed voxels at boundaries
# ─────────────────────────────────────────────────────────────────────────────


def presence(scores, floor: float, box=(3, 5, 5), share: float = 0.1):
    """Per class: where at least *share* of the surrounding box is that
    class when no mixture is read (best plain score, Unclassified included)."""
    first = np.argmax(scores, axis=-1)
    first[scores.max(axis=-1) < floor] = scores.shape[-1]
    return [
        ndimage.uniform_filter((first == k).astype(np.float32), size=box,
                               mode="nearest") >= share
        for k in range(scores.shape[-1])
    ]


def mixture_scores(neutron, xray, library: ClassLibrary, scores,
                   pairs: Sequence[Tuple[int, int]], penalty: float, near):
    """Raise each class's score to that of the best mixture it leads.

    A voxel between classes A and B is read as ``a·A + (1 − a)·B`` with *a*
    between ½ and 1. The spread is the mean of the two classes' spreads and
    the score is lowered by ``penalty · 2 · (1 − a)``: nothing at a pure
    voxel, *penalty* at an even mix. The voxel then counts for A.

    The mixture is read only where both classes are present nearby (*near*,
    from :func:`presence`) and it carries the weight of the smaller of the
    two. Without those two limits a large class takes a small one's voxels —
    and sometimes its whole interior — by way of a mixture; on the 100-cell
    validation that lost a class in about one cell in seven.
    """
    neutron = np.asarray(neutron, dtype=np.float64)
    xray = np.asarray(xray, dtype=np.float64)
    out = np.array(scores, dtype=np.float32, copy=True)
    materials = list(library)
    for a, b in pairs:
        first, second = materials[a], materials[b]
        both = near[a] & near[b]
        if not both.any():
            continue
        covariance = _regularise(0.5 * (first.sigma + second.sigma))
        inverse = np.linalg.inv(covariance)
        delta = first.mu - second.mu
        norm = float(delta @ inverse @ delta)
        if norm <= 0:
            continue
        dn, dx = neutron - second.mu[0], xray - second.mu[1]
        direction = inverse @ delta
        share = np.clip((dn * direction[0] + dx * direction[1]) / norm, 0.5, 1.0)
        rn, rx = dn - share * delta[0], dx - share * delta[1]
        quadratic = (inverse[0, 0] * rn * rn + 2.0 * inverse[0, 1] * rn * rx
                     + inverse[1, 1] * rx * rx)
        weight = min(first.weight, second.weight)
        mixed = (-0.5 * (2.0 * _LOG_2PI + math.log(np.linalg.det(covariance))
                         + quadratic)
                 + math.log(max(weight, 1e-12)) - penalty * 2.0 * (1.0 - share))
        mixed = np.where(both, mixed, -np.inf)
        np.maximum(out[..., a], mixed.astype(np.float32), out=out[..., a])
    return out


def touching_pairs(pairwise, n_classes: int, max_cost: float):
    """Ordered class pairs whose boundary exists (costs below the cap)."""
    if pairwise is None:
        return [(a, b) for a in range(n_classes) for b in range(n_classes) if a != b]
    return [(a, b) for a in range(n_classes) for b in range(n_classes)
            if a != b and pairwise[a, b] < max_cost - 1e-9]


def score_volume(neutron, xray, library: ClassLibrary, floor: float, out,
                 pairs: Sequence[Tuple[int, int]] = (),
                 settings: Optional[SeriesModelSettings] = None,
                 valid=None, chunk_voxels: int = SCORE_CHUNK_VOXELS,
                 cancel_check=None):
    """Fill *out* ``[Z, Y, X, K + 1]`` with one volume's class scores.

    Classes first, Unclassified last. Worked through in z-chunks (with one
    slice of padding, which is what :func:`presence` needs) so the
    temporaries stay small; the result does not depend on the chunking.
    Voxels that are not measurements (*valid* false, or not finite) get 0
    for every state: no evidence either way.
    """
    settings = settings or SeriesModelSettings()
    depth = neutron.shape[0]
    n_classes = len(library)
    per_slice = int(np.prod(neutron.shape[1:]))
    step = max(1, int(chunk_voxels // max(per_slice, 1)))
    pad = (settings.presence_box[0] // 2) if pairs else 0
    for start in range(0, depth, step):
        if cancel_check:
            cancel_check()
        stop = min(start + step, depth)
        low, high = max(0, start - pad), min(depth, stop + pad)
        part_n = np.array(neutron[low:high], dtype=np.float64)
        part_x = np.array(xray[low:high], dtype=np.float64)
        bad = ~(np.isfinite(part_n) & np.isfinite(part_x))
        if valid is not None:
            bad |= ~np.asarray(valid[low:high], dtype=bool)
        part_n[bad] = 0.0
        part_x[bad] = 0.0
        current = voxel_scores(part_n, part_x, library)
        if pairs:
            current[bad] = IMPOSSIBLE          # not "present" for anyone
            near = presence(current, floor, settings.presence_box,
                            settings.presence_share)
            current = mixture_scores(part_n, part_x, library, current, pairs,
                                     settings.mixture_penalty, near)
        core = slice(start - low, stop - low)
        block = np.empty((stop - start,) + neutron.shape[1:] + (n_classes + 1,),
                         dtype=np.float32)
        block[..., :n_classes] = current[core]
        block[..., n_classes] = floor
        block[bad[core]] = 0.0
        out[start:stop] = block
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 4 — boundaries of a class that forms during the series
# ─────────────────────────────────────────────────────────────────────────────


def reprice_new_classes(cost, new: Sequence[int], max_cost: float) -> np.ndarray:
    """Price the boundaries of the classes in *new* like those that exist.

    *cost* is the ``K × K`` matrix learned at the reference. A class with no
    voxels there touches nothing, so all its boundaries sit at *max_cost* —
    the price of a boundary never seen, which makes the class the most
    expensive one to place anywhere. They are set to the median cost of the
    boundaries between the other classes that do exist (half the cap when
    there is none).
    """
    cost = np.array(cost, dtype=np.float64, copy=True)
    size = cost.shape[0]
    new = [int(k) for k in new]
    known = [k for k in range(size) if k not in new]
    if not new or len(known) < 2:
        return cost
    block = cost[np.ix_(known, known)]
    block = block[~np.eye(len(known), dtype=bool)]
    existing = block[block < max_cost - 1e-9]
    price = float(np.median(existing)) if existing.size else 0.5 * max_cost
    for k in new:
        cost[k, :] = price
        cost[:, k] = price
        cost[k, k] = 0.0
    return cost


def fill_unlabelled(labels, known) -> np.ndarray:
    """Give every voxel outside *known* the label of the nearest voxel inside.

    The boundary costs are learned from which classes touch in a label
    volume of the reference. A voxel that belongs to no region counts there
    as class 0, so a seam of unlabelled voxels between two materials — which
    is what a mixed boundary looks like once the classes are narrow — makes
    both of them touch class 0 and never each other. Filling the seam from
    its nearest neighbours restores the contact.
    """
    labels = np.asarray(labels)
    known = np.asarray(known, dtype=bool)
    if known.all() or not known.any():
        return labels.copy()
    nearest = ndimage.distance_transform_edt(~known, return_distances=False,
                                             return_indices=True)
    return labels[tuple(nearest)]


# ─────────────────────────────────────────────────────────────────────────────
# 1 — time
# ─────────────────────────────────────────────────────────────────────────────


def as_held(held) -> List[Tuple[str, int, np.ndarray]]:
    """*held* as a list of ``(name, timepoint, mask)``.

    Accepts that list, or ``{name: [(timepoint, mask), ...]}``.
    """
    if not held:
        return []
    if isinstance(held, dict):
        held = [(name, timepoint, mask)
                for name, entries in held.items()
                for timepoint, mask in entries]
    return [(name, int(timepoint), np.asarray(mask, dtype=bool))
            for name, timepoint, mask in held]


def hold_state(scores, state: int, mask) -> None:
    """Leave only *state* possible in the voxels of *mask*, in place.

    *scores* is one timepoint, ``[Z, Y, X, K + 1]``. The state keeps its own
    score; every other one becomes :data:`IMPOSSIBLE`.
    """
    mask = np.asarray(mask, dtype=bool)
    for z in np.flatnonzero(mask.any(axis=(1, 2))):
        plane, rows = scores[z], mask[z]
        kept = np.array(plane[rows, state])
        plane[rows] = IMPOSSIBLE
        plane[rows, state] = kept


def hold_timepoint(scores, names: Sequence[str], held, timepoint: int,
                   valid=None, skip: Sequence[str] = ()) -> List[dict]:
    """Keep the segmentations made at *timepoint*, in place.

    A voxel segmented as two materials at one timepoint is kept as neither.
    Materials in *skip* are not kept here. Returns one record per
    segmentation: ``{"name", "timepoint", "voxels", "dropped"}``, where
    *dropped* counts the voxels that could not be kept (claimed twice, or
    outside the usable data).
    """
    here = [(name, mask) for name, at, mask in held
            if int(at) == int(timepoint) and name in names]
    if not here:
        return []
    claims = np.zeros(here[0][1].shape, dtype=np.uint8)
    for _name, mask in here:
        claims += mask
    usable = claims == 1
    if valid is not None:
        usable &= np.asarray(valid, dtype=bool)
    records = []
    for name, mask in here:
        keep = mask & usable
        if name in skip:
            keep = np.zeros_like(keep)
        hold_state(scores, list(names).index(name), keep)
        records.append({
            "name": name, "timepoint": int(timepoint),
            "voxels": int(np.count_nonzero(keep)),
            "dropped": int(np.count_nonzero(mask) - np.count_nonzero(keep)),
        })
    return records


def transition_matrix(names: Sequence[str], controls: Sequence[str],
                      absorbing: Sequence[str], leave: float) -> np.ndarray:
    """``log P(state at t+1 | state at t)``; the last state is Unclassified.

    A control never changes. A class in *absorbing* (one that forms during
    the series) can be entered and is not left. Every other state stays with
    probability ``1 − leave`` and otherwise moves, with equal probability,
    to any other state that is not a control.
    """
    size = len(names) + 1
    matrix = np.zeros((size, size))
    free = [k for k, name in enumerate(names) if name not in controls] + [size - 1]
    for i in range(size):
        name = names[i] if i < size - 1 else None
        if name in controls or name in absorbing:
            matrix[i, i] = 1.0
            continue
        targets = [j for j in free if j != i]
        matrix[i, i] = 1.0 - leave if targets else 1.0
        for j in targets:
            matrix[i, j] = leave / len(targets)
    with np.errstate(divide="ignore"):
        return np.log(matrix)


def _log_sum(values, log_weights):
    """``log Σ_i exp(values[..., i] + log_weights[i])`` over finite weights."""
    use = np.isfinite(log_weights)
    if not use.any():
        return np.full(values.shape[:-1], IMPOSSIBLE, dtype=values.dtype)
    stacked = values[..., use] + log_weights[use].astype(values.dtype)
    peak = stacked.max(axis=-1)
    return peak + np.log(np.exp(stacked - peak[..., np.newaxis]).sum(axis=-1))


def temporal_marginals(scores, log_transition,
                       absent: Sequence[Tuple[int, int]] = ()) -> np.ndarray:
    """Forward–backward over the series, for every voxel at once.

    *scores* is ``[T, ..., K + 1]`` and is used up; the result, of the same
    shape, is ``log P(state at t | the whole series)`` and stands in for the
    score. *absent* lists ``(timepoint index, state)`` pairs that cannot be
    occupied. The first timepoint starts from equal probabilities.
    """
    steps, size = scores.shape[0], scores.shape[-1]
    for index, state in absent:
        scores[index][..., state] = IMPOSSIBLE
    forward = np.empty_like(scores)
    forward[0] = scores[0] - np.log(size)
    for t in range(1, steps):
        for j in range(size):
            forward[t][..., j] = (
                _log_sum(forward[t - 1], log_transition[:, j]) + scores[t][..., j]
            )
    # The backward pass, added to the forward one a timepoint at a time
    backward = np.zeros_like(scores[0])
    for t in range(steps - 1, -1, -1):
        if t < steps - 1:
            carried = backward + scores[t + 1]
            backward = np.stack(
                [_log_sum(carried, log_transition[i, :]) for i in range(size)],
                axis=-1,
            )
            del carried
        forward[t] += backward
        peak = forward[t].max(axis=-1, keepdims=True)
        forward[t] -= peak + np.log(
            np.exp(forward[t] - peak).sum(axis=-1, keepdims=True)
        )
    return forward


def temporal_pass(evidence: Sequence[np.ndarray], log_transition,
                  absent: Sequence[Tuple[int, int]] = (),
                  block_bytes: int = TIME_BLOCK_BYTES,
                  progress_callback=None, cancel_check=None) -> None:
    """:func:`temporal_marginals` over per-timepoint arrays, in place.

    The voxels are independent of each other here, so the volume is worked
    through in z-blocks and the result does not depend on the block size.
    """
    steps = len(evidence)
    depth = evidence[0].shape[0]
    per_slice = int(np.prod(evidence[0].shape[1:])) * 4
    # scores, forward and one backward slice are held at once
    thickness = max(1, int(block_bytes // max(steps * per_slice * 3, 1)))
    for start in range(0, depth, thickness):
        if cancel_check:
            cancel_check()
        stop = min(start + thickness, depth)
        block = np.stack([np.asarray(e[start:stop], dtype=np.float32)
                          for e in evidence])
        block = temporal_marginals(block, log_transition, absent)
        for index, target in enumerate(evidence):
            target[start:stop] = block[index]
        if progress_callback:
            progress_callback(int(100 * stop / depth),
                              "Following each voxel through the series")


def _settled(trace, voxels: int, tolerance: float = 1e-4) -> bool:
    """Did the spatial pass settle, judged per voxel?

    The spatial pass reports a run as cycling when its total cost rises by
    more than a ten-thousandth of that cost between two sweeps. With scores
    per histogram bin the cost is several units per voxel, so that allows a
    rise of about ``1e-4`` per voxel. The scores here are normalised over
    the series (they sum to one per voxel), the cost of a good labelling is
    close to zero, and the same rule would call a rise worth one or two
    voxels a cycle. The allowance is therefore ``1e-4`` per voxel directly.
    """
    values = [value for value in (trace or []) if np.isfinite(value)]
    for previous, current in zip(values, values[1:]):
        if current > previous + tolerance * max(abs(previous), float(voxels), 1.0):
            return False
    return True


# ─────────────────────────────────────────────────────────────────────────────
# The segmenter
# ─────────────────────────────────────────────────────────────────────────────


class SeriesSegmenter(LockedSegmenter):
    """Locked mode with the series model.

    Use it like :class:`~model.locked.LockedSegmenter`, with two extra
    steps::

        volumes = EvidenceVolumes(dataset, settings)
        library = ClassLibrary.from_sources(
            {name: (*volumes.at(t), mask, valid, t), ...}, inert=[...])
        segmenter = SeriesSegmenter(library, prior, volumes, settings)
        segmenter.set_grid(neutron_edges, xray_edges)
        segmenter.learn_boundaries(reference_labels, reference=reference)
        segmenter.prepare(dataset, reference=reference)
        strength, sweep = segmenter.auto_smoothing(
            neutron_ref, xray_ref, timepoint=reference, extra_volumes=[...])
        outcome = segmenter.segment_series(dataset, beta=strength)
        segmenter.close()

    :meth:`prepare` computes every timepoint's class scores; after it,
    :meth:`segment_timepoint` reads them by timepoint number, so the
    *timepoint* argument must be the real one everywhere (including in
    ``auto_smoothing``, which defaults to 0).
    """

    def __init__(self, library: ClassLibrary, prior=None,
                 volumes: Optional[EvidenceVolumes] = None,
                 settings: Optional[SeriesModelSettings] = None,
                 **kwargs) -> None:
        super().__init__(library, prior=prior, **kwargs)
        self.settings = settings or (volumes.settings if volumes is not None
                                     else SeriesModelSettings())
        self.volumes = volumes
        self.reference = 0
        #: Whether the last :meth:`prepare` read the series through time
        self.time_model_used = False
        #: What the last :meth:`prepare` kept of the user's segmentations
        self.held_report: List[dict] = []
        self.usable_voxels = 0
        self._evidence: Dict[int, np.ndarray] = {}
        self._store = _Store(self.settings.memory_budget_gb)

    # ── bookkeeping ──────────────────────────────────────────────────────
    def new_classes(self, reference: Optional[int] = None) -> List[str]:
        """Classes with no region at the reference timepoint."""
        reference = self.reference if reference is None else int(reference)
        return [m.name for m in self.library
                if m.defined_at is not None and int(m.defined_at) != reference]

    def estimate_bytes(self, shape, timepoints: int) -> int:
        """Storage :meth:`prepare` needs for *timepoints* volumes of *shape*."""
        voxels = int(np.prod(shape[-3:]))
        per_timepoint = 4 * (len(self.library) + 1)
        if self.settings.neighbourhood:
            per_timepoint += 8
        return voxels * per_timepoint * int(timepoints)

    @property
    def on_disk(self) -> bool:
        return self._store.on_disk or (
            self.volumes is not None and self.volumes._store.on_disk)

    def close(self) -> None:
        """Release the scores (and the temporary folder, if one was used)."""
        self._evidence.clear()
        self._store.close()
        if self.volumes is not None:
            self.volumes.close()

    # ── setup ────────────────────────────────────────────────────────────
    def learn_boundaries(self, label_volume, valid_mask=None,
                         reference: Optional[int] = None):
        """Boundary costs from the reference labels, new classes re-priced."""
        if reference is not None:
            self.reference = int(reference)
        if self.prior is None:
            return None
        learned = self.prior.fit_pairwise_from_labels(
            np.maximum(np.asarray(label_volume), 0),
            n_classes=len(self.library),
            valid_mask=valid_mask,
            class_names=self.library.names,
        )
        if self.settings.reprice:
            new = [self.library.index_of(name) for name in self.new_classes()]
            learned = reprice_new_classes(learned, new, self.prior.max_cost)
        self.prior.pairwise = _with_unclassified_row(learned)
        self.prior.class_names = list(self.library.names) + ["Unclassified"]
        return self.prior.pairwise

    def first_pass_labels(self, dataset, timepoint: Optional[int] = None):
        """Class index per voxel from the plain scores of one timepoint.

        No mixtures, no time, no smoothing. Unclassified voxels and voxels
        that are not measurements take the class of the nearest classified
        voxel (:func:`fill_unlabelled`). For learning the boundary costs
        when there is no label volume of the reference to learn them from.
        """
        if self.neutron_edges is None:
            raise RuntimeError("Call set_grid() first")
        timepoint = self.reference if timepoint is None else int(timepoint)
        neutron, xray = dataset.get_volume_at_time(timepoint)
        valid = build_valid_mask(neutron, xray, self.validity_policy)
        evidence_n, evidence_x = self._evidence_volumes(dataset, timepoint)
        floor = unclassified_score(self.neutron_edges, self.xray_edges,
                                   self.unclassified_floor)
        scores = np.empty(tuple(neutron.shape) + (len(self.library) + 1,),
                          dtype=np.float32)
        score_volume(evidence_n, evidence_x, self.library, floor, scores,
                     valid=valid)
        labels = np.argmax(scores, axis=-1).astype(np.int32)
        return fill_unlabelled(labels, (labels < len(self.library)) & valid)

    def _evidence_volumes(self, dataset, timepoint):
        if self.volumes is not None:
            return self.volumes.at(timepoint)
        if self.settings.neighbourhood:
            raise RuntimeError(
                "The class definitions and the scores must come from the same "
                "denoised volumes: pass the EvidenceVolumes the library was "
                "built from."
            )
        return dataset.get_volume_at_time(timepoint)

    def prepare(self, dataset, reference: Optional[int] = None,
                timepoints: Optional[Sequence[int]] = None,
                progress_callback=None, cancel_check=None, held=None) -> None:
        """Compute the class scores of *timepoints* (default: all).

        The time model needs the whole series; when only some timepoints
        are asked for (a preview), each is read on its own and
        ``time_model_used`` is False.

        *held* lists the segmentations to keep, ``(name, timepoint, mask)``
        each (or ``{name: [(timepoint, mask), ...]}``): in those voxels only
        that material is possible at that timepoint. What was kept is in
        ``held_report`` afterwards.
        """
        if self.neutron_edges is None:
            raise RuntimeError("Call set_grid() before prepare()")
        if reference is not None:
            self.reference = int(reference)
        count = int(dataset.num_timepoints)
        wanted = (list(range(count)) if timepoints is None
                  else sorted(set(int(t) for t in timepoints)))
        whole = wanted == list(range(count))
        self.time_model_used = bool(self.settings.time and whole and count > 1)

        self._evidence.clear()
        self._store.close()
        self._store = _Store(self.settings.memory_budget_gb)
        names = list(self.library.names)
        held = as_held(held)
        self.held_report, self.usable_voxels = [], 0
        # A class that is absent at the reference cannot be kept there
        absent_names = (self.new_classes()
                        if self.time_model_used
                        and self.settings.absent_at_reference else [])
        floor = unclassified_score(self.neutron_edges, self.xray_edges,
                                   self.unclassified_floor)
        pairs = []
        if self.settings.mixtures:
            pairs = touching_pairs(
                None if self.prior is None else self.prior.pairwise,
                len(names),
                self.prior.max_cost if self.prior is not None else np.inf,
            )
        share = 60 if self.time_model_used else 100
        for position, timepoint in enumerate(wanted):
            if cancel_check:
                cancel_check()
            if progress_callback:
                progress_callback(int(share * position / len(wanted)),
                                  f"Reading timepoint {timepoint + 1}")
            neutron, xray = dataset.get_volume_at_time(timepoint)
            valid = build_valid_mask(neutron, xray, self.validity_policy)
            evidence_n, evidence_x = self._evidence_volumes(dataset, timepoint)
            target = self._store.empty(tuple(neutron.shape) + (len(names) + 1,))
            score_volume(evidence_n, evidence_x, self.library, floor, target,
                         pairs=pairs, settings=self.settings, valid=valid,
                         cancel_check=cancel_check)
            self.usable_voxels += int(np.count_nonzero(valid))
            self.held_report += hold_timepoint(
                target, names, held, timepoint, valid=valid,
                skip=absent_names if timepoint == self.reference else ())
            self._evidence[timepoint] = target

        if self.time_model_used:
            new = self.new_classes()
            absorbing = [m.name for m in self.library
                         if m.name in new and int(m.defined_at) > self.reference]
            absent = ([(self.reference, names.index(name)) for name in new]
                      if self.settings.absent_at_reference else [])
            log_transition = transition_matrix(
                names, self.library.inert_names, absorbing, self.settings.leave)

            def time_progress(value, message):
                if progress_callback:
                    progress_callback(share + int((100 - share) * value / 100),
                                      message)

            temporal_pass([self._evidence[t] for t in range(count)],
                          log_transition, absent,
                          progress_callback=time_progress,
                          cancel_check=cancel_check)
        if progress_callback:
            progress_callback(100, "Class scores ready")

    # ── one timepoint ────────────────────────────────────────────────────
    def _match_table_for(self, neutron_volume, xray_volume, valid):
        return None                            # scores are per voxel here

    def segment_timepoint(self, neutron_volume, xray_volume, timepoint: int = 0,
                          beta: Optional[float] = None, table=None,
                          cancel_check=None):
        """Segment one timepoint from the scores :meth:`prepare` computed."""
        timepoint = int(timepoint)
        if timepoint not in self._evidence:
            raise RuntimeError(
                f"Timepoint {timepoint} has no class scores yet: call "
                f"prepare() first (and pass the real timepoint number)."
            )
        scores = self._evidence[timepoint]
        if tuple(scores.shape[:3]) != tuple(np.shape(neutron_volume)):
            raise ValueError("The volume does not match the prepared scores")
        valid = build_valid_mask(neutron_volume, xray_volume,
                                 self.validity_policy)
        n_classes = len(self.library)

        if self.prior is None or beta == 0.0 or (
            beta is None and self.prior.beta == 0.0
        ):
            per_voxel = np.empty(scores.shape[:3], dtype=np.int32)
            step = max(1, int(SCORE_CHUNK_VOXELS
                              // max(int(np.prod(scores.shape[1:3])), 1)))
            for start in range(0, scores.shape[0], step):
                per_voxel[start:start + step] = np.argmax(
                    scores[start:start + step], axis=-1)
            refinement = None
        else:
            evidence_n, evidence_x = (
                self.volumes.at(timepoint) if self.volumes is not None
                else (neutron_volume, xray_volume)
            )
            original_beta = self.prior.beta
            if beta is not None:
                self.prior.beta = float(beta)
            try:
                per_voxel, refinement = self.prior.refine(
                    scores, neutron=evidence_n, xray=evidence_x,
                    valid_mask=valid, cancel_check=cancel_check,
                )
            finally:
                self.prior.beta = original_beta
            per_voxel = np.where(per_voxel < 0, n_classes, per_voxel)
            if refinement is not None and not refinement.monotone:
                refinement.monotone = _settled(refinement.energy_trace,
                                               int(np.count_nonzero(valid)))

        return self._timepoint_result(
            per_voxel, valid, refinement, neutron_volume, xray_volume,
            timepoint,
        )

    # ── the series ───────────────────────────────────────────────────────
    def segment_series(self, dataset, timepoints: Optional[Sequence[int]] = None,
                       beta: Optional[float] = None, progress_callback=None,
                       cancel_check=None, enforce_guards: bool = True,
                       held=None):
        """Segment every timepoint; :meth:`prepare` is run if it was not.

        *held* is passed to :meth:`prepare` in that case.
        """
        indices = (list(range(dataset.num_timepoints)) if timepoints is None
                   else list(timepoints))
        if any(int(t) not in self._evidence for t in indices):
            self.prepare(dataset, timepoints=timepoints,
                         cancel_check=cancel_check, held=held)
        outcome = super().segment_series(
            dataset, timepoints=timepoints, beta=beta,
            progress_callback=progress_callback, cancel_check=cancel_check,
            enforce_guards=enforce_guards,
        )
        outcome.mode = "locked, series model"
        outcome.series_model = {
            "settings": self.settings,
            "time_model": self.time_model_used,
            "reference": self.reference,
            "new_classes": [
                (m.name, int(m.defined_at)) for m in self.library
                if m.name in self.new_classes()
            ],
            "held": list(self.held_report),
            "held_share": (
                sum(entry["voxels"] for entry in self.held_report)
                / self.usable_voxels if self.usable_voxels else 0.0
            ),
        }
        return outcome


# ─────────────────────────────────────────────────────────────────────────────
# The whole run, as the application does it
# ─────────────────────────────────────────────────────────────────────────────


def run_series_model(
    dataset,
    definitions: Dict[str, Tuple[int, np.ndarray]],
    reference: int,
    neutron_edges,
    xray_edges,
    settings: Optional[SeriesModelSettings] = None,
    reference_masks: Optional[Dict[str, np.ndarray]] = None,
    controls: Sequence[str] = (),
    prior=None,
    smoothing="auto",
    timepoints: Optional[Sequence[int]] = None,
    max_components: int = 1,
    bins: int = 256,
    amend_library=None,
    check_alignment: bool = True,
    progress_callback=None,
    cancel_check=None,
    held=None,
    check_timepoints: Sequence[int] = (),
):
    """Locked mode with the series model, from definitions to result.

    *definitions* is ``{name: (timepoint, mask)}``: each material and the
    timepoint its region was drawn at. *reference_masks* (default: the
    definitions made at *reference*) is the label volume the boundary costs
    are learned from. *smoothing* is ``"auto"`` or a strength.
    *amend_library* may replace the class library before it is used (the
    application adds the materials predicted from attenuation coefficients
    there). With *timepoints* a subset is segmented, each timepoint on its
    own. *held* lists the user's segmentations to keep, ``(name, timepoint,
    mask)`` each (see :meth:`SeriesSegmenter.prepare`); a material may
    appear at several timepoints, and need not be held where it is defined.
    *check_timepoints* are further timepoints for the smoothing search to
    check its guards on (where a phase was first segmented and is thin).

    Returns ``(segmenter, outcome, library)``. ``outcome.series_model``
    records what ran, including — when each voxel was followed through the
    series and *check_alignment* is set — how far every timepoint sits from
    the reference (``"alignment"``), for the health check.
    """
    import warnings

    from model.locked import smoothing_check_timepoints
    from model.spatial_prior import ROIDerivedMRF

    settings = settings or SeriesModelSettings()

    def report(value, message):
        if progress_callback:
            progress_callback(int(value), message)

    report(1, "Reading the materials you defined...")
    volumes = EvidenceVolumes(dataset, settings, cancel_check=cancel_check)
    segmenter = None
    try:
        neutron_reference, xray_reference = dataset.get_volume_at_time(reference)
        valid_reference = build_valid_mask(neutron_reference, xray_reference)
        sources = {}
        valid_at = {int(reference): valid_reference}
        for name, (timepoint, mask) in definitions.items():
            timepoint = int(timepoint)
            if timepoint not in valid_at:
                valid_at[timepoint] = build_valid_mask(
                    *dataset.get_volume_at_time(timepoint))
            sources[name] = tuple(volumes.at(timepoint)) + (
                np.asarray(mask, dtype=bool), valid_at[timepoint], timepoint)
        with warnings.catch_warnings():
            # Dropped classes are reported in the health check instead
            warnings.simplefilter("ignore")
            library = ClassLibrary.from_sources(
                sources, inert=[name for name in controls if name in sources],
                max_components=max_components,
            )
        if amend_library is not None:
            library = amend_library(library, sources)

        if prior is None:
            prior = ROIDerivedMRF(beta=1.0, n_sweeps=6)
        segmenter = SeriesSegmenter(library, prior, volumes, settings, bins=bins)
        segmenter.set_grid(neutron_edges, xray_edges)

        if reference_masks is None:
            reference_masks = {
                name: mask for name, (timepoint, mask) in definitions.items()
                if int(timepoint) == int(reference)
            }
        labels = np.zeros(valid_reference.shape, dtype=np.int32)
        known = np.zeros(valid_reference.shape, dtype=bool)
        for index, name in enumerate(library.names):
            if name in reference_masks:
                mask = np.asarray(reference_masks[name], dtype=bool)
                labels[mask] = index
                known |= mask
        if settings.fill_seams:
            labels = fill_unlabelled(labels, known & valid_reference)
        segmenter.learn_boundaries(labels, valid_mask=valid_reference,
                                   reference=reference)

        held = [entry for entry in as_held(held) if entry[0] in library.names]
        segmenter.prepare(
            dataset, reference=reference, timepoints=timepoints,
            progress_callback=lambda v, m: report(5 + 0.35 * v, m),
            cancel_check=cancel_check, held=held,
        )

        indices = (list(range(dataset.num_timepoints)) if timepoints is None
                   else [int(t) for t in timepoints])
        sweep = None
        if smoothing == "auto":
            report(40, "Choosing the smoothing strength...")
            # A phase that forms later is thin where it was first segmented
            first_held = {}
            for name, timepoint, _mask in held:
                if name in segmenter.new_classes():
                    first_held[name] = min(timepoint,
                                           first_held.get(name, timepoint))
            checked = [
                t for t in smoothing_check_timepoints(
                    dataset.num_timepoints, reference,
                    sorted(first_held.values())
                    + [int(t) for t in check_timepoints]
                    + [t for t, _mask in definitions.values()])
                if t in indices
            ] or indices[:1]
            first = checked[0]
            strength, sweep = segmenter.auto_smoothing(
                *dataset.get_volume_at_time(first), timepoint=first,
                progress_callback=lambda v, m: report(40 + 0.25 * v, m),
                cancel_check=cancel_check,
                extra_volumes=[
                    tuple(dataset.get_volume_at_time(t)) + (t,)
                    for t in checked[1:]
                ],
            )
        else:
            strength = float(smoothing)

        outcome = segmenter.segment_series(
            dataset, timepoints=timepoints, beta=strength,
            progress_callback=lambda v, m: report(65 + 0.3 * v, m),
            cancel_check=cancel_check, enforce_guards=False,
        )
        outcome.smoothing_sweep = sweep
        outcome.smoothing_report = (
            segmenter.last_smoothing_report if sweep is not None else None
        )

        if check_alignment and segmenter.time_model_used:
            report(96, "Checking that the timepoints line up...")
            try:
                from model.registration import series_displacement
                outcome.series_model["alignment"] = series_displacement(
                    dataset, reference=reference, cancel_check=cancel_check)
            except RuntimeError:               # scikit-image missing
                outcome.series_model["alignment"] = None
        return segmenter, outcome, library
    finally:
        # The scores are only needed while segmenting
        if segmenter is not None:
            segmenter.close()
        else:
            volumes.close()
