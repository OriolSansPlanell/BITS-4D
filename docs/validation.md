# Validation

Every number on this page is produced by

```bash
python -m validation.run          # ~7 min on 4 cores; tables → validation/results/
python -m validation.scaling      # time and memory of the spatial pass
```

with the default arguments (seed 0). `validation/results/` holds the CSVs of
the run quoted here. Nothing on this page comes from data that is not in the
repository. Claims made elsewhere about the battery series BiTS was developed
on (26 timepoints, not distributed) are labelled as such where they appear,
and are not relied on here.

## The phantom

`validation/phantom.py` builds a 4-D cell with **exact labels**: air around
a cylindrical aluminium casing (wall 3–4 voxels), filled with electrolyte,
holding a lithium electrode slab. A **reaction product** grows on the
electrode's electrolyte-facing side, consuming lithium: **absent at T0**, one
voxel thick at T1, one more voxel each step. The default is 6 timepoints of
12 × 64 × 64 voxels.

| class | neutron | X-ray |
|---|---|---|
| Air | 400 | 300 |
| Aluminium | 700 | 1500 |
| Electrolyte | 1100 | 700 |
| Lithium | 1700 | 450 |
| Product | 1350 | 1000 |

The measured volumes are made as a scanner makes them: the ideal map is
blurred (Gaussian σ = 0.8 voxel — partial volume at every interface) and
Gaussian noise is added (σ = 60 per channel by default, one sixth of the
closest class spacing). Scenarios add X-ray gain drift, beam-hardening-like
cupping, an X-ray/neutron offset, structure along z, or a second state of
lithium.

**Regions.** Every method that needs user input gets the same thing a careful
user would draw: each class's true mask, eroded by one voxel so the region
stays clear of the partial-volume rim. A class thinner than three voxels
therefore has an empty region — the product at T0 and T1.

**Scoring.** Dice per class per timepoint, averaged over the series. A class
correctly absent (the product at T0) scores 1; predicting any voxel of it
there scores 0, so the product's mean over 6 timepoints is at most 0.83 for a
method that puts even a few voxels of it at T0 — every method here does.

## 1. Against other methods

| method | Air | Aluminium | Electrolyte | Lithium | Product | mean |
|---|---|---|---|---|---|---|
| **BiTS (locked, auto smoothing)** | 0.975 | 0.941 | 0.994 | 0.983 | **0.788** | **0.936** |
| Pixel classifier (random forest, ilastik features) | 0.985 | 0.932 | 0.969 | 0.915 | 0.726 | 0.905 |
| Random walker (seeded with the regions) | **0.999** | **0.994** | 0.995 | 0.866 | 0.506 | 0.872 |
| K-means per timepoint\* | 0.966 | 0.958 | 0.977 | 0.975 | 0.315 | 0.838 |
| Multi-Otsu (neutron) | 0.978 | 0.919 | 0.775 | 0.922 | 0.254 | 0.769 |
| GMM per timepoint\* | 0.937 | 0.855 | 0.975 | 0.587 | 0.234 | 0.718 |
| Multi-Otsu (X-ray) | 0.898 | 0.829 | 0.769 | 0.355 | 0.259 | 0.622 |
| Otsu (neutron, 2 classes) | 0.825 | 0.000 | 0.876 | 0.000 | 0.167 | 0.373 |

\* Unsupervised: clusters are named by Hungarian matching against the truth —
the most favourable naming possible, so these rows are **upper bounds**. In
use the naming is manual and can be worse.

Reading it honestly:

- BiTS has the best mean, but **not the best on every class**. The random
  walker is better on the thick, well-separated phases (air, casing), where
  its edge-following excels; BiTS loses a few percent there to its
  Unclassified label (3.8% of voxels — partial-volume voxels that match no
  class well) and to the casing's partial-volume rim.
- **The advantage is on the thin, growing phase** (product 0.79 vs 0.73 for
  the random forest, 0.51 for the random walker) and on lithium, whose
  signature it shares partly with the product's. Both are where the
  bivariate signature matters and spatial context does not help.
- The random forest uses the same regions with spatial features; it is the
  strongest baseline and within 0.03 of BiTS.
- Over five noise realisations (`seeds` scenario) the mean Dice is
  0.932 ± 0.007 for BiTS (range 0.919–0.937), 0.906 ± 0.002 for the random
  forest and 0.872 ± 0.000 for the random walker; on the product
  0.775 ± 0.017, 0.735 ± 0.012 and 0.505 ± 0.001. The ranking holds at every
  seed; BiTS varies most, through the automatic smoothing choice.
- **Not included: a U-Net** or other deep network. Training one needs
  labelled volumes, which is exactly what this setting does not have; one
  trained on the regions alone would be a pixel classifier with more
  parameters. A comparison against a network trained on fully annotated
  volumes would answer a different question.

## 2. Noise

| noise σ | BiTS | random forest | random walker | BiTS unclassified |
|---|---|---|---|---|
| 40 | 0.886 | **0.919** | 0.874 | 10.8% |
| 60 | **0.936** | 0.905 | 0.872 | 3.8% |
| 90 | **0.915** | 0.903 | 0.865 | 0.9% |
| 120 | 0.868 | **0.892** | 0.856 | 0.1% |

**BiTS is not best at every noise level, and not monotone in noise.** At low
noise the class clouds are narrow and the partial-volume voxels between them
(blur 0.8 voxel) match no class: 10.8% of voxels end Unclassified and count
as errors. That is by design — a voxel that is 40% lithium has no correct
single label — but it costs Dice, and a method that must assign every voxel
scores higher. The *mixed boundaries* option reports those voxels as
fractions instead; it is not scored here. At high noise the random forest's
smoothed features win on the product.

## 3. Smoothing strength

Mean Dice against a fixed strength β, and what *Auto* chose:

| β | 0 | 0.5 | 1 | 2 | 4 | 8 | 16 | 32 | auto |
|---|---|---|---|---|---|---|---|---|---|
| σ = 60 | 0.922 | 0.929 | 0.932 | 0.934 | 0.936 | 0.936 | 0.937 | 0.937 | 0.936 (β = 8) |
| σ = 90 | 0.909 | 0.919 | 0.924 | 0.928 | 0.929 | 0.930 | 0.931 | 0.932 | 0.915 (β = 0.25) |

- Accuracy is **flat from β ≈ 4 upwards**, so the choice is not fragile.
  At σ = 60 Auto stops at β = 8 because the next value changes only 0.15% of
  labels ("labels settled"); it no longer runs to the top of the grid.
- At σ = 90 the **thin-sheet guard** stops it at β = 0.25: stronger smoothing
  erodes the one-voxel product layer at T1 (product Dice at T1 0.50 at
  β = 0.25, 0.42 at β = 32) while improving the thicker layer later. The
  guard is deliberately conservative — it protects a phase that is just
  forming at a cost of 0.017 mean Dice here. Set the strength by hand if the
  thin stage is not of interest.

## 4. A phase absent at T0

| product defined | product | mean |
|---|---|---|
| at T0 only (region empty → no class) | 0.167 | 0.803 |
| **where it exists** (first timepoint its eroded region has voxels, T3) | **0.788** | **0.936** |

Previously a class with an empty region was dropped without a word; it is now
defined at its own timepoint, or reported as a health-check failure if it
cannot be defined at all (`tests/test_smoothing_and_class_birth.py`).

## 5. Instrument drift

X-ray gain drifting by a fixed fraction per timepoint (8 timepoints):

| gain drift per step | locked | adaptive, frozen | adaptive, anchored |
|---|---|---|---|
| 0 | **0.939** | 0.714 | 0.733 |
| +3% | **0.894** | 0.720 | 0.742 |
| +6% | **0.792** | 0.715 | 0.739 |

- **Locked mode is not drift-proof**: it loses 0.15 mean Dice at 6% per step,
  as designed — it assumes fixed class positions, and its health check
  reports the resulting unmatched voxels as drift rather than hiding them.
- The adaptive modes score lower overall on this phantom: they cannot define
  a class after T0 (product ≈ 0.125) and lose lithium to the product.
  Anchored drift tracking beats frozen boundaries by 0.02–0.03 at every
  drift level.
- The collapse described in `docs/v17_plan_evaluation.md` — a frozen
  boundary losing air entirely from the third timepoint — is reproduced on
  its own synthetic series (a shift of a full class spacing,
  `tests/test_model_segmentation.py::test_frozen_boundary_loses_air_as_documented`),
  **not** on this phantom, whose gain drift is gentler for air.

## 6. X-ray/neutron misalignment

Scored on the voxels both volumes cover after correction:

| X-ray offset (z, y, x) | uncorrected | after *Check Alignment* | offset measured |
|---|---|---|---|
| none | 0.936 | 0.936 | (0.00, +0.01, 0.00) → none applied |
| (0, 0.5, 0.5) | 0.911 | 0.911 | (0.00, −0.44, −0.60) → none applied |
| (0, 1, 1) | 0.854 | **0.934** | (0.00, −0.97, −1.01) → (0, −1, −1) |
| (0, 2, 2) | 0.885 | **0.936** | (0.00, −1.98, −2.01) → (0, −2, −2) |
| (2, 0, 0), structure along z | 0.814 | **0.858** | (−2.05, +0.01, −0.01) → (−2, 0, 0) |

- **A one-voxel offset costs 0.08 mean Dice and 0.24 on the thin product**;
  correction restores the aligned result. (A two-voxel offset scores higher
  than a one-voxel one uncorrected: the regions are drawn on the misaligned
  data, and at two voxels they fit the smeared clouds better — an offset
  does not degrade the result smoothly.)
- The correction applies **whole voxels only**. Interpolating a half-voxel
  shift away averaged out X-ray noise, narrowed the clouds and scored 0.861
  — worse than leaving it (0.911; a separate comparison, same scoring
  region). The sub-voxel remainder is reported.
- On the default phantom (identical along z) the z component is reported as
  unmeasurable, not guessed.
- In the z-offset case the correction leaves two slices unmeasured at each
  end; that, not the estimate, is why it does not return to 0.936.

## 7. Class shapes

| scenario | one Gaussian | mixture (BIC, ≤ 3) | components chosen |
|---|---|---|---|
| lithium in two states | 0.904 (product 0.695) | **0.914 (product 0.729)** | lithium 3, others 1 |
| cupping 0.3 (beam hardening) | 0.935 | 0.935 | all 1 |

The mixture model helps where a class's cloud straddles another's (the
single ellipse of two-state lithium covers the product). It changes nothing
when every class is one blob — cupping of 0.3 widens clouds without making
them multimodal, and BIC keeps one component. Artefacts that make clouds
overlap outright (strong streaks) are not corrected by any option here; the
streak and smear metrics (`docs/metrics.md`) flag them.

## 8. Materials from attenuation coefficients

The product given no region, placed instead from its coefficients (calibrated
on air and aluminium):

| product defined by | product | mean |
|---|---|---|
| its region (where it exists) | 0.788 | 0.936 |
| nothing | 0.167 | 0.803 |
| coefficients, exact | 0.752 | 0.923 |
| coefficients, +5% | 0.793 | 0.937 |
| coefficients, +15% | 0.647 | 0.899 |

Exact coefficients come within 0.04 of a drawn region. A 5% error happens to
score slightly better here (the reference spread is wider than the product's
own); 15% costs 0.1. In practice the X-ray coefficient at the effective
energy of a polychromatic spectrum is the uncertain one.

## 9. Scaling of the spatial pass

`python -m validation.scaling`: 5 classes, 5 sweeps, one core-bound Python
process on a 4-core cloud container. Peak memory is what the pass allocates
(`tracemalloc`), excluding the input volumes.

| volume | solver | time | peak memory | bytes / voxel |
|---|---|---|---|---|
| 64³ (0.26 M) | mean-field | 0.6 s | 47 MiB | 188 |
| | mean-field, slabs of 32 | 0.5 s | 30 MiB | 121 |
| | ICM | 0.4 s | 19 MiB | 75 |
| 128³ (2.1 M) | mean-field | 5.7 s | 376 MiB | 188 |
| | mean-field, slabs of 32 | 4.1 s | 144 MiB | 72 |
| | ICM | 3.3 s | 150 MiB | 75 |
| 192³ (7.1 M) | mean-field | 21.6 s | 1.24 GiB | 188 |
| | mean-field, slabs of 32 | 14.6 s | 332 MiB | 49 |
| | ICM | 14.4 s | 505 MiB | 75 |
| 256³ (16.8 M) | mean-field | 53 s | 2.94 GiB | 188 |
| | mean-field, slabs of 32 | 44 s | 607 MiB | 38 |
| | ICM | 50 s | 1.17 GiB | 75 |

- Time is linear in the number of voxels (≈ 0.4–0.65 µs per voxel and
  sweep); slabs are not slower — they are faster, the working set being
  smaller.
- Whole-volume mean-field needs ≈ `32·K + 30` bytes per voxel (126 at K = 3,
  188 at K = 5, 316 at K = 9). With slabs, the volume-wide cost is the
  4-byte label output and the rest is bounded by the slab: a 38 M-voxel,
  9-class volume that needs ≈ 11 GiB in one pass fits a 2 GiB budget in
  slabs. Slab results are identical to the whole-volume pass
  (`tests/test_chunked_mrf.py`).
- This is the spatial pass alone, per timepoint and per smoothing value
  tried. Timepoints are independent in locked mode but are processed one
  after another.

## 10. The series model

The two options *Use each voxel's surroundings* and *Follow each voxel
through the series* ([model_segmentation.md](model_segmentation.md)).

**On this phantom** (scenario `series_model` of `validation.run`), through
the application's entry point (`run_series_model`: automatic smoothing,
guards), five seeds, mean Dice; the noise is scaled from the default:

| noise | standard | surroundings | surroundings + through the series |
|---|---|---|---|
| × 1 | 0.932 | 0.899 | 0.935 |
| × 2.5 | 0.831 | 0.922 | 0.961 |
| × 4 | 0.679 | 0.926 | 0.966 |

- The gain grows with the noise. At the default noise the two are level.
- **Thin layers are the cost at low noise.** The product is one voxel thick
  at T1 and two at T2. At the default noise the standard run finds it there
  (Dice 0.86, mean of the two timepoints) and the series model mostly does
  not (0.19): a layer under the blur width is a mixture of three materials,
  and the tight classes read it as the boundary between its neighbours.
  With more noise the order reverses: at × 2.5 the standard run finds it
  at 0.27 and the series model at 0.58, at × 4 at 0.05 and 0.77.
- Followed through the series, no voxel is labelled as product before the
  product exists. The standard run labels some at T0 in every seed.
- No series-model run was refused by the guards (15 runs each); with both
  options the search settles at no smoothing in 14 of the 15, because the
  denoised evidence is already smooth.
- *Keep the regions I selected* changes nothing here (the fourth run of
  the scenario; same mean Dice at every noise level): the regions of this
  phantom lie inside the materials and were already labelled correctly.

**On 100 simulated cells.** The model was developed outside the application
on tomographic series simulated with DIANA (100 cells, 7 dose levels, 64 to
512 voxels across; scripts and reports with the manuscript, not in this
repository). Mean Dice, all doses pooled, each class defined from the grown
region's own voxels, smoothing fixed at 1, no guards:

| | 64 | 128 | 256 | 512 |
|---|---|---|---|---|
| locked mode, per voxel | 0.793 | 0.874 | 0.919 | 0.948 |
| both options | 0.832 | 0.920 | 0.958 | 0.975 |
| random forest (12 neighbourhood features) | 0.867 | 0.909 | 0.946 | 0.966 |
| the same forest followed through the series | 0.891 | 0.933 | 0.962 | 0.979 |

`model/series_model.py` is that prototype moved here. On 15 of its datasets
(64 and 128 voxels, three dose levels) the two give the same label for every
voxel, with and without the time step.

What differs from the 100-cell run, and what is still open:

- **Seam filling is new.** It was added when this phantom's eroded regions
  left every interface unlabelled. On the same 15 datasets it changed mean
  Dice by +0.007 on average and lowered it on none; it is not in the table
  above.
- **The application's own path has been run on the 100 cells at 128 and
  256 voxels** (`diana_bits_model.py --application`, seven dose levels,
  1400 series): `run_series_model` as the Materials tab calls it, with the
  smoothing search, the guards, the health check and the seams filled.
  Mean Dice, and paired differences over the cells with their 95% interval:

  | | 128 | 256 |
  |---|---|---|
  | standard run | 0.848 | 0.892 |
  | both options, each class measured on its layer | 0.907 | 0.937 |
  | both options, each class measured on the selected region | 0.926 | 0.960 |
  | the prototype on the same series (table above) | 0.920 | 0.958 |
  | random forest / with the time step | 0.909 / 0.933 | 0.946 / 0.962 |
  | region instead of layer | +0.018 [+0.012, +0.025] | +0.023 [+0.016, +0.032] |
  | application instead of prototype | +0.006 [+0.004, +0.007] | +0.003 [+0.001, +0.004] |
  | application − forest | +0.017 [+0.009, +0.024] | +0.014 [+0.008, +0.019] |
  | application − forest with the time step | −0.007 [−0.015, +0.000] | −0.002 [−0.008, +0.004] |

  The layer of *Segment Current* is every voxel of the volume inside the
  histogram selection; the region is what Region Grow selected
  ([model_segmentation.md](model_segmentation.md)). The search chose no
  smoothing in 89% and 98% of the series.
- **The guards and the health check do not catch every poor result.** They
  refused 17 and 14 of the 700 series (mean Dice 0.893 and 0.929, against
  0.927 and 0.961 accepted) and the health check failed in 17 and 18
  (0.08 lower than where it passed). But a material other than the product
  fell below a Dice of 0.5 in 28 and 11 series, and only 8 and 3 of those
  were refused or failed. In the clearest cell the region grown for the
  casing had leaked into the anode and the air (70% of its voxels casing);
  the casing class took 60% of the cathode and the health check passed.
- **The alignment check warns on registered data.** At 256 voxels 16 cells
  get a warning at every dose; in the one series examined it reports 1.3
  voxels between timepoints that are registered by construction, because
  the growing product shifts the cross-correlation.
- One real series has not been segmented with it.

**Displacement between timepoints** (same 100 cells, 128 and 256 voxels,
`diana_bits_model.py --misregistration`). Every timepoint after the first
was displaced in the slice plane, each in its own random direction; the
displacement is applied to the cell before projection, so nothing is
interpolated. What following each voxel through the series adds to the mean
Dice:

| | 0 | 0.25 | 0.5 | 1 voxel | 1 voxel, registered |
|---|---|---|---|---|---|
| series model, 128 | +0.013 | +0.012 | +0.008 | −0.005 | +0.014 |
| series model, 256 | +0.012 | +0.012 | +0.009 | +0.002 | +0.012 |
| random forest, 128 | +0.023 | +0.022 | +0.019 | +0.007 | +0.023 |
| random forest, 256 | +0.016 | +0.015 | +0.014 | +0.009 | +0.016 |

- 0.25 voxel costs nothing; that is the limit in the health check. The loss
  beyond it is at the borders of the control materials, which the step
  keeps where they were at the reference (casing −0.040 and −0.023 at one
  voxel).
- A rigid registration on the X-ray volumes (cross-correlation, cubic
  resampling) restores everything. It leaves 0.027 voxel on average and
  more than 0.25 in 2% of the series, where the growing product shifts the
  correlation. On the neutron volumes, where the product shows, a pilot
  left 0.16: measure on the modality in which the change shows least.
- **Most of what the step adds to the series model is the reference
  timepoint.** There the product is absent and scores 1 if no voxel is
  assigned to it, 0 otherwise; the step makes that 1 by construction. With
  the product scored only where it exists the step adds +0.005 and +0.002
  (128, 256), nothing at 0.5 voxel and costs 0.015 and 0.009 at one voxel.
- **Without the step the series model is level with the random forest**
  (0.907 against 0.909 at 128 voxels, 0.946 against 0.946 at 256;
  differences −0.002 [−0.011, +0.006] and −0.001 [−0.008, +0.006]), at
  every displacement. The lead of "both options" over the forest in the
  table above is the reference-timepoint score: with the product scored
  only where it exists the two are level from 128 voxels (+0.002, +0.003,
  −0.001 at 128, 256, 512).

**More than one segmentation of a material** (same 100 cells, 128 and 256
voxels, `diana_bits_model.py --segmentations`). In the runs above the
scripted user segments the product once, at the last timepoint. Here it is
also segmented where Region Grow first selects it without leaking (the
second timepoint in 83% and 96% of the series) and once between. Mean Dice
of the series model with both options, and paired differences over the
cells with their 95% interval:

| | 128 | 256 |
|---|---|---|
| one segmentation of every material | 0.920 | 0.958 |
| the same, segmented voxels kept | 0.924 | 0.962 |
| product segmented at three timepoints, kept | 0.928 | 0.962 |
| keeping, one segmentation | +0.004 [+0.003, +0.007] | +0.004 [+0.002, +0.007] |
| three segmentations instead of one, both kept | +0.003 [+0.002, +0.005] | +0.001 [+0.000, +0.001] |
| the same, Dice of the product where it exists | +0.021 [+0.013, +0.030] | +0.003 [+0.002, +0.006] |
| product defined at its first segmentation instead of its last | −0.028 [−0.034, −0.023] | −0.010 [−0.014, −0.008] |

- Keeping raises the score on 93% and 97% of the cells, on every material
  (most on the cathode), and lowers the unassigned voxels from 0.41% to
  0.31% and from 0.75% to 0.63%.
- The further segmentations help the product where it is thin: +0.075 at
  the second timepoint at 128 voxels, +0.003 at the last.
- A random forest trained on the same three segmentations does not improve
  (−0.001 at both sizes) and labels product at the first timepoint in 53%
  and 36% of the series, against 33% and 32% with one. With three kept
  segmentations the series model is 0.020 [0.013, 0.027] and 0.016 [0.012,
  0.021] ahead of that forest, and against the forest followed through the
  series it is 0.006 behind at 128 voxels, with an interval that ends at
  zero, and level at 256.
- **Not built: taking the product to be absent before its first
  segmentation.** It cost 0.003 and 0.001. In these cells the product is
  present from the second timepoint, so the rule can only remove voxels
  that are there; a series in which a phase forms late was not simulated.
- **The kept voxels were right, and the gain depends on it.** In the table
  the kept voxels are the scripted user's regions cut to the exact labels.
  A real region has errors, and a kept error is not corrected
  (`tests/test_series_model.py` pins that behaviour). Through the
  application, with nothing to cut the regions to, a pilot on six cells
  (128 voxels, 18 series, `--application --extras`) compared what to keep:

  | kept | kept voxels in another material | against nothing kept |
  |---|---|---|
  | the layers of *Segment Current*, three segmentations | 13.6% | −0.033 [−0.042, −0.028] |
  | the regions as selected, one segmentation | 6.7% | −0.010 [−0.013, −0.006] |
  | the regions as selected, three segmentations | 7.6% | −0.019 [−0.022, −0.016] |
  | the regions without their edge voxels, one | 1.6% | −0.001 [−0.002, +0.001] |

  The option therefore keeps the regions selected in the volume without
  their edge voxels (*Keep the regions I selected*). On the 100 cells
  (2.3% and 1.5% of the kept voxels in another material):

  | regions kept − nothing kept | 128 | 256 |
  |---|---|---|
  | mean over cells | +0.002 [+0.000, +0.005] | +0.002 [−0.001, +0.005] |
  | median cell | −0.001 | −0.001 |
  | cells higher | 45% | 38% |
  | without the five cells that gain most | +0.000 [−0.001, +0.001] | −0.001 [−0.001, +0.000] |

  The gain is a rescue: in the cell described above, keeping the cathode's
  own region raises the cathode from 0.54 and 0.27 to 0.97, and the cell by
  0.10 and 0.15. Elsewhere the option costs about 0.001. In this test the
  kept regions cover almost all of every material, about as many voxels as
  one timepoint holds, and the health check warns of it in nine runs of
  ten; what a few carefully selected regions add was not measured. The
  option stays off by default.
- The application's code gives the same label as the prototype for every
  voxel of 54 runs on six of these cells (128 voxels, three dose levels;
  one segmentation, one kept, three kept).
- On this phantom keeping changes nothing (one seed at × 2.5 noise: 0.958
  with and without): its eroded regions were already labelled correctly.

## What this does not show

- **Real data.** The phantom has piecewise-constant materials, Gaussian noise
  and Gaussian blur. Real reconstructions add ring and streak artefacts,
  non-Gaussian noise, texture within a material and interfaces that are not
  planar. The benchmark shows the method behaves as intended where its
  assumptions hold, and how it degrades when three of them do not (drift,
  offset, non-Gaussian classes); it is not evidence of accuracy on a
  particular instrument.
- **The adaptive (mixture) mode** is only scored in the drift scenario.
- **Deep networks** are not compared (above).
- One seed per scenario except `seeds` (five, for the three strongest
  methods on the default phantom); differences smaller than about 0.01 in
  the other tables are within the seed-to-seed variation.
