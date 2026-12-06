# Bug-fix and cleanup notes

## The handler that remembers a region, and the 100 cells (latest)

* **Fixed: a class saved from a selection in the volume now receives its
  region.** The step was added to `_on_roi_updated` in `gui/main_window.py`,
  but `gui/runtime_fixes.py` replaces that method when the package is
  imported, so it never ran: the series model measured every class on its
  layer and *Keep the regions I selected* kept nothing. The call is now in
  the handler that runs. Two interface tests failed on `main` because of
  this and because one of them selected a region too small for its dataset.
* **The series model has been run through the application on the 100
  simulated cells** at 128 and 256 voxels
  ([validation.md](validation.md#10-the-series-model)): 0.926 and 0.960
  mean Dice, 0.006 and 0.003 above the prototype, 0.017 and 0.014 above the
  random forest. Measuring a class on its region instead of its layer is
  worth 0.018 and 0.023. *Keep the regions I selected* restores a material
  lost to a leaked region in a few cells and costs about 0.001 in the rest.
  The guards and the health check flag about a quarter of the series in
  which a material is lost, and the alignment check warns on registered
  data in 16 of the cells at 256 voxels. The text of the option and the
  manual say what was measured.

## Regions selected in the volume

From the first runs of the series model through the application's own path
on simulated cells ([validation.md](validation.md#10-the-series-model)).

* **With the series model, a material selected in the volume is measured on
  the region selected**, not on its layer. The layer of *Segment Current* is
  every voxel of the volume inside the histogram selection; with noise it
  holds voxels of other materials, and a class measured on it cost 0.020
  mean Dice on six cells. The slice viewer's selection (Region Grow in the
  volume or in a slice, the box) is remembered when its histogram selection
  is saved as a class, on the full grid when the display is binned
  (`model/segmentations.py`: `selection_volume`, `SelectedRegions`,
  `region_definitions`; `gui/main_window.py`: `_remember_spatial_selection`,
  `_adopt_selected_region`). A region is used when it has at least 100
  voxels and was selected at the timepoint the material is defined at. The
  Materials table shows *region* as the source of such a material. The
  standard run is unchanged.
* **A class reshaped by hand on the histogram loses its regions**, and a
  selection reshaped before it is saved never gets one: the class is then a
  histogram selection and is measured on its layer.
* **Keep the voxels I segmented is now Keep the regions I selected.** It
  kept the user's layers. Through the application on six cells that cost
  0.033 mean Dice (13.6% of the kept voxels were in another material), and
  the regions as selected cost 0.010 to 0.019 (6.7%). It now keeps the
  regions selected in the volume without the voxels at their edge
  (`region_interiors`; 1.6%, −0.001, within its interval of zero), and
  never a layer. The gain measured before (+0.004 on 100 cells) was with
  kept voxels taken from the exact labels. Off by default, as before.
  *Forget these* now drops every region.
* **`python -m validation.run` has a `series_model` scenario**: the table of
  the series model on the phantom (standard run, surroundings, both, both
  with regions kept; three noise levels, five seeds), which until now came
  from a calculation outside the repository. It reproduces the published
  numbers.
* Corrected in [validation.md](validation.md#10-the-series-model): at
  × 2.5 noise the series model finds the thin product layer better than the
  standard run (0.58 against 0.27), not worse.

## Kept segmentations and where a material is defined

Two changes from the test with the product segmented at three timepoints
([validation.md](validation.md#10-the-series-model)).

* **Keep the voxels I segmented** — a third option on the Materials tab, off
  by default and offered with both series options on. Every voxel of a
  segmentation the user made stays that material at that timepoint; the pass
  through time reads the rest of the series around it. The panel lists what
  a run would keep. `model/series_model.py`: `hold_timepoint`, and `held=`
  on `SeriesSegmenter.prepare` and `run_series_model`
  (`validation.methods.run_bits(held=)` on the phantom). The health check
  reports how many voxels were kept and warns from half of the usable
  voxels, and when a segmented voxel could not be kept.
* **Only the user's own segmentations are kept.** A run replaces the layers
  of every timepoint with its result. `model/segmentations.py`
  (`SegmentationMemory`) records which layers a run wrote and remembers the
  user's segmentations that a run replaced, one bit per voxel, until the
  material is removed, *Forget these* is pressed or a dataset is loaded.
* **A phase that forms later is defined at its last segmentation**, not its
  first (`latest_definitions`, used by `_material_definitions` for the
  standard run as well). Nothing changes for a material segmented at one
  timepoint, or at the reference. The smoothing search still checks its
  guards at the first timepoint the phase was segmented at, and the health
  check still expects the phase from that timepoint on
  (`SeriesSegmentation.appears_at`), so a phase that is segmented early and
  then not found is reported as before.

Measured with the series model only; the definition rule was not measured
separately for the standard run.

## The series model

Locked mode read each voxel from its two values at one timepoint. Two
options on the Materials tab, both off by default, give it more:

* **Use each voxel's surroundings** — the two channels are denoised together
  and the materials measured on the result; a voxel between two touching
  materials that are both present nearby is read as a mixture and goes to
  the larger share; the boundaries of a material that forms later are priced
  like the boundaries that exist; seams between the reference regions are
  filled before the boundary costs are learned.
* **Follow each voxel through the series** — forward–backward per voxel: a
  control material keeps exactly its voxels, a material defined on a later
  timepoint is absent at the reference and stays once formed. Needs
  registered timepoints; the run measures the displacement of every
  timepoint (`model.registration.series_displacement`) and the health check
  reports it.

`model/series_model.py` (`SeriesSegmenter`, a `LockedSegmenter` whose class
scores are per voxel; `run_series_model`, the whole run), so the smoothing
search, guards and health check apply unchanged. `LockedSegmenter` gained two
small hooks for it (`_match_table_for`, `_timepoint_result`) and behaves as
before. `validation.methods.run_bits(series_model=True)` runs it on the
phantom. Needs scikit-image. Measurements and open points:
[validation.md](validation.md#10-the-series-model).

## Virtual crop and axial profile

Segmenting a planar cell from the bivariate histogram alone is hard when the
housing, plungers and several thin layers share one cloud. Two additions on
the slice viewer:

* **⬚ Crop** draws a rectangle on the displayed slice and propagates it
  along the view axis (`utils/crop_box.py`, `CropBox`). The local histogram
  (`HistogramEngine4D.compute_box_histogram`, cached apart from the
  whole-volume cache), the axial profile and *Segment Current*
  (`SegmentationEngine4D.segment_volume(box=)`) use only the voxels inside.
  Display binning is undone when the box is built, so a rectangle drawn on
  a binned slice selects the right full-resolution voxels; the footprint is
  drawn on all three planes with the outside dimmed. *Analytics → Global
  Histogram Inside Crop* recomputes the all-timepoints histogram from the
  box.
* **Axial profile** (`gui/axial_profile_widget.py`): mean neutron and X-ray
  value per slice along the view axis inside the crop. Dragging a range on
  it bounds the crop along the stack axis; clicking jumps the viewer to that
  slice. Layers that overlap in the histogram but sit at different depths
  are separated by their range.

Also: the view-axis radio buttons now react only to the button that becomes
checked (each change used to run the handler twice, once for the button
toggling off), and the slice viewer emits `axis_changed` /
`slice_index_changed`.

## Answering a methods review

A review of BiTS for publication listed nine weaknesses. What changed for
each:

1. **No quantitative validation.** `validation/` builds a synthetic 4-D cell
   with exact labels (a reaction product absent at T0 that grows) and
   `python -m validation.run` scores every method on it; results and limits
   in [validation.md](validation.md). The doc claims that rested on the
   undistributed battery series are now labelled as such; the "frozen
   boundary loses Air" claim is pinned by a test (and corrected: it happens
   at the third timepoint, not the fourth).
2. **No baselines.** Global and multi-level Otsu, K-means, GMM (both named
   by oracle matching, so upper bounds), random walker, and an ilastik-style
   random-forest pixel classifier. No U-Net (no labelled training volumes in
   this setting — stated in the docs).
3. **Auto smoothing ran to the grid ceiling.** It now has an upper rule
   (stop when the next setting changes < 0.2% of labels), a thin-sheet guard
   next to the volume guard, checks several timepoints, extends the grid
   while labels are still changing, and reports the reason, the sensitivity
   and a ceiling warning in the health check.
4. **Classes only from T0; empty ones dropped silently.** Each material is
   defined at the first timepoint where its region has voxels
   (`ClassLibrary.from_sources`, `MaterialClass.defined_at`). A material that
   cannot be defined raises `ClassDefinitionWarning` and fails the health
   check by name.
5. **Unimodal class model.** *Allow irregular material shapes*: each class
   may be a Gaussian mixture of up to three components, chosen by BIC on its
   own voxels. Helps when a cloud straddles another class; changes nothing
   for one-blob classes (measured).
6. **Co-registration assumed.** *Check Alignment…* measures the X-ray offset
   by mutual information (`model/registration.py`) and corrects whole-voxel
   offsets; misalignment sensitivity is in the validation.
7. **MRF memory and no timing.** The spatial pass runs in z-slabs with a
   halo of `n_sweeps + 1` slices, with results identical to a whole-volume
   run; the budget planner uses measured memory (`32·K + 30` B/voxel for
   mean-field, ≈ 75 for ICM — the old docstring's `K × 4` and `9` were
   underestimates). `python -m validation.scaling` measures time and memory.
8. **`from_physics` not exposed.** *Add Materials from Attenuation
   Coefficients…* calibrates each modality linearly on two drawn materials
   (`model/calibration.py`) and tracks the predicted materials with the
   drawn ones.
9. **CI and file size.** CI runs on Python 3.10–3.12 with and without PyQt5
   (GUI tests offscreen), plus a reduced validation run.
   `SliceViewerWidget` and the dialogs moved out of `main_window.py`
   (re-exported there).

## Every figure in SVG, with its data as CSV

Every analysis figure now opens a small window before saving: **figure
format** (SVG by default — vector, with editable text — or PDF, PNG, TIFF),
**resolution**, and **"Also save the data as CSV"**. The answers are
remembered for the session. This covers the four histogram time analyses
(which were PNG only and had no data export), the histogram & segmentation
metrics and spatial metrics plots (PNG only), the histogram + slice figure,
the K-means cluster timeline (always SVG + CSV) and the time-series plot
(which could not be saved at all). The per-class histograms in *File →
Export* get a format choice and a *counts as CSV* option in the export
dialog itself.

New CSVs, holding the numbers each figure is drawn from:

- **histogram evolution / change vs previous** — per timepoint, the share of
  voxels that changed bin (total-variation distance of the normalised
  histograms), plus a per-bin file with both counts and the plotted
  log-difference;
- **marginal evolution / change** — per timepoint, modality and intensity
  bin, the share of voxels and the plotted log2 change;
- **histogram + slice figure** — per label, voxels inside its histogram
  region and pixels highlighted on the slice;
- **time-series plot** — the plotted values;
- **per-class histograms** — one row per non-empty bin.

All figures are saved through `utils/figure_io.save_figure`, so SVG text is
editable everywhere, not only in the figures that already did it.

## Clear Highlight really clears; K-means clusters become classes

**Fixed — cleared highlights came back.** Clear Highlight only wiped the
screen: the layers stayed visible, so the next redraw — unticking a class,
drawing a region, *Segment Current* — brought every material back. And
K-means materials had no entry in the selection panel, so they could not be
unticked at all: after *Clear Highlight*, unticking everything and drawing a
new ROI, *Segment Current* showed every K-means material alongside the new
region. Now Clear Highlight hides every layer until its class is ticked
again or it is segmented again, and unticks every class, so the next
segmentation covers and shows only what is selected next. Nothing is
deleted.

**K-means clusters appear in the selection panel.** Every scope adds one
class per cluster, so there is nothing to draw and save one by one; the
separate *Copy K-means Clusters to Materials* step is gone. For slice and
volume clusters the class region is the cluster's exact K-means cell — the
intersection of the half-planes that make a point nearer its centre than any
other, in the standardised metric — so segmenting with it reproduces the
cluster voxel for voxel (`test_volume_classes_reproduce_the_clusters_exactly`)
and *Segment All* extends it to every timepoint. Time-series clusters are
listed as *layer-only* classes: hideable and renameable, but not
re-segmented from an outline, since a transient phase cuts a hole in its
neighbour's region. Re-running a scope replaces its earlier classes and
layers, including clusters a smaller re-run no longer produces.

## K-means at three scales, transient phases, and two report fixes

**K-means at slice, volume or time-series scale.** One set of controls on
the *Auto Seg* tab (the viewer's *🔍 Auto-Detect* opens it) with a scope:

- **Slice** — the slice on screen, in seconds; clusters become 2-D
  selections pinned to that slice, each with its histogram region.
- **Volume** — every voxel of the current timepoint; 3-D selections that
  *Copy K-means Clusters to Materials* turns into materials.
- **Time series** — every timepoint with one shared clustering, so a cluster
  keeps its identity and colour through time; it becomes a segmentation layer
  at every timepoint where it has voxels.

The time-series scope also finds **phases present only in some timepoints**.
K-means alone cannot: it spends its centres on the bulk of the voxels, so a
phase holding a fraction of a percent of one frame never gets one — shown
by `test_kmeans_alone_misses_that_phase`. Such phases are found by time
instead: islands of the histogram that are occupied at fewer than half of
the timepoints, stand five times the counting noise above their usual
content, and (nearly) vanish at some timepoint. On synthetic series it finds
a 32-voxel phase (0.25 % of one of six timepoints) next to a broad majority
phase, and invents none in 64 steady series with broad phases and slow
drift. *Export Cluster Timeline* writes each cluster's share of the sample
at every timepoint (CSV) and a log-scale plot (SVG). Method:
`utils/kmeans_levels.py`; formulas in the manual (*Mathematics → K-means at
three scales*). The old 2-D/3-D/hybrid Auto-Detect code is replaced.

**Fixed — Auto-Detect and the PDF report crashed** on matplotlib 3.9 and
later, which removed `matplotlib.cm.get_cmap`. Colormaps now come from
`matplotlib.colormaps`, and `requirements.txt` asks for matplotlib ≥ 3.5.

**Fixed — the PDF report drew the histogram transposed.** Histograms are
stored `[xray_bin, neutron_bin]`; the report transposed that before drawing,
so the image was mirrored about the diagonal and the selection outlines did
not sit on their data (`tests/test_pdf_reporter.py`).

**Requirements.** The `numpy < 2` pin is dropped (everything runs on NumPy
2), and the K-means code needs scikit-learn ≥ 1.0.

## Fits a laptop screen; several ROIs, keyboard editing; SVG figures

**The window fits a 14" or 16" laptop.** Its minimum size was 3839×1038 px
— long single rows of controls, two histograms side by side at 400 px each,
and a fixed 1800×960 geometry — so part of it was off-screen on anything but
a very wide monitor. It is now 394×210, and the layout is checked against a
1280×720 screen by `tests/test_responsive_layout.py`:

- the window opens at a size that fits the screen it is on;
- rows of buttons wrap (`gui/responsive.py`: `FlowLayout`, `flow_row`);
- the global and local histograms sit side by side when there is room and
  become tabs when the histogram column is narrow (`PlotPanes`);
- each main column and every right-hand tab scrolls when its content really
  does not fit, instead of forcing the window wider;
- the histogram's display settings moved into a *Display ▾* drop-down, the
  spatial selection tools can be folded away (*🛠 Spatial tools*, folded by
  default on a small screen), and time navigation is one bar along the
  bottom of the window;
- matplotlib canvases re-fit their labels when resized.

**Several unsaved ROIs.** Drawing a second ROI used to replace the first. Now
every region drawn stays on the histogram, each in the colour it will have as
a class, and is listed in the selection panel. *Save as Class* asks for one
name per region and makes one class each — two regions drawn, two classes
saved. Every unsaved region is segmented, each as its own layer when there is
more than one. *Edit* no longer discards what was being drawn; it stays as an
unsaved region. Unsaved regions are kept by *Save/Load ROI Settings*.

**Select, move and delete ROIs from the keyboard.** Click any region —
saved or not, on either histogram — to select it (dashed black-and-white
outline, and its row in the panel). The arrow keys move it by one histogram
bin, Shift+arrow by ten; Backspace or Delete removes it, going through the
same confirmation as *Remove* for a saved class. Picking a row in the panel
selects its region too.

**The histogram + slice figure is saved as SVG** by default, with text kept
as text so labels and legends stay editable. PDF, PNG and TIFF remain
available in the save dialog.

**Also fixed:** a click with the rectangle tool that did not drag raised an
error (a zero-size rectangle); it is now ignored. The local histogram's
changes (a moved ROI) now reach the rest of the window as the global
histogram's always did.

## Histogram + slice figure export, and a bug sweep

**A two-panel figure export.** *File → Export Histogram + Slice Figure*
(Ctrl+Shift+F; also under *Export*) saves the local bimodal histogram with
every label's selection on top, next to the slice currently displayed with
the same labels highlighted in the same colours. It is built from what is on
screen — timepoint, plane, slice, contrast, histogram scale and range, and
which labels are ticked — so the figure is what you were looking at. A small
dialog sets the resolution, legends, outlines around the slice highlights,
and whether to include the unsaved ROI; the format follows the file extension
(PNG, PDF, SVG, TIFF). Rendering lives in `utils/figure_export.py` and uses no
Qt, so it is tested headlessly (`tests/test_histogram_slice_figure.py`).

**Bugs fixed**, each with a regression test in
`tests/test_gui_figure_export_and_fixes.py` that fails on the previous code:

- **Otsu always failed.** It imported `segmentation.random_forest_4d`, which
  moved to `segmentation.legacy` when the classifier was retired.
- **Tracking with unlocked definitions crashed after running.** It called
  `_install_model_layers`, removed when locked mode arrived; it now uses
  `_apply_locked_result` like the locked path.
- **Saved selections erased the class outlines.** Toggling *Show All on
  Histogram* (or any selection change) replaced the histogram overlays with
  the selections alone, or cleared them. The selection outlines are now one
  of the sources `_update_class_histogram_overlays` composes.
- **Layer outlines stayed from the previous timepoint.** Changing timepoint
  redrew the slice highlights but not the histogram outlines of that
  timepoint's layers.
- **Recalling a selection kept a stale 3-D grown region**, which *Create
  Histogram ROI from Selection* then used instead of the recalled one. Clearing
  the spatial ROI or the highlight now also clears the 3-D region.
- **The grown region vanished on any redraw** (contrast, slice, plane). It is
  now redrawn on its own slice, or re-sliced when it was grown in 3-D. Saving
  it as a selection records the slice it was grown on rather than the slice on
  screen.
- **Small volumes were written as RGB images.** tifffile stores a uint8
  volume with 3 or 4 slices as a colour picture; every volume is now written
  through `data.tiff_io.write_volume_tiff` as a greyscale stack.
- **Export All only offered the first segmented timepoint's layers**, so a
  class segmented only later could not be exported; it now offers every
  layer name in the series. Its progress count and the reported number of
  exported timepoints were also off when some timepoints had no layers.
- **Label volumes overflowed past 255 classes**; they switch to 16-bit.
- **The headless test suite could not start.** `utils/__init__.py` imported
  the Qt progress dialog eagerly, so CI (which installs no PyQt5) failed to
  import every test module. Those names are now loaded on first use, and the
  manual-content tests load the module without building the Qt window.

## The classifier removed, a materials panel, and a built-in manual

**The classifier is gone from the application.** Its tab, menu entries,
handlers and state are removed; `segmentation.legacy` keeps the module
importable so earlier figures and method comparisons still run, but nothing
in the application reaches it. The reason is recorded in
`segmentation/legacy/__init__.py` and in the manual: its training labels came
from point-in-polygon tests on the histogram, so every label was already an
exact function of the two intensities, and no other feature can carry
information about a target the intensities already determine. Attenuation
coefficients are material constants, so the boundary did not need learning
either. What the histogram genuinely cannot supply is spatial information —
building it discards spatial arrangement by construction — and that is what
the smoothing term provides.

**The materials panel** replaces it (`gui/material_panel.py`). Every
material, whether drawn on the histogram or copied from a K-means clustering,
is listed with its source, its size and a toggle: *Changes* or *Stays
unchanged*. Marking the second kind is the one judgement the software cannot
make for the user, and it is what gives every other result an independent
check. Smoothing, preview, run and the health-check readout are on the same
panel, which replaces the modal dialog the settings used to live behind.

The panel emits signals and knows nothing about datasets, so it is testable
without one. `set_materials()` carries an existing behaviour choice across a
refresh — re-reading the segmentation must not silently discard the control
setting.

**A built-in manual** (*Help → Manual*, F1). Twenty sections in two groups:
*How to*, which assumes you know segmentation and nothing else, and
*Mathematics*, which states what is actually computed — the histogram and its
sufficient statistics, the winding rule, Mahalanobis distance and the match
score, the smoothing cost and where its matrix comes from, how the smoothing
strength is chosen, the validity rule, mean-shift drift estimation, the
partial-volume model, every metric, and why there is no classifier. Non-modal,
searchable, and exportable as plain text. `tests/test_ui_language.py` checks
the complement of the interface rule: the manual is required to *contain*
the vocabulary the interface hides.

**A regression caught while removing the classifier.**
`_update_rf_histogram_overlays` was named for the classifier but drew the
class outlines for *every* segmentation layer. Deleting it with the rest of
the classifier removed the outlines from the histogram entirely. It is
restored as `_update_class_histogram_overlays`, with the classifier-specific
half dropped, and called wherever layers change.

## Locked material definitions, guards and a health check

Implements the revised v17 specification, which withdraws the assumption that
the class parameters should be fitted. The user-facing result is
[workflow.md](workflow.md); the method note is
[model_segmentation.md](model_segmentation.md).

**The design change.** Neutron and X-ray attenuation are material constants,
so where a material sits on the histogram is fixed by physics rather than
estimated from data. Letting each class mean float is therefore wrong: a
class centroid that moves is a class absorbing material that should have left
it. Locked mode is now the default — class positions come from the drawn
regions and stay put, and only the assignment of voxels changes between
timepoints. Three failure modes become structurally impossible rather than
guarded against: classes cannot merge, identities cannot permute (classes
*are* the regions, in region order), and timepoints are independent so there
is no coupling to oscillate. The fitted path remains available under
Advanced, off by default and with a warning.

**A real bug in the previous release.** The validity mask rejected a voxel
only when *both* channels held the sentinel value, so a region the neutron
instrument measured and the X-ray instrument did not passed as valid. Where
the two fields of view differ, that region is large, static and pinned to
zero in one axis, and whichever material is nearest absorbs it. A voxel now
needs data in **both** channels; `channel_coverage()` reports the overlap and
the Check Data step surfaces it on load.

**Automatic smoothing strength.** Spatial smoothing was a parameter with a
default, which is the one setting that can destroy a result invisibly — too
strong and a minority material is simply erased with everything downstream
still looking healthy. `auto_smoothing()` now measures instead of guessing:
it sweeps a grid and keeps the strongest setting at which no material loses
volume and the control materials stay put, and it retains the whole sweep as
the evidence for that choice.

**Guards and a health check.** Over-smoothing, too many unmatched voxels, a
voxel budget that does not close, and a spatial pass that cycles instead of
settling now stop the run rather than producing numbers. A health check runs
before results are shown, with control materials as the null control, and
every finding names the material involved and suggests an action.

**Interface language.** No term from the derivation appears in any
user-facing string, and `tests/test_ui_language.py` parses every string
literal in the GUI to keep it that way.

**Corrections to the specification as written.**

* The retention guard is specified as "a class loses > 50 % of its
  unsmoothed volume". Implemented literally against the *first timepoint* it
  would abort on genuine physics — a material that really shrinks is the
  measurement, not a fault. Retention is therefore compared against the
  unsmoothed result **at the same timepoint**, which isolates what smoothing
  did from what the sample did. There is a test for each direction.
* "Unclassified" conflated two different things. Voxels that were measured
  and matched nothing mean a material may be missing; voxels that were never
  measured mean the instruments disagree about coverage. They are counted
  separately, and the advice differs: unmatched voxels that appear gradually
  are drift, not a missing material, and the message says so and points at
  Check Instrument Stability.
* The learned boundary cost `V(k,l) = -log(n_kl / Σ_m n_km)` carries a
  per-row offset, so a class whose own voxels are less reliably adjacent — a
  thin or scattered one — pays a standing penalty for existing on top of the
  penalty for bordering anything. That is a bias against exactly the classes
  most at risk of being smoothed away. The diagonal is removed by default;
  the raw form is available and there is a test showing the difference.
* Monotone cost decrease cannot be *asserted* for a synchronous update, which
  can settle into a two-cycle rather than converging — the oscillation the
  specification reports from an earlier run. The update is damped, the cost
  is traced every sweep, and non-monotone behaviour is reported and can be
  made fatal, rather than being claimed as guaranteed.
* Unclassified needed a boundary cost of its own. Free would let smoothing
  flood unmatched voxels across the volume; prohibitive would push them into
  a real material, which is the outcome Unclassified exists to prevent. It is
  priced at the typical cost of any other boundary.
* The docstring fix in §12 does not apply here: this codebase has no such
  docstring, and its feature counts are 6 / 9 / 14, not 13.

**Worth recording as a finding.** The learned boundary costs turn out to
*protect* a minority material that genuinely borders its neighbour — its
boundary is cheap, so smoothing has no incentive to remove it even though it
is small. A uniform cost cannot express that. What over-smoothing actually
destroys is a **finely dispersed** phase, whose voxels have no neighbours to
lean on. Both cases are tested.

## Model-based time-series segmentation

Implements the BiTS v17 proposal. The plan's assessment — including which of
its claims held against this codebase, which were addressed to a different
one, and the seven places it was corrected — is in
[v17_plan_evaluation.md](v17_plan_evaluation.md); the method and its controls
are in [model_segmentation.md](model_segmentation.md).

**The change.** A histogram ROI drawn at T0 is a frozen partition of the
(neutron, X-ray) plane and cannot follow the drift every long series carries;
it keeps segmenting, reports no error, and progressively segments the wrong
thing. The new `model/` package keeps the manual selection as a *prior*
instead: a Normal-Inverse-Wishart prior on each mixture component, centred on
the moments of the voxels that ROI selects, whose strength interpolates
between "frozen at T0" and an unconstrained mixture. Around it sit a validity
mask, drift tracking on inert anchor classes, an MRF whose boundary costs are
counted from the T0 labels, a temporal transition, and partial-volume
components for classes that are really mixing lines.

**Corrections to the plan as specified.** The hardcoded `neutron_floor=3000`
became an opt-in policy (a floor tuned on one dataset deletes a real phase in
the next); the histogram cache stores per-bin *moments* rather than counts,
because fitting on bin centres inflates every covariance by the Sheppard
bias; drift is applied to the model rather than by rewriting every volume,
which keeps exports in native units; κ₀ is exposed as a dimensionless
strength in [0, 1] scaled by class size; the anchoring index is documented as
an upper bound and paired with a permutation version; and the mutually
contradictory acceptance criteria were resolved by versioning the feature
spec and the RF capacity limits.

**Bugs found while building it.**

* *M-step double-counting.* The first mixture implementation weighted the
  per-bin moment sums by the bin count a second time, inflating every
  covariance by roughly the mean bin occupancy until the uniform outlier
  component won every voxel. `cache.sums` and `cache.scatter` already carry
  the count; they take the bare responsibility.
* *Drift tracking gave up where it was needed most.* The plausibility guard
  compared each anchor against its T0 position, so on a series whose
  cumulative drift exceeds a few σ every anchor was rejected exactly when the
  drift was largest. The search is now cumulative — it starts from the
  previous estimate and checks the step since then.
* *Two anchors on one mode.* Neither moves implausibly far on its own, so the
  distance guard sees nothing wrong, but the drift is then estimated from one
  mode counted twice. All anchors involved in a collision are rejected;
  picking one would be a guess dressed as a measurement.
* *A uniform class reported elongation 0.* Already fixed in the previous
  round for `E_k`; the same degenerate ratio appears in the mixel machinery
  and is guarded there too.
* *`interface_area` counted a class's own interior faces* when compared with
  itself. Only voxels in exactly one of the two masks count now.
* *`f_rind` and `n_interior_components` measured different erosion depths*,
  so a small displaced object scored as a boundary rind with zero surviving
  components — both signals failing at once. They now share a depth, and the
  scale-dependence of `f_rind` is documented.
* *Tightened RF capacity broke small training sets.* `min_samples_leaf=50`
  with 80 training samples stops the forest splitting at all. The limit is
  now a ceiling scaled to the training set, so the intent survives at every
  dataset size.

**Also new.** `utils/metrics_spatial.py` adds the metric family the software
had none of — every previous quantity was computed in the histogram plane, so
a speckled or displaced class was structurally invisible.
`utils/validation.py` replaces in-sample accuracy with block
cross-validation and adds bootstrap bands, the anchoring index and the
temporal generalisation matrix. `segmentation/features.py` decouples texture
features from frozen T0 coordinates — in the old ladder texture was
unreachable without them, which made any experiment about either one
uninterpretable — while reproducing the legacy feature columns bit-for-bit.

**Not implemented, deliberately:** component birth-by-novelty (cannot be
validated without data containing a genuinely new phase) and the fuel-cell
path (where a dry reference exists, Beer–Lambert gives water thickness
directly and segmenting first throws that away — which is the source plan's
own advice).

## Quality metrics and the segmentation report

**Metrics.** *Analytics → Histogram Time Analysis → Histogram &
Segmentation Metrics…* computes the ground-truth-free subset of the
reference metric tables and writes a CSV plus a multi-panel evolution plot.
Two scopes are covered: the global histogram, and every timepoint using its
own cached local histogram and its own class masks. Hidden classes are
excluded, matching what segmentation does. Full metric list and CSV layout:
[docs/metrics.md](metrics.md).

`eps_k`, `CE` and `O_ab` are **not** computed. All three measure distance to
a known material position or label, which measured data does not have —
reporting them would mean inventing a reference. `CD` (mean class-centroid
drift against T0) is provided instead as the honest time-series analogue of
`CE`, and `DB`, the per-class spreads and `E_k` are computed as ordinary
internal cluster indices over the classes the user actually created.

*Edge case found while testing:* a perfectly uniform class has zero spread
on both axes, and the elongation ratio returned 0 — an isotropic class
reported as maximally flat. `E_k` is now 1.0 when both spreads vanish.

**Segmentation report.** The export dialogs gain a "Text report" option
(on by default) that writes `segmentation_report.txt` next to the exported
volumes: the class legend (integer value in the label volumes, class name,
total voxels, mean volume fraction), voxel counts and volume fractions per
class and timepoint, the histogram selections the classes came from, and the
settings involved — bin count, neutron and X-ray ranges, Random Forest
training accuracy and class names, and whether display binning was active
(with a note that segmentation and export are always full resolution).

*Latent bug fixed alongside it:* the batch export numbered label values
per timepoint, so if a class was absent at one timepoint every later class
shifted down by one and a label value meant different classes in different
files. The export now fixes a single `class_order` up front and uses it for
every timepoint, which is also what the report documents.

## Per-class histogram export and class names in file names

**Bimodal histogram per class.** The export dialogs gain a "Bimodal
histogram of the class" option. For every selected class and every exported
timepoint it computes the 2-D neutron/X-ray histogram of just that class's
segmented voxels and writes `<timepoint>_<class>_hist.npy` (counts) plus a
`.png` for quick viewing.

`HistogramEngine4D.compute_masked_histogram()` does the work on the
full-resolution volumes, reusing the **bin count and data range of the
global histogram**, so every exported histogram shares its edges exactly and
the files can be stacked or compared bin-for-bin across classes and time. It
is chunked like the other accumulators, so a large class costs no more peak
memory. The shared edges are written once per export as
`histogram_edges_neutron.npy` / `histogram_edges_xray.npy`, with a short
README recording that counts are laid out `[X-ray bin, neutron bin]`.

**Class names in file names.** Exports already used a layer's name, so a
class called "Lithium" produced `timepoint_000_Lithium_*`. Random Forest
predictions were the exception — they were named `RF class 1` regardless of
what the training class was called. `_rf_train` now records which training
layer became each class id, and `_rf_class_label()` turns that into
`RF: Lithium`, which flows through the prediction layers, the slice-viewer
legend, the histogram outlines and the exported file names. Names are
sanitized for the filesystem (`utils.histogram_export.sanitize_name`), so
"Solid Electrolyte" becomes `Solid_Electrolyte` and "Li/graphite" becomes
`Li_graphite` rather than creating a stray directory.

## Removing a class asks about its segmentation (latest)

Unticking a class hides the segmentation computed from it, but *removing*
the class left that layer behind with nothing in the panel controlling it.
Rather than pick an outcome silently, **Remove** (and **Clear All**) now ask
when layers exist:

* **Yes** — remove the class and discard its segmentation,
* **No** — remove the class but keep its segmentation as an ordinary layer,
* **Cancel** — keep everything.

A class with no segmentation still gets the plain confirmation, so the extra
question only appears when there is something to lose.

The panel owns the ROIs and the main window owns the layers, so they are
wired together explicitly: `DualHistogramWidget.layer_count_provider` reports
how many layers a class produced (the panel offers nothing to discard
without it), and `class_removed(name, discard)` tells the window what the
user chose. Discarding also clears that layer's recorded outline and its
binned-mask and derived-hull cache entries.

## Unticking a class left its segmentation on screen (latest)

**Symptom:** segment an ROI, untick it in the selection panel, segment a
second ROI — the first region was still highlighted.

**Root cause:** the tick governed the *ROI* (whether it is drawn and whether
future segmentation covers it) but not the *layer* already computed from it.
Segmentation layers live in `segmentation_masks[timepoint]` and were all
displayed unconditionally, so the first ROI's mask stayed visible. Segmenting
again kept it too, since the layer-replacement step only drops layers whose
name is being re-created.

**Fix:** layers are matched to the class that produced them (they carry its
name) and filtered by its tick — `_visible_layers()` is now the single way
layers are read for display and training:

- the slice-viewer highlights,
- the histogram layer outlines,
- and Random Forest training, which no longer trains on a class the user
  cannot see. The completion dialog reports how many hidden classes were
  excluded, and the "no segmentation" warning says when layers exist but are
  all unticked.

Masks are **kept**, not deleted, so ticking the class back on restores its
layer immediately. Toggling a tick now refreshes the viewer and histogram at
once rather than waiting for the next timepoint change.

**Also fixed:** the histogram canvases had the same "two writers, one list"
problem the slice viewer had — `_refresh_named_roi_overlays` (class ROIs) and
`_update_rf_histogram_overlays` (layer hulls) overwrote each other. The
latter now composes both, and skips a hull for any layer that repeats a class
ROI's shape so a segmented class is not outlined twice.

## 3-D region grow built its ROI from a single slice (latest)

**Symptom:** growing a region through the volume produced a histogram ROI
much narrower than the region selected, so segmenting with it recovered only
part of it. Visible in the log as a 3-D grow finding 4,659 voxels while the
ROI was derived from the 173 pixels on the displayed slice.

**Root cause:** `SliceViewerWidget` computes and stores
`region_grow_mask_3d`, but "Create Histogram ROI from Selection" emitted
only `region_grow_mask` — the 2-D slice currently on screen. The convex hull
therefore described 3.7% of the selected voxels, covering only the intensity
spread that happens to appear on that one slice.

**Fix:** the 3-D mask is emitted when the region was grown through the
volume, and the main window extracts values from the whole volume when the
mask is 3-D (2-D masks keep the slice path). Because a 3-D mask can hold
millions of voxels, `create_convex_hull_roi` now deduplicates intensity
pairs above 100k points before hulling — exact, since the hull of a set
equals the hull of its distinct points.

**Also fixed, found while testing:** a region of *uniform* intensity (a
saturated or single-valued phase) has zero spread, so the percentage margin
padded it by zero and the fallback bounding box had no area — the ROI
selected none of its own voxels. `_bounding_box_roi()` now falls back to an
absolute pad, guaranteeing a usable region.

## A drawn polygon selected less than its outline enclosed (latest)

**Symptom:** an area clearly inside a polygon ROI's outline was not
segmented.

**Root cause — two faults compounding:**

1. **Stray vertices.** `HistogramCanvas.on_mouse_press` checked neither the
   mouse button nor the navigation toolbar. Every pan or zoom-rectangle drag
   *also* dropped a polygon vertex where the drag started — so zooming in to
   place a vertex precisely, the natural thing to do on a dense histogram,
   silently corrupted the polygon into a self-crossing shape. Right- and
   middle-clicks added vertices too.
2. **Winding-rule mismatch.** ROIs were drawn as outlines only, but
   containment is decided by the winding rule
   (`Path.contains_points`). In a self-crossing polygon a region can be
   ringed by edges yet have winding number 0, so it looks enclosed while
   being excluded from the selection. The drawing and the segmentation
   genuinely disagreed, and nothing on screen showed it.

**Fix:**

- Only a plain left-click places a vertex, and clicks are ignored while the
  toolbar's pan/zoom tool is active (or the canvas widget lock is held), so
  the polygon stays what the user actually drew.
- ROIs and class overlays are now drawn **filled** as well as outlined.
  Matplotlib fills with the same winding rule that decides containment
  (verified by rasterizing and comparing against `contains_points`), so the
  shaded area *is* the region that will be segmented — any excluded pocket
  is now plainly visible.
- Finishing a polygon whose edges cross warns explicitly that part of the
  enclosed area may be left out, instead of letting the segmentation come
  out quietly wrong. `utils.roi_manager.polygon_self_intersects()` does the
  detection.

The bounding-box prefilter added earlier was checked against
`Path.contains_points` over 200 random concave polygons and matched exactly,
ruling it out as a cause.

## Edited ROIs rewrote what had already been segmented (latest)

**Symptom:** after editing a histogram region, the segmented volume no
longer matched the selection, and training the Random Forest showed the
region as "modified" with parts of the ROI apparently unselected.

**Root cause:** the outline recorded for a segmented layer was the *same
NumPy array object* as the live ROI (`np.asarray` returns the input
unchanged for a float64 array, and `EditableROIHandler` mutated
`polygon_points` in place while dragging). Editing a vertex therefore
rewrote the record of an already-segmented layer retroactively: the
histogram drew the *edited* shape while the mask — and the RF labels built
from it — came from the *original* shape. The two genuinely disagreed.

**Fix:** ROI geometry is now snapshotted at every boundary where it is
stored or handed off.

- `EditableROIHandler` replaces the point array instead of mutating it, so
  snapshots taken earlier stay valid.
- `ROIManager.set_polygon_roi` stores an independent float copy, and the new
  `get_active_vertices()` returns a fresh outline.
- `_record_layer_shape`, `_roi_spec_vertices` and `_enumerate_roi_specs`
  copy, so a worker thread segmenting in the background cannot see the ROI
  change under it.

A layer's overlay therefore keeps showing the ROI that produced its mask.
Editing the active ROI after segmenting no longer alters the stored layer —
re-run "Segment Current" to apply the new shape.

## Unsaved selections now appear in the selection panel

Only saved classes were listed, so a region being drawn was invisible in
the panel. The active ROI is now shown as an italic "✎ (unsaved selection)"
row after the saved classes. It has no class id or visibility checkbox
until it is saved; *Remove* discards it (leaving classes untouched), *Only
This* hides every saved class so it is segmented alone, and double-clicking
it saves it as a class.


## Selection panel and previous-timepoint marginals (latest)

**Selection panel.** The named-class list under the histograms became a
proper management panel: each row has a visibility checkbox, and the
buttons are *Edit*, *Remove*, *Clear All*, *Show All*, *Hide All* and
*Only This*.

- **Visibility governs both display and segmentation.** A hidden class is
  neither drawn on the histogram nor segmented, so what is shown always
  equals what is segmented — the invariant the whole selection pipeline
  rests on. `has_roi()`, `is_inside_roi()`, `get_multi_class_labels()`,
  `get_named_roi_overlays()` and `_enumerate_roi_specs()` all filter on it.
  *Only This* therefore isolates one class to work with in one click.
- **Edit** moves a class back into the active ROI slot
  (`ROIManager.take_named_roi`) so it can be reshaped, and removes it from
  the list so it is never counted twice. Saving it again restores its
  original name, class id and colour.
- Visibility is persisted with the ROIs; files written before this change
  have no `visible` key and default to visible.

A crash was found and fixed while testing the panel: toggling a checkbox
rebuilt the list from inside that item's own `itemChanged` handler, which
deletes the item currently emitting the signal — a use-after-free that
aborted the process. The row is now restyled in place. (A missing
`_refresh_named_roi_overlays` after a refactor also surfaced this way:
an `AttributeError` raised inside a Qt slot aborts rather than propagating,
so both bugs presented as a hard crash.)

**Marginal change vs previous timepoint.** *Analytics → Histogram Time
Analysis* gains "Marginal Change vs Previous Timepoint", alongside the
existing vs-T0 version. `compute_marginal_changes()` takes the same
`reference` argument as the joint-histogram figures; in previous mode T0 is
blank (no predecessor) and each later column shows only that step's change,
so a band that moves once stands out instead of persisting in every later
column. Bins empty in the denominator stay blank rather than saturating the
colour scale.

## K-means highlight showed the previous plane (latest)

**Symptom:** after K-means segmentation, changing the visualization plane
left the highlight showing the previous plane's voxels.

**Root cause:** cluster selections stored only the **2-D mask slice**
extracted when clustering ran. The viewer's guard was a shape check, and on
an isotropic volume every plane yields the same slice shape — so the stale
2-D mask passed the check and was drawn over the new plane. (The same class
of bug as the segmentation-layer one, in the selection path.)

**Fix:** `Selection` now carries `spatial_mask_3d` plus the
`source_axis`/`source_slice_index` the 2-D mask belongs to. 3-D clusters
hand the viewer their volume mask, which is re-sliced on every redraw so the
highlight follows the plane; genuinely 2-D selections are pinned to their
own plane and slice and are never drawn elsewhere. Overlay entries may now
carry that plane as an optional fourth element. Region-grow selections and
the K-means→RF conversion record the same provenance.

## New temporal histogram analyses

*Analytics → Histogram Time Analysis* now holds three functions:

- **Evolution vs First Timepoint** — cumulative drift, `log10(h_t+1) −
  log10(h_0+1)` (the existing figure, moved into the submenu).
- **Change vs Previous Timepoint (incremental)** — `log10(h_t+1) −
  log10(h_{t-1}+1)`, so the steps where change actually happens stand out
  instead of being buried in cumulative drift.
- **Marginal Evolution (Neutron / X-ray)** — kymographs of each modality's
  1-D histogram against time, coloured by `log2(m_t / m_0)`, following the
  reference notebook (`notebooks/joint_hist_4d-5.ipynb`). Each timepoint is
  count-normalized first so differing finite-voxel counts stay comparable,
  and the colour scale uses the 99th percentile of |change| so a few extreme
  bins do not flatten the rest. This separates a shift in neutron from a
  shift in X-ray, which the joint histogram can hide.

Note that `HistogramData.histogram` is stored `[xray_bin, neutron_bin]`,
transposed relative to the notebook's `[neutron, xray]`; the neutron
marginal therefore sums axis 0 and the X-ray marginal axis 1. A test with a
single-modality change pins this orientation down.


## Slice highlight did not follow slices, planes or timepoints (latest)

**Symptom:** after segmenting, the highlight in the slice viewer was wrong
or absent when scrolling through slices, switching viewing plane, or after
"Segment All Timepoints".

**Root cause:** `SliceViewerWidget` stored the *2-D slices* of the masks
that happened to be current when segmentation ran. Every later redraw
re-used those stale 2-D arrays: scrolling within a plane painted a previous
slice's voxels (the shapes still matched, so nothing complained), and
switching plane made `mask.shape != current_slice.shape`, silently skipping
the overlay entirely.

**Fix:** the viewer now holds the **3-D masks** and re-slices them on every
redraw (`_slice_mask_for_display`), so one segmentation covers all slices
and all planes, for the current timepoint and for every timepoint after a
batch run. 2-D single-slice masks (region growing, saved selections) are
still supported and shown only on a matching slice. The info label now
reports the voxels actually highlighted on the displayed slice, replacing a
counter that read a legacy attribute which was always `None`.

## Selection changes erased the segmentation highlight

`_update_histogram_overlays` (selection manager) replaced the viewer's whole
overlay list, so toggling "Show All on Histogram" or editing selections
wiped the segmentation layers until the next timepoint change. Overlays from
the two sources are now **composed** (`_compose_slice_overlays`) instead of
overwriting one another.

## Dead duplicate batch-segmentation implementation removed

`main_window._segment_all_volumes` (73 lines) was unreachable —
`gui/runtime_fixes.py` replaces it on the class at import time. Two
divergent implementations of the same action is a standing bug source, so
the dead one was removed and replaced with a pointer to the live one.

## Performance

- Convex hulls derived for layers without a drawn ROI (RF, Otsu, K-means)
  are cached per layer; they previously re-gathered every segmented voxel's
  intensities from the full-resolution volume on each timepoint switch.
- The binned-display-mask and derived-hull caches are now cleared alongside
  the layers they describe, so they cannot grow without bound.
- A timepoint switch paints once instead of rendering overlays twice.


## K-means dtype crash on float32 volumes (latest)

**Symptom:** 3-D Auto-Detect crashed in `KMeans3D.cluster_volume` with
"Buffer dtype mismatch, expected 'const float' but got 'double'".

**Root cause:** the K-means model is fitted on float64 feature samples, but
prediction chunks kept the volume's dtype. Integer volumes were silently
upcast to float64 by StandardScaler; float32 volumes — which the binned
display copies introduced — pass through as float32, and scikit-learn's
compiled kernel rejects float32 data against float64 cluster centers.

**Fix:** prediction chunks are cast to float64 to match the fitted model.
Regression-tested with float32 volumes (the test reproduces the crash
without the fix).

## Big-endian TIFF crash

**Symptom:** loading certain TIFF datasets crashed histogram computation on
the GPU with "given numpy array has byte order different from the native
byte order".

**Root cause:** big-endian TIFFs (common from some instruments and older
ImageJ exports) yield NumPy arrays in the file's byte order; PyTorch cannot
build tensors from non-native arrays.

**Fix:** the loader normalizes in-RAM data to native byte order at load
time via an in-place byteswap (no extra memory), and the GPU histogram path
converts each chunk to native float64 before tensor conversion — covering
read-only big-endian memory maps that cannot be swapped in place. Values
are bit-identical after conversion (regression-tested against a real
big-endian TIFF round trip).

## Big-dataset mode

- **Histograms computed once, served from memory.** After loading, every
  timepoint's local histogram is precomputed into a cache sized to hold the
  whole series; time navigation and the evolution export read from memory
  instead of re-scanning volumes.
- **Median-binned display volumes.** When one volume exceeds 1 GiB
  (`config.DISPLAY_MAX_VOLUME_BYTES`), all timepoints are binned by block
  median with the smallest factor that fits the budget. The slice viewer,
  spatial selections, statistics, and time-series tracking work on the
  binned copies; segmentation, RF, and exports stay at full resolution.
  Histogram-space ROIs bridge the two, so selections made on binned display
  data segment the original voxels exactly.
- **Masks scaled to the display grid.** Full-resolution segmentation layers
  are block-any binned (cached) before overlay so they align with the
  binned slices; display-space cluster masks are upscaled (block
  replication + edge padding) before RF training.
- **Histogram evolution export.** *Analytics → Histogram Evolution vs First
  Timepoint* saves an image of log10(h_t+1) − log10(h_0+1) per timepoint on
  a shared diverging scale (red = bins gaining voxels, blue = losing),
  plus the T0 reference panel.
- **Responsiveness.** Slice-slider redraws are debounced (30 ms) so
  dragging tracks smoothly; a duplicated base-image render per timepoint
  switch was removed; timepoint changes now cost one cached-histogram fetch
  plus one binned-slice render.


This pass audited the whole codebase for correctness, performance, and
maintainability issues. Summary of what changed and why.

## Bug fixes

### Histogram selection vs. segmentation mismatch (the reported bug)

**Symptom:** the region selected on the histogram and the region actually
segmented could differ.

**Root cause:** once at least one *named class ROI* existed,
`ROIManager.is_inside_roi()` returned the union of the named ROIs only — a
freshly drawn (active) ROI was displayed on the histogram but silently
ignored by segmentation. The GUI's multi-class segment actions had the same
blind spot: they iterated only over named ROIs.

**Fix:**

- `ROIManager.is_inside_roi()` now returns the union of **all** ROIs —
  named classes plus the active one — so segmentation always matches the
  displayed selection.
- `BiTS4DMainWindow._enumerate_roi_specs()` (used by *Segment Current* and
  *Segment All*) enumerates named ROIs **and** the active ROI, which becomes
  its own "Active ROI" layer.
- `ROIManager.get_multi_class_labels()` includes the active ROI as the next
  free class id.
- Regression tests: `tests/test_roi_manager.py`,
  `tests/test_selection_segmentation_consistency.py` (the latter also locks
  in the display ↔ data coordinate convention end to end: histogram peak
  position on screen → rectangle drawn there → exact voxel set segmented).

### Histogram overlay showed a smaller, rounder region than the drawn ROI

**Symptom:** after segmenting, the dashed overlay drawn back on the histogram
was a rounder, smaller shape than the rectangle/polygon the user drew,
suggesting the wrong voxels had been selected.

**Root cause:** the voxel selection itself was exact, but
`_update_rf_histogram_overlays` did not draw the ROI — it re-derived a
**convex hull of the segmented voxels' intensity pairs**, trimmed to the
2nd–98th percentile per axis and subsampled to 5 000 points
(`create_convex_hull_roi_3d(percentile=98)`). The hull of the *data inside*
the ROI is necessarily smaller than the ROI (sparse corners drop out, tails
are trimmed), so the display contradicted the selection.

**Fix:** every layer created from a histogram ROI now records its exact
outline (`segmentation_layer_shapes`), and the histogram overlay draws that
recorded shape. The hull remains only as a fallback for layers that have no
drawn shape (RF predictions, Otsu, K-means classes), where it is an honest
approximation of where the class lives in histogram space.

### Old ROIs reappeared and stacked when re-segmenting

**Symptom:** draw ROI → Segment → Clear Active ROI → draw a new ROI →
Segment: the old ROI's segmentation reappeared alongside the new one; a
third repetition showed three regions.

**Root cause:** segmentation layers are intentionally kept when the active
ROI is cleared, but the single-ROI segment path silently *appended* a new
layer on every press, so every past ROI accumulated with no way to discard
them.

**Fix:** when previous layers exist for the timepoint, *Segment Current* now
asks whether to **keep** them (the new ROI is added as an extra, uniquely
named layer) or **replace** them (previous layers and their recorded
outlines are dropped), with Cancel leaving everything untouched. Batch
segmentation and Otsu replace same-name layers, staying idempotent.

### Startup crash without a CUDA GPU

`_create_menu_bar` imported `QActionGroup` inside an `if self.available_gpus:`
branch, making the name an unbound local when no GPU was present, and the
GPU status check called `force_cpu_action.setChecked(True)` before the status
bar existed, firing a toggle handler that dereferenced it. On a machine
without CuPy/CUDA the window crashed during construction. The import was
moved to function scope and the initial check no longer fires the signal.

### CPU/GPU toggle destroyed histogram state

Switching *Force CPU Processing* or the GPU device re-instantiated
`HistogramEngine4D`, losing the global data range and all cached histograms;
subsequent local-histogram updates failed with "Must compute global histogram
first". The handlers now flip `engine.use_gpu` in place — CPU and GPU produce
identical counts, so caches stay valid and nothing is recomputed.

### Saved selections lost their histogram ROI

`_save_current_selection` read `roi_manager.polygon_roi` /
`rectangle_roi` / `get_rectangle_coords()` — attributes that do not exist on
`ROIManager` — so the histogram ROI was silently dropped from every saved
selection. It now reads the real attributes (`polygon_points`, `rectangle`)
and stores rectangles as 4-vertex polygons.

### Duplicated 4D-mode menu action

A stray duplicated block re-registered `mode_4d_action` and connected its
`triggered` signal a second time, so switching to 4D mode ran the handler
twice (including its dataset-clearing confirmation logic). Removed.

### Cancelled operations re-ran synchronously

`load_dataset` and the legacy `_compute_global_histogram` retried the whole
operation synchronously on the GUI thread whenever the progress-dialog worker
returned `None` — including when the user had *cancelled*. The fallbacks were
removed; cancellation now simply cancels.

### Clearing the active ROI deleted segmentation layers

The legacy `_on_roi_updated` popped all stored segmentation layers for the
current timepoint whenever the active ROI was cleared. It now only removes
the transient slice highlight (matching the runtime-fix override, which is
kept as the canonical behaviour).

### Repeated segmentation stacked duplicate layers

Pressing *Segment Current* / *Segment All* repeatedly appended a new copy of
every class layer each time. Layers are now replaced by name, making both
actions idempotent.

## Performance

- **Polygon containment:** `ROIManager` now prefilters candidate voxels with
  the polygon's bounding box before running
  `matplotlib.path.Path.contains_points` (~19× faster on a 3.3M-voxel volume
  with a typical small ROI; exact results, verified by test).
- **Histogram canvas redraws:** `HistogramCanvas.update_plot` performed four
  full draw cycles per update (plus `QTimer` re-draws, `processEvents`,
  duplicated ROI drawing, and per-update debug printing). It now draws once
  via `draw_idle()`.
- **ROI finalisation** no longer triggers a second redraw of the same canvas;
  the `roi_updated` signal chain performs the single refresh.
- **Auto Range** updates both spinboxes with signals blocked, applying the
  new range once instead of three times.
- **Backend switching** no longer recomputes histograms (see above).
- Hot-path debug printing (slice display, histogram updates, statistics
  refresh, timepoint navigation) was removed; error reporting is kept.

## Cleanup / maintainability

- Removed committed editor backups (`main_window.py.kmeans-rf-backup`,
  `*.before-*`) and `__pycache__` directories; added a `.gitignore`.
- `gui/runtime_fixes.py`: collapsed the confusing double definition of
  `apply_runtime_fixes` into one idempotent entry point, and shared the ROI
  enumeration helper with the main window.
- Removed the redundant *Sync to Global* button (its only effect was a
  redraw that already happens on every ROI update).
- Fixed misleading tuple unpacking in `_auto_detect_3d`
  (`cluster_volume` returns stats, not the model).
- `requirements.txt` now reflects real usage (scikit-image is required for
  Otsu; torch is the actual GPU dependency).
- `HistogramEngine4D.precompute_all_local_histograms` forwards its
  `cancel_check` into each per-timepoint computation.

## Test suite

`python -m pytest` — 20 tests covering: chunked histogram equality with the
NumPy reference, ROI containment and union semantics, bounding-box prefilter
equivalence, selection↔segmentation parity end to end, batch-vs-single
segmentation equality, ROI persistence round-trips, K-means and RF pipeline
behaviour, cancellation, and memmap loading.
