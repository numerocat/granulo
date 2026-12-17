# How Granulo measures fragmentation

This document describes what Granulo does with a photo of blasted rock, step by step, and what each number in its
results means. It is written for the engineers who use or audit the results. Formulas use these symbols:

| Symbol | Meaning |
|---|---|
| *k(x, y)* | local scale in pixels per metre at image position *(x, y)* |
| *x* | fragment size (a sieve size, in metres or millimetres) |
| *P(x)* | share of the rock passing size *x* (cumulative, 0 to 1) |
| *P50*, *P80* | the sizes at which 50 % and 80 % of the rock passes; P50 is the median size |
| *X_min* | smallest size a photo measures; below it the curve is estimated |
| *N_min* | smallest fragment, in pixels, that is measured (default 12 px across) |

## Contents

1. [Overview](#1-overview)
2. [Photo intake and quality checks](#2-photo-intake-and-quality-checks)
3. [Scale](#3-scale)
4. [Analysis area](#4-analysis-area)
5. [Finding fragments](#5-finding-fragments)
6. [Measuring fragments](#6-measuring-fragments)
7. [Sampling corrections](#7-sampling-corrections)
8. [From fragments to a grading curve](#8-from-fragments-to-a-grading-curve)
9. [Distribution models](#9-distribution-models)
10. [Merging photos](#10-merging-photos)
11. [Reported numbers](#11-reported-numbers)
12. [Imported data](#12-imported-data)
13. [Provenance](#13-provenance)
14. [Accuracy and limits](#14-accuracy-and-limits)
15. [References](#15-references)

## 1. Overview

```
photo -> quality checks -> scale field k(x, y) -> analysis area -> fragments (outlines) -> review and edits
      -> measurements in metres -> sampling weights -> photo curve
project -> merge the photos -> fitted models -> P80, P50, mean size, fines
```

Every photo of a project is analysed on its own. The project's result merges all included photos. Re-fitting and
re-merging take under a second, so changing a reporting setting never needs a new analysis; changing the scale, the
analysis area or the detection engine does.

## 2. Photo intake and quality checks

- The file type is read from the content, not the name: JPEG, PNG, WebP, TIFF and HEIC photos are accepted. The EXIF
  orientation is applied, and transparency is dropped.
- The original is kept unchanged. Detection runs on a working copy whose longest side is at most 2048 px (setting
  `segmentation.max_side`). Scale references are measured on the original, at full resolution.
- Camera, lens focal length, time taken and GPS position are read from the EXIF data and stored with the photo.
- Quality checks warn about low resolution, blur, and areas that are black (deep shadow, under-exposure) or blown
  out (glare). They warn; they do not reject the photo.

## 3. Scale

### 3.1 Scale references

| Reference | How the scale is measured |
|---|---|
| **Sphere** (default: two balls, 0.25 m, matte fluorescent magenta) | The ball is found by colour, its outline is fitted with an ellipse and refined to sub-pixel accuracy from radial edge profiles. A ball away from the image centre projects as an ellipse stretched by 1/cos θ, so only its **minor axis** gives the scale: *k* = minor axis (px) / *D*. |
| **Known length** (rod, board, bucket width) | *k* = length in pixels / length in metres, at its midpoint. Lay rods across the slope, parallel to the image; a rod pointing up the slope is foreshortened. |
| **ArUco marker** | A flat marker on a sloping surface is foreshortened along the tilt. The larger singular value of the marker's plane-to-image Jacobian is the un-foreshortened scale, which applies to 3-D rocks. |

Balls are preferred because a sphere looks the same from every direction, so a ball resting on a slope still
gives the right scale. Magenta or blue are recommended: orange clashes with high-visibility clothing.

The sub-pixel refinement compares **chromaticity** (colour divided by brightness) along each ray, not raw colour:
the shaded side of a ball and its lit side then match, and so do a dark gap and a bright rock face. In raw colour a
dark gap next to a magenta ball looks more like the ball than the bright rock does (both have little green), and the
edge was found outside the ball: a 124 px ball measured 121 x 134 px. With chromaticity it measures within 0.5 %.

**Default scale and scale set by hand.** Every new photo is searched for its scale objects on upload. When none is
found, the **default scale** is used (settings `scale.use_default`, `scale.default_top_width_m`,
`scale.default_bottom_width_m`): the scene is taken to be 14.48 m wide along the top edge of the photo and 2.41 m
along the bottom edge, so *k* = photo width / scene width on those rows (100 and 600 px/m on a 1448 px wide photo)
and the two-reference model below gives the change in between. These values were set from a handheld photo of a
muckpile; they are an assumption, stated as a warning on every result that uses them, and should be checked
with the scale guide (bars of one real length and ball-sized circles drawn at five heights) or replaced: by marking
the balls, or by setting the two scene widths by hand in the Scale step. A real reference drawn or found later
replaces the default scale.

**Marking balls.** In the Scale step a click on a ball finds its outline by the ball colour of the settings, as the
automatic search does; nothing is added where there is no ball of that colour. A circle drawn from the centre of a
ball to its edge is fitted to the ball's outline, whatever its colour. Every ball has its own diameter *D*, which can
be changed later: *k* follows at once, while a finished detection keeps the scale it was measured with until the photo
is detected again.

### 3.2 Scale field

In an oblique photo the scale changes across the image. For a planar muckpile surface seen by a pinhole camera, the
local scale of 3-D objects, *k* = *f* / *Z* (focal length over distance), is exactly an affine function of the pixel
position. Granulo therefore fits:

| References | Model | Assumption |
|---|---|---|
| 1 | *k* constant | no perspective (photo taken square to the face) |
| 2 | *k* = *a* + *b*·row | camera not rolled (horizon level); the app warns |
| 3 or more | *k* = *a* + *b*·column + *c*·row, least squares | none; leave-one-out residuals give the scale uncertainty |

The field is not a homography: rocks are 3-D, and rectifying the image as if they lay flat would stretch them by
1/cos θ. Warnings are given when:

- a ball is less than 40 px across: its outline is found to about a pixel, so the scale may be off by several percent;
- the two references are at almost the same height, so the perspective cannot be measured (a constant scale is used);
- three or more references lie on one line (the two-reference model is used);
- the fitted scale reaches zero inside the photo (the horizon is in view): the analysis area must stay well below it;
- the scale changes more than 4 times across the photo, so far fragments are measured with much less resolution.

## 4. Analysis area

The analysis area is the part of the photo that is measured: the include polygon (the whole photo by default) minus
exclusions. The app suggests exclusions for high-visibility clothing or paint, hands and skin, sky, and roads or
other open ground. Open ground is found with the scale: in a pile every point lies within about a block (0.3 m) of a
dark gap between rocks, while a road or a floor has no gaps for metres. Measuring that distance in metres, not
pixels, makes the test work the same near the camera and far from it. Open ground in the upper half of the photo
also takes everything beyond it (a quarry wall, another pile), since that is not the pile being measured. Without
any scale a plainer test for smooth ground is used. On upload every suggestion is applied as the **default area**; the user can keep it, drag its
corners, delete or add outlines, or reset it. An area the user edited is never replaced by the default. The scale
balls and markers are always left out (with a 30 % margin for their shadow), and this follows the scale references
as they are found, added or deleted. Rows whose scale is less than 1/6 of the nearest part of the
photo are cut (setting `area.far_field_ratio`), because rocks there are too small to measure.

Anything that is not broken rock (machinery, a person, the scale balls themselves) must be excluded: the area
measures "solid" pixels, and non-rock solid pixels would be counted as fines.

## 5. Finding fragments

Detection engines produce a label map: every pixel of the analysis area is a fragment, unresolved solid rock, or void
(dark gaps and shadow). The engine is a setting (`segmentation.engine`):

| Engine | Method | Use |
|---|---|---|
| `hybrid` (default) | Classical proposals, outlined by SAM 2.1, then gap-checked merging (below) | best balance of quality and time on a CPU (about 1.5 min per photo) |
| `classical` | Dark gaps between rocks (black top-hat sized to the local scale), distance transform, marker watershed | quick previews; it merges beds of fines into large blobs, so sizes come out too coarse |
| `sam2-auto` | SAM 2.1 automatic mask generation (a grid of point prompts, plus one layer of zoomed crops) | similar outlines to hybrid, over 4 times slower |
| `cellpose` | Cellpose-SAM (optional install) | best outlines; about 4 times the hybrid's time on a CPU (6 min per photo) |
| `custom:<name>` | a model trained with the kit in `training/` | site-specific photos |

**Why dark gaps.** Blasted rock surfaces are mottled, so ordinary edge detection splits rocks along their texture.
The reliable cue is the narrow dark shadow between neighbouring fragments. The classical engine looks for it with a
black top-hat filter whose size follows the expected gap width at the local scale.

**Hybrid engine:**

1. The classical engine finds the dark gaps and proposes fragments, one interior point each.
2. Extra grid points cover solid areas the classical pass left unassigned.
3. The photo is cut into horizontal bands of similar scale; each band is zoomed so that the smallest fragment of
   interest spans enough pixels for SAM, and cut into overlapping tiles.
4. SAM 2.1 (small) draws one outline per prompt; outlines are painted best first and duplicates are dropped.
5. Touching outlines with no dark gap along their shared border are merged, which undoes splits along texture.
6. Rock still unclaimed gets up to three more rounds of prompts, each away from the spots already tried.
7. Classical fragments that SAM missed are added back. The rest stays "unresolved solid", which the fines estimate
   uses (section 8).

**Void.** Dark pixels between rocks are void, not rock. The void threshold comes from a fixed percentile of the
area's brightness and, for the hybrid, SAM 2.1 and Cellpose engines, also from Otsu's threshold within the gap pixels
(`void_otsu`), which separates deep shadow from the dimmer rims of rocks.

**Review and edits.** Outlines can be edited in the browser: delete (the fragment becomes unresolved material, which
counts as fines where it is too small to see), merge, split along a drawn line, and add a fragment by drawing its
outline. Each edit creates a new revision of the label map; earlier revisions are kept and can be restored.
Measurements are recomputed from the edited map.

Detections are cached by photo content, scale, analysis area, engine, engine revision and engine settings, so an
unchanged photo is not detected twice.

**How the engines compare.** All four engines were run on the two sample photos on a 6-core desktop CPU (Intel
i7-8700, no GPU). On a 1448 x 1086 px photo the classical engine took 2 s, the hybrid about 1.5 min, SAM 2.1
automatic about 6.5 min and Cellpose-SAM about 6 min, with 3.5 to 4.7 GB of memory for the last three.

![The same crop of a muckpile photo outlined by each engine](img/engines-hand-detail.jpg)

*The same crop of a muckpile photo outlined by each engine; colours are random per fragment.*

The classical outlines are ragged: they follow the texture on rock faces, so neighbouring rocks merge and large faces
break up. The hybrid and SAM 2.1 outlines follow the rock edges; the hybrid leaves a few rocks without an outline,
and both also outline the wall, the road and machinery unless the analysis area leaves them out. Cellpose-SAM covers
the most rock and ignores the wall, road and tyre, but takes about four times as long as the hybrid. Fragment counts
say little about accuracy (an engine that splits one rock into four counts more), so the comparison on real photos
is visual. The accuracy on synthetic piles, where the true sizes are known, is in section 14.

`scripts/compare_engines.py` repeats both comparisons (`photos` and `synthetic` modes).

## 6. Measuring fragments

Each fragment is measured in metres under the scale field:

- **Area:** *A* = Σ *k(p)*⁻² over the fragment's pixels. This is exact under the field.
- **Lengths** use the fragment's own scale *k_eff* = √(area in px / *A*), which is the local scale for small
  fragments and averages the change across large ones.
- **Size metrics:** ellipse minor and major axes (from the second moments of the outline), equivalent circle
  diameter, minimum and maximum Feret diameters, solidity, and the bounding radius about the centroid.

The size of a fragment is the **ellipse minor axis** by default (setting `psd.size_metric`): of the measures a photo
gives, it is closest to the sieve opening a fragment would pass through.

Fragments cut by the edge of the analysis area are measured from what is visible, so their visible size is only a
lower bound. A "completed" size is estimated for them and exported.

## 7. Sampling corrections

A photo does not see every fragment with the same chance. Large fragments are more often cut by the edge of the
area, and small fragments far away are too small to measure. Two kinds of estimator deal with this:

- The default **local Delesse** curve (section 8.2) works with areas, region by region: each size is judged only where
  it can be resolved, and fragments cut by the edge count by their visible size.
- The **fragment-based** curves (fines options `resolved`, `model` and `manual`) and the maximum-likelihood fit count
  fragments. Each fragment that is seen whole and resolved gets a Horvitz-Thompson weight, the inverse of its chance
  to be seen:

```
clearance c(p) = distance from pixel p to the outside of the area (px) / k(p)        [m]

A fragment with bounding radius R and minor axis D is seen whole and resolved when its centroid p has
    c(p) ≥ R            (it fits inside the area: Miles-Lantuéjoul edge correction)
    k(p) ≥ N_min / D    (it spans at least N_min pixels: resolution correction)

A_adm(R, D) = Σ k⁻² over the area's pixels meeting both conditions                   [m²]
w = A_area / A_adm,   capped at w_max = 4 (setting psd.w_max)
```

The cap keeps a few large fragments, seen in only a small part of the area, from dominating the curve. The admissible
area is tabulated once per photo on a grid of clearance and scale, so every fragment and every sieve size is looked up
without recomputing it.

## 8. From fragments to a grading curve

### 8.1 Size classes and what is counted

All photos share one size grid: steps of 2^¼ anchored at 1 mm, every second point a √2 sieve. Photos of a project are
therefore merged sieve by sieve.

The curve is **by mass**, approximated by projected area. This follows Delesse's principle that the area share of a
constituent on a section equals its volume share. The muckpile surface is not a random section, so this is an
approximation; it is still better than summing ellipsoid volumes of surface fragments, which over-weights coarse
rock. The fragment-based curves can use ellipsoid volume instead (`psd.weighting = "volume"`); the local Delesse
curve is always by area.

### 8.2 Fines: the local Delesse estimator (default)

Fines are the biggest weakness of photo granulometry: particles smaller than a few pixels cannot be outlined. Granulo
counts them where they can be judged:

```
At each sieve size x, only the part R(x) of the area where x is resolvable is used: k(p) ≥ N_min / x.

coarse(x) = real area of fragment pixels in R(x) belonging to fragments of size ≥ x
solid(x)  = real area of all solid pixels in R(x): fragments, smaller fragments and unresolved solid rock
            (dark voids are excluded)

P(x) = 1 - coarse(x) / solid(x),   then made non-decreasing in x (isotonic regression weighted by solid(x))
```

So unresolved solid rock counts as finer than *x*, but only in the region where a fragment of size *x* would have
been seen. *X_min*, the smallest size a photo measures, is the smallest sieve whose resolvable region holds at least
100 fragment-sized areas (setting `psd.min_cells`). Below *X_min* the curve is an estimate from the primary model, drawn
dashed in the app and marked "estimated".

Other fines options (setting `psd.fines`):

| Option | Below X_min |
|---|---|
| `resolved` | nothing: the curve of resolved fragments only (fines ignored) |
| `model` | the share predicted by a model fitted to the resolved curve with left truncation |
| `manual` | a share *f* entered by the user: *P* = *f* + (1 - *f*)·*P*resolved |

Fines numbers are always labelled with how they were obtained.

## 9. Distribution models

Five models are fitted to the measured curve (setting `fit.models`); one is the **primary** model (setting
`fit.primary_model`), which gives the sizes outside the measured range. By default (`best`) the primary model is
the one that fits the measured curve best (see *Choosing the best fit* below).

| Model | Passing *P(x)* | Parameters |
|---|---|---|
| Rosin-Rammler | 1 - exp[-(*x*/*x_c*)^*n*] | characteristic size *x_c* (63.2 % passing), uniformity index *n* |
| Swebrec (Ouchterlony 2005) | 1 / {1 + [ln(*x_max*/*x*) / ln(*x_max*/*x50*)]^*b*} for *x* < *x_max* | median *x50*, upper limit *x_max*, undulation *b* |
| Gates-Gaudin-Schuhmann | (*x*/*k*)^*m*, fitted below P80 | size modulus *k*, distribution modulus *m* |
| Kuz-Ram, fitted (Cunningham 1983, 2005) | 1 - exp[-ln2·(*x*/*x50*)^*n*] | median *x50*, uniformity index *n* |
| Two-component (TCM, Djordjevic 1999) | 1 - (1 - *F_c*)·exp[-(*x*/*a*)^*b*] - *F_c*·exp[-(*x*/*c*)^*d*] | coarse *a*, *b*; fines share *F_c*; fines *c*, *d* |

**Kuz-Ram** is fitted to the measured curve like the others. It is the Rosin-Rammler curve written with the median,
*x_c* = *x50* / (ln 2)^(1/*n*), so the two always fit equally well.

Swebrec often follows the fines end of blasted-rock curves better than Rosin-Rammler. The fines part of the TCM (*c*, *d*) cannot be measured on photos, so those two are fixed (settings
`fit.fixed`) unless sieving data supports them.

**Fitting** (setting `fit.method`):

- `lsq` (default): weighted least squares on the measured curve over [*X_min*, P99], from several starting points,
  within bounds set from the data.
- `mle`: left-truncated, weighted maximum likelihood on the fragment sizes themselves.

Each fit reports R², the root-mean-square difference in share passing (RMSE), the Kolmogorov-Smirnov distance and
the number of points. A fit that fails is shown as failed, never silently replaced.

**Choosing the best fit.** Each model is fitted over its own range (Gates-Gaudin-Schuhmann below about P80), but all
are judged on the same points: the measured curve from *X_min* up to the first point at 99 % passing. R², RMSE and
KS are reported on those points, so they compare across models. The model with the lowest RMSE is the best fit. Only
an exact tie goes to the model with fewer parameters, then to the order of `fit.models`; this happens with
Kuz-Ram and Rosin-Rammler, which give the same curve when fitted to a photo. The choice matters most for the fines:
below *X_min* the fines come from the chosen curve, and models that fit the measured part almost equally can differ
by several points there. The best fit is marked in the app and the exports; a
fixed primary model can still be chosen.

## 10. Merging photos

Setting `merge.mode`:

| Mode | Merge |
|---|---|
| `pooled` (default) | Areas are summed over photos, sieve by sieve, before the curve is formed: coarse(*x*) and solid(*x*) of all photos are added. Close-ups, which resolve fines, and wide shots, which see boulders, each inform the sizes they measure. |
| `equal` | The mean of the photo curves: each photo counts the same. |
| `weighted` | The weighted mean of the photo curves, with each photo's weight (for example tonnes from a payload record). |

**Range over photos.** The 90 % range around the merged curve (setting `merge.level`) is a bootstrap over photos
(400 resamples, setting `merge.n_boot`): photos are drawn with replacement and the merge repeated. It shows how much
the result depends on which photos were taken. It does not include the measurement error of each photo.

Warnings appear when a project has fewer than 5 photos, and photos whose P50 differs strongly from the others
(|z| > 2 on a log scale, with at least 4 photos) are flagged for checking.

## 11. Reported numbers

| Number | Definition |
|---|---|
| P50, P80 | Sizes read off the measured curve by log-linear interpolation. Outside the measured range they come from the primary model and are marked as estimates (≈ in the app). |
| Mean size | The mean by mass: ∫ *x* d*P*, the average size over the whole curve (200 equal steps of passing). Sizes come from the measured curve where it reaches, and from the primary model elsewhere; the mean is marked as an estimate when the model supplies more than 10 % of it. |
| Fines | Share finer than the fines size (default 25 mm, setting `report.fines_m`); usually below *X_min*, so an estimate. |

Every number states whether it was measured or estimated, and from which model.

## 12. Imported data

Other sensors and systems feed Granulo through imports (CSV or JSON, or posted to the API):

| Record | Effect |
|---|---|
| Payload (tonnes per photo) | sets the photo's weight, used by the `weighted` merge |
| Sieving | drawn on the grading chart as a reference curve, with its P50 and P80 |
| Anything else | stored with the project and exported, for later use |

Times without a time zone are read in the importer's time zone. Rows that cannot be used are skipped and listed with
the reason. Records are kept per project (or per photo) and appear in every export.

## 13. Provenance

Each analysis stores the effective settings and their SHA-256, the engine and its revision, the SHA-256 of a trained
model, the Granulo version and the chain of edit revisions. Exports and reports list the engines, models, versions and
settings hash used, so a result can be traced and reproduced.

## 14. Accuracy and limits

- **Synthetic piles.** On synthetic muckpiles with a known size distribution, the hybrid engine estimates P50 within
  about 5 % and P80 within about 2 % (mean absolute error over three piles of 1600 x 1200 px, scale 150 to 700 px/m
  from top to bottom). The classical engine overestimates P50 by 50 to 90 %, because it merges beds of fines into
  large blobs. Measuring the generator's own true outlines misses P50 by up to 2 % and P80 by up to 14 %: with about
  500 rocks per photo, the coarse end of one photo is noisy. Synthetic rocks are simpler than real ones, so treat
  this as an upper bound on accuracy, not a promise.
- **Only the surface is seen.** Photos measure the muckpile surface. Segregation (coarse rock rolling to the toe,
  fines inside the pile) means the surface may not represent the whole pile. Photograph several places and depths
  (see [photo-protocol.md](photo-protocol.md)).
- **Fines are estimated.** Below *X_min* the curve is an estimate. Compare with sieving where you can.
- **Overlap and merging.** Rocks partly hidden by others are measured by their visible part; touching rocks with no
  visible gap may be merged and very textured rocks split. Review the outlines, especially of large fragments, which
  carry most of the mass.
- **Scale.** The scale field assumes the measured surface is roughly planar. Strongly curved or stepped faces need more
  references (three or more give a measured uncertainty).
- **Validation.** Real-photo accuracy has not yet been checked against sieving. Corrected outlines from real photos
  and sieved samples should be used to validate, and to train site models with the kit in `training/`.

## 15. References

- Cunningham, C.V.B. (1983). The Kuz-Ram model for prediction of fragmentation from blasting. *Proc. 1st Int. Symp.
  on Rock Fragmentation by Blasting*, Luleå, 439-453.
- Cunningham, C.V.B. (2005). The Kuz-Ram fragmentation model - 20 years on. *Proc. 3rd EFEE World Conference on
  Explosives and Blasting*, Brighton, 201-210.
- Djordjevic, N. (1999). Two-component model of blast fragmentation. *Proc. 6th Int. Symp. on Rock Fragmentation by
  Blasting*, Johannesburg, 213-219.
- Horvitz, D.G. and Thompson, D.J. (1952). A generalization of sampling without replacement from a finite universe.
  *Journal of the American Statistical Association* 47, 663-685.
- Kuznetsov, V.M. (1973). The mean diameter of the fragments formed by blasting rock. *Soviet Mining Science* 9,
  144-148.
- Miles, R.E. (1974). On the elimination of edge effects in planar sampling. In *Stochastic Geometry*, ed. Harding and
  Kendall, Wiley, 228-247.
- Ouchterlony, F. (2005). The Swebrec function: linking fragmentation by blasting and crushing. *Mining Technology*
  (Trans. IMM A) 114, A29-A44.
- Pachitariu, M., Rariden, M. and Stringer, C. (2025). Cellpose-SAM: superhuman generalization for cellular
  segmentation. *bioRxiv*.
- Ravi, N. et al. (2024). SAM 2: Segment Anything in images and videos. *arXiv* 2408.00714.
- Rosin, P. and Rammler, E. (1933). The laws governing the fineness of powdered coal. *Journal of the Institute of
  Fuel* 7, 29-36.
- Sanchidrián, J.A., Segarra, P., Ouchterlony, F. and López, L.M. (2009). On the accuracy of fragment size measurement
  by image analysis in combination with some distribution functions. *Rock Mechanics and Rock Engineering* 42, 95-116.
- Schuhmann, R. (1940). Principles of comminution, I - size distribution and surface calculations. *AIME Technical
  Publication* 1189.
