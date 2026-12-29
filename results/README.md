# Five-image reference test and four-site mapping pilot

The experiment runs pretrained SEN2SRLite on five recorded real Sentinel-2 crops.
Every representation starts with the same four native 10 m bands. Interpolation
and model outputs use a 2.5 m grid. Independent observations come from NAIP aerial
imagery and the published Chesapeake Bay land-use/land-cover product.

## Image comparisons

![Same-day Michigan satellite and aerial comparison](michigan-reference.png)

The Michigan satellite and aerial images were both acquired on 15 September 2024.
Satellite panels use one fixed display stretch. The aerial panel is shown in its
own uncalibrated intensity units, so brightness differences are not a reflectance
error measurement. Image-reference diagnostics are luminance and gradient-magnitude
correlation. No reference image is used to adjust the SR output.

![DC southeast reconstruction and independent aerial imagery](dc_southeast-reference.png)

The DC southeast pair has a 14-day gap, the longest in the pilot. Treat it as a
weaker temporal reference. All dates, source IDs and clear-pixel fractions are in
[sites.csv](sites.csv).

## Mapping protocol

Each of four folds has two training sites, one validation site and one test site.
The validation site selects a probability threshold from 0.20 to 0.80 in steps of
0.05, maximising tree IoU. Test labels do not select a threshold.

For every input representation, a separate Random Forest uses the same sampled
training pixels and settings: 64 trees, maximum depth 14, minimum 12 samples per
leaf, balanced classes and seed 2026. Training samples contain at most 5,000 pixels
per class per training site. Features are the four reflectance bands, NDVI and a
3 × 3 local NIR mean. Coordinates are not features.

The target includes forest, other tree canopy, canopy over developed surfaces and
wooded wetland classes. The reference's own attribute table defines the classes.
Categorical labels are reprojected by nearest neighbour to a 1 m working grid,
then area-averaged to the 2.5 m grid. At least 50% tree area means tree canopy.
Pixels with incomplete label coverage are excluded.

All methods share the valid-area mask: SCL classes 4/5/6, with a 10 m buffer around
invalid areas and an 80 m outer border excluded. Image crops must be at least 85%
clear. Boundary F1 allows a distance of one output pixel, or 2.5 m.

![Published reference and held-out predictions](mapping-example.png)

The southeast example was fixed in the reporting code, not chosen for the best
score. The full results are in [per_site.csv](per_site.csv), including split roles,
thresholds, retained pixel counts and confusion matrices.

## Spectral consistency

Reconstructed pixels are area-averaged back into each original 10 m footprint.
That gives per-band RMSE, bias and MAE, spectral angle and NDVI error against the
original observations. This is a measurement-preservation diagnostic, not proof
of correct detail at 2.5 m.

The raw CNN, official constrained model and extra box-mean correction are separate
ablations. The extra correction keeps within-footprint contrasts while shifting
their mean to match the original. It can create negative values and is not a
calibrated sensor blur model. Nearest interpolation also preserves the original
means while recovering no new detail.

## Interpretation

Mean gains are modest. The raw model has the best mapping scores here, but changes
the original spectra more than its constrained variants. The poorest official-model
test site has IoU 0.314 and the best has 0.944. Differences between sites are much
larger than differences between the representations.

The site holdout applies to the mapping classifiers. SEN2SRLite was pretrained on
SEN2NAIPv2, and overlap with these geographic locations has not been audited.
There is no claim of globally unseen SR training geography or national accuracy.

The label product has a nominal year and its own errors. Registration uses supplied
georeferencing, including NAD83/WGS84 conversion; residual errors can change fine
boundary scores. No alignment or colour matching is fitted to the test reference.

Cloud and coverage criteria were adjusted during exploratory data-availability
checks before DC mapping inference and scoring. This is not a preregistered study.
The initially inspected Virginia service returned no-data labels, so this pilot
uses the authoritative raw DC release. The northern crop was adjusted for survey
coverage. None of these selections used a mapping model's score.

## Rebuild

From the repository root, `python -m sentinel_sr.summary` rebuilds the tables and
score plot from [metrics.json](metrics.json). The main README explains how to repeat
the model and classifier run on the committed crops. Source and model hashes,
versions, split roles and the sequential reproducibility check are retained in
the measurements. The sequential rerun produced identical macro scores.
