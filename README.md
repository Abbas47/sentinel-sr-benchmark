# Does satellite super-resolution help map trees?

[![Tests](https://github.com/Abbas47/sentinel-sr-benchmark/actions/workflows/tests.yml/badge.svg)](https://github.com/Abbas47/sentinel-sr-benchmark/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Sentinel-2 sees the ground in 10 m pixels. A neural network can put the image on a
2.5 m grid, but does that make a better tree map? This project tests a pretrained
**SEN2SRLite** model against ordinary interpolation, separate aerial photographs,
and published tree-canopy labels.

It runs the model on five real image pairs: one in Michigan and four in Washington,
DC. The DC sites take turns being left out of classifier training.

**SEN2SRLite is an existing open model from ESA OpenSR. Its weights were not trained
or fine-tuned here.** The contribution is the data preparation, comparisons,
measurement checks and mapping evaluation.

![Aerial photo, reference canopy map, cubic result and open-model result](results/mapping-example.png)

*Southeast DC, held out from classifier training. Green is tree canopy; gray is
excluded from scoring. The model finds some smaller boundaries, but misses many
individual trees and canopy gaps.*

## Results

Means across the four held-out DC sites. Higher is better.

| Input to the tree classifier | Tree-area overlap (IoU) | Boundary F1 |
|---|---:|---:|
| Nearest interpolation | 0.661 | 0.350 |
| Bilinear interpolation | 0.625 | 0.300 |
| Cubic interpolation | 0.651 | 0.329 |
| Raw SEN2SRLite | **0.674** | **0.404** |
| SEN2SRLite with its official constraint | 0.665 | 0.384 |
| Official constraint + box-mean correction | 0.670 | 0.388 |

![Mean mapping scores and variation between held-out locations](results/scores.png)

- **The gain is small.** The raw model improves mean tree IoU by 0.013 over nearest
  interpolation. Four sites are not enough to establish a broad improvement.
- **Boundaries improve more than area overlap.** Raw-model boundary F1 is 0.404,
  against 0.350 for nearest and 0.329 for cubic interpolation, at a 2.5 m tolerance.
- **Preserving measurements is a different objective.** The raw model changes the
  original spectral values more. Its official constraint lowers mean round-trip
  NDVI error from 0.02490 to 0.00540 across the five images. A further box-mean
  correction makes that error almost zero under this averaging operator; this
  does not prove the added detail is correct.
- **Location matters more than method.** Official-model IoU ranges from 0.314 in
  northeast DC to 0.944 in Rock Creek. These are small crops in one city.

All scores are in [scores.csv](results/scores.csv), [per_site.csv](results/per_site.csv)
and [metrics.json](results/metrics.json). Read the [case study](results/README.md)
for dates, split rules and limits.

### Compared with a separate aerial image

![Michigan: original, interpolation, model variants and independent aerial image](results/michigan-reference.png)

*Michigan, 15 September 2024. The satellite and aerial photographs were acquired
on the same day. Satellite panels share a fixed display stretch. NAIP has different
radiometry and is displayed in its own intensity units.*

The reconstruction does not recover all the aerial detail. A 2.5 m pixel grid is
not evidence of genuine 2.5 m resolving power.

## How it works

| Input | Use |
|---|---|
| Sentinel-2 L2A B02, B03, B04 and B08 | Native 10 m surface-reflectance bands |
| USDA NAIP aerial photographs | Separate image reference, averaged onto a 2.5 m grid |
| Chesapeake Bay 2017 land-use/land-cover labels | Tree-canopy reference for the four DC crops |
| Pinned SEN2SRLite checkpoint | Fresh CPU inference; raw and constrained variants |

Each crop is 1.28 km square: 128 × 128 satellite pixels and 512 × 512 output pixels.
Tree labels are mapped to the output grid by area majority. Forest, other tree
canopy, canopy over developed surfaces and wooded wetlands count as tree canopy.

Three choices keep the mapping comparison separate from tuning:

1. **Whole sites are held out.** Two sites train a Random Forest, a third selects
   its probability threshold, and the fourth is test. The roles rotate.
2. **Every representation uses the same sampled training pixels and settings.**
   Each gets its own classifier. Coordinates are not input features.
3. **Scores use a common mask.** Clouds and uncertain SCL classes, a 10 m buffer,
   missing labels and an 80 m image border are excluded.

This site split applies to the downstream classifiers. Overlap with the pretrained
SR model's original training locations has not been audited.

## Run it

Python 3.11 or 3.12 for the tables and tests; full model inference was run on
Python 3.12, Linux, using CPU PyTorch.

```bash
git clone https://github.com/Abbas47/sentinel-sr-benchmark.git
cd sentinel-sr-benchmark
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
python -m sentinel_sr.summary
```

That rebuilds the tables and score figure from the saved measurements, without
downloading data or a model.

To repeat inference and the classifier comparisons on the included real crops:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[model]'
python -m sentinel_sr.experiment prepare --root run-output
python -m sentinel_sr.experiment run --root run-output
```

`prepare` copies the recorded crops and downloads the pinned model files, about
3.4 MB. No account or API key is needed. `run` writes new predictions, scores,
figures and an HTML report. It refuses to overwrite an existing results directory.

To collect the image pairs again from the public archives:

```bash
python -m sentinel_sr.experiment fetch --root run-output-fresh
python -m sentinel_sr.experiment run --root run-output-fresh
```

The fresh download includes a roughly 30 MB label archive. Archive processing and
geospatial-library changes can affect a new download; recorded input checksums
are in `data/<site>/manifest.json`. Tested package versions are in
[requirements-tested.txt](requirements-tested.txt).

There is also a [Colab notebook](https://colab.research.google.com/github/Abbas47/sentinel-sr-benchmark/blob/main/notebooks/benchmark.ipynb).
Its code cells were syntax-checked; it was not executed in Colab.

## Limits

- Four DC mapping sites do not establish inter-region or global generalisation.
- Aerial/satellite date gaps are 0, 5, 6, 5 and 14 days. The two-week pair is a weaker
  temporal reference. The labels have a nominal 2017 date and their own errors.
- Registration relies on published georeferencing. Residual errors can change
  small-boundary scores; no alignment is fitted to test-reference images.
- NAIP intensities are not surface reflectance. Image-reference scores are
  structural correlations, not cross-sensor reflectance RMSE or PSNR.
- Cloud and coverage limits were adjusted during exploratory data checks before
  classifier scoring. This was not a preregistered study.
- The box correction assumes box averaging, not a calibrated sensor blur model,
  and can create negative values. It is an ablation, not a new trained model.
- No biomass or carbon credits are estimated. There is no direct ranking against
  the earlier S2DR3 demonstration, which used different acquisitions.

## Data and references

1. Aybar et al. (2026), *A radiometrically and spatially consistent super-resolution
   framework for Sentinel-2*, [doi:10.1016/j.rse.2025.115222](https://doi.org/10.1016/j.rse.2025.115222).
   [SEN2SR code](https://github.com/ESAOpenSR/SEN2SR) and
   [pretrained checkpoint](https://huggingface.co/tacofoundation/SEN2SR).
2. Contains modified Copernicus Sentinel data (2017, 2024), accessed through
   [Earth Search](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a).
3. USDA Farm Production and Conservation — Business Center, Geospatial Enterprise
   Operations: [NAIP](https://planetarycomputer.microsoft.com/dataset/naip).
4. Chesapeake Conservancy, USGS and UVM Spatial Analysis Laboratory: Chesapeake
   Bay land-use/land-cover release, [doi:10.5066/P981GV1L](https://doi.org/10.5066/P981GV1L),
   accessed through [PASDA](https://www.pasda.psu.edu/uci/DataSummary.aspx?dataset=1888).

## Provenance

Prepared with AI assistance. See [development and provenance](DEVELOPMENT.md).
This repository evaluates an existing pretrained model; it does not claim its
architecture or weights as original work.

## License

Original code: MIT, see [LICENSE](LICENSE). Data and third-party models retain
their providers' terms; attribution and source metadata are in [data/README.md](data/README.md).
