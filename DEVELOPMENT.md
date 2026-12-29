# Development and provenance

This is a portfolio evaluation prepared with AI assistance. SEN2SRLite's pretrained
architecture and weights come from ESA OpenSR; they were not designed, trained or
fine-tuned for this project. The Random Forest tree classifiers are fitted within
the recorded site splits.

The original workflow explored an existing public Gamma Earth S2DR3 output at 1 m.
The published project focuses on fresh open-model inference at 2.5 m with separate
reference imagery and labels. Those two experiments use different acquisitions
and are not a direct ranking of the models.

## Verification

- The original five-site model and mapping experiment was executed on CPU,
  using Python 3.12 and SEN2SR 0.8.5.
- The source crops and checkpoint hashes are recorded. The checkpoint revision
  is pinned in the package, and its downloaded files are verified before use.
- Mapping was repeated sequentially after an upstream threaded warning-filter
  race generated excessive warnings. All macro scores were unchanged.
- Tests cover calibration, grid registration, masks, known metric values,
  box-mean consistency, boundary scoring and treating NAIP's fourth band as NIR
  rather than transparency.
- The GitHub-ready package layout passed all 18 tests. Its complete five-image
  inference and four-fold mapping run reproduced every committed macro score
  exactly after reorganisation.
- Colab cells were syntax-checked; the notebook was not executed in Colab.

Install with `python -m pip install -e '.[dev]'`, then run `python -m pytest -q`
and `python -m sentinel_sr.summary`. Model inference additionally needs `.[model]`.
GitHub Actions checks tests and the summary workflow on Python 3.11 and 3.12;
the badge and Actions tab show the current status.

## What is supplied

The repository contains the original evaluation code, real cropped inputs,
source metadata, measured scores, figures and a notebook. The provider loader
is downloaded only as provenance; the pipeline does not dynamically execute it.
Weights and full source archives stay outside the repository.

Input/output band order in the project is B02, B03, B04, B08. The model adapter
changes this to its documented B04, B03, B02, B08 order for inference, then restores
the project order. Statistics are not clipped or histogram-matched to hide errors.

`prepare` stages the recorded inputs and checkpoint for a repeat run. `fetch`
collects new copies from public archives, which may change as providers reprocess
data. Neither needs a Gamma Earth account, Google Earth Engine account or API key.

## Limits

Four mapping sites within DC are an exploratory local pilot. Pretraining overlap,
independent fine registration and inter-region generalisation are not established.
Label errors and date gaps can affect results. No significance claim, biomass
estimate or carbon-credit calculation is made.

Original code is MIT. The source data and pretrained model retain their providers'
terms and attribution; see the main README and `data/README.md`.
