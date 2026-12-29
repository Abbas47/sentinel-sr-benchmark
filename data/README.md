# Recorded real inputs

The five folders contain the crops used for the committed measurements. Together
they are about 20 MB; model weights and the full source archives are not included.

Each site includes original Sentinel-2 digital numbers and calibrated reflectance,
the scene classification and validity mask, a separate NAIP aerial reference,
source catalogue records and SHA-256 checksums. The four DC sites also include
categorical land-use labels on a 1 m working grid and tree-area fractions at 2.5 m.
Working grids and categorical resampling are described in the case study.

| Site | Satellite date | Aerial date | Gap |
|---|---|---|---:|
| Michigan | 2024-09-15 | 2024-09-15 | 0 days |
| DC Rock Creek | 2017-07-30 | 2017-07-25 | 5 days |
| DC Anacostia | 2017-07-10 | 2017-07-16 | 6 days |
| DC northeast | 2017-07-30 | 2017-07-25 | 5 days |
| DC southeast | 2017-07-30 | 2017-07-16 | 14 days |

The reference labels have a nominal 2017 date; their exact per-pixel source dates
are not established. Aerial intensities are not satellite surface reflectance.

## Attribution and terms

- **Sentinel-2:** contains modified Copernicus Sentinel data (2017, 2024).
  Source items and asset URLs are recorded in each site's catalogue JSON.
- **NAIP:** USDA Farm Production and Conservation — Business Center, Geospatial
  Enterprise Operations. Accessed through Microsoft Planetary Computer. The
  [NAIP data terms](https://developers.google.com/earth-engine/datasets/catalog/USDA_NAIP_DOQQ#terms-of-use)
  identify the imagery as public-domain information that can be copied and
  distributed with credit.
- **Tree labels:** Chesapeake Conservancy, U.S. Geological Survey and University
  of Vermont Spatial Analysis Laboratory; funded by the EPA Chesapeake Bay Program.
  Chesapeake Bay land-use/land-cover database, 2022 edition, DC 2017 product,
  [doi:10.5066/P981GV1L](https://doi.org/10.5066/P981GV1L), downloaded from
  [PASDA](https://www.pasda.psu.edu/download/usgs/Chesapeake_Bay_LULC/ChesBay_Land_Use_Land_Cover_2022/dc_lulc_2017_2022-Edition.zip).
  The supplied release metadata lists no access constraints and requests credit
  when the data is transferred, altered or analysed. That metadata is retained in
  [metadata_2022-Edition.xml](metadata_2022-Edition.xml).

These are derived research crops. The project's MIT license covers the original
code, not a replacement license for source data or third-party models.
The checkpoint's source revision, download URLs and hashes are in
[model-manifest.json](model-manifest.json).
