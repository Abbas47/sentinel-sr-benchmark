"""Georeferenced image operations, calibration and spectral diagnostics."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import rasterio
from rasterio.warp import reproject

BANDS = ("B02", "B03", "B04", "B08")
ASSETS = ("blue", "green", "red", "nir")
ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_TIMEOUT="90")

def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_raster(path, array, transform, crs, descriptions, nodata=np.nan, tags=None):
    array = np.asarray(array)
    if array.ndim == 2:
        array = array[None]
    with rasterio.open(path, "w", driver="GTiff", height=array.shape[1], width=array.shape[2],
                       count=array.shape[0], dtype=array.dtype, crs=crs, transform=transform,
                       nodata=nodata, compress="deflate", tiled=True, blockxsize=256, blockysize=256) as dst:
        dst.write(array)
        dst.descriptions = tuple(descriptions)
        if tags:
            dst.update_tags(**{k: str(v) for k, v in tags.items()})


def read_raster(path, indices=None):
    with rasterio.open(path) as src:
        data = src.read(indices, masked=True).astype("float32").filled(np.nan)
        return data, src.transform, src.crs


def same_grid(source, source_transform, source_crs, shape, transform, crs, method):
    """Warp every band using its CRS and affine transform, never resize by shape alone."""
    result = np.full((source.shape[0], *shape), np.nan, dtype="float32")
    for i, band in enumerate(source):
        reproject(band, result[i], src_transform=source_transform, src_crs=source_crs,
                  dst_transform=transform, dst_crs=crs, src_nodata=np.nan,
                  dst_nodata=np.nan, resampling=method, num_threads=2)
    return result


def calibration(asset, properties):
    """Earth Search COGs can have BOA offset already applied despite STAC offset."""
    rb = asset.get("raster:bands", [{}])[0]
    if "scale" not in rb or "offset" not in rb:
        raise ValueError("Missing radiometric scale/offset; refusing to guess")
    applied = properties.get("earthsearch:boa_offset_applied")
    declared = float(rb["offset"])
    if applied is None and declared != 0:
        raise ValueError("Nonzero offset with unknown BOA offset application")
    return float(rb["scale"]), 0.0 if applied is True else declared


def fresh_directory(path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Output already exists: {path}. Choose a new directory.")
    path.mkdir(parents=True)
    return path


def metrics(reference, prediction, valid):
    if reference.shape != prediction.shape or valid.shape != reference.shape[1:]:
        raise ValueError("Metric grids/shapes differ")
    valid = valid & np.all(np.isfinite(reference) & np.isfinite(prediction), axis=0)
    if not valid.any():
        raise ValueError("No valid overlapping pixels")
    a, b = reference[:, valid].astype("float64"), prediction[:, valid].astype("float64")
    delta = b - a
    rmse = np.sqrt(np.mean(delta ** 2, axis=1))
    norm = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    keep = norm > 1e-12
    angles = np.degrees(np.arccos(np.clip(np.sum(a[:, keep] * b[:, keep], axis=0) / norm[keep], -1, 1)))
    # Do not clip reflectance for statistics; clipping could conceal radiometric failures.
    def ndvi(x):
        den = x[3] + x[2]
        return np.divide(x[3] - x[2], den, out=np.full_like(den, np.nan), where=np.abs(den) > 1e-8)
    nd = np.abs(ndvi(a) - ndvi(b))
    nd = nd[np.isfinite(nd)]
    return dict(valid_pixels=int(valid.sum()), bands={band: dict(
        rmse=float(rmse[i]), mae=float(np.mean(np.abs(delta[i]))),
        bias=float(delta[i].mean()),
        psnr_range_1_db=float(-20 * math.log10(rmse[i])) if rmse[i] > 0 else None)
        for i, band in enumerate(BANDS)},
        mean_spectral_angle_deg=float(angles.mean()) if len(angles) else None,
        ndvi_mae=float(nd.mean()) if len(nd) else None)


def average_blocks(a, factor):
    bands, h, w = a.shape
    if h % factor or w % factor:
        raise ValueError("Block average needs dimensions divisible by factor")
    return a.reshape(bands, h // factor, factor, w // factor, factor).mean(axis=(2, 4))


def rgb(a):
    # One fixed stretch for every image, no independent histogram matching.
    return np.clip(np.nan_to_num(a[[2, 1, 0]].transpose(1, 2, 0)) / 0.30, 0, 1) ** (1 / 2.2)
