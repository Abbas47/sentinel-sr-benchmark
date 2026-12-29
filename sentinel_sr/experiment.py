"""2.5 m reference-image and tree-canopy benchmark, with fresh open-model inference."""
from __future__ import annotations

import argparse
import io
import json
import platform
import shutil
import time
import struct
import zipfile
from datetime import date, datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import rasterio
import requests
from affine import Affine
from rasterio.enums import Resampling
from rasterio.warp import transform as warp_coordinates
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds
from scipy.ndimage import binary_dilation, binary_erosion, sobel, uniform_filter

from .raster import (ASSETS, BANDS, ENV, average_blocks, calibration, dump,
                  metrics, read_raster, rgb, same_grid, sha256, write_raster)

LABEL_ARCHIVE = "https://www.pasda.psu.edu/download/usgs/Chesapeake_Bay_LULC/ChesBay_Land_Use_Land_Cover_2022/dc_lulc_2017_2022-Edition.zip"
PC = "https://planetarycomputer.microsoft.com/api/stac/v1"
EARTH = "https://earth-search.aws.element84.com/v1"
MODEL_REPO = "tacofoundation/SEN2SR"
MODEL_DIR = "SEN2SRLite/NonReference_RGBN_x4"
TREE_CLASSES = {24, 25, 26, 27, 41, 42, 64, 65, 74, 75, 94, 95}
SITES = [
    dict(id="michigan", lon=-83.74, lat=43.45, year=2024, mapping=False),
    dict(id="dc_rock_creek", lon=-77.05, lat=38.95, year=2017, mapping=True),
    dict(id="dc_anacostia", lon=-76.95, lat=38.91, year=2017, mapping=True),
    dict(id="dc_northeast", lon=-77.02, lat=38.97, year=2017, mapping=True),
    dict(id="dc_southeast", lon=-76.98, lat=38.86, year=2017, mapping=True),
]
METHODS = ("nearest", "bilinear", "cubic", "lite_raw", "lite", "lite_block_consistent")
MARGIN = 32  # common 80 m evaluation border, in 2.5 m pixels
MIN_CLEAR_FRACTION = 0.85
MAX_GAP_DAYS = 14


def get_json(url, params=None):
    response = requests.get(url, params=params, timeout=90)
    response.raise_for_status()
    obj = response.json()
    if "error" in obj:
        raise RuntimeError(f"Provider error at {url}: {obj['error']}")
    return obj


def download(url, path, params=None):
    response = requests.get(url, params=params, timeout=120)
    response.raise_for_status()
    Path(path).write_bytes(response.content)


def fetch_model(root):
    out = root / "weights"
    out.mkdir(exist_ok=True)
    manifest = json.loads(Path(__file__).with_name("model.json").read_text())
    for name in ("model.safetensor", "hard_constraint.safetensor", "mlm.json", "load.py"):
        if not (out / name).exists():
            download(manifest["urls"][name], out / name)
        if sha256(out / name) != manifest["sha256"][name]:
            raise ValueError(f"Pinned model checksum mismatch: {out / name}")
    # Provider loader is archived for provenance, never dynamically executed.
    dump(out / "manifest.json", manifest)


def prepare(root):
    """Stage the committed real crops and obtain the recorded checkpoint."""
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    source=Path(__file__).resolve().parents[1]/"data"
    if not source.is_dir():
        raise FileNotFoundError("Run prepare from a repository checkout containing data/, or use fetch")
    for site in SITES:
        target=root/"data"/site["id"]
        if not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copytree(source/site["id"],target)
        verify_files(target)
    shutil.copy2(source/"label-class-table.json",root/"label-class-table.json")
    fetch_model(root)
    print(f"Prepared the committed five-site experiment: {root}",flush=True)


def verify_files(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    for name, expected in manifest["sha256"].items():
        if sha256(directory / name) != expected:
            raise ValueError(f"Data checksum mismatch: {directory / name}")
    return manifest


def fetch_labels(root):
    """Use authoritative raw DC labels; the initially inspected VIMS service had no data."""
    out=root/'label-source';out.mkdir(exist_ok=True)
    tif=out/'dc_lulc_2017_2022-Edition.tif'
    if not tif.exists():
        response=requests.get(LABEL_ARCHIVE,timeout=120);response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            for name in archive.namelist():
                if '.ovr' not in name and not name.endswith('.pdf'):
                    (out/Path(name).name).write_bytes(archive.read(name))
    # Attribute definitions come from the raw raster's own DBF table.
    b=next(out.glob('*.dbf')).read_bytes()
    count=struct.unpack_from('<I',b,4)[0]
    header,record_length=struct.unpack_from('<HH',b,8)
    fields=[];offset=32
    while b[offset]!=13:
        d=b[offset:offset+32]
        fields.append((d[:11].split(b'\0')[0].decode(),chr(d[11]),d[16]));offset+=32
    features=[]
    for i in range(count):
        row=b[header+i*record_length:header+(i+1)*record_length]
        if row[:1]==b'*':continue
        pos=1;attrs={}
        for name,kind,length in fields:
            val=row[pos:pos+length].decode('latin1').strip();pos+=length
            attrs[name]=int(val) if name=='Value' else val
        features.append(dict(attributes=attrs))
    table=dict(source_url=LABEL_ARCHIVE,features=features)
    dump(root/'label-class-table.json',table)
    dump(out/'manifest.json',dict(source_url=LABEL_ARCHIVE,
         sha256={p.name:sha256(p) for p in out.iterdir() if p.is_file() and p.name!='manifest.json'}))
    return tif,{f['attributes']['Value']:f['attributes']['LandUse'] for f in features}


def read_remote_grid(url, shape, transform, crs, method=Resampling.average, indexes=None):
    with rasterio.open(url) as src:
        bounds=rasterio.transform.array_bounds(*shape,transform)
        native_bounds=transform_bounds(crs,src.crs,*bounds,densify_pts=21)
        floating=from_bounds(*native_bounds,src.transform)
        left=max(0,int(np.floor(floating.col_off))-2)
        top=max(0,int(np.floor(floating.row_off))-2)
        right=min(src.width,int(np.ceil(floating.col_off+floating.width))+2)
        bottom=min(src.height,int(np.ceil(floating.row_off+floating.height))+2)
        if right<=left or bottom<=top:
            return np.full((len(indexes or range(src.count)),*shape),np.nan,dtype='float32')
        window=Window(left,top,right-left,bottom-top)
        a=src.read(indexes=indexes,window=window,masked=False).astype('float32')
        # NAIP's fourth band is NIR, even when an old TIFF declares alpha. Do not
        # alpha-weight the spectral values or mask a valid zero in one band.
        if src.nodata is not None:
            invalid=np.all(a==src.nodata,axis=0)
            a[:,invalid]=np.nan
        return same_grid(a,src.window_transform(window),src.crs,shape,transform,crs,method)


def fetch_site(root, site, class_table, label_source):
    out = root / "data" / site["id"]
    if (out / "manifest.json").exists():
        manifest=verify_files(out)
        if manifest.get('raster_reader_version') != 2:
            aerial=json.loads((out/'naip-item.json').read_text())
            with rasterio.open(out/'original-10m.tif') as src:
                high_transform=src.transform*Affine.scale(.25);crs=src.crs
            signed=get_json('https://planetarycomputer.microsoft.com/api/sas/v1/sign',{'href':aerial['assets']['image']['href']})['href']
            with rasterio.Env(**ENV):
                a=read_remote_grid(signed,(512,512),high_transform,crs,Resampling.average,[1,2,3,4])
            if not np.isfinite(a).all():raise ValueError('Incomplete cached aerial reference')
            write_raster(out/'aerial-dn-2p5m.tif',a[[2,1,0,3]],high_transform,crs,BANDS,
                         tags={'units':'NAIP_DN_0_255','native_gsd_m':aerial['properties']['gsd']})
            manifest['raster_reader_version']=2
            manifest['sha256']['aerial-dn-2p5m.tif']=sha256(out/'aerial-dn-2p5m.tif')
            dump(out/'manifest.json',manifest)
        print(f"Verified cached data: {site['id']}", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    lon, lat, year = site["lon"], site["lat"], site["year"]
    query = dict(collections="naip", bbox=f"{lon-.012},{lat-.008},{lon+.012},{lat+.008}",
                 datetime=f"{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z", limit=30)
    aerials = get_json(PC + "/search", query)["features"]
    if not aerials:
        raise ValueError(f"No aerial reference for {site['id']}")
    # Prefer the aerial tile whose published centroid is closest to the test point.
    aerials.sort(key=lambda f: (f["properties"].get("proj:centroid", {}).get("lat", lat)-lat)**2 +
                 (f["properties"].get("proj:centroid", {}).get("lon", lon)-lon)**2)
    for aerial in aerials:
        naip_day = aerial["properties"]["datetime"][:10]
        d = date.fromisoformat(naip_day)
        s2s = get_json(EARTH + "/search", dict(collections="sentinel-2-l2a",
            bbox=f"{lon-.001},{lat-.001},{lon+.001},{lat+.001}",
            datetime=f"{d-timedelta(days=MAX_GAP_DAYS)}T00:00:00Z/{d+timedelta(days=MAX_GAP_DAYS)}T23:59:59Z", limit=60))["features"]
        s2s.sort(key=lambda f: (abs((date.fromisoformat(f["properties"]["datetime"][:10])-d).days),
                               f["properties"].get("eo:cloud_cover", 100)))
        for item in s2s:
            with rasterio.Env(**ENV):
                with rasterio.open(item["assets"]["red"]["href"]) as red:
                    x, y = warp_coordinates("EPSG:4326", red.crs, [lon], [lat])
                    row, col = red.index(x[0], y[0])
                    # Snap to even pixel offsets to maintain registration to 20 m SCL.
                    win = Window(((col-64)//2)*2, ((row-64)//2)*2, 128, 128)
                    transform, crs = red.window_transform(win), red.crs
                scl = read_remote_grid(item["assets"]["scl"]["href"], (128,128), transform, crs,
                                       Resampling.nearest, [1])[0]
                valid = np.isin(scl, [4,5,6])
                if valid.mean() < MIN_CLEAR_FRACTION:
                    print(f"{site['id']}: reject {item['id']} local clear fraction {valid.mean():.1%}",flush=True)
                    continue
                high_transform = transform * Affine.scale(0.25)
                unsigned_aerial_url = aerial["assets"]["image"]["href"]
                # Transient Azure SAS URLs remain in memory; save only public source URLs.
                signed = get_json("https://planetarycomputer.microsoft.com/api/sas/v1/sign",
                                  {"href": unsigned_aerial_url})["href"]
                naip_rgbn = read_remote_grid(signed, (512,512), high_transform, crs,
                                             Resampling.average, [1,2,3,4])
                aerial_sources=[aerial]
                if not np.isfinite(naip_rgbn).all():
                    # A test crop can cross a NAIP tile boundary. Mosaic only
                    # tiles from the exact same survey day; never mix seasons.
                    for peer in aerials:
                        if peer['id']==aerial['id'] or peer['properties']['datetime'][:10]!=naip_day:
                            continue
                        peer_signed=get_json('https://planetarycomputer.microsoft.com/api/sas/v1/sign',
                            {'href':peer['assets']['image']['href']})['href']
                        extra=read_remote_grid(peer_signed,(512,512),high_transform,crs,Resampling.average,[1,2,3,4])
                        fill=~np.all(np.isfinite(naip_rgbn),axis=0) & np.all(np.isfinite(extra),axis=0)
                        if fill.any():
                            naip_rgbn[:,fill]=extra[:,fill];aerial_sources.append(peer)
                        if np.isfinite(naip_rgbn).all():break
                if np.all(np.isfinite(naip_rgbn), axis=0).mean() < 0.999:
                    print(f"{site['id']}: reject aerial {aerial['id']} complete fraction {np.all(np.isfinite(naip_rgbn),axis=0).mean():.1%}",flush=True)
                    break  # try a different aerial tile, not an incomplete reference
                refl, raw, corrections = [], [], {}
                for band, key in zip(BANDS, ASSETS):
                    print(f"{site['id']}: fetch {item['id']} {band}", flush=True)
                    asset = item["assets"][key]
                    dn = read_remote_grid(asset["href"], (128,128), transform, crs,
                                          Resampling.nearest, [1])[0]
                    scale, offset = calibration(asset, item["properties"])
                    refl.append(dn*scale+offset)
                    raw.append(dn)
                    corrections[band] = dict(scale=scale, effective_offset=offset,
                         declared_offset=asset["raster:bands"][0]["offset"],
                         boa_offset_applied=item["properties"].get("earthsearch:boa_offset_applied"))
            refl = np.array(refl, dtype="float32")
            valid &= np.all(np.isfinite(refl), axis=0)
            if valid.mean() < MIN_CLEAR_FRACTION or not np.isfinite(refl).all():
                continue
            write_raster(out/"original-10m.tif", refl, transform, crs, BANDS)
            write_raster(out/"original-dn-10m.tif", np.array(raw,dtype="float32"), transform, crs, BANDS)
            write_raster(out/"scl-10m.tif", scl.astype("uint8"), transform, crs, ["SCL"], 0)
            write_raster(out/"valid-10m.tif", valid.astype("uint8"), transform, crs, ["valid"], 0)
            # Raw NAIP DN intensities are NOT surface reflectance.
            write_raster(out/"aerial-dn-2p5m.tif", naip_rgbn[[2,1,0,3]], high_transform, crs, BANDS,
                         tags={"units":"NAIP_DN_0_255", "native_gsd_m":aerial['properties']['gsd']})
            if site["mapping"]:
                bounds = rasterio.transform.array_bounds(128,128,transform)
                native_transform=transform*Affine.scale(.1)
                label_crop=read_remote_grid(str(label_source),(1280,1280),native_transform,crs,Resampling.nearest,[1])
                write_raster(out/"landuse-1m.tif",label_crop,native_transform,crs,["land_use_class"])
                with rasterio.open(out/"landuse-1m.tif") as src:
                    labels = src.read(1,masked=True)
                    label_valid = ~np.ma.getmaskarray(labels) & np.isin(labels.data,list(class_table))
                    unknown = set(np.unique(labels.data[~np.ma.getmaskarray(labels)])) - set(class_table) - {0,255}
                    if unknown or label_valid.mean() < 0.98 or src.count != 1:
                        raise ValueError("Unrecognised or incomplete categorical label raster")
                    # Verify the export is raw geographic class data, not a rendered preview.
                    if src.crs != crs or src.res != (1,1):
                        raise ValueError("Label server returned an unexpected grid")
                    binary = np.where(label_valid, np.isin(labels.data,list(TREE_CLASSES)), np.nan).astype("float32")
                    fraction = same_grid(binary[None],src.transform,src.crs,(512,512),high_transform,crs,Resampling.average)[0]
                    coverage=same_grid(label_valid[None].astype('float32'),src.transform,src.crs,(512,512),high_transform,crs,Resampling.average)[0]
                    fraction[coverage<.999]=np.nan
                if np.isfinite(fraction).mean()<.98:
                    raise ValueError("Insufficient independent tree-label coverage")
                write_raster(out/"tree-fraction-2p5m.tif",fraction,high_transform,crs,["tree_fraction"])
            dump(out/"sentinel-item.json",item)
            dump(out/"naip-item.json",aerial)
            dump(out/"naip-mosaic-items.json",aerial_sources)
            dump(out/"manifest.json",dict(site=site,source_scene=item["id"],
                raster_reader_version=2,
                sentinel_date=item["properties"]["datetime"], aerial_date=aerial["properties"]["datetime"],
                temporal_gap_days=abs((date.fromisoformat(item['properties']['datetime'][:10])-d).days),
                original_valid_fraction=float(valid.mean()), calibration=corrections,
                minimum_clear_fraction=MIN_CLEAR_FRACTION,
                aerial_source_url=unsigned_aerial_url, reference_units="Uncalibrated NAIP DN intensities",
                aerial_source_urls=[a['assets']['image']['href'] for a in aerial_sources],
                label_source_url=LABEL_ARCHIVE if site['mapping'] else None,
                label_nominal_year=2017 if site['mapping'] else None,
                label_timing="Nominal 2017 product, not an exact per-pixel acquisition date" if site['mapping'] else None,
                model_training_overlap="Not audited; held-out sites apply only to downstream mapping classifier",
                sha256={p.name:sha256(p) for p in out.iterdir() if p.is_file()}))
            print(f"Saved {site['id']}; aerial/S2 gap {abs((date.fromisoformat(item['properties']['datetime'][:10])-d).days)} days",flush=True)
            return
    raise ValueError(f"No complete clear aerial/Sentinel pair within {MAX_GAP_DAYS} days for {site['id']}")


def fetch(root):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    fetch_model(root)
    label_source,class_table=fetch_labels(root)
    if not all("Tree Canopy" in class_table.get(c,'Tree Canopy') or "Forest" in class_table.get(c,'Forest') for c in TREE_CLASSES):
        raise ValueError("Provider class definitions no longer agree with tree-canopy mapping")
    for site in SITES:
        fetch_site(root,site,class_table,label_source)


def block_consistent(lr, sr, factor=4):
    """Keep high-frequency residuals but enforce means under a stated box model."""
    correction = lr-average_blocks(sr,factor)
    return sr+np.repeat(np.repeat(correction,factor,axis=1),factor,axis=2)


def binary_scores(y, pred, valid, tolerance=1):
    y, pred, valid=np.asarray(y,bool),np.asarray(pred,bool),np.asarray(valid,bool)
    tp=int((y & pred & valid).sum()); fp=int((~y & pred & valid).sum()); fn=int((y & ~pred & valid).sum())
    tn=int((~y & ~pred & valid).sum())
    safe=lambda a,b: float(a/b) if b else None
    # Exclude mask/outer-edge artefacts from boundary scoring.
    interior=binary_erosion(valid,iterations=tolerance+1,border_value=0)
    by=(y ^ binary_erosion(y)) & interior
    bp=(pred ^ binary_erosion(pred)) & interior
    precision=safe((bp & binary_dilation(by,iterations=tolerance)).sum(),bp.sum())
    recall=safe((by & binary_dilation(bp,iterations=tolerance)).sum(),by.sum())
    bf1=2*precision*recall/(precision+recall) if precision is not None and recall is not None and precision+recall else 0.0
    return dict(valid_pixels=int(valid.sum()),tree_iou=safe(tp,tp+fp+fn),tree_f1=safe(2*tp,2*tp+fp+fn),
                boundary_f1=float(bf1),boundary_tolerance_m=2.5,confusion=dict(tp=tp,fp=fp,fn=fn,tn=tn))


def mapping_features(a):
    red,nir=a[2],a[3]
    ndvi=np.divide(nir-red,nir+red,out=np.zeros_like(red),where=np.abs(nir+red)>1e-6)
    # Same physical feature window for every 2.5 m representation.
    local=uniform_filter(nir,size=3,mode="reflect")
    return np.concatenate([a,ndvi[None],local[None]],axis=0).reshape(6,-1).T


def correlation(a,b,valid):
    valid=valid & np.isfinite(a) & np.isfinite(b)
    a,b=a[valid].astype("float64"),b[valid].astype("float64")
    if len(a)<2 or a.std()<1e-10 or b.std()<1e-10:
        return None
    return float(np.corrcoef(a,b)[0,1])


def reference_structure(sr,aerial,valid):
    # Correlation is used instead of treating NAIP DNs as S2 reflectance.
    luminance=lambda a: 0.2126*a[2]+0.7152*a[1]+0.0722*a[0]
    a,b=luminance(sr),luminance(aerial)
    ga=np.hypot(sobel(a,axis=0),sobel(a,axis=1));gb=np.hypot(sobel(b,axis=0),sobel(b,axis=1))
    return dict(luminance_correlation=correlation(a,b,valid),gradient_magnitude_correlation=correlation(ga,gb,valid),
                interpretation="Cross-sensor structure diagnostic, not reflectance RMSE or proof of resolved detail")


def infer(root):
    import torch
    import safetensors.torch
    from sen2sr.models.opensr_baseline.cnn import CNNSR
    from sen2sr.models.tricks import HardConstraint
    from sen2sr.nonreference import srmodel
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    verify_files(root/"weights")
    raw=CNNSR(4,4,24,4,True,False,6).eval()
    raw.load_state_dict(safetensors.torch.load_file(root/"weights/model.safetensor"))
    hc=HardConstraint(low_pass_mask=safetensors.torch.load_file(root/"weights/hard_constraint.safetensor")["weights"],device="cpu")
    model=srmodel(raw,hc,"cpu").eval()
    records={}
    for site in SITES:
        site_id=site['id'];data=root/"data"/site_id;out=root/"predictions"/site_id
        out.mkdir(parents=True,exist_ok=True)
        source=verify_files(data)
        lr,transform,crs=read_raster(data/"original-10m.tif")
        if lr.shape != (4,128,128) or not np.isfinite(lr).all():
            raise ValueError("Input must be a complete finite 4x128x128 reflectance tile")
        high_transform=transform*Affine.scale(.25)
        inp=torch.from_numpy(lr[[2,1,0,3]].copy())[None]
        start=time.perf_counter()
        with torch.inference_mode():
            learned_raw=raw(inp)[0].numpy()[[2,1,0,3]]
            learned=model(inp)[0].numpy()[[2,1,0,3]]
        elapsed=time.perf_counter()-start
        arrays={name:same_grid(lr,transform,crs,(512,512),high_transform,crs,Resampling[name])
                for name in ("nearest","bilinear","cubic")}
        arrays.update(lite_raw=learned_raw,lite=learned,lite_block_consistent=block_consistent(lr,learned))
        vm,_,_=read_raster(data/"valid-10m.tif")
        clear=binary_erosion(vm[0]==1,iterations=1,border_value=1)
        valid=np.repeat(np.repeat(clear,4,axis=0),4,axis=1)
        valid[:MARGIN]=False;valid[-MARGIN:]=False;valid[:,:MARGIN]=False;valid[:,-MARGIN:]=False
        aerial,_,_=read_raster(data/"aerial-dn-2p5m.tif")
        scores={}
        for name,a in arrays.items():
            if a.shape!=(4,512,512) or not np.isfinite(a).all():
                raise ValueError(f"Invalid model output: {site_id}/{name}")
            write_raster(out/f"{name}-2p5m.tif",a,high_transform,crs,BANDS,
                tags={"units":"surface_reflectance","method":name,"source_scene":source['source_scene']})
            roundtrip=metrics(lr,average_blocks(a,4),valid.reshape(128,4,128,4).all(axis=(1,3)))
            scores[name]=dict(roundtrip=roundtrip,reference_structure=reference_structure(a,aerial,valid),
                negative_fraction=float((a[:,valid]<0).mean()))
        records[site_id]=dict(source=source,inference_cpu_seconds=elapsed,scores=scores)
        print(f"Fresh CPU inference complete: {site_id}, {elapsed:.2f}s for raw + constrained outputs",flush=True)
    return records


def mapping(root):
    from sklearn.ensemble import RandomForestClassifier
    names=[s['id'] for s in SITES if s['mapping']]
    labels={};masks={};arrays={}
    for name in names:
        fraction,_,_=read_raster(root/"data"/name/"tree-fraction-2p5m.tif")
        labels[name]=fraction[0]>=.5
        vm,_,_=read_raster(root/"data"/name/"valid-10m.tif")
        clear=binary_erosion(vm[0]==1,iterations=1,border_value=1)
        v=np.repeat(np.repeat(clear,4,0),4,1)
        v &= np.isfinite(fraction[0])
        v[:MARGIN]=False;v[-MARGIN:]=False;v[:,:MARGIN]=False;v[:,-MARGIN:]=False
        masks[name]=v
        arrays[name]={m:read_raster(root/"predictions"/name/f"{m}-2p5m.tif")[0] for m in METHODS}
    folds=[]
    for i,test in enumerate(names):
        validation=names[(i+1)%len(names)]
        train=[name for name in names if name not in (test,validation)]
        sampled={}
        rng=np.random.default_rng(2026+i)
        for name in train:
            idx=[]
            for cls in (False,True):
                candidates=np.flatnonzero((masks[name] & (labels[name]==cls)).ravel())
                if not len(candidates):raise ValueError(f"Missing mapping class in {name}")
                idx.extend(rng.choice(candidates,size=min(5000,len(candidates)),replace=False))
            sampled[name]=np.array(idx)
        fold=dict(test=test,validation=validation,train=train,scores={})
        valid_val=masks[validation].ravel();y_val=labels[validation].ravel()[valid_val]
        for method in METHODS:
            xs=[mapping_features(arrays[n][method])[sampled[n]] for n in train]
            ys=[labels[n].ravel()[sampled[n]] for n in train]
            clf=RandomForestClassifier(n_estimators=64,max_depth=14,min_samples_leaf=12,
                                      random_state=2026,n_jobs=1,class_weight="balanced")
            clf.fit(np.concatenate(xs),np.concatenate(ys))
            val_p=clf.predict_proba(mapping_features(arrays[validation][method])[valid_val])[:,1]
            thresholds=np.linspace(.2,.8,13)
            def iou(t):
                pred=val_p>=t
                return (pred & y_val).sum()/max(1,(pred | y_val).sum())
            threshold=float(thresholds[np.argmax([iou(t) for t in thresholds])])
            p=clf.predict_proba(mapping_features(arrays[test][method]))[:,1].reshape(512,512)
            pred=p>=threshold
            score=binary_scores(labels[test],pred,masks[test])
            score['threshold_selected_on_validation']=threshold
            fold['scores'][method]=score
            with rasterio.open(root/"data"/test/"tree-fraction-2p5m.tif") as src:
                write_raster(root/"predictions"/test/f"tree-{method}.tif",pred.astype("uint8"),src.transform,src.crs,["predicted_tree"],255)
        folds.append(fold)
        print(f"Mapping fold complete: test={test}, validation={validation}, train={train}",flush=True)
    means={m:{k:float(np.mean([f['scores'][m][k] for f in folds])) for k in ('tree_iou','tree_f1','boundary_f1')} for m in METHODS}
    return dict(folds=folds,macro_mean=means,
        tree_classes=sorted(TREE_CLASSES),label_majority_threshold=.5,
        protocol="Four site-held-out folds; two sites train the mapping classifier, one selects its probability threshold, one is test. No SR fine-tuning.",
        classifier="Per-method RandomForest: 64 trees, max_depth=14, min_samples_leaf=12, balanced classes, seed=2026, n_jobs=1; identical sampled indices across methods. Sequential mapping avoids upstream warning-filter races.",
        limitation="Only four Washington, DC sites; no claim of globally unseen SR training geography, inter-region generalisation or national mapping accuracy.")


def run(root):
    root=Path(root)
    results=root/"results"
    if results.exists():
        raise FileExistsError("Benchmark results already exist. Preserve them or use a new benchmark directory.")
    results.mkdir()
    records=infer(root)
    map_scores=mapping(root)
    dump(results/"metrics.json",dict(created_utc=datetime.now(timezone.utc).isoformat(),sites=records,
        mapping=map_scores,model=dict(name="SEN2SRLite",fresh_inference=True,device="CPU",
        training="Pretrained weights; no fine-tuning",manifest=json.loads((root/'weights/manifest.json').read_text())),
        versions={name:version(name) for name in ['numpy','rasterio','torch','sen2sr','scikit-learn','scipy']},
        python=platform.python_version(),evaluation_border_m=MARGIN*2.5,
        cloud_mask_buffer_m=10,minimum_clear_fraction=MIN_CLEAR_FRACTION,maximum_pair_gap_days=MAX_GAP_DAYS,
        block_constraint="Experimental box-average projection; guarantees means under that operator only and may create negative values. Not a sensor PSF model.",
        reference_caveat="NAIP is a separate observation but may overlap model pretraining. Its DNs are not reflectance. Label product nominal year is not exact pixel acquisition time."))
    from .report import create_report
    create_report(root)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=['prepare','fetch','run','report'])
    p.add_argument('--root',type=Path,required=True)
    a=p.parse_args()
    if a.command=='prepare':prepare(a.root)
    elif a.command=='fetch':fetch(a.root)
    elif a.command=='run':run(a.root)
    else:
        from .report import create_report
        create_report(a.root)


if __name__=='__main__':main()
