"""Figures and report for the independently referenced 2.5 m benchmark."""
import json
from pathlib import Path
import numpy as np
from .raster import read_raster, rgb
from .experiment import METHODS, MARGIN

LABELS=dict(nearest="Nearest",bilinear="Bilinear",cubic="Cubic",lite_raw="Lite: raw CNN",
            lite="SEN2SRLite: official constraint",lite_block_consistent="Lite + box-mean projection")


def create_report(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from scipy.ndimage import binary_erosion
    root=Path(root);out=root/'results'
    j=json.loads((out/'metrics.json').read_text())
    sites=j['sites'];mapping=j['mapping'];means=mapping['macro_mean']
    for name in sites:
        images={m:read_raster(root/'predictions'/name/f'{m}-2p5m.tif')[0] for m in METHODS}
        aerial=read_raster(root/'data'/name/'aerial-dn-2p5m.tif')[0]
        sl=(slice(160,352),slice(160,352))
        fig,axes=plt.subplots(1,5,figsize=(17,4.2),layout='constrained')
        for ax,m in zip(axes[:4],['nearest','cubic','lite','lite_block_consistent']):
            ax.imshow(rgb(images[m][:,sl[0],sl[1]]),interpolation='nearest')
            ax.set_title(LABELS[m],fontsize=9);ax.axis('off')
        axes[4].imshow(np.clip(aerial[[2,1,0],sl[0],sl[1]].transpose(1,2,0)/255,0,1))
        axes[4].set_title('Independent NAIP aerial\nDN display; different radiometry',fontsize=9);axes[4].axis('off')
        src=sites[name]['source']
        fig.suptitle(f"{name.replace('_',' ').title()} · matched 480 m crops\nSentinel-2 {src['sentinel_date'][:10]} / NAIP {src['aerial_date'][:10]} · gap {src['temporal_gap_days']} days",fontsize=12)
        fig.savefig(out/f'{name}-reference.png',dpi=150);plt.close(fig)
    # Fixed example; not chosen by the model's score.
    name='dc_southeast';crop=(slice(MARGIN,-MARGIN),slice(MARGIN,-MARGIN))
    fraction=read_raster(root/'data'/name/'tree-fraction-2p5m.tif')[0][0]
    vm=read_raster(root/'data'/name/'valid-10m.tif')[0][0]
    clear=binary_erosion(vm==1,iterations=1,border_value=1)
    valid=np.repeat(np.repeat(clear,4,0),4,1) & np.isfinite(fraction)
    aerial=read_raster(root/'data'/name/'aerial-dn-2p5m.tif')[0]
    fig,axes=plt.subplots(1,4,figsize=(14,4.1),layout='constrained')
    axes[0].imshow(np.clip(aerial[[2,1,0],crop[0],crop[1]].transpose(1,2,0)/255,0,1))
    axes[0].set_title('Independent aerial imagery',fontsize=10)
    cmap=ListedColormap(['#f1eddf','#236c4d'])
    cmap.set_bad('#aab5b5')
    axes[1].imshow(np.ma.array(fraction>=.5,mask=~valid)[crop],cmap=cmap,vmin=0,vmax=1)
    axes[1].set_title('Published tree-canopy reference',fontsize=10)
    for ax,m in zip(axes[2:],['cubic','lite']):
        a=read_raster(root/'predictions'/name/f'tree-{m}.tif')[0][0]
        ax.imshow(np.ma.array(a,mask=~valid)[crop],cmap=cmap,vmin=0,vmax=1);ax.set_title(LABELS[m],fontsize=10)
    for ax in axes:ax.axis('off')
    fig.suptitle('DC southeast · classifier held-out site · green = tree canopy',fontsize=12)
    fig.savefig(out/'mapping-example.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4.6),layout='constrained')
    for m in ['nearest','cubic','lite','lite_block_consistent']:
        ax.plot(range(4),[f['scores'][m]['tree_iou'] for f in mapping['folds']],marker='o',label=LABELS[m])
    ax.set_xticks(range(4),[f['test'].replace('_',' ') for f in mapping['folds']])
    ax.set_ylabel('Tree-canopy intersection over union');ax.set_ylim(0,1)
    ax.set_title('Mapping accuracy varies by held-out site');ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2)
    fig.savefig(out/'mapping-scores.png',dpi=150);plt.close(fig)
    rows=''.join(f"<tr><td>{LABELS[m]}</td><td>{means[m]['tree_iou']:.3f}</td><td>{means[m]['tree_f1']:.3f}</td><td>{means[m]['boundary_f1']:.3f}</td></tr>" for m in METHODS)
    pairrows=''.join(f"<tr><td>{name.replace('_',' ')}</td><td>{v['source']['sentinel_date'][:10]}</td><td>{v['source']['aerial_date'][:10]}</td><td>{v['source']['temporal_gap_days']}</td></tr>" for name,v in sites.items())
    cubic=means['cubic'];lite=means['lite'];projection=means['lite_block_consistent']
    delta=lite['tree_iou']-cubic['tree_iou'];direction='higher' if delta>0 else 'lower'
    findings=(f"The official open model has {abs(delta):.3f} {direction} mean held-out tree IoU than cubic interpolation "
              f"({lite['tree_iou']:.3f} versus {cubic['tree_iou']:.3f}). The extra box-mean projection scores {projection['tree_iou']:.3f}. "
              "These are four small sites, not a statistically established national improvement.")
    structure_rows=''
    for m in METHODS:
        vals=[s['scores'][m]['reference_structure']['gradient_magnitude_correlation'] for s in sites.values()]
        gradient=float(np.mean([v for v in vals if v is not None]))
        ndvi=float(np.mean([s['scores'][m]['roundtrip']['ndvi_mae'] for s in sites.values()]))
        structure_rows+=f"<tr><td>{LABELS[m]}</td><td>{gradient:.3f}</td><td>{ndvi:.5f}</td></tr>"
    doc=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sentinel-2 at 2.5 m: independent-reference benchmark</title>
<style>body{{font:17px/1.6 system-ui;max-width:1150px;margin:40px auto;padding:0 24px;color:#18342e}}h1{{line-height:1.15;font-size:40px}}img{{max-width:100%}}table{{border-collapse:collapse;font-size:15px}}td,th{{padding:9px 15px;border-bottom:1px solid #d0dcd5;text-align:right}}td:first-child,th:first-child{{text-align:left}}.note{{padding:20px;background:#eaf3ed;border-left:4px solid #23734e}}small{{color:#4f655b}}a{{color:#176b4a}}</style>
<p>EARTH OBSERVATION / REFERENCE IMAGERY / HELD-OUT MAPPING</p>
<h1>Does 2.5 m reconstruction help tree-canopy mapping?</h1>
<div class="note"><b>Fresh open-model inference completed on CPU.</b> Five real Sentinel-2/aerial pairs; four Washington, DC sites with independent published labels. This extends the earlier Michigan experiment with existing 1 m provider output.</div>
<h2>What the results say</h2><p>{findings}</p>
<table><tr><th>Input representation</th><th>Tree IoU ↑</th><th>Tree F1 ↑</th><th>Boundary F1 ↑</th></tr>{rows}</table>
<p>Macro means across four held-out classifier test sites. Each method trains a separate classifier on the same two training sites and identical sampled pixels; a separate validation site selects its probability threshold. Labels use 50% tree-area majority at 2.5 m; boundary tolerance is 2.5 m. Common cloud masks, a 10 m buffer around invalid areas, missing-label exclusions and an 80 m image border are applied.</p>
<img src="mapping-scores.png" alt="Mapping accuracy at every held-out site">
<h2>Independent reference imagery</h2><img src="michigan-reference.png" alt="Michigan representations and separate aerial observation">
<p>Michigan has image-reference scoring, not tree-label scoring. Its centre is 1.1 km north of the original notebook point, within the original roughly 4 km area, to fit one complete aerial tile. Satellite RGB panels share a fixed stretch; aerial DNs use their own display scale, not a reflectance comparison.</p>
<img src="dc_southeast-reference.png" alt="DC southeast reconstructions beside independent aerial imagery">
<h2>Mapping example</h2><img src="mapping-example.png" alt="Aerial imagery, reference canopy labels and held-out predictions">
<p>The example site is fixed in code, not chosen for the best score. Gray indicates excluded pixels. The target includes forest, other tree canopy, canopy over developed surfaces and wooded wetland classes. This is tree-canopy mapping, not forest management, biomass or carbon-credit estimation.</p>
<h2>Structure and measurement preservation</h2><table><tr><th>Representation</th><th>Aerial gradient correlation ↑</th><th>Round-trip NDVI MAE ↓</th></tr>{structure_rows}</table>
<p>Gradient correlation is a cross-sensor structure diagnostic sensitive to registration, illumination and reference timing. Round-trip NDVI compares averages back at native 10 m. NAIP DNs are uncalibrated intensities; no cross-sensor reflectance RMSE or PSNR is reported.</p>
<p>Raw CNN, official constrained output, and added box-mean projection are separate ablations. The extra projection preserves each original pixel mean under a box operator, can create negative values, and is not a sensor PSF model or proof of detail recovery. No test reference adjusts model output.</p>
<h2>Matched dates</h2><table><tr><th>Site</th><th>Sentinel-2</th><th>NAIP</th><th>Gap, days</th></tr>{pairrows}</table><p>The 14-day pair is a weaker temporal reference. Survey timing and cloud/coverage limits were adjusted during exploratory data-availability checks before DC mapping scores were computed; this is not a preregistered benchmark.</p>
<h2>Limits</h2><ul><li>The model was pretrained on SEN2NAIPv2. Geographic training overlap has not been audited. Independent aerial observation does not imply an unseen model-training location.</li>
<li>Labels are a nominal 2017 Chesapeake Conservancy land-use product, not survey ground truth with an exact date for every pixel.</li>
<li>Registration uses published georeferencing, including NAD83/WGS84 reprojection. No fitting to test references is applied; residual registration error can affect fine boundary scores.</li>
<li>Four Washington, DC crops cannot establish inter-region or broad geographic generalisation. No pixel-level confidence interval or significance claim is made.</li><li>SR weights were not fine-tuned.</li></ul>
<h2>Reproduce and extend</h2><p><a href="metrics.json">All scores, splits and provenance</a> · <a href="../weights/manifest.json">Pinned model revision and checksums</a> · <a href="../label-class-table.json">Provider class definitions</a>. Original source metadata, aligned inputs, predictions and code are supplied. Archived provider loader code is not dynamically executed.</p>
<p>Next: expand the predeclared geographically separate test set, audit overlap with SR training, and independently check registration before fine-tuning. Judge changes jointly on mapping accuracy, reference structure and measurement preservation.</p>
<small>Contains modified Copernicus Sentinel data (2017, 2024). Aerial imagery: USDA NAIP via Microsoft Planetary Computer. Labels: Chesapeake Conservancy/USGS/UVM via PASDA. Open model: <a href="https://github.com/ESAOpenSR/SEN2SR">SEN2SRLite / ESA OpenSR</a>. Original evaluation code was built with AI assistance.</small></html>'''
    (out/'report.html').write_text(doc)
    (out/'SUMMARY.md').write_text('# 2.5 m benchmark results\n\n'+findings+'\n\nFresh CPU inference. Five real image pairs, four mapping sites.\n\nSee report.html and metrics.json for dates, scores, splits and limitations.\n')
    print(f"Report ready: {out/'report.html'}",flush=True)
