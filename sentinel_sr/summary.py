"""Rebuild result tables and the score figure from the committed measurements."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

LABELS = {
    "nearest": "Nearest", "bilinear": "Bilinear", "cubic": "Cubic",
    "lite_raw": "Raw SEN2SRLite", "lite": "Official constraint",
    "lite_block_consistent": "Box-mean correction",
}


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build(source, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    record = json.loads(Path(source).read_text())
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    means = record["mapping"]["macro_mean"]
    rows = []
    for method, label in LABELS.items():
        scores = means[method]
        ndvi = np.mean([site["scores"][method]["roundtrip"]["ndvi_mae"]
                        for site in record["sites"].values()])
        rows.append(dict(method=method, label=label, **scores, mean_roundtrip_ndvi_mae=float(ndvi)))
    write_csv(out / "scores.csv", rows)
    folds = []
    for fold in record["mapping"]["folds"]:
        for method, scores in fold["scores"].items():
            folds.append(dict(test=fold["test"], validation=fold["validation"],
                train=";".join(fold["train"]), method=method,
                tree_iou=scores["tree_iou"], tree_f1=scores["tree_f1"],
                boundary_f1=scores["boundary_f1"], valid_pixels=scores["valid_pixels"],
                threshold=scores["threshold_selected_on_validation"], **scores["confusion"]))
    write_csv(out / "per_site.csv", folds)
    sites = []
    for name, entry in record["sites"].items():
        source = entry["source"]
        sites.append(dict(site=name, longitude=source["site"]["lon"], latitude=source["site"]["lat"],
            sentinel_scene=source["source_scene"], sentinel_date=source["sentinel_date"][:10],
            aerial_date=source["aerial_date"][:10], gap_days=source["temporal_gap_days"],
            original_clear_fraction=source["original_valid_fraction"],
            mapping=source["site"]["mapping"]))
    write_csv(out / "sites.csv", sites)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.7), layout="constrained")
    methods = list(LABELS)
    y = np.arange(len(methods))
    axes[0].barh(y - .17, [means[m]["tree_iou"] for m in methods], .32, color="#276749", label="Tree IoU")
    axes[0].barh(y + .17, [means[m]["boundary_f1"] for m in methods], .32, color="#c4943f", label="Boundary F1")
    axes[0].set_yticks(y, [LABELS[m] for m in methods], fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1)
    axes[0].set_title("Mean across four held-out sites")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="x", alpha=.2)
    for method in ("nearest", "cubic", "lite_raw", "lite", "lite_block_consistent"):
        values = [fold["scores"][method]["tree_iou"] for fold in record["mapping"]["folds"]]
        axes[1].plot(range(len(values)), values, marker="o", label=LABELS[method], linewidth=1.4)
    axes[1].set_xticks(range(len(record["mapping"]["folds"])),
        [f["test"].replace("dc_", "").replace("_", "\n") for f in record["mapping"]["folds"]], fontsize=9)
    axes[1].set_ylabel("Tree-canopy IoU")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("The location matters more than the method")
    axes[1].legend(fontsize=7, loc="lower left")
    axes[1].grid(axis="y", alpha=.2)
    fig.savefig(out / "scores.png", dpi=160)
    plt.close(fig)
    print(f"Rebuilt scores.csv, per_site.csv, sites.csv and scores.png in {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("results/metrics.json"))
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    build(args.source, args.out)


if __name__ == "__main__":
    main()
