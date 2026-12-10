"""
Validation workflow (run after run_pipeline.py).

    python run_validation.py prepare   # draw points + write blind image sheets + label template
    # ... open validation/chips/*.png, fill validation/manual_labels.csv ...
    python run_validation.py score     # accuracy, confusion matrices, validation table

manual_labels.csv columns:
    point_id      e.g. A001
    actual_class  Vegetation | Built-up | Other           (sets A and B)
                  Converted | Not converted              (set C, change points)
    notes         what was seen in the imagery
"""
import json
import sys

import numpy as np
import pandas as pd
import rasterio

from src import config as C
from src import validation as VAL
from src import viz as V
from src.data_s2 import load_composite


def _read(name):
    with rasterio.open(C.DATA_DIR / name) as s:
        return s.read(1)


def load_maps():
    y0, y1 = C.YEAR_OLD, C.YEAR_NEW
    maps = {y: _read(f"landcover_rf_{y}.tif") for y in (y0, y1)}
    code = _read("change_code_rf.tif")
    return maps, code == 1


def prepare():
    y0, y1 = C.YEAR_OLD, C.YEAR_NEW
    maps, conv = load_maps()
    stable_veg = (maps[y0] == 0) & (maps[y1] == 0)
    ts = pd.read_csv(C.STATS_DIR / "training_samples.csv")
    grid = load_composite(y0)[1]
    pts = VAL.make_points(maps, conv, stable_veg, ts, grid)
    pts.to_csv(C.VAL_DIR / "validation_points.csv", index=False)
    rgbs = {y: V.rgb_image(load_composite(y)[0]) for y in (y0, y1)}
    sheets = VAL.contact_sheets(pts, rgbs)
    tpl = C.VAL_DIR / "manual_labels.csv"
    if not tpl.exists():
        pts[["point_id"]].assign(actual_class="", notes="").to_csv(tpl, index=False)
    print(f"{len(pts)} points ({pts.groupby('set').size().to_dict()}), {len(sheets)} sheets -> {C.CHIP_DIR}")


def score():
    y0, y1 = C.YEAR_OLD, C.YEAR_NEW
    maps, conv = load_maps()
    pts = pd.read_csv(C.VAL_DIR / "validation_points.csv")
    labels = pd.read_csv(C.VAL_DIR / "manual_labels.csv").dropna(subset=["actual_class"])
    props = {y: {k: float(np.mean(maps[y][maps[y] != 255] == k)) for k in range(3)} for y in (y0, y1)}
    table, summary = VAL.score(pts, labels, maps, conv, props)

    # also score the alternative methods on the same points (method comparison)
    for method in ("xgb", "rule"):
        alt = {y: _read(f"landcover_{method}_{y}.tif") for y in (y0, y1)}
        _, s = VAL.score(pts, labels, alt, conv, props)
        summary[f"{method}_accuracy"] = {y: s[y]["accuracy"] for y in (y0, y1)}

    # tidy validation table in the format requested by the brief
    out = table.copy()
    is_change = out.set == "change"
    out.loc[is_change, "Actual Class"] = out.loc[is_change, "actual_change"]
    out.loc[is_change, "Predicted Class"] = out.loc[is_change, "predicted_change"]
    out["Year / Set"] = np.where(is_change, f"Change {y0}->{y1}", out.year.astype("Int64").astype(str))
    out = out.rename(columns={"point_id": "Point ID", "notes": "Notes", "lat": "Lat", "lon": "Lon"})
    out = out[["Point ID", "Year / Set", "Lat", "Lon", "Actual Class", "Predicted Class",
               "Correct / Incorrect", "Notes"]]
    out["Lat"], out["Lon"] = out.Lat.round(5), out.Lon.round(5)
    out.to_csv(C.VAL_DIR / "validation_table.csv", index=False)
    (C.VAL_DIR / "validation_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    for y in (y0, y1):
        s = summary[y]
        print(f"{y}: {s['correct']}/{s['n']} correct = {100*s['accuracy']:.1f}%  "
              f"(area-weighted {100*s['area_weighted_accuracy']:.1f}%)")
        V.chart_confusion(s["confusion"], f"Validation {y}: {s['correct']}/{s['n']} correct",
                          f"16_confusion_validation_{y}.png")
    c = summary["change"]
    print(f"change: {c['correct']}/{c['n']} correct; conversion precision {c['precision_conversion']:.2f}, "
          f"recall {c['recall_conversion']:.2f}")
    print("XGBoost:", summary["xgb_accuracy"], " Rule-based:", summary["rule_accuracy"])


if __name__ == "__main__":
    {"prepare": prepare, "score": score}[sys.argv[1] if len(sys.argv) > 1 else "prepare"]()
