"""
Punjab GeoGuardian analysis engine - one function that runs the whole workflow for
any Area of Interest. Used by run_pipeline.py (case study, thorough mode) and by
the Streamlit dashboard ("Analyse any area", quick mode by default).

Modes
  thorough : every cloud-filtered scene of the season + every scene of the year
             for the NDVI profile; RF + XGBoost + rule-based comparison.
  quick    : the 6 best scenes of the season (full AOI coverage, least cloud) + the
             2 best scenes per month for the NDVI profile, read at 20 m
             (about 10x less data to download); same models.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio import features
from shapely.geometry import shape
from shapely.ops import transform as shp_transform

from . import change as CH
from . import classify as CL
from . import config as C
from . import data_s2 as D
from . import indices as I
from . import viz as V
from .aoi import AOI

MODES = {
    "quick": dict(max_scenes=6, per_month=2, res_factor=2),
    "thorough": dict(max_scenes=None, per_month=None, res_factor=1),
}


def _save_raster(arr, grid, path, dtype="uint8", nodata=255):
    with rasterio.open(path, "w", **grid.profile(1, dtype, nodata=nodata)) as dst:
        dst.write(arr.astype(dtype), 1)


def _inside_mask(aoi: AOI, grid) -> np.ndarray:
    if not aoi.polygon:
        return np.ones((grid.height, grid.width), dtype=bool)
    to_utm = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True).transform
    g = shp_transform(to_utm, shape(aoi.polygon))
    return features.geometry_mask([g], out_shape=(grid.height, grid.width),
                                  transform=grid.transform, invert=True)


def plain_summary(stats: pd.DataFrame, aoi: AOI) -> str:
    """Plain-language paragraph for non-experts."""
    g = lambda k: float(stats[stats.Metric.str.startswith(k)].Value.iloc[0])  # noqa: E731
    y0, y1 = aoi.year_old, aoi.year_new
    conv, total = g("Agriculture-to-Urban conversion (estimated)"), g("Total AOI area")
    b0, b1 = g(f"Built-up / Urban area {y0}"), g(f"Built-up / Urban area {y1}")
    v0 = g(f"Vegetation / Agriculture area {y0}")
    o2b, v2o = g("Other-to-Built-up"), g("Agriculture-to-Other")
    d = b1 - b0
    if abs(d) < 0.02 * max(b0, 1e-6):
        trend = f"stayed about the same ({b0:.1f} km² in {y0}, {b1:.1f} km² in {y1})"
    else:
        trend = (f"{'grew' if d > 0 else 'shrank'} from about {b0:.1f} km² in {y0} to {b1:.1f} km² "
                 f"in {y1} ({d:+.1f} km², {100 * d / max(b0, 1e-6):+.1f}%)")
    caution = (" A *decrease* in built-up land is unusual and more often means classification "
               "noise (e.g. new tree cover, different crop timing) than real demolition."
               if d < -0.02 * max(b0, 1e-6) else "")
    return (
        f"In this {total:.1f} km² area, built-up land {trend}.{caution} "
        f"About **{conv:.2f} km² ({100 * conv / total:.1f}% of the area)** of land that was green or "
        f"farmed in {y0} appears to have become built-up by {y1}, which is "
        f"{100 * conv / max(v0, 1e-6):.1f}% of the {y0} vegetation/agriculture. Another "
        f"{o2b:.2f} km² of land that was already bare in {y0} was built on, and {v2o:.2f} km² of "
        f"farmland became bare all year (possible site preparation). For scale, 1 km² = 100 hectares, "
        f"about 247 acres or 140 football pitches. These are satellite-based estimates of "
        f"*possible* change, not official records.")


def run_analysis(aoi: AOI, mode: str = "quick", refresh: bool = False, progress=None,
                 log=print) -> dict:
    """Run the full workflow for `aoi`; write all outputs under aoi.out_dir and
    return the results summary (also saved as results.json)."""
    t0 = time.time()
    progress = progress or (lambda f, m: None)
    params = MODES[mode]
    y0, y1 = aoi.year_old, aoi.year_new
    aoi.save()
    V.set_context(aoi)

    def step(f, msg):
        progress(f, msg)
        log(msg)

    # 1-2 data ----------------------------------------------------------------
    raw, metas = {}, {}
    for i, y in enumerate((y0, y1)):
        step(0.03 + 0.17 * i, f"Downloading Sentinel-2 imagery for {y} ({aoi.season_label}) ...")
        raw[y], metas[y], grid = D.get_composite(y, aoi, force=refresh,
                                                 max_scenes=params["max_scenes"], log=log)
    pd.DataFrame([dict(m, year=y) for y in (y0, y1) for m in metas[y]]).to_csv(
        aoi.stats_dir / "scenes_used.csv", index=False)
    step(0.38, "Downloading ESA WorldCover 2021 (training guide) ...")
    wc = D.get_worldcover(grid, aoi, force=refresh)
    inside = _inside_mask(aoi, grid)

    # 3 normalisation + indices ------------------------------------------------
    raw[y1], coefs = I.harmonize_to_reference(raw[y0], raw[y1], wc, C.BANDS)
    comps = {y: I.add_indices(raw[y]) for y in (y0, y1)}
    ann_meta = []
    for i, y in enumerate((y0, y1)):
        step(0.42 + 0.2 * i, f"Building the full-year NDVI profile for {y} ...")
        ann, m = D.get_annual_ndvi(y, grid, aoi, force=refresh, per_month=params["per_month"],
                                   res_factor=params["res_factor"], log=log)
        comps[y].update(ann)
        ann_meta.append(m)
    coefs += I.harmonize_annual(comps[y0], comps[y1], wc)
    pd.DataFrame(coefs).to_csv(aoi.stats_dir / "radiometric_normalisation.csv", index=False)
    pd.DataFrame(ann_meta).to_csv(aoi.stats_dir / "annual_ndvi_scenes.csv", index=False)
    pd.DataFrame(I.index_summary(comps[y0], y0) + I.index_summary(comps[y1], y1)).round(4).to_csv(
        aoi.stats_dir / "index_summary.csv", index=False)
    for y in (y0, y1):
        _save_raster(comps[y]["NDVI"], grid, aoi.data_dir / f"ndvi_{y}.tif", "float32", np.nan)
        _save_raster(comps[y]["NDBI"], grid, aoi.data_dir / f"ndbi_{y}.tif", "float32", np.nan)

    # 4-5 training + classification ---------------------------------------------
    step(0.82, "Training the Random Forest and classifying both years ...")
    ts = CL.build_training_set(comps, wc, grid)
    counts = ts.groupby("label").size()
    if (counts >= 20).sum() < 2:
        raise RuntimeError("Not enough training samples in this area (needs at least two land "
                           "classes). Try a larger or more mixed area.")
    ts.to_csv(aoi.stats_dir / "training_samples.csv", index=False)
    rf, xgb, report, imp = CL.train_models(ts)
    imp.round(4).to_csv(aoi.stats_dir / "feature_importance.csv", header=["importance"])
    (aoi.stats_dir / "model_report.json").write_text(json.dumps(report, indent=2))

    maps = {}
    for y in (y0, y1):
        c = comps[y]
        rf_raw, prob = CL.classify_ml(rf, c)
        mp = dict(rf=CL.majority_filter(rf_raw), prob=prob,
                  rule=CL.majority_filter(CL.classify_rules(c)))
        if xgb is not None:
            mp["xgb"] = CL.majority_filter(CL.classify_ml(xgb, c)[0])
        for k in ("rf", "rule", "xgb"):
            if k in mp:
                mp[k][~inside] = 255
                _save_raster(mp[k], grid, aoi.data_dir / f"landcover_{k}_{y}.tif")
        _save_raster(prob, grid, aoi.data_dir / f"rf_confidence_{y}.tif", "float32", np.nan)
        maps[y] = mp
    methods = [m for m in ("rf", "xgb", "rule") if m in maps[y0]]
    agree = [dict(year=y, pair=f"rf vs {b}",
                  pixel_agreement_pct=round(100 * float(np.mean(maps[y]["rf"][inside] == maps[y][b][inside])), 2))
             for y in (y0, y1) for b in methods if b != "rf"]
    pd.DataFrame(agree).to_csv(aoi.stats_dir / "method_agreement.csv", index=False)
    wc_agree = {y: CL.worldcover_agreement(maps[y]["rf"], np.where(inside, wc, 0)) for y in (y0, y1)}

    # 6-7 change + statistics ------------------------------------------------------
    step(0.9, "Detecting change and calculating areas ...")
    results = {}
    for m in methods:
        ch = CH.detect_change(maps[y0][m], maps[y1][m], comps[y0]["NDVI_ann_p90"], comps[y1]["NDVI_ann_p90"])
        results[m] = (ch, CH.area_statistics(maps[y0][m], maps[y1][m], ch, grid, y0, y1))
    ch, stats = results["rf"]
    stats.to_csv(aoi.stats_dir / "area_statistics.csv", index=False)
    names = {"rf": "Random Forest (main)", "xgb": "XGBoost", "rule": "Rule-based (NDVI/NDBI)"}
    pd.DataFrame({names[m]: results[m][1].set_index("Metric").Value for m in methods}).to_csv(
        aoi.stats_dir / "area_statistics_by_method.csv")
    CH.transition_matrix(maps[y0]["rf"], maps[y1]["rf"], grid.pixel_area_km2, y0, y1).to_csv(
        aoi.stats_dir / "transition_matrix_km2.csv")
    _save_raster(ch["code"], grid, aoi.data_dir / "change_code_rf.tif")
    cells, hot = CH.hotspots(ch["conversion"], grid)
    hot.to_csv(aoi.stats_dir / "hotspots_top10.csv", index=False)
    np.save(aoi.data_dir / "hotspot_cells.npy", cells)
    n_poly = CH.export_change_geojson(ch["conversion"], grid, aoi.geojson_dir / "agri_to_urban_patches.geojson")
    CH.aoi_geojson(aoi.geojson_dir / "aoi.geojson", aoi)

    # 8 maps, charts, interactive map --------------------------------------------
    step(0.94, "Drawing maps and charts ...")
    conv_km2 = float(stats.loc[stats.Metric.str.startswith("Agriculture-to-Urban conversion (est"), "Value"].iloc[0])
    V.map_aoi_location(comps[y1], grid)
    for y in (y0, y1):
        V.map_rgb(comps[y], grid, y)
        V.map_index(comps[y]["NDVI"], grid, y, "NDVI")
        V.map_index(comps[y]["NDBI"], grid, y, "NDBI")
        V.map_class(maps[y]["rf"], grid, y)
    V.map_change(comps[y1], ch["conversion"], grid, y0, y1, conv_km2)
    V.map_transitions(ch["code"], grid, y0, y1)
    V.map_hotspots(cells, grid, hot, y0, y1)
    V.panel_before_after(comps[y0], comps[y1], maps[y0]["rf"], maps[y1]["rf"], ch["conversion"], grid, y0, y1)
    V.chart_class_areas(stats, y0, y1)
    V.chart_index_hist(comps[y0], comps[y1], y0, y1)
    V.chart_feature_importance(imp)
    from .interactive_map import build_map
    keep = stats[~stats.Metric.str.contains("before MMU|label flip|Valid")]
    build_map(comps, {y: maps[y]["rf"] for y in (y0, y1)}, ch["code"], hot, grid, None, keep, aoi=aoi)

    summary = dict(
        aoi=aoi.to_json(), mode=mode, crs=grid.crs, pixels=int(inside.sum()),
        runtime_s=round(time.time() - t0, 1),
        scenes={str(y): int(sum(m.get("used_in_composite", True) for m in metas[y])) for y in (y0, y1)},
        annual_scenes={str(m["year"]): m["scenes"] for m in ann_meta},
        holdout_accuracy=report["RandomForest"]["holdout_accuracy"],
        oob_accuracy=report["RandomForest"]["oob_accuracy"],
        samples_per_class=report["samples_per_class"],
        worldcover_agreement={str(k): round(v, 4) for k, v in wc_agree.items()},
        conversion_patches=n_poly,
        stats={r.Metric: r.Value for r in stats.itertuples()},
        summary_text=plain_summary(stats, aoi),
        finished=time.strftime("%Y-%m-%d %H:%M"),
    )
    (aoi.out_dir / "results.json").write_text(json.dumps(summary, indent=2, default=float))
    step(1.0, f"Done in {summary['runtime_s']:.0f} s")
    return summary
