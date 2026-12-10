"""
Punjab GeoGuardian - end-to-end pipeline for the case-study AOI (or any AOI).

    python run_pipeline.py                     # case study, thorough mode (uses cached downloads)
    python run_pipeline.py --refresh           # re-download Sentinel-2 and rebuild everything
    python run_pipeline.py --name "Multan east" --bbox 71.50 30.15 71.60 30.24 --mode quick

Steps (src/engine.py)
  1  AOI + target grid (UTM zone chosen automatically)
  2  Sentinel-2 L2A search (date + cloud filter), SCL cloud mask, median composite
  3  Radiometric normalisation, NDVI / NDBI / MNDWI / BSI, context + full-year NDVI features
  4  Training samples (WorldCover-guided, index-consistent, spatially stratified)
  5  Classification: Random Forest (main), XGBoost and rule-based (comparison)
  6  Majority filter, change detection with NDVI confirmation, minimum mapping unit
  7  Area statistics, transition matrix, 1 km hotspots, GeoJSON export
  8  Static maps, charts and the interactive map
Validation and the PDF report are separate (run_validation.py, make_outputs.py).
"""
import argparse

import pandas as pd

from src.aoi import AOI
from src.engine import run_analysis

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download all imagery")
    ap.add_argument("--mode", choices=["quick", "thorough"], default="thorough")
    ap.add_argument("--name", help="name of a custom AOI")
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX"))
    ap.add_argument("--years", nargs=2, type=int, default=None, metavar=("OLD", "NEW"))
    a = ap.parse_args()

    if a.bbox:
        kw = dict(year_old=a.years[0], year_new=a.years[1]) if a.years else {}
        aoi = AOI(name=a.name or "Custom AOI", bbox=tuple(a.bbox), **kw)
        if aoi.problems(a.mode):
            raise SystemExit("\n".join(aoi.problems(a.mode)))
    else:
        aoi = AOI.default()
    print(f"== Punjab GeoGuardian | {aoi.name} | {aoi.year_old} vs {aoi.year_new} | {a.mode} mode")
    res = run_analysis(aoi, mode=a.mode, refresh=a.refresh)
    print(pd.read_csv(aoi.stats_dir / "area_statistics.csv").to_string(index=False))
    print(f"\nRF spatial hold-out accuracy {res['holdout_accuracy']:.3f} | agreement with "
          f"ESA WorldCover 2021: {res['worldcover_agreement']}")
    print("\n" + res["summary_text"].replace("**", ""))
    print(f"\noutputs -> {aoi.out_dir}")
