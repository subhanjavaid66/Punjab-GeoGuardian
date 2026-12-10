"""
Final outputs (run after run_pipeline.py and run_validation.py score):
  * interactive Folium map  -> outputs/interactive/geoguardian_map.html
  * screenshots             -> outputs/screenshots/ (needs Edge or Chrome; skipped otherwise)
  * final PDF report        -> reports/Punjab_GeoGuardian_Final_Report.pdf

    python make_outputs.py [--author "Your Name"]
"""
import argparse
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from src import config as C
from src import data_s2 as D
from src import indices as I
from src import interactive_map as IM
from src import report as R


def _read(name):
    with rasterio.open(C.DATA_DIR / name) as s:
        return s.read(1)


def build_interactive():
    y0, y1 = C.YEAR_OLD, C.YEAR_NEW
    comps, grid = {}, None
    for y in (y0, y1):
        c, grid = D.load_composite(y)
        comps[y] = I.add_indices(c)
    maps = {y: _read(f"landcover_rf_{y}.tif") for y in (y0, y1)}
    code = _read("change_code_rf.tif")
    hot = pd.read_csv(C.STATS_DIR / "hotspots_top10.csv")
    stats = pd.read_csv(C.STATS_DIR / "area_statistics.csv")
    vt = C.VAL_DIR / "validation_table.csv"
    vp = None
    if vt.exists():
        v = pd.read_csv(vt).fillna("")
        vp = pd.DataFrame(dict(PointID=v["Point ID"], Set=v["Year / Set"], Actual=v["Actual Class"],
                               Predicted=v["Predicted Class"], Correct=v["Correct / Incorrect"],
                               Notes=v["Notes"], Lat=v.Lat, Lon=v.Lon))
    keep = stats[~stats.Metric.str.contains("before MMU|label flip|Valid")]
    return IM.build_map(comps, maps, code, hot, grid, vp, keep)


def find_browser():
    for p in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe"):
        if Path(p).exists():
            return p
    return shutil.which("chrome") or shutil.which("msedge")


def screenshot(url, out, size="1500,950", wait_ms=6000):
    b = find_browser()
    if not b:
        print("no Edge/Chrome found - skipping screenshot", out)
        return
    out.parent.mkdir(exist_ok=True, parents=True)
    subprocess.run([b, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                    f"--window-size={size}", f"--virtual-time-budget={wait_ms}",
                    f"--screenshot={out}", url], timeout=120, capture_output=True)
    print("screenshot ->", out, out.exists())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--author", default="[Intern Name]")
    ap.add_argument("--no-screens", action="store_true")
    a = ap.parse_args()
    html = build_interactive()
    print("interactive map ->", html, f"{html.stat().st_size/1e6:.1f} MB")
    if not a.no_screens:
        screenshot(html.resolve().as_uri(), C.OUT_DIR / "screenshots" / "screenshot_interactive_map.png")
    pdf = R.build(a.author)
    print("report ->", pdf)
