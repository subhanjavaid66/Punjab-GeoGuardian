"""
Validation with manually checked points.

Design
------
* Stratified random sampling on the predicted map: VAL_POINTS_PER_CLASS points per
  predicted class and per year (so rare classes are tested too), plus a separate
  set of change-validation points (predicted conversion vs. predicted no-conversion).
* Every point is >= 50 m from every training pixel and >= 300 m from other points.
* For each point an "image chip" sheet is produced WITHOUT the predicted class
  (blind interpretation, to avoid confirmation bias):
    - very-high-resolution reference imagery (Esri World Imagery Wayback release
      closest to the year; ~1 m pixels)
    - the Sentinel-2 composite of the same year that the model saw (10 m)
* The interpreter writes the class they see at the cross-hair into
  validation/manual_labels_<set>.csv (columns: point_id, actual_class, notes).
* `score()` merges the manual labels with predictions and produces the validation
  table, accuracy, confusion matrix, per-class precision/recall and an
  area-weighted (stratified) overall accuracy.
"""
from __future__ import annotations

import io
import math
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from pyproj import Transformer
from scipy.spatial import cKDTree

from . import config as C

WAYBACK_URL = ("https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/"
               "WMTS/1.0.0/default028mm/MapServer/tile/{rel}/{z}/{y}/{x}")
# Wayback release IDs (release date; actual capture date of the imagery can be older)
WAYBACK_RELEASES = {2019: (4756, "2019-12-12"), 2025: (13192, "2025-12-18")}
ZOOM = 17
NAME_TO_ID = {"vegetation": 0, "veg": 0, "built-up": 1, "built": 1, "builtup": 1,
              "other": 2}


# --------------------------------------------------------------------------
# Point sampling
# --------------------------------------------------------------------------
def _pick(mask, n, rng, taken_xy, train_tree, grid):
    rr, cc = np.nonzero(mask)
    order = rng.permutation(len(rr))
    out = []
    for i in order:
        r, c = rr[i], cc[i]
        x, y = grid.transform * (c + 0.5, r + 0.5)
        if train_tree is not None and train_tree.query([x, y])[0] < C.VAL_MIN_DIST_TRAIN_M:
            continue
        if any((x - a) ** 2 + (y - b) ** 2 < C.VAL_MIN_SPACING_M ** 2 for a, b in taken_xy):
            continue
        out.append((r, c, x, y))
        taken_xy.append((x, y))
        if len(out) == n:
            break
    return out


def make_points(class_maps: dict, change_mask, stable_veg_mask, training: pd.DataFrame, grid,
                seed=C.RANDOM_SEED + 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tree = cKDTree(training[["x_utm", "y_utm"]].values)
    to_ll = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    rows = []
    for year, cm in class_maps.items():
        taken = []
        for k in range(3):
            for r, c, x, y in _pick(cm == k, C.VAL_POINTS_PER_CLASS, rng, taken, tree, grid):
                rows.append(dict(set=f"class_{year}", year=year, stratum=C.CLASS_SHORT[k],
                                 row=r, col=c, x_utm=x, y_utm=y))
    taken = []
    for name, m in (("Converted", change_mask), ("Not converted (veg both years)", stable_veg_mask)):
        for r, c, x, y in _pick(m, C.CHANGE_VAL_POINTS, rng, taken, tree, grid):
            rows.append(dict(set="change", year=None, stratum=name, row=r, col=c, x_utm=x, y_utm=y))
    df = pd.DataFrame(rows)
    df["lon"], df["lat"] = to_ll.transform(df.x_utm.values, df.y_utm.values)
    df = df.sample(frac=1, random_state=seed)  # shuffle within each set (blind order)
    df = df.sort_values("set", kind="stable").reset_index(drop=True)
    # A = old-year classification, B = new-year classification, C = change
    df["point_id"] = (df.groupby("set").cumcount() + 1).map("{:03d}".format)
    df["point_id"] = df.set.map({f"class_{C.YEAR_OLD}": "A", f"class_{C.YEAR_NEW}": "B",
                                 "change": "C"}) + df.point_id
    return df


# --------------------------------------------------------------------------
# Image chips
# --------------------------------------------------------------------------
def _lonlat_to_pixel(lon, lat, z):
    n = 2 ** z
    x = (lon + 180) / 360 * n * 256
    lat_r = math.radians(lat)
    y = (1 - math.log(math.tan(lat_r) + 1 / math.cos(lat_r)) / math.pi) / 2 * n * 256
    return x, y


_tile_cache: dict = {}


def _tile(rel, z, x, y):
    key = (rel, z, x, y)
    if key not in _tile_cache:
        url = WAYBACK_URL.format(rel=rel, z=z, x=x, y=y)
        req = urllib.request.Request(url, headers={"User-Agent": "geoai-learning-prototype"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    _tile_cache[key] = Image.open(io.BytesIO(r.read())).convert("RGB")
                break
            except Exception:
                if attempt == 2:
                    _tile_cache[key] = Image.new("RGB", (256, 256), (200, 200, 200))
    return _tile_cache[key]


def highres_chip(lon, lat, year, half_px=180):
    rel = WAYBACK_RELEASES[year][0]
    px, py = _lonlat_to_pixel(lon, lat, ZOOM)
    x0, y0 = int(px - half_px), int(py - half_px)
    x1, y1 = int(px + half_px), int(py + half_px)
    tx0, ty0, tx1, ty1 = x0 // 256, y0 // 256, x1 // 256, y1 // 256
    canvas = Image.new("RGB", ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256))
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            canvas.paste(_tile(rel, ZOOM, tx, ty), ((tx - tx0) * 256, (ty - ty0) * 256))
    ox, oy = x0 - tx0 * 256, y0 - ty0 * 256
    return np.asarray(canvas.crop((ox, oy, ox + 2 * half_px, oy + 2 * half_px)))


def s2_chip(rgb, row, col, half=20):
    h, w, _ = rgb.shape
    pad = np.pad(rgb, ((half, half), (half, half), (0, 0)), constant_values=1)
    return pad[row:row + 2 * half + 1, col:col + 2 * half + 1]


def _crosshair(ax, cx, cy, gap, box):
    kw = dict(color="#FF00FF", lw=1.3)
    ax.plot([cx - gap * 3, cx - gap], [cy, cy], **kw); ax.plot([cx + gap, cx + gap * 3], [cy, cy], **kw)
    ax.plot([cx, cx], [cy - gap * 3, cy - gap], **kw); ax.plot([cx, cx], [cy + gap, cy + gap * 3], **kw)
    ax.add_patch(plt.Rectangle((cx - box, cy - box), 2 * box, 2 * box, fill=False, ec="#FFFF00", lw=1))


def contact_sheets(points: pd.DataFrame, rgbs: dict, per_sheet=12):
    """Write blind image sheets for manual interpretation. Each point shows the
    high-res reference and the 10 m Sentinel-2 chip; yellow box = 30 m x 30 m."""
    paths = []
    m_per_px_hr = 156543.03392 * math.cos(math.radians(31.4)) / 2 ** ZOOM  # ~1.02 m
    for set_name, grp in points.groupby("set", sort=False):
        years = [C.YEAR_OLD, C.YEAR_NEW] if set_name == "change" else [int(grp.year.iloc[0])]
        jobs = [(r.lon, r.lat, y) for r in grp.itertuples() for y in years]
        with ThreadPoolExecutor(8) as ex:
            hr = list(ex.map(lambda a: highres_chip(*a), jobs))
        hr_iter = iter(hr)
        cols_per_pt = 2 * len(years)
        recs = list(grp.itertuples())
        for s in range(0, len(recs), per_sheet):
            chunk = recs[s:s + per_sheet]
            npc = 2 if cols_per_pt == 2 else 1   # points per row
            nrows = math.ceil(len(chunk) / npc)
            fig, axes = plt.subplots(nrows, cols_per_pt * npc,
                                     figsize=(3.1 * cols_per_pt * npc, 3.25 * nrows))
            axes = np.atleast_2d(axes)
            for a in axes.ravel():
                a.axis("off")
            for i, r in enumerate(chunk):
                rr, cc0 = divmod(i, npc)
                for j, y in enumerate(years):
                    img = next(hr_iter)
                    a = axes[rr, cc0 * cols_per_pt + 2 * j]
                    a.imshow(img); hp = img.shape[0] / 2
                    _crosshair(a, hp, hp, 12, 15 / m_per_px_hr)
                    a.set_title(f"{r.point_id}  hi-res ~{y}", fontsize=9, loc="left")
                    b = axes[rr, cc0 * cols_per_pt + 2 * j + 1]
                    chip = s2_chip(rgbs[y], r.row, r.col)
                    b.imshow(chip, interpolation="nearest")
                    _crosshair(b, 20, 20, 1.2, 1.5)
                    b.set_title(f"S2 {y} (10 m)", fontsize=9, loc="left")
            fig.suptitle(f"Blind validation sheet - set '{set_name}' "
                         f"(points {chunk[0].point_id}-{chunk[-1].point_id}); "
                         "cross-hair = point, yellow box = 30 m", x=0.01, ha="left", fontsize=11)
            fig.tight_layout()
            p = C.CHIP_DIR / f"sheet_{set_name}_{s // per_sheet + 1:02d}.png"
            fig.savefig(p, dpi=85)
            plt.close(fig)
            paths.append(p)
    return paths


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def score(points: pd.DataFrame, labels: pd.DataFrame, class_maps: dict, change_mask,
          map_props: dict):
    df = points.merge(labels, on="point_id", how="inner")
    out = {}
    tables = []
    for year, cm in class_maps.items():
        d = df[df.set == f"class_{year}"].copy()
        d["predicted_id"] = cm[d.row, d.col]
        d["actual_id"] = d.actual_class.str.lower().map(NAME_TO_ID)
        d["Predicted Class"] = d.predicted_id.map(C.CLASS_SHORT)
        d["Actual Class"] = d.actual_id.map(C.CLASS_SHORT)
        d["Correct / Incorrect"] = np.where(d.predicted_id == d.actual_id, "Correct", "Incorrect")
        cmx = np.zeros((3, 3), int)
        for a, p in zip(d.actual_id, d.predicted_id):
            cmx[a, p] += 1
        n_ok = int((d.predicted_id == d.actual_id).sum())
        # stratified (area-weighted) estimate: each predicted-class stratum weighted by
        # its share of the map (Olofsson et al. 2014 style)
        w = map_props[year]
        strat_acc = sum(w[k] * np.mean(d[d.predicted_id == k].actual_id == k)
                        for k in range(3) if (d.predicted_id == k).any())
        prec = {C.CLASS_SHORT[k]: cmx[k, k] / max(cmx[:, k].sum(), 1) for k in range(3)}
        rec = {C.CLASS_SHORT[k]: cmx[k, k] / max(cmx[k, :].sum(), 1) for k in range(3)}
        out[year] = dict(n=len(d), correct=n_ok, incorrect=len(d) - n_ok,
                         accuracy=n_ok / len(d), area_weighted_accuracy=float(strat_acc),
                         confusion=cmx.tolist(), precision_users=prec, recall_producers=rec)
        tables.append(d)
    # change validation
    d = df[df.set == "change"].copy()
    d["predicted_change"] = np.where(change_mask[d.row, d.col], "Converted", "Not converted")
    d["actual_change"] = d.actual_class.map(lambda s: "Converted" if "conv" in s.lower()
                                            and "not" not in s.lower() else "Not converted")
    d["Correct / Incorrect"] = np.where(d.predicted_change == d.actual_change, "Correct", "Incorrect")
    tp = int(((d.predicted_change == "Converted") & (d.actual_change == "Converted")).sum())
    fp = int(((d.predicted_change == "Converted") & (d.actual_change != "Converted")).sum())
    fn = int(((d.predicted_change != "Converted") & (d.actual_change == "Converted")).sum())
    tn = int(((d.predicted_change != "Converted") & (d.actual_change != "Converted")).sum())
    out["change"] = dict(n=len(d), correct=tp + tn, accuracy=(tp + tn) / max(len(d), 1),
                         tp=tp, fp=fp, fn=fn, tn=tn,
                         precision_conversion=tp / max(tp + fp, 1),
                         recall_conversion=tp / max(tp + fn, 1))
    tables.append(d)
    return pd.concat(tables, ignore_index=True), out
