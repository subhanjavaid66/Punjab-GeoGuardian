"""
Change detection, area statistics and hotspot analysis.

Agricultural-to-Urban Conversion = class 0 (Vegetation/Agriculture) in the old
year AND class 1 (Built-up/Urban) in the recent year.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from pyproj import Transformer
from rasterio import features
from scipy import ndimage
from shapely.geometry import mapping, shape
from shapely.ops import transform as shp_transform

from . import config as C


def remove_small_patches(mask: np.ndarray, min_pixels: int) -> np.ndarray:
    """Minimum mapping unit: drop 8-connected patches smaller than `min_pixels`."""
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return mask
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_pixels
    keep[0] = False
    return keep[lab]


def detect_change(c_old: np.ndarray, c_new: np.ndarray, ndvi_old=None, ndvi_new=None):
    """Post-classification change detection with optional spectral confirmation.

    label-only   : Vegetation(old) & Built-up(new)
    confirmed    : label-only AND NDVI(new) - NDVI(old) <= -CHANGE_MIN_NDVI_DROP
    then patches smaller than the minimum mapping unit are removed."""
    valid = (c_old != 255) & (c_new != 255)
    label_only = valid & (c_old == 0) & (c_new == 1)
    if ndvi_old is not None:
        d = ndvi_new - ndvi_old
        drop = d <= -C.CHANGE_MIN_NDVI_DROP
        rise = d >= C.CHANGE_MIN_NDVI_DROP
    else:
        drop = rise = np.ones(c_old.shape, dtype=bool)
    raw = label_only & drop
    conv = remove_small_patches(raw, C.MIN_CHANGE_PIXELS)
    other_to_built = remove_small_patches(valid & (c_old == 2) & (c_new == 1), C.MIN_CHANGE_PIXELS)
    built_to_veg = remove_small_patches(valid & (c_old == 1) & (c_new == 0) & rise, C.MIN_CHANGE_PIXELS)
    veg_to_other = remove_small_patches(valid & (c_old == 0) & (c_new == 2) & drop, C.MIN_CHANGE_PIXELS)
    # change code map: 0 no change / other transitions, 1 veg->built, 2 other->built,
    # 3 built->veg, 4 veg->other
    code = np.zeros(c_old.shape, dtype="uint8")
    code[other_to_built] = 2
    code[built_to_veg] = 3
    code[veg_to_other] = 4
    code[conv] = 1
    code[~valid] = 255
    return dict(conversion=conv, conversion_raw=raw, conversion_label_only=label_only,
                other_to_built=other_to_built, veg_to_other=veg_to_other,
                built_to_veg=built_to_veg, code=code, valid=valid)


def transition_matrix(c_old, c_new, px_km2, y0, y1) -> pd.DataFrame:
    valid = (c_old != 255) & (c_new != 255)
    m = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            m[i, j] = np.sum(valid & (c_old == i) & (c_new == j)) * px_km2
    idx = [f"{C.CLASS_SHORT[i]} {y0}" for i in range(3)]
    cols = [f"{C.CLASS_SHORT[j]} {y1}" for j in range(3)]
    df = pd.DataFrame(m.round(3), index=idx, columns=cols)
    df[f"Total {y0}"] = df.sum(axis=1).round(3)
    return df


def area_statistics(c_old, c_new, ch, grid, y0, y1) -> pd.DataFrame:
    px = grid.pixel_area_km2
    # pixels outside a polygon AOI are 255 in both maps and are not counted
    total = float(np.sum((c_old != 255) | (c_new != 255)) * px)
    valid = ch["valid"]

    def area(m):
        return float(np.sum(m) * px)

    veg0, veg1 = area(valid & (c_old == 0)), area(valid & (c_new == 0))
    bu0, bu1 = area(valid & (c_old == 1)), area(valid & (c_new == 1))
    ot0, ot1 = area(valid & (c_old == 2)), area(valid & (c_new == 2))
    conv = area(ch["conversion"])
    rows = [
        ("Total AOI area", total, "km2"),
        ("Valid (cloud-free) analysed area", area(valid), "km2"),
        (f"Vegetation / Agriculture area {y0}", veg0, "km2"),
        (f"Vegetation / Agriculture area {y1}", veg1, "km2"),
        (f"Built-up / Urban area {y0}", bu0, "km2"),
        (f"Built-up / Urban area {y1}", bu1, "km2"),
        (f"Other land area {y0}", ot0, "km2"),
        (f"Other land area {y1}", ot1, "km2"),
        ("Net change in built-up area", bu1 - bu0, "km2"),
        ("Net change in vegetation area", veg1 - veg0, "km2"),
        ("Agriculture-to-Urban conversion (estimated)", conv, "km2"),
        ("Agriculture-to-Urban conversion (before MMU filter)", area(ch["conversion_raw"]), "km2"),
        ("Agriculture-to-Urban (label flip only, no NDVI check)", area(ch["conversion_label_only"]), "km2"),
        ("Other-to-Built-up conversion (bare/fallow -> built)", area(ch["other_to_built"]), "km2"),
        ("Agriculture-to-Other (fields now bare all year: possible site preparation)",
         area(ch["veg_to_other"]), "km2"),
        ("Built-up-to-Vegetation (urban greening or classification error)", area(ch["built_to_veg"]), "km2"),
        ("Percentage of AOI converted (agri -> urban)", 100 * conv / total, "%"),
        (f"Percentage of {y0} vegetation converted", 100 * conv / veg0 if veg0 else np.nan, "%"),
        (f"Built-up growth {y0}->{y1}", 100 * (bu1 - bu0) / bu0 if bu0 else np.nan, "%"),
    ]
    return pd.DataFrame(rows, columns=["Metric", "Value", "Unit"]).assign(
        Value=lambda d: d.Value.round(3))


def hotspots(conv: np.ndarray, grid, cell_m: int = C.HOTSPOT_CELL_M, top: int = 10):
    """Aggregate conversion area on a 1 km grid; return grid array and top cells."""
    n = int(cell_m / abs(grid.transform.a))
    h, w = conv.shape
    gh, gw = int(np.ceil(h / n)), int(np.ceil(w / n))
    pad = np.zeros((gh * n, gw * n), dtype=bool)
    pad[:h, :w] = conv
    cells = pad.reshape(gh, n, gw, n).sum(axis=(1, 3)) * grid.pixel_area_km2  # km2
    to_ll = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    rows = []
    for (i, j) in zip(*np.unravel_index(np.argsort(cells, axis=None)[::-1][:top], cells.shape)):
        cx, cy = grid.transform * ((j + 0.5) * n, (i + 0.5) * n)
        lon, lat = to_ll.transform(cx, cy)
        rows.append(dict(cell_row=int(i), cell_col=int(j), lat=round(lat, 5), lon=round(lon, 5),
                         converted_km2=round(float(cells[i, j]), 3),
                         converted_ha=round(float(cells[i, j]) * 100, 1),
                         pct_of_cell=round(100 * float(cells[i, j]) / (cell_m / 1000) ** 2, 1)))
    df = pd.DataFrame(rows)
    df.insert(0, "rank", range(1, len(df) + 1))
    return cells, df


def export_change_geojson(conv: np.ndarray, grid, path, min_area_ha: float = 0.5):
    """Vectorise conversion patches (>= min_area_ha) to WGS84 GeoJSON."""
    lab, n = ndimage.label(conv, structure=np.ones((3, 3)))
    to_ll = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True).transform
    feats = []
    px_ha = grid.pixel_area_km2 * 100
    sizes = np.bincount(lab.ravel())
    big = np.isin(lab, np.nonzero(sizes * px_ha >= min_area_ha)[0][1:])
    for geom, val in features.shapes(lab.astype("int32"), mask=big, transform=grid.transform):
        g = shape(geom)
        area_ha = g.area / 1e4
        gll = shp_transform(to_ll, g.simplify(5))
        feats.append(dict(type="Feature", geometry=mapping(gll),
                          properties=dict(patch_id=int(val), area_ha=round(area_ha, 2),
                                          change="Possible agriculture-to-urban conversion")))
    fc = dict(type="FeatureCollection", features=feats)
    path.write_text(json.dumps(fc))
    return len(feats)


def aoi_geojson(path, aoi=None):
    from .aoi import AOI
    aoi = aoi or AOI.default()
    lon0, lat0, lon1, lat1 = aoi.bbox
    geom = aoi.polygon or dict(type="Polygon", coordinates=[[[lon0, lat0], [lon1, lat0], [lon1, lat1],
                                                             [lon0, lat1], [lon0, lat0]]])
    fc = dict(type="FeatureCollection", features=[dict(
        type="Feature", properties=dict(name=aoi.name), geometry=geom)])
    path.write_text(json.dumps(fc, indent=1))
