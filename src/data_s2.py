"""
Load Sentinel-2 imagery for an AOI, filter by date and cloud cover, mask clouds
per pixel and build a median composite; plus a full-year NDVI profile and the
ESA WorldCover 2021 map used to guide training samples.

Equivalent Earth Engine logic (see notebooks/01_GEE_Colab_PunjabGeoGuardian.ipynb):

    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
      .filterBounds(aoi).filterDate(start, end)
      .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
      .map(mask_scl).median().clip(aoi)

Every public function takes an `AOI` (src/aoi.py); passing None uses the
default case-study AOI from config.py.
"""
from __future__ import annotations

import json
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import planetary_computer
import pystac_client
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from shapely.geometry import box as shp_box
from shapely.geometry import shape

from . import config as C
from .aoi import AOI

GDAL_ENV = dict(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF,.tiff",
    GDAL_HTTP_MAX_RETRY="5",
    GDAL_HTTP_RETRY_DELAY="2",
    VSI_CACHE="TRUE",
)


def _aoi(aoi):
    return aoi or AOI.default()


# --------------------------------------------------------------------------
# Target grid
# --------------------------------------------------------------------------
@dataclass
class Grid:
    crs: str
    transform: rasterio.Affine
    width: int
    height: int

    @property
    def bounds(self):
        t = self.transform
        return (t.c, t.f + t.e * self.height, t.c + t.a * self.width, t.f)

    @property
    def pixel_area_km2(self) -> float:
        return abs(self.transform.a * self.transform.e) / 1e6

    def profile(self, count: int, dtype: str = "float32", nodata=None) -> dict:
        return dict(driver="GTiff", crs=self.crs, transform=self.transform,
                    width=self.width, height=self.height, count=count, dtype=dtype,
                    nodata=nodata, compress="deflate", tiled=True)


def make_grid(aoi: AOI | None = None) -> Grid:
    """Project the WGS84 AOI box to its UTM zone and snap it to the 10 m pixel grid."""
    aoi = _aoi(aoi)
    lon0, lat0, lon1, lat1 = aoi.bbox
    tr = Transformer.from_crs("EPSG:4326", aoi.crs, always_xy=True)
    xs, ys = tr.transform([lon0, lon1, lon0, lon1], [lat0, lat0, lat1, lat1])
    p = C.PIXEL_SIZE
    xmin, xmax = np.floor(min(xs) / p) * p, np.ceil(max(xs) / p) * p
    ymin, ymax = np.floor(min(ys) / p) * p, np.ceil(max(ys) / p) * p
    width, height = int((xmax - xmin) / p), int((ymax - ymin) / p)
    return Grid(aoi.crs, from_origin(xmin, ymax, p, p), width, height)


# --------------------------------------------------------------------------
# STAC search
# --------------------------------------------------------------------------
def open_catalog():
    return pystac_client.Client.open(C.STAC_URL, modifier=planetary_computer.sign_inplace)


def _dedupe(items):
    """ESA re-processed parts of the archive; the same acquisition can appear twice
    (e.g. baseline 02.12 and 05.00). Keep only the newest processing per
    acquisition = (sensing date, relative orbit, MGRS tile)."""
    best = {}
    for it in items:
        p = it.id.split("_")
        key = (p[2][:8], p[3], p[4])
        if key not in best or p[5] > best[key].id.split("_")[5]:
            best[key] = it
    return list(best.values())


def coverage(item, aoi: AOI) -> float:
    """Share of the AOI rectangle covered by the scene's data footprint (0-1)."""
    try:
        box = shp_box(*aoi.bbox)
        return float(shape(item.geometry).intersection(box).area / box.area)
    except Exception:
        return 1.0


def _rank(items, aoi):
    """Best first: scenes covering (almost) the whole AOI, then lowest cloud cover."""
    return sorted(items, key=lambda it: (coverage(it, aoi) < 0.95,
                                         it.properties.get("eo:cloud_cover", 100)))


def search_scenes(aoi: AOI | None, year: int, max_scenes: int | None = None):
    """Sentinel-2 L2A items over the AOI for the season of `year` (cloud-filtered).
    With max_scenes, keep only the best scenes (full AOI coverage, least cloud)."""
    aoi = _aoi(aoi)
    cat = open_catalog()
    # season may wrap the year end (e.g. 11-01 to 02-28): then start in the previous year
    y_start = year - 1 if aoi.season_start > aoi.season_end else year
    search = cat.search(collections=[C.S2_COLLECTION], bbox=aoi.bbox,
                        datetime=f"{y_start}-{aoi.season_start}/{year}-{aoi.season_end}",
                        query={"eo:cloud_cover": {"lt": aoi.max_cloud}})
    items = _dedupe(search.items())
    if max_scenes and len(items) > max_scenes:
        items = _rank(items, aoi)[:max_scenes]
    return sorted(items, key=lambda it: it.datetime)


def scene_table(items) -> list[dict]:
    return [dict(scene_id=it.id, date=it.datetime.strftime("%Y-%m-%d"),
                 mgrs_tile=it.properties.get("s2:mgrs_tile"),
                 cloud_cover_pct=round(float(it.properties.get("eo:cloud_cover", np.nan)), 2),
                 processing_baseline=it.properties.get("s2:processing_baseline"),
                 platform=it.properties.get("platform")) for it in items]


# --------------------------------------------------------------------------
# Reading & compositing
# --------------------------------------------------------------------------
def _read_to_grid(href: str, grid: Grid, resampling=Resampling.nearest) -> np.ndarray:
    """Read the part of a remote Cloud-Optimised GeoTIFF that covers `grid`.
    If the target grid is coarser than the file, the file's own overview level is
    opened so that only the small pre-computed version is downloaded."""
    href = planetary_computer.sign(href)
    with rasterio.Env(**GDAL_ENV):
        with rasterio.open(href) as probe:
            same_crs = probe.crs is not None and probe.crs.to_string() == grid.crs
            factor = abs(grid.transform.a) / abs(probe.transform.a) if same_crs else 1.0
            ovrs = probe.overviews(1)
        kw = {}
        usable = [i for i, o in enumerate(ovrs) if o <= factor + 1e-6]
        if usable:
            kw["overview_level"] = usable[-1]
        with rasterio.open(href, **kw) as src:
            with WarpedVRT(src, crs=grid.crs, transform=grid.transform,
                           width=grid.width, height=grid.height,
                           resampling=resampling, src_nodata=src.nodata or 0,
                           nodata=0) as vrt:
                return vrt.read(1)


def _boa_offset(item) -> float:
    """Since processing baseline 04.00 (25 Jan 2022) L2A DNs carry a +1000 offset.
    GEE's S2_SR_HARMONIZED removes it for you; here we remove it explicitly."""
    try:
        return 1000.0 if float(item.properties.get("s2:processing_baseline", "0")) >= 4.0 else 0.0
    except ValueError:
        return 0.0


def _read_assets(item, names, grid, resampling) -> dict:
    """Read several bands of one scene in parallel (the link is latency-bound)."""
    with ThreadPoolExecutor(max_workers=len(names)) as ex:
        arrs = ex.map(lambda n: _read_to_grid(item.assets[n].href, grid, resampling[n]), names)
        return dict(zip(names, arrs))


def _load_scene(item, grid: Grid) -> dict:
    res = {b: Resampling.nearest if b in C.BANDS_10M else Resampling.bilinear for b in C.BANDS}
    res["SCL"] = Resampling.nearest
    raw = _read_assets(item, ["SCL"] + C.BANDS, grid, res)
    valid = ~np.isin(raw["SCL"], C.SCL_MASK_VALUES)
    offset = _boa_offset(item)
    out = {}
    for b in C.BANDS:
        dn = raw[b].astype("float32")
        refl = np.clip((dn - offset) / 10000.0, 0, 1.5)
        refl[(dn == 0) | ~valid] = np.nan
        out[b] = refl
    out["_valid_frac"] = float(np.mean(np.isfinite(out["B04"])))
    return out


def build_composite(aoi: AOI | None, year: int, grid: Grid | None = None, max_scenes=None,
                    workers: int = 4, log=print):
    aoi = _aoi(aoi)
    grid = grid or make_grid(aoi)
    items = search_scenes(aoi, year, max_scenes)
    if not items:
        raise RuntimeError(f"No Sentinel-2 scenes with < {aoi.max_cloud}% cloud found for {year} "
                           f"({aoi.season_label}). Try a longer season or a higher cloud limit.")
    log(f"[{year}] {len(items)} scenes with < {aoi.max_cloud}% cloud ({aoi.season_label})")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        scenes = list(ex.map(lambda it: _load_scene(it, grid), items))
    meta = scene_table(items)
    for m, s in zip(meta, scenes):
        m["valid_fraction_in_aoi"] = round(s["_valid_frac"], 3)
    keep = [i for i, s in enumerate(scenes) if s["_valid_frac"] > 0.05]
    if not keep:
        raise RuntimeError(f"All {year} scenes are cloudy or outside the AOI.")
    for i, m in enumerate(meta):
        m["used_in_composite"] = i in keep
    scenes = [scenes[i] for i in keep]
    comp = {}
    for b in C.BANDS:
        stack = np.stack([s[b] for s in scenes], axis=0)
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)  # all-cloud pixels -> NaN is expected
            comp[b] = np.nanmedian(stack, axis=0).astype("float32")
        if b == "B04":
            comp["obs_count"] = np.sum(np.isfinite(stack), axis=0).astype("float32")
    log(f"[{year}] composite from {len(scenes)} usable scenes; median clear observations "
        f"per pixel = {int(np.median(comp['obs_count']))}")
    return comp, meta, grid


def _composite_path(aoi, year):
    return aoi.data_dir / f"s2_composite_{year}.tif"


def save_composite(comp: dict, grid: Grid, year: int, aoi: AOI | None = None):
    aoi = _aoi(aoi)
    path = _composite_path(aoi, year)
    names = C.BANDS + ["obs_count"]
    with rasterio.open(path, "w", **grid.profile(len(names), "float32", nodata=np.nan)) as dst:
        for i, b in enumerate(names, start=1):
            dst.write(comp[b].astype("float32"), i)
            dst.set_band_description(i, b)
    return path


def load_composite(year: int, aoi: AOI | None = None):
    aoi = _aoi(aoi)
    with rasterio.open(_composite_path(aoi, year)) as src:
        comp = {src.descriptions[i]: src.read(i + 1) for i in range(src.count)}
        grid = Grid(src.crs.to_string(), src.transform, src.width, src.height)
    return comp, grid


def get_composite(year: int, aoi: AOI | None = None, force: bool = False, max_scenes=None,
                  log=print):
    """Cached access: build from the STAC API the first time, then read from disk."""
    aoi = _aoi(aoi)
    aoi.ensure_dirs()
    path = _composite_path(aoi, year)
    meta_path = aoi.stats_dir / f"scenes_{year}.json"
    if path.exists() and meta_path.exists() and not force:
        comp, grid = load_composite(year, aoi)
        return comp, json.loads(meta_path.read_text()), grid
    comp, meta, grid = build_composite(aoi, year, max_scenes=max_scenes, log=log)
    save_composite(comp, grid, year, aoi)
    meta_path.write_text(json.dumps(meta, indent=2))
    return comp, meta, grid


# --------------------------------------------------------------------------
# Annual NDVI profile (all seasons)
# --------------------------------------------------------------------------
def _load_ndvi_scene(item, grid: Grid):
    raw = _read_assets(item, ["SCL", "B04", "B08"], grid,
                       {"SCL": Resampling.nearest, "B04": Resampling.nearest, "B08": Resampling.nearest})
    scl = raw["SCL"]
    off = _boa_offset(item)
    red, nir = raw["B04"].astype("float32"), raw["B08"].astype("float32")
    bad = np.isin(scl, C.SCL_MASK_VALUES) | (red == 0) | (nir == 0)
    r, n = (red - off) / 1e4, (nir - off) / 1e4
    with np.errstate(all="ignore"):
        nd = ((n - r) / (n + r)).astype("float16")
    nd[bad] = np.nan
    return nd


def _coarse(grid: Grid, f: int) -> Grid:
    t = grid.transform
    return Grid(grid.crs, rasterio.Affine(t.a * f, t.b, t.c, t.d, t.e * f, t.f),
                int(np.ceil(grid.width / f)), int(np.ceil(grid.height / f)))


def _upsample(arr: np.ndarray, src: Grid, dst: Grid) -> np.ndarray:
    from rasterio.warp import reproject
    out = np.full((dst.height, dst.width), np.nan, dtype="float32")
    reproject(arr.astype("float32"), out, src_transform=src.transform, src_crs=src.crs,
              dst_transform=dst.transform, dst_crs=dst.crs, resampling=Resampling.bilinear,
              src_nodata=np.nan, dst_nodata=np.nan)
    return out


def build_annual_ndvi(aoi: AOI | None, year: int, grid: Grid, per_month: int | None = None,
                      res_factor: int = 1, workers: int = 6, log=print):
    """NDVI statistics over a whole calendar year.

    A farm field is bare for part of the year (ploughing, harvest, fallow) but is
    green in at least one season, whereas a road, roof or graded construction plot
    never is. The 90th-percentile NDVI over the year (a robust 'greenest' value)
    therefore separates *agricultural land* from *bare/built land* much better than
    a single-season composite. With per_month, only the clearest scenes of each
    month are used (quick mode); with res_factor=2 the profile is read from the
    files' built-in 20 m overviews (4x less data) and resampled to 10 m."""
    aoi = _aoi(aoi)
    cat = open_catalog()
    items = _dedupe(cat.search(collections=[C.S2_COLLECTION], bbox=aoi.bbox,
                               datetime=f"{year}-01-01/{year}-12-31",
                               query={"eo:cloud_cover": {"lt": C.ANNUAL_MAX_CLOUD}}).items())
    if per_month:
        by_m = defaultdict(list)
        for it in items:
            by_m[it.datetime.month].append(it)
        items = [it for m in by_m.values() for it in _rank(m, aoi)[:per_month]]
    items = sorted(items, key=lambda it: it.datetime)
    g = _coarse(grid, res_factor) if res_factor > 1 else grid
    log(f"[{year}] annual NDVI profile from {len(items)} scenes at {int(C.PIXEL_SIZE * res_factor)} m")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        stack = np.stack(list(ex.map(lambda it: _load_ndvi_scene(it, g), items)))
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        s32 = stack.astype("float32")
        p90 = np.nanpercentile(s32, 90, axis=0).astype("float32")
        med = np.nanmedian(s32, axis=0).astype("float32")
        n = np.sum(np.isfinite(s32), axis=0).astype("float32")
    if g is not grid:
        p90, med, n = (_upsample(a, g, grid) for a in (p90, med, n))
    months = sorted({it.datetime.strftime("%m") for it in items})
    return dict(NDVI_ann_p90=p90, NDVI_ann_median=med, NDVI_ann_count=n), dict(
        year=year, scenes=len(items), months_covered=",".join(months),
        resolution_m=int(C.PIXEL_SIZE * res_factor))


def get_annual_ndvi(year: int, grid: Grid, aoi: AOI | None = None, force: bool = False,
                    per_month: int | None = None, res_factor: int = 1, log=print):
    aoi = _aoi(aoi)
    path = aoi.data_dir / f"ndvi_annual_{year}.tif"
    meta_path = aoi.stats_dir / f"annual_ndvi_{year}.json"
    names = ["NDVI_ann_p90", "NDVI_ann_median", "NDVI_ann_count"]
    if path.exists() and meta_path.exists() and not force:
        with rasterio.open(path) as src:
            return ({n: src.read(i + 1) for i, n in enumerate(names)},
                    json.loads(meta_path.read_text()))
    out, meta = build_annual_ndvi(aoi, year, grid, per_month=per_month, res_factor=res_factor, log=log)
    with rasterio.open(path, "w", **grid.profile(3, "float32", nodata=np.nan)) as dst:
        for i, n in enumerate(names, start=1):
            dst.write(out[n], i)
            dst.set_band_description(i, n)
    meta_path.write_text(json.dumps(meta, indent=2))
    return out, meta


# --------------------------------------------------------------------------
# ESA WorldCover (used only to guide training-sample selection)
# --------------------------------------------------------------------------
def get_worldcover(grid: Grid, aoi: AOI | None = None, force: bool = False) -> np.ndarray:
    aoi = _aoi(aoi)
    path = aoi.data_dir / "esa_worldcover_2021.tif"
    if path.exists() and not force:
        with rasterio.open(path) as src:
            return src.read(1)
    cat = open_catalog()
    items = list(cat.search(collections=[C.WORLDCOVER_COLLECTION], bbox=aoi.bbox,
                            datetime="2021-01-01/2021-12-31").items())
    if not items:
        raise RuntimeError("ESA WorldCover 2021 not found for this AOI")
    wc = np.zeros((grid.height, grid.width), dtype="uint8")
    for it in items:
        arr = _read_to_grid(it.assets["map"].href, grid, Resampling.nearest)
        wc = np.where(wc == 0, arr, wc)
    with rasterio.open(path, "w", **grid.profile(1, "uint8", nodata=0)) as dst:
        dst.write(wc, 1)
    return wc
