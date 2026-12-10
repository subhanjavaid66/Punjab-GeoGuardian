"""
Interactive Folium map with toggleable layers (Option B of the brief):
old/new RGB, NDVI, NDBI, old/new land cover, detected change, hotspots,
validation points and the AOI boundary, on top of OSM / Esri satellite basemaps.
Output: outputs/interactive/geoguardian_map.html (self-contained, open in any browser).
"""
from __future__ import annotations

import base64
import io
import json

import folium
import matplotlib
import numpy as np
import pandas as pd
from folium.plugins import Fullscreen, MeasureControl, MousePosition
from PIL import Image
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds

from . import config as C


def _to_mercator(arr, grid, resampling=Resampling.nearest, dst_nodata=np.nan):
    src_bounds = grid.bounds
    t, w, h = calculate_default_transform(grid.crs, "EPSG:3857", grid.width, grid.height, *src_bounds)
    dst = np.full((arr.shape[0], h, w) if arr.ndim == 3 else (h, w), dst_nodata,
                  dtype="float32")
    src = arr.astype("float32")
    if arr.ndim == 3:
        for i in range(arr.shape[0]):
            reproject(src[i], dst[i], src_transform=grid.transform, src_crs=grid.crs,
                      dst_transform=t, dst_crs="EPSG:3857", resampling=resampling,
                      src_nodata=np.nan, dst_nodata=np.nan)
    else:
        reproject(src, dst, src_transform=grid.transform, src_crs=grid.crs, dst_transform=t,
                  dst_crs="EPSG:3857", resampling=resampling, src_nodata=np.nan, dst_nodata=np.nan)
    west, north = t * (0, 0)
    east, south = t * (w, h)
    lon0, lat0, lon1, lat1 = transform_bounds("EPSG:3857", "EPSG:4326", west, south, east, north)
    return dst, [[lat0, lon0], [lat1, lon1]]


def _data_url(rgba: np.ndarray, fmt="PNG") -> str:
    img = Image.fromarray((np.clip(rgba, 0, 1) * 255).astype("uint8"))
    buf = io.BytesIO()
    if fmt == "JPEG":
        img.convert("RGB").save(buf, "JPEG", quality=85)
        mime = "image/jpeg"
    else:
        img.save(buf, "PNG", optimize=True)
        mime = "image/png"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode()


def _colormap_rgba(arr, cmap, vmin, vmax):
    norm = np.clip((arr - vmin) / (vmax - vmin), 0, 1)
    rgba = cmap(np.nan_to_num(norm))
    rgba[..., 3] = np.where(np.isfinite(arr), 1.0, 0.0)
    return rgba


def _class_rgba(cls_merc, alpha=1.0):
    rgba = np.zeros(cls_merc.shape + (4,))
    for k, col in C.CLASS_COLORS.items():
        rgba[cls_merc == k] = matplotlib.colors.to_rgba(col, alpha)
    return rgba


def _legend_html(y0, y1, short):
    import html as _html
    short = _html.escape(short)
    items = "".join(
        f'<div><span style="background:{C.CLASS_COLORS[k]}"></span>{C.CLASSES[k]}</div>'
        for k in range(3))
    return f"""
    <div id="gg-legend" style="position: fixed; bottom: 24px; left: 12px; z-index: 9999;
      background: rgba(255,255,255,.94); padding: 10px 12px; border-radius: 6px;
      font: 12px/1.45 system-ui, sans-serif; color:#1F2328; box-shadow: 0 1px 4px rgba(0,0,0,.25);">
      <b>Punjab GeoGuardian</b><br><span style="color:#5B6370">{short}, {y0} vs {y1}</span>
      <style>#gg-legend span{{display:inline-block;width:12px;height:12px;margin-right:6px;
              vertical-align:-1px;border-radius:2px}}</style>
      <div style="margin-top:6px">{items}
      <div><span style="background:{C.CHANGE_COLOR}"></span>Possible agri-to-urban conversion</div>
      <div><span style="background:#7A0177"></span>Hotspot cell (1 km)</div></div>
      <div style="margin-top:6px;color:#5B6370;max-width:230px">Learning prototype - estimated
      change, not an official land-use record. Toggle layers top-right.</div>
    </div>"""


def build_map(comps, class_maps, change_code, hot_df, grid, val_points=None, stats=None,
              out_path=None, aoi=None):
    from .viz import NDBI_CMAP, NDVI_CMAP, rgb_image
    from .aoi import AOI
    aoi = aoi or AOI.default()
    y0, y1 = aoi.year_old, aoi.year_new
    lon0, lat0, lon1, lat1 = aoi.bbox
    m = folium.Map(location=[(lat0 + lat1) / 2, (lon0 + lon1) / 2], zoom_start=12 if aoi.approx_area_km2 > 60 else 13,
                   tiles=None, control_scale=True)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery", name="Esri satellite (high-res, current)").add_to(m)

    def overlay(rgba, bounds, name, show=False, opacity=1.0, fmt="PNG"):
        folium.raster_layers.ImageOverlay(image=_data_url(rgba, fmt), bounds=bounds, name=name,
                                          opacity=opacity, show=show, interactive=False,
                                          zindex=1).add_to(m)

    for y in (y0, y1):
        rgb = rgb_image(comps[y])
        merc, b = _to_mercator(np.moveaxis(rgb, 2, 0), grid, Resampling.bilinear)
        rgba = np.dstack([np.moveaxis(merc, 0, 2), np.isfinite(merc[0]).astype(float)])
        rgba = np.nan_to_num(rgba)
        overlay(rgba, b, f"Sentinel-2 RGB {y}", show=(y == y1), fmt="PNG")
    for y in (y0, y1):
        nd, b = _to_mercator(comps[y]["NDVI"], grid, Resampling.bilinear)
        overlay(_colormap_rgba(nd, NDVI_CMAP, -0.1, 0.8), b, f"NDVI {y}")
        nb, b = _to_mercator(comps[y]["NDBI"], grid, Resampling.bilinear)
        overlay(_colormap_rgba(nb, NDBI_CMAP, -0.45, 0.2), b, f"NDBI {y}")
    for y in (y0, y1):
        cm = class_maps[y].astype("float32"); cm[cm == 255] = np.nan
        cmm, b = _to_mercator(cm, grid)
        overlay(_class_rgba(cmm), b, f"Land cover {y}", opacity=0.85)
    code = change_code.astype("float32"); code[code == 255] = np.nan
    cd, b = _to_mercator(code, grid)
    rgba = np.zeros(cd.shape + (4,))
    rgba[cd == 1] = matplotlib.colors.to_rgba(C.CHANGE_COLOR)
    overlay(rgba, b, f"Detected change: agriculture -> urban ({y0}->{y1})", show=True)

    # hotspots
    fg = folium.FeatureGroup(name="Top-10 conversion hotspots (1 km cells)", show=True)
    for r in hot_df.itertuples():
        half_lat = 0.5 / 111.0
        half_lon = 0.5 / (111.0 * np.cos(np.radians(r.lat)))
        folium.Rectangle([[r.lat - half_lat, r.lon - half_lon], [r.lat + half_lat, r.lon + half_lon]],
                         color="#7A0177", weight=2, fill=False,
                         tooltip=f"Hotspot #{r.rank}: ~{r.converted_ha} ha converted "
                                 f"({r.pct_of_cell}% of cell)").add_to(fg)
    fg.add_to(m)

    if val_points is not None and len(val_points):
        fgv = folium.FeatureGroup(name="Validation points (manual check)", show=False)
        # expects columns PointID, Set, Actual, Predicted, Correct, Notes, Lat, Lon
        for r in val_points.itertuples():
            col = "#1A9850" if r.Correct == "Correct" else "#D73027"
            folium.CircleMarker([r.Lat, r.Lon], radius=4, color="white", weight=1, fill=True,
                                fill_color=col, fill_opacity=1,
                                tooltip=f"{r.PointID} ({r.Set}): actual {r.Actual}, predicted "
                                        f"{r.Predicted} - {r.Correct}. {r.Notes}").add_to(fgv)
        fgv.add_to(m)

    folium.GeoJson(json.loads((aoi.geojson_dir / "aoi.geojson").read_text()), name="AOI boundary",
                   style_function=lambda f: dict(color="#FFD400", weight=3, fill=False)).add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    Fullscreen().add_to(m)
    MeasureControl(primary_area_units="hectares").add_to(m)
    MousePosition(position="bottomright", separator=" | ", num_digits=5).add_to(m)
    m.get_root().html.add_child(folium.Element(_legend_html(y0, y1, aoi.short)))
    if stats is not None:
        rows = "".join(f"<tr><td>{r.Metric}</td><td style='text-align:right'>{r.Value:,.2f} {r.Unit}</td></tr>"
                       for r in stats.itertuples())
        m.get_root().html.add_child(folium.Element(f"""
        <details style="position: fixed; top: 80px; left: 56px; z-index: 9999; max-width: 430px;
          background: rgba(255,255,255,.95); padding: 8px 12px; border-radius: 6px;
          font: 12px/1.4 system-ui, sans-serif; box-shadow: 0 1px 4px rgba(0,0,0,.25)">
          <summary style="cursor:pointer;font-weight:600">Area statistics (click)</summary>
          <table style="margin-top:6px;border-collapse:collapse">{rows}</table></details>"""))
    out_path = out_path or (aoi.web_dir / "geoguardian_map.html")
    m.save(str(out_path))
    return out_path
