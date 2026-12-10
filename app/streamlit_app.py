"""
Punjab GeoGuardian - interactive dashboard.

    streamlit run app/streamlit_app.py

Pages
  Home             what the tool does + the Lahore case-study headline
  Analyse an area  pick ANY area in Pakistan (city, draw on map, coordinates or a
                   GeoJSON boundary), choose years/season, run the analysis live
  Saved analyses   reopen any previous result, including the case study
  How it works     method, indices, classes, limitations, glossary
"""
import calendar
import io
import json
import sys
import zipfile
from pathlib import Path

import folium
import pandas as pd
import streamlit as st
from folium.plugins import Draw
from streamlit_folium import st_folium

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402
from src.aoi import (AOI, CITY_PRESETS, MAX_AREA_KM2_QUICK, MAX_AREA_KM2_THOROUGH,  # noqa: E402
                     bbox_around, bbox_of_geometry, geometry_from_geojson)

st.set_page_config(page_title="Punjab GeoGuardian", page_icon="🛰️", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
  .block-container {padding-top: 1.6rem; max-width: 1400px;}
  div[data-testid="stMetric"] {background: rgba(127,127,127,0.07); border: 1px solid rgba(127,127,127,0.25);
      border-radius: 10px; padding: 10px 14px;}
  div[data-testid="stMetricLabel"] p {font-size: 0.85rem; opacity: 0.8;}
  .gg-step {font-weight: 700; font-size: 1.05rem; margin: 0.6rem 0 0.2rem 0;}
  .gg-note {opacity: 0.8; font-size: 0.9rem;}
  .gg-hero {background: linear-gradient(90deg, #0F4D1F 0%, #1F4E79 100%); color: white;
      padding: 22px 26px; border-radius: 12px; margin-bottom: 14px;}
  .gg-hero h1 {color: white; margin: 0 0 6px 0; font-size: 2rem;}
  .gg-hero p {color: #E6EEF5; margin: 0; font-size: 1.02rem;}
</style>""", unsafe_allow_html=True)

MONTHS = list(calendar.month_abbr)[1:]
PAGES = ["🏠 Home", "🛰️ Analyse an area", "📂 Saved analyses", "❓ How it works"]
PAGE_LINKS = {"home": 0, "analyse": 1, "saved": 2, "help": 3}  # e.g. http://localhost:8501/?page=saved
if "page" not in st.session_state:
    st.session_state.page = PAGES[PAGE_LINKS.get(st.query_params.get("page", "home"), 0)]


def go(page, **state):
    def _cb():
        st.session_state.page = page
        st.session_state.update(state)
    return _cb


# =============================================================================
# helpers
# =============================================================================
def saved_runs() -> list[Path]:
    runs = []
    if (C.OUT_DIR / "results.json").exists():
        runs.append(C.OUT_DIR)
    base = C.OUT_DIR / "custom"
    if base.exists():
        runs += sorted([p for p in base.iterdir() if (p / "results.json").exists()],
                       key=lambda p: (p / "results.json").stat().st_mtime, reverse=True)
    return runs


def run_label(p: Path) -> str:
    r = json.loads((p / "results.json").read_text())
    a = r["aoi"]
    star = "⭐ " if a.get("is_default") else ""
    return f"{star}{a['name']}  ·  {a['year_old']} vs {a['year_new']}  ·  {r.get('finished', '')}"


def stat(stats: pd.DataFrame, key: str) -> float:
    row = stats[stats.Metric.str.startswith(key)]
    return float(row.Value.iloc[0]) if len(row) else float("nan")


def preview_map(aoi_bbox, polygon=None, height=380):
    lon0, lat0, lon1, lat1 = aoi_bbox
    m = folium.Map(location=[(lat0 + lat1) / 2, (lon0 + lon1) / 2], zoom_start=12, tiles=None)
    folium.TileLayer("OpenStreetMap", name="Streets").add_to(m)
    folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                     attr="Esri World Imagery", name="Satellite").add_to(m)
    folium.Rectangle([[lat0, lon0], [lat1, lon1]], color="#FFD400", weight=3, fill=False,
                     tooltip="Analysis area").add_to(m)
    if polygon:
        folium.GeoJson(polygon, style_function=lambda f: dict(color="#FF00FF", weight=2, fill=False)).add_to(m)
    folium.LayerControl().add_to(m)
    m.fit_bounds([[lat0, lon0], [lat1, lon1]])
    st_folium(m, height=height, use_container_width=True, returned_objects=[], key=f"prev_{aoi_bbox}")


def zip_outputs(aoi: AOI) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for d in (aoi.map_dir, aoi.stats_dir, aoi.geojson_dir, aoi.web_dir):
            for f in d.glob("*"):
                if f.is_file():
                    z.write(f, f"{aoi.slug}/{d.name}/{f.name}")
        rj = aoi.out_dir / "results.json"
        if rj.exists():
            z.write(rj, f"{aoi.slug}/results.json")
    return buf.getvalue()


# =============================================================================
# results view (shared by case study, new analyses and saved analyses)
# =============================================================================
def render_results(out_dir: Path):
    res = json.loads((out_dir / "results.json").read_text())
    aoi = AOI(**res["aoi"])
    y0, y1 = aoi.year_old, aoi.year_new
    stats = pd.read_csv(aoi.stats_dir / "area_statistics.csv")
    M = aoi.map_dir

    st.subheader(f"📍 {aoi.name}")
    st.caption(f"{y0} vs {y1} · season {aoi.season_label} · cloud < {aoi.max_cloud}% · "
               f"{res['mode']} mode · Sentinel-2 scenes used: {res['scenes'][str(y0)]} / {res['scenes'][str(y1)]} "
               f"(+ {res['annual_scenes'][str(y0)]} / {res['annual_scenes'][str(y1)]} for the full-year profile) · "
               f"analysed {res.get('finished', '')}")

    k = st.columns(5)
    total = stat(stats, "Total AOI area")
    b0, b1 = stat(stats, f"Built-up / Urban area {y0}"), stat(stats, f"Built-up / Urban area {y1}")
    v0, v1 = stat(stats, f"Vegetation / Agriculture area {y0}"), stat(stats, f"Vegetation / Agriculture area {y1}")
    conv = stat(stats, "Agriculture-to-Urban conversion (estimated)")
    k[0].metric("Area analysed", f"{total:,.1f} km²", help="1 km² = 100 hectares ≈ 247 acres")
    k[1].metric(f"Built-up {y1}", f"{b1:,.1f} km²", f"{b1 - b0:+.1f} km² since {y0}")
    k[2].metric(f"Vegetation / farmland {y1}", f"{v1:,.1f} km²", f"{v1 - v0:+.1f} km² since {y0}")
    k[3].metric("Farmland → built-up", f"{conv:,.2f} km²", f"{100 * conv / total:.1f}% of the area",
                delta_color="inverse", help="Vegetation/agriculture in the old year AND built-up in the "
                "recent year AND the year's greenest NDVI dropped by ≥ 0.10")
    k[4].metric("Bare land → built-up", f"{stat(stats, 'Other-to-Built-up'):,.2f} km²",
                help="Land that was already bare/levelled in the old year and is built-up now")
    st.info(res["summary_text"], icon="🗒️")

    tabs = st.tabs(["🖼️ Before & after", "🌿 NDVI & NDBI", "🗺️ Land cover", "🔴 Change & hotspots",
                    "🧭 Interactive map", "📊 Statistics & downloads", "✅ Reliability"])

    with tabs[0]:
        c1, c2 = st.columns(2)
        c1.image(str(M / f"01_rgb_{y0}.png"), caption=f"True colour {y0}", width="stretch")
        c2.image(str(M / f"02_rgb_{y1}.png"), caption=f"True colour {y1}", width="stretch")
        st.image(str(M / "12_before_after_panel.png"), caption="Overview: images, NDVI change, land cover and detected conversion",
                 width="stretch")

    with tabs[1]:
        which = st.segmented_control("Index", ["NDVI (vegetation)", "NDBI (built-up)"],
                                     default="NDVI (vegetation)", key=f"idx_{aoi.slug}")
        is_ndvi = (which or "NDVI").startswith("NDVI")
        c1, c2 = st.columns(2)
        n0, n1 = ("03", "04") if is_ndvi else ("05", "06")
        kind = "ndvi" if is_ndvi else "ndbi"
        c1.image(str(M / f"{n0}_{kind}_{y0}.png"), width="stretch")
        c2.image(str(M / f"{n1}_{kind}_{y1}.png"), width="stretch")
        st.markdown("**NDVI = (NIR − Red) / (NIR + Red)**: high (green) = growing vegetation.  \n"
                    "**NDBI = (SWIR − NIR) / (SWIR + NIR)**: high (dark purple) = roofs, roads, concrete *and dry bare soil*.")
        st.image(str(M / "14_chart_index_histograms.png"), width="stretch")

    with tabs[2]:
        c1, c2 = st.columns(2)
        c1.image(str(M / f"07_landcover_{y0}.png"), width="stretch")
        c2.image(str(M / f"08_landcover_{y1}.png"), width="stretch")
        c1.image(str(M / "13_chart_class_areas.png"), width="stretch")
        with c2:
            st.markdown("**What the classes mean**")
            for i in range(3):
                st.markdown(f"<span style='color:{C.CLASS_COLORS[i]};font-size:1.3rem'>■</span> "
                            f"**{C.CLASSES[i]}**: {C.CLASS_DESCRIPTION[i]}", unsafe_allow_html=True)

    with tabs[3]:
        c1, c2 = st.columns(2)
        c1.image(str(M / "09_change_agri_to_urban.png"), caption="Possible farmland → built-up (red)", width="stretch")
        c2.image(str(M / "10_transition_map.png"), caption="All main transitions", width="stretch")
        c1.image(str(M / "11_hotspots_1km.png"), caption="Hotspots on a 1 km grid", width="stretch")
        hot = pd.read_csv(aoi.stats_dir / "hotspots_top10.csv")
        with c2:
            st.markdown("**Top-10 hotspot cells** (1 km × 1 km)")
            st.dataframe(hot[["rank", "lat", "lon", "converted_ha", "pct_of_cell"]].rename(columns={
                "converted_ha": "converted (ha)", "pct_of_cell": "% of cell"}), hide_index=True, width="stretch")
            links = ", ".join(f"[#{int(r['rank'])}](https://www.google.com/maps/@{r['lat']},{r['lon']},16z)"
                              for r in hot.head(5).to_dict("records"))
            st.caption(f"Look at a hotspot on high-resolution imagery (Google Maps): {links}")

    with tabs[4]:
        html = aoi.web_dir / "geoguardian_map.html"
        if html.exists():
            st.caption("Use the layer box (top-right) to switch between years, indices, land cover and the change layer.")
            st.iframe(html, height=680)  # our own generated file (Path), not user HTML
            st.download_button("⬇️ Download this interactive map (HTML)", html.read_bytes(),
                               file_name=f"{aoi.slug}_map.html", mime="text/html")

    with tabs[5]:
        st.markdown("**Area statistics**")
        st.dataframe(stats, hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        tm = pd.read_csv(aoi.stats_dir / "transition_matrix_km2.csv").rename(columns={"Unnamed: 0": f"{y0} ↓ / {y1} →"})
        c1.markdown("**Transition matrix (km²)**: rows = old year, columns = recent year")
        c1.dataframe(tm, hide_index=True, width="stretch")
        bm = aoi.stats_dir / "area_statistics_by_method.csv"
        if bm.exists():
            c2.markdown("**Same figures with other classifiers** (sensitivity check)")
            c2.dataframe(pd.read_csv(bm).rename(columns={"Unnamed: 0": "Metric"}), hide_index=True,
                         width="stretch", height=260)
        st.markdown("**Downloads**")
        d = st.columns(4)
        d[0].download_button("📄 Statistics (CSV)", stats.to_csv(index=False), f"{aoi.slug}_area_statistics.csv",
                             "text/csv", width="stretch")
        d[1].download_button("🔁 Transitions (CSV)", tm.to_csv(index=False), f"{aoi.slug}_transitions.csv",
                             "text/csv", width="stretch")
        gj = aoi.geojson_dir / "agri_to_urban_patches.geojson"
        if gj.exists():
            d[2].download_button("🗺️ Change patches (GeoJSON)", gj.read_bytes(), f"{aoi.slug}_change_patches.geojson",
                                 "application/geo+json", width="stretch")
        d[3].download_button("📦 Everything (ZIP)", zip_outputs(aoi), f"{aoi.slug}_results.zip",
                             "application/zip", width="stretch")

    with tabs[6]:
        c = st.columns(3)
        c[0].metric("Model check (held-out samples)", f"{100 * res['holdout_accuracy']:.0f}%",
                    help="Random Forest accuracy on training blocks it never saw (spatial split). Optimistic.")
        wa = res["worldcover_agreement"]
        c[1].metric("Agreement with ESA WorldCover 2021", f"{100 * wa[str(y0)]:.0f}% / {100 * wa[str(y1)]:.0f}%",
                    help=f"{y0} / {y1}. Independent global map of a different year and method: a plausibility "
                         "check, not an accuracy.")
        c[2].metric("Change patches ≥ 0.5 ha", f"{res['conversion_patches']}")
        vs = C.VAL_DIR / "validation_summary.json"
        if aoi.is_default and vs.exists():
            v = json.loads(vs.read_text())
            st.success(f"**Manual validation (case study):** {v[str(y0)]['correct']}/{v[str(y0)]['n']} points correct "
                       f"in {y0} ({100 * v[str(y0)]['accuracy']:.0f}%), {v[str(y1)]['correct']}/{v[str(y1)]['n']} in {y1} "
                       f"({100 * v[str(y1)]['accuracy']:.0f}%), change points {v['change']['correct']}/{v['change']['n']}.")
            for f, cap in ((C.VAL_DIR / "validation_table.csv", "Validation table"),
                           (C.VAL_DIR / "error_analysis.csv", "Error analysis")):
                if f.exists():
                    with st.expander(cap):
                        st.dataframe(pd.read_csv(f), hide_index=True, width="stretch")
        else:
            st.warning("This area has **not been validated manually**. Treat the numbers as a first screening: "
                       "check hotspots on high-resolution imagery before drawing conclusions.", icon="⚠️")
        st.markdown(f"""
**Things that commonly cause errors**
* Dry, ploughed or freshly harvested fields look like bare/built land in one season (reduced with the full-year NDVI profile).
* Tree-lined housing areas can look like vegetation at 10 m resolution.
* Small buildings, narrow roads and village houses are smaller than a 10 m pixel.
* The season you choose matters: for Punjab, Feb-Mar (wheat green) works best; for other regions pick the main green season.
* Clouds and haze are masked, but very cloudy seasons leave few clear observations.
""")


# =============================================================================
# pages
# =============================================================================
def page_home():
    st.markdown("""<div class="gg-hero"><h1>🛰️ Punjab GeoGuardian</h1>
    <p>See how farmland and green land are turning into built-up land, anywhere in Pakistan, using free
    Sentinel-2 satellite imagery and machine learning.</p></div>""", unsafe_allow_html=True)
    c = st.columns(3)
    c[0].markdown("#### 1 · Choose an area\nPick a city, draw a box on the map, type coordinates or upload a boundary file.")
    c[1].markdown("#### 2 · Choose two years\nFor example 2019 and 2025, and the season to compare (Feb-Mar by default).")
    c[2].markdown("#### 3 · Get the facts\nMaps, areas in km², hotspots, an interactive map and downloadable data in a few minutes.")
    b = st.columns([1, 1, 2])
    b[0].button("🛰️ Analyse an area", type="primary", width="stretch", on_click=go(PAGES[1]))
    if (C.OUT_DIR / "results.json").exists():
        b[1].button("⭐ Open the Lahore case study", width="stretch",
                    on_click=go(PAGES[2], selected_run=str(C.OUT_DIR)))
        st.divider()
        st.markdown("### Case study: Lahore - Raiwind Road corridor, 2019 vs 2025")
        res = json.loads((C.OUT_DIR / "results.json").read_text())
        st.write(res["summary_text"])
        st.image(str(C.MAP_DIR / "12_before_after_panel.png"), width="stretch")
    st.caption("Learning prototype by an AIRI Team PITB AI intern. Results are estimates of *possible* change, "
               "not official records, and make no claim about the legality of any development.")


def page_analyse():
    st.title("🛰️ Analyse an area")
    st.markdown('<div class="gg-step">Step 1 · Choose the area</div>', unsafe_allow_html=True)
    how = st.segmented_control("How do you want to choose it?",
                               ["🏙️ Pick a city", "✏️ Draw on the map", "⌨️ Type coordinates", "📁 Upload a boundary"],
                               default="🏙️ Pick a city", key="how")
    name, bbox, polygon = None, None, None

    if how == "🏙️ Pick a city":
        c1, c2 = st.columns([2, 1])
        city = c1.selectbox("City / place", list(CITY_PRESETS), index=0)
        size = c2.slider("Box size (km × km)", 2, 12, 8, help="Larger areas take longer to download.")
        lat, lon = CITY_PRESETS[city]
        name, bbox = city, bbox_around(lat, lon, size)

    elif how == "✏️ Draw on the map":
        st.caption("Use the ■ (rectangle) or ⬟ (polygon) tool on the left of the map, then draw your area. "
                   "Jump to a city first if you like.")
        jump = st.selectbox("Centre the map on", list(CITY_PRESETS), index=0, key="jump")
        lat, lon = CITY_PRESETS[jump]
        m = folium.Map(location=[lat, lon], zoom_start=12, tiles=None)
        folium.TileLayer("OpenStreetMap", name="Streets").add_to(m)
        folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                         attr="Esri World Imagery", name="Satellite").add_to(m)
        Draw(export=False, draw_options=dict(polyline=False, circle=False, marker=False, circlemarker=False,
                                             rectangle=dict(shapeOptions=dict(color="#FFD400")),
                                             polygon=dict(shapeOptions=dict(color="#FF00FF"))),
             edit_options=dict(edit=False)).add_to(m)
        folium.LayerControl().add_to(m)
        out = st_folium(m, height=480, use_container_width=True, key=f"draw_{jump}",
                        returned_objects=["last_active_drawing"])
        drawing = (out or {}).get("last_active_drawing")
        if drawing and drawing.get("geometry"):
            geom = drawing["geometry"]
            bbox = bbox_of_geometry(geom)
            polygon = None if _is_rectangle(geom) else geom
            name = st.text_input("Name this area", value=f"Drawn area near {jump.split(' - ')[0]}")
        else:
            st.info("Draw a rectangle or polygon on the map to continue.", icon="✏️")

    elif how == "⌨️ Type coordinates":
        mode = st.radio("Format", ["Centre point + size", "Corner coordinates (bounding box)"], horizontal=True)
        if mode.startswith("Centre"):
            c = st.columns(3)
            lat = c[0].number_input("Latitude (°N)", 23.6, 37.1, 31.4000, format="%.4f")
            lon = c[1].number_input("Longitude (°E)", 60.8, 77.9, 74.2500, format="%.4f")
            size = c[2].slider("Box size (km × km)", 2, 12, 8)
            bbox = bbox_around(lat, lon, size)
        else:
            c = st.columns(4)
            w = c[0].number_input("West (min lon)", 60.8, 77.9, 74.20, format="%.4f")
            s_ = c[1].number_input("South (min lat)", 23.6, 37.1, 31.35, format="%.4f")
            e = c[2].number_input("East (max lon)", 60.8, 77.9, 74.30, format="%.4f")
            n = c[3].number_input("North (max lat)", 23.6, 37.1, 31.43, format="%.4f")
            bbox = (w, s_, e, n)
        st.caption("Tip: in Google Maps, right-click a place to copy its latitude, longitude.")
        name = st.text_input("Name this area", value="My area")

    else:
        up = st.file_uploader("Upload a boundary (GeoJSON polygon in WGS84, e.g. exported from geojson.io)",
                              type=["geojson", "json"])
        if up:
            try:
                polygon = geometry_from_geojson(json.loads(up.getvalue()))
                bbox = bbox_of_geometry(polygon)
                name = st.text_input("Name this area", value=Path(up.name).stem.replace("_", " ").title())
            except Exception as ex:  # noqa: BLE001
                st.error(f"Could not read the file: {ex}")
        else:
            st.caption("No file? Draw your area at https://geojson.io, then Save → GeoJSON.")

    if not bbox:
        return

    st.markdown('<div class="gg-step">Step 2 · Choose the years and season</div>', unsafe_allow_html=True)
    c = st.columns([1, 1, 2, 1])
    y_old = c[0].selectbox("Old year", list(range(2018, 2026)), index=1)
    y_new = c[1].selectbox("Recent year", list(range(2019, 2027)), index=6)
    m0, m1 = c[2].select_slider("Season to compare (same months in both years)", options=MONTHS,
                                value=("Feb", "Mar"),
                                help="Pick the months when crops are green. Punjab: Feb-Mar (wheat). "
                                     "Sindh: Jan-Mar. Northern KP: Apr-Jun.")
    cloud = c[3].slider("Max cloud %", 5, 60, 20)
    i0, i1 = MONTHS.index(m0) + 1, MONTHS.index(m1) + 1
    season_start, season_end = f"{i0:02d}-01", f"{i1:02d}-{calendar.monthrange(2021, i1)[1]:02d}"
    speed = st.radio("Speed", ["⚡ Quick (recommended)", "🔬 Thorough (all scenes, slower)"], horizontal=True,
                     help="Quick uses the 6 clearest scenes of the season and 2 per month for the full-year "
                          "profile. Thorough uses every scene.")
    mode = "quick" if speed.startswith("⚡") else "thorough"

    aoi = AOI(name=name or "My area", bbox=bbox, polygon=polygon, year_old=y_old, year_new=y_new,
              season_start=season_start, season_end=season_end, max_cloud=cloud)
    left, right = st.columns([3, 2])
    with left:
        preview_map(aoi.bbox, polygon)
    with right:
        st.markdown('<div class="gg-step">Step 3 · Run</div>', unsafe_allow_html=True)
        st.metric("Area", f"{aoi.approx_area_km2:,.1f} km²",
                  help=f"Limit: {MAX_AREA_KM2_QUICK} km² (quick) / {MAX_AREA_KM2_THOROUGH} km² (thorough)")
        mins = max(1, round(aoi.approx_area_km2 / 64 * (3.5 if mode == "quick" else 12)))
        st.markdown(f"<span class='gg-note'>Estimated time: about **{mins} min** (depends on your internet speed). "
                    f"Keep this page open while it runs.</span>", unsafe_allow_html=True)
        problems = aoi.problems(mode)
        for p in problems:
            st.error(p, icon="🚫")
        done = (aoi.out_dir / "results.json").exists()
        if done:
            st.success("This exact area and settings were analysed before; showing the saved result.", icon="💾")
        clicked = st.button("🚀 Run analysis" if not done else "🔁 Run again (re-download)", type="primary",
                            disabled=bool(problems), width="stretch")
    if clicked:
        run_now(aoi, mode, refresh=done)
    if (aoi.out_dir / "results.json").exists():
        st.divider()
        render_results(aoi.out_dir)


def _is_rectangle(geom) -> bool:
    try:
        ring = geom["coordinates"][0]
        return geom["type"] == "Polygon" and len(ring) == 5 and len({round(p[0], 6) for p in ring}) == 2
    except Exception:  # noqa: BLE001
        return False


def run_now(aoi: AOI, mode: str, refresh: bool):
    from src.engine import run_analysis
    bar = st.progress(0.0, text="Starting ...")
    with st.status("Running the GeoAI pipeline ...", expanded=True) as status:
        def progress(f, msg):
            bar.progress(min(max(f, 0.0), 1.0), text=msg)

        def log(msg):
            st.write(msg)
        try:
            run_analysis(aoi, mode=mode, refresh=refresh, progress=progress, log=log)
            status.update(label="Analysis complete ✅", state="complete", expanded=False)
            st.toast("Analysis complete", icon="✅")
        except Exception as ex:  # noqa: BLE001
            status.update(label="Analysis failed", state="error")
            st.error(f"{ex}")
            st.caption("Tips: choose a longer season, raise the cloud limit, or try a different / larger area.")


def page_saved():
    st.title("📂 Saved analyses")
    runs = saved_runs()
    if not runs:
        st.info("No analyses yet. Go to **Analyse an area** to run one.")
        return
    labels = {str(p): run_label(p) for p in runs}
    default = st.session_state.get("selected_run", str(runs[0]))
    keys = list(labels)
    sel = st.selectbox("Choose an analysis", keys, index=keys.index(default) if default in keys else 0,
                       format_func=lambda k: labels[k])
    st.session_state.selected_run = sel
    render_results(Path(sel))


def page_help():
    st.title("❓ How it works")
    st.markdown(f"""
### The workflow
1. **Area & grid**: your area is projected to its UTM zone and divided into 10 m × 10 m pixels.
2. **Satellite images**: Sentinel-2 Level-2A images (ESA Copernicus, free) for the chosen season of both years are
   downloaded from the Microsoft Planetary Computer; clouds, shadows and haze are masked using the
   Scene Classification Layer, and a **median composite** is built for each year.
3. **Calibration**: the recent year is radiometrically normalised to the old year using unchanged built/bare pixels.
4. **Indices & features**: NDVI, NDBI, MNDWI, BSI, their 70 m neighbourhood mean/spread, and a **full-year NDVI
   profile** (a field is green in *some* season even when it is ploughed; a road never is).
5. **Machine learning**: a Random Forest (300 trees) is trained on ~2,400 pixels chosen with the help of ESA
   WorldCover 2021 and checked against each year's own spectra, then classifies every pixel into
   Vegetation/Agriculture, Built-up/Urban or Other. A 3×3 majority filter removes speckle.
6. **Change detection**: *farmland → built-up* = vegetation in the old year **and** built-up in the recent year
   **and** a drop of ≥ 0.10 in the year's greenest NDVI. Patches < 0.05 ha are ignored.
7. **Areas & hotspots**: pixel counts × 100 m², summarised on a 1 km grid.

### The two key indices
| Index | Formula (Sentinel-2 bands) | High values mean |
|---|---|---|
| **NDVI** | (NIR − Red) / (NIR + Red) = (B8 − B4) / (B8 + B4) | green, growing plants |
| **NDBI** | (SWIR − NIR) / (SWIR + NIR) = (B11 − B8) / (B11 + B8) | roofs, roads, concrete and dry soil |

### Land classes
""")
    for i in range(3):
        st.markdown(f"<span style='color:{C.CLASS_COLORS[i]};font-size:1.3rem'>■</span> **{C.CLASSES[i]}**: "
                    f"{C.CLASS_DESCRIPTION[i]}", unsafe_allow_html=True)
    st.markdown("""
### Limits - please read
* 10 m pixels: small houses, narrow streets and village clusters are partly missed; edges are approximate.
* Results are **estimates of possible change**, not official land records, and say nothing about whether any
  development is legal.
* Only the Lahore case study has been validated manually (150 points). For new areas, check hotspots on
  high-resolution imagery (links in the hotspot table) before using the numbers.
* Choose a season when crops are green in your region; otherwise fallow fields are harder to separate from bare land.

### Glossary
* **Sentinel-2**: two (now three) European satellites imaging the whole Earth every ~5 days at 10 m resolution.
* **Composite**: one cloud-free image made from many images (here: the median of each pixel).
* **Hectare (ha)**: 100 m × 100 m. 1 km² = 100 ha ≈ 247 acres.
* **Random Forest**: many decision trees voting on each pixel's class.
""")


# =============================================================================
st.sidebar.markdown("## 🛰️ Punjab GeoGuardian")
st.sidebar.radio("Go to", PAGES, key="page", label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.caption("Data: Copernicus Sentinel-2 (ESA) via Microsoft Planetary Computer · ESA WorldCover 2021 · "
                   "Esri World Imagery basemap.")
st.sidebar.caption("AIRI Team PITB · AI Internship Task 3 · learning prototype")

{PAGES[0]: page_home, PAGES[1]: page_analyse, PAGES[2]: page_saved, PAGES[3]: page_help}[st.session_state.page]()
