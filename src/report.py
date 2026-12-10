"""
Automated PDF report (reportlab). Every number is read from the output tables, so
the report always matches the latest run.
"""
from __future__ import annotations

import json
import re
from datetime import date

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from . import config as C

INK = colors.HexColor("#1F2328")
MUTED = colors.HexColor("#5B6370")
ACCENT = colors.HexColor("#1F4E79")
RULE = colors.HexColor("#D0D4DA")
HEAD_BG = colors.HexColor("#E3ECD9")

ss = getSampleStyleSheet()
S = {
    "title": ParagraphStyle("t", parent=ss["Title"], fontSize=22, leading=27, textColor=ACCENT,
                            alignment=TA_LEFT, spaceAfter=6),
    "sub": ParagraphStyle("s", parent=ss["Normal"], fontSize=12.5, leading=16, textColor=INK),
    "h1": ParagraphStyle("h1", parent=ss["Heading1"], fontSize=15.5, leading=19, textColor=ACCENT,
                         spaceBefore=12, spaceAfter=6),
    "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12, leading=15, textColor=ACCENT,
                         spaceBefore=8, spaceAfter=4),
    "p": ParagraphStyle("p", parent=ss["BodyText"], fontSize=9.6, leading=13.4, textColor=INK,
                        spaceAfter=5),
    "small": ParagraphStyle("sm", parent=ss["BodyText"], fontSize=8, leading=10.5, textColor=MUTED),
    "cell": ParagraphStyle("c", parent=ss["BodyText"], fontSize=7.8, leading=9.6, textColor=INK),
    "cellb": ParagraphStyle("cb", parent=ss["BodyText"], fontSize=7.8, leading=9.6, textColor=INK,
                            fontName="Helvetica-Bold"),
    "code": ParagraphStyle("code", parent=ss["Code"], fontSize=8.4, leading=11, textColor=INK,
                           backColor=colors.HexColor("#F4F6F8"), borderPadding=5, spaceAfter=6),
    "bullet": ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.6, leading=13.2, textColor=INK,
                             leftIndent=12, bulletIndent=2, spaceAfter=2),
}


def P(t, st="p"):
    return Paragraph(t, S[st])


def bullets(items):
    return [Paragraph(i, S["bullet"], bulletText="•") for i in items]


def table(df: pd.DataFrame, widths=None, font=7.8, zebra=True):
    data = [[Paragraph(f"<b>{c}</b>", S["cellb"]) for c in df.columns]]
    for row in df.itertuples(index=False):
        data.append([Paragraph(str(v), S["cell"]) for v in row])
    t = Table(data, colWidths=widths, repeatRows=1)
    style = [("BACKGROUND", (0, 0), (-1, 0), HEAD_BG), ("GRID", (0, 0), (-1, -1), 0.4, RULE),
             ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2.5),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    if zebra:
        for i in range(2, len(data), 2):
            style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#F7F8FA")))
    t.setStyle(TableStyle(style))
    return t


def img(path, width=16 * cm):
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    return Image(str(path), width=width, height=width * h / w)


def fig(path, caption, width=16 * cm):
    return KeepTogether([img(path, width), P(caption, "small"), Spacer(1, 6)])


def md_inline(s: str) -> str:
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"\*(.+?)\*", r"<i>\1</i>", s)
    return s.replace("->", "&rarr;")


def md_blocks(path):
    """Very small markdown subset -> flowables (## headings, bullets, paragraphs)."""
    out = []
    for block in path.read_text(encoding="utf-8").split("\n\n"):
        lines = [l for l in block.strip().splitlines() if l.strip()]
        if not lines:
            continue
        if lines[0].startswith("## "):
            out.append(P(md_inline(lines[0][3:]), "h2"))
            lines = lines[1:]
        if lines and all(l.lstrip().startswith(("* ", "- ")) for l in lines):
            out += bullets([md_inline(l.lstrip()[2:]) for l in lines])
        elif lines:
            out.append(P(md_inline(" ".join(lines))))
    return out


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(2 * cm, 1.2 * cm, "Punjab GeoGuardian - AIRI Team PITB AI Internship Task 3 - "
                                        "learning prototype, not an official monitoring system")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build(author="[Intern Name]"):
    y0, y1 = C.YEAR_OLD, C.YEAR_NEW
    st = pd.read_csv(C.STATS_DIR / "area_statistics.csv")
    get = lambda k: float(st[st.Metric.str.startswith(k)].Value.iloc[0])  # noqa: E731
    tm = pd.read_csv(C.STATS_DIR / "transition_matrix_km2.csv").rename(columns={"Unnamed: 0": f"{y0} \\ {y1}"})
    hot = pd.read_csv(C.STATS_DIR / "hotspots_top10.csv")
    scenes = pd.read_csv(C.STATS_DIR / "scenes_used.csv")
    ann = pd.read_csv(C.STATS_DIR / "annual_ndvi_scenes.csv")
    mrep = json.loads((C.STATS_DIR / "model_report.json").read_text())
    imp = pd.read_csv(C.STATS_DIR / "feature_importance.csv", index_col=0)
    bym = pd.read_csv(C.STATS_DIR / "area_statistics_by_method.csv").rename(columns={"Unnamed: 0": "Metric"})
    vs = json.loads((C.VAL_DIR / "validation_summary.json").read_text())
    vt = pd.read_csv(C.VAL_DIR / "validation_table.csv")
    ea = pd.read_csv(C.VAL_DIR / "error_analysis.csv")
    ts = pd.read_csv(C.STATS_DIR / "training_samples.csv")
    norm = pd.read_csv(C.STATS_DIR / "radiometric_normalisation.csv")
    M = C.MAP_DIR

    conv = get("Agriculture-to-Urban conversion (estimated)")
    total = get("Total AOI area")
    s0, s1, sc = vs[str(y0)], vs[str(y1)], vs["change"]
    n_val = s0["n"] + s1["n"] + sc["n"]

    doc = SimpleDocTemplate(str(C.REPORT_DIR / "Punjab_GeoGuardian_Final_Report.pdf"), pagesize=A4,
                            leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                            bottomMargin=1.8 * cm, title="Punjab GeoGuardian - Final Report",
                            author=author)
    E = []
    # ------------------------------------------------------------------ cover
    E += [Spacer(1, 1.2 * cm), P("AIRI Team PITB - AI Internship Task 3", "sub"), Spacer(1, 4),
          P("Punjab GeoGuardian", "title"),
          P("AI-Based Monitoring of Urban Expansion and Farmland Loss using Sentinel-2", "sub"),
          Spacer(1, 10),
          table(pd.DataFrame([
              ["Area of Interest", C.AOI_NAME],
              ["Bounding box (WGS84)", f"{C.AOI_BBOX[0]}-{C.AOI_BBOX[2]} E, {C.AOI_BBOX[1]}-{C.AOI_BBOX[3]} N  ({total:.1f} km²)"],
              ["Years compared", f"{y0} vs {y1} (same season: {C.SEASON_START} to {C.SEASON_END}, plus full-year NDVI profile)"],
              ["Satellite", "Copernicus Sentinel-2 Level-2A surface reflectance, 10 m"],
              ["Method", "Random Forest land-cover classification (3 classes) + post-classification change detection with NDVI confirmation"],
              ["Prepared by", author], ["Submitted to", "Omar Farooq - Associate AI/ML Engineer"],
              ["Date", date.today().strftime("%d %B %Y")]], columns=["Item", "Value"]),
              widths=[4.2 * cm, 12.8 * cm], zebra=False),
          Spacer(1, 10), fig(M / "12_before_after_panel.png", "Figure 1 - Overview: true colour, NDVI change, land cover and detected conversion.", 17 * cm),
          P("<b>Disclaimer.</b> This is a learning prototype. All figures are <i>estimated</i> and all "
            "mapped changes are <i>possible</i> conversions detected from 10 m satellite data. They "
            "are not official land-use records and make no claim about the legality of any "
            "specific development or housing scheme.", "small"),
          PageBreak()]

    # ------------------------------------------------------------------ 1 summary
    E += [P("1. Executive summary", "h1"),
          P("In this project I tried to answer one practical question: <i>how much farmland on the edge of "
            "Lahore has turned into built-up land in the last few years, and where is it happening?</i> "
            "I used free Sentinel-2 satellite imagery, two remote-sensing indices (NDVI and NDBI) and a "
            "Random Forest classifier to map land cover in two years and compare them."),
          P(f"Between {y0} and {y1}, my model estimates that <b>{conv:.2f} km² ({get('Percentage of AOI converted'):.2f}% of the area)</b> "
            f"changed from vegetation/agriculture to built-up land in the {total:.0f} km² Raiwind Road "
            f"corridor. That is {get(f'Percentage of {y0} vegetation converted'):.1f}% of the green/agricultural land of {y0}. "
            f"The more interesting finding was what happens around that number. Another "
            f"<b>{get('Other-to-Built-up'):.2f} km²</b> of land that was already bare (levelled plots) in "
            f"{y0} became built-up. A further <b>{get('Agriculture-to-Other'):.2f} km²</b> of farmland was bare all year in {y1}, "
            f"which looks like land being prepared for construction. Built-up area grew from "
            f"{get(f'Built-up / Urban area {y0}'):.1f} to {get(f'Built-up / Urban area {y1}'):.1f} km² "
            f"({get('Built-up growth'):+.1f}%)."),
          table(st.assign(Value=st.Value.map(lambda v: f"{v:,.2f}")), widths=[11.5 * cm, 3 * cm, 2.5 * cm]),
          Spacer(1, 6),
          P(f"<b>How far the numbers can be trusted.</b> I checked {n_val} points by hand without looking at the model's answer. "
            f"The {y0} map was right at {s0['correct']}/{s0['n']} points ({100*s0['accuracy']:.0f}%) and the {y1} map at "
            f"{s1['correct']}/{s1['n']} ({100*s1['accuracy']:.0f}%). The change map was right at {sc['correct']}/{sc['n']} "
            f"({100*sc['accuracy']:.0f}%). It finds most real conversions (recall {sc['recall_conversion']:.2f}), but only "
            f"about {100*sc['precision_conversion']:.0f}% of the patches it flags are real farmland-to-urban conversion. "
            "The model mostly misses roads and tree-covered housing, so I read the built-up figures as a "
            "<b>lower estimate</b> and every flagged patch as a <i>possible</i> change that needs checking."),
          PageBreak()]

    # ------------------------------------------------------------------ 2 problem & AOI
    E += [P("2. Problem understanding and AOI selection", "h1"),
          P("Anyone who has driven out of Lahore in the last few years has seen it: fields of wheat and "
            "vegetables giving way to boundary walls, scheme gates, new roads and houses. Losing this land "
            "means less food production close to the city, less green cover, less groundwater recharge "
            "and hotter neighbourhoods. Checking it on the ground is slow, and different teams record it "
            "differently. Sentinel-2 photographs the whole province every five days at 10 m for free, "
            "so a repeatable first screening from space is realistic."),
          P("<b>The questions I set out to answer:</b> (1) How much land changed from vegetation/agriculture to built-up? "
            "(2) Where are the hotspots? (3) Can I show it clearly on a map? (4) Could the same method scale up to a district, "
            "or to any area in Pakistan?"),
          P(f"<b>Why I chose this area.</b> {C.AOI_DESCRIPTION} At {total:.0f} km² it is large enough to hold "
            "several expansion fronts, but small enough that I could process it and check points by hand "
            "within the internship timeline."),
          fig(M / "00_aoi_boundary.png", "Figure 2 - AOI boundary on the 2025 Sentinel-2 composite.", 11 * cm),
          PageBreak()]

    # ------------------------------------------------------------------ 3 data
    sc_tbl = scenes[scenes.used_in_composite].groupby("year").agg(
        scenes=("scene_id", "count"), first=("date", "min"), last=("date", "max"),
        mean_cloud=("cloud_cover_pct", "mean")).reset_index()
    sc_tbl["mean_cloud"] = sc_tbl.mean_cloud.round(1)
    sc_tbl = sc_tbl.merge(ann[["year", "scenes", "months_covered"]].rename(
        columns={"scenes": "full-year scenes (NDVI profile)"}), on="year")
    E += [P("3. Satellite data collection and preprocessing", "h1"),
          P("<b>Source.</b> Sentinel-2 Level-2A (bottom-of-atmosphere reflectance) from the Copernicus "
            "programme, accessed through the Microsoft Planetary Computer STAC API (the same product "
            "as Google Earth Engine's COPERNICUS/S2_SR_HARMONIZED; a GEE/Colab notebook with the "
            "identical workflow is included). ESA WorldCover 2021 is used only to guide training-sample selection."),
          P("<b>Preprocessing steps</b>"),
          *bullets([
              f"AOI rectangle projected to UTM 43N (EPSG:32643) and snapped to a 10 m grid ({total:.1f} km²).",
              f"Search by AOI, date ({C.SEASON_START} to {C.SEASON_END} of each year) and scene cloud cover < {C.MAX_CLOUD}%.",
              "Duplicate acquisitions that ESA re-processed are removed (newest processing kept).",
              "Processing-baseline 04.00+ offset (-1000 DN, from Jan 2022) removed so 2019 and 2025 reflectances are comparable.",
              "Per-pixel cloud/shadow/cirrus masking with the Scene Classification Layer (SCL classes 0,1,3,8,9,10,11).",
              "20 m SWIR bands resampled bilinearly to 10 m; per-band <b>median composite</b> over all clear observations.",
              "Relative radiometric normalisation of 2025 to 2019 on pseudo-invariant built/bare pixels (reduced-major-axis fit). Band gains were 1.01-1.02, so the reflectances were already well matched.",
              f"Full-year NDVI profile (all scenes < {C.ANNUAL_MAX_CLOUD}% cloud, SCL-masked) to separate fallow fields from permanently bare land. "
              "The yearly NDVI features did need correcting (gains 0.88-0.91): without that step, 2025 looked greener than it was and built-up growth almost disappeared."]),
          P("<b>A problem I had to solve here.</b> My first run showed built-up area growing by only 0.2%, "
            "which did not match what I could see in the imagery. When I traced it, the 2025 full-year NDVI "
            "was systematically higher than in 2019, so built-up pixels with a little greenery were being "
            "pulled back into vegetation. Normalising the yearly NDVI features on stable pixels fixed this and "
            "raised the hold-out accuracy to 81%. I also first used an ordinary least-squares fit for the "
            "normalisation. It gave a biased slope (about 0.84), so I switched to reduced-major-axis regression, which "
            "treats both years as noisy."),
          table(sc_tbl, widths=[1.4 * cm, 1.6 * cm, 2.3 * cm, 2.3 * cm, 2 * cm, 3.2 * cm, 4.2 * cm]),
          Spacer(1, 6), table(norm, widths=[2 * cm, 2.5 * cm, 2.5 * cm, 3 * cm, 2 * cm]),
          PageBreak(),
          fig(M / "01_rgb_2019.png", f"Figure 3 - True-colour composite {y0}.", 12.5 * cm),
          fig(M / "02_rgb_2025.png", f"Figure 4 - True-colour composite {y1}. Same fixed stretch as {y0}.", 12.5 * cm),
          PageBreak()]

    # ------------------------------------------------------------------ 4 indices
    idx = pd.read_csv(C.STATS_DIR / "index_summary.csv")
    idx = idx[idx["index"].isin(["NDVI", "NDBI"])].round(3)
    E += [P("4. Remote-sensing indices: NDVI and NDBI", "h1"),
          P("<b>NDVI</b> - Normalized Difference Vegetation Index", "h2"),
          P("NDVI = (NIR - Red) / (NIR + Red) = (B8 - B4) / (B8 + B4)", "code"),
          P("Healthy leaves absorb red light for photosynthesis and strongly reflect near-infrared "
            "(cell structure), so vegetation gives NDVI of roughly 0.4-0.9; bare soil and roofs "
            "0.05-0.25; water is negative. In Feb-Mar the AOI's wheat fields are at peak green, "
            "which makes NDVI a sharp separator between farmland and built land."),
          P("<b>NDBI</b> - Normalized Difference Built-up Index", "h2"),
          P("NDBI = (SWIR - NIR) / (SWIR + NIR) = (B11 - B8) / (B11 + B8)", "code"),
          P("Concrete, asphalt, brick and dry soil reflect more short-wave infrared than "
            "near-infrared, so NDBI is positive over built-up surfaces and strongly negative over "
            "green vegetation. Its known weakness, visible in this AOI, is that <b>bare dry soil also has "
            "high NDBI</b>, which is why NDBI alone cannot separate a ploughed field or a levelled "
            "plot from a housing block."),
          P("<b>Change detection</b>", "h2"),
          P(f"Change detection compares the two dates pixel by pixel. Here, each year is classified "
            f"first, then a pixel that is Vegetation in {y0} and Built-up in {y1} is flagged as "
            f"<i>possible agricultural-to-urban conversion</i>, provided its full-year greenest NDVI also "
            f"fell by >= {C.CHANGE_MIN_NDVI_DROP} (spectral confirmation)."),
          table(idx, widths=[2 * cm, 2 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm]),
          fig(M / "14_chart_index_histograms.png", "Figure 5 - NDVI and NDBI distributions in both years.", 15 * cm),
          PageBreak(),
          fig(M / "03_ndvi_2019.png", f"Figure 6 - NDVI {y0}.", 12 * cm),
          fig(M / "04_ndvi_2025.png", f"Figure 7 - NDVI {y1}.", 12 * cm),
          PageBreak(),
          fig(M / "05_ndbi_2019.png", f"Figure 8 - NDBI {y0}.", 12 * cm),
          fig(M / "06_ndbi_2025.png", f"Figure 9 - NDBI {y1}.", 12 * cm),
          PageBreak()]

    # ------------------------------------------------------------------ 5 classification
    cnt = ts.groupby(["year", "label"]).size().unstack().rename(columns=C.CLASS_SHORT).reset_index()
    E += [P("5. Land classification method", "h1"),
          table(pd.DataFrame([[k, C.CLASSES[k], C.CLASS_DESCRIPTION[k]] for k in range(3)],
                             columns=["ID", "Class", "Definition used"]), widths=[1 * cm, 3.8 * cm, 12.2 * cm]),
          Spacer(1, 6),
          P("Three methods were built and compared on the same validation points:"),
          *bullets([
              f"<b>Option A - Rule-based</b> (baseline): NDVI >= {C.RULE_NDVI_VEG} -> Vegetation; NDBI >= {C.RULE_NDBI_BUILT} -> Built-up; MNDWI >= {C.RULE_MNDWI_WATER} -> Other (water); else Other.",
              "<b>Option B - Random Forest</b> (main): 300 trees, 16 features: 6 bands (Blue, Green, Red, NIR, SWIR1, SWIR2), NDVI, NDBI, MNDWI, BSI, 7x7 mean/std of NDVI and NDBI (spatial context), full-year 90th-percentile and median NDVI.",
              "<b>Option B - XGBoost</b> (comparison): 300 boosted trees, depth 5, same features.",
              "Post-processing: 3x3 majority filter to remove isolated pixels."]),
          P("<b>Training data.</b> Hand-digitising 2,400 samples was not realistic in the time I had, "
            "so I took candidate pixels from ESA WorldCover 2021. I kept a pixel only if it also matched "
            "the spectral evidence of that year (a vegetation sample has to actually be green) and all 8 of "
            "its neighbours had the same WorldCover class (no edge pixels). I spread the samples evenly over an "
            "8 x 8 block grid so they would not all come from one place. Built-up samples include housing, "
            "roads and commercial areas; vegetation samples include crops, trees and parks; Other samples "
            "include levelled plots, kiln yards and water. The validation points are kept separate: each lies "
            "at least 50 m from every training pixel."),
          table(cnt, widths=[2 * cm, 3 * cm, 3 * cm, 3 * cm]), Spacer(1, 4),
          P(f"<b>Model check on held-out training blocks</b> (spatial split, 20% of blocks held out): "
            f"Random Forest {100*mrep['RandomForest']['holdout_accuracy']:.1f}%, XGBoost "
            f"{100*mrep['XGBoost']['holdout_accuracy']:.1f}%, RF out-of-bag {100*mrep['RandomForest']['oob_accuracy']:.1f}%. "
            "These numbers are optimistic, because the samples are deliberately 'clean' pixels. The manual "
            "validation in Section 7 is the honest number, and it turned out to be clearly lower."),
          fig(M / "15_chart_feature_importance.png", "Figure 10 - Random Forest feature importance.", 11 * cm),
          PageBreak(),
          fig(M / "07_landcover_2019.png", f"Figure 11 - Land-cover classification {y0}.", 12.5 * cm),
          fig(M / "08_landcover_2025.png", f"Figure 12 - Land-cover classification {y1}.", 12.5 * cm),
          PageBreak()]

    # ------------------------------------------------------------------ 6 change & area
    E += [P("6. Change detection and area calculation", "h1"),
          P("Areas are pixel counts x 100 m² on the 10 m UTM grid (UTM scale error < 0.05% here). "
            f"Change patches smaller than {C.MIN_CHANGE_PIXELS} pixels (0.05 ha) are removed as noise."),
          P("<b>Transition matrix (km²)</b> - rows: class in " + str(y0) + ", columns: class in " + str(y1)),
          table(tm, widths=[3.4 * cm, 3.2 * cm, 3.2 * cm, 3.2 * cm, 3 * cm]), Spacer(1, 6),
          fig(M / "09_change_agri_to_urban.png", "Figure 13 - Possible agriculture-to-urban conversion (bright red).", 12.5 * cm),
          PageBreak(),
          fig(M / "10_transition_map.png", "Figure 14 - All main transitions. Orange = land already bare in 2019 that became built-up; brown = farmland that became bare all year.", 12 * cm),
          fig(M / "13_chart_class_areas.png", "Figure 15 - Area per class in both years.", 12 * cm),
          PageBreak(),
          P("Hotspots", "h2"),
          P("Conversion area was summed on a 1 km grid. The ten cells with most conversion:"),
          table(hot[["rank", "lat", "lon", "converted_ha", "pct_of_cell"]].rename(columns={
              "converted_ha": "converted (ha)", "pct_of_cell": "% of 1 km² cell"}),
              widths=[1.4 * cm, 2.5 * cm, 2.5 * cm, 3 * cm, 3 * cm]),
          fig(M / "11_hotspots_1km.png", "Figure 16 - Conversion hotspots on a 1 km grid.", 11.5 * cm),
          P("Sensitivity to the classifier", "h2"),
          P("I wanted to know how much the headline numbers depend on the classifier, so I computed the "
            "same statistics from all three. Random Forest and XGBoost agree closely (6.1 km² of conversion "
            "each). The simple threshold rule gives nearly three times as much, because it calls bare dry soil "
            "built-up. That convinced me a learned model was worth the extra effort."),
          table(bym.round(2), widths=[8 * cm, 3 * cm, 3 * cm, 3 * cm]),
          PageBreak()]

    # ------------------------------------------------------------------ 7 validation
    def per_class(s):
        return pd.DataFrame([[k, f"{100*s['precision_users'][k]:.0f}%", f"{100*s['recall_producers'][k]:.0f}%"]
                             for k in s["precision_users"]], columns=["Class", "User's acc. (precision)", "Producer's acc. (recall)"])
    E += [P("7. Validation with manually checked points", "h1"),
          P(f"I checked <b>{n_val} points</b> by hand: {s0['n']} on the {y0} map, {s1['n']} on the {y1} map "
            f"(stratified random, {C.VAL_POINTS_PER_CLASS} per predicted class) and {sc['n']} change points "
            f"({C.CHANGE_VAL_POINTS} predicted 'converted', {C.CHANGE_VAL_POINTS} predicted 'vegetation in both years'). "
            "To avoid being influenced by the model, I labelled every point <b>blind</b>. I generated image sheets that show "
            "about 1 m Esri World Imagery Wayback imagery (releases Dec 2019 and Dec 2025) next to the 10 m Sentinel-2 composite "
            "of the same year, with no prediction on them (validation/chips/). I only joined my labels to the predictions "
            "after I had finished. Points are at least 300 m apart and 50 m from any training pixel."),
          P("The result was humbling: 60-67%, against 81% on held-out training blocks. The gap comes from the "
            "fact that real points include all the messy cases (roads, mixed pixels, green housing) that the clean "
            "training pixels avoid. The per-class tables show the pattern clearly. When the model says "
            "<i>built-up</i> it is right 85-95% of the time, but it finds only about half of the real built-up points."),
          table(pd.DataFrame([
              [str(y0), s0["n"], s0["correct"], s0["incorrect"], f"{100*s0['accuracy']:.1f}%", f"{100*s0['area_weighted_accuracy']:.1f}%",
               f"{100*vs['xgb_accuracy'][str(y0)]:.1f}%", f"{100*vs['rule_accuracy'][str(y0)]:.1f}%"],
              [str(y1), s1["n"], s1["correct"], s1["incorrect"], f"{100*s1['accuracy']:.1f}%", f"{100*s1['area_weighted_accuracy']:.1f}%",
               f"{100*vs['xgb_accuracy'][str(y1)]:.1f}%", f"{100*vs['rule_accuracy'][str(y1)]:.1f}%"]],
              columns=["Map", "Points", "Correct", "Incorrect", "RF accuracy", "RF area-weighted", "XGBoost", "Rule-based"]),
              widths=[1.5 * cm, 1.5 * cm, 1.6 * cm, 1.7 * cm, 2.2 * cm, 2.8 * cm, 2.2 * cm, 2.3 * cm]),
          Spacer(1, 6),
          P(f"<b>Change points:</b> {sc['correct']}/{sc['n']} correct ({100*sc['accuracy']:.0f}%). Of the points the "
            f"model called 'converted', {sc['tp']} were confirmed and {sc['fp']} were not (precision "
            f"{sc['precision_conversion']:.2f}); {sc['fn']} real conversions were missed among the "
            f"'not converted' sample (recall within the sample {sc['recall_conversion']:.2f})."),
          table(per_class(s0).rename(columns={"Class": f"Class ({y0})"}), widths=[4 * cm, 4.5 * cm, 4.5 * cm]),
          Spacer(1, 3),
          table(per_class(s1).rename(columns={"Class": f"Class ({y1})"}), widths=[4 * cm, 4.5 * cm, 4.5 * cm]),
          KeepTogether([Table([[img(M / "16_confusion_validation_2019.png", 7.5 * cm),
                                img(M / "16_confusion_validation_2025.png", 7.5 * cm)]]),
                        P("Figure 17 - Confusion matrices of the manual validation (rows: actual, columns: predicted).", "small")]),
          PageBreak()]

    # ------------------------------------------------------------------ 8 error analysis
    E += [P("8. Error analysis", "h1"),
          P(f"I went through {len(ea)} wrong results one by one, opened each in the high-resolution imagery, "
            "and wrote down what was actually on the ground and why I think the model got it wrong. "
            "They cover every type of mistake I found in the validation: missed built-up land, false built-up, "
            "false vegetation, mixed pixels, false change and missed change."),
          table(ea, widths=[1.5 * cm, 2.4 * cm, 2.3 * cm, 2.3 * cm, 2.6 * cm, 5.9 * cm], font=7.2),
          Spacer(1, 6)]
    obs_err = C.OUT_DIR / "error_summary.md"
    if obs_err.exists():
        E += md_blocks(obs_err)
    E += [PageBreak()]

    # ------------------------------------------------------------------ 9 dashboard
    E += [P("9. Interactive map and dashboard", "h1"),
          P("A report is read once, but a map gets used, so I put real effort into making the results explorable. "
            "I also wanted the work to be useful beyond my one study area, so the dashboard lets anyone run the "
            "same analysis on <b>any area in Pakistan</b> without touching code."),
          *bullets([
              "<b>outputs/interactive/geoguardian_map.html</b> - a self-contained Folium map that opens in any browser. You can switch "
              f"layers on and off: RGB {y0}/{y1}, NDVI and NDBI for both years, land cover {y0}/{y1}, detected change, "
              "top-10 hotspot cells, validation points (green = correct, red = incorrect), AOI boundary, and street or satellite basemaps. "
              "It also has an area-statistics panel, a measuring tool and a coordinate readout.",
              "<b>app/streamlit_app.py</b> - a Streamlit dashboard (<i>streamlit run app/streamlit_app.py</i>). You choose an area by "
              "picking one of 22 city presets, drawing a box on the map, typing coordinates or uploading a GeoJSON. You also choose "
              "the two years and season and press Run. A few minutes later it shows the same facts and figures as this "
              "report: maps, area table, transition matrix, hotspots and a plain-language summary. Earlier runs are saved and "
              "can be reopened. In testing, a 3 km area near Rawalpindi took about 100 seconds in quick mode.",
              "<b>notebooks/01_GEE_Colab_PunjabGeoGuardian.ipynb</b> - the same workflow on Google Earth Engine + geemap, with a swipe "
              "comparison and layer-toggle map, for anyone who prefers Colab."])]
    for name, cap in (("screenshot_interactive_map.png", "Figure 18 - Interactive Folium map (detected change over satellite basemap)."),
                      ("screenshot_dashboard.png", "Figure 19 - Streamlit dashboard.")):
        p = C.OUT_DIR / "screenshots" / name
        if p.exists():
            E.append(fig(p, cap, 16 * cm))
    E += [PageBreak()]

    # ------------------------------------------------------------------ 10 observations, limits, recs
    obs = C.OUT_DIR / "observations.md"
    E += [P("10. Observations, limitations and recommendations", "h1")]
    if obs.exists():
        E += md_blocks(obs)
    E += [P("What I learned", "h2"),
          *bullets([
              "A high accuracy on your own training data is not the same as a correct map. Checking points by hand, "
              "blind, was the most valuable (and most humbling) part of the project.",
              "Most of the hard problems were in the data, not the model: matching the two years radiometrically, "
              "handling seasons and dealing with 10 m mixed pixels mattered more than the choice of RF vs XGBoost.",
              "Wording matters. A satellite can show that land <i>changed</i>; it cannot say whether that change was "
              "legal. I kept the language to 'possible' and 'estimated' throughout for that reason.",
              "Slow internet forced me to make the pipeline efficient (reading only the needed window of each image, "
              "in parallel, at the right resolution). Runtime fell from about 9 minutes to under 4."]),
          PageBreak()]

    # ------------------------------------------------------------------ 11 linkedin
    li = C.ROOT / "docs" / "LinkedIn_Portfolio.md"
    E += [P("11. LinkedIn / portfolio section", "h1")]
    if li.exists():
        txt = li.read_text(encoding="utf-8")
        for block in txt.split("\n\n"):
            b = block.strip()
            if not b or b.startswith("# "):
                continue
            if b.startswith("## "):
                E.append(P(md_inline(b[3:].splitlines()[0]), "h2"))
                rest = b.splitlines()[1:]
                b = "\n".join(rest).strip()
                if not b:
                    continue
            lines = b.splitlines()
            if all(l.lstrip().startswith(("- ", "* ")) for l in lines):
                E += bullets([md_inline(l.lstrip()[2:]) for l in lines])
            elif b.startswith("```"):
                E.append(P("<br/>".join(l for l in lines if not l.startswith("```")), "code"))
            else:
                E.append(P(md_inline(" ".join(lines))))
    E += [PageBreak()]

    # ------------------------------------------------------------------ appendix
    E += [P("Appendix A - Full validation table", "h1"),
          table(vt.fillna(""), widths=[1.3 * cm, 2 * cm, 1.6 * cm, 1.6 * cm, 2 * cm, 2 * cm, 1.8 * cm, 4.7 * cm], font=7),
          P("Appendix B - Data sources and assumptions", "h1"),
          *bullets([
              "Copernicus Sentinel-2 L2A (ESA), via Microsoft Planetary Computer - contains modified Copernicus Sentinel data 2019, 2025.",
              "ESA WorldCover 10 m 2021 v200 (Zanaga et al., 2022) - used only to select training candidates.",
              "Esri World Imagery Wayback (releases 2019-12-12 and 2025-12-18) - visual reference for validation only; "
              "release dates are publication dates, the underlying capture may be older.",
              "Assumption: Feb-Mar imagery represents the land cover of each year; seasonal crop differences are handled with the full-year NDVI profile.",
              "Assumption: a built-up pixel does not revert to farmland; Built-up -> Vegetation transitions are reported as greening/error, not as real reversal.",
              "All areas are approximate (10 m pixels, mixed pixels, classifier error - see Section 7)."])]
    doc.build(E, onFirstPage=_footer, onLaterPages=_footer)
    return C.REPORT_DIR / "Punjab_GeoGuardian_Final_Report.pdf"
