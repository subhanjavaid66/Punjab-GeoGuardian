"""Builds notebooks/01_GEE_Colab_PunjabGeoGuardian.ipynb (Google Earth Engine version)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


md("""
# Punjab GeoGuardian - Google Earth Engine + Colab version
### AI-based monitoring of urban expansion and farmland loss | AOI: Lahore peri-urban belt (Raiwind Road corridor) | 2019 vs 2025

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

This notebook implements the full workflow of the task brief on **Google Earth Engine (GEE)**:

`Select AOI -> load Sentinel-2 -> cloud-free median composite -> NDVI & NDBI -> classify land cover (Random Forest) -> compare 2019 vs 2025 -> detect changed pixels -> area statistics -> interactive map -> validation`

It is the cloud twin of the local Python pipeline in this repository (`run_pipeline.py`), which
uses the *same* Sentinel-2 L2A data via the Microsoft Planetary Computer and produced the maps
and numbers in the report. Parameters here are identical, so results should agree within a few
percent (small differences come from GEE's own resampling and the random training sample).

**Before running:** you need a Google account registered for Earth Engine and a Google Cloud
project ID (free for non-commercial use: https://code.earthengine.google.com/register).
""")

md("## 0. Setup")
code("""
!pip -q install earthengine-api geemap
import ee, geemap
import pandas as pd
""")
code("""
# Authenticate once per session; replace with your own Cloud project ID
ee.Authenticate()
ee.Initialize(project="YOUR-GEE-CLOUD-PROJECT-ID")
""")

md("""
## 1. Area of Interest, years and parameters
A ~240 km² rectangle on the south-western edge of Lahore along Raiwind Road: a typical
urban-agricultural frontier with large housing developments built between 2019 and 2025.
Both years use the **same season (1 Feb - 31 Mar)**: the Rabi wheat crop is green, and the Nov-Jan smog season is avoided.
""")
code("""
AOI_NAME = "Lahore Peri-Urban Belt - Raiwind Road Corridor"
aoi = ee.Geometry.Rectangle([74.17, 31.32, 74.33, 31.46])
YEAR_OLD, YEAR_NEW = 2019, 2025
SEASON = ("02-01", "03-31")
MAX_CLOUD = 20
SCALE = 10
print("AOI area (km2):", aoi.area(1).divide(1e6).getInfo())
""")

md("""
## 2. Load Sentinel-2, filter by date and cloud, mask clouds, median composite
`COPERNICUS/S2_SR_HARMONIZED` is Level-2A surface reflectance with the 2022 processing-baseline
offset already removed, so 2019 and 2025 values are directly comparable.
Per-pixel cloud masking uses the Scene Classification Layer (SCL).
""")
code("""
BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]

def mask_scl(img):
    scl = img.select("SCL")
    bad = (scl.eq(0).Or(scl.eq(1)).Or(scl.eq(3)).Or(scl.eq(8))
           .Or(scl.eq(9)).Or(scl.eq(10)).Or(scl.eq(11)))
    return img.updateMask(bad.Not()).select(BANDS).divide(10000).copyProperties(img, ["system:time_start"])

def s2_collection(start, end, max_cloud):
    return (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(aoi).filterDate(start, end)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud))
            .map(mask_scl))

def composite(year):
    col = s2_collection(f"{year}-{SEASON[0]}", f"{year}-{SEASON[1]}", MAX_CLOUD)
    print(year, "scenes used:", col.size().getInfo())
    return col.median().clip(aoi)

comp = {y: composite(y) for y in (YEAR_OLD, YEAR_NEW)}
""")

md("""
## 3. Remote-sensing indices
* **NDVI = (NIR - Red) / (NIR + Red)**: high for green vegetation / crops
* **NDBI = (SWIR1 - NIR) / (SWIR1 + NIR)**: high for built-up (and bare) surfaces
* MNDWI (water) and BSI (bare soil) are added as extra features
* 7x7 neighbourhood mean / std of NDVI and NDBI = spatial context (tree-lined housing vs. uniform field)
* **Annual 90th-percentile NDVI**: a field is green in *some* season even if it is ploughed in Feb-Mar; a roof or road never is
""")
code("""
def add_features(img, year):
    ndvi = img.normalizedDifference(["B8", "B4"]).rename("NDVI")
    ndbi = img.normalizedDifference(["B11", "B8"]).rename("NDBI")
    mndwi = img.normalizedDifference(["B3", "B11"]).rename("MNDWI")
    bsi = img.expression("((S+R)-(N+B))/((S+R)+(N+B))",
                         {"S": img.select("B11"), "R": img.select("B4"),
                          "N": img.select("B8"), "B": img.select("B2")}).rename("BSI")
    k = ee.Kernel.square(3)  # 7x7 pixels
    ctx = ee.Image.cat([
        ndvi.reduceNeighborhood(ee.Reducer.mean(), k).rename("NDVI_mean7"),
        ndvi.reduceNeighborhood(ee.Reducer.stdDev(), k).rename("NDVI_sd7"),
        ndbi.reduceNeighborhood(ee.Reducer.mean(), k).rename("NDBI_mean7"),
        ndbi.reduceNeighborhood(ee.Reducer.stdDev(), k).rename("NDBI_sd7")])
    annual = (s2_collection(f"{year}-01-01", f"{year}-12-31", 40)
              .map(lambda i: i.normalizedDifference(["B8", "B4"]).rename("NDVI")))
    ann = ee.Image.cat([annual.reduce(ee.Reducer.percentile([90])).rename("NDVI_ann_p90"),
                        annual.median().rename("NDVI_ann_median")])
    return img.addBands([ndvi, ndbi, mndwi, bsi, ctx, ann]).clip(aoi)

feat = {y: add_features(comp[y], y) for y in (YEAR_OLD, YEAR_NEW)}
FEATURES = BANDS + ["NDVI", "NDBI", "MNDWI", "BSI", "NDVI_mean7", "NDVI_sd7",
                    "NDBI_mean7", "NDBI_sd7", "NDVI_ann_p90", "NDVI_ann_median"]
""")

md("## 4. RGB, NDVI and NDBI maps (interactive, 6 maps)")
code("""
rgb_vis = {"bands": ["B4", "B3", "B2"], "min": 0.02, "max": 0.28, "gamma": 1.1}
ndvi_vis = {"min": -0.1, "max": 0.8, "palette": ["8C5A2B", "C9A66B", "F2EBC9", "9BCB72", "3E8E3A", "0F4D1F"]}
ndbi_vis = {"min": -0.45, "max": 0.2, "palette": ["F4F1FA", "CBBFE3", "9A86C9", "6A4FA8", "3D2479"]}

m = geemap.Map(center=[31.39, 74.25], zoom=12)
for y in (YEAR_OLD, YEAR_NEW):
    m.addLayer(feat[y], rgb_vis, f"RGB {y}", y == YEAR_NEW)
    m.addLayer(feat[y].select("NDVI"), ndvi_vis, f"NDVI {y}", False)
    m.addLayer(feat[y].select("NDBI"), ndbi_vis, f"NDBI {y}", False)
m.addLayer(ee.Image().paint(aoi, 0, 3), {"palette": "FFD400"}, "AOI")
m
""")
code("""
# Before/after swipe view
left = geemap.ee_tile_layer(feat[YEAR_OLD], rgb_vis, f"RGB {YEAR_OLD}")
right = geemap.ee_tile_layer(feat[YEAR_NEW], rgb_vis, f"RGB {YEAR_NEW}")
s = geemap.Map(center=[31.39, 74.25], zoom=13)
s.split_map(left, right)
s
""")

md("""
## 5. Training samples (>= 50 per class; here 400 per class per year)
Candidate pixels come from **ESA WorldCover 2021** and must also agree with the spectral
evidence of the year (e.g. a vegetation sample must actually be green). This removes pixels that
changed between 2019, 2021 and 2025. `stratifiedSample` spreads samples over the whole AOI.

| Class | Rule for a training pixel |
|---|---|
| 0 Vegetation / Agriculture | WorldCover tree/shrub/grass/crop AND (NDVI >= 0.40 OR cropland with annual p90 NDVI >= 0.55) |
| 1 Built-up / Urban | WorldCover built-up AND NDVI < 0.25 AND annual p90 NDVI < 0.40 AND NDBI > -0.15 AND MNDWI < 0 |
| 2 Other | (WorldCover bare/water/wetland/grass AND NDVI < 0.22 AND annual p90 < 0.32) OR MNDWI > 0.15 |
""")
code("""
wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map").clip(aoi)

def label_image(f):
    ndvi, ndbi, mndwi, p90 = f.select("NDVI"), f.select("NDBI"), f.select("MNDWI"), f.select("NDVI_ann_p90")
    veg = wc.remap([10, 20, 30, 40], [1, 1, 1, 1], 0).And(ndvi.gte(0.40).Or(wc.eq(40).And(p90.gte(0.55))))
    built = wc.eq(50).And(ndvi.lt(0.25)).And(p90.lt(0.40)).And(ndbi.gt(-0.15)).And(mndwi.lt(0))
    other = (wc.remap([30, 60, 80, 90], [1, 1, 1, 1], 0).And(ndvi.lt(0.22)).And(p90.lt(0.32))).Or(mndwi.gt(0.15))
    homo = wc.reduceNeighborhood(ee.Reducer.countDistinct(), ee.Kernel.square(1)).eq(1)
    lab = ee.Image(255).where(other, 2).where(built.And(homo), 1).where(veg.And(homo), 0)
    return lab.updateMask(lab.neq(255)).rename("label").toInt()

def samples(y, seed):
    lab = label_image(feat[y])
    return feat[y].select(FEATURES).addBands(lab).stratifiedSample(
        numPoints=400, classBand="label", region=aoi, scale=SCALE, seed=seed, geometries=True)

training = samples(YEAR_OLD, 1).merge(samples(YEAR_NEW, 2))
print("training samples per class:", training.aggregate_histogram("label").getInfo())
""")

md("## 6. Classification - Random Forest (Option B) and rule-based baseline (Option A)")
code("""
split = training.randomColumn("rnd", 7)
train, test = split.filter(ee.Filter.lt("rnd", 0.8)), split.filter(ee.Filter.gte("rnd", 0.8))
rf = ee.Classifier.smileRandomForest(numberOfTrees=300, minLeafPopulation=2).train(train, "label", FEATURES)
cm = test.classify(rf).errorMatrix("label", "classification")
print("Hold-out accuracy:", cm.accuracy().getInfo())
print("Confusion matrix:", cm.getInfo())
rf = ee.Classifier.smileRandomForest(numberOfTrees=300, minLeafPopulation=2).train(training, "label", FEATURES)

def classify(y):
    raw = feat[y].select(FEATURES).classify(rf)
    return raw.focalMode(1.5, "square", "pixels").rename("class").clip(aoi)  # 3x3 majority filter

def classify_rules(y):
    f = feat[y]
    return (ee.Image(2).where(f.select("NDBI").gte(-0.02).And(f.select("NDVI").lt(0.35)), 1)
            .where(f.select("NDVI").gte(0.35), 0).where(f.select("MNDWI").gte(0.10), 2)
            .rename("class").clip(aoi))

lc = {y: classify(y) for y in (YEAR_OLD, YEAR_NEW)}
lc_rule = {y: classify_rules(y) for y in (YEAR_OLD, YEAR_NEW)}
""")

md("""
## 7. Change detection
**Agricultural-to-Urban conversion** = Vegetation/Agriculture in 2019 **and** Built-up in 2025
**and** the annual 90th-percentile NDVI dropped by at least 0.10 (spectral confirmation that
removes label flips caused by mixed pixels). Patches smaller than 5 pixels (0.05 ha) are removed.
""")
code("""
d_p90 = feat[YEAR_NEW].select("NDVI_ann_p90").subtract(feat[YEAR_OLD].select("NDVI_ann_p90"))
conv = lc[YEAR_OLD].eq(0).And(lc[YEAR_NEW].eq(1)).And(d_p90.lte(-0.10))
conv = conv.updateMask(conv.connectedPixelCount(8, True).gte(5)).unmask(0).rename("conversion").clip(aoi)
other_to_built = lc[YEAR_OLD].eq(2).And(lc[YEAR_NEW].eq(1)).rename("other_to_built")
""")

md("## 8. Area statistics")
code("""
px = ee.Image.pixelArea().divide(1e6)  # km2

def area(mask):
    return ee.Number(px.updateMask(mask).reduceRegion(ee.Reducer.sum(), aoi, SCALE, maxPixels=1e10)
                     .get("area"))

total = aoi.area(1).divide(1e6)
rows = {
    "Total AOI area (km2)": total,
    f"Vegetation / Agriculture area {YEAR_OLD} (km2)": area(lc[YEAR_OLD].eq(0)),
    f"Vegetation / Agriculture area {YEAR_NEW} (km2)": area(lc[YEAR_NEW].eq(0)),
    f"Built-up area {YEAR_OLD} (km2)": area(lc[YEAR_OLD].eq(1)),
    f"Built-up area {YEAR_NEW} (km2)": area(lc[YEAR_NEW].eq(1)),
    "Agriculture-to-Urban conversion (km2)": area(conv),
    "Other(bare)-to-Built-up (km2)": area(other_to_built),
}
stats = pd.DataFrame({"Metric": list(rows), "Value": [ee.Number(v).getInfo() for v in rows.values()]})
conv_km2 = stats.Value.iloc[5]
stats.loc[len(stats)] = ["Percentage of AOI converted (%)", 100 * conv_km2 / stats.Value.iloc[0]]
stats.round(3)
""")

md("## 9. Interactive map with toggleable layers (old/new RGB, classification, change)")
code("""
class_vis = {"min": 0, "max": 2, "palette": ["2E8B3D", "8C8C8C", "D9B44A"]}
M = geemap.Map(center=[31.39, 74.25], zoom=12)
M.add_basemap("SATELLITE")
M.addLayer(feat[YEAR_OLD], rgb_vis, f"RGB {YEAR_OLD}", False)
M.addLayer(feat[YEAR_NEW], rgb_vis, f"RGB {YEAR_NEW}", True)
M.addLayer(lc[YEAR_OLD], class_vis, f"Land cover {YEAR_OLD}", False)
M.addLayer(lc[YEAR_NEW], class_vis, f"Land cover {YEAR_NEW}", False)
M.addLayer(conv.selfMask(), {"palette": ["FF1A1A"]}, "Agriculture -> Urban (possible conversion)")
M.add_legend(title="Land cover", legend_dict={"Vegetation / Agriculture": "2E8B3D",
             "Built-up / Urban": "8C8C8C", "Other": "D9B44A", "Possible conversion": "FF1A1A"})
M.addLayer(ee.Image().paint(aoi, 0, 3), {"palette": "FFD400"}, "AOI")
M
""")

md("""
## 10. Validation with manually checked points
Upload `validation/validation_points.csv` and `validation/manual_labels.csv` from the repository
(150 blind-interpreted points; see `validation/chips/`). This cell checks the GEE classification
against the same manual labels.
""")
code("""
from google.colab import files  # comment out when not on Colab
# files.upload()   # upload validation_points.csv and manual_labels.csv
pts = pd.read_csv("validation_points.csv").merge(pd.read_csv("manual_labels.csv"), on="point_id")
name2id = {"Vegetation": 0, "Built-up": 1, "Other": 2}
for y, setname in ((YEAR_OLD, f"class_{YEAR_OLD}"), (YEAR_NEW, f"class_{YEAR_NEW}")):
    p = pts[pts.set == setname]
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.lon, r.lat]), {"actual": name2id[r.actual_class]})
                               for r in p.itertuples()])
    s = lc[y].sampleRegions(fc, scale=SCALE)
    em = s.errorMatrix("actual", "class")
    print(y, "validation accuracy:", round(em.accuracy().getInfo(), 3), "| n =", len(p))
""")

md("## 11. Export results to Google Drive (GeoTIFF + CSV)")
code("""
for y in (YEAR_OLD, YEAR_NEW):
    ee.batch.Export.image.toDrive(lc[y].toByte(), f"landcover_{y}", folder="PunjabGeoGuardian",
                                  region=aoi, scale=SCALE, crs="EPSG:32643").start()
ee.batch.Export.image.toDrive(conv.toByte(), "agri_to_urban", folder="PunjabGeoGuardian",
                              region=aoi, scale=SCALE, crs="EPSG:32643").start()
stats.to_csv("area_statistics_gee.csv", index=False)
print("Export tasks started - see https://code.earthengine.google.com/tasks")
""")

md("""
## Notes and limitations
* Learning prototype: results are **estimated / possible** conversions, not official records,
  and say nothing about the legality of any specific development.
* 10 m pixels mix roofs, trees and soil; small buildings and narrow roads are under-detected.
* Bare land prepared for construction before Feb 2019 shows up as *Other -> Built-up*, not
  *Agriculture -> Built-up*: the strict agriculture-to-urban figure is a lower bound for farmland loss.
""")

nb["cells"] = cells
nb["metadata"] = {"colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"},
                  "language_info": {"name": "python"}}
out = ROOT / "notebooks" / "01_GEE_Colab_PunjabGeoGuardian.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
