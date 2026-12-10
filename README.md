# Punjab GeoGuardian

**AI-based monitoring of urban expansion and farmland loss using Sentinel-2.**
AIRI Team PITB AI Internship, Task 3.

The project compares Sentinel-2 satellite imagery from 2019 and 2025 and maps land as Vegetation/Agriculture, Built-up or Other. It then estimates where farmland has *possibly* turned into built-up land. The case study is the Raiwind Road corridor on the south-west edge of Lahore (about 240 km²). The dashboard can run the same analysis for any area in Pakistan.

> Learning prototype. All areas are estimates and all mapped changes are *possible* conversions. They are not official land records and say nothing about the legality of any development.

## Key results (case study)

| | 2019 | 2025 |
|---|---|---|
| Vegetation / agriculture | 115.8 km² | 116.6 km² |
| Built-up | 79.1 km² | 85.9 km² (+8.6%) |
| Other (bare, water) | 44.7 km² | 37.1 km² |

- Estimated direct farmland-to-urban conversion: **6.11 km²** (2.5% of the area, 5.3% of the 2019 farmland).
- Bare land that became built-up: 13.3 km². Farmland that became bare all year (possible site preparation): 12.1 km².
- Manual validation on 160 blind points: 2019 map 60%, 2025 map 67%, change points 78% (conversion precision 0.60, recall 0.92).

## Project structure

```
src/                  pipeline code (data download, indices, classification, change, maps, report)
app/streamlit_app.py  dashboard: analyse any area in Pakistan
run_pipeline.py       run the full analysis for the case-study area (or --bbox for another one)
run_validation.py     prepare validation sheets / score manual labels
make_outputs.py       interactive map + PDF report
notebooks/            Google Earth Engine / Colab version of the workflow
outputs/maps/         16 static maps and charts (PNG)
outputs/stats/        area statistics, transition matrix, hotspots, model report (CSV/JSON)
outputs/geojson/      change polygons and AOI boundary
outputs/interactive/  geoguardian_map.html (open in any browser)
validation/           160 points, image sheets, manual labels, validation table, error analysis
reports/              Punjab_GeoGuardian_Final_Report.pdf
docs/                 LinkedIn / portfolio text
```

## How to run

Requires Python 3.10+ and an internet connection (imagery streams from Microsoft Planetary Computer; no account needed).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on Linux/Mac)
pip install -r requirements.txt

# 1. Dashboard (easiest): pick a city, draw a box or upload GeoJSON, press Run
streamlit run app/streamlit_app.py

# 2. Full case-study pipeline (about 4 minutes on a fast connection)
python run_pipeline.py
python run_pipeline.py --bbox 73.0 33.6 73.1 33.7 --name "Islamabad test" --mode quick

# 3. Validation
python run_validation.py prepare   # writes points + blind image sheets
#   fill validation/manual_labels.csv by looking at validation/chips/*.png
python run_validation.py score

# 4. Interactive map + PDF report
python make_outputs.py --author "Your Name" --no-screens
```

## Method in short

1. Sentinel-2 L2A, Feb-Mar of each year, scene cloud < 20%, SCL cloud/shadow mask, median composite on a 10 m UTM grid.
2. NDVI, NDBI, MNDWI, BSI, plus neighbourhood features and a full-year NDVI profile. 2025 is normalised to 2019 on stable pixels.
3. Random Forest (main model), compared against XGBoost and a rule-based NDVI/NDBI baseline. Training samples come from filtered ESA WorldCover 2021 pixels.
4. Change: Vegetation in 2019, Built-up in 2025, *and* a drop of at least 0.10 in the yearly peak NDVI. Patches under 5 pixels are removed.
5. Area statistics, transition matrix, 1 km hotspots, GeoJSON export, interactive map, PDF report.

## Data sources

- Copernicus Sentinel-2 L2A (ESA) via Microsoft Planetary Computer: contains modified Copernicus Sentinel data 2019, 2025.
- ESA WorldCover 10 m 2021 v200: used only to select training candidates.
- Esri World Imagery Wayback: visual reference for validation only.
