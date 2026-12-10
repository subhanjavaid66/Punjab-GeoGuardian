"""
Punjab GeoGuardian - central configuration.

Every tunable parameter of the pipeline lives here so that the analysis can be
re-run for another Area of Interest (AOI), another pair of years or another
season by editing a single file.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"                       # cached composites (GeoTIFF)
OUT_DIR = ROOT / "outputs"
MAP_DIR = OUT_DIR / "maps"                     # static PNG maps
STATS_DIR = OUT_DIR / "stats"                  # CSV tables
GEOJSON_DIR = OUT_DIR / "geojson"              # vector exports
WEB_DIR = OUT_DIR / "interactive"              # folium HTML map
VAL_DIR = ROOT / "validation"                  # validation + error analysis
CHIP_DIR = VAL_DIR / "chips"                   # image chips used for manual checks
REPORT_DIR = ROOT / "reports"

for _d in (DATA_DIR, MAP_DIR, STATS_DIR, GEOJSON_DIR, WEB_DIR, VAL_DIR, CHIP_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Area of Interest
# --------------------------------------------------------------------------
AOI_NAME = "Lahore Peri-Urban Belt - Raiwind Road Corridor"
AOI_SHORT = "Lahore - Raiwind Road Corridor"
AOI_DESCRIPTION = (
    "A rectangular peri-urban belt on the south-western edge of Lahore, Punjab, "
    "covering the Raiwind Road corridor between Thokar Niaz Baig in the north and "
    "the fields north of Raiwind in the south. It mixes established neighbourhoods, "
    "large planned housing developments that were under construction during "
    "2019-2025, brick kilns, and irrigated wheat/vegetable farmland - exactly the "
    "kind of urban-agricultural frontier where farmland loss is expected."
)
# (lon_min, lat_min, lon_max, lat_max) in WGS84
AOI_BBOX = (74.17, 31.32, 74.33, 31.46)

# All rasters are produced on one fixed 10 m grid in UTM zone 43N.
TARGET_CRS = "EPSG:32643"
PIXEL_SIZE = 10.0  # metres  -> 1 pixel = 100 m2 = 0.0001 km2

# --------------------------------------------------------------------------
# Time windows
# --------------------------------------------------------------------------
# Same season in both years (Rabi crop season: wheat is green in Feb-Mar), which
# keeps the comparison fair and avoids the Nov-Jan smog/fog season in Lahore.
YEAR_OLD = 2019
YEAR_NEW = 2025
SEASON_START = "02-01"
SEASON_END = "03-31"
MAX_CLOUD = 20  # scene-level cloud cover filter (%)
ANNUAL_MAX_CLOUD = 40  # looser filter for the all-year NDVI profile (pixels are SCL-masked)

# --------------------------------------------------------------------------
# Sentinel-2 data source
# --------------------------------------------------------------------------
# The same Sentinel-2 Level-2A surface-reflectance product that Google Earth
# Engine exposes as COPERNICUS/S2_SR_HARMONIZED, served here by the Microsoft
# Planetary Computer STAC API (free, no login needed).
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
S2_COLLECTION = "sentinel-2-l2a"
WORLDCOVER_COLLECTION = "esa-worldcover"

BANDS_10M = ["B02", "B03", "B04", "B08"]       # Blue, Green, Red, NIR
BANDS_20M = ["B11", "B12"]                     # SWIR-1, SWIR-2
BANDS = BANDS_10M + BANDS_20M
BAND_NAMES = {"B02": "Blue", "B03": "Green", "B04": "Red", "B08": "NIR",
              "B11": "SWIR1", "B12": "SWIR2"}

# Scene Classification Layer (SCL) values that are masked out before compositing
# 0 no data, 1 saturated/defective, 3 cloud shadow, 8 cloud medium prob.,
# 9 cloud high prob., 10 thin cirrus, 11 snow/ice
SCL_MASK_VALUES = [0, 1, 3, 8, 9, 10, 11]

# --------------------------------------------------------------------------
# Land classes
# --------------------------------------------------------------------------
CLASSES = {0: "Vegetation / Agriculture", 1: "Built-up / Urban", 2: "Other"}
CLASS_DESCRIPTION = {
    0: "Crops, fields (including fields that are fallow/ploughed in Feb-Mar but green in "
       "another season of the same year), orchards, trees, parks, green patches",
    1: "Buildings, roads, housing societies, commercial and industrial land, paved surfaces",
    2: "Land that stays bare all year (graded/levelled plots, construction sites, sand, "
       "brick-kiln yards), water bodies and unclear mixed land",
}
CLASS_SHORT = {0: "Vegetation", 1: "Built-up", 2: "Other"}
CLASS_COLORS = {0: "#2E8B3D", 1: "#8C8C8C", 2: "#D9B44A"}  # green / grey / ochre
CHANGE_COLOR = "#FF1A1A"  # bright red

# --------------------------------------------------------------------------
# Rule-based classifier thresholds (Option A baseline)
# --------------------------------------------------------------------------
RULE_NDVI_VEG = 0.35     # NDVI >= this            -> Vegetation
RULE_NDBI_BUILT = -0.02  # NDBI >= this (and not veg) -> Built-up
RULE_MNDWI_WATER = 0.10  # MNDWI >= this           -> Other (water)

# --------------------------------------------------------------------------
# Machine-learning classifier (Option B, main method)
# --------------------------------------------------------------------------
FEATURES = ["B02", "B03", "B04", "B08", "B11", "B12", "NDVI", "NDBI", "MNDWI", "BSI",
            "NDVI_mean7", "NDVI_sd7", "NDBI_mean7", "NDBI_sd7",
            "NDVI_ann_p90", "NDVI_ann_median"]
SAMPLES_PER_CLASS_PER_YEAR = 400   # training points per class per year
SAMPLE_BLOCKS = 8                  # AOI split into 8 x 8 blocks for spatial spread
RANDOM_SEED = 42

# --------------------------------------------------------------------------
# Change detection
# --------------------------------------------------------------------------
MAJORITY_FILTER_SIZE = 3   # 3x3 majority filter on classified maps
MIN_CHANGE_PIXELS = 5      # minimum mapping unit for change patches (5 px = 0.05 ha)
# Spectral confirmation: a class transition only counts as conversion if NDVI also
# dropped by at least this much (hybrid post-classification + index differencing).
# This suppresses label flips caused by mixed pixels sitting on a class boundary.
CHANGE_MIN_NDVI_DROP = 0.10   # applied to the annual 90th-percentile NDVI
HARMONIZE = True           # relative radiometric normalisation of new year to old year
HOTSPOT_CELL_M = 1000      # hotspot grid cell size (1 km)

# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------
VAL_POINTS_PER_CLASS = 20          # stratified random points per predicted class & year
VAL_MIN_DIST_TRAIN_M = 50          # validation points kept >= 50 m from training points
VAL_MIN_SPACING_M = 300            # validation points kept >= 300 m apart
CHANGE_VAL_POINTS = 20             # per stratum (converted / not converted)
