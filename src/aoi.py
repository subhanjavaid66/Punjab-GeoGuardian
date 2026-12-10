"""
Area-of-Interest definition used by the analysis engine.

An AOI is a WGS84 rectangle (optionally with a polygon boundary inside it), two
years, a season and a cloud filter. The UTM zone is chosen automatically from the
AOI centre, so any area in Pakistan (UTM zones 41N-43N) works.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import config as C

# Approximate bounding box of Pakistan (used only for a friendly input check)
PAKISTAN_BBOX = (60.8, 23.6, 77.9, 37.1)
MAX_AREA_KM2_QUICK = 150
MAX_AREA_KM2_THOROUGH = 300

# City centres (lat, lon) for the dashboard picker
CITY_PRESETS = {
    "Lahore - Raiwind Road": (31.39, 74.25),
    "Lahore - city centre": (31.5204, 74.3587),
    "Lahore - Bedian / DHA east": (31.46, 74.46),
    "Karachi": (24.8607, 67.0011),
    "Karachi - Malir / Super Highway": (24.95, 67.25),
    "Islamabad": (33.6844, 73.0479),
    "Rawalpindi": (33.5651, 73.0169),
    "Faisalabad": (31.4504, 73.1350),
    "Multan": (30.1575, 71.5249),
    "Gujranwala": (32.1877, 74.1945),
    "Sialkot": (32.4945, 74.5229),
    "Sheikhupura": (31.7167, 73.9850),
    "Kasur": (31.1187, 74.4507),
    "Sahiwal": (30.6682, 73.1114),
    "Sargodha": (32.0836, 72.6711),
    "Bahawalpur": (29.3544, 71.6911),
    "Peshawar": (34.0151, 71.5249),
    "Mardan": (34.2010, 72.0450),
    "Abbottabad": (34.1688, 73.2215),
    "Quetta": (30.1798, 66.9750),
    "Hyderabad": (25.3960, 68.3578),
    "Sukkur": (27.7052, 68.8574),
    "Gwadar": (25.1264, 62.3225),
}


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:60] or "aoi"


@dataclass
class AOI:
    name: str
    bbox: tuple  # (lon_min, lat_min, lon_max, lat_max), WGS84
    year_old: int = C.YEAR_OLD
    year_new: int = C.YEAR_NEW
    season_start: str = C.SEASON_START
    season_end: str = C.SEASON_END
    max_cloud: int = C.MAX_CLOUD
    polygon: dict | None = None  # optional GeoJSON geometry (WGS84) inside bbox
    is_default: bool = False
    description: str = ""
    slug: str = field(default="")

    def __post_init__(self):
        self.bbox = tuple(round(float(v), 5) for v in self.bbox)
        if not self.slug:
            self.slug = (f"{slugify(self.name)}_{self.year_old}-{self.year_new}_"
                         f"{self.season_start.replace('-', '')}-{self.season_end.replace('-', '')}_"
                         f"{abs(hash(self.bbox)) % 10**6:06d}")

    # ---------------------------------------------------------------- geometry
    @property
    def center(self):
        lon0, lat0, lon1, lat1 = self.bbox
        return (lat0 + lat1) / 2, (lon0 + lon1) / 2

    @property
    def crs(self) -> str:
        lat, lon = self.center
        zone = int((lon + 180) // 6) + 1
        return f"EPSG:{32600 + zone if lat >= 0 else 32700 + zone}"

    @property
    def approx_area_km2(self) -> float:
        lon0, lat0, lon1, lat1 = self.bbox
        lat = math.radians((lat0 + lat1) / 2)
        return abs(lon1 - lon0) * 111.32 * math.cos(lat) * abs(lat1 - lat0) * 110.57

    @property
    def season_label(self) -> str:
        return f"{self.season_start} to {self.season_end}"

    @property
    def short(self) -> str:
        return self.name if len(self.name) <= 40 else self.name[:37] + "..."

    # ---------------------------------------------------------------- folders
    @property
    def data_dir(self) -> Path:
        return C.DATA_DIR if self.is_default else C.DATA_DIR / "custom" / self.slug

    @property
    def out_dir(self) -> Path:
        return C.OUT_DIR if self.is_default else C.OUT_DIR / "custom" / self.slug

    @property
    def map_dir(self) -> Path:
        return self.out_dir / "maps"

    @property
    def stats_dir(self) -> Path:
        return self.out_dir / "stats"

    @property
    def geojson_dir(self) -> Path:
        return self.out_dir / "geojson"

    @property
    def web_dir(self) -> Path:
        return self.out_dir / "interactive"

    def ensure_dirs(self):
        for d in (self.data_dir, self.map_dir, self.stats_dir, self.geojson_dir, self.web_dir):
            d.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- io
    def to_json(self) -> dict:
        d = asdict(self)
        d["bbox"] = list(self.bbox)
        return d

    def save(self):
        self.ensure_dirs()
        (self.out_dir / "aoi.json").write_text(json.dumps(self.to_json(), indent=2))

    @classmethod
    def load(cls, out_dir: Path) -> "AOI":
        return cls(**json.loads((Path(out_dir) / "aoi.json").read_text()))

    @classmethod
    def default(cls) -> "AOI":
        return cls(name=C.AOI_NAME, bbox=C.AOI_BBOX, is_default=True,
                   description=C.AOI_DESCRIPTION, slug="default")

    # ---------------------------------------------------------------- checks
    def problems(self, mode: str = "quick") -> list[str]:
        out = []
        lon0, lat0, lon1, lat1 = self.bbox
        if not (lon1 > lon0 and lat1 > lat0):
            out.append("The area has zero size: the east/north edge must be larger than the west/south edge.")
        plon0, plat0, plon1, plat1 = PAKISTAN_BBOX
        lat, lon = self.center
        if not (plon0 <= lon <= plon1 and plat0 <= lat <= plat1):
            out.append("The area is outside Pakistan (approximate check on the area centre).")
        lim = MAX_AREA_KM2_QUICK if mode == "quick" else MAX_AREA_KM2_THOROUGH
        if self.approx_area_km2 > lim:
            out.append(f"The area is {self.approx_area_km2:.0f} km²; the limit in {mode} mode is "
                       f"{lim} km². Choose a smaller area.")
        if self.approx_area_km2 < 1:
            out.append("The area is smaller than 1 km²; choose a larger area.")
        if self.year_new <= self.year_old:
            out.append("The recent year must be after the old year.")
        if self.year_old < 2018:
            out.append("Sentinel-2 surface-reflectance data is complete from 2018 onwards.")
        return out


def bbox_around(lat: float, lon: float, width_km: float, height_km: float | None = None):
    height_km = height_km or width_km
    dlat = height_km / 2 / 110.57
    dlon = width_km / 2 / (111.32 * math.cos(math.radians(lat)))
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def bbox_of_geometry(geom: dict):
    xs, ys = [], []

    def walk(c):
        if isinstance(c[0], (int, float)):
            xs.append(c[0]); ys.append(c[1])
        else:
            for cc in c:
                walk(cc)
    walk(geom["coordinates"])
    return (min(xs), min(ys), max(xs), max(ys))


def geometry_from_geojson(obj: dict) -> dict:
    """Accept a FeatureCollection, Feature or bare geometry; return one (Multi)Polygon."""
    if obj.get("type") == "FeatureCollection":
        polys = [f["geometry"] for f in obj["features"]
                 if f.get("geometry", {}).get("type") in ("Polygon", "MultiPolygon")]
        if not polys:
            raise ValueError("No polygon found in the file.")
        if len(polys) == 1:
            return polys[0]
        coords = []
        for g in polys:
            coords += [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        return {"type": "MultiPolygon", "coordinates": coords}
    if obj.get("type") == "Feature":
        return geometry_from_geojson(obj["geometry"])
    if obj.get("type") in ("Polygon", "MultiPolygon"):
        return obj
    raise ValueError("Upload a GeoJSON polygon (Polygon / MultiPolygon).")
