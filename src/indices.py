"""
Remote-sensing indices.

NDVI  = (NIR - Red)   / (NIR + Red)      -> vegetation vigour (high = green plants)
NDBI  = (SWIR1 - NIR) / (SWIR1 + NIR)    -> built-up surfaces (high = concrete/roofs/soil)
MNDWI = (Green - SWIR1)/(Green + SWIR1)  -> open water (high = water)
BSI   = ((SWIR1+Red)-(NIR+Blue)) / ((SWIR1+Red)+(NIR+Blue)) -> bare soil

Sentinel-2 bands: Blue=B02, Green=B03, Red=B04, NIR=B08, SWIR1=B11, SWIR2=B12
"""
import numpy as np


def _nd(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return ((a - b) / (a + b)).astype("float32")


def ndvi(c):
    return _nd(c["B08"], c["B04"])


def ndbi(c):
    return _nd(c["B11"], c["B08"])


def mndwi(c):
    return _nd(c["B03"], c["B11"])


def bsi(c):
    return _nd(c["B11"] + c["B04"], c["B08"] + c["B02"])


def add_indices(c: dict, context_size: int = 7) -> dict:
    """Add spectral indices plus neighbourhood-context features.

    Context features (mean and standard deviation of NDVI/NDBI in a 7 x 7 = 70 m
    window) let the classifier tell a uniform crop field (high mean, low spread)
    from a tree-lined housing block (medium mean, high spread) - the main source
    of confusion between 'Vegetation' and 'Built-up' at 10 m resolution."""
    from scipy import ndimage

    c = dict(c)
    c["NDVI"], c["NDBI"], c["MNDWI"], c["BSI"] = ndvi(c), ndbi(c), mndwi(c), bsi(c)
    for k in ("NDVI", "NDBI"):
        a = np.nan_to_num(c[k], nan=0.0)
        m = ndimage.uniform_filter(a, context_size, mode="nearest")
        m2 = ndimage.uniform_filter(a * a, context_size, mode="nearest")
        c[f"{k}_mean7"] = m.astype("float32")
        c[f"{k}_sd7"] = np.sqrt(np.clip(m2 - m * m, 0, None)).astype("float32")
    return c


def harmonize_to_reference(c_ref: dict, c_tgt: dict, wc: np.ndarray, bands) -> tuple[dict, list]:
    """Relative radiometric normalisation using pseudo-invariant features (PIFs).

    Built-up and bare pixels (ESA WorldCover 50/60) whose NDVI and NDBI barely
    changed between the two composites are assumed to be the same surface in both
    years. For every band a linear fit  ref = gain * tgt + offset  on those pixels
    (reduced-major-axis) removes sensor/atmospheric-correction differences between the two dates, so
    that a class threshold means the same thing in both years."""
    d_ndvi = np.abs(ndvi(c_tgt) - ndvi(c_ref))
    d_ndbi = np.abs(ndbi(c_tgt) - ndbi(c_ref))
    pif = np.isin(wc, [50, 60]) & (d_ndvi < 0.03) & (d_ndbi < 0.03)
    out, coefs = dict(c_tgt), []
    for b in bands:
        x, y = c_tgt[b][pif], c_ref[b][pif]
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        if len(x) < 500:  # too few stable pixels (e.g. small rural AOI): leave band as is
            coefs.append(dict(band=b, gain=1.0, offset=0.0, n_pif_pixels=int(len(x)), r=np.nan))
            continue
        # Reduced-major-axis regression: both axes are noisy, so ordinary least
        # squares would bias the gain towards 0 (regression dilution).
        gain = float(np.std(y) / np.std(x))
        off = float(np.mean(y) - gain * np.mean(x))
        out[b] = (gain * c_tgt[b] + off).astype("float32")
        coefs.append(dict(band=b, gain=round(float(gain), 4), offset=round(float(off), 5),
                          n_pif_pixels=int(ok.sum()),
                          r=round(float(np.corrcoef(x, y)[0, 1]), 3)))
    return out, coefs


def harmonize_annual(c_ref: dict, c_tgt: dict, wc: np.ndarray,
                     keys=("NDVI_ann_p90", "NDVI_ann_median")) -> list:
    """Normalise the full-year NDVI features of the new year to the old year.

    A wetter year or extra satellite passes (Sentinel-2C joined in 2025) raise the
    'greenest NDVI of the year' everywhere, including over unchanged urban trees
    and lawns. Without correction those tree-lined neighbourhoods flip from
    Built-up to Vegetation. Pseudo-invariant pixels = built, bare, tree and grass
    pixels (WorldCover) whose Feb-Mar NDVI barely changed; RMA fit per feature."""
    pif = np.isin(wc, [10, 30, 50, 60]) & (np.abs(c_tgt["NDVI"] - c_ref["NDVI"]) < 0.05)
    coefs = []
    for k in keys:
        x, y = c_tgt[k][pif], c_ref[k][pif]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 500:
            continue
        gain = float(np.std(y[ok]) / np.std(x[ok]))
        off = float(np.mean(y[ok]) - gain * np.mean(x[ok]))
        c_tgt[k] = (gain * c_tgt[k] + off).astype("float32")
        coefs.append(dict(band=k, gain=round(gain, 4), offset=round(off, 5),
                          n_pif_pixels=int(ok.sum()),
                          r=round(float(np.corrcoef(x[ok], y[ok])[0, 1]), 3)))
    return coefs


def index_summary(c: dict, year: int) -> list[dict]:
    rows = []
    for k in ("NDVI", "NDBI", "MNDWI", "BSI"):
        v = c[k][np.isfinite(c[k])]
        rows.append(dict(year=year, index=k, mean=float(v.mean()), median=float(np.median(v)),
                         p10=float(np.percentile(v, 10)), p90=float(np.percentile(v, 90))))
    return rows
