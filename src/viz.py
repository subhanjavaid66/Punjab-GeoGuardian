"""
Static map and chart production (matplotlib).

Colour conventions follow the task brief:
  Vegetation = green, Built-up = grey, Other = ochre/yellow, Changed area = bright red.
NDVI uses a single-hue-direction brown->green scale, NDBI a light->dark purple scale,
so magnitude reads as lightness rather than as a rainbow.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

from . import config as C

INK = "#1F2328"
MUTED = "#5B6370"
GRID = "#D0D4DA"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.titleweight": "bold", "axes.titlesize": 12,
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
})

NDVI_CMAP = LinearSegmentedColormap.from_list(
    "ndvi", ["#8C5A2B", "#C9A66B", "#F2EBC9", "#9BCB72", "#3E8E3A", "#0F4D1F"])
NDBI_CMAP = LinearSegmentedColormap.from_list(
    "ndbi", ["#F4F1FA", "#CBBFE3", "#9A86C9", "#6A4FA8", "#3D2479"])
CLASS_CMAP = ListedColormap([C.CLASS_COLORS[0], C.CLASS_COLORS[1], C.CLASS_COLORS[2]])

# Where maps go and how they are labelled; set per AOI by set_context()
CTX = dict(map_dir=C.MAP_DIR, short=C.AOI_SHORT, bbox=C.AOI_BBOX, y0=C.YEAR_OLD,
           season=f"Data: Copernicus Sentinel-2 L2A (ESA), median composite {C.SEASON_START}..{C.SEASON_END}")


def set_context(aoi):
    aoi.ensure_dirs()
    CTX.update(map_dir=aoi.map_dir, short=aoi.short, bbox=aoi.bbox, y0=aoi.year_old,
               season=f"Data: Copernicus Sentinel-2 L2A (ESA), median composite "
                      f"{aoi.season_start}..{aoi.season_end}")


def rgb_image(c: dict, lo=0.02, hi=0.28, gamma=0.9) -> np.ndarray:
    """True colour (B04, B03, B02) with a fixed stretch shared by both years so
    the two images are directly comparable."""
    rgb = np.dstack([c["B04"], c["B03"], c["B02"]])
    rgb = np.clip((rgb - lo) / (hi - lo), 0, 1) ** gamma
    rgb[~np.isfinite(rgb)] = 1.0
    return rgb


def _extent_km(grid):
    return [0, grid.width * C.PIXEL_SIZE / 1000, 0, grid.height * C.PIXEL_SIZE / 1000]


def _frame(ax, grid, title):
    ax.set_title(title, loc="left", pad=8)
    ax.set_xlabel("km (east)")
    ax.set_ylabel("km (north)")
    ax.tick_params(length=2)
    for s in ax.spines.values():
        s.set_color(GRID)
    _north_arrow(ax)


def _north_arrow(ax):
    ax.annotate("N", xy=(0.95, 0.95), xytext=(0.95, 0.86), xycoords="axes fraction",
                ha="center", va="center", fontsize=10, fontweight="bold", color=INK,
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2),
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))


def _source(fig, extra=""):
    fig.text(0.01, -0.01, f"{CTX['season']}. Punjab GeoGuardian prototype. {extra}",
             fontsize=7, color=MUTED, ha="left", va="top")


def save(fig, name):
    path = CTX["map_dir"] / name
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
def map_rgb(c, grid, year):
    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    ax.imshow(rgb_image(c), extent=_extent_km(grid), interpolation="nearest")
    _frame(ax, grid, f"True-colour composite {year} (B4-B3-B2)")
    _source(fig)
    return save(fig, f"01_rgb_{year}.png" if year == CTX["y0"] else f"02_rgb_{year}.png")


def map_index(arr, grid, year, kind):
    fig, ax = plt.subplots(figsize=(7.6, 7.2))
    if kind == "NDVI":
        im = ax.imshow(arr, cmap=NDVI_CMAP, vmin=-0.1, vmax=0.8, extent=_extent_km(grid),
                       interpolation="nearest")
        label = "NDVI  (high = green vegetation)"
        num = "03" if year == CTX["y0"] else "04"
    else:
        im = ax.imshow(arr, cmap=NDBI_CMAP, vmin=-0.45, vmax=0.2, extent=_extent_km(grid),
                       interpolation="nearest")
        label = "NDBI  (high = built-up / bare surfaces)"
        num = "05" if year == CTX["y0"] else "06"
    _frame(ax, grid, f"{kind} {year}")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label(label, color=MUTED)
    cb.outline.set_visible(False)
    _source(fig)
    return save(fig, f"{num}_{kind.lower()}_{year}.png")


def class_legend(ax, loc="lower left", extra=None):
    handles = [mpatches.Patch(color=C.CLASS_COLORS[k], label=C.CLASSES[k]) for k in range(3)]
    if extra:
        handles += extra
    leg = ax.legend(handles=handles, loc=loc, frameon=True, fontsize=8.5, framealpha=0.92,
                    edgecolor=GRID)
    return leg


def map_class(cls, grid, year, method="Random Forest"):
    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    arr = np.ma.masked_equal(cls, 255)
    ax.imshow(arr, cmap=CLASS_CMAP, vmin=-0.5, vmax=2.5, extent=_extent_km(grid),
              interpolation="nearest")
    _frame(ax, grid, f"Land-cover classification {year} ({method})")
    class_legend(ax)
    _source(fig)
    num = "07" if year == CTX["y0"] else "08"
    return save(fig, f"{num}_landcover_{year}.png")


def map_change(c_new, conv, grid, y0, y1, area_km2):
    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    base = rgb_image(c_new).mean(axis=2)
    ax.imshow(base, cmap="gray", vmin=0, vmax=1.3, extent=_extent_km(grid),
              interpolation="nearest")
    ov = np.zeros(conv.shape + (4,))
    ov[conv] = matplotlib.colors.to_rgba(C.CHANGE_COLOR)
    ax.imshow(ov, extent=_extent_km(grid), interpolation="nearest")
    _frame(ax, grid, f"Possible agriculture-to-urban conversion {y0} -> {y1}")
    ax.legend(handles=[mpatches.Patch(color=C.CHANGE_COLOR,
                                      label=f"Vegetation {y0} -> Built-up {y1}\n"
                                            f"~{area_km2:.2f} km2 (estimated)")],
              loc="lower left", fontsize=8.5, framealpha=0.92, edgecolor=GRID)
    _source(fig, f"Background: {y1} image in greyscale.")
    return save(fig, "09_change_agri_to_urban.png")


def map_transitions(code, grid, y0, y1):
    colors = {1: C.CHANGE_COLOR, 4: "#8C510A", 2: "#F6A04D", 3: "#2C7FB8"}
    labels = {1: "Vegetation/Agriculture -> Built-up",
              4: "Vegetation/Agriculture -> Other (bare: possible site preparation)",
              2: "Other (bare) -> Built-up",
              3: "Built-up -> Vegetation (greening or error)"}
    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    img = np.ones(code.shape + (3,)) * 0.96
    for k, col in colors.items():
        img[code == k] = matplotlib.colors.to_rgb(col)
    ax.imshow(img, extent=_extent_km(grid), interpolation="nearest")
    _frame(ax, grid, f"Detected transitions {y0} -> {y1}")
    ax.legend(handles=[mpatches.Patch(color=colors[k], label=labels[k]) for k in colors],
              loc="lower left", fontsize=8.5, framealpha=0.92, edgecolor=GRID)
    _source(fig)
    return save(fig, "10_transition_map.png")


def map_hotspots(cells, grid, hot_df, y0, y1):
    fig, ax = plt.subplots(figsize=(7.6, 7.2))
    seq = LinearSegmentedColormap.from_list("hot", ["#FFF5F0", "#FCBBA1", "#FB6A4A",
                                                    "#CB181D", "#67000D"])
    ext = [0, cells.shape[1] * C.HOTSPOT_CELL_M / 1000, 0, cells.shape[0] * C.HOTSPOT_CELL_M / 1000]
    im = ax.imshow(cells * 100, cmap=seq, extent=ext, interpolation="nearest", vmin=0)
    for _, r in hot_df.head(5).iterrows():
        x = (r.cell_col + 0.5) * C.HOTSPOT_CELL_M / 1000
        y = ext[3] - (r.cell_row + 0.5) * C.HOTSPOT_CELL_M / 1000
        ax.text(x, y, f"#{int(r['rank'])}", ha="center", va="center", fontsize=8,
                fontweight="bold", color="white" if r.converted_ha > 25 else INK)
    _frame(ax, grid, f"Conversion hotspots (1 km grid) {y0} -> {y1}")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Converted area per 1 km2 cell (ha)", color=MUTED)
    cb.outline.set_visible(False)
    _source(fig, "Top-5 cells labelled.")
    return save(fig, "11_hotspots_1km.png")


def panel_before_after(c_old, c_new, cls_old, cls_new, conv, grid, y0, y1):
    fig, axes = plt.subplots(2, 3, figsize=(15, 10.2))
    ext = _extent_km(grid)
    axes[0, 0].imshow(rgb_image(c_old), extent=ext); axes[0, 0].set_title(f"RGB {y0}", loc="left")
    axes[0, 1].imshow(rgb_image(c_new), extent=ext); axes[0, 1].set_title(f"RGB {y1}", loc="left")
    d = c_new["NDVI"] - c_old["NDVI"]
    div = LinearSegmentedColormap.from_list("div", ["#B2182B", "#EF8A62", "#E8E8E8",
                                                    "#67A9CF", "#2166AC"])
    im = axes[0, 2].imshow(d, cmap=div, vmin=-0.5, vmax=0.5, extent=ext)
    axes[0, 2].set_title(f"NDVI change ({y1} - {y0})", loc="left")
    cb = fig.colorbar(im, ax=axes[0, 2], fraction=0.04, pad=0.02)
    cb.set_label("negative = vegetation loss", color=MUTED); cb.outline.set_visible(False)
    for a, cl, y in ((axes[1, 0], cls_old, y0), (axes[1, 1], cls_new, y1)):
        a.imshow(np.ma.masked_equal(cl, 255), cmap=CLASS_CMAP, vmin=-0.5, vmax=2.5, extent=ext,
                 interpolation="nearest")
        a.set_title(f"Land cover {y}", loc="left")
    class_legend(axes[1, 1])
    base = rgb_image(c_new).mean(axis=2)
    axes[1, 2].imshow(base, cmap="gray", vmin=0, vmax=1.3, extent=ext)
    ov = np.zeros(conv.shape + (4,)); ov[conv] = matplotlib.colors.to_rgba(C.CHANGE_COLOR)
    axes[1, 2].imshow(ov, extent=ext, interpolation="nearest")
    axes[1, 2].set_title("Agriculture -> Urban (red)", loc="left")
    for a in axes.ravel():
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_color(GRID)
    fig.suptitle(f"Punjab GeoGuardian - {CTX['short']}: {y0} vs {y1}", x=0.01, ha="left",
                 fontsize=15, fontweight="bold")
    fig.tight_layout()
    _source(fig)
    return save(fig, "12_before_after_panel.png")


def map_aoi_location(c_new, grid):
    """AOI boundary 'screenshot' with lat/lon ticks (Week-1 deliverable)."""
    from pyproj import Transformer
    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    ext = _extent_km(grid)
    ax.imshow(rgb_image(c_new), extent=ext)
    lon0, lat0, lon1, lat1 = CTX["bbox"]
    tr = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
    xs, ys = tr.transform([lon0, lon1, lon1, lon0, lon0], [lat0, lat0, lat1, lat1, lat0])
    x0, ytop = grid.transform.c, grid.transform.f
    px = [(x - x0) / 1000 for x in xs]
    py = [ext[3] - (ytop - y) / 1000 for y in ys]
    ax.plot(px, py, color="#FFD400", lw=2.2)
    ax.set_title(f"AOI: {CTX['short']}\nbbox lon {lon0:.3f}-{lon1:.3f} E, lat {lat0:.3f}-{lat1:.3f} N",
                 loc="left", fontsize=11)
    _frame(ax, grid, ax.get_title(loc="left"))
    _source(fig, "Yellow line = AOI boundary (WGS84 rectangle).")
    return save(fig, "00_aoi_boundary.png")


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------
def chart_class_areas(stats_df, y0, y1):
    vals = {}
    for k in range(3):
        name = {0: "Vegetation / Agriculture", 1: "Built-up / Urban", 2: "Other land"}[k]
        vals[C.CLASS_SHORT[k]] = (
            float(stats_df.loc[stats_df.Metric == f"{name} area {y0}", "Value"].iloc[0]),
            float(stats_df.loc[stats_df.Metric == f"{name} area {y1}", "Value"].iloc[0]))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(3)
    w = 0.36
    old = [v[0] for v in vals.values()]
    new = [v[1] for v in vals.values()]
    b0 = ax.bar(x - w / 2 - 0.01, old, w, color="#A6B1BF", label=str(y0))
    b1 = ax.bar(x + w / 2 + 0.01, new, w, color="#2F5D8A", label=str(y1))
    for bars in (b0, b1):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.1f}",
                    ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(x, list(vals.keys()))
    ax.set_ylabel("Area (km2)")
    ax.set_title(f"Land-cover area by class, {y0} vs {y1}", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    return save(fig, "13_chart_class_areas.png")


def chart_index_hist(c_old, c_new, y0, y1):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for a, k, rng in ((axes[0], "NDVI", (-0.2, 0.9)), (axes[1], "NDBI", (-0.6, 0.35))):
        for c, y, col in ((c_old, y0, "#A6B1BF"), (c_new, y1, "#2F5D8A")):
            v = c[k][np.isfinite(c[k])]
            a.hist(v, bins=120, range=rng, histtype="step", lw=2, color=col, label=str(y),
                   density=True)
        a.set_title(f"{k} distribution", loc="left")
        a.set_yticks([])
        a.spines[["top", "right", "left"]].set_visible(False)
        a.legend(frameon=False)
    axes[0].axvline(C.RULE_NDVI_VEG, color=MUTED, ls=":", lw=1)
    axes[0].text(C.RULE_NDVI_VEG + 0.01, axes[0].get_ylim()[1] * 0.9, "rule threshold",
                 fontsize=7.5, color=MUTED)
    axes[1].axvline(C.RULE_NDBI_BUILT, color=MUTED, ls=":", lw=1)
    return save(fig, "14_chart_index_histograms.png")


def chart_feature_importance(imp):
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    imp = imp.sort_values()
    ax.barh(imp.index, imp.values, color="#2F5D8A", height=0.6)
    for i, v in enumerate(imp.values):
        ax.text(v + 0.003, i, f"{v:.2f}", va="center", fontsize=8)
    ax.set_title("Random Forest feature importance", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Mean decrease in impurity")
    return save(fig, "15_chart_feature_importance.png")


def chart_confusion(cm, title, name):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    seq = LinearSegmentedColormap.from_list("b", ["#F3F6FA", "#9DB9D6", "#2F5D8A"])
    ax.imshow(cm, cmap=seq)
    labs = [C.CLASS_SHORT[i] for i in range(3)]
    ax.set_xticks(range(3), labs); ax.set_yticks(range(3), labs)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual (manual check)")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * 0.6 else INK, fontsize=11)
    ax.set_title(title, loc="left", fontsize=10.5)
    return save(fig, name)
