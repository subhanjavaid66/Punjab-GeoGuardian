"""
Land-cover classification into 3 classes:
    0 Vegetation / Agriculture, 1 Built-up / Urban, 2 Other (bare, fallow, water, unclear)

Two methods are implemented and compared:
  * Option A - rule-based thresholds on NDVI / NDBI / MNDWI (baseline)
  * Option B - Random Forest (main) and XGBoost (comparison) on 6 bands + 4 indices

Training samples
----------------
Labelling 1,200+ pixels by hand is not realistic in a 2-week task, so samples are
chosen semi-automatically and then checked for consistency:

1. Candidate pixels come from ESA WorldCover 2021 (10 m global land-cover map),
   which is independent from our classifier.
2. Each candidate must ALSO agree with the spectral evidence of the year being
   trained (e.g. a "Vegetation" sample must be green in that year: NDVI >= 0.40).
   This removes pixels that changed between 2019, 2021 and 2025.
3. The AOI is cut into 8 x 8 blocks and samples are drawn evenly from every block,
   so samples are not concentrated in one small location (task requirement).
4. Validation points (validation.py) are drawn separately and kept >= 50 m away
   from every training pixel, so training and validation never overlap.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from . import config as C

# ESA WorldCover codes
WC_VEG = [10, 20, 30, 40]      # tree, shrub, grass, cropland
WC_BUILT = [50]
WC_OTHER = [60, 70, 80, 90, 100]   # bare/sparse, snow, water, wetland, moss
WC_NAMES = {10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland",
            50: "Built-up", 60: "Bare/sparse", 70: "Snow/ice", 80: "Water", 90: "Wetland",
            95: "Mangroves", 100: "Moss/lichen"}
WC_TO_CLASS = {10: 0, 20: 0, 30: 0, 40: 0, 95: 0, 50: 1, 60: 2, 70: 2, 80: 2, 90: 2, 100: 2}


def worldcover_agreement(cls_map: np.ndarray, wc: np.ndarray) -> float:
    """Share of pixels where our class equals ESA WorldCover 2021 mapped to 3 classes.
    Not an accuracy (different year, different method) - only a plausibility check."""
    ref = np.full(wc.shape, 255, dtype="uint8")
    for k, v in WC_TO_CLASS.items():
        ref[wc == k] = v
    ok = (ref != 255) & (cls_map != 255)
    return float(np.mean(cls_map[ok] == ref[ok])) if ok.any() else float("nan")


# --------------------------------------------------------------------------
# Option A - rule based
# --------------------------------------------------------------------------
def classify_rules(c: dict) -> np.ndarray:
    out = np.full(c["NDVI"].shape, 2, dtype="uint8")                # Other
    built = (c["NDBI"] >= C.RULE_NDBI_BUILT) & (c["NDVI"] < C.RULE_NDVI_VEG)
    out[built] = 1
    out[c["NDVI"] >= C.RULE_NDVI_VEG] = 0
    out[c["MNDWI"] >= C.RULE_MNDWI_WATER] = 2
    out[~np.isfinite(c["NDVI"])] = 255
    return out


# --------------------------------------------------------------------------
# Training sample generation
# --------------------------------------------------------------------------
def candidate_masks(c: dict, wc: np.ndarray) -> dict[int, np.ndarray]:
    ndvi, ndbi, mndwi = c["NDVI"], c["NDBI"], c["MNDWI"]
    p90 = c["NDVI_ann_p90"]  # greenest NDVI of the year (robust 90th percentile)
    finite = np.isfinite(ndvi) & np.isfinite(ndbi) & np.isfinite(p90)
    # Vegetation / Agriculture: green now, OR a field that is green in some other
    # season of the same year (fallow/ploughed in Feb-Mar but still farmland)
    veg = np.isin(wc, WC_VEG) & ((ndvi >= 0.40) | ((wc == 40) & (p90 >= 0.55)))
    # Built-up: never strongly green during the year
    built = (np.isin(wc, WC_BUILT) & (ndvi < 0.25) & (p90 < 0.40) & (ndbi > -0.15)
             & (mndwi < 0.0))
    # Other: bare all year round (graded plots, sand, kiln yards) or water
    other = ((np.isin(wc, WC_OTHER + [30]) & (ndvi < 0.22) & (p90 < 0.32)) |
             (mndwi > 0.15))
    # Make the three masks mutually exclusive and remove edge/transition pixels
    # (a pixel is only used if its 3x3 neighbourhood has the same WorldCover class)
    homo = (ndimage.maximum_filter(wc, size=3, mode="nearest") ==
            ndimage.minimum_filter(wc, size=3, mode="nearest"))
    return {0: veg & finite & homo, 1: built & finite & homo, 2: other & finite & ~veg & ~built}


def sample_points(masks: dict, n_per_class: int, blocks: int, rng) -> pd.DataFrame:
    h, w = next(iter(masks.values())).shape
    rows = []
    for cls, m in masks.items():
        per_block = int(np.ceil(n_per_class / (blocks * blocks))) * 2
        picked = []
        for bi in range(blocks):
            for bj in range(blocks):
                r0, r1 = bi * h // blocks, (bi + 1) * h // blocks
                c0, c1 = bj * w // blocks, (bj + 1) * w // blocks
                rr, cc = np.nonzero(m[r0:r1, c0:c1])
                if len(rr) == 0:
                    continue
                k = min(per_block, len(rr))
                idx = rng.choice(len(rr), size=k, replace=False)
                picked += [(r0 + rr[i], c0 + cc[i], bi * blocks + bj) for i in idx]
        picked = np.array(picked)
        if len(picked) > n_per_class:
            picked = picked[rng.choice(len(picked), n_per_class, replace=False)]
        for r, col, blk in picked:
            rows.append(dict(row=int(r), col=int(col), block=int(blk), label=cls))
    return pd.DataFrame(rows)


def extract_features(c: dict, rows, cols) -> np.ndarray:
    return np.column_stack([c[f][rows, cols] for f in C.FEATURES]).astype("float32")


def build_training_set(comps: dict[int, dict], wc: np.ndarray, grid) -> pd.DataFrame:
    rng = np.random.default_rng(C.RANDOM_SEED)
    frames = []
    for year, c in comps.items():
        masks = candidate_masks(c, wc)
        df = sample_points(masks, C.SAMPLES_PER_CLASS_PER_YEAR, C.SAMPLE_BLOCKS, rng)
        df["year"] = year
        df["worldcover"] = wc[df.row, df.col]
        X = extract_features(c, df.row.values, df.col.values)
        for i, f in enumerate(C.FEATURES):
            df[f] = X[:, i]
        frames.append(df)
    ts = pd.concat(frames, ignore_index=True).dropna(subset=C.FEATURES)
    # add map coordinates
    xs, ys = grid.transform * (ts.col.values + 0.5, ts.row.values + 0.5)
    ts["x_utm"], ts["y_utm"] = xs, ys
    return ts


# --------------------------------------------------------------------------
# Option B - machine learning
# --------------------------------------------------------------------------
def train_models(ts: pd.DataFrame):
    """Train RF and XGBoost; report held-out accuracy using a spatial split
    (whole blocks are held out so neighbouring pixels do not leak)."""
    X, y = ts[C.FEATURES].values, ts.label.values
    blocks = ts.block.unique()
    rng = np.random.default_rng(C.RANDOM_SEED)
    test_blocks = rng.choice(blocks, size=max(1, len(blocks) // 5), replace=False)
    te = ts.block.isin(test_blocks).values
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1,
                                random_state=C.RANDOM_SEED, oob_score=True,
                                class_weight="balanced")
    xgb = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.08,
                        subsample=0.9, colsample_bytree=0.9, random_state=C.RANDOM_SEED,
                        eval_metric="mlogloss")
    report = {}
    # XGBoost needs labels 0..k-1; if a class has no samples in this AOI, skip it
    use_xgb = set(np.unique(y)) == {0, 1, 2} and set(np.unique(y[~te])) == {0, 1, 2}
    models = (("RandomForest", rf), ("XGBoost", xgb)) if use_xgb else (("RandomForest", rf),)
    for name, model in models:
        model.fit(X[~te], y[~te])
        pred = model.predict(X[te])
        report[name] = dict(
            holdout_accuracy=float(accuracy_score(y[te], pred)),
            confusion=confusion_matrix(y[te], pred, labels=[0, 1, 2]).tolist(),
            text=classification_report(y[te], pred, labels=[0, 1, 2],
                                       target_names=[C.CLASS_SHORT[i] for i in range(3)],
                                       zero_division=0),
            n_train=int((~te).sum()), n_test=int(te.sum()))
    # refit both on all samples for map production
    rf.fit(X, y)
    if use_xgb:
        xgb.fit(X, y)
    else:
        xgb = None
    report["RandomForest"]["oob_accuracy"] = float(rf.oob_score_)
    report["samples_per_class"] = {C.CLASS_SHORT[int(k)]: int(v)
                                   for k, v in zip(*np.unique(y, return_counts=True))}
    importances = pd.Series(rf.feature_importances_, index=C.FEATURES).sort_values(ascending=False)
    return rf, xgb, report, importances


def classify_ml(model, c: dict, chunk: int = 400_000):
    h, w = c["NDVI"].shape
    X = np.column_stack([c[f].ravel() for f in C.FEATURES])
    ok = np.all(np.isfinite(X), axis=1)
    pred = np.full(h * w, 255, dtype="uint8")
    prob = np.zeros(h * w, dtype="float32")
    idx = np.nonzero(ok)[0]
    for s in range(0, len(idx), chunk):
        ii = idx[s:s + chunk]
        p = model.predict_proba(X[ii])
        # map column index -> class id (a class may be absent from training)
        pred[ii] = np.asarray(model.classes_)[np.argmax(p, axis=1)].astype("uint8")
        prob[ii] = p.max(axis=1)
    return pred.reshape(h, w), prob.reshape(h, w)


# --------------------------------------------------------------------------
# Post-processing
# --------------------------------------------------------------------------
def majority_filter(cls: np.ndarray, size: int = C.MAJORITY_FILTER_SIZE) -> np.ndarray:
    """3x3 modal filter: removes salt-and-pepper noise typical of pixel classifiers."""
    votes = np.stack([ndimage.uniform_filter((cls == k).astype("float32"), size=size,
                                             mode="nearest") for k in range(3)])
    out = np.argmax(votes, axis=0).astype("uint8")
    out[cls == 255] = 255
    return out
