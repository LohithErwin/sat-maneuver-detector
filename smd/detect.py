"""Maneuver / anomaly detection on a TLE-derived element time series.

Pipeline
  1. clean()            - dedupe epochs, drop physically impossible values
  2. flag_bad_tles()    - remove single-point outliers (spike that returns to the
                          previous level): these are bad orbit determinations,
                          not maneuvers
  3. detect()           - for each consecutive TLE pair, remove the expected
                          natural drift (e.g. drag decay) using a rolling median
                          rate, then score the residual jump with a rolling
                          robust z-score (median / MAD). An Isolation Forest is
                          run on the same features for comparison.
  4. group_events()     - merge adjacent flagged intervals into maneuver events,
                          classify them and estimate delta-v.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .tle import MU_EARTH, R_EARTH

MAD_TO_SIGMA = 1.4826


@dataclass
class DetectorConfig:
    z_threshold: float = 6.0        # robust z-score needed to flag a jump
    window: int = 31                # rolling window (in TLEs) for baseline / scale
    level_window: int = 5           # TLEs on each side for the level-shift test
    level_z_threshold: float = 6.0  # threshold for the windowed level-shift test
    bad_tle_k: float = 8.0          # spike size (in noise sigmas) to call a bad TLE
    merge_gap: int = 4              # flagged intervals this close (in TLEs) become one event
    iforest_contamination: float = 0.03
    use_eccentricity: bool = True


def _robust_sigma(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return 0.0
    return MAD_TO_SIGMA * float(np.median(np.abs(x - np.median(x))))


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df[(df["eccentricity"] < 1) & (df["mean_motion_rev_day"] > 0)]
    df = df.drop_duplicates(subset="epoch", keep="last")
    return df.sort_values("epoch").reset_index(drop=True)


def flag_bad_tles(df: pd.DataFrame, k: float = 8.0, w: int = 3) -> pd.Series:
    """True where a TLE is an isolated spike in SMA or inclination."""
    bad = np.zeros(len(df), dtype=bool)
    for col in ("sma_km", "inclination_deg"):
        x = df[col].to_numpy()
        sigma = _robust_sigma(np.diff(x)) / math.sqrt(2)
        if sigma == 0:
            continue
        for i in range(w, len(x) - w):
            before = np.median(x[i - w:i])
            after = np.median(x[i + 1:i + 1 + w])
            dev = x[i] - 0.5 * (before + after)
            if abs(dev) > k * sigma and abs(after - before) < 0.5 * abs(dev):
                bad[i] = True
    return pd.Series(bad, index=df.index, name="bad_tle")


def _residual_and_z(delta: np.ndarray, dt: np.ndarray, window: int):
    """Remove the expected drift (rolling median rate * dt) and return the
    residual jump plus its rolling robust z-score."""
    # Drift rate = (sum of jumps) / (sum of time) over the window, with jumps
    # clipped so maneuvers don't bias it. Far steadier than per-interval rates,
    # which blow up when two TLEs are only hours apart.
    med, sig = np.median(delta), _robust_sigma(delta) + 1e-12
    clipped = pd.Series(np.clip(delta, med - 4 * sig, med + 4 * sig))
    roll = dict(window=window, center=True, min_periods=5)
    base_rate = clipped.rolling(**roll).sum() / pd.Series(dt).rolling(**roll).sum()
    base_rate = base_rate.fillna(clipped.sum() / dt.sum())
    resid = delta - base_rate.to_numpy() * dt
    r = pd.Series(resid)
    med = r.rolling(window, center=True, min_periods=5).median().fillna(r.median())
    mad = (r - med).abs().rolling(window, center=True, min_periods=5).median()
    global_sigma = _robust_sigma(resid)
    scale = (MAD_TO_SIGMA * mad).fillna(global_sigma).clip(lower=0.5 * global_sigma + 1e-12)
    z = (r - med) / scale
    return resid, z.to_numpy(), base_rate.to_numpy()


def _level_shift(resid: np.ndarray, w: int):
    """Windowed step test. Rebuilds the drift-free level from the residual jumps
    and, for every interval, compares the mean of the next w TLEs with the
    mean of the previous w. Averaging over w points makes small steps (e.g. GEO
    station-keeping) stand out of TLE noise far better than single jumps."""
    level = np.concatenate([[0.0], np.cumsum(resid)])
    sigma_pt = _robust_sigma(resid) / math.sqrt(2) + 1e-12
    n = len(resid)
    shift, z = np.zeros(n), np.zeros(n)
    for j in range(n):
        before = level[max(0, j - w + 1):j + 1]
        after = level[j + 1:j + 1 + w]
        if len(before) < 3 or len(after) < 3:
            continue
        # means (not medians): the response is then a sharp triangle peaking exactly
        # at the step. Bad TLEs have already been removed, so means are safe here.
        shift[j] = after.mean() - before.mean()
        z[j] = shift[j] / (sigma_pt * math.sqrt(1 / len(before) + 1 / len(after)))
    return shift, z


def detect(df: pd.DataFrame, cfg: DetectorConfig | None = None) -> pd.DataFrame:
    """Return a per-interval DataFrame (one row per consecutive TLE pair)."""
    cfg = cfg or DetectorConfig()
    d = df.reset_index(drop=True)
    t = d["epoch"]
    dt = (t.diff().dt.total_seconds() / 86400.0).to_numpy()[1:]
    dt = np.clip(dt, 1e-3, None)

    out = pd.DataFrame({
        "epoch_start": t.iloc[:-1].to_numpy(),
        "epoch_end": t.iloc[1:].to_numpy(),
        "dt_days": dt,
    })
    feats = []
    for col, name in (("sma_km", "sma"), ("inclination_deg", "inc"), ("eccentricity", "ecc")):
        if name == "ecc" and not cfg.use_eccentricity:
            continue
        delta = np.diff(d[col].to_numpy())
        resid, z, base = _residual_and_z(delta, dt, cfg.window)
        out[f"d_{name}"] = resid
        out[f"z_{name}"] = z
        out[f"trend_{name}_per_day"] = base
        if name in ("sma", "inc"):
            shift, zl = _level_shift(resid, cfg.level_window)
            out[f"shift_{name}"] = shift
            out[f"zlevel_{name}"] = zl
        feats.append(name)

    zt = cfg.z_threshold
    flag = (out["z_sma"].abs() > zt) | (out["z_inc"].abs() > zt)
    for name in ("sma", "inc"):  # windowed level-shift test, local maxima only
        a = out[f"zlevel_{name}"].abs()
        peak = a == a.rolling(2 * cfg.level_window - 1, center=True, min_periods=1).max()
        out[f"flag_level_{name}"] = (a > cfg.level_z_threshold) & peak
        flag |= out[f"flag_level_{name}"]
    if "z_ecc" in out:
        flag |= out["z_ecc"].abs() > 1.5 * zt  # eccentricity alone needs stronger evidence
    out["flag_robust"] = flag

    X = out[[f"z_{n}" for n in feats]].abs().to_numpy()
    iso = IsolationForest(contamination=cfg.iforest_contamination, random_state=0)
    out["flag_iforest"] = iso.fit_predict(X) == -1
    out["iforest_score"] = -iso.score_samples(X)
    return out


def _delta_v(a_km: float, d_sma_km: float, d_inc_deg: float) -> tuple[float, float]:
    """Rough impulsive delta-v (m/s) for a near-circular orbit."""
    v = math.sqrt(MU_EARTH / a_km)  # km/s
    dv_along = 0.5 * v * abs(d_sma_km) / a_km
    dv_plane = 2 * v * math.sin(math.radians(abs(d_inc_deg)) / 2)
    return dv_along * 1000, dv_plane * 1000


def group_events(intervals: pd.DataFrame, elements: pd.DataFrame,
                 cfg: DetectorConfig | None = None, flag_col: str = "flag_robust") -> pd.DataFrame:
    cfg = cfg or DetectorConfig()
    idx = np.flatnonzero(intervals[flag_col].to_numpy())
    if len(idx) == 0:
        return pd.DataFrame(columns=["event_id", "window_start", "window_end", "est_epoch", "type",
                                     "delta_sma_km", "delta_inc_deg", "delta_ecc",
                                     "dv_est_m_s", "max_abs_z"])
    groups, cur = [], [idx[0]]
    for i in idx[1:]:
        if i - cur[-1] <= cfg.merge_gap:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)

    a_mean = float(elements["sma_km"].median())
    rows = []
    for k, g in enumerate(groups, 1):
        sl = intervals.iloc[g[0]:g[-1] + 1]
        # magnitude: level shift at the strongest interval (less noisy than raw jumps)
        js = sl["zlevel_sma"].abs().idxmax()
        ji = sl["zlevel_inc"].abs().idxmax()
        dsma, dinc = sl.at[js, "shift_sma"], sl.at[ji, "shift_inc"]
        decc = sl["d_ecc"].sum() if "d_ecc" in sl else 0.0
        z_s = max(abs(sl.at[js, "zlevel_sma"]), sl["z_sma"].abs().max())
        z_i = max(abs(sl.at[ji, "zlevel_inc"]), sl["z_inc"].abs().max())
        zt = cfg.z_threshold
        raise_or_lower = "Orbit raise" if dsma > 0 else "Orbit lowering"
        if z_s > zt and z_i > zt:  # both elements stepped inside one event window
            etype = f"{raise_or_lower} + plane change"
        elif z_i > z_s:
            etype = "Plane change (inclination)"
        elif "d_ecc" in sl and sl["z_ecc"].abs().max() > 1.5 * cfg.z_threshold and \
                sl["z_sma"].abs().max() < cfg.z_threshold:
            etype = "Eccentricity change"
        else:
            etype = raise_or_lower
        dv_a, dv_p = _delta_v(a_mean, dsma if "Orbit" in etype else 0.0,
                              dinc if "lane" in etype else 0.0)
        z_cols = [c for c in ("z_sma", "z_inc", "z_ecc", "zlevel_sma", "zlevel_inc") if c in sl]
        ws, we = sl["epoch_start"].iloc[0], sl["epoch_end"].iloc[-1]
        rows.append({
            "event_id": k, "window_start": ws, "window_end": we,
            "est_epoch": ws + (we - ws) / 2, "type": etype,
            "delta_sma_km": round(dsma, 4), "delta_inc_deg": round(dinc, 5),
            "delta_ecc": round(decc, 7),
            "dv_est_m_s": round(math.hypot(dv_a, dv_p), 3),
            "max_abs_z": round(float(sl[z_cols].abs().max().max()), 1),
        })
    return pd.DataFrame(rows)


def run_pipeline(elements: pd.DataFrame, cfg: DetectorConfig | None = None):
    """Full pipeline. Returns (clean_elements_with_bad_flag, intervals, events)."""
    cfg = cfg or DetectorConfig()
    el = clean(elements)
    el["bad_tle"] = flag_bad_tles(el, k=cfg.bad_tle_k)
    good = el[~el["bad_tle"]].reset_index(drop=True)
    if len(good) < 15:
        raise ValueError(f"Only {len(good)} usable TLEs; need at least ~15 for detection.")
    intervals = detect(good, cfg)
    events = group_events(intervals, good, cfg)
    el["mean_alt_km"] = el["sma_km"] - R_EARTH
    return el, intervals, events
