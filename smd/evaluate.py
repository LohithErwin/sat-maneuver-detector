"""Score detected events against ground truth (synthetic mode)."""
from __future__ import annotations

import pandas as pd


def score(events: pd.DataFrame, truth: pd.DataFrame, tol_days: float = 1.5) -> dict:
    tol = pd.Timedelta(days=tol_days)
    # An event is correct if any true maneuver falls inside its window (+/- tol).
    # Two burns closer together than the TLE cadence can't be separated, so one
    # event may account for several true maneuvers.
    matched_truth, tp = set(), 0
    for _, ev in events.iterrows():
        hits = [j for j, tr in truth.iterrows()
                if ev["window_start"] - tol <= tr["epoch"] <= ev["window_end"] + tol]
        if hits:
            matched_truth.update(hits)
            tp += 1
    fp = len(events) - tp
    fn = len(truth) - len(matched_truth)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"true_maneuvers": len(truth), "detected_events": len(events), "TP": tp,
            "FP": fp, "FN": fn, "precision": round(precision, 3),
            "recall": round(recall, 3), "f1": round(f1, 3)}


def score_bad_tles(elements: pd.DataFrame, bad_truth: pd.DataFrame) -> dict:
    flagged = set(elements.loc[elements["bad_tle"], "epoch"])
    truth = set(bad_truth["epoch"])
    # epochs survive the TLE round-trip to ~1e-8 day; compare at second resolution
    rnd = lambda s: {pd.Timestamp(x).round("s") for x in s}
    f, t = rnd(flagged), rnd(truth)
    return {"bad_tles_injected": len(t), "bad_tles_flagged": len(f),
            "bad_tles_caught": len(f & t)}
