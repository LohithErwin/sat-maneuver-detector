"""Matplotlib report figure."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

TYPE_COLORS = {
    "Orbit raise": "#1f77b4",
    "Orbit lowering": "#d62728",
    "Plane change (inclination)": "#2ca02c",
    "Eccentricity change": "#9467bd",
    "Orbit raise + plane change": "#17becf",
    "Orbit lowering + plane change": "#e377c2",
}


def report_figure(elements: pd.DataFrame, intervals: pd.DataFrame, events: pd.DataFrame,
                  z_threshold: float, title: str = "", truth: pd.DataFrame | None = None):
    good = elements[~elements["bad_tle"]]
    bad = elements[elements["bad_tle"]]
    fig, ax = plt.subplots(4, 1, figsize=(15, 11), sharex=True,
                           gridspec_kw={"height_ratios": [3, 2, 2, 1.5]})

    ax[0].plot(good["epoch"], good["mean_alt_km"], ".", ms=3, color="#444", label="TLE mean altitude")
    if len(bad):
        ax[0].plot(bad["epoch"], bad["mean_alt_km"], "x", color="orange", ms=8, mew=2,
                   label=f"Bad TLE (removed, n={len(bad)})")
    ax[0].set_ylabel("Mean altitude [km]")
    lo, hi = good["mean_alt_km"].quantile([0.002, 0.998])
    pad = (hi - lo) * 0.15 + 0.05
    ax[0].set_ylim(lo - pad, hi + pad)

    ax[1].plot(good["epoch"], good["inclination_deg"], ".", ms=3, color="#444")
    ax[1].set_ylabel("Inclination [deg]")
    lo, hi = good["inclination_deg"].quantile([0.002, 0.998])
    pad = (hi - lo) * 0.15 + 1e-3
    ax[1].set_ylim(lo - pad, hi + pad)

    ax[2].semilogy(intervals["epoch_end"], intervals["z_sma"].abs().clip(lower=1e-2), lw=0.8, label="|z| SMA jump")
    ax[2].semilogy(intervals["epoch_end"], intervals["z_inc"].abs().clip(lower=1e-2), lw=0.8, label="|z| inclination jump")
    ax[2].axhline(z_threshold, color="k", ls="--", lw=1, label=f"threshold = {z_threshold}")
    ax[2].set_ylabel("Robust z-score")
    ax[2].set_ylim(1e-2, None)

    ax[3].plot(intervals["epoch_end"], intervals["trend_sma_per_day"] * 1000, color="#8c564b", lw=1)
    ax[3].axhline(0, color="#999", lw=0.6)
    ax[3].set_ylabel("Natural SMA drift\n[m/day]")

    seen = set()
    for _, ev in events.iterrows():
        c = TYPE_COLORS.get(ev["type"], "k")
        lab = ev["type"] if ev["type"] not in seen else None
        seen.add(ev["type"])
        for a in ax[:3]:
            a.axvspan(ev["window_start"], ev["window_end"], color=c, alpha=0.25, lw=0)
            a.axvline(ev["est_epoch"], color=c, lw=1, alpha=0.8, label=lab if a is ax[0] else None)

    if truth is not None and len(truth):
        ymax = ax[0].get_ylim()[1]
        ax[0].plot(truth["epoch"], [ymax] * len(truth), "v", color="crimson", ms=7,
                   clip_on=False, label="True maneuver (synthetic)")

    for a in ax[:3]:
        if a.get_legend_handles_labels()[0]:
            a.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8, borderaxespad=0)
        a.grid(alpha=0.3)
    ax[3].grid(alpha=0.3)
    ax[3].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.suptitle(title or "Satellite maneuver detection", fontsize=13)
    fig.tight_layout()
    return fig
