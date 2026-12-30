"""Synthetic TLE history generator with known (ground-truth) maneuvers.

Two scenarios:
  * "leo" : Cartosat-like sun-synchronous orbit (~505 km, i=97.4 deg) with
            atmospheric drag decay, periodic orbit-raising burns and a couple of
            inclination trim burns.
  * "geo" : NavIC-like inclined geosynchronous orbit (a~42164 km, i~29 deg)
            with east-west station-keeping (SMA steps) and north-south
            station-keeping (inclination steps).
Both inject a few corrupt "bad TLEs" so the outlier filter can be tested.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from .tle import MU_EARTH, R_EARTH, format_tle


def _sma_to_n(a_km: float) -> float:
    return math.sqrt(MU_EARTH / a_km**3) * 86400.0 / (2 * math.pi)


SCENARIOS = {
    "leo": dict(
        norad_id=99001, name="SYNTH-CARTOSAT", a0=R_EARTH + 505.0, inc0=97.40,
        ecc0=0.0012, cadence=(0.3, 1.4), drag_m_per_day=6.0, sma_noise=0.03,
        inc_noise=0.0007, ecc_noise=2e-5, raan_rate=0.9856, inc_drift_per_day=0.0,
        sma_burn_every=(45, 80), sma_burn_size=(0.6, 1.6), sma_burn_sign=+1,
        inc_burn_days=(210, 520), inc_burn_size=(0.015, 0.03),
    ),
    "geo": dict(
        norad_id=99002, name="SYNTH-NAVIC", a0=42164.2, inc0=29.0, ecc0=0.0018,
        cadence=(0.8, 3.0), drag_m_per_day=0.0, sma_noise=0.12, inc_noise=0.002,
        ecc_noise=4e-5, raan_rate=-0.0135, inc_drift_per_day=0.0025,
        sma_burn_every=(18, 32), sma_burn_size=(0.6, 2.0), sma_burn_sign=0,
        inc_burn_days=None, inc_burn_size=(0.12, 0.25), inc_burn_every=(90, 130),
    ),
}


def generate(scenario: str = "leo", days: int = 730, seed: int = 7,
             start: datetime | None = None, n_bad_tles: int = 3):
    """Return (tle_text, truth_df). truth_df lists every injected maneuver."""
    cfg = SCENARIOS[scenario]
    rng = np.random.default_rng(seed)
    start = start or datetime(2024, 1, 1, tzinfo=timezone.utc)

    # --- schedule maneuvers ---
    events = []
    t = rng.uniform(*cfg["sma_burn_every"]) * 0.6
    while t < days - 5:
        size = rng.uniform(*cfg["sma_burn_size"])
        sign = cfg["sma_burn_sign"] or rng.choice([-1, 1])
        events.append((t, "sma", sign * size))
        t += rng.uniform(*cfg["sma_burn_every"])
    if cfg.get("inc_burn_days"):
        for d in cfg["inc_burn_days"]:
            if d < days - 5:
                events.append((d + rng.uniform(-10, 10), "inc",
                               rng.choice([-1, 1]) * rng.uniform(*cfg["inc_burn_size"])))
    if cfg.get("inc_burn_every"):
        t = rng.uniform(*cfg["inc_burn_every"])
        while t < days - 5:
            events.append((t, "inc", -rng.uniform(*cfg["inc_burn_size"])))
            t += rng.uniform(*cfg["inc_burn_every"])
    events.sort()

    # --- observation epochs ---
    obs_t, t = [], 0.0
    while t < days:
        obs_t.append(t)
        gap = rng.uniform(*cfg["cadence"])
        if rng.random() < 0.01:  # occasional tracking gap
            gap += rng.uniform(3, 8)
        t += gap
    obs_t = np.array(obs_t)

    # --- true element histories at observation times ---
    a_true = np.full_like(obs_t, cfg["a0"])
    inc_true = cfg["inc0"] + cfg["inc_drift_per_day"] * obs_t
    solar = 1 + 0.5 * np.sin(2 * np.pi * obs_t / 365.0)  # crude solar-activity cycle
    drag_rate = cfg["drag_m_per_day"] / 1000.0 * solar
    a_true -= np.concatenate([[0], np.cumsum(drag_rate[1:] * np.diff(obs_t))])
    if cfg["drag_m_per_day"] == 0:  # tiny random walk for GEO
        a_true += np.cumsum(rng.normal(0, 0.01, len(obs_t)))
    for et, kind, size in events:
        mask = obs_t > et
        if kind == "sma":
            a_true[mask] += size
        else:
            inc_true[mask] += size

    # --- add measurement noise and bad TLEs ---
    a_obs = a_true + rng.normal(0, cfg["sma_noise"], len(obs_t))
    inc_obs = inc_true + rng.normal(0, cfg["inc_noise"], len(obs_t))
    ecc_obs = np.clip(cfg["ecc0"] + rng.normal(0, cfg["ecc_noise"], len(obs_t)), 1e-6, 0.5)
    bad_idx = rng.choice(np.arange(20, len(obs_t) - 20), size=n_bad_tles, replace=False)
    for i in bad_idx:
        a_obs[i] += rng.choice([-1, 1]) * rng.uniform(2, 5) * max(cfg["sma_noise"] * 30, 1)
        inc_obs[i] += rng.normal(0, cfg["inc_noise"] * 20)

    # --- write TLEs ---
    lines = []
    argp = rng.uniform(0, 360)
    for k, (tk, a, inc, ecc) in enumerate(zip(obs_t, a_obs, inc_obs, ecc_obs)):
        epoch = start + timedelta(days=float(tk))
        argp += rng.normal(0, 2)
        l1, l2 = format_tle(cfg["norad_id"], epoch, inc, cfg["raan_rate"] * tk + 120,
                            ecc, argp, rng.uniform(0, 360), _sma_to_n(a),
                            bstar=2.5e-5 if scenario == "leo" else 0.0,
                            elnum=k + 1, revnum=int(tk * _sma_to_n(a)))
        lines += [f"0 {cfg['name']}", l1, l2]

    truth = pd.DataFrame(
        [{"epoch": start + timedelta(days=float(et)),
          "type": "SMA change" if kind == "sma" else "Inclination change",
          "delta_sma_km": size if kind == "sma" else 0.0,
          "delta_inc_deg": size if kind == "inc" else 0.0} for et, kind, size in events])
    bad = pd.DataFrame({"epoch": [start + timedelta(days=float(obs_t[i])) for i in sorted(bad_idx)]})
    truth.attrs["bad_tles"] = bad
    return "\n".join(lines) + "\n", truth
