"""Command-line entry point.

Examples
  python main.py --synthetic leo                 # demo with known ground truth
  python main.py --synthetic geo
  python main.py --file data/my_sat.tle          # any 2LE/3LE file
  python main.py --norad 41948 --start 2020-01-01  # download from Space-Track
  python main.py --search CARTOSAT               # look up NORAD IDs by name
"""
from __future__ import annotations

import argparse
import json
import os

from smd import DetectorConfig, load_tle_file, parse_tle_text, run_pipeline
from smd.plot import report_figure


def main():
    p = argparse.ArgumentParser(description="Detect satellite maneuvers from TLE history.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--synthetic", choices=["leo", "geo"], help="generate a demo dataset")
    src.add_argument("--file", help="path to a TLE file (2-line or 3-line format)")
    src.add_argument("--norad", type=int, help="NORAD ID to download from Space-Track")
    src.add_argument("--search", help="search Space-Track SATCAT by name")
    p.add_argument("--start", default="2022-01-01", help="history start date (with --norad)")
    p.add_argument("--end", default=None, help="history end date (with --norad)")
    p.add_argument("--z", type=float, default=6.0, help="robust z-score threshold")
    p.add_argument("--window", type=int, default=31, help="rolling window in TLEs")
    p.add_argument("--seed", type=int, default=7, help="random seed (synthetic)")
    p.add_argument("--out", default="output", help="output folder")
    a = p.parse_args()

    if a.search:
        from smd.fetch import SpaceTrack
        with SpaceTrack() as st:
            for r in st.search(a.search):
                print(f"{r['NORAD_CAT_ID']:>6}  {r['SATNAME']:<28} launched {r['LAUNCH']}  "
                      f"decayed {r.get('DECAY') or '-'}")
        return

    truth = None
    if a.synthetic:
        from smd.synthetic import generate
        text, truth = generate(a.synthetic, seed=a.seed)
        os.makedirs("data", exist_ok=True)
        path = f"data/synthetic_{a.synthetic}.tle"
        with open(path, "w") as f:
            f.write(text)
        elements = parse_tle_text(text)
        label = f"Synthetic {a.synthetic.upper()} scenario"
    else:
        if a.norad:
            from smd.fetch import fetch_history
            path = fetch_history(a.norad, a.start, a.end)
        else:
            path = a.file
        elements = load_tle_file(path)
        label = f"{elements['name'].dropna().iloc[0] if elements['name'].notna().any() else ''} " \
                f"(NORAD {elements['norad_id'].iloc[0]})".strip()

    cfg = DetectorConfig(z_threshold=a.z, window=a.window)
    el, intervals, events = run_pipeline(elements, cfg)

    os.makedirs(a.out, exist_ok=True)
    stem = os.path.join(a.out, os.path.splitext(os.path.basename(path))[0])
    events.to_csv(stem + "_events.csv", index=False)
    el.drop(columns=["line1", "line2"]).to_csv(stem + "_elements.csv", index=False)
    fig = report_figure(el, intervals, events, cfg.z_threshold, title=label, truth=truth)
    fig.savefig(stem + "_report.png", dpi=130)

    print(f"\n{label}")
    print(f"TLEs parsed: {len(elements)}  (checksum failures skipped: {elements.attrs.get('skipped', 0)})")
    print(f"Span: {el['epoch'].min():%Y-%m-%d} -> {el['epoch'].max():%Y-%m-%d}")
    print(f"Bad TLEs removed: {int(el['bad_tle'].sum())}")
    print(f"Maneuver events detected: {len(events)}\n")
    if len(events):
        show = events.copy()
        show["est_epoch"] = show["est_epoch"].dt.strftime("%Y-%m-%d %H:%M")
        print(show[["event_id", "est_epoch", "type", "delta_sma_km", "delta_inc_deg",
                    "dv_est_m_s", "max_abs_z"]].to_string(index=False))

    if truth is not None:
        from smd.evaluate import score, score_bad_tles
        res = score(events, truth)
        res.update(score_bad_tles(el, truth.attrs["bad_tles"]))
        n_if = int(intervals["flag_iforest"].sum())
        print("\nEvaluation vs ground truth:")
        print(json.dumps(res, indent=2))
        print(f"(Isolation Forest flagged {n_if} intervals for comparison)")

    print(f"\nSaved: {stem}_report.png, {stem}_events.csv, {stem}_elements.csv")


if __name__ == "__main__":
    main()
