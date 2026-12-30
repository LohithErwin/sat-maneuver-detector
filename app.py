"""Streamlit dashboard:  streamlit run app.py"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from smd import DetectorConfig, parse_tle_text, run_pipeline
from smd.plot import report_figure

st.set_page_config(page_title="Satellite Maneuver Detector", layout="wide")
st.title("🛰️ Satellite maneuver & orbit anomaly detector")
st.caption("Detects maneuvers and bad element sets from TLE history using robust "
           "statistical change detection on orbital elements.")

# ---------------- sidebar: data source ----------------
with st.sidebar:
    st.header("Data source")
    source = st.radio("Source", ["Synthetic demo", "Upload TLE file", "Space-Track download"])
    text, truth, label = None, None, ""

    if source == "Synthetic demo":
        scen = st.selectbox("Scenario", ["leo", "geo"],
                            format_func=lambda s: {"leo": "LEO - Cartosat-like (drag + orbit raising)",
                                                   "geo": "IGSO - NavIC-like (station-keeping)"}[s])
        seed = st.number_input("Random seed", 0, 9999, 7)
        days = st.slider("History length (days)", 180, 1460, 730, step=30)
        from smd.synthetic import generate
        text, truth = generate(scen, days=days, seed=int(seed))
        label = f"Synthetic {scen.upper()} scenario"

    elif source == "Upload TLE file":
        f = st.file_uploader("TLE file (2-line or 3-line format)", type=["txt", "tle", "3le"])
        if f:
            text = f.read().decode("utf-8", errors="replace")
            label = f.name

    else:
        st.markdown("Free account: [space-track.org](https://www.space-track.org/auth/createAccount)")
        user = st.text_input("Username")
        pw = st.text_input("Password", type="password")
        q = st.text_input("Search satellite name", "CARTOSAT")
        if st.button("Search") and user and pw:
            from smd.fetch import SpaceTrack
            try:
                with SpaceTrack(user, pw) as stc:
                    st.session_state["search"] = pd.DataFrame(stc.search(q))[
                        ["NORAD_CAT_ID", "SATNAME", "LAUNCH", "DECAY"]]
            except Exception as e:
                st.error(str(e))
        if "search" in st.session_state:
            st.dataframe(st.session_state["search"], hide_index=True, height=200)
        norad = st.number_input("NORAD ID", 1, 999999, 25544)
        c1, c2 = st.columns(2)
        start = c1.date_input("From", pd.Timestamp("2023-01-01"))
        end = c2.date_input("To", pd.Timestamp.today())
        if st.button("Download history", type="primary") and user and pw:
            from smd.fetch import SpaceTrack
            try:
                with st.spinner("Downloading..."):
                    with SpaceTrack(user, pw) as stc:
                        st.session_state["st_text"] = stc.tle_history(int(norad), str(start), str(end))
                        st.session_state["st_label"] = f"NORAD {norad}"
            except Exception as e:
                st.error(str(e))
        text = st.session_state.get("st_text")
        label = st.session_state.get("st_label", "")

    st.header("Detector settings")
    z = st.slider("Jump z-threshold", 3.0, 15.0, 6.0, 0.5)
    lz = st.slider("Level-shift z-threshold", 3.0, 15.0, 6.0, 0.5)
    win = st.slider("Baseline window (TLEs)", 11, 91, 31, 2)
    lw = st.slider("Level-shift window (TLEs each side)", 3, 15, 5)

if not text:
    st.info("Choose a data source in the sidebar.")
    st.stop()

# ---------------- run ----------------
try:
    elements = parse_tle_text(text)
    cfg = DetectorConfig(z_threshold=z, level_z_threshold=lz, window=win, level_window=lw)
    el, intervals, events = run_pipeline(elements, cfg)
except ValueError as e:
    st.error(str(e))
    st.stop()

name = el["name"].dropna().iloc[0] if el["name"].notna().any() else ""
c = st.columns(5)
c[0].metric("Satellite", name or label)
c[1].metric("TLEs used", f"{int((~el['bad_tle']).sum())}")
c[2].metric("Bad TLEs removed", int(el["bad_tle"].sum()))
c[3].metric("Maneuvers detected", len(events))
c[4].metric("Est. total Δv", f"{events['dv_est_m_s'].sum():.1f} m/s" if len(events) else "0 m/s")

if truth is not None:
    from smd.evaluate import score
    r = score(events, truth)
    st.success(f"Ground truth check: precision **{r['precision']:.2f}**, recall **{r['recall']:.2f}**, "
               f"F1 **{r['f1']:.2f}**  ({r['TP']} correct, {r['FP']} false alarms, "
               f"{r['FN']} missed of {r['true_maneuvers']} true maneuvers)")

st.pyplot(report_figure(el, intervals, events, z, title=f"{name or label}", truth=truth))

st.subheader("Detected events")
if len(events):
    show = events.copy()
    for col in ("window_start", "window_end", "est_epoch"):
        show[col] = show[col].dt.strftime("%Y-%m-%d %H:%M")
    # st.dataframe(show, hide_index=True, width="stretch")
    try:  # newer Streamlit
        st.dataframe(show, hide_index=True, width="stretch")
    except TypeError:  # older Streamlit
        st.dataframe(show, hide_index=True, use_container_width=True)
    st.download_button("Download events CSV", events.to_csv(index=False), "events.csv", "text/csv")
else:
    st.write("No maneuvers detected with the current thresholds.")

with st.expander("Isolation Forest comparison"):
    st.write(f"Isolation Forest (unsupervised, contamination={cfg.iforest_contamination}) flagged "
             f"**{int(intervals['flag_iforest'].sum())}** intervals vs "
             f"**{int(intervals['flag_robust'].sum())}** from the robust statistical detector.")
    st.dataframe(intervals.loc[intervals["flag_iforest"] | intervals["flag_robust"],
                               ["epoch_end", "d_sma", "d_inc", "z_sma", "z_inc", "zlevel_sma",
                                "zlevel_inc", "flag_robust", "flag_iforest", "iforest_score"]],
                 hide_index=True)
