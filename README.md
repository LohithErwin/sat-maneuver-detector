# Satellite Maneuver Detector

Detects satellite maneuvers and bad element sets from a satellite's TLE (Two-Line Element) history, using robust statistical change detection on orbital elements.

## Important limitation

**This tool only detects sudden jumps in the orbit, and only when there are many sensors tracking the satellite.**

- It looks for abrupt, impulsive changes (a burn that shifts the semi-major axis, inclination or eccentricity between two consecutive TLEs). Slow, continuous maneuvers such as low-thrust electric propulsion blend into the natural drift and will be missed.
- It needs dense tracking data. When many sensors observe the object, TLEs are frequent and their noise is low, so a jump stands out. With sparse coverage (few sensors, long gaps between TLEs), small maneuvers are hidden in the noise and event timing becomes inaccurate.

## How it works

1. **Clean**: remove duplicate epochs and physically impossible values.
2. **Flag bad TLEs**: remove single-point spikes that return to the previous level (bad orbit fits, not maneuvers).
3. **Detect**: for each pair of consecutive TLEs, subtract the expected natural drift (e.g. drag decay) and score the remaining jump with a rolling robust z-score (median / MAD). An Isolation Forest runs on the same features for comparison.
4. **Group events**: merge nearby flagged intervals into maneuver events, classify them and estimate delta-v.

