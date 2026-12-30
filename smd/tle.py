"""TLE parsing and writing.

Parses two-line element sets (2-line or 3-line with a name line) into a
pandas DataFrame of orbital elements, with derived quantities such as
semi-major axis and perigee/apogee altitude.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pandas as pd

MU_EARTH = 398600.4418  # km^3/s^2
R_EARTH = 6378.137  # km


def checksum(line: str) -> int:
    """TLE checksum: sum of digits, '-' counts as 1, modulo 10."""
    total = 0
    for ch in line[:68]:
        if ch.isdigit():
            total += int(ch)
        elif ch == "-":
            total += 1
    return total % 10


def _valid(line: str) -> bool:
    return len(line) >= 69 and line[68].isdigit() and int(line[68]) == checksum(line)


def _epoch(yy: int, day: float) -> datetime:
    year = 2000 + yy if yy < 57 else 1900 + yy
    return datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=day - 1)


def _exp_field(s: str) -> float:
    """Parse TLE 'assumed decimal' exponent fields like ' 12345-4' -> 0.12345e-4."""
    s = s.strip()
    if not s or s in ("00000-0", "00000+0", "+00000-0", "-00000-0"):
        return 0.0
    sign = -1.0 if s[0] == "-" else 1.0
    s = s.lstrip("+-")
    mantissa, exp = s[:-2], s[-2:]
    return sign * float("0." + mantissa) * 10 ** int(exp)


def mean_motion_to_sma(n_rev_day: float) -> float:
    n = n_rev_day * 2 * math.pi / 86400.0
    return (MU_EARTH / n**2) ** (1.0 / 3.0)


def parse_tle_pair(l1: str, l2: str, name: str | None = None) -> dict:
    epoch = _epoch(int(l1[18:20]), float(l1[20:32]))
    n = float(l2[52:63])
    ecc = float("0." + l2[26:33].strip())
    a = mean_motion_to_sma(n)
    return {
        "name": name,
        "norad_id": int(l1[2:7]),
        "epoch": epoch,
        "bstar": _exp_field(l1[53:61]),
        "inclination_deg": float(l2[8:16]),
        "raan_deg": float(l2[17:25]),
        "eccentricity": ecc,
        "arg_perigee_deg": float(l2[34:42]),
        "mean_anomaly_deg": float(l2[43:51]),
        "mean_motion_rev_day": n,
        "sma_km": a,
        "perigee_alt_km": a * (1 - ecc) - R_EARTH,
        "apogee_alt_km": a * (1 + ecc) - R_EARTH,
        "line1": l1,
        "line2": l2,
    }


def parse_tle_text(text: str, strict: bool = True) -> pd.DataFrame:
    """Parse a block of TLE text (2LE or 3LE). Lines failing checksum are skipped
    when strict=True. Returns a DataFrame sorted by epoch."""
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    records, skipped = [], 0
    name = None
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("1 ") and i + 1 < len(lines) and lines[i + 1].startswith("2 "):
            l1, l2 = ln, lines[i + 1]
            if strict and not (_valid(l1) and _valid(l2)):
                skipped += 1
            else:
                try:
                    records.append(parse_tle_pair(l1, l2, name))
                except (ValueError, IndexError):
                    skipped += 1
            name = None
            i += 2
        else:
            name = ln[2:].strip() if ln.startswith("0 ") else ln.strip()
            i += 1
    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError("No valid TLEs found in input.")
    df = df.sort_values("epoch").reset_index(drop=True)
    df.attrs["skipped"] = skipped
    return df


def load_tle_file(path: str, strict: bool = True) -> pd.DataFrame:
    with open(path, encoding="utf-8", errors="replace") as f:
        return parse_tle_text(f.read(), strict=strict)


# ---------- writing (used by the synthetic generator) ----------

def _fmt_exp(x: float) -> str:
    """Format a value into the 8-char TLE exponent field, e.g. ' 12345-4'."""
    if x == 0:
        return " 00000-0"
    sign = "-" if x < 0 else " "
    x = abs(x)
    exp = math.floor(math.log10(x)) + 1
    mant = round(x / 10**exp * 1e5)
    if mant >= 100000:
        mant //= 10
        exp += 1
    exp_sign = "-" if exp < 0 else "+"
    return f"{sign}{mant:05d}{exp_sign}{abs(exp)}"


def format_tle(norad_id: int, epoch: datetime, inc: float, raan: float, ecc: float,
               argp: float, mean_anom: float, n: float, bstar: float = 0.0,
               ndot: float = 0.0, intl: str = "00000A", elnum: int = 999,
               revnum: int = 0) -> tuple[str, str]:
    start = datetime(epoch.year, 1, 1, tzinfo=timezone.utc)
    day = (epoch - start).total_seconds() / 86400.0 + 1
    ndot_s = f"{ndot:.8f}".replace("0.", ".", 1)
    ndot_s = (ndot_s if ndot_s.startswith("-") else " " + ndot_s)[:10].rjust(10)
    l1 = (f"1 {norad_id:05d}U {intl:<8} {epoch.year % 100:02d}{day:012.8f} "
          f"{ndot_s} {_fmt_exp(0.0)} {_fmt_exp(bstar)} 0 {elnum % 10000:4d}")
    ecc_s = f"{ecc:.7f}"[2:]
    l2 = (f"2 {norad_id:05d} {inc % 180:8.4f} {raan % 360:8.4f} {ecc_s} "
          f"{argp % 360:8.4f} {mean_anom % 360:8.4f} {n:11.8f}{revnum % 100000:5d}")
    return l1 + str(checksum(l1)), l2 + str(checksum(l2))
