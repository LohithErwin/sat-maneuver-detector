"""Download TLE history.

Space-Track.org (free account) has the full historical TLE archive via the
`gp_history` class. CelesTrak only serves the *current* element set, so it is
useful for a quick check but not for building a history.

Please respect Space-Track's usage policy: keep requests well under
30 per minute / 300 per hour, and cache what you download (this module writes
to data/ and re-uses the file unless you pass refresh=True).
"""
from __future__ import annotations

import os
from datetime import date

import requests

ST_BASE = "https://www.space-track.org"


class SpaceTrack:
    def __init__(self, user: str | None = None, password: str | None = None):
        self.user = user or os.environ.get("SPACETRACK_USER")
        self.password = password or os.environ.get("SPACETRACK_PASS")
        if not (self.user and self.password):
            raise ValueError("Set SPACETRACK_USER and SPACETRACK_PASS (or pass them in).")
        self.s = requests.Session()

    def __enter__(self):
        r = self.s.post(f"{ST_BASE}/ajaxauth/login",
                        data={"identity": self.user, "password": self.password}, timeout=30)
        r.raise_for_status()
        if "Failed" in r.text:
            raise PermissionError("Space-Track login failed: check username/password.")
        return self

    def __exit__(self, *exc):
        try:
            self.s.get(f"{ST_BASE}/ajaxauth/logout", timeout=10)
        finally:
            self.s.close()

    def _get(self, path: str) -> requests.Response:
        r = self.s.get(f"{ST_BASE}/basicspacedata/query/{path}", timeout=120)
        r.raise_for_status()
        return r

    def tle_history(self, norad_id: int, start: str, end: str | None = None) -> str:
        end = end or date.today().isoformat()
        return self._get(f"class/gp_history/NORAD_CAT_ID/{norad_id}/EPOCH/{start}--{end}"
                         f"/orderby/EPOCH asc/format/3le").text

    def search(self, name_fragment: str, limit: int = 50) -> list[dict]:
        """Find satellites by name, e.g. search('CARTOSAT') or search('IRNSS')."""
        return self._get(f"class/satcat/SATNAME/~~{name_fragment.upper()}"
                         f"/orderby/LAUNCH desc/limit/{limit}/format/json").json()


def fetch_history(norad_id: int, start: str, end: str | None = None,
                  cache_dir: str = "data", refresh: bool = False) -> str:
    """Download (or load cached) TLE history; returns the cache file path."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{norad_id}_{start}_{end or 'now'}.tle")
    if os.path.exists(path) and not refresh:
        return path
    with SpaceTrack() as st:
        text = st.tle_history(norad_id, start, end)
    if not text.strip():
        raise ValueError(f"No TLEs returned for NORAD {norad_id} in that range.")
    with open(path, "w") as f:
        f.write(text)
    return path


def celestrak_latest(norad_id: int) -> str:
    r = requests.get("https://celestrak.org/NORAD/elements/gp.php",
                     params={"CATNR": norad_id, "FORMAT": "TLE"}, timeout=30)
    r.raise_for_status()
    return r.text
