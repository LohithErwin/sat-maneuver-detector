"""Run with:  python -m pytest -q"""
from smd import DetectorConfig, parse_tle_text, run_pipeline
from smd.evaluate import score
from smd.synthetic import generate
from smd.tle import checksum, format_tle, parse_tle_text as parse

ISS = """ISS (ZARYA)
1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927
2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537"""


def test_parse_real_tle():
    r = parse(ISS).iloc[0]
    assert r["norad_id"] == 25544 and r["name"] == "ISS (ZARYA)"
    assert str(r["epoch"])[:10] == "2008-09-20"
    assert abs(r["inclination_deg"] - 51.6416) < 1e-9
    assert abs(r["eccentricity"] - 0.0006703) < 1e-12
    assert abs(r["bstar"] + 1.1606e-5) < 1e-12
    assert 340 < r["sma_km"] - 6378.137 < 360


def test_bad_checksum_skipped():
    bad = ISS.replace("2927", "2928")
    try:
        parse(bad)
        assert False, "should have raised"
    except ValueError:
        pass


def test_format_roundtrip():
    from datetime import datetime, timezone
    l1, l2 = format_tle(12345, datetime(2025, 3, 1, 6, tzinfo=timezone.utc), 97.4, 120, 0.0012,
                        90, 45, 15.2, bstar=2.5e-5)
    assert len(l1) == len(l2) == 69
    assert int(l1[-1]) == checksum(l1) and int(l2[-1]) == checksum(l2)
    r = parse(l1 + "\n" + l2).iloc[0]
    assert abs(r["mean_motion_rev_day"] - 15.2) < 1e-8 and abs(r["bstar"] - 2.5e-5) < 1e-10


def test_synthetic_detection_quality():
    for scen, min_recall in (("leo", 0.95), ("geo", 0.80)):
        text, truth = generate(scen, seed=3)
        el, iv, ev = run_pipeline(parse_tle_text(text), DetectorConfig())
        r = score(ev, truth)
        assert r["precision"] >= 0.9, (scen, r)
        assert r["recall"] >= min_recall, (scen, r)
        assert el["bad_tle"].sum() == 3
