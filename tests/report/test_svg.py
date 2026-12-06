import xml.etree.ElementTree as ET

from llmbench.report.svg import PALETTE, grouped_bars, hbar_ci, percent


def test_percent_german():
    assert percent(0.1234) == "12,3 %"


def test_hbar_wellformed_and_none():
    s = hbar_ci([("a", 0.5, 0.4, 0.6), ("b", None, None, None), ("c", 0.9, None, None)])
    root = ET.fromstring(s)
    assert root.attrib["role"] == "img"
    assert "–" in s
    assert root.find("{http://www.w3.org/2000/svg}title") is not None
    assert s.count("<rect") == 2  # kein Balken für None


def test_hbar_escapes_label():
    s = hbar_ci([("<script>alert(1)</script>", 0.5, 0.4, 0.6)])
    assert "<script>" not in s
    ET.fromstring(s)


def test_grouped_bars():
    vals = {"x": {"m1": (0.5, 0.4, 0.6), "m2": None}, "y": {"m1": (None, None, None)}}
    s = grouped_bars(["x", "y<b>"], ["m1", "m2<script>"], vals)
    ET.fromstring(s)
    assert "<script>" not in s and "<b>" not in s
    assert "–" in s
    assert len(PALETTE) == 6
