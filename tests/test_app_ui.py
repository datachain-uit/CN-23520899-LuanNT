"""Giao diện A / B / C (app/ui, thiết kế app/ui/DESIGN.md): font, CSS, matplotlib, thành phần, chạy app theo phong cách."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
UI = REPO / "app" / "ui"
sys.path.insert(0, str(REPO))

VI = "ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹĂÂĐÊÔƠƯ"
GREEK = "μσαγπΔ"


def test_font_coverage():
    from fontTools.ttLib import TTFont
    d = UI / "fonts"
    for w in (400, 500, 600, 700):
        cmap = TTFont(d / f"BeVietnamPro-{w}.ttf").getBestCmap()
        missing = [ch for ch in VI + "ABCabc0123456789" if ord(ch) not in cmap]
        assert not missing, (w, missing)
    for w in (400, 600):
        cmap = TTFont(d / f"InterGreek-{w}.ttf").getBestCmap()
        assert all(ord(ch) in cmap for ch in GREEK + "₂±×")
    for w in (400, 500):
        assert all(ord(ch) in TTFont(d / f"JetBrainsMono-{w}.ttf").getBestCmap() for ch in "GSM_0123456789e-.")
    assert all(ord(ch) in TTFont(d / "SourceSerif4-600.ttf").getBestCmap() for ch in VI)
    assert (d / "OFL.txt").read_text(encoding="utf-8").upper().count("SIL OPEN FONT LICENSE") >= 4
