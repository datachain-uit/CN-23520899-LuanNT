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


def test_theme_from_query():
    from app import ui
    assert ui.theme_from_query(None) == "c"
    assert [ui.theme_from_query(v) for v in ("a", "b", "c")] == ["a", "b", "c"]
    assert ui.theme_from_query("zz") == "c" and ui.theme_from_query("A") == "c"


def test_css_per_theme():
    from app import ui
    for k, accent in (("a", "#0f7c85"), ("b", "#1d3557"), ("c", "#4338ca")):
        s = ui.css(k)
        assert accent in s and "@font-face" in s and "Be Vietnam Pro" in s and "base64," in s


def test_css_has_no_remote_urls():
    import re
    from app import ui
    for k in ("a", "b", "c"):
        s = ui.css(k)
        assert not re.search(r"url\(\s*['\"]?https?:", s) and "@import" not in s


def test_mpl_style():
    from app import ui
    r = ui.mpl_style("b")
    assert r["font.family"][0] == "Be Vietnam Pro"
    assert [c["color"] for c in r["axes.prop_cycle"]][:2] == ["#2f5c9e", "#c8553d"]
    import matplotlib.font_manager as fm
    assert "Be Vietnam Pro" in {f.name for f in fm.fontManager.ttflist}


def test_badge_has_icon_and_text():
    from app import ui
    h = ui.badge("khớp affy::rma", "ok")
    assert "check_circle" in h and "khớp affy::rma" in h and "ui-badge--ok" in h
    with pytest.raises(ValueError):
        ui.badge("x", "green")


def test_steps_table():
    from app import ui
    assert [m for m, _, _ in ui.STEPS] == ["①", "②", "③", "④", "⑤", "⑥", "⑦⑧"]


def test_header_escapes():
    from app import ui
    assert "&lt;b&gt;" in ui.header("<b>", "x")


def _need_real():
    if not (os.environ.get("KLTN_DATA_ROOT") and os.environ.get("KLTN_RQ2_RESULTS")):
        pytest.skip("cần KLTN_DATA_ROOT và KLTN_RQ2_RESULTS")


@pytest.mark.parametrize("page", ["1", "2", "3"])
def test_app_each_theme_runs(page):
    _need_real()
    pytest.importorskip("streamlit", reason="cần streamlit (requirements-app.txt)")
    from streamlit.testing.v1 import AppTest
    from app import core
    metrics = {}
    for theme in ("a", "c", "zz"):
        at = AppTest.from_file(str(REPO / "app" / "app.py"), default_timeout=300)
        for k, v in {"cohort": "gse37745", "n_t": "5", "k": "5", "split": "0", "subset": "0", "trang": page, "chay": "1",
                     "giaodien": theme, "ghichu": "1"}.items():
            at.query_params[k] = v
        at.run()
        assert not at.exception, at.exception
        assert at.warning[0].value == core.DISCLAIMER
        metrics[theme] = [(m.label, m.value) for m in at.metric]
    assert metrics["a"] == metrics["c"] == metrics["zz"]


def test_num_vietnamese():
    from app import ui
    assert ui.num(56.5) == "56,50" and ui.num(0.0018, 4) == "0,0018" and ui.num(1354896) == "1.354.896"
    assert ui.num(1234.5, 1) == "1.234,5"


def test_css_hides_deploy_and_styles_step_bar():
    from app import ui
    c = ui.css("b")
    assert "stAppDeployButton" in c and ".st-key-ui-steps" in c and "buoc-" not in c


def test_card_title_escapes_and_holds_badge():
    from app import ui
    h = ui.card_title("③ <x>", ui.badge("khớp", "ok"))
    assert "&lt;x&gt;" in h and "ui-badge--ok" in h and h.startswith('<div class="ui-card-head">')


@pytest.mark.parametrize("page", ["1", "4"])
def test_notes_hidden_by_default(page, monkeypatch):
    """Dải ghi chú vàng tạm ẩn mặc định; ?ghichu=1 (hoặc KLTN_GHI_CHU=1) hiện lại."""
    pytest.importorskip("streamlit", reason="cần streamlit (requirements-app.txt)")
    from streamlit.testing.v1 import AppTest
    monkeypatch.delenv("KLTN_GHI_CHU", raising=False)
    at = AppTest.from_file(str(REPO / "app" / "app.py"), default_timeout=600)
    at.query_params["trang"] = page
    at.run()
    assert not at.exception, at.exception
    assert len(at.warning) == 0
    at = AppTest.from_file(str(REPO / "app" / "app.py"), default_timeout=600)
    at.query_params["trang"] = page
    at.query_params["ghichu"] = "1"
    at.run()
    assert len(at.warning) == 1
