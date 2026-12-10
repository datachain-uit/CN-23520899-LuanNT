"""Giao diện A · Atlas / B · Journal / C · Lab dashboard (thiết kế: app/ui/DESIGN.md).

Token của ba phong cách → CSS (font tự lưu nhúng base64, không cần mạng) chèn bằng st.html, rcParams matplotlib, và vài
thành phần HTML nhỏ. Mặc định C; tham số URL `giaodien` ∈ {a, b, c}.
"""

from __future__ import annotations

import base64
import html as _html
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from cycler import cycler

HERE = Path(__file__).resolve().parent
FONTS = HERE / "fonts"
DEFAULT = "c"

# Tên family trong CSS cho từng tệp font (family trong fonts.json → tên dùng ở CSS)
CSS_FAMILY = {"BeVietnamPro": "Be Vietnam Pro", "JetBrainsMono": "JetBrains Mono", "SourceSerif4": "Source Serif 4",
              "InterGreek": "Inter Greek"}
# Tên family mà matplotlib đọc từ tệp .ttf (bảng name của font)
MPL_FAMILY = ["Be Vietnam Pro", "Inter"]


@dataclass(frozen=True)
class Theme:
    key: str
    label: str
    accent: str        # màu nhấn giao diện
    series1: str       # chuỗi 1: MVP, "sau"
    series2: str       # chuỗi 2: target-only
    gray: str          # "trước", chuỗi phụ
    text: str
    muted: str
    bg: str            # nền vùng nội dung
    surface: str       # nền thẻ / khối
    sidebar: str
    border: str
    heading_font: str


THEMES: dict[str, Theme] = {
    "a": Theme("a", "A · Atlas", "#0f7c85", "#00939e", "#e8590c", "#98a2b3", "#1f2a30", "#5b6b72",
               "#ffffff", "#ffffff", "#f3f7f8", "#dbe6e8", "'Be Vietnam Pro'"),
    "b": Theme("b", "B · Journal", "#1d3557", "#2f5c9e", "#c8553d", "#98a2b3", "#1d2433", "#5f6470",
               "#fbfbf8", "#fbfbf8", "#f5f4ef", "#e5e3dc", "'Source Serif 4'"),
    "c": Theme("c", "C · Lab dashboard", "#4338ca", "#4338ca", "#e8590c", "#98a2b3", "#101828", "#667085",
               "#f5f6fa", "#ffffff", "#ffffff", "#e4e7ee", "'Be Vietnam Pro'"),
}


def theme_from_query(value: str | None) -> str:
    """Giá trị tham số `giaodien` → khoá phong cách; chỉ 'a', 'b', 'c' (chữ thường) hợp lệ, còn lại → C."""
    return value if value in THEMES else DEFAULT


@lru_cache(maxsize=1)
def _font_faces() -> str:
    files = json.loads((FONTS / "fonts.json").read_text(encoding="utf-8"))["files"]
    out = []
    for f in files:
        data = base64.b64encode((FONTS / f["woff"]).read_bytes()).decode("ascii")
        out.append(f"@font-face{{font-family:'{CSS_FAMILY[f['family']]}';font-style:normal;font-weight:{f['weight']};"
                   f"font-display:swap;src:url(data:font/woff;base64,{data}) format('woff')}}")
    return "\n".join(out)


def _vars(t: Theme) -> str:
    return (f":root{{--accent:{t.accent};--series1:{t.series1};--series2:{t.series2};--gray:{t.gray};--text:{t.text};"
            f"--muted:{t.muted};--bg:{t.bg};--surface:{t.surface};--sidebar:{t.sidebar};--border:{t.border};"
            f"--heading-font:{t.heading_font},'Be Vietnam Pro','Inter Greek',sans-serif;"
            f"--body-font:'Be Vietnam Pro','Inter Greek',sans-serif;--mono-font:'JetBrains Mono',ui-monospace,monospace}}")


@lru_cache(maxsize=3)
def css(key: str) -> str:
    """CSS đầy đủ của một phong cách: @font-face nhúng, biến màu, base.css, <key>.css."""
    t = THEMES[theme_from_query(key)]
    rules = "\n".join(f.read_text(encoding="utf-8") for f in (HERE / "themes" / "base.css", HERE / "themes" / f"{t.key}.css"))
    return "\n".join([_font_faces(), _vars(t), _expand_active(rules)])


def _active_alternatives() -> list[str]:
    """Ô của thanh bước được tô khi neo của nó là :target (bấm vào ô); chưa bấm ô nào thì tô ô 1."""
    alts = [f'.stApp:has(#buoc-{i}:target) .ui-step[href="#buoc-{i}"]' for i in range(1, len(STEPS) + 1)]
    return alts + ['.stApp:not(:has([id^="buoc-"]:target)) .ui-step[href="#buoc-1"]']


def _expand_active(text: str) -> str:
    """Mỗi bộ chọn có `.ui-step.is-active` được nhân thêm các bộ chọn :target tương ứng (CSS thuần, không cần JS)."""
    import re

    def fix(m):
        sels = []
        for sel in m.group(1).split(","):
            sels.append(sel)
            if ".ui-step.is-active" in sel:
                pre, post = sel.split(".ui-step.is-active", 1)
                sels += [f"{pre.strip()} {a}{post}".strip() if pre.strip() else f"{a}{post}" for a in _active_alternatives()]
        return ",".join(sels) + "{"
    return re.sub(r"([^{}]+)\{", fix, text)


_registered = False


def _register_fonts() -> None:
    global _registered
    if _registered:
        return
    from matplotlib import font_manager
    for ttf in sorted(FONTS.glob("*.ttf")):
        font_manager.fontManager.addfont(str(ttf))
    _registered = True


def mpl_style(key: str) -> dict:
    """rcParams cho hình matplotlib theo phong cách (font tự lưu, màu chữ, lưới nhạt, chuỗi 1–2)."""
    _register_fonts()
    t = THEMES[theme_from_query(key)]
    return {
        "font.family": MPL_FAMILY, "font.size": 9,
        "text.color": t.text, "axes.labelcolor": t.text, "xtick.color": t.muted, "ytick.color": t.muted,
        "axes.edgecolor": t.border, "axes.linewidth": 0.8, "axes.facecolor": t.surface, "figure.facecolor": t.surface,
        "savefig.facecolor": t.surface, "axes.grid": True, "grid.color": t.border, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.grid.axis": "y",
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 4, "ytick.major.pad": 4, "axes.titleweight": 600, "axes.titlesize": 9.5,
        "axes.prop_cycle": cycler(color=[t.series1, t.series2, t.gray]),
        "lines.linewidth": 2.0, "lines.markersize": 5, "legend.frameon": False, "legend.fontsize": 8,
    }


def apply(st, key: str) -> None:
    """Chèn CSS của phong cách vào trang và đặt rcParams matplotlib."""
    import matplotlib
    st.html(f"<style>{css(key)}</style>")
    matplotlib.rcParams.update(mpl_style(key))


def esc(text: str) -> str:
    return _html.escape(str(text))


# ------------------------------------------------------------------------------------------------ thành phần HTML
BADGE_ICONS = {"ok": "check_circle", "warn": "warning", "err": "error", "info": "info"}
STEPS = (("①", "CEL", "description"), ("②", "CDF", "grid_on"), ("③", "Nền", "blur_on"), ("④", "Phân vị", "equalizer"),
         ("⑤", "Polish", "tune"), ("⑥", "Gen", "genetics"), ("⑦⑧", "Dự đoán", "insights"))
PAGE_ICONS = (":material/bar_chart:", ":material/replay:", ":material/person_search:", ":material/biotech:")


def icon(name: str) -> str:
    return f'<span class="ms">{esc(name)}</span>'


def badge(text: str, kind: str = "ok") -> str:
    """Huy hiệu trạng thái: luôn icon + chữ (không chỉ dựa vào màu)."""
    if kind not in BADGE_ICONS:
        raise ValueError(f"kind phải thuộc {sorted(BADGE_ICONS)}, nhận {kind!r}")
    return f'<span class="ui-badge ui-badge--{kind}">{icon(BADGE_ICONS[kind])}{esc(text)}</span>'


def anchor(i: int) -> str:
    return f'<div id="buoc-{int(i)}"></div>'


def stepper(active: int | None = None) -> str:
    """Thanh quy trình 7 ô của trang 4; mỗi ô là liên kết tới neo #buoc-<i> của công đoạn."""
    cells = []
    for i, (mark, name, ic) in enumerate(STEPS, start=1):
        cls = "ui-step is-active" if i == active else "ui-step"
        cells.append(f'<a class="{cls}" href="#buoc-{i}" target="_self">{icon(ic)}<span class="ui-step-l"><b>{mark}</b> {esc(name)}</span></a>')
    return f'<nav class="ui-stepper">{"".join(cells)}</nav>'


def num(x, nd: int = 2) -> str:
    """Số kiểu Việt: dấu phẩy thập phân, dấu chấm phân nhóm nghìn (56,50; 1.354.896)."""
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return f"{x:,}".replace(",", ".")
    return f"{float(x):,.{nd}f}".replace(",", " ").replace(".", ",").replace(" ", ".")


def card_title(title: str, badge_html: str = "") -> str:
    """Tiêu đề thẻ: tên công đoạn bên trái, huy hiệu kiểm bên phải."""
    return f'<div class="ui-card-head"><h4>{esc(title)}</h4>{badge_html}</div>'


def label_lines(ax, where: str = "peak") -> None:
    """Ghi tên đường ngay trên đường thay cho hộp chú thích. where="peak": đường 1 ghi bên trái đỉnh,
    đường 2 ghi ở sườn phải; where="end": ghi ở điểm cuối."""
    import numpy as np
    lines = [ln for ln in ax.get_lines() if not ln.get_label().startswith("_") and len(ln.get_xdata()) > 1
             and ln.get_transform() == ax.transData]
    for i, ln in enumerate(lines):
        x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
        if where == "end":
            xy, off, ha = ((x[-1], y[-1]), (6, 0), "left") if i % 2 == 0 else ((x[0], y[0]), (-6, 0), "right")
        else:
            j = int(np.nanargmax(y))
            if i == 2:
                k = j + int(np.nanargmin(np.abs(y[j:] - 0.2 * y[j])))
                xy, off, ha = (x[k], y[k]), (6, -6), "left"
            elif i % 2 == 0:
                xy, off, ha = (x[j], y[j]), (-6, 2), "right"
            else:
                k = j + int(np.nanargmin(np.abs(y[j:] - 0.5 * y[j])))
                xy, off, ha = (x[k], y[k]), (6, 4), "left"
        ax.annotate(ln.get_label(), xy, xytext=off, textcoords="offset points", ha=ha, va="center",
                    fontsize=8, color=ln.get_color())
    if ax.get_legend():
        ax.get_legend().remove()
    if where == "end":
        ax.margins(x=0.15)


def vn_axis(ax, x: int | None = 1, y: int | None = None) -> None:
    """Số trên trục theo kiểu Việt (dấu phẩy thập phân, dấu chấm nghìn); None = giữ nguyên trục đó."""
    if x is not None:
        ax.xaxis.set_major_formatter(lambda v, _: num(int(round(v))) if x == 0 else num(v, x))
    if y is not None:
        ax.yaxis.set_major_formatter(lambda v, _: num(int(round(v))) if y == 0 else num(v, y))


def header(title: str, sub: str) -> str:
    return f'<div class="ui-header"><h1>{esc(title)}</h1><div class="ui-sub">{esc(sub)}</div></div>'


def brand() -> str:
    return (f'<div class="ui-brand">{icon("genetics")}MVP · RQ2</div>'
            '<div class="ui-brand-sub">Phân loại LUAD/LUSC khi tập huấn luyện đích ít mẫu</div>')


def keybox(rows: list[tuple[str, str]]) -> str:
    body = "<br>".join(f"{esc(k)} <b>{esc(v)}</b>" for k, v in rows)
    return f'<div class="ui-keybox"><div class="ui-k">Khoá đang xem</div>{body}</div>'


def current() -> str:
    """Phong cách hiện hành: session_state, nếu chưa có thì tham số URL `giaodien`, mặc định C."""
    import streamlit as st
    key = st.session_state.get("giaodien")
    if key not in THEMES:
        key = theme_from_query(st.query_params.get("giaodien"))
        st.session_state["giaodien"] = key
    return key


def theme_switcher(st, current_key: str) -> str:
    """Nút icon bảng màu mở menu A / B / C; chọn → ghi session_state và URL rồi chạy lại trang."""
    with st.popover(":material/palette:", help="Đổi giao diện: A · Atlas, B · Journal, C · Lab dashboard"):
        for k, t in THEMES.items():
            if st.button(t.label, key=f"giaodien_{k}", type="primary" if k == current_key else "secondary",
                         use_container_width=True):
                st.session_state["giaodien"] = k
                st.query_params["giaodien"] = k
                st.rerun()
    return current_key
