"""Ứng dụng minh hoạ kết quả RQ2 (QĐ339). Chạy từ gốc kho:  python -m streamlit run app/app.py

Cần KLTN_DATA_ROOT (dữ liệu đã xử lý, bản chia) và KLTN_RQ2_RESULTS (zip hoặc thư mục RQ2_mvp đã khoá); xem README, mục Demo.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import core  # noqa: E402
from app import cel_page  # noqa: E402
from app import ui  # noqa: E402

st.set_page_config(page_title="MVP — minh hoạ RQ2", page_icon=":material/genetics:", layout="wide")
theme = ui.current()
ui.apply(st, theme)
T = ui.THEMES[theme]
_hdr = st.container()          # tiêu đề + cảnh báo của trang, điền khi đã biết trang đang xem


# Dải ghi chú vàng (giới hạn phạm vi) TẠM ẨN mặc định; ?ghichu=1 hoặc KLTN_GHI_CHU=1 để hiện lại.
SHOW_NOTES = st.query_params.get("ghichu") == "1" or os.environ.get("KLTN_GHI_CHU") == "1"


def head(title: str, sub: str, note: str = core.DISCLAIMER) -> None:
    """Tiêu đề riêng của trang, nút đổi giao diện ở góc phải, một dải cảnh báo."""
    with _hdr:
        left, right = st.columns([9, 1], vertical_alignment="center")
        left.html(ui.header(title, sub))
        with right:
            ui.theme_switcher(st, theme)
        if SHOW_NOTES:
            st.warning(note, icon=":material/info:")


@st.cache_data(show_spinner="Đọc kết quả đã khoá…")
def results():
    return core.load_results()


@st.cache_resource(show_spinner="Đọc dữ liệu cohort…")
def context(cohort: str):
    ctx = core.load_context(cohort)
    return ctx, core.load_pi(cohort, ctx[1])


@st.cache_data(show_spinner="Chạy lại target-only và MVP…")
def rerun(cohort: str, split: int, subset: int, n_t: str, k: int):
    ctx, pi = context(cohort)
    return core.rerun_key(cohort, split, subset, n_t, k, context=ctx, pi=pi)


try:
    data = results()
except (FileNotFoundError, ValueError) as exc:
    head("MVP so với target-only trên tập huấn luyện ít mẫu", "Phân loại LUAD/LUSC khi tập huấn luyện đích ít mẫu · minh hoạ RQ2")
    st.error(f"Không đọc được kết quả đã khoá: {exc}")
    st.stop()

PAGES = ("1. Kết quả", "2. Chạy lại một lần chạy", "3. Dự đoán theo bệnh nhân", "4. Từ tệp CEL đến dự đoán")
q = st.query_params           # tham số trên URL (tuỳ chọn) để mở thẳng một khoá, vd. ?cohort=gse37745&n_t=5&k=5&split=0&subset=0&trang=2&chay=1


def _pick(options, name, default=0):
    options = list(options)
    val = q.get(name)
    labels = [str(o) for o in options]
    return labels.index(val) if val in labels else default


with st.sidebar:
    st.html(ui.brand())
    page = st.radio("Trang", PAGES, index=_pick(["1", "2", "3", "4"], "trang"), label_visibility="collapsed",
                    format_func=lambda p: f"{ui.PAGE_ICONS[PAGES.index(p)]} {p.split('. ', 1)[1]}")
    _open = page in PAGES[1:3] and "key" not in st.session_state and q.get("chay") != "1"
    _box = st.expander("Khoá", icon=":material/tune:", expanded=_open)
    cohort = _box.selectbox("Cohort đích", core.COHORTS, index=_pick(core.COHORTS, "cohort"))
    per = data[cohort][0]
    levels = [n for n in core.N_T_LEVELS if n in set(per.n_t)]
    n_t = _box.selectbox("n_T (mẫu mỗi lớp)", levels, index=_pick(levels, "n_t"))
    k = _box.selectbox("k (số gen)", core.K_GRID, index=_pick(core.K_GRID, "k"))
    splits, subsets = sorted(int(v) for v in per.split.unique()), sorted(int(v) for v in per.subset.unique())
    split = _box.selectbox("Lần chia (trang 2, 3)", splits, index=_pick(splits, "split"))
    subset = _box.selectbox("Tập con (trang 2, 3)", subsets, index=_pick(subsets, "subset"))
    if _box.button("Chạy lại", type="primary", icon=":material/play_arrow:") or (q.get("chay") == "1" and "key" not in st.session_state):
        st.session_state["key"] = (cohort, int(split), int(subset), n_t, int(k))
    _k = st.session_state.get("key")
    if page == PAGES[3]:                       # trang 4 luôn dùng khoá demo cố định
        from app.cel import checks as _K
        _k = (_K.KEY[0], _K.KEY[1], _K.KEY[2], _K.KEY[3], _K.KEY[4])
    st.html(ui.keybox([("Cohort", (_k[0] if _k else cohort).upper()), ("Lần chia · tập con", f"{_k[1]} · {_k[2]}" if _k else "—"),
                       ("n_T · k", f"{_k[3]} · {_k[4]}" if _k else f"{n_t} · {k}")]))

key = st.session_state.get("key")
run = None
if key and page not in (PAGES[0], PAGES[3]):
    try:
        run = rerun(*key)
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Không chạy lại được: {exc}")
        st.stop()

KEY_SUB = (f"{key[0].upper()} · lần chia {key[1]} · tập con {key[2]} · n_T = {key[3]} · k = {key[4]}" if key else
           "chưa chọn khoá")
fmt3 = dict(precision=3, decimal=",", thousands=".")

if page == PAGES[3]:
    try:
        cel_page.render(st, head)
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Trang 4 không chạy được: {exc}")

elif page == PAGES[0]:
    head("Kết quả đã khoá", f"{cohort.upper()} · n_T = {n_t} · k = {k} · AUROC trung bình qua 20 lần chạy (5 lần chia × 4 tập con)")
    tab = core.summary_table(per, n_t, k)
    tab = tab.rename(columns={"auroc_mean": "AUROC trung bình", "auroc_sd": "Độ lệch chuẩn", "n_runs": "Số lần chạy"})
    with st.container(border=True, key="ui-card-p1a"):
        st.html(ui.card_title("AUROC theo nhánh", ui.badge("đọc từ kết quả đã khoá", "info")))
        st.dataframe(tab[["nhánh", "AUROC trung bình", "Độ lệch chuẩn", "Số lần chạy"]].style.format(**fmt3), hide_index=True)
        st.caption("Đọc từ rq2_mvp_per_run.csv của kết quả đã khoá, không tính lại.")
    kav = pd.concat([core.k_avg_table(data[c][0], c) for c in core.COHORTS], ignore_index=True)
    kav = kav[kav.n_t.isin(core.N_T_LEVELS)]
    card = st.container(border=True, key="ui-card-p1b")
    card.html(ui.card_title("Δ = MVP − target-only theo n_T"))
    left, right = card.columns([3, 2])
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    for c, g in sorted(kav.groupby("cohort"), key=lambda cg: cg[0] == cohort):   # cohort đang chọn vẽ sau cùng (nằm trên)
        g = g.sort_values("n_t", key=lambda v: v.astype(int))
        x, y = g.n_t.astype(int).to_numpy(), g.delta.to_numpy()
        on = c == cohort
        ax.plot(x, y, marker="o", color=T.series1 if on else T.gray, lw=2.2 if on else 1.2, ms=6 if on else 4, zorder=3 if on else 2)
        ax.annotate(c.upper(), (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8,
                    color=T.text if on else T.muted, fontweight=600 if on else 400)
    ax.axhline(0, color=T.muted, lw=0.8, zorder=1)
    ax.yaxis.set_major_formatter(lambda v, _: ui.num(v, 2))
    ax.set_xticks([5, 10, 20]); ax.set_xlim(4, 24); ax.set_xlabel("n_T (mẫu mỗi lớp)"); ax.set_ylabel("Δ AUROC (MVP − target-only)")
    fig.tight_layout()
    left.pyplot(fig)
    plt.close(fig)
    own = kav[kav.cohort == cohort].rename(columns={"auroc_mvp_mean": "MVP", "auroc_ref_mean": "Target-only", "delta": "Δ"})
    right.dataframe(own[["n_t", "MVP", "Target-only", "Δ"]].style.format(**fmt3), hide_index=True)
    card.caption("Trung bình theo k ∈ {2, 3, 5}; các ô của Bảng 5.12. Đường đậm là cohort đang chọn.")

elif run is None:
    head(page.split(". ", 1)[1], KEY_SUB)
    st.info("Mở mục Khoá ở thanh bên, chọn khoá rồi bấm Chạy lại.")

elif page == PAGES[1]:
    head("Chạy lại một lần chạy", f"{KEY_SUB} · γ do M5 chọn = {ui.num(run.gamma, 0) if float(run.gamma).is_integer() else ui.num(run.gamma, 2)}")
    cols = st.columns(2)
    for i, (col, arm) in enumerate(zip(cols, ("target_only", "mvp"))):
        auc = float(run.per_run.loc[run.per_run.arm == arm, "auroc"].iloc[0])
        col = col.container(border=True, key=f"ui-card-p2{i}")
        col.html(ui.card_title(core.ARM_LABELS[arm]))
        col.metric("Trên Te_T", f"AUROC {ui.num(auc, 3)}")
        p = run.panels[arm].copy()
        p["π_j"] = p.pop("pi_source").map(lambda v: "ngoài 5.000 gen" if pd.isna(v) else ui.num(v, 2))
        p["w_j"] = p.pop("w").map(lambda v: ui.num(v, 3))
        p["chung hai panel"] = p.pop("in_both")
        col.dataframe(p, hide_index=True)
    st.caption("Gọi run_arms của scripts/run_rq2_mvp.py trên cùng L_T; AUROC tính trên Te_T.")

else:
    ids = run.scores.sample_id.astype(str).tolist()
    sid = st.selectbox("Bệnh nhân trong Te_T", ids, index=_pick(ids, "benh_nhan"))
    info, genes = core.patient_table(run, sid)
    head("Dự đoán theo bệnh nhân", f"{KEY_SUB} · bệnh nhân {sid} · nhãn thật {info['nhãn thật']}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Nhãn thật", info["nhãn thật"])
    c2.metric("P(LUSC) target-only", ui.num(info["p_LUSC_target_only"], 3))
    c3.metric("P(LUSC) MVP", ui.num(info["p_LUSC_mvp"], 3))
    cols = st.columns(2)
    for i, (col, arm) in enumerate(zip(cols, ("target_only", "mvp"))):
        g = genes[genes["nhánh"] == core.ARM_LABELS[arm]][["gene", "z"]]
        col = col.container(border=True, key=f"ui-card-p3{i}")
        col.html(ui.card_title(f"z theo L_T · {core.ARM_LABELS[arm]}"))
        col.dataframe(g.style.format(precision=2, decimal=","), hide_index=True)
    st.caption("z = (x − trung bình L_T) / độ lệch chuẩn L_T của từng gen trong panel.")
