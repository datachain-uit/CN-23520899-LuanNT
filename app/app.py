"""Ứng dụng minh hoạ kết quả RQ2 (QĐ339). Chạy từ gốc kho:  python -m streamlit run app/app.py

Cần KLTN_DATA_ROOT (dữ liệu đã xử lý, bản chia) và KLTN_RQ2_RESULTS (zip hoặc thư mục RQ2_mvp đã khoá); xem README, mục Demo.
"""

from __future__ import annotations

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
_head, _switch = st.columns([14, 1], vertical_alignment="center")
_head.html(ui.header("MVP so với target-only trên tập huấn luyện ít mẫu", "Phân loại LUAD/LUSC khi tập huấn luyện đích ít mẫu · minh hoạ RQ2"))
with _switch:
    ui.theme_switcher(st, theme)
st.warning(core.DISCLAIMER, icon=":material/info:")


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
    st.header("Khoá")
    cohort = st.selectbox("Cohort đích", core.COHORTS, index=_pick(core.COHORTS, "cohort"))
    per = data[cohort][0]
    levels = [n for n in core.N_T_LEVELS if n in set(per.n_t)]
    n_t = st.selectbox("n_T (mẫu mỗi lớp)", levels, index=_pick(levels, "n_t"))
    k = st.selectbox("k (số gen)", core.K_GRID, index=_pick(core.K_GRID, "k"))
    splits, subsets = sorted(int(v) for v in per.split.unique()), sorted(int(v) for v in per.subset.unique())
    split = st.selectbox("Lần chia (thẻ 2, 3)", splits, index=_pick(splits, "split"))
    subset = st.selectbox("Tập con (thẻ 2, 3)", subsets, index=_pick(subsets, "subset"))
    page = st.radio("Trang", PAGES, index=_pick(["1", "2", "3", "4"], "trang"),
                    format_func=lambda p: f"{ui.PAGE_ICONS[PAGES.index(p)]} {p}")
    if st.button("Chạy lại", type="primary") or (q.get("chay") == "1" and "key" not in st.session_state):
        st.session_state["key"] = (cohort, int(split), int(subset), n_t, int(k))
    _k = st.session_state.get("key")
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

if page == PAGES[3]:
    try:
        cel_page.render(st)
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Trang 4 không chạy được: {exc}")

elif page == PAGES[0]:
    st.subheader(f"{cohort.upper()}, n_T = {n_t}, k = {k}: AUROC trung bình qua 20 lần chạy (5 lần chia × 4 tập con)")
    st.caption("Đọc từ rq2_mvp_per_run.csv của kết quả đã khoá, không tính lại.")
    tab = core.summary_table(per, n_t, k)
    tab = tab.rename(columns={"auroc_mean": "AUROC trung bình", "auroc_sd": "Độ lệch chuẩn", "n_runs": "Số lần chạy"})
    st.dataframe(tab[["nhánh", "AUROC trung bình", "Độ lệch chuẩn", "Số lần chạy"]].style.format(
        {"AUROC trung bình": "{:.3f}", "Độ lệch chuẩn": "{:.3f}"}), hide_index=True)
    st.subheader("Δ = MVP − target-only theo n_T (trung bình theo k ∈ {2, 3, 5}; các ô của Bảng 5.12)")
    kav = pd.concat([core.k_avg_table(data[c][0], c) for c in core.COHORTS], ignore_index=True)
    kav = kav[kav.n_t.isin(core.N_T_LEVELS)]
    left, right = st.columns([3, 2])
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    for c, g in sorted(kav.groupby("cohort"), key=lambda cg: cg[0] == cohort):   # cohort đang chọn vẽ sau cùng (nằm trên)
        g = g.sort_values("n_t", key=lambda v: v.astype(int))
        x, y = g.n_t.astype(int).to_numpy(), g.delta.to_numpy()
        on = c == cohort
        ax.plot(x, y, marker="o", color=T.series1 if on else T.gray, lw=2.2 if on else 1.2, ms=6 if on else 4, zorder=3 if on else 2)
        ax.annotate(c.upper(), (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8,
                    color=T.text if on else T.muted, fontweight=600 if on else 400)
    ax.axhline(0, color=T.muted, lw=0.8, zorder=1)
    ax.set_xticks([5, 10, 20]); ax.set_xlim(4, 24); ax.set_xlabel("n_T (mẫu mỗi lớp)"); ax.set_ylabel("Δ AUROC (MVP − target-only)")
    fig.tight_layout()
    left.pyplot(fig)
    plt.close(fig)
    own = kav[kav.cohort == cohort].rename(columns={"auroc_mvp_mean": "MVP", "auroc_ref_mean": "Target-only", "delta": "Δ"})
    right.dataframe(own[["n_t", "MVP", "Target-only", "Δ"]].style.format({c: "{:.3f}" for c in ("MVP", "Target-only", "Δ")}), hide_index=True)

elif run is None:
    st.info("Chọn khoá ở thanh bên rồi bấm Chạy lại.")

elif page == PAGES[1]:
    st.subheader("Chạy lại một lần chạy: target-only và MVP trên cùng L_T")
    st.caption(f"Khoá: {key[0]}, lần chia {key[1]}, tập con {key[2]}, n_T = {key[3]}, k = {key[4]}. γ do M5 chọn: {run.gamma:g}. "
               "Gọi run_arms của scripts/run_rq2_mvp.py; AUROC trên Te_T.")
    cols = st.columns(2)
    for col, arm in zip(cols, ("target_only", "mvp")):
        auc = float(run.per_run.loc[run.per_run.arm == arm, "auroc"].iloc[0])
        col.metric(core.ARM_LABELS[arm], f"AUROC {auc:.3f}")
        p = run.panels[arm].copy()
        p["π_j"] = p.pop("pi_source").map(lambda v: "ngoài 5.000 gen" if pd.isna(v) else f"{v:.2f}")
        p["w_j"] = p.pop("w").map(lambda v: f"{v:.3f}")
        p["chung hai panel"] = p.pop("in_both")
        col.dataframe(p, hide_index=True)

else:
    st.subheader("Dự đoán theo bệnh nhân của Te_T")
    st.caption(f"Khoá: {key[0]}, lần chia {key[1]}, tập con {key[2]}, n_T = {key[3]}, k = {key[4]}.")
    ids = run.scores.sample_id.astype(str).tolist()
    sid = st.selectbox("Bệnh nhân trong Te_T", ids, index=_pick(ids, "benh_nhan"))
    info, genes = core.patient_table(run, sid)
    c1, c2, c3 = st.columns(3)
    c1.metric("Nhãn thật", info["nhãn thật"])
    c2.metric("P(LUSC) target-only", f"{info['p_LUSC_target_only']:.3f}")
    c3.metric("P(LUSC) MVP", f"{info['p_LUSC_mvp']:.3f}")
    st.caption("z = (x − trung bình L_T) / độ lệch chuẩn L_T của từng gen trong panel.")
    cols = st.columns(2)
    for col, arm in zip(cols, ("target_only", "mvp")):
        g = genes[genes["nhánh"] == core.ARM_LABELS[arm]][["gene", "z"]]
        col.markdown(f"**{core.ARM_LABELS[arm]}**")
        col.dataframe(g.style.format({"z": "{:.2f}"}), hide_index=True)
