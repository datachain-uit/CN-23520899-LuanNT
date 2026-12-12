"""Trang 4 của ứng dụng minh hoạ (QĐ344): từ tệp CEL đến dự đoán, khoá GSE37745 / lần chia 0 / tập con 0 / n_T = 5 / k = 5.

Hai nguồn: kết quả tính sẵn cho bệnh nhân Te_T (KLTN_CEL_RESULTS, sinh bởi app/cel/kaggle_cel_pipeline.ipynb) và tệp CEL tải
lên (cần Rscript và KLTN_CEL_REF). Công đoạn 0–5 do app/cel/rma_stages.R (affy, preprocessCore) tính; trang chỉ vẽ.
"""

from __future__ import annotations

import functools
import gzip
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                     # không cần giao diện; an toàn khi Streamlit chạy trang trong luồng phụ
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd

try:                                   # các hàm thuần (run_upload, r_available) vẫn dùng được khi không có streamlit
    from streamlit import cache_resource as st_cache_resource
except ImportError:                    # pragma: no cover
    def st_cache_resource(**_):
        return lambda f: f

from app import core
from app import ui
from app.cel import cel_core as CC
from app.cel import checks as K
from app.cel import stages_io as S

R_SCRIPT = Path(__file__).resolve().parent / "cel" / "rma_stages.R"
CEL_NOTE = ("Chức năng thử nghiệm: chưa đạt kiểm chấp nhận (h) đặt trước, hai bệnh nhân đổi nhãn tại ngưỡng 0,5; "
            "xác suất ở trang này không thay kết quả đã khoá. "
            "Chỉ GPL570 và GSE37745; tập tham chiếu là bệnh nhân của chính cohort; chưa đánh giá tệp CEL của phòng thí nghiệm "
            "khác; xác suất là đầu ra của mô hình, chưa hiệu chuẩn; không phải công cụ chẩn đoán.")
SOURCES = ("Bệnh nhân Te_T (tính sẵn)", "Tải tệp CEL (cần R)")


class CelInputError(ValueError):
    """Tệp tải lên không phải CEL của HG-U133 Plus 2.0."""


# ------------------------------------------------------------------------------------------------- tệp tải lên (đường A)
def _check_cel(data: bytes) -> None:
    head = gzip.decompress(data)[:65536] if data[:2] == b"\x1f\x8b" else data[:65536]
    is_v3 = head.startswith(b"[CEL]")
    is_v4 = head[:4] == (64).to_bytes(4, "little")
    is_calvin = head[:1] == b"\x3b"
    if not (is_v3 or is_v4 or is_calvin):
        raise CelInputError("tệp không phải định dạng CEL của Affymetrix (v3, v4 hoặc Command Console)")
    if b"HG-U133_Plus_2" not in head and "HG-U133_Plus_2".encode("utf-16-be") not in head:
        raise CelInputError("tệp CEL không phải của mảng HG-U133 Plus 2.0 (GPL570)")


R_PACKAGES = ("affy", "preprocessCore", "hgu133plus2cdf", "jsonlite")
R_INSTALL_ROOTS = tuple(Path(os.environ.get(v, "")) / "R" for v in ("ProgramFiles", "LOCALAPPDATA") if os.environ.get(v))


def _r_version_key(p: Path):
    return tuple(int(x) for x in p.parents[1].name.removeprefix("R-").split(".") if x.isdigit())


def rscript() -> str | None:
    """KLTN_RSCRIPT, rồi Rscript trên PATH, rồi bản R mới nhất trong thư mục cài đặt (trình cài R trên Windows
    không thêm bin vào PATH)."""
    if os.environ.get("KLTN_RSCRIPT"):
        return os.environ["KLTN_RSCRIPT"]
    hit = shutil.which("Rscript")
    if hit:
        return hit
    found = [p for root in R_INSTALL_ROOTS for p in root.glob("R-*/bin/Rscript.exe")]
    return str(max(found, key=_r_version_key)) if found else None


@functools.lru_cache(maxsize=8)
def _missing_r_packages(exe: str, libs: str) -> tuple[str, ...]:
    """Gói R còn thiếu (libs = R_LIBS_USER lúc hỏi, để đổi biến thì hỏi lại)."""
    code = f"cat(Filter(function(p) !requireNamespace(p, quietly=TRUE), c({','.join(repr(p) for p in R_PACKAGES)})))"
    try:
        r = subprocess.run([exe, "-e", code], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return R_PACKAGES
    return tuple(r.stdout.split()) if r.returncode == 0 else R_PACKAGES


def r_available() -> tuple[bool, str]:
    exe = rscript()
    if exe is None:
        return False, "không tìm thấy Rscript (cài R, hoặc đặt KLTN_RSCRIPT trỏ tới Rscript.exe)"
    ref = os.environ.get("KLTN_CEL_REF")
    if not ref or not any(p.name.upper().endswith((".CEL", ".CEL.GZ")) for p in Path(ref).glob("*")):
        return False, "KLTN_CEL_REF chưa trỏ tới thư mục tệp CEL tham chiếu (139 mảng GSE37745 ngoài Te_T)"
    missing = _missing_r_packages(exe, os.environ.get("R_LIBS_USER", ""))
    if missing:
        return False, (f"R ({exe}) thiếu gói {', '.join(missing)}; cài gói hoặc đặt R_LIBS_USER trỏ tới thư viện "
                       "đã cài các gói này")
    return True, ""


def run_upload(cel_bytes: bytes, ref_dir: Path, detail_probesets: list[str], timeout_s: int = 900) -> S.CelStages:
    """Kiểm tệp, chạy rma_stages.R với tập tham chiếu trong thư mục tạm, trả CelStages của tệp mới."""
    _check_cel(cel_bytes)
    refs = sorted(str(p) for p in Path(ref_dir).glob("*") if p.name.upper().endswith((".CEL", ".CEL.GZ")))
    if not refs:
        raise RuntimeError(f"{ref_dir}: không có tệp CEL tham chiếu")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        new = tmp / ("upload.CEL.gz" if cel_bytes[:2] == b"\x1f\x8b" else "upload.CEL")
        new.write_bytes(cel_bytes)
        (tmp / "ref.txt").write_text("\n".join(refs), encoding="utf-8")
        (tmp / "detail.txt").write_text("\n".join(detail_probesets), encoding="utf-8")
        try:
            r = subprocess.run([rscript() or "Rscript", str(R_SCRIPT), "--new", str(new), "--ref-list", str(tmp / "ref.txt"), "--out", str(tmp / "out"),
                                "--detail", str(tmp / "detail.txt")], capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"Rscript chạy quá {timeout_s // 60} phút") from exc
        if r.returncode != 0:
            tail = "\n".join(r.stderr.splitlines()[-20:])
            raise RuntimeError(f"Rscript dừng với mã {r.returncode}:\n{tail}")
        st = S.read_stage_dir(tmp / "out")
    st.meta["sha256_cel"] = hashlib.sha256(cel_bytes).hexdigest()
    st.meta["sample"] = "tệp tải lên"
    return st


# ------------------------------------------------------------------------------------------------- hình
def _fig(w=5.0, h=2.6):
    fig, ax = plt.subplots(figsize=(w, h))
    return fig, ax


def _T():
    return ui.THEMES[ui.current()]


def _hist(ax, hist: pd.DataFrame, stage: str, label: str, color: str, ref: bool = False):
    h = hist[hist.stage == stage]
    if h.empty:
        return
    mid = (h.bin_left + h.bin_right) / 2
    total = h["count"].sum() or 1.0
    ax.plot(mid, h["count"] / total, color=color, lw=1.6, label=label)
    if ref:
        rt = h.ref_count.sum() or 1.0
        ax.plot(mid, h.ref_count / rt, color=_T().gray, lw=1, ls="--", label="tham chiếu (trung bình)")


def _detail_probeset(res, stages: S.CelStages, probe_map: pd.DataFrame, locked) -> tuple[str | None, str | None]:
    """Probeset mặc định cho ② và ⑤: probeset đại diện của gen hạng 1 trong panel MVP (nếu có trong chi tiết)."""
    if stages.detail.empty:
        return None, None
    by_gene = probe_map.set_index("gene").probeset
    for g in locked.panels["mvp"].gene.astype(str):
        p = by_gene.get(g)
        if p is not None and (stages.detail.probeset == p).any():
            return p, g
    p = str(stages.detail.probeset.iloc[0])
    return p, ", ".join(probe_map[probe_map.probeset == p].gene)


def render_stages(st, stages: S.CelStages, res: CC.CelResult, locked, probe_map: pd.DataFrame, ds_vector: np.ndarray | None):
    m = stages.meta
    p, gene = _detail_probeset(res, stages, probe_map, locked)
    det = stages.detail[stages.detail.probeset == p] if p else stages.detail.iloc[0:0]

    step = ui.current_step()
    ui.step_nav(st, step)
    if step == 1:
        with st.container(border=True, key="ui-card-1"):
            st.html(ui.card_title("① Đọc tệp CEL: cường độ thô", ui.badge(f"SHA-256 {str(m.get('sha256_cel'))[:12]}…", "info")))
            c1, c2 = st.columns([1, 2], vertical_alignment="center")
            fig, ax = _fig(3.0, 3.0)
            ax.imshow(stages.image, cmap="magma"); ax.set_axis_off(); ax.set_title("ảnh chip, log₂ cường độ (thu nhỏ)", fontsize=8)
            c1.pyplot(fig); plt.close(fig)
            fig, ax = _fig(6.4, 3.2)
            _hist(ax, stages.hist, "raw", "mảng này", _T().series1, ref=True)
            ax.set_xlabel("log₂ PM thô"); ui.label_lines(ax); ax.set_yticklabels([]); ui.vn_axis(ax, 1)
            c2.pyplot(fig); plt.close(fig)
            st.caption(f"{ui.num(int(m.get('n_cells', 0)))} ô ({m.get('chip_rows', '?')} × {m.get('chip_cols', '?')}). Trái: ảnh chip thu nhỏ; "
                       "phải: mật độ log₂ PM thô của mảng này so với trung bình các mảng tham chiếu.")

    if step == 2:
        with st.container(border=True, key="ui-card-2"):
            st.html(ui.card_title("② Ánh xạ CDF: ô → probe PM → probeset", ui.badge("hgu133plus2cdf", "info")))
            a, b, c = st.columns(3)
            a.metric("Số ô", ui.num(int(m.get('n_cells', 0)))); b.metric("Probe PM", ui.num(int(m.get('n_pm', 0))))
            c.metric("Probeset", ui.num(int(m.get('n_probesets', 0))))
            if len(det):
                st.caption(f"Ví dụ: probeset {p} (gen {gene}), {len(det)} probe PM — cường độ thô của mảng này.")
                st.dataframe(det[["probe", "pm_raw"]].rename(columns={"pm_raw": "PM thô"}).style.format(precision=1, decimal=",", thousands="."),
                             hide_index=True, height=180)

    if step == 3:
        with st.container(border=True, key="ui-card-3"):
            exact = m.get("bg_check_max_rel", np.inf) <= K.TOL_RMA
            st.html(ui.card_title("③ Hiệu chỉnh nền: ước lượng μ, σ, α bằng KDE",
                                  ui.badge(f"khớp preprocessCore · {m.get('bg_check_max_rel', 0):.1e}", "ok") if exact
                                  else ui.badge("KDE là ước lượng lại", "warn")))
            a, b, c = st.columns(3)
            a.metric("μ — trung bình nhiễu", ui.num(m.get('mu', float('nan')), 2))
            b.metric("σ — độ lệch nhiễu", ui.num(m.get('sigma', float('nan')), 2))
            c.metric("α — tốc độ tín hiệu", ui.num(m.get('alpha', float('nan')), 4))
            fig, axes = plt.subplots(1, 3, figsize=(11, 2.6))
            for ax, (which, title, mark) in zip(axes, (("m0", "KDE 1: mọi PM", "m0"), ("mu", "KDE 2: PM < m₀", "mu"), ("ms", "KDE 3: PM > μ, trừ μ", "m_s"))):
                k = stages.kde[stages.kde.which == which]
                ax.plot(k.x, k.density, color=_T().series1, lw=1.4)
                if mark in m:
                    ax.axvline(m[mark], color=_T().series2, lw=1.2)
                ax.set_title(title, fontsize=8); ax.tick_params(labelsize=7); ax.set_yticklabels([]); ui.vn_axis(ax, 0)
            fig.tight_layout(); st.pyplot(fig); plt.close(fig)
            fig, ax = _fig(11, 3.0)
            _hist(ax, stages.hist, "bg", "sau", _T().series1); _hist(ax, stages.hist, "raw", "trước", _T().gray)
            ax.set_xlabel("log₂ PM"); ui.label_lines(ax); ax.set_yticklabels([]); ui.vn_axis(ax, 1)
            st.pyplot(fig); plt.close(fig)
            if exact:
                st.caption("μ, σ, α tính lại theo rma_background4.c; PM hiệu chỉnh theo công thức S̃ = a + σ·φ(a/σ)/Φ(a/σ) trùng đầu ra "
                           f"của preprocessCore (sai khác tương đối {m.get('bg_check_max_rel', 0):.1e}).")
            else:
                st.caption(f"Đường KDE và μ, σ, α là ước lượng lại, không trùng tuyệt đối tham số của preprocessCore (sai khác tương đối "
                           f"{m.get('bg_check_max_rel', float('nan')):.1e}). Tham số khớp từ đầu ra của thư viện: c = μ + ασ² = "
                           f"{ui.num(m.get('shift_fit', float('nan')), 2)}, σ = {ui.num(m.get('sigma_fit', float('nan')), 2)}.")

    if step == 4:
        with st.container(border=True, key="ui-card-4"):
            st.html(ui.card_title("④ Chuẩn hoá phân vị và log₂", ui.badge(f"{m.get('n_arrays', '?')} mảng", "info")))
            fig, ax = _fig(11, 3.0)
            _hist(ax, stages.hist, "quantile", "sau (= phân phối đích)", _T().series1)
            _hist(ax, stages.hist, "bg", "trước", _T().gray)
            ax.set_xlabel("log₂ PM"); ui.label_lines(ax); ax.set_yticklabels([]); ui.vn_axis(ax, 1)
            st.pyplot(fig); plt.close(fig)
            st.caption(f"Phân phối đích là trung bình theo hạng của {m.get('n_arrays', '?')} mảng (mảng này và {m.get('n_ref', '?')} mảng "
                       "tham chiếu); sau bước này mảng mới có đúng phân phối đích. Giá trị lấy log₂ trước median polish.")

    if step == 5:
        with st.container(border=True, key="ui-card-5"):
            rma_ok = m.get("rma_check_max_abs", np.inf) <= K.TOL_RMA
            st.html(ui.card_title("⑤ Median polish: nhiều probe → một giá trị probeset",
                                  ui.badge(f"khớp affy::rma · {m.get('rma_check_max_abs', float('nan')):.1e}" if rma_ok else "lệch affy::rma",
                                           "ok" if rma_ok else "err")))
            if len(det):
                fig, ax = _fig(11, 3.4)
                x = det.probe.to_numpy()
                ax.plot(x, det.pm_log2, "o-", color=_T().gray, label="log₂ PM")
                ax.plot(x, det.pm_log2 - det.probe_effect, "o-", color=_T().series1, label="trừ hiệu ứng probe")
                val = float(stages.probeset.get(p, np.nan))
                ax.axhline(val, color=_T().series2, lw=1.2, ls="--")
                ax.annotate(f"giá trị probeset = {ui.num(val, 3)}", (1.0, val), xycoords=("axes fraction", "data"), xytext=(-2, 5),
                            textcoords="offset points", ha="right", fontsize=8, color=_T().series2)
                ax.set_xlabel(f"probe của {p} (gen {gene})"); ui.label_lines(ax, "end")
                ax.yaxis.set_major_formatter(lambda v, _: ui.num(v, 1))
                st.pyplot(fig); plt.close(fig)
            st.caption(f"Kiểm: kết quả từng bước trùng exprs(affy::rma) trên cùng lô, sai khác lớn nhất {m.get('rma_check_max_abs', float('nan')):.1e}.")

    if step == 6:
        with st.container(border=True, key="ui-card-6"):
            st.html(ui.card_title("⑥ Probeset → gen", ui.badge("probe đại diện của bản dựng GEO", "info")))
            genes = CC.panel_genes(locked)
            idx = [list(res.genes).index(g) for g in genes]
            tab = pd.DataFrame({"gen": genes, "probeset": [probe_map.set_index("gene").probeset.get(g) for g in genes],
                                "giá trị từ CEL": res.gene_vector[idx]})
            if ds_vector is not None:
                tab["giá trị bản dựng"] = np.asarray(ds_vector)[idx]
                tab["|Δ|"] = (tab["giá trị từ CEL"] - tab["giá trị bản dựng"]).abs()
            st.dataframe(tab.style.format(precision=4, decimal=","), hide_index=True)

    if step == 7:
        with st.container(border=True, key="ui-card-7"):
            st.html(ui.card_title("⑦–⑧ z theo L_T và hồi quy logistic L2", ui.badge("ngưỡng 0,5", "info")))
            zrow = res.run.z.loc[res.slot]
            cols = st.columns(2)
            for col, arm, prob in zip(cols, ("target_only", "mvp"), (res.p_to, res.p_mvp)):
                col.metric(f"P(LUSC) {core.ARM_LABELS[arm]}", ui.num(prob, 3), help="ngưỡng 0,5")
                g = res.run.panels[arm].gene.astype(str)
                col.dataframe(pd.DataFrame({"gen": g, "z": zrow.loc[g].to_numpy()}).style.format(precision=2, decimal=","), hide_index=True)

def render_consistency(st, res: CC.CelResult, locked, ds_vector: np.ndarray | None, summary: dict | None):
    with st.container(border=True, key="ui-card-8"):
        if ds_vector is None:
            st.html(ui.card_title("Kiểm nhất quán"))
            st.info("Không có giá trị gốc để so: tệp không thuộc cohort.")
        else:
            row = CC.consistency(res, locked, ds_vector, CC.panel_genes(locked))
            dmvp, dto = abs(row["p_mvp_cel"] - row["p_mvp_locked"]), abs(row["p_to_cel"] - row["p_to_locked"])
            same = all((row[f"{x}_cel"] >= K.THRESHOLD) == (row[f"{x}_locked"] >= K.THRESHOLD) for x in ("p_mvp", "p_to"))
            g_ok = row["r_all"] >= K.R_MIN                                  # (g): chỉ r Pearson
            h_ok = max(dmvp, dto) <= K.DP_MAX and same                      # phần của (h) xét được trên một bệnh nhân
            st.html(ui.card_title("Kiểm nhất quán", ui.badge("(g) đạt" if g_ok else "(g) không đạt", "ok" if g_ok else "err")
                                  + " " + ui.badge("|Δp|, nhãn: đạt" if h_ok else "|Δp|, nhãn: không đạt", "ok" if h_ok else "warn")))
            a, b, c, d = st.columns(4)
            a.metric("r Pearson (mọi gen)", ui.num(row["r_all"], 4))
            b.metric("|Δp| MVP", ui.num(dmvp, 4))
            c.metric("|Δp| target-only", ui.num(dto, 4))
            d.metric("Nhãn tại 0,5", "giữ" if same else "đổi")
            st.caption(f"So với giá trị của bản dựng (series matrix) và xác suất đã khoá. max |Δ| trên gen panel: "
                       f"{ui.num(row['dabs_panel_max'], 4)}. Ngưỡng: r ≥ {ui.num(K.R_MIN, 2)}, |Δp| ≤ {ui.num(K.DP_MAX, 2)}.")
        if summary:
            yes = lambda v: "đạt" if v else "không đạt"
            st.markdown(f"**{summary.get('n', '?')} bệnh nhân Te_T:** (f) {yes(summary.get('f'))} · (g) {yes(summary.get('g'))} · "
                        f"(h) {yes(summary.get('h'))}. AUROC từ đường CEL: MVP {ui.num(summary['auroc_cel']['mvp'], 3)}, target-only "
                        f"{ui.num(summary['auroc_cel']['target_only'], 3)}; bản khoá: MVP {ui.num(summary['auroc_locked']['mvp'], 3)}, "
                        f"target-only {ui.num(summary['auroc_locked']['target_only'], 3)}.")


# ------------------------------------------------------------------------------------------------- trang
TITLE = "Từ tệp CEL đến dự đoán"


def _stamp(src: Path, sid: str) -> float:
    """Dấu thời gian của dữ liệu một bệnh nhân trong gói (zip: cả tệp; thư mục: thư mục mẫu) — đổi gói thì tính lại."""
    d = src / sid
    times = [src.stat().st_mtime]
    if d.is_dir():
        times += [d.stat().st_mtime] + [f.stat().st_mtime for f in d.iterdir()]
    return max(times)


@st_cache_resource(show_spinner="Chấm điểm bệnh nhân (khoá demo)…", max_entries=64)
def _scored(src: str, sid: str, stamp: float, _context, _pi, _pmap):
    """Đọc gói và chấm điểm một bệnh nhân. Chỉ phụ thuộc (gói, mã bệnh nhân, dấu thời gian): context, π và bảng probe
    là của khoá demo cố định nên không vào khoá cache. Kết quả chỉ được đọc, không sửa."""
    stages = S.load_sample(Path(src), sid)
    return stages, CC.score_cel(stages, _pmap, _context, _pi, sid)


def render(st, head=None):
    """Trang 4. `head(title, sub, note)` vẽ tiêu đề và dải cảnh báo của trang (app.py); thiếu thì dùng st.subheader."""
    cohort, split, subset, n_t, k = K.KEY
    key_sub = f"{cohort.upper()} · lần chia {split} · tập con {subset} · n_T = {n_t} · k = {k}"
    if head is None:
        head = lambda title, sub, note: (st.subheader(f"{title} — {sub}"), st.warning(note))

    @st.cache_resource(show_spinner="Chạy lại khoá demo…")
    def demo():
        context = core.load_context(cohort)
        pi = core.load_pi(cohort, context[1])
        return context, pi, core.rerun_key(cohort, split, subset, n_t, k, context=context, pi=pi)

    @st.cache_data(show_spinner=False)
    def probe_map():
        return CC.load_probe_map()

    context, pi, locked = demo()
    pmap = probe_map()
    ds, ctx = context[0], context[1]
    rows = {str(s): i for i, s in enumerate(ds.sample_ids)}
    c_src, c_sid = st.columns([1, 1], vertical_alignment="bottom")
    source = c_src.radio("Nguồn", SOURCES, horizontal=True)

    if source == SOURCES[0]:
        src = os.environ.get("KLTN_CEL_RESULTS")
        if not src or not Path(src).exists():
            head(TITLE, key_sub, CEL_NOTE); st.error("Không thấy gói kết quả tính sẵn: đặt KLTN_CEL_RESULTS (zip của app/cel/kaggle_cel_pipeline.ipynb).")
            return
        try:
            te = set(map(str, locked.scores.sample_id))
            ids = [s for s in S.list_samples(Path(src)) if s in te]
        except Exception as exc:          # zip hỏng
            head(TITLE, key_sub, CEL_NOTE); st.error(f"Không đọc được KLTN_CEL_RESULTS: {exc}")
            return
        if not ids:
            head(TITLE, key_sub, CEL_NOTE); st.error("Gói kết quả không có bệnh nhân nào của Te_T.")
            return
        sid = c_sid.selectbox("Bệnh nhân Te_T", ids)
        stages, res = _scored(src, sid, _stamp(Path(src), sid), context, pi, pmap)
        try:
            summary = __import__("json").loads(S.read_text(Path(src), "summary.json"))
        except FileNotFoundError:
            summary = None
        y = int(locked.scores.set_index(locked.scores.sample_id.astype(str)).loc[sid, "y_true"])
        head(TITLE, f"{cohort.upper()} · bệnh nhân {sid} · nhãn thật {'LUSC' if y == 1 else 'LUAD'}", CEL_NOTE)
        st.fragment(render_stages)(st, stages, res, locked, pmap, ctx.Xt[rows[sid]])   # bấm tab chỉ chạy lại phần này
        render_consistency(st, res, locked, ctx.Xt[rows[sid]], summary)
        return

    head(TITLE, f"{cohort.upper()} · tệp CEL tải lên", CEL_NOTE)
    ok, why = r_available()
    if not ok:
        st.info(f"Chức năng tải tệp lên chưa dùng được trên máy này: {why}.")
        return
    up = st.file_uploader("Tệp CEL (HG-U133 Plus 2.0)", type=["cel", "gz"])
    if up is None:
        return
    detail = pmap[pmap.gene.isin(CC.panel_genes(locked))].probeset.tolist()
    data = up.getvalue()
    key = hashlib.sha256(data).hexdigest()
    kept = st.session_state.get("cel_upload")
    if kept and kept[0] == key:                       # cùng tệp: dùng lại kết quả RMA của phiên, không chạy R lại
        stages = kept[1]
    else:
        try:
            with st.spinner("Chạy RMA (affy) với tập tham chiếu — vài phút…"):
                stages = run_upload(data, Path(os.environ["KLTN_CEL_REF"]), detail)
        except (CelInputError, RuntimeError) as exc:
            st.error(str(exc))
            return
        st.session_state["cel_upload"] = (key, stages)
    res = CC.score_cel(stages, pmap, context, pi, None)
    st.caption(f"Vector được đặt vào hàng của bệnh nhân {res.slot} (Te_T) để chấm điểm; chỉ đọc điểm của hàng đó.")
    st.fragment(render_stages)(st, stages, res, locked, pmap, None)
    render_consistency(st, res, locked, None, None)
