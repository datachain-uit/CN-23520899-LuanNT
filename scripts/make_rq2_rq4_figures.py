"""Hình RQ2, RQ4 của bài 2 (PG-04, PE-04…PE-07; lịch 22/11 của KBTN v2.6), vẽ từ các bảng đã sinh bằng script đã commit.

Không tính lại thống kê: mọi điểm và CI đọc nguyên từ CSV của make_rq2_tables.py, make_rq4_tables.py, make_qd97_tables.py (gộp
chính = 3 cohort GPL570, pool_set = gpl570; CI 95 % hai phía của IVW và của trọng số bằng nhau). Trục n_T theo thứ tự 5, 10, 20, 40, pool.

QĐ232 (Review 20/11, Y119): (1) không nhãn nội bộ trên hình (m5_pos → MVP; m5_cv → MVP với γ = 0 được phép; Δ_D3 → MVP − select-on-source,
MVP − pooled; tiêu đề H4b theo tên trong bài); (2) chú thích của từng hình ghi trong figures_manifest.csv (cột caption): trung bình
k ∈ {2, 3, 5}, 20 lần chạy (5 lần chia × 4 tập con), gộp 3 cohort GPL570 bằng IVW và trọng số bằng nhau, vạch lỗi là CI 95 % hai phía
mang tính mô tả, quyết định H2, H2c dùng kiểm định một phía với Holm; (3) hình từng cohort đứng trước hình gộp, GSE42127 ghi kèm nền tảng
và "không gộp"; (4) đường 0,1 chỉ ở ô MVP − target-only của H4a; (5) vẽ đúng bề rộng in, không chữ nào dưới 7 pt (check_lettering,
cùng cách của check_figure_lettering.py ở kho survey: đọc cỡ chữ của mọi đối tượng chữ khi hình ở đúng kích thước in); (6) không đổi bảng.

Hai bộ cấu hình (--profile):
  paper   tiếng Anh, bề rộng 190 mm (toàn trang) hoặc 90 mm (một cột), phông mặc định của matplotlib  [mặc định; dùng trong make_rq2_rq4_all]
  thesis  tiếng Việt, bề rộng 152 mm (toàn trang, 	extwidth của mẫu uit-thesis là 6 in = 152,4 mm) hoặc 75 mm, Times New Roman, dấu phẩy thập phân (Review 04/12 Mục 5.3, Bảng 4)
Hình chèn vào văn bản ở đúng bề rộng đã vẽ (không co giãn), nên cỡ chữ in đúng bằng cỡ chữ trong hình.

    python scripts/make_rq2_rq4_figures.py --tables results/survey_v2 [--profile thesis --out RQ2_RQ4_figures_thesis]

Hình (PDF vector; thư mục <tables>/RQ2_RQ4_figures/ hoặc --out), theo thứ tự trình bày:
  fig_rq2_cohorts.pdf        Δ AUROC MVP − target-only theo từng cohort (Δ ± 1,96 SE của rq2_cells.csv).
  fig_rq2_comparisons.pdf    Δ AUROC = MVP − đối chứng (target-only H2; select-on-source, pooled H2c; IHC-2, IHC-4 H2b; ptLasso,
                             Trans-GLM mô tả), có đường biên không thua kém của từng họ.
  fig_rq2_decomposition.pdf  Phân rã QĐ97a: Δ_space, Δ_π, MVP − select-on-source, MVP − pooled, tổng.
  fig_rq4_h4a.pdf            H4a: Δ Φ Nogueira MVP − target-only (đường ngưỡng 0,1) và MVP − pooled.
  fig_rq4_h4b.pdf            H4b: MVP với nhãn nguồn hoán vị − target-only, biên −0,01.
  fig_rq4_gamma.pdf          Phân bố γ được chọn (MVP; MVP với γ = 0 được phép) theo n_T, cộng qua cohort và k.
Kèm figures_manifest.csv (tệp, SHA-256, bảng nguồn, bề rộng, cỡ chữ nhỏ nhất, chú thích).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from survey_v2.data import sha256  # noqa: E402
from survey_v2.runlog import DATA_ROOT, all_versions, results_dir, start_run, write_config  # noqa: E402

NT_ORDER = ["5", "10", "20", "40", "pool"]
POOL = "gpl570"
COMPS = ["target_only", "select_on_source", "pooled", "ihc_2", "ihc_4", "ptlasso", "transglm"]
MARGIN = {"target_only": None, "select_on_source": -0.01, "pooled": -0.01, "ihc_2": -0.02, "ihc_4": -0.02, "ptlasso": None, "transglm": None}
DECOMP_KEYS = ["decomp_space", "decomp_pi", "decomp_d3_select_on_source", "decomp_d3_pooled", "decomp_total"]
SOURCES = {"rq2_pooled": ("RQ2_tables", "rq2_pooled.csv"), "rq2_h2b": ("RQ2_tables", "rq2_h2b.csv"), "rq2_cells": ("RQ2_tables", "rq2_cells.csv"),
           "decomp": ("RQ2_qd97_tables", "qd97a_decomposition_pooled.csv"), "h4a": ("RQ4_tables", "rq4_h4a_pooled.csv"),
           "h4b": ("RQ4_tables", "rq4_h4b_pooled.csv"), "gamma": ("RQ4_tables", "rq2_gamma_distribution.csv")}
FONT, FONT_SMALL, MIN_PT = 8, 7, 7.0
NT_LABEL_PT = 10
MATHTEXT_SCRIPT = 0.7                     # tỉ lệ chỉ số trên/dưới của mathtext so với cỡ chữ
MM = 1 / 25.4
PLATFORM = {"gse42127": "GPL6884"}

TEXT = {
    "paper": {
        "comp": {"target_only": "MVP − target-only (H2)", "select_on_source": "MVP − select-on-source (H2c)", "pooled": "MVP − pooled (H2c)",
                 "ihc_2": "MVP − IHC-2, k = 2 (H2b)", "ihc_4": "MVP − IHC-4, k = 4 (H2b)", "ptlasso": "MVP − ptLasso (descriptive)",
                 "transglm": "MVP − Trans-GLM (descriptive)"},
        "decomp": {"decomp_space": "Δ, gene space", "decomp_pi": "Δ, weights π", "decomp_d3_select_on_source": "MVP − select-on-source",
                   "decomp_d3_pooled": "MVP − pooled", "decomp_total": "total (MVP − target-only)"},
        "rule": {"m5_pos": "MVP", "m5_cv": "MVP, γ = 0 allowed"},
        "h4a": {"mvp_vs_target_only": "MVP − target-only", "mvp_vs_pooled": "MVP − pooled"},
        "h4b": "MVP with shuffled source labels − target-only",
        "ivw": "IVW", "eq": "equal weights", "ci": "95 % CI", "margin": "dashed: non-inferiority margin", "legend_title": "Δ = MVP − comparator",
        "y_auroc": "Δ AUROC", "y_cohort": "Δ AUROC (MVP − target-only)", "y_decomp": "Δ AUROC (IVW, 95 % CI)", "y_phi": "Δ Nogueira stability Φ",
        "y_share": "share of runs", "not_pooled": "not pooled", "pool": "pool", "decimal": ".",
        "cap_common": "Values are means over k ∈ {2, 3, 5} and 20 runs (5 splits × 4 nested subsets). Error bars are two-sided 95 % CIs and "
                      "descriptive; the decisions on H2 and H2c use one-sided tests with Holm correction.",
        "cap_gamma": "Counts are over 20 runs (5 splits × 4 nested subsets); the figure has no error bars and is not used for any decision.",
        "cap_pool": " Pooled over the three GPL570 cohorts by inverse-variance weighting (IVW, filled) and equal weights (open).",
        "caps": {"fig_rq2_cohorts.pdf": "Δ AUROC of MVP versus target-only for each target cohort (Δ ± 1.96 SE from the two-level bootstrap); "
                                        "GSE42127 (GPL6884) is reported separately and not pooled.",
                 "fig_rq2_comparisons.pdf": "Δ AUROC of MVP versus each comparator; dashed lines mark the non-inferiority margins of H2b (−0.02) "
                                            "and H2c (−0.01).",
                 "fig_rq2_decomposition.pdf": "Decomposition of the gain of MVP over target-only into the gene-space part and the weighting part, "
                                              "with MVP − select-on-source and MVP − pooled for reference (IVW).",
                 "fig_rq4_h4a.pdf": "Δ Nogueira stability of MVP versus target-only (H4a threshold 0.1, dashed) and versus pooled (descriptive).",
                 "fig_rq4_h4b.pdf": "Δ AUROC of MVP with shuffled source labels versus target-only (H4b, report only); dashed line −0.01.",
                 "fig_rq4_gamma.pdf": "Share of runs selecting each γ, summed over cohorts and k, for MVP (γ > 0) and for MVP with γ = 0 allowed."},
    },
    "thesis": {
        "comp": {"target_only": "MVP − target-only (H2)", "select_on_source": "MVP − select-on-source (H2c)", "pooled": "MVP − pooled (H2c)",
                 "ihc_2": "MVP − IHC-2, k = 2 (H2b)", "ihc_4": "MVP − IHC-4, k = 4 (H2b)", "ptlasso": "MVP − ptLasso (mô tả)",
                 "transglm": "MVP − Trans-GLM (mô tả)"},
        "decomp": {"decomp_space": "Δ do không gian gen", "decomp_pi": "Δ do trọng số π", "decomp_d3_select_on_source": "MVP − select-on-source",
                   "decomp_d3_pooled": "MVP − pooled", "decomp_total": "tổng (MVP − target-only)"},
        "rule": {"m5_pos": "MVP", "m5_cv": "MVP cho phép γ = 0"},
        "h4a": {"mvp_vs_target_only": "MVP − target-only", "mvp_vs_pooled": "MVP − pooled"},
        "h4b": "MVP với nhãn nguồn hoán vị − target-only",
        "ivw": "IVW", "eq": "trọng số bằng nhau", "ci": "KTC 95 %", "margin": "đứt đoạn: biên không kém", "legend_title": "Δ = MVP − đối chứng",
        "y_auroc": "Δ AUROC", "y_cohort": "Δ AUROC (MVP − target-only)", "y_decomp": "Δ AUROC (IVW, KTC 95 %)", "y_phi": "Δ chỉ số ổn định Φ",
        "y_share": "tỉ lệ lần chạy", "not_pooled": "không gộp", "pool": "pool", "decimal": ",",
        "cap_common": "Giá trị là trung bình theo k ∈ {2, 3, 5} và qua 20 lần chạy (5 lần chia × 4 tập con). Vạch lỗi là KTC 95 % hai phía, "
                      "chỉ mang tính mô tả; quyết định về H2 và H2c dùng kiểm định một phía với hiệu chỉnh Holm.",
        "cap_gamma": "Đếm qua 20 lần chạy (5 lần chia × 4 tập con); hình không có vạch lỗi và không dùng cho quyết định nào.",
        "cap_pool": " Gộp ba cohort GPL570 theo IVW (điểm đặc) và theo trọng số bằng nhau (điểm rỗng).",
        "caps": {"fig_rq2_cohorts.pdf": "Δ AUROC giữa MVP và target-only theo cohort (Δ ± 1,96 SE từ bootstrap hai tầng); GSE42127 (GPL6884) "
                                        "được báo cáo riêng, không gộp.",
                 "fig_rq2_comparisons.pdf": "Δ AUROC của MVP so với từng nhánh đối chứng; đường đứt đoạn là biên không kém của H2b (−0,02) và H2c (−0,01).",
                 "fig_rq2_decomposition.pdf": "Phân rã chênh lệch MVP − target-only thành phần do không gian gen và phần do trọng số, kèm MVP − "
                                              "select-on-source và MVP − pooled để so sánh (IVW).",
                 "fig_rq4_h4a.pdf": "Δ chỉ số Nogueira giữa MVP và target-only (ngưỡng H4a 0,1, đứt đoạn) và giữa MVP và pooled (mô tả).",
                 "fig_rq4_h4b.pdf": "Δ AUROC của MVP với nhãn nguồn hoán vị so với target-only (H4b, chỉ báo cáo); đường đứt đoạn −0,01.",
                 "fig_rq4_gamma.pdf": "Tỉ lệ lần chạy chọn từng γ, cộng qua cohort và k, cho MVP (γ > 0) và MVP cho phép γ = 0."},
    },
}
LABEL = TEXT["paper"]["comp"]           # tên cũ (93bf8f8), giữ cho test và cho script gọi
DECOMP = TEXT["paper"]["decomp"]
WIDTH_MM = {"paper": {"full": 190, "column": 90}, "thesis": {"full": 152, "column": 75}}
# (bề rộng, chiều cao mm theo profile paper; thesis co theo tỉ lệ bề rộng)
SIZE = {"fig_rq2_cohorts.pdf": ("column", 62), "fig_rq2_comparisons.pdf": ("full", 92), "fig_rq2_decomposition.pdf": ("full", 62),
        "fig_rq4_h4a.pdf": ("full", 58), "fig_rq4_h4b.pdf": ("column", 62), "fig_rq4_gamma.pdf": ("full", 58)}
POOLED_FIGS = {"fig_rq2_comparisons.pdf", "fig_rq2_decomposition.pdf", "fig_rq4_h4a.pdf", "fig_rq4_h4b.pdf"}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", type=Path, default=None, help="thư mục chứa RQ2_tables/, RQ4_tables/, RQ2_qd97_tables/ "
                    "(mặc định $KLTN_DATA_ROOT/results/survey_v2)")
    ap.add_argument("--out", default="RQ2_RQ4_figures")
    ap.add_argument("--profile", choices=sorted(TEXT), default="paper")
    return ap.parse_args(argv)


# ------------------------------------------------------------------------------------------------- dữ liệu
def read_tables(root: Path) -> dict:
    out = {}
    for key, (folder, name) in SOURCES.items():
        p = Path(root) / folder / name
        if not p.exists():
            raise SystemExit(f"thiếu bảng {p}")
        out[key] = pd.read_csv(p, dtype={"n_t": str}, encoding="utf-8-sig")
    return out


def series(df: pd.DataFrame, comparison: str, pool: str = POOL) -> pd.DataFrame:
    """Các dòng gộp của một so sánh, theo thứ tự NT_ORDER (bỏ mức không có)."""
    d = df[(df.comparison == comparison) & (df.pool_set == pool)].copy()
    d["pos"] = d.n_t.map({n: i for i, n in enumerate(NT_ORDER)})
    if d.pos.isna().any():
        raise ValueError(f"{comparison}: n_t ngoài {NT_ORDER}: {sorted(d.n_t[d.pos.isna()])}")
    if d.n_t.duplicated().any():
        raise ValueError(f"{comparison}: trùng n_t trong pool_set {pool}")
    return d.sort_values("pos")


def gamma_shares(g: pd.DataFrame) -> pd.DataFrame:
    """Tỉ lệ lần chạy chọn từng γ theo (rule, n_t), cộng qua cohort và k."""
    t = g.groupby(["rule", "n_t", "gamma"], as_index=False).n_runs.sum()
    t["share"] = t.n_runs / t.groupby(["rule", "n_t"]).n_runs.transform("sum")
    return t


def cohort_label(cohort: str, T: dict) -> str:
    name = cohort.upper()
    return f"{name} ({PLATFORM[cohort]}, {T['not_pooled']})" if cohort in PLATFORM else name


def tick_text(v: float, T: dict) -> str:
    """Nhãn vạch trục: đủ chữ số (0,025 không bị làm tròn thành 0,02), dấu thập phân theo profile, dấu trừ U+2212."""
    if abs(v) < 1e-12:
        return "0"
    return np.format_float_positional(round(float(v), 6), trim="-").replace(".", T["decimal"]).replace("-", "−")


def fmt_num(v: float, T: dict) -> str:
    return f"{v:g}".replace(".", T["decimal"]).replace("-", "−")


# ------------------------------------------------------------------------------------------------- vẽ
def _plt(profile: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rc = {"font.size": FONT, "axes.titlesize": FONT, "axes.labelsize": FONT, "xtick.labelsize": FONT_SMALL,
          "ytick.labelsize": FONT_SMALL, "legend.fontsize": FONT_SMALL, "legend.title_fontsize": FONT_SMALL, "pdf.fonttype": 42,
          "svg.fonttype": "none", "figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": True}
    if profile == "thesis":
        rc.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix", "axes.formatter.use_locale": False})
    plt.rcParams.update(rc)
    return plt


def _figure(plt, name: str, profile: str, **kw):
    kind, h_paper = SIZE[name]
    w = WIDTH_MM[profile][kind]
    h = h_paper * w / WIDTH_MM["paper"][kind]
    return plt.subplots(figsize=(w * MM, h * MM), layout="constrained", **kw)


def _decimal(ax, T):
    if T["decimal"] != ".":
        import matplotlib.ticker as mt
        ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: tick_text(v, T)))


def _ivw_eq(ax, d: pd.DataFrame, T: dict, color="C0", label=True):
    x = d.pos.to_numpy(float)
    for off, col, mk in ((-0.08, "ivw", "o"), (0.08, "eq", "s")):
        y = d[f"delta_{col}"].to_numpy(float)
        lo, hi = d[f"ci95_{col}_low"].to_numpy(float), d[f"ci95_{col}_high"].to_numpy(float)
        ax.errorbar(x + off, y, yerr=[y - lo, hi - y], fmt=mk, ms=3.5, lw=0.9, capsize=2, color=color,
                    mfc=color if col == "ivw" else "white", label=T[col] if label else None)


def _axis_nt(ax, T, rotate=False, xlabel=True):
    ax.set_xticks(range(len(NT_ORDER)), [n if n != "pool" else T["pool"] for n in NT_ORDER])
    ax.set_xlim(-0.5, len(NT_ORDER) - 0.5)
    if xlabel:
        ax.set_xlabel("$n_T$", fontsize=NT_LABEL_PT)            # chỉ số dưới của mathtext ≈ 0,7 cỡ chữ: 10 pt → 7 pt
    ax.axhline(0, color="0.5", lw=0.6)
    _decimal(ax, T)


def fig_cohorts(t: dict, path: Path, profile: str):
    plt, T = _plt(profile), TEXT[profile]
    c = t["rq2_cells"]
    c = c[c.comparison == "target_only"].copy()
    c["pos"] = c.n_t.map({n: i for i, n in enumerate(NT_ORDER)})
    fig, ax = _figure(plt, path.name, profile)
    cohorts = sorted(c.cohort.unique())
    for i, (coh, d) in enumerate(c.groupby("cohort")):
        d = d.sort_values("pos")
        off = (i - (len(cohorts) - 1) / 2) * 0.12
        ax.errorbar(d.pos + off, d.delta, yerr=1.96 * d.se, fmt="o-", ms=3, lw=0.8, capsize=2, label=cohort_label(coh, T), color=f"C{i}",
                    mfc="white" if coh in PLATFORM else f"C{i}")
    _axis_nt(ax, T, rotate=True)
    ax.set_ylabel(T["y_cohort"])
    ax.legend(frameon=False, loc="upper right")
    return fig


def fig_comparisons(t: dict, path: Path, profile: str):
    plt, T = _plt(profile), TEXT[profile]
    both = pd.concat([t["rq2_pooled"], t["rq2_h2b"]], ignore_index=True).drop_duplicates(["comparison", "n_t", "pool_set"])
    fig, axes = _figure(plt, path.name, profile, nrows=2, ncols=4)
    for ax, comp in zip(axes.flat, COMPS):
        d = series(both, comp)
        _ivw_eq(ax, d, T, label=comp == COMPS[0])
        _axis_nt(ax, T, rotate=True)
        if MARGIN[comp] is not None:
            ax.axhline(MARGIN[comp], color="C3", lw=0.7, ls="--")
        ax.set_title(T["comp"][comp])
    axes.flat[-1].axis("off")
    h, lab = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(h, [f"{x} ({T['ci']})" for x in lab], loc="center", frameon=False, title=T["legend_title"])
    axes.flat[-1].text(0.5, 0.12, T["margin"], ha="center", transform=axes.flat[-1].transAxes, color="C3", fontsize=FONT_SMALL)
    for ax in axes[:, 0]:
        ax.set_ylabel(T["y_auroc"])
    return fig


def fig_decomposition(t: dict, path: Path, profile: str):
    plt, T = _plt(profile), TEXT[profile]
    fig, ax = _figure(plt, path.name, profile)
    n = len(DECOMP_KEYS)
    for i, comp in enumerate(DECOMP_KEYS):
        d = series(t["decomp"], comp)
        off = (i - (n - 1) / 2) * 0.13
        y = d.delta_ivw.to_numpy(float)
        ax.errorbar(d.pos + off, y, yerr=[y - d.ci95_ivw_low, d.ci95_ivw_high - y], fmt="o", ms=3, lw=0.8, capsize=2, label=T["decomp"][comp],
                    color=f"C{i}")
    _axis_nt(ax, T)
    ax.set_ylabel(T["y_decomp"])
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return fig


def fig_h4a(t: dict, path: Path, profile: str):
    plt, T = _plt(profile), TEXT[profile]
    fig, axes = _figure(plt, path.name, profile, ncols=2, sharey=True)
    for ax, comp in zip(axes, ("mvp_vs_target_only", "mvp_vs_pooled")):
        d = series(t["h4a"], comp)
        _ivw_eq(ax, d, T, label=ax is axes[0])
        _axis_nt(ax, T)
        if comp == "mvp_vs_target_only":                       # QĐ232 (4): ngưỡng 0,1 chỉ thuộc H4a, tức ô MVP − target-only
            ax.axhline(0.1, color="C3", lw=0.7, ls="--")
        ax.set_title(T["h4a"][comp])
    axes[0].set_ylabel(T["y_phi"])
    axes[0].legend(frameon=False, loc="lower left")
    return fig


def fig_h4b(t: dict, path: Path, profile: str):
    plt, T = _plt(profile), TEXT[profile]
    h = t["h4b"]
    comps = list(dict.fromkeys(h.comparison))
    if comps != ["h4b_mvp_shuffled_vs_target_only"]:
        raise ValueError(f"H4b: so sánh ngoài dự kiến {comps}")
    fig, ax = _figure(plt, path.name, profile)
    d = series(h, comps[0])
    _ivw_eq(ax, d, T)
    _axis_nt(ax, T, rotate=True)
    ax.axhline(-0.01, color="C3", lw=0.7, ls="--")
    ax.set_title(T["h4b"], fontsize=FONT_SMALL)
    ax.set_ylabel(T["y_auroc"])
    ax.legend(frameon=False, loc="lower right")
    return fig


def fig_gamma(t: dict, path: Path, profile: str):
    plt, T = _plt(profile), TEXT[profile]
    s = gamma_shares(t["gamma"])
    gammas = sorted(s.gamma.unique())
    rules = [r for r in ("m5_pos", "m5_cv") if r in set(s.rule)]
    fig, axes = _figure(plt, path.name, profile, ncols=len(rules), sharey=True, squeeze=False)
    for ax, rule in zip(axes[0], rules):
        d = s[s.rule == rule]
        nts = [n for n in NT_ORDER if n in set(d.n_t)]
        bottom = np.zeros(len(nts))
        for j, g in enumerate(gammas):
            v = np.array([d[(d.n_t == n) & (d.gamma == g)].share.sum() for n in nts])
            ax.bar(range(len(nts)), v, bottom=bottom, color=f"C{j}", label=f"γ = {fmt_num(g, T)}", width=0.7)
            bottom += v
        ax.set_xticks(range(len(nts)), [n if n != "pool" else T["pool"] for n in nts])
        ax.set_xlabel("$n_T$", fontsize=NT_LABEL_PT)
        ax.set_title(T["rule"][rule])
        ax.set_ylim(0, 1)
        _decimal(ax, T)
    axes[0][0].set_ylabel(T["y_share"])
    axes[0][-1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return fig


def check_lettering(fig, min_pt: float = MIN_PT) -> float:
    """QĐ232 (5): hình đã ở đúng kích thước in, nên cỡ chữ của mỗi đối tượng chữ là cỡ khi in. Trả về cỡ nhỏ nhất; dưới min_pt thì lỗi."""
    from matplotlib.text import Text
    def eff(a):                                          # chữ có chỉ số trên/dưới của mathtext in nhỏ hơn cỡ chữ
        txt = a.get_text()
        return a.get_fontsize() * (MATHTEXT_SCRIPT if "$" in txt and ("_" in txt or "^" in txt) else 1.0)
    sizes = [(eff(a), a.get_text()) for a in fig.findobj(Text) if a.get_visible() and a.get_text().strip()]
    small = [s for s in sizes if s[0] < min_pt - 1e-9]
    if small:
        raise SystemExit(f"chữ dưới {min_pt} pt: {small[:5]}")
    return float(min(s for s, _ in sizes))


FIGURES = {"fig_rq2_cohorts.pdf": (fig_cohorts, ["rq2_cells"]), "fig_rq2_comparisons.pdf": (fig_comparisons, ["rq2_pooled", "rq2_h2b"]),
           "fig_rq2_decomposition.pdf": (fig_decomposition, ["decomp"]), "fig_rq4_h4a.pdf": (fig_h4a, ["h4a"]),
           "fig_rq4_h4b.pdf": (fig_h4b, ["h4b"]), "fig_rq4_gamma.pdf": (fig_gamma, ["gamma"])}


def caption(name: str, profile: str) -> str:
    T = TEXT[profile]
    if name == "fig_rq4_gamma.pdf":                                   # đếm γ, không có trung bình theo k hay vạch lỗi
        return T["caps"][name] + " " + T["cap_gamma"]
    return T["caps"][name] + " " + T["cap_common"] + (T["cap_pool"] if name in POOLED_FIGS else "")


def build(tables: dict, out: Path, profile: str = "paper") -> pd.DataFrame:
    rows = []
    for name, (fn, src) in FIGURES.items():
        p = Path(out) / name
        fig = fn(tables, p, profile)
        min_pt = check_lettering(fig)
        w_in, h_in = fig.get_size_inches()
        fig.savefig(p)                                          # không bbox="tight": giữ đúng bề rộng in
        import matplotlib.pyplot as plt
        plt.close(fig)
        rows.append({"figure": name, "sha256": sha256(p), "sources": " ".join("/".join(SOURCES[s]) for s in src), "profile": profile,
                     "width_mm": round(w_in / MM, 1), "height_mm": round(h_in / MM, 1), "min_font_pt": min_pt, "caption": caption(name, profile)})
    return pd.DataFrame(rows)


def main(argv=None, script=__file__) -> int:
    args = parse_args(argv)
    root = args.tables or DATA_ROOT.joinpath("results", "survey_v2")
    prov = start_run(script, params={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    t0 = time.time()
    tables = read_tables(root)
    out = results_dir(args.out)
    manifest = build(tables, out, args.profile)
    manifest.to_csv(out / "figures_manifest.csv", index=False, encoding="utf-8-sig")
    cfg = {"experiment": "RQ2_RQ4_figures", "profile": args.profile, "tables_root": str(root), "pool_set": POOL, "n_t_order": NT_ORDER,
           "width_mm": WIDTH_MM[args.profile], "min_font_pt": MIN_PT,
           "source_sha256": {"/".join(v): sha256(Path(root, *v)) for v in SOURCES.values()},
           "note": "chỉ vẽ lại số của các bảng; không tính lại thống kê (QĐ232)", "elapsed_s": time.time() - t0, "versions": all_versions()}
    write_config(out, prov, cfg)
    print(manifest.drop(columns=["caption"]).to_string(index=False))
    print("ghi", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
