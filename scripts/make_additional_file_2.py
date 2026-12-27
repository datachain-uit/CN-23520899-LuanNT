"""Additional file 2 của bài 2 (00_DOC-TRUOC 26/12/2026, mục 4): một tệp .xlsx, 12 sheet, tên sheet và cột bằng tiếng Anh, tên nhánh như trong bài.

Mọi số đọc từ bảng đã khoá và bảng E1–E8; không chạy lại mô hình, không gõ số. Chỉ trung bình và độ lệch chuẩn theo từng k (sheet AUROC và Secondary
metrics) là tính ở đây, từ tệp per_run đã khoá, vì các bảng đã khoá chỉ có trung bình. Cổng bằng nhau (dừng nếu lệch quá 1e-9):
  G1 AUROC, trung bình k = 2, 3, 5      = rq2_cells          G2 AUROC từng k      = qd97a_decomposition_by_k_cells
  G3 bốn chỉ số phụ, trung bình k       = qd97d_secondary_metrics   G4 mức full pool = e4_metrics (trung bình và SD)
  G5 đọc lại tệp .xlsx                  = các bảng đã ghi    G6 không còn tên nội bộ hay tiếng Việt
Full pool: bốn tập con của một lần chia dùng chung tập huấn luyện, nên đơn vị là 5 lần chia (E4). Các bảng khác còn dùng 20 lần chạy ở mức này thì bỏ
dòng full pool (few_shot); Read me nói rõ.

    python scripts/make_additional_file_2.py --rq2 rq2_mvp_1b7c021_results.zip --r-input rq2_r_all_7f097da_results.zip \\
        --locked rq2_rq4_all_43b36e9_results.zip --e-packages <thư mục gói E>

Đầu ra: results/survey_v2/additional_file_2/{Additional_file_2.xlsx, config.json}.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from survey_v2 import config as C  # noqa: E402
from survey_v2.data import sha256  # noqa: E402
from survey_v2.runlog import all_versions, results_dir, start_run, write_config  # noqa: E402


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


m2 = _load("make_rq2_tables_for_af2", "make_rq2_tables.py")
OUT, FILE = "additional_file_2", "Additional_file_2.xlsx"
TOLERANCE, MAX_BYTES = 1e-9, 20 * 10**6
K_AVG = "2 3 5"
METRICS = ("auroc", "bacc", "mcc", "logloss", "brier")
SW, SW0, TO, SOS, POOLED = "source-weighted", "source-weighted with γ = 0", "target-only", "select-on-source", "pooled selection"
TO_SRC = "unweighted selection on the genes in P"
ARMS = {SW: "mvp", SW0: "mvp|m5_cv||", TO: "target_only", TO_SRC: "mvp|fixed|0|source", "source-weighted, γ fixed at 0.5": "mvp|fixed|0.5|source",
        "source-weighted, γ fixed at 1": "mvp|fixed|1|source", "source-weighted, γ fixed at 2": "mvp|fixed|2|source",
        SOS: "select_on_source", POOLED: "pooled", "IHC-2": "ihc_2", "IHC-4": "ihc_4", "ptLasso": "ptlasso", "Trans-GLM": "transglm"}
SHORT = {"source_weighted": SW, "weighted": SW, "mvp": SW, "option": SW0, "m5_pos": SW, "m5_cv": SW0, "target_only": TO, "to_source": TO_SRC,
         "select_on_source": SOS, "pooled": POOLED, "ihc_2": "IHC-2", "ihc_4": "IHC-4", "ptlasso": "ptLasso", "transglm": "Trans-GLM"}
MAIN = {c: (SW, SHORT[c]) for c in ("target_only", "select_on_source", "pooled", "ihc_2", "ihc_4", "ptlasso", "transglm")}
FULL = {f"vs_{c}": v for c, v in MAIN.items()}
GAIN = {"decomp_space": (TO_SRC, TO), "decomp_pi": (SW, TO_SRC)}
VARIANTS = {"m5_cv_vs_m5_pos": (SW0, SW), **{f"gamma_{g}_vs_m5_pos": (f"source-weighted, γ fixed at {g}", SW) for g in ("0.5", "1", "2")}}
NO_MARKERS = {"noihc_mvp": (SW + ", marker genes removed", SW), "noihc_target_only": (TO + ", marker genes removed", TO)}
W6 = {"C1": (SW, TO), "C2": (SW, SOS), "C3": (SW, POOLED), "m5_cv_vs_mvp": (SW0, SW), "mvp_vs_ptlasso": (SW, "ptLasso"),
      "mvp_vs_transglm": (SW, "Trans-GLM"), "fixed_g0_vs_mvp": (TO_SRC, SW),
      **{f"fixed_g{g}_vs_mvp": (f"source-weighted, γ fixed at {g}", SW) for g in ("0.5", "1", "2")}}
PERM = " (permuted labels)"
PERMUTED = {"m5_pos_shuffled_vs_target_only": (SW + PERM, TO), "m5_cv_shuffled_vs_target_only": (SW0 + PERM, TO),
            "sos_shuffled_vs_target_only": (SOS + PERM, TO), "pooled_shuffled_vs_target_only": (POOLED + PERM, TO),
            "vs_select_on_source": (SW + PERM, SOS + PERM), "vs_pooled": (SW + PERM, POOLED + PERM),
            "m5_cv_shuffled_vs_sos_shuffled": (SW0 + PERM, SOS + PERM), "m5_cv_shuffled_vs_pooled_shuffled": (SW0 + PERM, POOLED + PERM),
            "mvp_true_minus_shuffled": (SW, SW + PERM)}
STAB = {"mvp_vs_target_only": (SW, TO), "mvp_vs_pooled": (SW, POOLED), "dphi_space": (TO_SRC, TO), "dphi_pi": (SW, TO_SRC),
        "mvp_vs_ptlasso": (SW, "ptLasso"), "mvp_vs_transglm": (SW, "Trans-GLM"), "vs_ptlasso": (SW, "ptLasso"), "vs_transglm": (SW, "Trans-GLM")}
SOURCES = {"none": "not applicable", "permuted": "permuted labels", "sex": "sex", "sex_balanced": "sex, balanced", "both": "both sex sources"}
POOLS = {"gpl570": "GPL570 cohorts", "all4": "all four cohorts", "gse42127": "GSE42127"}
RULES = {"R1": "Loses less than both simple transfer strategies", "R2": "Loss of the variant with γ = 0 within 0.01", "R3": "Against permuted labels"}
# tên nội bộ: chỉ tìm ở cột không phải gen
INTERNAL = re.compile(r"m5_|\bmvp\b|\bW6\b|\bQĐ|\bQD\d|\bD3\b|\bC[123]\b|\bE[1-8]\b|\bRQ\d|decomp|shuffled|e8_|noihc|(?-i:gpl570)|_", re.I)
VIETNAMESE = re.compile(r"[ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]", re.I)


# ------------------------------------------------------------------------------------------------- số liệu
def level_metrics(pers: dict, arms: dict) -> pd.DataFrame:
    """Trung bình và SD theo cohort, n_T, từng k và trung bình k ∈ {2, 3, 5}. Đơn vị: lần chạy (split, subset); ở full pool là lần chia."""
    out = []
    for cohort, per in pers.items():
        per = per.assign(n_t=per.n_t.astype(str), gamma_key=per.gamma.fillna(-1.0).astype(float))
        for name, arm in arms.items():
            for n_t in per.n_t.unique():
                try:
                    rows = m2._arm_rows(per, arm, n_t, sorted(per.k.unique()), m2.MVP_RULE)
                except ValueError as e:
                    if "không có dòng nào" in str(e):
                        continue
                    raise
                if rows[list(METRICS)].isna().any().any():
                    raise ValueError(f"{cohort}, {name}, n_T = {n_t}: có NaN trong chỉ số")
                unit = ["split"] if n_t == "pool" else ["split", "subset"]
                sets = [(str(k), [k]) for k in sorted(rows.k.unique())]
                if set(m2.K_AVG) <= set(rows.k):
                    sets.append((K_AVG, list(m2.K_AVG)))
                for label, ks in sets:
                    v = rows[rows.k.isin(ks)].groupby(unit)[list(METRICS)].mean()
                    out += [{"strategy": name, "cohort": cohort, "n_t": n_t, "k": label, "metric": mt, "n": len(v), "mean": float(v[mt].mean()),
                             "sd": float(v[mt].std(ddof=1))} for mt in METRICS]
    return pd.DataFrame(out)


def few_shot(d: pd.DataFrame) -> pd.DataFrame:
    return d[d.n_t.astype(str) != "pool"]


def named(d: pd.DataFrame, names: dict) -> pd.DataFrame:
    """Thay cột comparison bằng hai cột strategy, reference; tên lạ thì dừng."""
    pairs = [names[c] for c in d.comparison]
    return d.assign(strategy=[a for a, _ in pairs], reference=[b for _, b in pairs])


def must_agree(gate: str, a: pd.DataFrame, b: pd.DataFrame, keys: list, pairs: list) -> int:
    """Mọi dòng của b phải có trong a và trùng giá trị."""
    m = b.merge(a, on=keys, how="left", indicator=True, validate="one_to_one", suffixes=("_b", "_a"))
    if (m._merge != "both").any():
        raise SystemExit(f"{gate}: {int((m._merge != 'both').sum())} dòng không ghép được")
    for x, y in pairs:
        x, y = (f"{x}_a", f"{y}_b") if x == y else (x, y)
        worst = float((m[x] - m[y]).abs().max())
        if not worst <= TOLERANCE:
            raise SystemExit(f"{gate}: {x} và {y} lệch tối đa {worst:.3g}")
    print(f"{gate}: {len(m)} dòng trùng", flush=True)
    return len(m)


# ------------------------------------------------------------------------------------------------- ghi, đọc lại
def cell_value(v, column: str):
    if v is None or v is pd.NA or (isinstance(v, (float, np.floating)) and np.isnan(v)):
        return None
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, np.generic):
        v = v.item()
    if column == "Samples per class":
        return "full pool" if v == "pool" else int(v)
    if column == "Panel size k":
        return "mean of 2, 3 and 5" if str(v) == K_AVG else int(v)
    return v


def number_format(column: str, v) -> str:
    if not isinstance(v, float):
        return "General"
    return "0.00E+00" if column.startswith("p ") else "0.0000"


def check_text(sheets: dict) -> None:
    for sheet, blocks in sheets.items():
        for title, t in blocks:
            texts = [(title, "title")] + [(c, "column") for c in t.columns]
            for c in t.columns:
                if c not in ("Gene", "Value") and not pd.api.types.is_numeric_dtype(t[c]):
                    texts += [(v, c) for v in t[c].dropna().unique() if isinstance(v, str)]
            for text, where in texts:
                if VIETNAMESE.search(text) or INTERNAL.search(text):
                    raise SystemExit(f"{sheet}, {where}: còn tên nội bộ hoặc tiếng Việt: {text!r}")


def layout(blocks: list):
    """(dòng tiêu đề, dòng tên cột, dòng dữ liệu đầu) của từng bảng; giữa hai bảng có một dòng trống."""
    row = 1
    for title, t in blocks:
        yield title, t, row, row + 1, row + 2
        row += len(t) + 3


def write_workbook(path: Path, sheets: dict) -> Path:
    wb = Workbook()
    wb.remove(wb.active)
    plain, bold = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    for sheet, blocks in sheets.items():
        ws = wb.create_sheet(sheet)
        width = {}
        for title, t, top, head, first in layout(blocks):
            ws.cell(top, 1, title).font = bold
            for j, c in enumerate(t.columns, 1):
                ws.cell(head, j, c).font = bold
                ws.cell(head, j).alignment = Alignment(wrap_text=True, vertical="top")
                width[j] = max(width.get(j, 10), min(len(c), 18) + 2)
                for i, v in enumerate(t[c].tolist()):
                    v = cell_value(v, c)
                    if v is None:
                        continue
                    x = ws.cell(first + i, j, v)
                    x.font, x.number_format = plain, number_format(c, v)
                    if isinstance(v, str):
                        width[j] = max(width[j], min(len(v) + 2, 90 if sheet == "Read me" else 46))
                        if len(v) > 88:
                            x.alignment = Alignment(wrap_text=True, vertical="top")
        for j, w in width.items():
            ws.column_dimensions[get_column_letter(j)].width = w
        if len(blocks) == 1:
            ws.freeze_panes = "A3"
    wb.save(path)
    return path


def verify_workbook(path: Path, sheets: dict) -> int:
    wb, n = load_workbook(path), 0
    if wb.sheetnames != list(sheets):
        raise SystemExit(f"G5: tên sheet khác: {wb.sheetnames}")
    for sheet, blocks in sheets.items():
        ws = wb[sheet]
        grid = list(ws.iter_rows(values_only=True))
        for title, t, top, head, first in layout(blocks):
            if grid[top - 1][0] != title or list(grid[head - 1][:len(t.columns)]) != list(t.columns):
                raise SystemExit(f"G5: {sheet}, {title}: tiêu đề hoặc tên cột khác")
            for j, c in enumerate(t.columns):
                for i, v in enumerate(t[c].tolist()):
                    got, want = grid[first - 1 + i][j], cell_value(v, c)
                    same = np.isclose(got, want, rtol=1e-14, atol=0) if isinstance(want, float) and got is not None else got == want
                    if not same:
                        raise SystemExit(f"G5: {sheet}, {title}, dòng {i}, {c}: {got!r} khác {want!r}")
                    n += 1
    print(f"G5: {n} ô đọc lại trùng", flush=True)
    return n


# ------------------------------------------------------------------------------------------------- dựng sheet
BASE = {"strategy": "Strategy", "reference": "Reference", "cohort": "Cohort", "pool_set": "Cohorts combined", "cohorts": "Cohorts included", "n_t": "Samples per class",
        "k": "Panel size k", "n": "Units", "mean": "Mean", "sd": "SD", "gene": "Gene", "delta": "Difference", "se": "SE", "ci95_low": "95% CI low",
        "ci95_high": "95% CI high", "lower": "One-sided 95% lower bound", "delta_ivw": "Difference (inverse-variance)", "se_ivw": "SE (inverse-variance)",
        "ci95_ivw_low": "95% CI low (inverse-variance)", "ci95_ivw_high": "95% CI high (inverse-variance)",
        "lower_ivw": "One-sided 95% lower bound (inverse-variance)", "delta_eq": "Difference (equal weights)", "se_eq": "SE (equal weights)",
        "ci95_eq_low": "95% CI low (equal weights)", "ci95_eq_high": "95% CI high (equal weights)",
        "lower_eq": "One-sided 95% lower bound (equal weights)", "q": "Cochran Q", "i2": "I²", "p_holm": "p (Holm)", "auroc_a_mean": "Mean AUROC, strategy",
        "auroc_b_mean": "Mean AUROC, reference", "source": "Source label", "phi": "Φ", "ci_low": "95% CI low", "ci_high": "95% CI high"}
CELL = ["strategy", "reference", "cohort", "n_t", "k", "delta", "se", "ci95_low", "ci95_high", "lower", "auroc_a_mean", "auroc_b_mean"]
POOL = ["strategy", "reference", "pool_set", "cohorts", "n_t", "delta_ivw", "se_ivw", "ci95_ivw_low", "ci95_ivw_high", "lower_ivw", "delta_eq", "se_eq",
        "ci95_eq_low", "ci95_eq_high", "lower_eq", "q", "i2"]


def cohort_name(v: str) -> str:
    return "all cohorts" if v == "all" else " ".join(x.upper() for x in str(v).split())


def shape(d: pd.DataFrame, columns: list, extra: dict | None = None) -> pd.DataFrame:
    d = d.copy()
    for c in ("cohort", "cohorts"):
        if c in d:
            d[c] = [cohort_name(str(v).replace(",", " ")) for v in d[c]]
    if "pool_set" in d:
        d["pool_set"] = [POOLS[v] for v in d.pool_set]
    return d[columns].rename(columns={**BASE, **(extra or {})}).reset_index(drop=True)


def with_ci(d: pd.DataFrame) -> pd.DataFrame:
    return d.assign(ci95_low=d.delta - m2.Z975 * d.se, ci95_high=d.delta + m2.Z975 * d.se)


def stability_long(d: pd.DataFrame, arms: dict) -> pd.DataFrame:
    return pd.concat([pd.DataFrame({"strategy": SHORT[a], "cohort": d.cohort, "n_t": d.n_t, "phi": d[f"phi_{a}"], "se": d[f"se_{a}"], "ci_low": d[f"ci_low_{a}"],
                                    "ci_high": d[f"ci_high_{a}"]}) for a in arms], ignore_index=True).dropna(subset=["phi"])


def build(T: dict, pers: dict, e6_config: dict) -> dict:
    """{sheet: [(tiêu đề, bảng)]}. T: {tên tệp: DataFrame}."""
    lm = level_metrics(pers, ARMS)
    by = {s: lm[lm.metric == s].drop(columns="metric") for s in METRICS}
    fs, au = few_shot, by["auroc"]
    key = ["cohort", "n_t", "strategy"]
    # G1, G2
    cells = T["rq2_cells"]
    ref = pd.concat([fs(cells).assign(strategy=[SHORT[c] for c in fs(cells).comparison], v=fs(cells).auroc_ref_mean),
                     fs(cells)[fs(cells).comparison == "target_only"].assign(strategy=SW, v=lambda d: d.auroc_mvp_mean)])[key + ["v"]]
    whole = fs(au[(au.k == K_AVG) | (au.strategy.isin(["IHC-2", "IHC-4"]))])
    must_agree("G1", whole, ref, key, [("mean", "v")])
    byk = fs(T["qd97a_decomposition_by_k_cells"])
    names = {"mvp": SW, "target_only": TO, "mvp|fixed|0|source": TO_SRC, "select_on_source": SOS, "pooled": POOLED}
    long = pd.concat([pd.DataFrame({"cohort": byk.cohort, "n_t": byk.n_t, "k": byk.k.astype(str), "strategy": [names[a] for a in byk[f"arm_{s}"]],
                                    "v": byk[f"auroc_{s}_mean"]}) for s in "ab"]).drop_duplicates(key + ["k"])
    must_agree("G2", fs(au), long, key + ["k"], [("mean", "v")])
    # G3, G4
    sec = T["qd97d_secondary_metrics"]
    sec = fs(sec[sec.level == "cohort"])
    sec = pd.concat([sec.assign(strategy=[names[a] for a in sec.arm], v=sec.arm_mean), sec[sec.arm == "target_only"].assign(strategy=SW, v=lambda d: d.mvp_mean)])
    k3 = fs(lm[lm.k == K_AVG])
    must_agree("G3", k3, sec[key + ["metric", "v"]], key + ["metric"], [("mean", "v")])
    e4m = T["e4_metrics"].assign(strategy=lambda d: [SHORT[a] for a in d.arm], v=lambda d: d["mean"], w=lambda d: d.sd)
    must_agree("G4", lm, e4m[key + ["k", "metric", "v", "w"]], key + ["k", "metric"], [("mean", "v"), ("sd", "w")])

    sheets = {"AUROC": [("AUROC by strategy, cohort, samples per class and panel size", shape(au, ["strategy", "cohort", "n_t", "k", "n", "mean", "sd"]))]}
    label = {"bacc": "Balanced accuracy", "mcc": "MCC", "logloss": "Log-loss", "brier": "Brier score"}
    wide = by["bacc"][["strategy", "cohort", "n_t", "k", "n"]].reset_index(drop=True)
    cols = {}
    for m, name in label.items():
        x = wide.merge(by[m], on=["strategy", "cohort", "n_t", "k", "n"], validate="one_to_one")
        wide[f"{m}.mean"], wide[f"{m}.sd"] = x["mean"], x["sd"]
        cols |= {f"{m}.mean": f"{name}, mean", f"{m}.sd": f"{name}, SD"}
    sheets["Secondary metrics"] = [("Secondary metrics by strategy, cohort, samples per class and panel size",
                                    shape(wide, ["strategy", "cohort", "n_t", "k", "n", *cols], cols))]

    main_cells = with_ci(fs(cells)).rename(columns={"k_avg": "k", "auroc_mvp_mean": "auroc_a_mean", "auroc_ref_mean": "auroc_b_mean"})
    diff = pd.concat([named(main_cells, MAIN), named(T["e4_differences_cells"], FULL)])
    pooled = pd.concat([named(fs(T["rq2_pooled"]), MAIN), named(T["e4_differences_pooled"], FULL)])
    gain = T["qd97a_decomposition_cells"].query("comparison in @GAIN")
    gain_pool = T["qd97a_decomposition_pooled"].query("comparison in @GAIN")
    abl = lambda name: with_ci(fs(T[name])).assign(k=K_AVG)  # noqa: E731
    sheets["Differences"] = [
        ("Difference in AUROC by cohort", shape(diff, CELL)),
        ("Difference in AUROC, combined cohorts", shape(pooled, [*POOL, "p_holm"])),
        ("Components of the gain over target-only selection, by cohort", shape(named(fs(gain), GAIN), CELL)),
        ("Components of the gain over target-only selection, combined cohorts", shape(named(fs(gain_pool), GAIN), POOL)),
        ("Choice of γ, by cohort", shape(named(abl("rq2_ablation_cells"), VARIANTS), CELL)),
        ("Choice of γ, combined cohorts", shape(named(fs(T["rq2_ablation_pooled"]), VARIANTS), POOL)),
        ("Four marker genes removed, by cohort", shape(named(abl("rq2_noihc_cells"), NO_MARKERS), CELL)),
        ("Four marker genes removed, combined cohorts", shape(named(fs(T["rq2_noihc_pooled"]), NO_MARKERS), POOL))]

    w = {"n_splits": "Splits", "mean_delta": "Mean difference", "median_delta": "Median difference", "n_positive": "Splits above 0", "n_negative": "Splits below 0",
         "p_wilcoxon": "p (Wilcoxon)", "label": "Label"}
    wc = ["strategy", "reference", "cohort", "n_t", "n_splits", "mean_delta", "median_delta", "ci_low", "ci_high", "n_positive", "n_negative"]
    lab = T["w6_cells"].assign(label=[v.replace("MVP", SW) for v in T["w6_cells"].label])
    wp = T["w6_pooled"].rename(columns={"pool": "pool_set"})
    sheets["20 splits"] = [
        ("Difference in AUROC over 20 splits, by cohort", shape(named(lab, W6), [*wc, "p_wilcoxon", "p_holm", "label"], w)),
        ("Difference in AUROC over 20 splits, by panel size", shape(named(T["w6_by_k"], W6), [*wc[:4], "k", *wc[4:]], w)),
        ("Difference in AUROC over 20 splits, combined cohorts",
         shape(named(wp, W6), ["strategy", "reference", "pool_set", "cohorts", "n_t", "delta_ivw", "se_ivw", "ci95_ivw_low", "ci95_ivw_high", "delta_eq", "ci95_eq_low",
                               "ci95_eq_high", "q", "i2"])),
        ("Further differences over 20 splits, descriptive", shape(named(T["w6_descriptive"], W6), wc, w))]

    phi = pd.concat([stability_long(fs(T["rq4_h4a_cells"]), ("mvp", "target_only", "to_source", "pooled", "select_on_source")),
                     stability_long(T["stability_published_cells"], ("ptlasso", "transglm"))])
    sp = [c for c in POOL if not c.startswith("lower")]
    comp = T["qd126c_stability_pooled"].query("comparison != 'dphi_total'")
    sheets["Stability"] = [
        ("Stability of the panels, mean over k = 2, 3 and 5", shape(phi, ["strategy", "cohort", "n_t", "phi", "se", "ci_low", "ci_high"])),
        ("Difference in stability, combined cohorts",
         shape(pd.concat([named(fs(T["rq4_h4a_pooled"]), STAB), named(T["stability_published_pooled"], STAB), named(fs(comp), STAB)]), sp))]

    g = T["rq2_gamma_distribution"].assign(strategy=lambda d: [SHORT[r] for r in d.rule])
    g["share"] = g.n_runs / g.groupby(["strategy", "cohort", "n_t", "k"]).n_runs.transform("sum")
    g = g.sort_values(["strategy", "cohort", "n_t", "k", "gamma"], key=lambda s: s.map(lambda v: 999 if v == "pool" else int(v)) if s.name == "n_t" else s)
    sheets["Gamma"] = [("Distribution of the chosen γ", shape(g, ["strategy", "cohort", "n_t", "k", "gamma", "n_runs", "share"],
                                                               {"gamma": "γ", "n_runs": "Runs", "share": "Share of runs"}))]

    f = T["e5_gene_frequency"].assign(strategy=lambda d: [SHORT[a] for a in d.arm])
    o = T["qd126a_overlap_by_k"].assign(strategy=SW, reference=lambda d: [SHORT[a] for a in d.other])
    sheets["Genes"] = [
        ("Selection frequency of genes", shape(f, ["strategy", "cohort", "n_t", "k", "gene", "n_selected", "n_runs", "frequency", "pi_source"],
                                               {"n_selected": "Panels with the gene", "n_runs": "Panels", "frequency": "Selection frequency", "pi_source": "πj"})),
        ("Overlap of the panels of source-weighted selection with simple transfer",
         shape(o, ["strategy", "reference", "cohort", "n_t", "k", "n", "mean", "p10", "p90", "share_identical", "share_disjoint"],
               {"n": "Runs", "mean": "Mean overlap", "p10": "10th percentile", "p90": "90th percentile", "share_identical": "Share of identical panels",
                "share_disjoint": "Share of disjoint panels"}))]

    m = e6_config["machine_of_the_locked_run"]
    if len({json.dumps(v, sort_keys=True) for v in m.values()}) != 1:
        raise SystemExit("cấu hình máy khác nhau giữa các cohort")
    m = next(iter(m.values()))
    pk = m["packages"]
    machine = pd.DataFrame([("Platform", m["platform"]), ("Processor", m["processor"]), ("CPU count", str(m["cpu_count"])), ("Python", m["python"]),
                            ("scikit-learn", pk["scikit-learn"]), ("NumPy", pk["numpy"]), ("SciPy", pk["scipy"]), ("pandas", pk["pandas"]),
                            ("Parallel runs", "four runs in parallel with one thread each")], columns=["Item", "Value"])
    sheets["Exact k"] = [
        ("Share of panels that reached exactly k genes, and selection time",
         shape(T["e6_exact_k_and_time"], ["cohort", "n_t", "n_rows", "n_exact_k", "share_exact_k", "n_filled_rows", "median_time_with_gamma_choice_s",
                                          "median_time_fixed_gamma_s"],
               {"n_rows": "Panels", "n_exact_k": "Panels with exactly k genes", "share_exact_k": "Share with exactly k genes",
                "n_filled_rows": "Panels filled by F-test", "median_time_with_gamma_choice_s": "Median time with choice of γ (s)",
                "median_time_fixed_gamma_s": "Median time with fixed γ (s)"})), ("Machine", machine)]

    pc = [T["qd126b_fallback_cells"], T["qd182_cells"], T["e3_cells"], T["qd97b_true_vs_shuffled_cells"]]
    pp = [T["qd126b_fallback_pooled"], T["qd182_pooled"], T["e3_pooled"], T["qd97b_true_vs_shuffled_pooled"]]
    sheets["Permuted labels"] = [
        ("Difference in AUROC with permuted source labels, by cohort", shape(named(pd.concat([fs(d) for d in pc]), PERMUTED), CELL)),
        ("Difference in AUROC with permuted source labels, combined cohorts", shape(named(pd.concat([fs(d) for d in pp]), PERMUTED), POOL))]

    sheets["Other label"] = other_label(T)
    e = {"mean_genes_replaced": "Mean number of genes replaced", "pi_brought_in": "Mean πj, brought in", "auroc_brought_in": "Mean target AUROC, brought in",
         "auroc_source_brought_in": "Mean source AUROC, brought in", "pi_left_out": "Mean πj, left out", "auroc_left_out": "Mean target AUROC, left out",
         "auroc_source_left_out": "Mean source AUROC, left out", "direction": "Direction", "n_runs": "Runs", "share_of_runs": "Share of runs", "pi_source": "πj",
         "auroc_target": "Target AUROC", "auroc_source": "Source AUROC", "auroc_target_oriented": "Target AUROC, source direction",
         "on_platform": "In the gene space of the cohort", "high_pi_here": "πj at least 0.5 in this cohort", "threshold": "Threshold",
         "n_ambiguous": "Runs with more than one solution", "err_luad_low": "LUAD error rate, low", "err_luad_high": "LUAD error rate, high",
         "err_lusc_low": "LUSC error rate, low", "err_lusc_high": "LUSC error rate, high"}
    genes = T["e1a_replacements_genes"].assign(direction=lambda d: [{"brought_in": "brought in", "left_out": "left out"}[v] for v in d.direction])
    err = T["e1c_class_errors"].assign(strategy=lambda d: [SHORT[a] for a in d.arm], threshold=lambda d: [v if v == "tuned" else float(v) for v in d.threshold])
    c = lambda t, first: shape(t, first + [x for x in t.columns if x in e and x not in first], e)  # noqa: E731
    sheets["GSE42127"] = [
        ("Genes that differ between source-weighted selection and select-on-source, summary", c(T["e1a_replacements_summary"], ["cohort", "n_t", "k"])),
        ("Genes that differ between source-weighted selection and select-on-source, by gene", c(genes, ["cohort", "n_t", "k", "direction", "gene"])),
        ("Genes with πj of at least 0.5 in any cohort", c(T["e1b_high_pi_genes"], ["cohort", "gene"])),
        ("Error rates by class", c(err, ["strategy", "cohort", "n_t", "k"]))]
    return sheets


def other_label(T: dict) -> list:
    def split(d):
        d = d[~d.comparison.str.endswith("__permuted")]
        out = []
        for v in d.comparison:
            pair, src = v.split("__")[0], v.split("__")[1]
            if src.endswith("_minus_permuted"):
                src = src.removesuffix("_minus_permuted")
                out.append((SHORT[pair], SHORT[pair] + PERM, src))
            else:
                a, b = pair.split("_minus_")
                out.append((SHORT[a], SHORT[b], src))
        return d.assign(strategy=[x[0] for x in out], reference=[x[1] for x in out], source=[SOURCES[x[2]] for x in out])
    src = lambda name: T[name][T[name].source != "permuted"].assign(source=lambda d: [SOURCES[s] for s in d.source])  # noqa: E731
    arm = lambda d: d.assign(strategy=[SHORT[a] for a in d.arm])  # noqa: E731
    lab = src("e8_labels").assign(rule=lambda d: [RULES[r] for r in d.rule])
    stab = T["e8_stability"]
    stab = arm(stab[~stab.source.isin(["permuted", "none"])].assign(source=lambda d: [SOURCES[s] for s in d.source]))
    return [("Difference in AUROC with sex as the source label, by cohort", shape(split(T["e8_cells"]), ["source", *CELL])),
            ("Difference in AUROC with sex as the source label, combined cohorts", shape(split(T["e8_pooled"]), ["source", *POOL])),
            ("Labels of the reading rules", shape(lab, ["rule", "source", "n_t", "cohorts", "label"], {"rule": "Rule", "label": "Label"})),
            ("Stability of the panels", shape(stab, ["source", "strategy", "cohort", "n_t", "phi", "n_runs"], {"n_runs": "Runs"})),
            ("Distribution of the chosen γ", shape(arm(src("e8_gamma")), ["source", "strategy", "cohort", "n_t", "gamma", "n", "share"],
                                                   {"gamma": "γ", "n": "Panels", "share": "Share of panels"})),
            ("Composition of the panels", shape(arm(src("e8_panels")), ["source", "strategy", "cohort", "n_t", "share_on_chromosome_y", "share_pi_ge_0.5", "n_panels"],
                                                {"share_on_chromosome_y": "Share of genes on chromosome Y", "share_pi_ge_0.5": "Share of genes with πj at least 0.5",
                                                 "n_panels": "Panels"})),
            ("Source models", shape(src("e8_source_summary"), ["source", "cohort", "n_source", "label_agreement_with_histology", "pi_max", "genes_pi_ge_0.5",
                                                               "genes_pi_gt_0", "y_genes_pi_ge_0.5"],
                                    {"n_source": "Source samples", "label_agreement_with_histology": "Agreement of the label with histology", "pi_max": "Largest πj",
                                     "genes_pi_ge_0.5": "Genes with πj at least 0.5", "genes_pi_gt_0": "Genes with πj above 0",
                                     "y_genes_pi_ge_0.5": "Genes on chromosome Y with πj at least 0.5"})),
            ("Genes with the largest πj", shape(src("e8_source_genes"), ["source", "cohort", "rank", "gene", "pi", "on_chromosome_y", "pi_true_labels"],
                                                {"rank": "Rank", "pi": "πj", "on_chromosome_y": "On chromosome Y", "pi_true_labels": "πj with the true labels"}))]


ABOUT = {
    "AUROC": "Mean and SD of the AUROC of every strategy.",
    "Secondary metrics": "Balanced accuracy, MCC, log-loss and Brier score for the same cells.",
    "Differences": "Paired differences in AUROC, strategy minus reference, by cohort and for combined cohorts.",
    "20 splits": "Sensitivity analysis over 20 random splits. p values: two-sided exact Wilcoxon signed-rank test with ties, Holm correction over the 11 cells of each comparison.",
    "Stability": "Stability Φ of Nogueira and others over 20 training sets. Φ is not reported for the full pool, where only five training sets differ.",
    "Gamma": "Values of γ chosen by cross-validation on the training set.",
    "Genes": "How often each gene was selected, and the overlap of panels.",
    "Exact k": "Share of panels that reached exactly k genes, selection time and machine.",
    "Permuted labels": "Results after the source labels had been permuted at random.",
    "Other label": "Results when the source model was trained on sex in place of the histological subtype.",
    "GSE42127": "Descriptive comparison with simple transfer on GSE42127. GSE37745 was analysed in the same way for reference."}
COLUMNS = {
    "Strategy": "The selection strategy. In tables of differences, the first term of the difference.", "Reference": "The second term of the difference.",
    "Cohort": "Target cohort (GEO accession).", "Cohorts combined": "Set of cohorts in a combined estimate.",
    "Cohorts included": "Cohorts that have the level and enter the estimate.",
    "Samples per class": "Labelled target samples per class in the training set (nT), or the full training pool.",
    "Panel size k": "Number of genes, or the mean over k = 2, 3 and 5, taken within each run before any other step.",
    "Units": "Values behind the mean and SD: 20 runs (five splits, four subsets), or five splits for the full pool.",
    "Difference": "Difference in AUROC (0 to 1 scale), strategy minus reference.", "SE": "Standard error. AUROC: two-level bootstrap over splits and test patients. Φ: asymptotic; for a difference, the two strategies are treated as independent. Sheet 20 splits: bootstrap over splits.",
    "95% CI low, 95% CI high": "Two-sided 95% confidence interval: normal approximation, or percentiles of the bootstrap in the sheet 20 splits.", "One-sided 95% lower bound": "Bound used by the non-inferiority rules.",
    "(inverse-variance), (equal weights)": "The two ways of combining cohorts.", "Cochran Q, I²": "Heterogeneity between cohorts; I² runs from 0 to 1.",
    "p (Holm)": "Holm-adjusted p value. In the sheet Differences it is given only for H1 (difference above 0) and H2 (difference above −0.01).",
    "p (Wilcoxon)": "Unadjusted p value.", "Label": "Reading label fixed before the results were opened.", "Φ": "Stability of the panels; 1 means identical panels.",
    "πj": "Share of source models in which gene j was selected (0 to 1).", "γ": "Strength of the source weights.",
    "Median time (s)": "Wall time in seconds of one run for all five panel sizes.",
    "Source label": "Label used to train the source model. In the balanced source, sex is balanced within each subtype.",
    "Runs with more than one solution": "Error rates over 20 splits were derived from balanced accuracy and MCC. Low and high give the range where more than one pair fits.",
    "Threshold": "Decision threshold on the predicted probability; tuned means chosen on the training set.",
    "Target AUROC, source direction": "Single-gene AUROC in the target, oriented as in the source; below 0.5 means that the direction is reversed."}
NAMES = {
    SW: "The proposed method, with γ chosen from 0.5, 1 and 2.", SW0: "Variant whose choice of γ also includes 0.", TO: "Selection on the target training set only.",
    TO_SRC: "Selection on the target without weights, from the genes kept by the prefilter on the source (P).",
    "source-weighted, γ fixed at 0.5, 1 or 2": "The proposed method without the choice of γ.", SOS: "Genes selected on the source, classifier fitted on the target.",
    POOLED: "Genes selected on source and target together.", "IHC-2, IHC-4": "Marker panels of two and four genes, only at k = 2 and k = 4.",
    "ptLasso, Trans-GLM": "Published transfer methods.", "marker genes removed": "The four marker genes were removed from the candidate genes."}
ABBREVIATIONS = {"AUROC": "area under the receiver operating characteristic curve", "CI": "confidence interval", "GEO": "Gene Expression Omnibus",
                 "IHC": "immunohistochemistry", "LUAD": "lung adenocarcinoma", "LUSC": "lung squamous cell carcinoma", "MCC": "Matthews correlation coefficient",
                 "SD": "standard deviation", "SE": "standard error"}
NOTES = [
    "Strategies that use only the source for selection, and pooled selection, were not run at 40 samples per class or with the full pool.",
    "With the full pool the four subsets of a split share one training set. The unit is therefore the split, and SD, SE and CI rest on five values.",
    "Full-pool rows are given for AUROC, secondary metrics and the main differences. They are omitted from the other tables of differences and from stability.",
    "In the sheet Gamma, the full-pool rows count 20 selections, four for each split, which differ only in the folds of cross-validation.",
    "SE of select-on-source stability is empty where all panels were identical.",
    "An empty cell means that the quantity is not defined or was not planned. A combined inverse-variance estimate is not defined when a cohort has an SE of 0.",
    "In the sheet Other label, a label rests on equal weights alone where the inverse-variance estimate is not defined.",
    "The decimal separator is a point. Cells hold more digits than they show."]


def read_me(sheets: dict) -> list:
    rows = [{"Sheet": s, "Table": t, "First row": top, "Rows of data": len(d), "Content": ABOUT[s]} for s, b in sheets.items() for t, d, top, _, _ in layout(b)]
    two = lambda d, a, b: pd.DataFrame(list(d.items()), columns=[a, b])  # noqa: E731
    return [("Contents", pd.DataFrame(rows)), ("Strategies", two(NAMES, "Name", "Meaning")), ("Columns", two(COLUMNS, "Column", "Meaning and unit")),
            ("Abbreviations", two(ABBREVIATIONS, "Abbreviation", "Meaning")), ("Notes", pd.DataFrame({"Note": NOTES}))]


LOCKED = {"RQ2_tables": ("rq2_cells", "rq2_pooled"), "RQ2_qd97_tables": ("qd97a_decomposition_by_k_cells", "qd97a_decomposition_cells", "qd97a_decomposition_pooled",
          "qd97b_true_vs_shuffled_cells", "qd97b_true_vs_shuffled_pooled", "qd97d_secondary_metrics"),
          "RQ4_tables": ("rq2_ablation_cells", "rq2_ablation_pooled", "rq2_noihc_cells", "rq2_noihc_pooled", "rq2_gamma_distribution", "rq4_h4a_cells", "rq4_h4a_pooled"),
          "RQ2_qd126_tables": ("qd126a_overlap_by_k", "qd126b_fallback_cells", "qd126b_fallback_pooled", "qd126c_stability_pooled"),
          "RQ2_qd182_tables": ("qd182_cells", "qd182_pooled")}
E_FILES = {"e1_tables_": ("e1a_replacements_genes", "e1a_replacements_summary", "e1b_high_pi_genes", "e1c_class_errors"),
           "e2_w6_tables_": ("w6_cells", "w6_by_k", "w6_pooled", "w6_descriptive"), "e3_tables_": ("e3_cells", "e3_pooled"),
           "e4_tables_": ("e4_differences_cells", "e4_differences_pooled", "e4_metrics"), "e5_tables_": ("e5_gene_frequency",), "e6_tables_": ("e6_exact_k_and_time",),
           "stability_published_": ("stability_published_cells", "stability_published_pooled"),
           "e8_tables_": ("e8_cells", "e8_pooled", "e8_labels", "e8_stability", "e8_gamma", "e8_panels", "e8_source_summary", "e8_source_genes")}


def read_tables(locked: Path, e_dir: Path) -> tuple[dict, list, dict]:
    def member(z, end):
        hits = [n for n in z.namelist() if n.endswith(end)]
        if len(hits) != 1:
            raise SystemExit(f"{z.filename}: cần đúng một {end}, thấy {len(hits)}")
        return z.read(hits[0])

    csv = lambda z, end: pd.read_csv(io.BytesIO(member(z, end)), encoding="utf-8-sig", dtype={"n_t": str})  # noqa: E731
    T, used, e6 = {}, [locked], {}
    with zipfile.ZipFile(locked) as z:
        for folder, names in LOCKED.items():
            T |= {n: csv(z, f"{folder}/{n}.csv") for n in names}
    for prefix, names in E_FILES.items():
        hits = [p for p in sorted(e_dir.glob(prefix + "*_results.zip")) if re.fullmatch(prefix + r"[0-9a-f]{7}_results\.zip", p.name)]
        if len(hits) != 1:
            raise SystemExit(f"{e_dir}: cần đúng một gói {prefix}<commit>, thấy {len(hits)}")
        used.append(hits[0])
        with zipfile.ZipFile(hits[0]) as z:
            T |= {n: csv(z, f"RQ2_e8_tables/{n}.csv" if prefix == "e8_tables_" else f"/{n}.csv") for n in names}
            if prefix == "e6_tables_":
                e6 = json.loads(member(z, "E6_tables/config.json"))
    return T, used, e6


def main(argv=None, script=__file__) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("--rq2", "--r-input", "--locked", "--e-packages"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args(argv)
    prov = start_run(script, params={k: str(v) for k, v in vars(args).items()})
    t0 = time.time()
    T, used, e6 = read_tables(args.locked, args.e_packages)
    data, report = m2.load_inputs(args.rq2, C.FEWSHOT_COHORTS)
    m2.check_gate(report)
    r = m2.load_r_inputs(args.r_input, C.FEWSHOT_COHORTS)
    pers = {c: pd.concat([data[c][0], r[c][0]], ignore_index=True) for c in data}
    sheets = build(T, pers, e6)
    sheets = {"Read me": read_me(sheets), **sheets}
    check_text(sheets)
    print("G6: không còn tên nội bộ", flush=True)
    out = results_dir(args.out)
    path = write_workbook(out / FILE, sheets)
    cells = verify_workbook(path, sheets)
    if path.stat().st_size > MAX_BYTES:
        raise SystemExit(f"{path.name}: {path.stat().st_size} byte, quá 20 MB")
    files = [args.rq2, args.r_input, *used]
    write_config(out, prov, {"experiment": OUT, "request": "2026-12-26, section 4", "input_sha256": {p.name: sha256(p) for p in files}, "output_sha256": sha256(path),
                             "cells_verified": cells, "rows": {s: {t: len(d) for t, d in b} for s, b in sheets.items()}, "elapsed_s": time.time() - t0,
                             "versions": all_versions()}, data_files=files)
    print(f"{path} · {path.stat().st_size / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
