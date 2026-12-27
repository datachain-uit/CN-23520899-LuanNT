"""Bảng của đối chứng E8 (bài 2): nguồn trả lời tốt một câu hỏi KHÁC, với nhãn nguồn là giới tính. Không chạy lại mô hình.

Đặc tả, tên so sánh và quy tắc đọc chốt ngày 26/12/2026, trước khi có bất kỳ lần chạy nào với nhãn giới tính, và sau khi đã xem kết quả chính cùng kết quả
nhãn nguồn hoán vị. Script và test phải được commit và push TRƯỚC khi mở kết quả.

Ba nguồn: "permuted" (nhãn LUAD / LUSC hoán vị, đã có), "sex" (giới tính, đủ 1016 mẫu), "sex_balanced" (giới tính, cân bằng trong từng loại mô học, 738 mẫu).
Bốn nhánh ở mỗi nguồn: weighted (phương pháp, m5_pos), option (biến thể cho phép γ = 0, m5_cv), select_on_source, pooled. Mọi hiệu Δ = a − b ghép cặp trên cùng
test_T, trung bình k ∈ {2, 3, 5}, n_T ∈ {5, 10, 20}, bootstrap hai tầng của make_rq2_tables.py (khoá "e8"); từng cohort, gộp GPL570 (nghịch đảo phương sai và
trọng số bằng nhau), bốn cohort là độ nhạy. Không có p.

    <nhánh>_minus_target_only__<nguồn>                     mức mất hoặc lợi so với target-only
    weighted_minus_select_on_source__<nguồn>, weighted_minus_pooled__<nguồn>, option_minus_…   so trực tiếp với chuyển giao đơn giản
    <nhánh>__<nguồn>_minus_permuted                        nguồn trả lời câu hỏi khác so với nhãn hoán vị

QUY TẮC ĐỌC, ở từng n_T, trên bản gộp GPL570, dùng cả hai cách gộp:
  R1  "advantage holds" khi khoảng tin cậy 95 % hai phía của weighted − select_on_source VÀ của weighted − pooled nằm trên 0, ở CẢ HAI nguồn giới tính.
      Bài chỉ được viết rằng phương pháp mất ít hơn chuyển giao đơn giản với nguồn trả lời câu hỏi khác ở những mức có nhãn này. Không mức nào đạt: lợi thế
      chỉ đúng với nhãn ngẫu nhiên.
  R2  "loss within 0.01" khi cận dưới một phía 95 % của option − target_only lớn hơn −0,01, ở CẢ HAI nguồn giới tính: lựa chọn γ = 0 che được loại nguồn này.
  R3  "worse than permuted" khi khoảng 95 % của weighted__<nguồn> − permuted nằm dưới 0; "better than permuted" khi nằm trên 0; còn lại "no clear difference".
      Báo cho từng nguồn giới tính.
Khi một cohort có SE = 0 (hai nhánh trùng hệt), bản nghịch đảo phương sai không xác định: chỉ xét trọng số bằng nhau, cột ivw_undefined đánh dấu.
Mọi ô đều phải báo, kể cả ô bất lợi. GSE42127 báo riêng, không dùng cho quy tắc.

    python scripts/make_e8_tables.py --rq2 rq2_mvp_1b7c021_results.zip --permuted-mvp rq4_h4b_noihc_d74b8c0_results.zip \\
        --permuted-d3 qd182_d3_shuffled_c36c8c7_results.zip --sex e8_sexlabel_<commit>_results.zip --sex-balanced e8_sexbalanced_<commit>_results.zip \\
        --locked-tables rq2_rq4_all_43b36e9_results.zip

--locked-tables: cổng G5, hiệu của nguồn "permuted" phải trùng các bảng đã khoá (lệch tối đa 1e-12). --only-permuted: chỉ tính nguồn "permuted", để thử script
trên gói đã khoá trước khi có kết quả E8. Đầu ra: results/survey_v2/RQ2_e8_tables/{e8_cells, e8_pooled, e8_labels, e8_source_summary, e8_source_genes,
e8_panels, e8_stability, e8_gamma}.csv và config.json.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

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


m97 = _load("make_qd97_tables_for_e8", "make_qd97_tables.py")
m2, m4 = m97.m2, m97.m4
TAG = "e8"
N_T = ("5", "10", "20")
K_AVG = tuple(m2.K_AVG)
MARGIN = 0.01
TOLERANCE = 1e-12
SEX_SOURCES = ("sex", "sex_balanced")
FOLDERS = {"permuted": ("RQ2_mvp_shuffled", "RQ2_d3_shuffled"), "sex": ("RQ2_mvp_sexlabel", "RQ2_d3_sexlabel"),
           "sex_balanced": ("RQ2_mvp_sexbalanced", "RQ2_d3_sexbalanced")}
ARMS = ("weighted", "option", "select_on_source", "pooled")
SIMPLE = ("select_on_source", "pooled")
Y_GENES = ("RPS4Y1", "RPS4Y2", "DDX3Y", "KDM5D", "EIF1AY", "USP9Y", "UTY", "ZFY", "TMSB4Y", "NLGN4Y", "PCDH11Y", "TBL1Y", "AMELY", "SRY")
DESCRIPTIVE = "mô tả (E8; đặt ra 26/12/2026, sau kết quả chính và kết quả nhãn hoán vị)"
R1 = {True: "advantage holds", False: "advantage not shown"}
R2 = {True: "loss within 0.01", False: "not shown"}
LOCKED = (  # (tệp, tên so sánh trong bảng đã khoá, tên ở đây) cho cổng G5
    ("RQ4_tables/rq4_h4b_cells.csv", "h4b_mvp_shuffled_vs_target_only", "weighted_minus_target_only__permuted"),
    ("RQ2_qd182_tables/qd182_cells.csv", "sos_shuffled_vs_target_only", "select_on_source_minus_target_only__permuted"),
    ("RQ2_qd182_tables/qd182_cells.csv", "pooled_shuffled_vs_target_only", "pooled_minus_target_only__permuted"),
    ("RQ2_qd126_tables/qd126b_fallback_cells.csv", "m5_cv_shuffled_vs_target_only", "option_minus_target_only__permuted"),
)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rq2", type=Path, required=True, help="zip của JOB rq2_mvp (target-only và π nhãn thật)")
    ap.add_argument("--permuted-mvp", type=Path, required=True, help="zip của JOB rq4_h4b_noihc (RQ2_mvp_shuffled)")
    ap.add_argument("--permuted-d3", type=Path, required=True, help="zip của JOB qd182_d3_shuffled (RQ2_d3_shuffled)")
    ap.add_argument("--sex", type=Path, default=None, help="zip của JOB e8_sexlabel")
    ap.add_argument("--sex-balanced", type=Path, default=None, help="zip của JOB e8_sexbalanced")
    ap.add_argument("--locked-tables", type=Path, default=None, help="zip bảng đã khoá, cho cổng G5")
    ap.add_argument("--only-permuted", action="store_true", help="chỉ tính nguồn permuted (thử script trước khi có kết quả E8)")
    ap.add_argument("--cohorts", nargs="+", default=list(C.FEWSHOT_COHORTS))
    ap.add_argument("--n-boot", type=int, default=C.BOOTSTRAP_N)
    ap.add_argument("--out", default="RQ2_e8_tables")
    args = ap.parse_args(argv)
    if not args.only_permuted and (args.sex is None or args.sex_balanced is None):
        ap.error("cần cả --sex và --sex-balanced: quy tắc R1, R2 dùng hai nguồn giới tính (hoặc --only-permuted)")
    return args


# ------------------------------------------------------------------------------------------------- đọc và kiểm trước khi mở
def read_table(src: Path, member: str) -> pd.DataFrame:
    if Path(src).suffix == ".zip":
        with zipfile.ZipFile(src) as zf:
            hit = [n for n in zf.namelist() if n.endswith("/" + member) or n == member]
            if len(hit) != 1:
                raise SystemExit(f"{src}: cần đúng một {member}, thấy {len(hit)}")
            return pd.read_csv(io.BytesIO(zf.read(hit[0])), dtype={"n_t": str}, float_precision="round_trip", encoding="utf-8-sig")
    return pd.read_csv(Path(src) / member, dtype={"n_t": str}, float_precision="round_trip", encoding="utf-8-sig")


def is_target_only(d: pd.DataFrame) -> pd.Series:
    return (d.method == "mvp") & (d.gamma == 0) & (d.prefilter_space == "target")


def run_keys(d: pd.DataFrame) -> list:
    return list(zip(d.n_t.astype(str), d.k.astype(int), d.split.astype(int), d.subset.astype(int)))


def check_source(source: str, cfg_mvp: dict, cfg_d3: dict) -> dict:
    """Hai nhánh của một nguồn phải dùng cùng nhãn nguồn. Chỉ đọc config, không đọc AUROC."""
    keys = ("shuffle_seed", "shuffle_label_agreement") if source == "permuted" else ("source_label", "source_label_counts", "source_label_by_class", "source_label_seed")
    out = {}
    for c, a in cfg_mvp.items():
        b = cfg_d3[c]
        if source == "permuted" and not (a.get("source_labels_shuffled") and b.get("source_labels_shuffled")):
            raise SystemExit(f"{c}: thiếu source_labels_shuffled = true")
        if source != "permuted" and not (a.get("source_label") == b.get("source_label") == source):
            raise SystemExit(f"{c}: source_label là {a.get('source_label')!r} và {b.get('source_label')!r}, cần {source!r}")
        diff = [k for k in (*keys, "source_sha256") if a.get(k) != b.get(k)]
        if diff:
            raise SystemExit(f"{c}, nguồn {source}: hai nhánh khác nhau ở {diff}, dừng và báo")
        out[c] = {k: b.get(k) for k in keys}
    return out


def check_runs(source: str, main: dict, mvp: dict, d3: dict) -> int:
    """Mỗi nhánh có đúng mọi lần chạy của target-only lần chính ở n_T ∈ {5, 10, 20}; target-only trong cùng thư mục trùng lần chính."""
    total = 0
    for c, (per, _) in main.items():
        base = per[is_target_only(per) & (per.gamma_rule == "fixed") & per.n_t.astype(str).isin(N_T)]
        want = set(run_keys(base))
        frames = {"weighted": mvp[c][0].query("method == 'mvp' and gamma_rule == 'm5_pos'"), "option": mvp[c][0].query("method == 'mvp' and gamma_rule == 'm5_cv'"),
                  **{a: d3[c][0][d3[c][0].method == a] for a in SIMPLE}}
        for arm, f in frames.items():
            got = run_keys(f[f.n_t.astype(str).isin(N_T)])
            if len(got) != len(set(got)) or set(got) != want:
                raise SystemExit(f"{c}, nguồn {source}: nhánh {arm} không đúng tập lần chạy của target-only lần chính")
        own = mvp[c][0]
        own = own[is_target_only(own) & (own.gamma_rule == "fixed") & own.n_t.astype(str).isin(N_T)]
        a, b = (f.assign(n_t=f.n_t.astype(str)).set_index(["split", "subset", "n_t", "k"]).auroc.sort_index() for f in (own, base))
        if not a.index.equals(b.index) or float(np.abs(a - b).max()) > TOLERANCE:
            raise SystemExit(f"{c}, nguồn {source}: target-only khác lần chạy chính, dừng và báo")
        total += len(want)
    return total


def _slim(per: pd.DataFrame, sc: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chỉ giữ k ∈ {2, 3, 5} và n_T ∈ {5, 10, 20}, để ghép điểm nhanh hơn."""
    return tuple(f[f.n_t.astype(str).isin(N_T) & f.k.isin(K_AVG)] for f in (per, sc))


def merge(main: dict, sources: dict) -> dict:
    """{cohort: (per_run, scores)}: target-only của lần chính và bốn nhánh của mỗi nguồn, method đổi tên thành weighted__<nguồn>, select_on_source__<nguồn>, …"""
    out = {}
    for c, (per, sc) in main.items():
        per, sc = _slim(per, sc)
        frames = [(per[is_target_only(per)], sc[is_target_only(sc)])]
        for source, (mvp, d3) in sources.items():
            p, s = m4.relabel(*_slim(*mvp[c]), f"mvp__{source}")
            frames.append((p[p.method == f"mvp__{source}"], s[s.method == f"mvp__{source}"]))
            names = {a: f"{a}__{source}" for a in SIMPLE}
            frames.append(tuple(f[f.method.isin(names)].assign(method=lambda x: x.method.map(names)) for f in _slim(*d3[c])))
        out[c] = (pd.concat([f[0] for f in frames], ignore_index=True), pd.concat([f[1] for f in frames], ignore_index=True))
    return out


# ------------------------------------------------------------------------------------------------- so sánh, gộp, quy tắc đọc
def arm(name: str, source: str) -> str:
    rule = {"weighted": "m5_pos", "option": "m5_cv"}.get(name)
    return f"mvp__{source}|{rule}||" if rule else f"{name}__{source}"


def specs(sources) -> list:
    out = []
    for s in sources:
        out += [(f"{a}_minus_target_only__{s}", arm(a, s), "target_only", N_T) for a in ARMS]
        out += [(f"{a}_minus_{b}__{s}", arm(a, s), arm(b, s), N_T) for a in ("weighted", "option") for b in SIMPLE]
    if "permuted" in sources:
        out += [(f"{a}__{s}_minus_permuted", arm(a, s), arm(a, "permuted"), N_T) for s in sources if s != "permuted" for a in ARMS]
    return out


def tables(merged: dict, sources, n_boot: int) -> dict:
    out = m97.paired(merged, specs(sources), n_boot, tag=TAG)
    pooled = out["pooled"].copy()
    pooled["family"] = DESCRIPTIVE
    pooled["ivw_undefined"] = pooled.delta_ivw.isna()
    return {"cells": out["cells"], "pooled": pooled}


def _above(row, column: str, bound: float) -> bool:
    """Cận `column` (ivw và eq) lớn hơn bound ở cả hai cách gộp; bản ivw không xác định thì chỉ xét trọng số bằng nhau."""
    return bool((row[f"{column.format('ivw')}"] > bound or row.ivw_undefined) and row[f"{column.format('eq')}"] > bound)


def labels(pooled: pd.DataFrame) -> pd.DataFrame:
    g = pooled[pooled.pool_set == "gpl570"].set_index(["comparison", "n_t"])
    rows = []
    for n_t in N_T:
        each = {s: all(_above(g.loc[(f"weighted_minus_{b}__{s}", n_t)], "ci95_{}_low", 0.0) for b in SIMPLE) for s in SEX_SOURCES}
        rows += [{"rule": "R1", "n_t": n_t, "source": s, "label": R1[ok]} for s, ok in each.items()]
        rows.append({"rule": "R1", "n_t": n_t, "source": "both", "label": R1[all(each.values())]})
        each = {s: _above(g.loc[(f"option_minus_target_only__{s}", n_t)], "lower_{}", -MARGIN) for s in SEX_SOURCES}
        rows += [{"rule": "R2", "n_t": n_t, "source": s, "label": R2[ok]} for s, ok in each.items()]
        rows.append({"rule": "R2", "n_t": n_t, "source": "both", "label": R2[all(each.values())]})
        for s in SEX_SOURCES:
            r = g.loc[(f"weighted__{s}_minus_permuted", n_t)]
            worse = bool((r.ci95_ivw_high < 0 or r.ivw_undefined) and r.ci95_eq_high < 0)
            rows.append({"rule": "R3", "n_t": n_t, "source": s, "label": "worse than permuted" if worse else "better than permuted" if _above(r, "ci95_{}_low", 0.0) else "no clear difference"})
    out = pd.DataFrame(rows)
    out["cohorts"] = [g.loc[(f"weighted_minus_pooled__{SEX_SOURCES[0]}", n), "cohorts"] for n in out.n_t]
    return out


def check_locked(cells: pd.DataFrame, src: Path) -> int:
    """Cổng G5: bốn hiệu so với target-only dưới nhãn hoán vị trùng bảng đã khoá."""
    n = 0
    for member, theirs, ours in LOCKED:
        ref = read_table(src, member)
        ref = ref[(ref.comparison == theirs) & ref.n_t.isin(N_T)].set_index(["cohort", "n_t"]).delta.sort_index()
        own = cells[cells.comparison == ours].set_index(["cohort", "n_t"]).delta.sort_index()
        if len(ref) == 0 or not own.index.equals(ref.index) or float(np.abs(own - ref).max()) > TOLERANCE:
            raise SystemExit(f"G5 KHÔNG ĐẠT: {ours} khác {member} ({theirs}), dừng và báo")
        n += len(ref)
    return n


# ------------------------------------------------------------------------------------------------- nguồn, panel, độ ổn định, γ
def source_tables(true_pi: dict, pis: dict, cfgs: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    genes, summary = [], []
    for source, by_cohort in pis.items():
        for c, pi in by_cohort.items():
            top = pi.sort_values(ascending=False, kind="stable")
            old = true_pi[c]
            guide = old[old >= 0.5].index
            genes += [{"source": source, "cohort": c, "rank": i + 1, "gene": g, "pi": v, "on_chromosome_y": g in Y_GENES, "pi_true_labels": float(old.get(g, np.nan))}
                      for i, (g, v) in enumerate(top.head(20).items())]
            cfg = cfgs[source][c]
            summary.append({"source": source, "cohort": c, "n_source": cfg.get("n_source"), "label_agreement_with_histology": cfg.get("source_label_class_agreement", cfg.get("shuffle_label_agreement")),
                            "pi_max": float(top.iloc[0]), "genes_pi_ge_0.9": int((pi >= 0.9).sum()), "genes_pi_ge_0.5": int((pi >= 0.5).sum()), "genes_pi_gt_0": int((pi > 0).sum()),
                            "y_genes_pi_ge_0.5": int((pi[pi >= 0.5].index.isin(Y_GENES)).sum()), "pi_max_of_histology_genes": float(pi.reindex(guide).fillna(0).max())})
    return pd.DataFrame(genes), pd.DataFrame(summary)


def panel_tables(main: dict, main_genes: dict, sources: dict, genes: dict, pis: dict, space: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    panels, stability, gamma = [], [], []
    for c, (per, _) in main.items():
        levels = [n for n in N_T if n in set(per.n_t.astype(str))]
        for n_t in levels:
            lists = {("none", "target_only"): {k: m4._panels(per, main_genes[c], n_t, k, "target_only") for k in K_AVG}}
            for source, (mvp, d3) in sources.items():
                for name in ARMS:
                    own, table = (mvp[c][0], genes[source][0][c]) if name in ("weighted", "option") else (d3[c][0], genes[source][1][c])
                    spec = {"weighted": "mvp", "option": "mvp|m5_cv||"}.get(name, name)
                    lists[(source, name)] = {k: m4._panels(own, table, n_t, k, spec) for k in K_AVG}
                chosen = mvp[c][0]
                chosen = chosen[(chosen.method == "mvp") & chosen.gamma_rule.isin(["m5_pos", "m5_cv"]) & (chosen.n_t.astype(str) == n_t) & chosen.k.isin(K_AVG)]
                for rule, g in chosen.groupby("gamma_rule"):
                    gamma += [{"source": source, "cohort": c, "n_t": n_t, "arm": {"m5_pos": "weighted", "m5_cv": "option"}[rule], "gamma": v, "share": share, "n": len(g)}
                              for v, share in g.gamma.value_counts(normalize=True).sort_index().items()]
            for (source, name), by_k in lists.items():
                phi = [m4._phi(p, space[c])["stability"] for p in by_k.values()]
                stability.append({"source": source, "cohort": c, "n_t": n_t, "arm": name, "phi": float(np.mean(phi)), "n_runs": len(by_k[K_AVG[0]])})
                if source == "none":
                    continue
                pi = pis[source][c]
                flat = [(np.mean([g in Y_GENES for g in p]), np.mean([pi.get(g, 0.0) >= 0.5 for g in p])) for lst in by_k.values() for p in lst]
                panels.append({"source": source, "cohort": c, "n_t": n_t, "arm": name, "share_on_chromosome_y": float(np.mean([x for x, _ in flat])),
                               "share_pi_ge_0.5": float(np.mean([x for _, x in flat])), "n_panels": len(flat)})
    return pd.DataFrame(panels), pd.DataFrame(stability), pd.DataFrame(gamma)


# ------------------------------------------------------------------------------------------------- CLI
def main(argv=None, script=__file__) -> int:
    args = parse_args(argv)
    prov = start_run(script, params={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    t0 = time.time()
    main_data, report = m2.load_inputs(args.rq2, args.cohorts)
    n_gate = m2.check_gate(report)
    _, main_genes, main_cfg = m4.load_variant(args.rq2, "RQ2_mvp", args.cohorts)
    inputs = {"permuted": (args.permuted_mvp, args.permuted_d3)}
    if not args.only_permuted:
        inputs.update({"sex": (args.sex, args.sex), "sex_balanced": (args.sex_balanced, args.sex_balanced)})
    sources, genes, cfgs, pis, checked, runs = {}, {}, {}, {}, {}, {}
    for s, (a, b) in inputs.items():
        mvp, mvp_genes, mvp_cfg = m4.load_variant(a, FOLDERS[s][0], args.cohorts)
        d3, d3_genes, d3_cfg = m4.load_variant(b, FOLDERS[s][1], args.cohorts)
        checked[s], runs[s] = check_source(s, mvp_cfg, d3_cfg), check_runs(s, main_data, mvp, d3)
        sources[s], genes[s], cfgs[s] = (mvp, d3), (mvp_genes, d3_genes), mvp_cfg
        pis[s] = {c: read_table(a, f"{FOLDERS[s][0]}/{c}/rq2_source_pi.csv").set_index("gene").pi for c in args.cohorts}
    true_pi = {c: read_table(args.rq2, f"RQ2_mvp/{c}/rq2_source_pi.csv").set_index("gene").pi for c in args.cohorts}
    opened = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"mở kết quả E8 lúc {opened}", flush=True)
    t = tables(merge(main_data, sources), tuple(sources), args.n_boot)
    n_locked = check_locked(t["cells"], args.locked_tables) if args.locked_tables else None
    space = {c: int(main_cfg[c]["gene_space_size"]) for c in args.cohorts}
    gene_table, summary = source_tables(true_pi, pis, cfgs)
    panel_table, stability, gamma = panel_tables(main_data, main_genes, sources, genes, pis, space)
    lab = labels(t["pooled"]) if not args.only_permuted else None
    out = results_dir(args.out)
    frames = {"e8_cells": t["cells"], "e8_pooled": t["pooled"], "e8_source_summary": summary, "e8_source_genes": gene_table, "e8_panels": panel_table,
              "e8_stability": stability, "e8_gamma": gamma, **({"e8_labels": lab} if lab is not None else {})}
    for name, frame in frames.items():
        frame.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    files = sorted({p for p in (args.rq2, args.permuted_mvp, args.permuted_d3, args.sex, args.sex_balanced, args.locked_tables) if p is not None and p.suffix == ".zip"})
    cfg = {"experiment": "RQ2_e8_tables", "decision": "E8, đặt ra 26/12/2026 sau khi đã xem kết quả chính và kết quả nhãn nguồn hoán vị", "input_sha256": {p.name: sha256(p) for p in files},
           "sources": list(sources), "cohorts": args.cohorts, "k_avg": list(K_AVG), "n_t": list(N_T), "n_boot": args.n_boot, "seed_key": TAG, "margin": MARGIN, "family": DESCRIPTIVE,
           "equality_rows_ok": n_gate, "source_check": checked, "runs_per_arm": runs, "locked_cells_match": n_locked,
           "rules": {"R1": "95 % CI of weighted − select_on_source and of weighted − pooled above 0, both weightings, GPL570, both sex sources",
                     "R2": "one-sided 95 % lower bound of option − target_only above −0.01, both weightings, GPL570, both sex sources",
                     "R3": "95 % CI of weighted (sex source) − weighted (permuted) below 0, above 0, or neither, both weightings, GPL570"},
           "results_opened_at_utc": opened, "elapsed_s": time.time() - t0, "versions": all_versions()}
    write_config(out, prov, cfg, data_files=files)
    with pd.option_context("display.width", 220, "display.max_columns", None, "display.max_rows", None):
        print(summary.to_string(index=False))
        if lab is not None:
            print(lab.to_string(index=False))
    print("ghi", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
