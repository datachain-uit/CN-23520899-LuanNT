"""E1 (phiếu 25/12/2026, O63): vì sao source-weighted selection thấp hơn chuyển giao đơn giản trên GSE42127. Chỉ mô tả, chỉ từ tệp đã khoá,
không chạy lại mô hình, không kiểm định. GSE37745 tính song song để đối chiếu (d).

(a) e1a_replacements_genes, e1a_replacements_summary: gen có trong panel của phương pháp mà không có trong panel select-on-source ở cùng
    (split, subset, n_T, k) ("brought_in"), và ngược lại ("left_out"); kèm π_j và AUROC đơn gen. 20 lần chia.
(b) e1b_high_pi_genes: mọi gen có π ≥ 0,5 ở ít nhất một cohort, liệt kê ở cả bốn cohort.
(c) e1c_class_errors: tỉ lệ sai của LUAD và của LUSC, 20 lần chia, ở ngưỡng mà lần chạy đã dùng: 0,5 khi n_T ≤ 10; khi n_T = 20 là ngưỡng
    chỉnh trong L_T (cột threshold = "tuned"). Gói 20 lần chia không có điểm từng mẫu, nên số sai suy từ balanced accuracy và MCC; cặp
    nào không hợp với AUROC thì loại. Còn nhiều hơn một cặp thì báo cận thấp, cận cao và đếm ở n_ambiguous.
    e1c_class_errors_at_half: đúng ngưỡng 0,5 ở mọi n_T, tính thẳng từ điểm từng mẫu; chỉ có 5 lần chia đầu (gói rq2_mvp).

AUROC đơn gen: LUSC là lớp dương, trên toàn bộ mẫu của cohort (mô tả, không dùng để chọn gì). auroc_target_oriented lật chiều theo chiều của
gen ở TCGA: dưới 0,5 nghĩa là gen đổi chiều. Biểu hiện phải trùng SHA-256 ghi trong config.json của gói 20 lần chia.

    python scripts/make_e1_tables.py --w6 w6_mvp_20_089965f_results.zip --rq2 rq2_mvp_1b7c021_results.zip --data .../experiment-data-v3

Đầu ra: results/survey_v2/E1_tables/{năm bảng trên, config.json}.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from survey_v2 import config as C  # noqa: E402
from survey_v2.data import load_dataset, sha256  # noqa: E402
from survey_v2.runlog import all_versions, results_dir, start_run, write_config  # noqa: E402


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


m4 = _load("make_rq4_tables_for_e1", "make_rq4_tables.py")
m2 = m4.m2
COHORTS = tuple(C.FEWSHOT_COHORTS)
MAIN = ("gse42127", "gse37745")                    # cohort được hỏi và cohort đối chiếu (d)
N_T, KS = ("5", "10", "20"), (2, 3, 4, 5, 10)
K_AVG = tuple(m2.K_AVG)
ARMS = {"source_weighted": "mvp", "select_on_source": "select_on_source", "pooled": "pooled", "target_only": "target_only"}
HIGH_PI = 0.5
TOL = 1e-9
DATA_FILES = ("expression.h5", "metadata.csv")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--w6", type=Path, required=True, help="zip 20 lần chia (RQ2_mvp_20, W6_splits_20)")
    ap.add_argument("--rq2", type=Path, required=True, help="zip của JOB rq2_mvp (điểm từng mẫu, 5 lần chia)")
    ap.add_argument("--data", type=Path, required=True, help="thư mục experiment-data-v3")
    ap.add_argument("--out", default="E1_tables")
    return ap.parse_args(argv)


# ------------------------------------------------------------------------------------------------- gen
def single_gene_auroc(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """AUROC (Mann–Whitney, hạng trung bình khi hoà) của từng cột, lớp dương y = 1 (LUSC)."""
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    ranks = rankdata(X, axis=0)[y == 1].sum(axis=0)
    return (ranks - n1 * (n1 + 1) / 2) / (n1 * n0)


def gene_info(target: pd.Series, source: pd.Series, pi: pd.Series) -> pd.DataFrame:
    """Theo gen: π, AUROC ở đích, ở nguồn, và ở đích theo chiều của nguồn. π trống = gen nằm ngoài 5.000 gen được lọc."""
    t = pd.DataFrame({"pi_source": pi, "auroc_target": target, "auroc_source": source})
    t["auroc_target_oriented"] = np.where(t.auroc_source >= 0.5, t.auroc_target, 1 - t.auroc_target)
    return t


def replacements(per: pd.DataFrame, genes: pd.DataFrame, info: pd.DataFrame, cohort: str, n_ts=N_T, ks=KS) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, summary = [], []
    for n_t in n_ts:
        for k in ks:
            ours = {(s, b): set(p) for s, b, p in m4.panels_by_run(per, genes, n_t, k, "mvp")}
            sos = {(s, b): set(p) for s, b, p in m4.panels_by_run(per, genes, n_t, k, "select_on_source")}
            if not ours or set(ours) != set(sos):
                raise SystemExit(f"{cohort}, n_T = {n_t}, k = {k}: hai nhánh không cùng tập lần chạy")
            head = {"cohort": cohort, "n_t": n_t, "k": k}
            moved = {"brought_in": [g for r in ours for g in ours[r] - sos[r]], "left_out": [g for r in ours for g in sos[r] - ours[r]]}
            summ = {**head, "n_runs": len(ours), "mean_genes_replaced": len(moved["brought_in"]) / len(ours)}
            for direction, lst in moved.items():
                at = info.reindex(lst)
                summ.update({f"pi_{direction}": at.pi_source.mean(), f"auroc_{direction}": at.auroc_target_oriented.mean(),
                             f"auroc_source_{direction}": at.auroc_source.sub(0.5).abs().add(0.5).mean()})
                for gene, n in pd.Series(lst, dtype=object).value_counts().items():
                    rows.append({**head, "direction": direction, "gene": gene, "n_runs": int(n), "share_of_runs": n / len(ours),
                                 **info.reindex([gene]).iloc[0].to_dict()})
            summary.append(summ)
    return pd.DataFrame(rows), pd.DataFrame(summary)


def high_pi(info: dict) -> pd.DataFrame:
    """Hợp của các gen có π ≥ 0,5 ở ít nhất một cohort, liệt kê ở mọi cohort. info = {cohort: gene_info}."""
    union = sorted({g for t in info.values() for g in t.index[t.pi_source >= HIGH_PI]})
    out = []
    for c, t in info.items():
        r = t.reindex(union).rename_axis("gene").reset_index()
        r.insert(0, "cohort", c)
        r["on_platform"] = r.auroc_target.notna()
        r["high_pi_here"] = r.pi_source >= HIGH_PI
        out.append(r)
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------------------------------------- tỉ lệ sai theo lớp
def confusion_candidates(bacc: float, mcc: float, auroc: float, n_luad: int, n_lusc: int) -> list:
    """Mọi cặp (số LUAD sai, số LUSC sai) cho đúng bacc và MCC, và có đường ROC đi qua điểm đó với AUROC đã ghi."""
    fp, fn = np.meshgrid(np.arange(n_luad + 1), np.arange(n_lusc + 1), indexing="ij")
    tn, tp = n_luad - fp, n_lusc - fn
    fpr, fnr = fp / n_luad, fn / n_lusc
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn).astype(float))
    m = np.divide(tp * tn - fp * fn, den, out=np.zeros_like(den), where=den > 0)
    ok = (np.abs(1 - (fpr + fnr) / 2 - bacc) < TOL) & (np.abs(m - mcc) < TOL)
    ok &= (auroc >= (1 - fpr) * (1 - fnr) - TOL) & (auroc <= 1 - fpr * fnr + TOL)
    return [(int(a), int(b)) for a, b in zip(fp[ok], fn[ok])]


def _arm_rows(per: pd.DataFrame, arm: str, n_t: str, ks) -> pd.DataFrame:
    per = per.copy()
    per["n_t"], per["gamma_key"] = per.n_t.astype(str), per.gamma.fillna(-1.0).astype(float)
    return m2._arm_rows(per, arm, n_t, ks, m2.MVP_RULE)


def _by_k(runs: pd.DataFrame, ks) -> list:
    """[(nhãn k, các dòng)]: từng k, và trung bình k ∈ {2, 3, 5} nếu đủ."""
    out = [(str(k), runs[runs.k == k]) for k in ks]
    return out + ([(" ".join(map(str, K_AVG)), runs[runs.k.isin(K_AVG)])] if set(K_AVG) <= set(ks) else [])


def class_errors(per: pd.DataFrame, test_sizes: dict, cohort: str, n_ts=N_T, ks=KS, arms=None) -> pd.DataFrame:
    """test_sizes = {split: (số LUAD, số LUSC) của tập kiểm tra}."""
    rows = []
    for n_t in n_ts:
        for name, arm in (arms or ARMS).items():
            runs = []
            for r in _arm_rows(per, arm, n_t, ks).itertuples():
                n0, n1 = test_sizes[r.split]
                cand = np.array(confusion_candidates(r.bacc, r.mcc, r.auroc, n0, n1))
                if not len(cand):
                    raise SystemExit(f"{cohort}, {arm}, n_T = {n_t}, split {r.split}, k = {r.k}: không cặp sai nào khớp bacc, MCC, AUROC")
                lo, hi = cand.min(axis=0), cand.max(axis=0)
                runs.append({"k": r.k, "threshold": r.threshold, "ambiguous": len(cand) > 1, "err_luad_low": lo[0] / n0, "err_luad_high": hi[0] / n0,
                             "err_lusc_low": lo[1] / n1, "err_lusc_high": hi[1] / n1})
            for label, g in _by_k(pd.DataFrame(runs), ks):
                rows.append({"cohort": cohort, "n_t": n_t, "arm": name, "k": label, "n_runs": len(g), "threshold": "0.5" if (g.threshold == 0.5).all() else "tuned",
                             "n_ambiguous": int(g.ambiguous.sum()), **{c: g[c].mean() for c in g.columns if c.startswith("err_")}})
    return pd.DataFrame(rows)


def class_errors_at_half(per: pd.DataFrame, sc: pd.DataFrame, cohort: str, n_ts=N_T, ks=KS, arms=None) -> pd.DataFrame:
    keys = ["method", "gamma_key", "prefilter_space", "split", "subset", "k"]
    sc = sc[sc.n_t.astype(str).isin(n_ts) & sc.k.isin(ks)].copy()
    sc["n_t"], sc["gamma_key"], sc["wrong"] = sc.n_t.astype(str), sc.gamma.fillna(-1.0).astype(float), (sc.score >= 0.5) != (sc.y_true == 1)
    err = sc.groupby(["n_t", *keys, "y_true"]).wrong.mean().unstack("y_true").rename(columns={0: "err_luad", 1: "err_lusc"}).reset_index()
    rows = []
    for n_t in n_ts:
        for name, arm in (arms or ARMS).items():
            want = _arm_rows(per, arm, n_t, ks)[keys]
            runs = want.merge(err[err.n_t == n_t], on=keys, how="left")
            if runs[["err_luad", "err_lusc"]].isna().any().any():
                raise SystemExit(f"{cohort}, {arm}, n_T = {n_t}: thiếu điểm từng mẫu")
            rows += [{"cohort": cohort, "n_t": n_t, "arm": name, "k": label, "n_runs": len(g), "n_splits": g.split.nunique(), "threshold": "0.5",
                      "err_luad": g.err_luad.mean(), "err_lusc": g.err_lusc.mean()} for label, g in _by_k(runs, ks)]
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------- đọc
def check_hashes(folder: Path, locked: dict) -> dict:
    """expression.h5, metadata.csv của folder trùng SHA-256 mà lần chạy đã ghi (khoá là đường dẫn Kaggle)."""
    out = {}
    for f in DATA_FILES:
        want = {v for k, v in locked.items() if k.endswith(f"/{folder.name}/{f}")}
        out[f"{folder.name}/{f}"] = got = sha256(folder / f)
        if want != {got}:
            raise SystemExit(f"{folder / f}: SHA-256 khác bản mà lần chạy đã dùng")
    return out


def _member(zf: zipfile.ZipFile, rel: str) -> bytes:
    hit = [n for n in zf.namelist() if n.endswith("/" + rel)]
    if len(hit) != 1:
        raise SystemExit(f"{zf.filename}: cần đúng một {rel}, thấy {len(hit)}")
    return zf.read(hit[0])


def _csv(zf, rel: str) -> pd.DataFrame:
    return m2._read(io.BytesIO(_member(zf, rel)))


def _aurocs(folder: Path) -> pd.Series:
    ds = load_dataset(folder.parent, folder.name, gene_space=None, data_dir=folder)
    return pd.Series(single_gene_auroc(ds.X, ds.y), index=ds.genes)


def main(argv=None, script=__file__) -> int:
    args = parse_args(argv)
    prov = start_run(script, params={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    t0 = time.time()
    w6 = zipfile.ZipFile(args.w6)
    folders = {c: args.data / "experiment-data-geo-target" / c for c in COHORTS}
    src = args.data / "experiment-data-perm" / C.SOURCE_DATASET
    hashes = {}
    for c in COHORTS:
        locked = json.loads(_member(w6, f"RQ2_mvp_20/{c}/config.json"))["provenance"]["data_sha256"]
        hashes.update(check_hashes(folders[c], locked))
        hashes.update(check_hashes(src, locked))
    opened = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"mở kết quả E1 lúc {opened}", flush=True)
    source = _aurocs(src)
    info = {}
    for c in COHORTS:
        pi = _csv(w6, f"RQ2_mvp_20/{c}/rq2_source_pi.csv").set_index("gene").pi
        info[c] = gene_info(_aurocs(folders[c]), source, pi)
    parts = {"e1a_replacements_genes": [], "e1a_replacements_summary": [], "e1c_class_errors": [], "e1c_class_errors_at_half": []}
    main5, _ = m2.load_inputs(args.rq2, MAIN)
    for c in MAIN:
        per = _csv(w6, f"RQ2_mvp_20/{c}/rq2_mvp_per_run.csv")
        genes = _csv(w6, f"RQ2_mvp_20/{c}/rq2_mvp_selected_genes.csv")
        g, s = replacements(per, genes[genes.method.isin(["mvp", "select_on_source"])], info[c], c)
        sp = _csv(w6, f"W6_splits_20/{c}/fewshot_splits.csv")
        test = sp[sp.role == "test"].drop_duplicates(["split", "sample_id"]).groupby(["split", "label"]).size().unstack()
        parts["e1a_replacements_genes"].append(g)
        parts["e1a_replacements_summary"].append(s)
        parts["e1c_class_errors"].append(class_errors(per, {i: (int(r[0]), int(r[1])) for i, r in test.iterrows()}, c))
        parts["e1c_class_errors_at_half"].append(class_errors_at_half(*main5[c], c))
    out = results_dir(args.out)
    tables = {**{k: pd.concat(v, ignore_index=True) for k, v in parts.items()}, "e1b_high_pi_genes": high_pi(info)}
    for name, frame in tables.items():
        frame.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    files = [args.w6, args.rq2]
    cfg = {"experiment": "E1_tables", "request": "2026-12-25, E1 (O63)", "input_sha256": {p.name: sha256(p) for p in files}, "expression_sha256": hashes,
           "cohorts_a_c_d": list(MAIN), "cohorts_b": list(COHORTS), "n_t": list(N_T), "k": list(KS), "high_pi": HIGH_PI, "family": "descriptive (no test)",
           "single_gene_auroc": "LUSC positive, all samples of the cohort; oriented = direction of the gene in TCGA",
           "class_errors_note": "20 splits: counts recovered from balanced accuracy and MCC, pairs incompatible with AUROC removed, bounds when not unique; "
                                "at_half: per-sample scores, first 5 splits only",
           "results_opened_at_utc": opened, "elapsed_s": time.time() - t0, "versions": all_versions()}
    write_config(out, prov, cfg, data_files=files)
    with pd.option_context("display.width", 220, "display.max_columns", None):
        print(tables["e1a_replacements_summary"].round(3).to_string(index=False))
    print("ghi", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
