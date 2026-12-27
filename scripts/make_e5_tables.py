"""E5 (phiếu 25/12/2026): tần suất chọn từng gen theo nhánh, cohort, n_T ∈ {5, 10, 20}, k ∈ {5, 10}, kèm π_j. Đọc từ panel đã khoá của
rq2_mvp_1b7c021, không chạy lại mô hình. Mô tả, đặt ra sau khi đã xem kết quả chính.

e5_summary tính lại độc lập các đại lượng mà Results đang dùng (k = 5, n_T ≤ 20, gộp bốn cohort) và so với giá trị ghi trong phiếu; các giá
trị đó đã được biết trước. "share of panels" là tỉ lệ lần chạy có gen đó.

    python scripts/make_e5_tables.py --rq2 rq2_mvp_1b7c021_results.zip

Đầu ra: results/survey_v2/E5_tables/{e5_gene_frequency.csv, e5_summary.csv, config.json}.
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


m4 = _load("make_rq4_tables_for_e5", "make_rq4_tables.py")
m2 = m4.m2
OUT = "E5_tables"
N_T, KS = ("5", "10", "20"), (5, 10)
ARMS = {"source_weighted": "mvp", "target_only": "target_only", "select_on_source": "select_on_source", "pooled": "pooled"}
HIGH_PI = 0.5
MARKERS = ("TP63", "NKX2-1", "NAPSA")
REFERENCE = {  # phiếu 25/12, mục E5: (giá trị, sai số làm tròn)
    **{f"genes with pi > 0, {c}": (v, 0) for c, v in zip(C.FEWSHOT_COHORTS, (78, 76, 95, 109))},
    **{f"genes with pi >= 0.5, {c}": (v, 0) for c, v in zip(C.FEWSHOT_COHORTS, (7, 7, 7, 8))},
    "runs": (220, 0), "distinct genes, source_weighted": (48, 0), "distinct genes, target_only": (372, 0),
    "share of panels with HNF1B, source_weighted": (0.84, 0.005), "share of panels with KRT5, source_weighted": (0.80, 0.005),
    "share of panels with HNF1B, target_only": (0.01, 0.005), "share of panels with KRT5, target_only": (0.33, 0.005),
    "genes per panel with pi >= 0.5, source_weighted": (4.0, 0.05), "share of selected genes with pi = 0, source_weighted": (0.02, 0.005),
    "panels with TP63, NKX2-1 or NAPSA, source_weighted": (0, 0),
}
TOP5 = {"KRT5", "HNF1B", "DSG3", "DSC3", "BCL2L15"}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rq2", type=Path, required=True)
    ap.add_argument("--out", default=OUT)
    return ap.parse_args(argv)


def gene_frequency(per, genes, pi: pd.Series, cohort: str, n_ts=N_T, ks=KS) -> pd.DataFrame:
    rows = []
    for n_t in n_ts:
        for k in ks:
            for name, arm in ARMS.items():
                panels = m4.panels_by_run(per, genes, n_t, k, arm)
                if not panels:
                    continue
                counts = pd.Series([g for _, _, p in panels for g in p]).value_counts()
                rows += [{"cohort": cohort, "n_t": n_t, "k": k, "arm": name, "gene": g, "n_selected": int(n), "n_runs": len(panels),
                          "frequency": n / len(panels), "pi_source": pi.get(g, float("nan"))} for g, n in counts.items()]
    return pd.DataFrame(rows)


def panel_summary(freq: pd.DataFrame) -> pd.DataFrame:
    """Các đại lượng của Results: k = 5, gộp mọi cohort và n_T của freq. π trống (gen ngoài 5.000 gen) không tính là π = 0."""
    f = freq[freq.k == 5]
    n_runs = int(f[f.arm == "source_weighted"].drop_duplicates(["cohort", "n_t"]).n_runs.sum())
    rows = [("runs", n_runs)]
    for arm in ("source_weighted", "target_only"):
        a = f[f.arm == arm]
        rows += [(f"distinct genes, {arm}", a.gene.nunique()),
                 *((f"share of panels with {g}, {arm}", a[a.gene == g].n_selected.sum() / n_runs) for g in ("HNF1B", "KRT5"))]
    a = f[f.arm == "source_weighted"]
    rows += [("genes per panel with pi >= 0.5, source_weighted", a[a.pi_source >= HIGH_PI].n_selected.sum() / n_runs),
             ("share of selected genes with pi = 0, source_weighted", a[a.pi_source == 0].n_selected.sum() / a.n_selected.sum()),
             ("panels with TP63, NKX2-1 or NAPSA, source_weighted", a[a.gene.isin(MARKERS)].n_selected.sum())]
    return pd.DataFrame(rows, columns=["quantity", "value"])


def main(argv=None, script=__file__) -> int:
    args = parse_args(argv)
    prov = start_run(script, params={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    t0 = time.time()
    data, genes, _ = m4.load_variant(args.rq2, "RQ2_mvp", C.FEWSHOT_COHORTS)
    opened = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"mở kết quả E5 lúc {opened}", flush=True)
    freq, extra = [], []
    with zipfile.ZipFile(args.rq2) as zf:
        for c in C.FEWSHOT_COHORTS:
            hit = [n for n in zf.namelist() if n.endswith(f"RQ2_mvp/{c}/rq2_source_pi.csv")]
            pi = pd.read_csv(io.BytesIO(zf.read(hit[0]))).set_index("gene").pi
            freq.append(gene_frequency(data[c][0], genes[c], pi, c))
            top = set(pi.sort_values(ascending=False).index[:5])
            extra += [(f"genes with pi > 0, {c}", int((pi > 0).sum())), (f"genes with pi >= 0.5, {c}", int((pi >= HIGH_PI).sum())),
                      (f"five highest pi are {' '.join(sorted(TOP5))}, {c}", int(top == TOP5))]
    freq = pd.concat(freq, ignore_index=True)
    summ = pd.concat([pd.DataFrame(extra, columns=["quantity", "value"]), panel_summary(freq)], ignore_index=True)
    ref = {**REFERENCE, **{q: (1, 0) for q in summ.quantity if q.startswith("five highest")}}
    summ["request_value"] = summ.quantity.map(lambda q: ref[q][0])
    summ["agrees"] = [abs(v - ref[q][0]) <= ref[q][1] + 1e-9 for q, v in zip(summ.quantity, summ.value)]
    out = results_dir(args.out)
    freq.to_csv(out / "e5_gene_frequency.csv", index=False, encoding="utf-8-sig")
    summ.to_csv(out / "e5_summary.csv", index=False, encoding="utf-8-sig")
    write_config(out, prov, {"experiment": OUT, "request": "2026-12-25, E5", "input_sha256": {args.rq2.name: sha256(args.rq2)},
                             "family": "descriptive, designed after the main results", "known_before_opening": "reference values of the request",
                             "results_opened_at_utc": opened, "elapsed_s": time.time() - t0, "versions": all_versions()}, data_files=[args.rq2])
    print(summ.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
