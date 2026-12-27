"""E3 (phiếu 25/12/2026): source-weighted selection so với chuyển giao đơn giản khi nhãn nguồn bị hoán vị. Không chạy lại mô hình.

Δ = AUROC(source-weighted, m5_pos) − AUROC(select-on-source hoặc pooled), CẢ HAI nhánh chọn gen với cùng một hoán vị nhãn nguồn; ghép cặp
theo (split, subset, n_T, k), trung bình k ∈ {2, 3, 5}, n_T ∈ {5, 10, 20}. Bootstrap hai tầng của scripts/make_rq2_tables.py, 2.000 vòng,
khoá seed "e3"; từng cohort, rồi gộp GPL570 theo IVW và trọng số bằng nhau ("all4" là độ nhạy; GSE42127 đọc ở bảng từng cohort).
Mô tả: CI 95 % hai phía, không kiểm định, không Holm, không đổi H5 (H4b của KBTN).

Trước khi đọc AUROC: hoán vị của RQ2_d3_shuffled phải trùng RQ2_mvp_shuffled (check_permutation của QĐ182). Mười một ô (cohort, n_T) phải
đủ ở cả ba nhánh, thiếu thì dừng. e3_request_check.csv so Δ từng cohort với 22 giá trị trung bình ghi trong phiếu (làm tròn 3 chữ số);
các giá trị này đã được biết trước khi script mở kết quả.

    python scripts/make_e3_tables.py --rq4 rq4_h4b_noihc_d74b8c0_results.zip --d3 qd182_d3_shuffled_c36c8c7_results.zip

Đầu ra: results/survey_v2/E3_tables/{e3_cells.csv, e3_pooled.csv, e3_request_check.csv, config.json}.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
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


m182 = _load("make_qd182_tables_for_e3", "make_qd182_tables.py")
m97, m4, m2 = m182.m97, m182.m4, m182.m2
TAG = "e3"
COHORTS = tuple(C.FEWSHOT_COHORTS)
N_T = {c: ("5", "10") if c == "gse10245" else ("5", "10", "20") for c in COHORTS}
FAMILY = "descriptive (no test)"
METHOD = f"{m182.SHUF_MVP}|{m2.MVP_RULE}||"
SPECS = [("vs_select_on_source", METHOD, m182.SHUF_SOS, m182.N_T_MAIN), ("vs_pooled", METHOD, m182.SHUF_POOLED, m182.N_T_MAIN)]
_SOS, _POOLED = "vs_select_on_source", "vs_pooled"
REQUEST_MEANS = {  # bảng của mục E3 trong phiếu 25/12
    **{("gse10245", _SOS, n): v for n, v in zip(("5", "10"), (0.006, -0.001))},
    **{("gse10245", _POOLED, n): v for n, v in zip(("5", "10"), (0.036, 0.239))},
    **{("gse30219", _SOS, n): v for n, v in zip(("5", "10", "20"), (0.164, 0.239, 0.176))},
    **{("gse30219", _POOLED, n): v for n, v in zip(("5", "10", "20"), (0.188, 0.244, 0.226))},
    **{("gse37745", _SOS, n): v for n, v in zip(("5", "10", "20"), (0.105, 0.209, 0.184))},
    **{("gse37745", _POOLED, n): v for n, v in zip(("5", "10", "20"), (0.161, 0.334, 0.349))},
    **{("gse42127", _SOS, n): v for n, v in zip(("5", "10", "20"), (0.210, 0.368, 0.420))},
    **{("gse42127", _POOLED, n): v for n, v in zip(("5", "10", "20"), (0.172, 0.288, 0.276))},
}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rq4", type=Path, required=True, help="zip của JOB rq4_h4b_noihc (RQ2_mvp_shuffled)")
    ap.add_argument("--d3", type=Path, required=True, help="zip của JOB qd182_d3_shuffled (RQ2_d3_shuffled)")
    ap.add_argument("--n-boot", type=int, default=C.BOOTSTRAP_N)
    ap.add_argument("--out", default="E3_tables")
    return ap.parse_args(argv)


def tables(shuffled: dict, d3: dict, n_boot: int) -> dict:
    merged = {}
    for c in COHORTS:
        sp, ss = m4.relabel(*shuffled[c], m182.SHUF_MVP)
        dp, ds = m182._rename(*d3[c], {"select_on_source": m182.SHUF_SOS, "pooled": m182.SHUF_POOLED})
        for name, frame in (("source-weighted", sp[sp.gamma_rule == m2.MVP_RULE]), ("select-on-source", dp[dp.method == m182.SHUF_SOS]),
                            ("pooled", dp[dp.method == m182.SHUF_POOLED])):
            missing = set(N_T[c]) - set(frame.n_t.astype(str))
            if missing:
                raise SystemExit(f"{c}: nhánh {name} (nguồn hoán vị) thiếu n_T = {sorted(missing)}")
        merged[c] = (pd.concat([sp, dp], ignore_index=True), pd.concat([ss, ds], ignore_index=True))
    out = m97.paired(merged, SPECS, n_boot, tag=TAG)
    out["pooled"]["family"] = FAMILY
    return out


def check_request(cells: pd.DataFrame) -> pd.DataFrame:
    """Δ từng cohort so với bảng của phiếu, vốn làm tròn 3 chữ số."""
    got = cells.set_index(["cohort", "comparison", "n_t"]).delta
    rows = [{"cohort": c, "comparison": comp, "n_t": n, "delta": float(got[(c, comp, n)]), "request_value": v,
             "agrees": bool(abs(got[(c, comp, n)] - v) <= 0.0005 + 1e-9)} for (c, comp, n), v in REQUEST_MEANS.items()]
    return pd.DataFrame(rows)


def main(argv=None, script=__file__) -> int:
    args = parse_args(argv)
    prov = start_run(script, params={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    t0 = time.time()
    shuf, _, shuf_cfg = m4.load_variant(args.rq4, "RQ2_mvp_shuffled", COHORTS)
    d3, _, d3_cfg = m4.load_variant(args.d3, "RQ2_d3_shuffled", COHORTS)
    perm = m182.check_permutation(shuf_cfg, d3_cfg)
    opened = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"mở kết quả E3 lúc {opened}", flush=True)
    t = tables(shuf, d3, args.n_boot)
    check = check_request(t["cells"])
    out = results_dir(args.out)
    for name, frame in (("e3_cells", t["cells"]), ("e3_pooled", t["pooled"]), ("e3_request_check", check)):
        frame.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    files = [args.rq4, args.d3]
    cfg = {"experiment": "E3_tables", "request": "2026-12-25, E3", "input_sha256": {p.name: sha256(p) for p in files},
           "cohorts": list(COHORTS), "k_avg": list(m2.K_AVG), "n_t": list(m182.N_T_MAIN), "n_boot": args.n_boot, "seed_key": TAG,
           "family": FAMILY, "permutation_check": perm, "request_values_agree": f"{int(check.agrees.sum())}/{len(check)}",
           "known_before_opening": "cohort means of the request (3 decimals); no interval was known",
           "results_opened_at_utc": opened, "elapsed_s": time.time() - t0, "versions": all_versions()}
    write_config(out, prov, cfg, data_files=files)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(t["cells"][["cohort", "comparison", "n_t", "n_runs", "delta", "ci95_low", "ci95_high"]].round(4).to_string(index=False))
        print(t["pooled"][["comparison", "n_t", "pool_set", "delta_ivw", "ci95_ivw_low", "ci95_ivw_high", "delta_eq", "ci95_eq_low", "ci95_eq_high",
                           "i2"]].round(4).to_string(index=False))
    print("khớp phiếu:", cfg["request_values_agree"], "| ghi", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
