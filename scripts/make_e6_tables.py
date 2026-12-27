"""E6 (phiếu 25/12/2026): tỉ lệ đạt đúng k trên đường hệ số, số panel phải bổ sung gen bằng F-test, thời gian chọn gen theo n_T, cấu hình máy.
Đọc từ rq2_mvp_1b7c021, không chạy lại mô hình. Mô tả, đặt ra sau khi đã xem kết quả chính.

Dòng của source-weighted selection (γ được chọn), mọi k ∈ {2, 3, 4, 5, 10}. Thời gian của một lần chạy là cho cả năm k: "with_gamma_choice"
gồm đường CV chọn γ và lần khớp cuối; "fixed_gamma" là một γ ∈ {0,5; 1; 2} cho trước. Trung vị qua các dòng.

    python scripts/make_e6_tables.py --rq2 rq2_mvp_1b7c021_results.zip

Đầu ra: results/survey_v2/E6_tables/{e6_exact_k_and_time.csv, e6_request_check.csv, config.json}.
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


m4 = _load("make_rq4_tables_for_e6", "make_rq4_tables.py")
m2 = m4.m2
OUT = "E6_tables"
REFERENCE = {  # phiếu 25/12, mục E6: n_T -> (đúng k, số dòng, bổ sung, trung vị có chọn γ, trung vị γ cố định)
    "5": (373, 400, 0, 7.8, 0.32), "10": (385, 400, 0, 10.6, 0.50), "20": (286, 300, 0, 52.5, 0.98)}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rq2", type=Path, required=True)
    ap.add_argument("--out", default=OUT)
    return ap.parse_args(argv)


def summary(pers: dict) -> pd.DataFrame:
    per = pd.concat([p.assign(cohort=c) for c, p in pers.items()], ignore_index=True)
    per["n_t"] = per.n_t.astype(str)
    rows = []
    for cohort, frame in [("all", per), *per.groupby("cohort")]:
        for n_t in sorted(frame.n_t.unique(), key=m2._n_t_key):
            f = frame[(frame.n_t == n_t) & (frame.method == "mvp")]
            ours, fixed = f[f.gamma_rule == m2.MVP_RULE], f[(f.gamma_rule == "fixed") & (f.gamma > 0)]
            exact = int(ours.exact_k.astype(str).str.lower().eq("true").sum())
            rows.append({"cohort": cohort, "n_t": n_t, "n_rows": len(ours), "n_exact_k": exact, "share_exact_k": exact / len(ours),
                         "n_filled_rows": int((ours.n_filled > 0).sum()), "median_time_with_gamma_choice_s": ours.select_time_s.median(),
                         "median_time_fixed_gamma_s": fixed.select_time_s.median()})
    return pd.DataFrame(rows)


def check_request(table: pd.DataFrame) -> pd.DataFrame:
    t, rows = table[table.cohort == "all"].set_index("n_t"), []
    cols = (("n_exact_k", 0), ("n_rows", 0), ("n_filled_rows", 0), ("median_time_with_gamma_choice_s", 0.05), ("median_time_fixed_gamma_s", 0.005))
    for n_t, ref in REFERENCE.items():
        rows += [{"n_t": n_t, "quantity": c, "value": t.loc[n_t, c], "request_value": v, "agrees": bool(abs(t.loc[n_t, c] - v) <= tol + 1e-9)}
                 for (c, tol), v in zip(cols, ref)]
    return pd.DataFrame(rows)


def main(argv=None, script=__file__) -> int:
    args = parse_args(argv)
    prov = start_run(script, params={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    t0 = time.time()
    data, _, cfgs = m4.load_variant(args.rq2, "RQ2_mvp", C.FEWSHOT_COHORTS)
    opened = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"mở kết quả E6 lúc {opened}", flush=True)
    table = summary({c: v[0] for c, v in data.items()})
    check = check_request(table)
    out = results_dir(args.out)
    table.to_csv(out / "e6_exact_k_and_time.csv", index=False, encoding="utf-8-sig")
    check.to_csv(out / "e6_request_check.csv", index=False, encoding="utf-8-sig")
    machine = {c: {**{k: v for k, v in cfg.get("provenance", {}).get("machine", {}).items() if k != "hostname"},
                   "python": cfg.get("provenance", {}).get("python"), "packages": cfg.get("versions")} for c, cfg in cfgs.items()}
    write_config(out, prov, {"experiment": OUT, "request": "2026-12-25, E6", "input_sha256": {args.rq2.name: sha256(args.rq2)},
                             "family": "descriptive, designed after the main results", "known_before_opening": "reference values of the request",
                             "machine_of_the_locked_run": machine, "time_note": "wall time of one run for all five k; four runs in parallel, one thread each",
                             "results_opened_at_utc": opened, "elapsed_s": time.time() - t0, "versions": all_versions()}, data_files=[args.rq2])
    print(table.round(3).to_string(index=False))
    print(check.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
