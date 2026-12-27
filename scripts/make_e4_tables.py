"""E4 (phiếu 25/12/2026, O69): mức "full pool". Bốn tập con của một lần chia dùng chung một tập huấn luyện, nên chỉ có 5 lần chia là đơn vị
lặp. Không chạy lại mô hình, không đổi bảng đã khoá.

Mỗi lần chia: trung bình bốn tập con (chúng có thể lệch nhẹ vì seed của CV nội bộ khác nhau; e4_subset_agreement đếm số ô lệch). Trên 5 lần chia:
- se, ci95_*          : bootstrap hai tầng như các mức n_T khác (tầng 1 rút lần chia, tầng 2 rút bệnh nhân kiểm tra), khoá seed "e4";
- se_splits, ci95_splits_*: độ lệch chuẩn của 5 giá trị / √5 và phân phối t với 4 bậc tự do.
Gộp GPL570 theo IVW và trọng số bằng nhau dùng SE bootstrap. Không báo Φ ở mức này. Mô tả, đặt ra sau khi đã xem kết quả chính.

    python scripts/make_e4_tables.py --rq2 rq2_mvp_1b7c021_results.zip --r-input rq2_r_all_7f097da_results.zip

Đầu ra: results/survey_v2/E4_tables/{e4_differences_cells, e4_differences_pooled, e4_metrics, e4_subset_agreement}.csv, config.json.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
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


from scipy.stats import t as student  # noqa: E402

m97 = _load("make_qd97_tables_for_e4", "make_qd97_tables.py")
m2 = m97.m2
OUT, TAG, LEVEL = "E4_tables", "e4", "pool"
K_AVG = tuple(m2.K_AVG)
FAMILY = "descriptive, designed after the main results"
METRICS = ("auroc", "bacc", "mcc", "logloss", "brier")
ARMS = {"source_weighted": "mvp", "target_only": "target_only", "ihc_2": "ihc_2", "ihc_4": "ihc_4"}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rq2", type=Path, required=True)
    ap.add_argument("--r-input", type=Path, default=None, help="zip của ptLasso, Trans-GLM (RQ2_r)")
    ap.add_argument("--n-boot", type=int, default=C.BOOTSTRAP_N)
    ap.add_argument("--out", default=OUT)
    return ap.parse_args(argv)


def by_split(runs: list) -> list:
    """Một Run cho mỗi lần chia: trung bình các tập con."""
    out = []
    for s in sorted({r.split for r in runs}):
        rs = [r for r in runs if r.split == s]
        mean = lambda name: {k: float(np.mean([getattr(r, name)[k] for r in rs])) for k in getattr(rs[0], name)}  # noqa: E731
        out.append(m2.Run(s, 0, np.mean([r.D for r in rs], axis=0), mean("auroc_a"), mean("auroc_b")))
    return out


def differences(data: dict, specs, n_boot: int) -> dict:
    rows = []
    for cohort, (per, sc) in data.items():
        for name, a, b in specs:
            runs = by_split(m2.collect_runs(per, sc, cohort, LEVEL, a, b, K_AVG))
            cell = m2.bootstrap_cell(runs, n_boot, m2.cell_seed(TAG, cohort, LEVEL, name, *K_AVG))
            v = np.array([r.D.mean() for r in runs])
            se = float(v.std(ddof=1) / np.sqrt(len(v)))
            half = float(student.ppf(0.975, len(v) - 1)) * se
            rows.append({"cohort": cohort, "comparison": name, "n_t": LEVEL, "k": " ".join(map(str, K_AVG)), **cell,
                         "ci95_low": cell["delta"] - m2.Z975 * cell["se"], "ci95_high": cell["delta"] + m2.Z975 * cell["se"],
                         "se_splits": se, "ci95_splits_low": cell["delta"] - half, "ci95_splits_high": cell["delta"] + half,
                         "auroc_a_mean": float(np.mean([list(r.auroc_a.values()) for r in runs])),
                         "auroc_b_mean": float(np.mean([list(r.auroc_b.values()) for r in runs]))})
    cells = pd.DataFrame(rows)
    pooled = m97._pool_rows(cells, data)
    pooled["family"] = FAMILY
    return {"cells": cells, "pooled": pooled}


def _rows(per: pd.DataFrame, arm: str) -> pd.DataFrame:
    per = per.assign(n_t=per.n_t.astype(str), gamma_key=per.gamma.fillna(-1.0).astype(float))
    return m2._arm_rows(per, arm, LEVEL, sorted(per.k.unique()), m2.MVP_RULE)


def metrics(pers: dict, arms: dict) -> pd.DataFrame:
    """Trung bình và độ lệch chuẩn qua 5 lần chia, từng k và trung bình k ∈ {2, 3, 5}."""
    out = []
    for cohort, per in pers.items():
        for name, arm in arms.items():
            r = _rows(per, arm)
            sets = [(str(k), [k]) for k in sorted(r.k.unique())] + ([(" ".join(map(str, K_AVG)), list(K_AVG))] if set(K_AVG) <= set(r.k) else [])
            for label, ks in sets:
                v = r[r.k.isin(ks)].groupby("split")[list(METRICS)].mean()
                out += [{"cohort": cohort, "arm": name, "n_t": LEVEL, "k": label, "metric": mt, "n_splits": len(v), "mean": float(v[mt].mean()),
                         "sd": float(v[mt].std(ddof=1)), "se": float(v[mt].std(ddof=1) / np.sqrt(len(v)))} for mt in METRICS]
    return pd.DataFrame(out)


def subset_agreement(pers: dict, arms: dict) -> pd.DataFrame:
    out = []
    for cohort, per in pers.items():
        for name, arm in arms.items():
            g = _rows(per, arm).groupby(["split", "k"]).auroc
            spread = g.max() - g.min()
            out.append({"cohort": cohort, "arm": name, "n_split_k": len(spread), "n_with_different_auroc": int((spread > 1e-12).sum()),
                        "max_auroc_range": float(spread.max())})
    return pd.DataFrame(out)


def main(argv=None, script=__file__) -> int:
    args = parse_args(argv)
    prov = start_run(script, params={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    t0 = time.time()
    data, report = m2.load_inputs(args.rq2, C.FEWSHOT_COHORTS)
    m2.check_gate(report)
    specs, arms = [("vs_target_only", "mvp", "target_only")], dict(ARMS)
    if args.r_input:
        for c, (per, sc, _) in m2.load_r_inputs(args.r_input, C.FEWSHOT_COHORTS).items():
            data[c] = (pd.concat([data[c][0], per], ignore_index=True), pd.concat([data[c][1], sc], ignore_index=True))
        specs += [("vs_ptlasso", "mvp", "ptlasso"), ("vs_transglm", "mvp", "transglm")]
        arms.update({"ptlasso": "ptlasso", "transglm": "transglm"})
    opened = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"mở kết quả E4 lúc {opened}", flush=True)
    pers = {c: v[0] for c, v in data.items()}
    if "ihc_2" not in set(pd.concat(pers.values()).loc[lambda d: d.n_t.astype(str) == LEVEL, "method"]):
        arms = {k: v for k, v in arms.items() if not k.startswith("ihc")}
    diff = differences(data, specs, args.n_boot)
    tables = {"e4_differences_cells": diff["cells"], "e4_differences_pooled": diff["pooled"], "e4_metrics": metrics(pers, arms),
              "e4_subset_agreement": subset_agreement(pers, arms)}
    out = results_dir(args.out)
    for name, frame in tables.items():
        frame.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    files = [p for p in (args.rq2, args.r_input) if p]
    write_config(out, prov, {"experiment": OUT, "request": "2026-12-25, E4 (O69)", "input_sha256": {p.name: sha256(p) for p in files}, "family": FAMILY,
                             "unit": "split (5); the four subsets of a split are averaged first", "n_boot": args.n_boot, "seed_key": TAG,
                             "results_opened_at_utc": opened, "elapsed_s": time.time() - t0, "versions": all_versions()}, data_files=files)
    with pd.option_context("display.width", 220, "display.max_columns", None):
        print(diff["cells"][["cohort", "comparison", "n_runs", "delta", "se", "ci95_low", "ci95_high", "se_splits", "ci95_splits_low", "ci95_splits_high"]].round(4).to_string(index=False))
        print(tables["e4_subset_agreement"].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
