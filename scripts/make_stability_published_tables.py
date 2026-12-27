"""E7 (phiếu 26/12/2026): độ ổn định Φ của ptLasso và Trans-GLM, tính từ panel đã khoá; không chạy lại mô hình.

Panel, Φ, SE và bootstrap theo lần chia lấy từ scripts/make_rq4_tables.py (panels_by_run, _phi, split_bootstrap), gộp bằng m2.pool. Φ và SE là
trung bình qua k ∈ {2, 3, 5}; n_T ∈ {5, 10, 20, 40}, không tính full pool (O69). Δ = Φ(source-weighted) − Φ(ptLasso hoặc Trans-GLM), SE ở mỗi k
là √(SE₁² + SE₂²). Khoảng bootstrap 95 %: 2.000 vòng, bốn nhánh dùng chung các lần chia được rút, seed như bảng H4a.

Cổng: mã băm đầu vào; G1 Φ của source-weighted và target-only trùng rq4_h4a_cells.csv (≤ 1e−12); G2 mỗi ô đúng 20 panel, mỗi panel đúng k gen.
Không đạt thì dừng, không ghi bảng. G3 ở tests/test_stability_published_tables.py; G4 (so với mục 4 của phiếu) làm sau khi đã ghi bảng.

Mô tả, đặt ra sau khi đã xem kết quả chính; không tính p.

    python scripts/make_stability_published_tables.py --rq2 rq2_mvp_1b7c021_results.zip --r-input rq2_r_all_7f097da_results.zip \\
        --locked-tables rq2_rq4_all_43b36e9_results.zip

Đầu ra: results/survey_v2/stability_published/{stability_published_cells.csv, stability_published_pooled.csv, config.json}.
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


m4 = _load("make_rq4_tables_for_published", "make_rq4_tables.py")
m2 = m4.m2
K_AVG = tuple(m2.K_AVG)
COHORTS = tuple(C.FEWSHOT_COHORTS)
N_T, N_T_POOLED = ("5", "10", "20", "40"), ("5", "10", "20")
ARMS, PUBLISHED = ("mvp", "target_only", "ptlasso", "transglm"), ("ptlasso", "transglm")
SPACE = {"gse10245": 16479, "gse30219": 16479, "gse37745": 16479, "gse42127": 17235}
N_PANELS, G1_TOL = 20, 1e-12
INPUT_SHA256 = {"rq2": "861179bc", "r_input": "10e5e52e", "locked_tables": "120242c8"}
POOLED_COLUMNS = ["comparison", "n_t", "pool_set", "cohorts", "n_cohorts", "delta_ivw", "se_ivw", "ci95_ivw_low", "ci95_ivw_high", "delta_eq", "se_eq",
                  "ci95_eq_low", "ci95_eq_high", "q", "i2"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rq2", type=Path, required=True)
    ap.add_argument("--r-input", type=Path, required=True)
    ap.add_argument("--locked-tables", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default="stability_published")
    return ap.parse_args(argv)


def panels(per: pd.DataFrame, genes: pd.DataFrame, cohort: str, n_t: str) -> dict:
    """{nhánh: {k: [(split, subset, panel)]}}, qua cổng G2."""
    out = {}
    for arm in ARMS:
        out[arm] = {}
        for k in K_AVG:
            try:
                lst = m4.panels_by_run(per, genes, n_t, k, arm)       # tự dừng nếu một panel không đủ k gen khác nhau
            except ValueError as exc:
                raise SystemExit(f"G2 không đạt: {cohort}: {exc}") from exc
            if len(lst) != N_PANELS or len({(s, b) for s, b, _ in lst}) != N_PANELS:
                raise SystemExit(f"G2 không đạt: {cohort}, n_T = {n_t}, k = {k}, {arm}: {len(lst)} panel, cần {N_PANELS}")
            out[arm][k] = lst
    return out


def cells(pers: dict, genes: dict, space: dict, n_boot: int) -> pd.DataFrame:
    rows = []
    for cohort, per in pers.items():
        have = set(per.n_t.astype(str))
        for n_t in (v for v in N_T if v in have):
            runs = panels(per, genes[cohort], cohort, n_t)
            d = space[cohort]
            stats = {a: [m4._phi([p for _, _, p in runs[a][k]], d) for k in K_AVG] for a in ARMS}
            row = {"cohort": cohort, "n_t": n_t, "k_avg": " ".join(map(str, K_AVG)), "n_runs": N_PANELS, "d": d}
            for a, s in stats.items():
                phi, se = float(np.mean([x["stability"] for x in s])), float(np.mean([x["se"] for x in s]))
                row.update({f"phi_{a}": phi, f"se_{a}": se, f"ci_low_{a}": phi - m2.Z975 * se, f"ci_high_{a}": phi + m2.Z975 * se})
            boot = m4.split_bootstrap(runs, d, n_boot, m2.cell_seed(m4.SPLIT_BOOT_TAG, cohort, n_t, *K_AVG))
            for a in PUBLISHED:
                diff = boot["mvp"] - boot[a]
                row.update({f"delta_vs_{a}": row["phi_mvp"] - row[f"phi_{a}"],
                            f"se_vs_{a}": float(np.mean([np.hypot(x["se"], y["se"]) for x, y in zip(stats["mvp"], stats[a])])),
                            f"boot_low_vs_{a}": m4._q(diff, 0.025), f"boot_high_vs_{a}": m4._q(diff, 0.975)})
            rows.append(row)
    return pd.DataFrame(rows)


def gate_g1(table: pd.DataFrame, locked: pd.DataFrame) -> int:
    locked = locked.assign(n_t=locked.n_t.astype(str))
    j = table.merge(locked, on=["cohort", "n_t"], suffixes=("", "_locked"))
    gap = max((j[c] - j[f"{c}_locked"]).abs().max() for c in ("phi_mvp", "phi_target_only"))
    if len(j) != len(table) or not gap <= G1_TOL:
        raise SystemExit(f"G1 không đạt: ghép {len(j)}/{len(table)} ô, lệch lớn nhất {gap}")
    return len(j)


def pooled(table: pd.DataFrame) -> pd.DataFrame:
    out = []
    for a in PUBLISHED:
        for n_t in N_T_POOLED:
            g = table[table.n_t == n_t][["cohort", f"delta_vs_{a}", f"se_vs_{a}"]].set_axis(["cohort", "delta", "se"], axis=1)
            for name, members in {**m2.POOL_SETS, "all4": COHORTS}.items():
                sub = g[g.cohort.isin(members)]
                if len(sub):
                    out.append({"comparison": f"vs_{a}", "n_t": n_t, "pool_set": name, "cohorts": " ".join(sub.cohort), **m2.pool(sub, 0.0)})
    return pd.DataFrame(out)[POOLED_COLUMNS]


def main(argv=None, script=__file__) -> int:
    args = parse_args(argv)
    prov = start_run(script, params={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    t0 = time.time()
    digests = {}
    for name, prefix in INPUT_SHA256.items():
        path = getattr(args, name)
        digests[path.name] = sha256(path)
        if not digests[path.name].startswith(prefix):
            raise SystemExit(f"{path}: SHA-256 {digests[path.name][:8]}, cần {prefix}: dừng, báo giảng viên")
    data, genes, _ = m4.load_variant(args.rq2, "RQ2_mvp", COHORTS)
    opened = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"mở kết quả E7 lúc {opened}", flush=True)
    pers = {c: v[0] for c, v in data.items()}
    with zipfile.ZipFile(args.r_input) as zf:
        for c in COHORTS:
            for store, file in ((pers, "rq2_r_per_run.csv"), (genes, "rq2_r_selected_genes.csv")):
                hit = [n for n in zf.namelist() if n.endswith(f"RQ2_r/{c}/{file}")]
                if len(hit) != 1:
                    raise SystemExit(f"{args.r_input}: cần đúng một RQ2_r/{c}/{file}, thấy {len(hit)}")
                store[c] = pd.concat([store[c], m2._read(io.BytesIO(zf.read(hit[0])))], ignore_index=True)
    with zipfile.ZipFile(args.locked_tables) as zf:
        hit = [n for n in zf.namelist() if n.endswith("RQ4_tables/rq4_h4a_cells.csv")]
        locked = pd.read_csv(io.BytesIO(zf.read(hit[0])), dtype={"n_t": str}, encoding="utf-8-sig", float_precision="round_trip")
    table = cells(pers, genes, SPACE, args.n_boot)
    n_g1 = gate_g1(table, locked)
    pool = pooled(table)
    out = results_dir(args.out)
    table.to_csv(out / "stability_published_cells.csv", index=False, encoding="utf-8-sig")
    pool.to_csv(out / "stability_published_pooled.csv", index=False, encoding="utf-8-sig")
    write_config(out, prov, {
        "experiment": "stability_published", "request": "2026-12-26, E7", "input_sha256": digests, "k_avg": list(K_AVG), "gene_space_size": SPACE,
        "n_boot": args.n_boot, "seed_key": m4.SPLIT_BOOT_TAG, "gates": {"G1": f"{n_g1} cells within {G1_TOL}", "G2": f"{N_PANELS} panels in every cell"},
        "family": "descriptive, designed after the main results; no p value",
        "known_before_opening": "the writing team had computed these numbers (section 4 of the request); the code team had also read section 4 before this run",
        "results_opened_at_utc": opened, "elapsed_s": time.time() - t0, "versions": all_versions()},
        data_files=[args.rq2, args.r_input, args.locked_tables])
    show = ["cohort", "n_t", "phi_mvp", "phi_target_only", "phi_ptlasso", "phi_transglm", *(f"{p}_vs_{a}" for a in PUBLISHED for p in ("delta", "boot_low", "boot_high"))]
    with pd.option_context("display.width", 220, "display.max_columns", None):
        print(table[show].round(3).to_string(index=False))
        print(pool.round(3).to_string(index=False))
    print(f"G1 đạt ({n_g1} ô), G2 đạt | ghi", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
