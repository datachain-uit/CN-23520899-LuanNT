"""Cổng kiểm của đối chứng E8 (bài 2, 26/12/2026): chạy ở bước verify của các JOB e8_*, TRƯỚC khi mở kết quả. Chỉ đọc cấu hình, tần suất chọn trên
nguồn và dòng target-only; không in AUROC nào của phương pháp hay của chuyển giao đơn giản.

    python scripts/check_e8_gate.py --mode class          # G1: --source-label class cho lại đúng từng dòng đã khoá (GSE10245, n_T = 5)
    python scripts/check_e8_gate.py --mode sexlabel       # G2, G3, G4 của RQ2_mvp_sexlabel và RQ2_d3_sexlabel
    python scripts/check_e8_gate.py --mode sexbalanced    # như trên, của RQ2_mvp_sexbalanced và RQ2_d3_sexbalanced

G1  mọi dòng (mọi nhánh, mọi γ, mọi k) và mọi π trùng lần chạy chính RQ2_mvp, lệch tối đa 1e-12.
G2  nhãn nguồn đúng: 406 nữ và 610 nam (sexlabel); 239 + 239 LUAD và 130 + 130 LUSC (sexbalanced); hai nhánh dùng cùng nguồn, cùng π.
G3  ở mỗi cohort có ít nhất một gen với π ≥ 0,9. Không đạt nghĩa là nguồn không trả lời chắc chắn câu hỏi của chính nó: dừng và báo.
G4  dòng target-only trùng lần chạy chính (nhánh này không đọc nguồn), và hai nhánh có đủ mọi lần chạy.

Cần RQ2_mvp của lần chạy chính (rq2_mvp_1b7c021_results.zip) trong $KLTN_DATA_ROOT/results/survey_v2. Đầu ra: e8_gate_<mode>.json. Không đạt: thoát mã 1,
dừng và báo, không sửa tay.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from survey_v2 import config as C  # noqa: E402

METRICS = ("auroc", "bacc", "mcc", "logloss", "brier")
KEY = ["split", "subset", "n_t", "method", "gamma", "gamma_rule", "prefilter_space", "k"]
TOLERANCE = 1e-12
MIN_TOP_PI = 0.9
MAIN, GATE = "RQ2_mvp", "RQ2_e8_gate"
D3_N_T = tuple(str(v) for v in C.TRANSFER_N_T)
MODES = {  # mode -> (--source-label, số mẫu theo loại mô học và giới)
    "sexlabel": ("sex", {"LUAD": {"female": 276, "male": 239}, "LUSC": {"female": 130, "male": 371}}),
    "sexbalanced": ("sex_balanced", {"LUAD": {"female": 239, "male": 239}, "LUSC": {"female": 130, "male": 130}}),
}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("class", *MODES), required=True)
    ap.add_argument("--results-root", type=Path, default=None, help="mặc định $KLTN_DATA_ROOT/results/survey_v2")
    ap.add_argument("--cohorts", nargs="+", default=list(C.FEWSHOT_COHORTS), help="chỉ dùng cho hai mode sex*")
    return ap.parse_args(argv)


def read_runs(root: Path, folder: str, cohort: str) -> pd.DataFrame:
    d = pd.read_csv(root / folder / cohort / "rq2_mvp_per_run.csv", dtype={"n_t": str}, float_precision="round_trip")
    d["gamma"] = d.gamma.fillna(-1.0).astype(float)
    return d


def read_pi(root: Path, folder: str, cohort: str) -> pd.Series:
    return pd.read_csv(root / folder / cohort / "rq2_source_pi.csv", float_precision="round_trip").set_index("gene").pi


def read_config(root: Path, folder: str, cohort: str) -> dict:
    return json.loads((root / folder / cohort / "config.json").read_text(encoding="utf-8"))


def difference(own: pd.DataFrame, ref: pd.DataFrame) -> tuple[int, int, float]:
    """(số dòng ghép được, số dòng chỉ có một phía hoặc bị trùng, sai khác lớn nhất trên năm chỉ số)."""
    lonely = int(own.duplicated(KEY).sum() + ref.duplicated(KEY).sum())
    m = own.drop_duplicates(KEY).merge(ref.drop_duplicates(KEY), on=KEY, how="outer", suffixes=("_own", "_ref"), indicator=True)
    lonely += int((m["_merge"] != "both").sum())
    both = m[m["_merge"] == "both"]
    a, b = (both[[f"{x}_{side}" for x in METRICS]].to_numpy(float) for side in ("own", "ref"))
    gap = np.where(np.isnan(a) & np.isnan(b), 0.0, np.abs(a - b))
    return len(both), lonely, float(np.nan_to_num(gap, nan=np.inf).max()) if len(both) else np.inf


def is_target_only(d: pd.DataFrame) -> pd.Series:
    return (d.method == "mvp") & (d.gamma_rule == "fixed") & (d.gamma == 0) & (d.prefilter_space == "target")


def gate_class(root: Path) -> list[dict]:
    cohort, n_t = "gse10245", "5"
    own, ref = read_runs(root, GATE, cohort), read_runs(root, MAIN, cohort)
    ref = ref[(ref.n_t == n_t) & ref.method.isin(["mvp", "select_on_source", "pooled"])]
    n, lonely, worst = difference(own, ref)
    a, b = read_pi(root, GATE, cohort), read_pi(root, MAIN, cohort)
    same = a.index.tolist() == b.index.tolist()
    return [{"gate": "G1", "check": f"{cohort}, n_T = {n_t}: {n} dòng, {lonely} dòng lẻ, sai khác lớn nhất {worst:.1e}", "ok": n > 0 and lonely == 0 and worst <= TOLERANCE},
            {"gate": "G1", "check": f"{cohort}: π trên nguồn trùng lần chạy chính", "ok": bool(same and np.abs(a - b).max() <= TOLERANCE)}]


def gate_label(root: Path, mode: str, cohorts) -> list[dict]:
    label, expected = MODES[mode]
    out = []
    for c in cohorts:
        folders = {"mvp": f"RQ2_mvp_{mode}", "d3": f"RQ2_d3_{mode}"}
        cfg = {arm: read_config(root, f, c) for arm, f in folders.items()}
        main = read_config(root, MAIN, c)
        right = all(x.get("source_label") == label and x.get("source_label_by_class") == expected for x in cfg.values())
        total = {s: sum(v[s] for v in expected.values()) for s in ("female", "male")}
        right &= all(x.get("source_label_counts") == total and x.get("n_source") == sum(total.values()) for x in cfg.values())
        out.append({"gate": "G2", "check": f"{c}: nhãn nguồn {label}, {total['female']} nữ, {total['male']} nam", "ok": right})
        out.append({"gate": "G2", "check": f"{c}: cùng tệp nguồn với lần chạy chính", "ok": all(x.get("source_sha256") == main.get("source_sha256") for x in cfg.values())})
        pi = {arm: read_pi(root, f, c) for arm, f in folders.items()}
        out.append({"gate": "G2", "check": f"{c}: hai nhánh có cùng π", "ok": bool(pi["mvp"].index.equals(pi["d3"].index) and (pi["mvp"] == pi["d3"]).all())})
        top = pi["mvp"].sort_values(ascending=False, kind="stable")
        out.append({"gate": "G3", "check": f"{c}: π lớn nhất {top.iloc[0]:.2f}; {int((top >= 0.5).sum())} gen có π ≥ 0,5: {', '.join(top[top >= 0.5].index)}", "ok": bool(top.iloc[0] >= MIN_TOP_PI)})
        runs, ref = {arm: read_runs(root, f, c) for arm, f in folders.items()}, read_runs(root, MAIN, c)
        n, lonely, worst = difference(runs["mvp"][is_target_only(runs["mvp"])], ref[is_target_only(ref)])
        out.append({"gate": "G4", "check": f"{c}: target-only {n} dòng, {lonely} dòng lẻ, sai khác lớn nhất {worst:.1e}", "ok": n > 0 and lonely == 0 and worst <= TOLERANCE})
        own, base = ref[ref.method == "mvp"], runs["mvp"][runs["mvp"].method == "mvp"]
        same = len(own) == len(base) and own.groupby(["n_t", "gamma_rule"]).size().equals(base.groupby(["n_t", "gamma_rule"]).size())
        out.append({"gate": "G4", "check": f"{c}: nhánh phương pháp có {len(base)}/{len(own)} dòng", "ok": bool(same)})
        want = ref[ref.method.isin(["select_on_source", "pooled"]) & ref.n_t.isin(D3_N_T)]
        got = runs["d3"]
        keys = ["split", "subset", "n_t", "method", "k"]
        out.append({"gate": "G4", "check": f"{c}: chuyển giao đơn giản có {len(got)}/{len(want)} dòng",
                    "ok": bool(len(got) == len(want) and set(map(tuple, got[keys].to_numpy().tolist())) == set(map(tuple, want[keys].to_numpy().tolist())))})
    return out


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.results_root is None:
        from survey_v2.runlog import DATA_ROOT
        args.results_root = DATA_ROOT.joinpath(*C.RESULT_DIR)
    checks = gate_class(args.results_root) if args.mode == "class" else gate_label(args.results_root, args.mode, args.cohorts)
    for x in checks:
        print("ĐẠT  " if x["ok"] else "KHÔNG", x["gate"], "|", x["check"], flush=True)
    passed = bool(checks) and all(x["ok"] for x in checks)
    (args.results_root / f"e8_gate_{args.mode}.json").write_text(json.dumps({"mode": args.mode, "passed": passed, "checks": checks}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("E8_GATE_OK" if passed else "E8_GATE_FAILED: dừng và báo, không sửa tay", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
