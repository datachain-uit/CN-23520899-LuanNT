"""W6 (Review 20/11/2026 Bảng 7, QĐ234; lịch QĐ335): MVP trên 20 lần chia của B1, phân tích độ nhạy cấp lần chia cho H2, H2c.

Thứ tự mù: script này và test của nó (tests/test_make_w6_tables.py, dữ liệu tổng hợp) được commit và push TRƯỚC khi mở đầu ra W6.
config.json ghi commit, thời điểm mở kết quả (results_opened_at_utc) và mã băm đầu vào. Không chạy lại mô hình nào.

Cổng (R0: một cổng không đạt thì không có bảng W6; thoát mã 1, báo và dừng):
* G1 (tái lập) chạy TRƯỚC TIÊN: dòng của lần chia 0–4 trong RQ2_mvp_20 trùng lần chạy RQ2 chính (rq2_mvp_1b7c021_results.zip) ở mọi khoá
  (cohort, split, subset, n_t, k, method, gamma, gamma_rule, prefilter_space) với n_T ∈ {5, 10, 20}: năm chỉ số sai khác ≤ 1e−12, panel
  gen trùng, rq2_source_pi.csv trùng mã băm. Thêm: config.json của W6 ghi đúng SHA-256 của bản chia 20 lần (Bảng 7) và traceable = true.
* G2 (đối chứng): RQ2_mvp_20/rq2_equality_report.csv do check_rq2_equality.py --no-ihc ghi ở bước verify của việc Kaggle phải có, toàn
  ok và đủ ba nhánh target_only, select_on_source, pooled ở mọi cohort.

Giá trị một lần chia: Δ_s = trung bình qua 4 tập con và k ∈ {2, 3, 5} của AUROC(MVP, m5_pos) − AUROC(đối chứng), ghép cặp theo
(split, subset, n_T, k). Theo quy tắc đọc: C1 = MVP − target-only (H2), C2 = MVP − select-on-source, C3 = MVP − pooled (H2c).
Kiểm định và nhãn như B1 của survey (QĐ175, QĐ199): Wilcoxon dấu hạng hai phía trên 20 giá trị Δ_s; Holm trong từng so sánh qua 11 ô
(cohort × n_T); CI 95 % bootstrap phân vị của trung bình Δ_s theo lần chia, 2.000 vòng, seed = CRC32 của khoá. Nhãn: "MVP higher" khi
p Holm < 0,05 và trung bình > +0,01; "MVP lower" khi p Holm < 0,05 và trung bình < −0,01; "practically equivalent" khi CI nằm trong
(−0,01; +0,01); còn lại "inconclusive".
Gộp GPL570 (mô tả): trọng số bằng nhau và IVW (1/SE², SE bootstrap theo lần chia), cùng vòng bootstrap, rút lần chia độc lập trong từng
cohort; CI 95 % phân vị, I² (Cochran Q) và trọng số từng cohort. GSE42127 báo riêng (số của ô, không bootstrap lại).
Quy tắc đọc: R1 (H2) bền khi không ô nào của C1 có nhãn "MVP lower" và CI 95 % của bản gộp trọng số bằng nhau ở n_T = 5 nằm trên 0.
R2 (H2c) bền khi không ô nào của C2, C3 có nhãn "MVP lower" và cận dưới CI 95 % của bản gộp trọng số bằng nhau > −0,01 ở cả ba mức
n_T với cả hai chiến lược. R3: mọi phần khác là mô tả (w6_by_k, w6_5_vs_20, w6_descriptive), không tạo khẳng định mới.
Câu giới hạn: tập test của hai lần chia trùng khoảng một phần ba bệnh nhân, nên 20 giá trị Δ_s không độc lập và p chỉ là xấp xỉ
(Nadeau và Bengio, 2003).

    python scripts/make_w6_tables.py --input w6_mvp_20_<commit>_results.zip --reference rq2_mvp_1b7c021_results.zip \\
        [--r-input b6_all_c50647a_results.zip]

Đầu ra: results/survey_v2/W6_tables/{w6_gate_g1.csv, w6_split_values.csv, w6_cells.csv, w6_pooled.csv, w6_by_k.csv, w6_5_vs_20.csv,
w6_descriptive.csv, w6_decisions.csv, config.json}; cổng G1 không đạt: w6_gate_g1.csv và w6_gate_g1_mismatches.csv, không có bảng khác.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
import zipfile
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from survey_v2 import config as C  # noqa: E402
from survey_v2.runlog import DATA_ROOT, all_versions, results_dir, start_run, write_config  # noqa: E402
from survey_v2.stats import holm  # noqa: E402

COHORTS = tuple(C.FEWSHOT_COHORTS)
GPL570 = tuple(C.GPL570_COHORTS)
W6_DIR, REF_DIR, R_DIR = "RQ2_mvp_20", "RQ2_mvp", "B6_E7_principled"
OUT_DIR = "W6_tables"
N_T = ("5", "10", "20")
N_SPLITS, N_SUBSETS = 20, 4
G1_SPLITS = (0, 1, 2, 3, 4)
K_AVG = (2, 3, 5)
K_ALL = (2, 3, 4, 5, 10)
METRICS = ("auroc", "bacc", "mcc", "logloss", "brier")
TOL = 1e-12
ROUND_DECIMALS = 12                                # E2: |Δ_s| làm tròn trước khi xếp hạng
MARGIN = 0.01
ALPHA = 0.05
N_BOOT = 2000
SEED_TAG = "w6"
G1_METHODS = ("mvp", "select_on_source", "pooled")
G2_ARMS = ("target_only", "select_on_source", "pooled")
LABELS = ("MVP higher", "MVP lower", "practically equivalent", "inconclusive")
# Bảng 7: SHA-256 của bản chia 20 lần (16 ký tự đầu trùng báo cáo; mã đủ ở _tools/kiem_2026-11-20/splits_20_sha256.txt) và π của RQ2.
SPLITS_SHA256 = {
    "gse10245": "fac02157021713f75eaf9dd35dc0b8729e5b92cdd9f01355b356834bce35dacb",
    "gse30219": "2697bd76fcbcf4dc461ce40f3c175eeeba377b835ad249abbd33a8bf9a235dc9",
    "gse37745": "d440d79199e5b2d6317e4c990cc4012c51239d21d1347d7d0fcd73fc8cbee649",
    "gse42127": "95eb914a60d07f2c8bb8c7dd5818b013c7189c6cc8630b959e147cd1744ba74a",
}
PI_SHA256 = {
    "gse10245": "3ab0bb154fbbe4f73abb65c4739e433c20e78833c83387b73070f1656ca08c6f",
    "gse30219": "67a48aa1386348b90fa9e5639e13f062e1da6f369b6d678f29124f5793139a1a",
    "gse37745": "d07cb643f0dcb312a9d453eb83750101f0b27ef2fb51a9e0886d4e60c8b3edf7",
    "gse42127": "2a692f474c5b77a9f3cd1ee4617a39fa40619cd18029c339a444024ccafbd018",
}
# Nhánh: (method, gamma_rule, gamma, prefilter_space); None = không lọc. "mvp" là cấu hình chính m5_pos (QĐ49).
ARMS = {
    "mvp": ("mvp", "m5_pos", None, None),
    "target_only": ("mvp", "fixed", 0.0, "target"),
    "select_on_source": ("select_on_source", None, None, None),
    "pooled": ("pooled", None, None, None),
    "m5_cv": ("mvp", "m5_cv", None, None),
    **{f"fixed_g{g:g}_source": ("mvp", "fixed", g, "source") for g in (0.0, 0.5, 1.0, 2.0)},
    "ptlasso": ("ptlasso", None, None, None),
    "transglm": ("transglm", None, None, None),
}
# So sánh theo quy tắc đọc: (tên, nhánh a, nhánh b) với Δ = a − b.
REGISTERED = (("C1", "mvp", "target_only"), ("C2", "mvp", "select_on_source"), ("C3", "mvp", "pooled"))
DESCRIPTIVE = (("mvp_vs_ptlasso", "mvp", "ptlasso"), ("mvp_vs_transglm", "mvp", "transglm"), ("m5_cv_vs_mvp", "m5_cv", "mvp"),
               *((f"fixed_g{g:g}_vs_mvp", f"fixed_g{g:g}_source", "mvp") for g in (0.0, 0.5, 1.0, 2.0)))
LIMITATION = ("Tập test của hai lần chia trùng khoảng một phần ba bệnh nhân, nên 20 giá trị Δ_s không độc lập và p chỉ là xấp xỉ "
              "(Nadeau và Bengio, 2003).")


class GateError(Exception):
    """Cổng G1 hoặc G2 không đạt (R0)."""


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=None, help=f"zip của việc w6_mvp_20 hoặc thư mục {W6_DIR}; mặc định $KLTN_DATA_ROOT/results/survey_v2/{W6_DIR}")
    ap.add_argument("--reference", type=Path, required=True, help=f"zip của lần chạy RQ2 chính (rq2_mvp_1b7c021_results.zip) hoặc thư mục {REF_DIR}")
    ap.add_argument("--r-input", type=Path, default=None, help=f"zip hoặc thư mục chứa {R_DIR}/<cohort>/e7_r_per_run.csv (ptLasso, Trans-GLM; chỉ mô tả)")
    ap.add_argument("--cohorts", nargs="+", default=list(COHORTS))
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--out", default=OUT_DIR)
    return ap.parse_args(argv)


# ------------------------------------------------------------------------------------------------- đọc đầu vào
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Source:
    """Đọc tệp <dir>/<rel> từ zip của việc Kaggle hoặc từ thư mục <dir> (hoặc thư mục cha của nó)."""

    def __init__(self, path: Path, dirname: str):
        self.path, self.dirname = Path(path), dirname
        self.zip = self.path.suffix == ".zip"
        if self.zip:
            with zipfile.ZipFile(self.path) as zf:
                self.names = zf.namelist()
        elif not self.path.is_dir():
            raise SystemExit(f"không có {self.path}")

    def _zip_member(self, rel: str) -> str | None:
        hits = [n for n in self.names if n.endswith(f"{self.dirname}/{rel}")]
        if len(hits) > 1:
            raise SystemExit(f"{self.path}: nhiều hơn một {self.dirname}/{rel}")
        return hits[0] if hits else None

    def _dir_path(self, rel: str) -> Path:
        base = self.path if self.path.name == self.dirname else self.path / self.dirname
        return base / rel

    def read_bytes(self, rel: str) -> bytes | None:
        if self.zip:
            name = self._zip_member(rel)
            if name is None:
                return None
            with zipfile.ZipFile(self.path) as zf:
                return zf.read(name)
        p = self._dir_path(rel)
        return p.read_bytes() if p.exists() else None

    def csv(self, rel: str, required: bool = True) -> pd.DataFrame | None:
        data = self.read_bytes(rel)
        if data is None:
            if required:
                raise SystemExit(f"{self.path}: thiếu {self.dirname}/{rel}")
            return None
        return pd.read_csv(io.BytesIO(data), dtype={"n_t": str}, float_precision="round_trip")

    def json(self, rel: str) -> dict:
        data = self.read_bytes(rel)
        if data is None:
            raise SystemExit(f"{self.path}: thiếu {self.dirname}/{rel}")
        return json.loads(data.decode("utf-8"))

    def sha256(self) -> str | dict:
        if self.zip:
            return sha256_bytes(self.path.read_bytes())
        base = self.path if self.path.name == self.dirname else self.path / self.dirname
        return {p.relative_to(base).as_posix(): sha256_bytes(p.read_bytes()) for p in sorted(base.rglob("*.csv"))}


def _norm(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["n_t"] = df["n_t"].astype(str)
    for col in ("split", "subset", "k"):
        df[col] = df[col].astype(int)
    if "gamma" in df:
        df["gamma_key"] = df["gamma"].astype(float).fillna(-1.0)
    for col in ("gamma_rule", "prefilter_space"):
        if col in df:
            df[col] = df[col].fillna("none").astype(str)
    return df


# ------------------------------------------------------------------------------------------------- cổng G1, G2
G1_KEY = ["split", "subset", "n_t", "k", "method", "gamma_key", "gamma_rule", "prefilter_space"]
GENE_KEY = ["split", "subset", "n_t", "k", "method", "gamma_key", "prefilter_space"]


def _differs(a: float, b: float) -> float:
    if np.isnan(a) and np.isnan(b):
        return 0.0
    if np.isnan(a) or np.isnan(b):
        return float("inf")
    return abs(float(a) - float(b))


def g1_per_run(cohort: str, w6: pd.DataFrame, ref: pd.DataFrame) -> tuple[dict, list]:
    w6 = w6[w6.split.isin(G1_SPLITS) & w6.n_t.isin(N_T)]
    ref = ref[ref.n_t.isin(N_T) & ref.method.isin(G1_METHODS)]
    bad = []
    for side, frame in (("w6", w6), ("reference", ref)):
        for key in frame.loc[frame.duplicated(G1_KEY), G1_KEY].drop_duplicates().itertuples(index=False, name=None):
            bad.append({"cohort": cohort, "check": "per_run_metrics", **dict(zip(G1_KEY, key)), "status": "duplicate", "detail": side})
    m = w6.drop_duplicates(G1_KEY)[G1_KEY + list(METRICS)].merge(ref.drop_duplicates(G1_KEY)[G1_KEY + list(METRICS)], on=G1_KEY,
                                                                   how="outer", suffixes=("_w6", "_ref"), indicator="side")
    worst = 0.0
    for _, r in m.iterrows():
        key = {c: r[c] for c in G1_KEY}
        if r["side"] != "both":
            bad.append({"cohort": cohort, "check": "per_run_metrics", **key,
                        "status": "missing_in_w6" if r["side"] == "right_only" else "missing_in_reference", "detail": ""})
            continue
        diffs = {mt: _differs(r[f"{mt}_w6"], r[f"{mt}_ref"]) for mt in METRICS}
        d = max(diffs.values())
        worst = max(worst, d)
        if d > TOL:
            mt = max(diffs, key=diffs.get)
            bad.append({"cohort": cohort, "check": "per_run_metrics", **key, "status": "diff",
                        "detail": f"{mt}: w6 {r[f'{mt}_w6']!r} ref {r[f'{mt}_ref']!r}"})
    row = {"cohort": cohort, "check": "per_run_metrics", "n_compared": int((m["side"] == "both").sum()), "n_bad": len(bad),
           "max_abs_diff": worst, "status": "ok" if not bad and len(m) else "fail"}
    return row, bad


def _panels(genes: pd.DataFrame) -> dict:
    genes = genes.drop_duplicates(GENE_KEY + ["rank", "gene"]).sort_values(GENE_KEY + ["rank"])
    return {key: tuple(g.gene.astype(str)) for key, g in genes.groupby(GENE_KEY, sort=True)}


def g1_genes(cohort: str, w6: pd.DataFrame, ref: pd.DataFrame) -> tuple[dict, list]:
    w6 = w6[w6.split.isin(G1_SPLITS) & w6.n_t.isin(N_T)]
    ref = ref[ref.n_t.isin(N_T) & ref.method.isin(G1_METHODS)]
    a, b = _panels(w6), _panels(ref)
    bad = []
    for key in sorted(set(a) | set(b), key=str):
        if a.get(key) != b.get(key):
            status = "missing_in_w6" if key not in a else ("missing_in_reference" if key not in b else "diff")
            bad.append({"cohort": cohort, "check": "panel_genes", **dict(zip(GENE_KEY, key)), "status": status,
                        "detail": f"w6 {a.get(key)} ref {b.get(key)}"})
    row = {"cohort": cohort, "check": "panel_genes", "n_compared": len(set(a) & set(b)), "n_bad": len(bad), "max_abs_diff": np.nan,
           "status": "ok" if not bad and a else "fail"}
    return row, bad


def g1_hashes(cohort: str, w6_pi: bytes | None, ref_pi: bytes | None, cfg: dict) -> tuple[list, list]:
    rows, bad = [], []
    got_w6 = sha256_bytes(w6_pi) if w6_pi is not None else None
    got_ref = sha256_bytes(ref_pi) if ref_pi is not None else None
    ok = got_w6 is not None and got_w6 == got_ref == PI_SHA256.get(cohort)
    rows.append({"cohort": cohort, "check": "source_pi_sha256", "n_compared": 1, "n_bad": int(not ok), "max_abs_diff": np.nan,
                 "status": "ok" if ok else "fail"})
    if not ok:
        bad.append({"cohort": cohort, "check": "source_pi_sha256", "status": "diff",
                    "detail": f"w6 {got_w6} ref {got_ref} expected {PI_SHA256.get(cohort)}"})
    got = cfg.get("fewshot_splits_sha256")
    ok = got == SPLITS_SHA256.get(cohort)
    rows.append({"cohort": cohort, "check": "splits_sha256", "n_compared": 1, "n_bad": int(not ok), "max_abs_diff": np.nan,
                 "status": "ok" if ok else "fail"})
    if not ok:
        bad.append({"cohort": cohort, "check": "splits_sha256", "status": "diff", "detail": f"config {got} expected {SPLITS_SHA256.get(cohort)}"})
    ok = cfg.get("traceable") is True
    rows.append({"cohort": cohort, "check": "traceable", "n_compared": 1, "n_bad": int(not ok), "max_abs_diff": np.nan,
                 "status": "ok" if ok else "fail"})
    if not ok:
        bad.append({"cohort": cohort, "check": "traceable", "status": "diff", "detail": f"traceable = {cfg.get('traceable')!r}"})
    return rows, bad


def gate_g1(w6: dict, ref: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """w6, ref: {cohort: {"per_run", "genes", "pi", "config"}}. Trả (bảng tóm tắt, dòng lệch)."""
    rows, bad = [], []
    for cohort in w6:
        r, b = g1_per_run(cohort, w6[cohort]["per_run"], ref[cohort]["per_run"])
        rows.append(r)
        bad += b
        r, b = g1_genes(cohort, w6[cohort]["genes"], ref[cohort]["genes"])
        rows.append(r)
        bad += b
        r, b = g1_hashes(cohort, w6[cohort]["pi"], ref[cohort]["pi"], w6[cohort]["config"])
        rows += r
        bad += b
    return pd.DataFrame(rows), pd.DataFrame(bad)


def gate_g2(report: pd.DataFrame | None, cohorts) -> dict:
    if report is None or len(report) == 0:
        raise GateError(f"G2: thiếu {W6_DIR}/rq2_equality_report.csv (cổng chạy ở bước verify của việc w6_mvp_20)")
    counts = report.status.value_counts().to_dict()
    if set(counts) != {"ok"}:
        raise GateError(f"G2 không đạt: {counts}")
    for cohort in cohorts:
        arms = set(report.loc[report.cohort == cohort, "arm"])
        if not set(G2_ARMS) <= arms:
            raise GateError(f"G2: {cohort} thiếu so sánh {sorted(set(G2_ARMS) - arms)}")
    return {"rows": int(len(report)), "status": counts}


# ------------------------------------------------------------------------------------------------- giá trị lần chia
RUN = ["split", "subset", "n_t", "k"]


def arm_rows(per: pd.DataFrame, arm: str) -> pd.DataFrame:
    method, rule, gamma, space = ARMS[arm]
    sel = per.method == method
    if rule is not None:
        sel &= per.gamma_rule == rule
    if gamma is not None:
        sel &= per.gamma_key == gamma
    if space is not None:
        sel &= per.prefilter_space == space
    rows = per.loc[sel, RUN + ["auroc"]]
    if rows.duplicated(RUN).any():
        raise ValueError(f"{arm}: trùng dòng theo (split, subset, n_t, k)")
    return rows


def paired(per_a: pd.DataFrame, per_b: pd.DataFrame, arm_a: str, arm_b: str) -> pd.DataFrame:
    """AUROC(a) − AUROC(b) ghép cặp theo (split, subset, n_T, k); chỉ các khoá có ở cả hai nhánh."""
    a, b = arm_rows(per_a, arm_a), arm_rows(per_b, arm_b)
    m = a.merge(b, on=RUN, suffixes=("_a", "_b"))
    m["diff"] = m["auroc_a"] - m["auroc_b"]
    return m


def split_values(pairs: pd.DataFrame, ks=K_AVG, strict: bool = True) -> pd.DataFrame:
    """Δ_s theo (n_t, split): trung bình qua tập con và k ∈ ks. strict: mỗi n_T đủ N_SPLITS lần chia, mỗi lần đủ N_SUBSETS × |ks| cặp."""
    p = pairs[pairs.k.isin(ks)]
    if strict:
        for n_t, g in p.groupby("n_t"):
            counts = g.groupby("split").size()
            if len(counts) != N_SPLITS or (counts != N_SUBSETS * len(ks)).any():
                raise ValueError(f"n_T = {n_t}: cần {N_SPLITS} lần chia × {N_SUBSETS} tập con × {len(ks)} k, có {counts.to_dict()}")
    return p.groupby(["n_t", "split"], as_index=False).agg(delta=("diff", "mean"), auroc_a=("auroc_a", "mean"), auroc_b=("auroc_b", "mean"))


# ------------------------------------------------------------------------------------------------- kiểm định, nhãn (như B1 của survey)
def wilcoxon_two_sided(d: np.ndarray) -> float:
    """Wilcoxon dấu hạng hai phía, phân phối chính xác kể cả khi có hạng hoà (phiếu 25/12/2026, E2 / Y202); mọi Δ = 0 -> p = 1.

    Δ làm tròn tới 1e−12 trước khi bỏ số 0 và xếp hạng, để sai số dấu phẩy động không phân định hạng hoà. Phân phối của W⁺ có điều kiện
    trên các hạng (trung bình khi hoà): cộng dồn từng hạng nhân đôi (số nguyên). Không hoà thì trùng method="exact" của scipy."""
    d = np.asarray(d, dtype=float)
    d = np.round(d[~np.isnan(d)], ROUND_DECIMALS)
    if len(d) == 0:
        return np.nan
    d = d[d != 0]
    if len(d) == 0:
        return 1.0
    ranks = np.rint(2 * st.rankdata(np.abs(d))).astype(int)
    counts = np.zeros(ranks.sum() + 1)
    counts[0] = 1.0
    for r in ranks:
        counts[r:] = counts[r:] + counts[:-r]
    w = int(ranks[d > 0].sum())
    return float(min(1.0, 2 * min(counts[: w + 1].sum(), counts[w:].sum()) / counts.sum()))


def seed_of(*parts) -> int:
    """Seed tái lập từ khoá: CRC32 của chuỗi 'w6|...'."""
    return zlib.crc32("|".join(str(p) for p in (SEED_TAG, *parts)).encode("utf-8")) & 0x7FFFFFFF


def bootstrap_means(d: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    return d[idx].mean(axis=1)


def percentile_ci(draws: np.ndarray) -> tuple[float, float]:
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def split_label(p_holm: float, mean: float, lo: float, hi: float) -> str:
    if not np.isnan(p_holm) and p_holm < ALPHA and mean > MARGIN:
        return "MVP higher"
    if not np.isnan(p_holm) and p_holm < ALPHA and mean < -MARGIN:
        return "MVP lower"
    if not (np.isnan(lo) or np.isnan(hi)) and lo > -MARGIN and hi < MARGIN:
        return "practically equivalent"
    return "inconclusive"


def summarize(d: np.ndarray, n_boot: int, seed: int) -> dict:
    d = np.asarray(d, dtype=float)
    lo, hi = percentile_ci(bootstrap_means(d, n_boot, np.random.default_rng(seed))) if len(d) >= 2 else (np.nan, np.nan)
    return {"n_splits": int(len(d)), "mean_delta": float(np.mean(d)), "median_delta": float(np.median(d)), "ci_low": lo, "ci_high": hi,
            "n_positive": int((d > 0).sum()), "n_negative": int((d < 0).sum())}


def label_cells(cells: pd.DataFrame) -> pd.DataFrame:
    """Holm trong từng so sánh qua mọi ô (cohort × n_T) của nó, rồi nhãn."""
    cells = cells.copy()
    cells["p_holm"] = np.nan
    for _, idx in cells.groupby("comparison").groups.items():
        cells.loc[idx, "p_holm"] = holm(cells.loc[idx, "p_wilcoxon"].to_numpy(float))
    cells["label"] = [split_label(p, mu, lo, hi) for p, mu, lo, hi in cells[["p_holm", "mean_delta", "ci_low", "ci_high"]].itertuples(index=False)]
    return cells


# ------------------------------------------------------------------------------------------------- gộp GPL570
def pool(by_cohort: dict, n_boot: int, seed: int) -> dict:
    """by_cohort: {cohort: Δ_s theo lần chia}. Cùng vòng bootstrap cho hai cách gộp; lần chia rút độc lập trong từng cohort."""
    rng = np.random.default_rng(seed)
    cohorts = sorted(by_cohort)
    means = np.array([np.mean(by_cohort[c]) for c in cohorts])
    draws = np.stack([bootstrap_means(np.asarray(by_cohort[c], float), n_boot, rng) for c in cohorts])   # cohort × vòng
    se = draws.std(axis=1, ddof=1)
    eq_draws = draws.mean(axis=0)
    out = {"n_cohorts": len(cohorts), "cohorts": ",".join(cohorts), "delta_eq": float(means.mean())}
    out["ci95_eq_low"], out["ci95_eq_high"] = percentile_ci(eq_draws)
    if np.all(se > TOL):   # SE ≈ 0 (mọi Δ_s bằng nhau; bootstrap chỉ còn sai số làm tròn): IVW không xác định
        w = 1.0 / se ** 2
        ivw = float((w * means).sum() / w.sum())
        q = float((w * (means - ivw) ** 2).sum())
        out.update({"delta_ivw": ivw, "se_ivw": float(1.0 / np.sqrt(w.sum()))})
        out["ci95_ivw_low"], out["ci95_ivw_high"] = percentile_ci((w[:, None] * draws).sum(axis=0) / w.sum())
        out["q"] = q
        out["i2"] = max(0.0, (q - (len(cohorts) - 1)) / q) if q > 0 else 0.0
        weights = w / w.sum()
    else:   # SE = 0 ở một cohort: IVW không xác định
        out.update({"delta_ivw": np.nan, "se_ivw": np.nan, "ci95_ivw_low": np.nan, "ci95_ivw_high": np.nan, "q": np.nan, "i2": np.nan})
        weights = np.full(len(cohorts), np.nan)
    for c, wc, sc in zip(cohorts, weights, se):
        out[f"weight_{c}"], out[f"se_{c}"] = float(wc), float(sc)
    return out


# ------------------------------------------------------------------------------------------------- quy tắc đọc
def decide(cells: pd.DataFrame, pooled: pd.DataFrame) -> pd.DataFrame:
    gp = pooled[pooled["pool"] == "gpl570"]

    def eq(comp, n_t):
        hit = gp[(gp.comparison == comp) & (gp.n_t == n_t)]
        return hit.iloc[0] if len(hit) else None

    c1_lower = cells[(cells.comparison == "C1") & (cells.label == "MVP lower")]
    r5 = eq("C1", "5")
    r1a = c1_lower.empty
    r1b = r5 is not None and r5.ci95_eq_low > 0
    r1 = {"rule": "R1", "hypothesis": "H2", "outcome": "robust" if (r1a and r1b) else "not robust",
          "condition_a_no_C1_MVP_lower": bool(r1a), "condition_b_eq_ci_n5_above_0": bool(r1b),
          "detail": (f"C1 'MVP lower': {len(c1_lower)} ô; gộp trọng số bằng nhau n_T = 5: Δ = {r5.delta_eq:.4f}, "
                     f"CI [{r5.ci95_eq_low:.4f}; {r5.ci95_eq_high:.4f}]" if r5 is not None else "thiếu bản gộp C1 n_T = 5")}
    c23_lower = cells[cells.comparison.isin(["C2", "C3"]) & (cells.label == "MVP lower")]
    lows, missing = [], []
    for comp in ("C2", "C3"):
        for n_t in N_T:
            r = eq(comp, n_t)
            if r is None:
                missing.append(f"{comp} n_T={n_t}")
            else:
                lows.append((comp, n_t, float(r.ci95_eq_low)))
    r2b = not missing and all(lo > -MARGIN for _, _, lo in lows)
    r2a = c23_lower.empty
    r2 = {"rule": "R2", "hypothesis": "H2c", "outcome": "robust" if (r2a and r2b) else "not robust",
          "condition_a_no_C2_C3_MVP_lower": bool(r2a), "condition_b_eq_ci_low_above_minus_margin": bool(r2b),
          "detail": f"C2, C3 'MVP lower': {len(c23_lower)} ô; cận dưới gộp trọng số bằng nhau: "
                    + "; ".join(f"{c} n_T={n}: {lo:.4f}" for c, n, lo in lows) + (f"; thiếu {missing}" if missing else "")}
    out = pd.DataFrame([r1, r2])
    out["limitation"] = LIMITATION
    return out


# ------------------------------------------------------------------------------------------------- dựng bảng
def build(w6: dict, r_per: dict, n_boot: int) -> dict:
    """w6: {cohort: per_run đã chuẩn hoá}; r_per: {cohort: per_run của ptLasso, Trans-GLM} (có thể rỗng)."""
    split_rows, cells, by_k, five, desc = [], [], [], [], []
    deltas: dict = {}
    for comp, a, b in REGISTERED:
        for cohort, per in w6.items():
            pairs = paired(per, per, a, b)
            sv = split_values(pairs[pairs.n_t.isin(N_T)])
            for n_t, g in sv.groupby("n_t"):
                g = g.sort_values("split")
                d = g.delta.to_numpy(float)
                deltas[(comp, cohort, n_t)] = d
                split_rows += [{"comparison": comp, "arm_a": a, "arm_b": b, "cohort": cohort, "n_t": n_t, "split": int(s), "delta_s": float(v),
                                "auroc_a": float(x), "auroc_b": float(y)} for s, v, x, y in g[["split", "delta", "auroc_a", "auroc_b"]].itertuples(index=False)]
                cells.append({"comparison": comp, "arm_a": a, "arm_b": b, "cohort": cohort, "n_t": n_t,
                              **summarize(d, n_boot, seed_of("cell", cohort, n_t, comp)), "p_wilcoxon": wilcoxon_two_sided(d)})
                first = g[g.split.isin(range(5))].delta.to_numpy(float)
                five.append({"comparison": comp, "cohort": cohort, "n_t": n_t, "mean_splits_0_4": float(first.mean()), "n_splits_0_4": len(first),
                             "mean_splits_0_19": float(d.mean()), "n_splits_0_19": len(d), "change": float(d.mean() - first.mean())})
            p = pairs[pairs.n_t.isin(N_T)]
            for k in K_ALL:
                sk = split_values(p, ks=(k,), strict=False)
                for n_t, g in sk.groupby("n_t"):
                    by_k.append({"comparison": comp, "cohort": cohort, "n_t": n_t, "k": k,
                                 **summarize(g.sort_values("split").delta.to_numpy(float), n_boot, seed_of("by_k", cohort, n_t, comp, k))})
    for comp, a, b in DESCRIPTIVE:
        for cohort, per in w6.items():
            src_a = r_per.get(cohort) if ARMS[a][0] in ("ptlasso", "transglm") else per
            src_b = r_per.get(cohort) if ARMS[b][0] in ("ptlasso", "transglm") else per
            if src_a is None or src_b is None:
                continue
            pairs = paired(src_a, src_b, a, b)
            pairs = pairs[pairs.n_t.isin(N_T)]
            if pairs.empty:
                continue
            sv = split_values(pairs, strict=False)
            for n_t, g in sv.groupby("n_t"):
                desc.append({"comparison": comp, "arm_a": a, "arm_b": b, "cohort": cohort, "n_t": n_t,
                             **summarize(g.sort_values("split").delta.to_numpy(float), n_boot, seed_of("descriptive", cohort, n_t, comp))})
    cells = label_cells(pd.DataFrame(cells))
    pooled = []
    for comp, _, _ in REGISTERED:
        for n_t in N_T:
            gpl = {c: deltas[(comp, c, n_t)] for c in GPL570 if (comp, c, n_t) in deltas}
            if gpl:
                pooled.append({"pool": "gpl570", "comparison": comp, "n_t": n_t, **pool(gpl, n_boot, seed_of("pool", "gpl570", n_t, comp))})
            for c in (c for c in w6 if c not in GPL570):
                hit = cells[(cells.comparison == comp) & (cells.cohort == c) & (cells.n_t == n_t)]
                if len(hit):   # báo riêng, đúng số của ô
                    r = hit.iloc[0]
                    pooled.append({"pool": c, "comparison": comp, "n_t": n_t, "n_cohorts": 1, "cohorts": c, "delta_eq": r.mean_delta,
                                   "ci95_eq_low": r.ci_low, "ci95_eq_high": r.ci_high})
    pooled = pd.DataFrame(pooled)
    order = {"n_t": lambda s: s.astype(int)}
    sort = lambda df, cols: df.sort_values(cols, key=lambda s: order[s.name](s) if s.name in order else s).reset_index(drop=True)  # noqa: E731
    return {"split_values": sort(pd.DataFrame(split_rows), ["comparison", "cohort", "n_t", "split"]),
            "cells": sort(cells, ["comparison", "cohort", "n_t"]), "pooled": sort(pooled, ["comparison", "pool", "n_t"]),
            "by_k": sort(pd.DataFrame(by_k), ["comparison", "cohort", "n_t", "k"]),
            "five_vs_twenty": sort(pd.DataFrame(five), ["comparison", "cohort", "n_t"]),
            "descriptive": sort(pd.DataFrame(desc), ["comparison", "cohort", "n_t"]) if desc else pd.DataFrame(),
            "decisions": decide(cells, pooled)}


def load_side(src: Source, cohorts, with_config: bool) -> dict:
    out = {}
    for c in cohorts:
        out[c] = {"per_run": _norm(src.csv(f"{c}/rq2_mvp_per_run.csv")), "genes": _norm(src.csv(f"{c}/rq2_mvp_selected_genes.csv")),
                  "pi": src.read_bytes(f"{c}/rq2_source_pi.csv"), "config": src.json(f"{c}/config.json") if with_config else {}}
    return out


def main(argv=None, script=__file__) -> int:
    args = parse_args(argv)
    src_path = args.input or DATA_ROOT.joinpath(*C.RESULT_DIR, W6_DIR)
    prov = start_run(script, params={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    t0 = time.time()
    out = results_dir(args.out)
    w6_src, ref_src = Source(src_path, W6_DIR), Source(args.reference, REF_DIR)
    opened = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    w6 = load_side(w6_src, args.cohorts, with_config=True)
    ref = load_side(ref_src, args.cohorts, with_config=False)
    cfg = {"experiment": "W6_tables", "spec": "Review 20/11/2026 Bảng 7 (QĐ234); lịch QĐ335", "input": str(src_path), "input_sha256": w6_src.sha256(),
           "reference": str(args.reference), "reference_sha256": ref_src.sha256(), "cohorts": args.cohorts, "results_opened_at_utc": opened,
           "splits_sha256_expected": SPLITS_SHA256, "splits_sha256_in_w6_config": {c: w6[c]["config"].get("fewshot_splits_sha256") for c in w6},
           "source_pi_sha256_expected": PI_SHA256, "w6_commit": {c: w6[c]["config"].get("commit_hash") for c in w6}}
    # G1 trước tiên
    g1, bad = gate_g1(w6, ref)
    g1.to_csv(out / "w6_gate_g1.csv", index=False, encoding="utf-8-sig")
    cfg["g1"] = {"passed": bool((g1.status == "ok").all()), "rows": g1[["cohort", "check", "n_compared", "n_bad", "status"]].to_dict("records")}
    if not cfg["g1"]["passed"]:
        bad.to_csv(out / "w6_gate_g1_mismatches.csv", index=False, encoding="utf-8-sig")
        write_config(out, prov, {**cfg, "elapsed_s": time.time() - t0, "versions": all_versions()})
        print(f"G1 KHÔNG ĐẠT: {len(bad)} dòng lệch, xem {out / 'w6_gate_g1_mismatches.csv'}. R0: không có bảng W6; báo và dừng.", flush=True)
        return 1
    print(f"G1 đạt: {int(g1.n_compared.sum())} so sánh", flush=True)
    try:
        cfg["g2"] = gate_g2(w6_src.csv("rq2_equality_report.csv", required=False), args.cohorts)
    except GateError as exc:
        write_config(out, prov, {**cfg, "g2": {"passed": False, "error": str(exc)}, "elapsed_s": time.time() - t0, "versions": all_versions()})
        print(f"{exc}. R0: không có bảng W6; báo và dừng.", flush=True)
        return 1
    print(f"G2 đạt: {cfg['g2']}", flush=True)
    r_per = {}
    if args.r_input:
        r_src = Source(args.r_input, R_DIR)
        cfg["r_input"], cfg["r_input_sha256"] = str(args.r_input), r_src.sha256()
        for c in args.cohorts:
            df = r_src.csv(f"{c}/e7_r_per_run.csv", required=False)
            if df is not None:
                r_per[c] = _norm(df)
    tables = build({c: w6[c]["per_run"] for c in w6}, r_per, args.n_boot)
    for name, key in (("w6_split_values", "split_values"), ("w6_cells", "cells"), ("w6_pooled", "pooled"), ("w6_by_k", "by_k"),
                      ("w6_5_vs_20", "five_vs_twenty"), ("w6_descriptive", "descriptive"), ("w6_decisions", "decisions")):
        tables[key].to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    cfg.update({"k_avg": list(K_AVG), "k_descriptive": list(K_ALL), "n_t": list(N_T), "n_splits": N_SPLITS, "n_subsets": N_SUBSETS,
                "registered": [list(x) for x in REGISTERED], "descriptive": [list(x) for x in DESCRIPTIVE], "arms": {k: list(v) for k, v in ARMS.items()},
                "test": "Wilcoxon dấu hạng hai phía, Δ làm tròn 1e−12, phân phối chính xác có hạng hoà (E2, phiếu 25/12/2026); Holm trong từng so sánh qua các ô cohort × n_T",
                "bootstrap": "phân vị, theo lần chia; gộp: cùng vòng, rút lần chia độc lập trong từng cohort", "n_boot": args.n_boot,
                "seed_rule": "CRC32('w6|<bảng>|<khoá>')", "margin": MARGIN, "alpha": ALPHA, "labels": list(LABELS), "pool_gpl570": list(GPL570),
                "decisions": tables["decisions"][["rule", "outcome", "detail"]].to_dict("records"), "limitation": LIMITATION,
                "elapsed_s": time.time() - t0, "versions": all_versions()})
    files = [p for p in (src_path, args.reference, args.r_input) if p and Path(p).suffix == ".zip"]
    write_config(out, prov, cfg, data_files=files)
    with pd.option_context("display.width", 220, "display.max_columns", None, "display.max_colwidth", 200):
        print(tables["decisions"][["rule", "hypothesis", "outcome", "detail"]].to_string(index=False))
    print("ghi", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
