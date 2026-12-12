"""Lõi của ứng dụng minh hoạ (QĐ339, Review 04/12 Mục 6.4). Chỉ gọi hàm sẵn có của kho, không viết lại thuật toán.

Ba chức năng:
  1. load_results / summary_table / k_avg_table: kết quả đã khoá của JOB rq2_mvp (đọc rq2_mvp_per_run.csv, không tính lại).
  2. rerun_key: chạy lại một khoá (cohort, split, subset, n_T, k) cho target-only và MVP bằng run_arms của scripts/run_rq2_mvp.py.
  3. patient_table: nhãn thật, xác suất LUSC của từng nhánh và giá trị z (theo L_T) của các gen trong panel cho một bệnh nhân của Te_T.

Đường dẫn:
  KLTN_DATA_ROOT     dữ liệu đã xử lý và bản chia (như mọi script của kho).
  KLTN_RQ2_RESULTS   kết quả đã khoá: zip của JOB rq2_mvp (vd. rq2_mvp_1b7c021_results.zip) hoặc thư mục RQ2_mvp;
                     mặc định <KLTN_DATA_ROOT>/results/survey_v2/RQ2_mvp.

Ứng dụng phục vụ nghiên cứu, không phải công cụ chẩn đoán.
"""

from __future__ import annotations

import io
import os
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from survey_v2 import config as C  # noqa: E402
from survey_v2.data import align_to_genes, common_genes, load_dataset, variance_prefilter  # noqa: E402
from survey_v2.methods import zscore_fit  # noqa: E402
from survey_v2.mvp import penalty_weights  # noqa: E402
from survey_v2.fewshot import fewshot_runs, n_t_sort_key  # noqa: E402
from survey_v2.runlog import DATA_ROOT  # noqa: E402
from scripts.build_fewshot_splits import fewshot_path  # noqa: E402
from scripts.make_rq2_tables import K_AVG, MVP_RULE, _arm_rows, _normalize, load_inputs  # noqa: E402
from scripts import run_rq2_mvp as R  # noqa: E402

DISCLAIMER = "Ứng dụng minh hoạ kết quả nghiên cứu, không phải công cụ chẩn đoán."
COHORTS = tuple(C.FEWSHOT_COHORTS)
N_T_LEVELS = ("5", "10", "20")
K_GRID = (2, 3, 4, 5, 10)
D3_N_T = tuple(str(v) for v in C.TRANSFER_N_T)
IHC_BY_K = {2: "ihc_2", 4: "ihc_4"}
ARM_LABELS = {"mvp": "MVP (m5_pos)", "target_only": "Target-only", "select_on_source": "Select-on-source", "pooled": "Pooled",
              "ihc_2": "Panel IHC 2 gen", "ihc_4": "Panel IHC 4 gen"}
POSITIVE_CLASS = "LUSC"          # y = 1 (nhãn của survey_v2: LUAD = 0, LUSC = 1)


# ------------------------------------------------------------------------------------------------- đường dẫn
def results_path() -> Path:
    env = os.environ.get("KLTN_RQ2_RESULTS")
    return Path(env) if env else DATA_ROOT.joinpath(*C.RESULT_DIR, "RQ2_mvp")


def _read_member(src: Path, rel: str, **kw) -> pd.DataFrame:
    """Đọc RQ2_mvp/<rel> từ zip của JOB hoặc thư mục RQ2_mvp."""
    src = Path(src)
    if src.suffix == ".zip":
        with zipfile.ZipFile(src) as zf:
            hits = [n for n in zf.namelist() if n.endswith("RQ2_mvp/" + rel)]
            if len(hits) != 1:
                raise FileNotFoundError(f"{src}: cần đúng một RQ2_mvp/{rel}, thấy {len(hits)}")
            return pd.read_csv(io.BytesIO(zf.read(hits[0])), **kw)
    path = src / rel
    if not path.exists():
        raise FileNotFoundError(f"thiếu {path}")
    return pd.read_csv(path, **kw)


# ------------------------------------------------------------------------------------------------- Chức năng 1
def load_results(src: Path | None = None, cohorts=COHORTS) -> dict:
    """{cohort: (per_run, scores)} đã chuẩn hoá cột như make_rq2_tables.py."""
    src = Path(src) if src else results_path()
    if not src.exists():
        raise FileNotFoundError(f"không thấy kết quả đã khoá ở {src} (đặt KLTN_RQ2_RESULTS)")
    data, _ = load_inputs(src, cohorts)
    return {c: _normalize(per, sc) for c, (per, sc) in data.items()}


def arms_for(n_t: str, k: int) -> list:
    arms = ["mvp", "target_only"]
    if str(n_t) in D3_N_T:
        arms += ["select_on_source", "pooled"]
    if k in IHC_BY_K:
        arms.append(IHC_BY_K[k])
    return arms


def summary_table(per: pd.DataFrame, n_t: str, k: int) -> pd.DataFrame:
    """AUROC trung bình qua các lần chạy (5 lần chia × 4 tập con) của từng nhánh ở một (n_T, k)."""
    out = []
    for arm in arms_for(n_t, k):
        rows = _arm_rows(per, arm, str(n_t), (int(k),), MVP_RULE)
        out.append({"arm": arm, "nhánh": ARM_LABELS[arm], "auroc_mean": float(rows.auroc.mean()), "auroc_sd": float(rows.auroc.std(ddof=1)),
                    "n_runs": int(len(rows))})
    return pd.DataFrame(out)


def k_avg_table(per: pd.DataFrame, cohort: str, ks=K_AVG) -> pd.DataFrame:
    """Bảng AUROC theo cohort (Chương 5): AUROC của MVP và target-only trung bình theo k ∈ {2, 3, 5} (mọi lần chạy, mọi k cùng trọng số), Δ = MVP − target-only."""
    out = []
    for n_t in sorted(per.n_t.unique(), key=n_t_sort_key):
        try:
            a = _arm_rows(per, "mvp", n_t, ks, MVP_RULE)
            b = _arm_rows(per, "target_only", n_t, ks, MVP_RULE)
        except ValueError:
            continue
        ma, mb = float(a.groupby("k").auroc.mean().mean()), float(b.groupby("k").auroc.mean().mean())
        out.append({"cohort": cohort, "n_t": n_t, "auroc_mvp_mean": ma, "auroc_ref_mean": mb, "delta": ma - mb})
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------- Chức năng 2
@dataclass
class MvpContext:
    """Phần của TransferContext mà nhánh mvp của run_arms dùng (genes, Xt, yt, pre). Không chọn panel nguồn theo k như
    TransferContext, vì nhánh mvp không đọc source_panels; dựng bằng đúng các hàm của survey_v2.transfer."""
    genes: np.ndarray
    Xt: np.ndarray
    yt: np.ndarray
    pre: np.ndarray


@dataclass
class Rerun:
    cohort: str
    split: int
    seed: int
    subset: int
    n_t: str
    k: int
    gamma: float                 # γ do M5 (m5_pos) chọn
    per_run: pd.DataFrame        # hai dòng: mvp (m5_pos) và target_only
    panels: dict                 # arm -> DataFrame (rank, gene, pi_source, w, in_both)
    scores: pd.DataFrame         # sample_id, y_true, score_mvp, score_target_only
    z: pd.DataFrame              # z theo L_T của mọi gen trong hai panel, hàng = bệnh nhân Te_T
    gamma_path: pd.DataFrame


def load_context(cohort: str, data_root: Path | None = None):
    """(ds, ctx, cid, jobs) của một cohort đích: dữ liệu, không gian gen chung với TCGA, lọc sơ bộ 5.000 gen trên nguồn."""
    root = Path(data_root) if data_root else DATA_ROOT
    source = load_dataset(root, C.SOURCE_DATASET, gene_space=None)
    ds = load_dataset(root, cohort)
    genes = common_genes(ds, source)
    Xs = align_to_genes(source, genes)
    ctx = MvpContext(genes=genes, Xt=align_to_genes(ds, genes), yt=ds.y, pre=variance_prefilter(Xs, C.PREFILTER_P0))
    man = pd.read_csv(fewshot_path(ds, None), dtype={"n_t": str})
    return ds, ctx, C.cohort_id(cohort), list(fewshot_runs(man))


def load_pi(cohort: str, ctx: MvpContext, src: Path | None = None) -> np.ndarray:
    """π của RQ2 (rq2_source_pi.csv của kết quả đã khoá); kiểm đúng danh sách gen của ctx.pre."""
    pi = _read_member(Path(src) if src else results_path(), f"{cohort}/rq2_source_pi.csv")
    if pi.gene.astype(str).tolist() != ctx.genes[ctx.pre].astype(str).tolist():
        raise ValueError(f"{cohort}: danh sách gen của rq2_source_pi.csv khác không gian gen đã lọc (dữ liệu khác bản đã chạy)")
    return pi.pi.to_numpy(dtype=float)


def rerun_key(cohort: str, split: int, subset: int, n_t: str, k: int, context=None, pi=None, data_root: Path | None = None,
              src: Path | None = None) -> Rerun:
    """Chạy lại một khoá bằng run_arms (nhánh mvp, γ chọn theo M5, lưới k và γ của JOB rq2_mvp để seed và đường C giống hệt)."""
    ds, ctx, cid, jobs = context or load_context(cohort, data_root)
    pi = load_pi(cohort, ctx, src) if pi is None else pi
    hit = [j for j in jobs if j[0] == int(split) and j[2] == int(subset) and j[3] == str(n_t)]
    if len(hit) != 1:
        raise ValueError(f"{cohort}: không có lần chạy (split {split}, subset {subset}, n_T {n_t}) trong fewshot_splits.csv")
    s, seed, su, nt, train_ids, test_ids = hit[0]
    rows, gene_rows, score_rows, path_rows = R.run_arms(ctx, ds, cid, pi, s, seed, su, nt, train_ids, test_ids, list(K_GRID), list(R.GAMMA_GRID),
                                                        set(), set(), set(), C.PREFILTER_P0, True, "cv", ["mvp"])
    per = pd.DataFrame(rows)
    per["gamma_key"] = per.gamma.fillna(-1.0).astype(float)
    mvp = per[(per.gamma_rule == MVP_RULE) & (per.k == k)]
    to = per[(per.gamma_rule == "fixed") & (per.gamma_key == 0) & (per.prefilter_space == "target") & (per.k == k)]
    if len(mvp) != 1 or len(to) != 1:
        raise ValueError(f"run_arms không trả đúng một dòng m5_pos và một dòng target-only ở k = {k}")
    gamma = float(mvp.gamma.iloc[0])
    pick = {"mvp": (gamma, mvp.prefilter_space.iloc[0]), "target_only": (0.0, "target")}
    genes = pd.DataFrame(gene_rows)
    scores = pd.DataFrame(score_rows)
    panels, sc = {}, None
    for arm, (g, space) in pick.items():
        p = genes[(genes.k == k) & (genes.gamma == g) & (genes.prefilter_space == space)].sort_values("rank")
        p = p[["rank", "gene", "pi_source"]].reset_index(drop=True)
        p["pi_source"] = pd.to_numeric(p.pi_source, errors="coerce").astype(float)     # NaN: gen ngoài 5.000 gen lọc trên nguồn
        p["w"] = penalty_weights(p.pi_source.fillna(0.0).to_numpy(), g) if g > 0 else 1.0
        panels[arm] = p
        s_arm = scores[(scores.k == k) & (scores.gamma == g) & (scores.prefilter_space == space)][["sample_id", "y_true", "score"]]
        s_arm = s_arm.rename(columns={"score": f"score_{arm}"})
        sc = s_arm if sc is None else sc.merge(s_arm, on=["sample_id", "y_true"], how="outer", validate="one_to_one")
    both = set(panels["mvp"].gene) & set(panels["target_only"].gene)
    for p in panels.values():
        p["in_both"] = p.gene.isin(both)
    out = pd.concat([mvp.assign(arm="mvp"), to.assign(arm="target_only")], ignore_index=True)
    return Rerun(cohort, int(s), int(seed), int(su), str(nt), int(k), gamma, out, panels, sc.reset_index(drop=True),
                 _z_table(ds, ctx, train_ids, test_ids, sorted(set(panels["mvp"].gene) | set(panels["target_only"].gene))),
                 pd.DataFrame(path_rows))


def _z_table(ds, ctx: MvpContext, train_ids, test_ids, genes) -> pd.DataFrame:
    """z = (x − TB của L_T) / SD của L_T cho các gen của panel, như bước chuẩn hoá trước khi chọn gen (M7)."""
    index = {s: i for i, s in enumerate(ds.sample_ids)}
    col = {g: i for i, g in enumerate(ctx.genes)}
    cols = [col[g] for g in genes]
    tr = np.array([index[s] for s in train_ids]); te = np.array([index[s] for s in test_ids])
    mu, sd = zscore_fit(ctx.Xt[tr][:, cols])
    z = (ctx.Xt[te][:, cols] - mu) / sd
    return pd.DataFrame(z, columns=genes, index=pd.Index([str(s) for s in test_ids], name="sample_id"))


# ------------------------------------------------------------------------------------------------- Chức năng 3
def patient_table(run: Rerun, sample_id: str) -> tuple[dict, pd.DataFrame]:
    """(tóm tắt, bảng gen) cho một bệnh nhân của Te_T: nhãn thật, xác suất LUSC của từng nhánh; z của các gen trong hai panel."""
    row = run.scores[run.scores.sample_id.astype(str) == str(sample_id)]
    if len(row) != 1:
        raise ValueError(f"{sample_id} không thuộc Te_T của lần chạy này")
    r = row.iloc[0]
    head = {"sample_id": str(sample_id), "y_true": int(r.y_true), "nhãn thật": POSITIVE_CLASS if int(r.y_true) == 1 else "LUAD",
            "p_LUSC_mvp": float(r.score_mvp), "p_LUSC_target_only": float(r.score_target_only)}
    genes = []
    for arm, p in run.panels.items():
        for g in p.gene:
            genes.append({"nhánh": ARM_LABELS[arm], "gene": g, "z": float(run.z.loc[str(sample_id), g])})
    return head, pd.DataFrame(genes)
