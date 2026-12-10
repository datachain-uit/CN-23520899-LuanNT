"""Công đoạn 6–8 của Chức năng 4 (QĐ344): probe → gen, rồi chấm điểm bằng mô hình của khoá demo qua core.rerun_key (run_arms).

Vector gen từ tệp CEL thay hàng của một bệnh nhân Te_T trong bản sao của ctx.Xt. Theo M5 (Mệnh đề 4.5), panel, γ và mô hình
chỉ phụ thuộc L_T, nên chỉ điểm của hàng bị thay đổi; test kiểm điều này trên dữ liệu thật.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from app import core
from app.cel import checks as K
from app.cel.probe_map import apply_probe_map
from app.cel.stages_io import CelStages

PROBE_MAP = Path(__file__).with_name("gse37745_probe_map.csv")


@dataclass
class CelResult:
    genes: np.ndarray            # không gian gen (ctx.genes), cùng thứ tự với gene_vector
    gene_vector: np.ndarray
    run: core.Rerun
    slot: str
    p_mvp: float
    p_to: float


def load_probe_map(path: Path = PROBE_MAP) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str)


def panel_genes(run: core.Rerun) -> list[str]:
    """Gen của hai panel (MVP và target-only) của một lần chạy, theo thứ tự xuất hiện."""
    out = []
    for arm in ("mvp", "target_only"):
        out += [g for g in run.panels[arm].gene.astype(str) if g not in out]
    return out


def with_row(context, sample_id: str, vector: np.ndarray) -> tuple:
    """Bản sao (ds, ctx, cid, jobs) với hàng sample_id của ctx.Xt thay bằng vector; không sửa context gốc."""
    ds, ctx, cid, jobs = context
    ids = [str(s) for s in ds.sample_ids]
    if str(sample_id) not in ids:
        raise ValueError(f"{sample_id} không thuộc cohort {getattr(ds, 'name', '')}")
    vector = np.asarray(vector, dtype=float)
    if vector.shape != (len(ctx.genes),):
        raise ValueError(f"vector có {vector.size} giá trị, cần {len(ctx.genes)} (số gen của không gian gen)")
    Xt = ctx.Xt.copy()
    Xt[ids.index(str(sample_id))] = vector
    return ds, replace(ctx, Xt=Xt), cid, jobs


def default_slot(context) -> str:
    """Bệnh nhân Te_T đầu tiên của khoá demo theo thứ tự trong fewshot_splits.csv (chỗ đặt tệp CEL tải lên)."""
    _, split, subset, n_t, _ = K.KEY
    hit = [j for j in context[3] if j[0] == split and j[2] == subset and j[3] == n_t]
    return str(hit[0][5][0])


def score_cel(stages: CelStages, probe_map: pd.DataFrame, context, pi, sample_id: str | None) -> CelResult:
    """Công đoạn 6–8 cho khoá demo. sample_id = None: tệp tải lên, đặt vào default_slot và chỉ đọc điểm của hàng đó."""
    ctx = context[1]
    vec = apply_probe_map(stages.probeset, probe_map, ctx.genes)
    slot = str(sample_id) if sample_id is not None else default_slot(context)
    cohort, split, subset, n_t, k = K.KEY
    run = core.rerun_key(cohort, split, subset, n_t, k, context=with_row(context, slot, vec), pi=pi)
    row = run.scores[run.scores.sample_id.astype(str) == slot]
    if len(row) != 1:
        raise ValueError(f"{slot} không thuộc Te_T của khoá demo")
    return CelResult(np.asarray(ctx.genes).astype(str), vec, run, slot, float(row.score_mvp.iloc[0]), float(row.score_target_only.iloc[0]))


def consistency(res: CelResult, locked: core.Rerun, ds_vector: np.ndarray, panel: list[str]) -> dict:
    """Một dòng của checks.csv: vector gen từ CEL so với giá trị của bản dựng, xác suất so với bản khoá."""
    gene_names = list(res.genes)
    d = np.abs(res.gene_vector - np.asarray(ds_vector, dtype=float))
    idx = [gene_names.index(g) for g in panel]
    ref = locked.scores[locked.scores.sample_id.astype(str) == res.slot].iloc[0]
    return {"sample_id": res.slot, "r_all": float(np.corrcoef(res.gene_vector, ds_vector)[0, 1]),
            "dabs_panel_median": float(np.median(d[idx])), "dabs_panel_max": float(d[idx].max()),
            "p_mvp_cel": res.p_mvp, "p_mvp_locked": float(ref.score_mvp), "p_to_cel": res.p_to, "p_to_locked": float(ref.score_target_only)}
