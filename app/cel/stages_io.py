"""Đóng gói và đọc kết quả công đoạn 0–5 của Chức năng 4 (đầu ra của rma_stages.R).

Thư mục ra của rma_stages.R: stages.json, image.csv, hist.csv, kde.csv, ref_quantiles.csv, probeset.csv, detail.csv.
Gói: <gói>/<sample>/stages.json + arrays.npz; gói có thể là thư mục hoặc tệp zip (KLTN_CEL_RESULTS), kèm checks.csv,
summary.json, probe_map.csv ở gốc.
"""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

HIST_COLS = ("stage", "bin_left", "bin_right", "count", "ref_count")
DETAIL_COLS = ("probeset", "probe", "pm_raw", "pm_bg", "pm_q", "pm_log2", "probe_effect")


@dataclass
class CelStages:
    meta: dict
    image: np.ndarray
    hist: pd.DataFrame
    kde: pd.DataFrame
    ref_quantiles: np.ndarray
    probeset: pd.Series
    detail: pd.DataFrame


def read_stage_dir(out_dir: Path) -> CelStages:
    """Đọc thẳng thư mục ra của rma_stages.R (dùng cho tệp tải lên, không qua đóng gói)."""
    d = Path(out_dir)
    ps = pd.read_csv(d / "probeset.csv", dtype={"probeset": str})
    return CelStages(meta=json.loads((d / "stages.json").read_text(encoding="utf-8")),
                     image=pd.read_csv(d / "image.csv", header=None).to_numpy(dtype=float),
                     hist=pd.read_csv(d / "hist.csv"), kde=pd.read_csv(d / "kde.csv"),
                     ref_quantiles=pd.read_csv(d / "ref_quantiles.csv").iloc[:, 0].to_numpy(dtype=float),
                     probeset=pd.Series(ps.value.to_numpy(dtype=float), index=ps.probeset.to_numpy(), name="value"),
                     detail=pd.read_csv(d / "detail.csv", dtype={"probeset": str}))


def pack_sample(out_dir: Path, dest: Path) -> Path:
    """Ghi <dest>/<sample>/stages.json + arrays.npz từ thư mục ra của rma_stages.R; trả thư mục của mẫu."""
    st = read_stage_dir(out_dir)
    target = Path(dest) / str(st.meta["sample"])
    target.mkdir(parents=True, exist_ok=True)
    (target / "stages.json").write_text(json.dumps(st.meta, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez_compressed(target / "arrays.npz", image=st.image.astype(np.float32),
                        hist_stage=st.hist.stage.to_numpy().astype("U"), hist_num=st.hist[list(HIST_COLS[1:])].to_numpy(dtype=float),
                        kde_which=st.kde.which.to_numpy().astype("U"), kde_num=st.kde[["x", "density"]].to_numpy(dtype=float),
                        ref_quantiles=st.ref_quantiles, probeset_id=st.probeset.index.to_numpy().astype("U"), probeset_value=st.probeset.to_numpy(),
                        detail_id=st.detail.probeset.to_numpy().astype("U"), detail_num=st.detail[list(DETAIL_COLS[1:])].to_numpy(dtype=float))
    return target


# ------------------------------------------------------------------------------------------------- đọc gói (thư mục hoặc zip)
def _zip_prefix(zf: zipfile.ZipFile) -> str:
    """Tiền tố chung nếu zip bọc gói trong một thư mục (vd. cel_…/GSM…/stages.json)."""
    names = zf.namelist()
    tops = {n.split("/", 1)[0] for n in names}
    if len(tops) == 1 and all("/" in n for n in names):
        top = tops.pop()
        if not any(n.endswith("/stages.json") and n.count("/") == 1 for n in names):
            return top + "/"
    return ""


def open_member(src: Path, rel: str) -> io.BytesIO:
    src = Path(src)
    if src.suffix == ".zip":
        with zipfile.ZipFile(src) as zf:
            name = _zip_prefix(zf) + rel
            if name not in zf.namelist():
                raise FileNotFoundError(f"{src}: không có {rel}")
            return io.BytesIO(zf.read(name))
    path = src / rel
    if not path.exists():
        raise FileNotFoundError(f"thiếu {path}")
    return io.BytesIO(path.read_bytes())


def read_text(src: Path, rel: str) -> str:
    return open_member(src, rel).read().decode("utf-8")


def list_samples(src: Path) -> list[str]:
    src = Path(src)
    if src.suffix == ".zip":
        with zipfile.ZipFile(src) as zf:
            pre = _zip_prefix(zf)
            rels = [n[len(pre):] for n in zf.namelist() if n.startswith(pre)]
    else:
        rels = [p.relative_to(src).as_posix() for p in src.glob("*/stages.json")]
    return sorted(r.split("/")[0] for r in rels if r.count("/") == 1 and r.endswith("/stages.json"))


def load_sample(src: Path, sample_id: str) -> CelStages:
    try:
        meta = json.loads(read_text(src, f"{sample_id}/stages.json"))
        a = np.load(open_member(src, f"{sample_id}/arrays.npz"), allow_pickle=False)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"gói kết quả không có mẫu {sample_id}") from exc
    hist = pd.DataFrame(a["hist_num"], columns=list(HIST_COLS[1:]))
    hist.insert(0, "stage", a["hist_stage"])
    kde = pd.DataFrame(a["kde_num"], columns=["x", "density"])
    kde.insert(0, "which", a["kde_which"])
    detail = pd.DataFrame(a["detail_num"], columns=list(DETAIL_COLS[1:]))
    detail.insert(0, "probeset", a["detail_id"])
    return CelStages(meta=meta, image=a["image"].astype(float), hist=hist, kde=kde, ref_quantiles=a["ref_quantiles"],
                     probeset=pd.Series(a["probeset_value"], index=a["probeset_id"], name="value"), detail=detail)
