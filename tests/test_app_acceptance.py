"""Kiểm chấp nhận của ứng dụng minh hoạ (QĐ339, Review 04/12 Bảng 9).

(a) AUROC chạy lại của ba khoá (khác cohort, khác n_T) trùng rq2_mvp_per_run.csv, cả hai nhánh, sai khác ≤ 1e−12.
(b) Xác suất từng bệnh nhân của ba khoá đó trùng rq2_mvp_scores.csv, sai khác ≤ 1e−12.
(c) Số của Chức năng 1 trùng rq2_cells.csv (≤ 1e−12) và các ô của Bảng 5.12 (ba chữ số thập phân).
(d) git diff giữa kltn-freeze (trước 08/12: commit W6 mà nhánh demo tách ra) và HEAD chỉ có tệp được phép.

(a)–(c) cần dữ liệu thật: KLTN_DATA_ROOT, KLTN_RQ2_RESULTS (zip hoặc thư mục RQ2_mvp đã khoá) và, cho (c), KLTN_RQ2_TABLES
(zip của make_rq2_rq4_all hoặc thư mục RQ2_tables); thiếu thì bỏ qua và nêu lý do.
"""

from __future__ import annotations

import fnmatch
import io
import os
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app import core

REPO = Path(__file__).resolve().parents[1]
TOL = 1e-12
KEYS = [("gse10245", 1, 2, "5", 3), ("gse30219", 2, 1, "10", 5), ("gse42127", 4, 3, "20", 10)]
# Bảng 5.12 (chapter5.tex, tab:res-mvp-cohorts): (cohort, n_T) -> (MVP, target-only, Δ), ba chữ số thập phân
TABLE_5_12 = {
    ("gse10245", "5"): (0.957, 0.896, 0.062), ("gse10245", "10"): (0.969, 0.925, 0.044),
    ("gse30219", "5"): (0.987, 0.983, 0.004), ("gse30219", "10"): (0.986, 0.983, 0.003), ("gse30219", "20"): (0.986, 0.983, 0.003),
    # GSE37745 n_T = 10: Δ = 0,018485 -> 0,018; bản thảo 04/12 ghi nhầm 0,019 (sửa trong bản 10/12)
    ("gse37745", "5"): (0.988, 0.951, 0.037), ("gse37745", "10"): (0.991, 0.972, 0.018), ("gse37745", "20"): (0.991, 0.983, 0.008),
    ("gse42127", "5"): (0.904, 0.829, 0.076), ("gse42127", "10"): (0.915, 0.864, 0.051), ("gse42127", "20"): (0.924, 0.903, 0.021),
}
ALLOWED = ("app/*", "tests/test_app_*.py", "requirements-app.txt", "README.md")
DEMO_BASE = "089965f"            # commit W6 (05/12) mà nhánh demo tách ra; thay bằng kltn-freeze khi tag có


def _need(*names):
    missing = [n for n in names if not os.environ.get(n) or not Path(os.environ[n]).exists()]
    if missing:
        pytest.skip(f"cần dữ liệu thật: đặt {', '.join(missing)}")


@pytest.fixture(scope="module")
def locked():
    _need("KLTN_DATA_ROOT", "KLTN_RQ2_RESULTS")
    return core.load_results()


@pytest.fixture(scope="module")
def reruns(locked):
    return {key: core.rerun_key(*key) for key in KEYS}


def _ref(per, split, subset, n_t, k):
    r = per[(per.split == split) & (per.subset == subset) & (per.n_t == n_t) & (per.k == k)]
    return {"mvp": r[(r.method == "mvp") & (r.gamma_rule == "m5_pos")],
            "target_only": r[(r.method == "mvp") & (r.gamma_rule == "fixed") & (r.gamma_key == 0) & (r.prefilter_space == "target")]}


@pytest.mark.parametrize("key", KEYS, ids=lambda k: f"{k[0]}-nT{k[3]}-k{k[4]}")
def test_a_rerun_auroc_matches_locked_per_run(locked, reruns, key):
    cohort, split, subset, n_t, k = key
    ref = _ref(locked[cohort][0], split, subset, n_t, k)
    run = reruns[key]
    for arm in ("mvp", "target_only"):
        assert len(ref[arm]) == 1
        got = run.per_run[run.per_run.arm == arm].iloc[0]
        assert abs(float(got.auroc) - float(ref[arm].auroc.iloc[0])) <= TOL, arm
        assert float(got.gamma) == float(ref[arm].gamma.iloc[0]), arm


@pytest.mark.parametrize("key", KEYS, ids=lambda k: f"{k[0]}-nT{k[3]}-k{k[4]}")
def test_b_patient_probabilities_match_locked_scores(locked, reruns, key):
    cohort, split, subset, n_t, k = key
    per, sc = locked[cohort]
    ref = _ref(per, split, subset, n_t, k)
    run = reruns[key]
    for arm in ("mvp", "target_only"):
        row = ref[arm].iloc[0]
        want = sc[(sc.split == split) & (sc.subset == subset) & (sc.n_t == n_t) & (sc.k == k) & (sc.method == row.method)
                  & (sc.gamma_key == float(row.gamma_key)) & (sc.prefilter_space == row.prefilter_space)]
        got = run.scores[["sample_id", f"score_{arm}", "y_true"]].merge(want[["sample_id", "score", "y_true"]], on="sample_id", validate="one_to_one")
        assert len(got) == len(want) == len(run.scores) > 0
        assert (got.y_true_x == got.y_true_y).all()
        assert np.max(np.abs(got[f"score_{arm}"] - got.score)) <= TOL, arm
        for sid in run.scores.sample_id.head(3):
            head, _ = core.patient_table(run, sid)
            assert abs(head[f"p_LUSC_{arm}"] - float(want.loc[want.sample_id == sid, "score"].iloc[0])) <= TOL


def _cells() -> pd.DataFrame:
    _need("KLTN_RQ2_TABLES")
    src = Path(os.environ["KLTN_RQ2_TABLES"])
    if src.suffix == ".zip":
        with zipfile.ZipFile(src) as zf:
            hit = [n for n in zf.namelist() if n.endswith("RQ2_tables/rq2_cells.csv")]
            return pd.read_csv(io.BytesIO(zf.read(hit[0])), dtype={"n_t": str}, float_precision="round_trip")
    return pd.read_csv(src / "rq2_cells.csv", dtype={"n_t": str}, float_precision="round_trip")


def test_c_function1_matches_rq2_cells_and_table_5_12(locked):
    cells = _cells()
    cells = cells[cells.comparison == "target_only"].set_index(["cohort", "n_t"])
    seen = 0
    for cohort in core.COHORTS:
        for r in core.k_avg_table(locked[cohort][0], cohort).itertuples():
            ref = cells.loc[(cohort, r.n_t)]
            assert abs(r.auroc_mvp_mean - ref.auroc_mvp_mean) <= TOL
            assert abs(r.auroc_ref_mean - ref.auroc_ref_mean) <= TOL
            assert abs(r.delta - ref.delta) <= 1e-9
            if (cohort, r.n_t) in TABLE_5_12:
                want = TABLE_5_12[(cohort, r.n_t)]
                assert (round(r.auroc_mvp_mean, 3), round(r.auroc_ref_mean, 3), round(r.delta, 3)) == want, (cohort, r.n_t)
                seen += 1
    assert seen == len(TABLE_5_12)


def test_c_summary_table_reads_locked_rows_only(locked):
    per = locked["gse37745"][0]
    tab = core.summary_table(per, "5", 4).set_index("arm")
    assert list(tab.index) == ["mvp", "target_only", "select_on_source", "pooled", "ihc_4"]
    assert (tab.n_runs == 20).all()
    rows = per[(per.method == "pooled") & (per.n_t == "5") & (per.k == 4)]
    assert tab.loc["pooled", "auroc_mean"] == rows.auroc.mean()


def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout


def test_d_demo_branch_only_adds_allowed_files():
    try:
        base = "kltn-freeze" if _git("tag", "--list", "kltn-freeze").strip() else DEMO_BASE
        _git("cat-file", "-e", f"{base}^{{commit}}")
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("không có lịch sử git của commit gốc (bản sao nông?)")
    changed = [p for p in _git("diff", "--name-only", base, "--").splitlines() if p]
    changed += [p for p in _git("ls-files", "--others", "--exclude-standard").splitlines() if p]
    bad = [p for p in changed if not any(fnmatch.fnmatch(p, pat) for pat in ALLOWED)]
    assert not bad, f"nhánh demo sửa tệp ngoài phạm vi QĐ339: {bad}"


def test_arms_follow_locked_design():
    assert core.arms_for("5", 2) == ["mvp", "target_only", "select_on_source", "pooled", "ihc_2"]
    assert core.arms_for("10", 3) == ["mvp", "target_only", "select_on_source", "pooled"]
    assert core.arms_for("40", 4) == ["mvp", "target_only", "ihc_4"]


@pytest.mark.parametrize("page", ["1", "2", "3"])
def test_e_app_runs_each_page_without_error(locked, page):
    """(e) Ứng dụng chạy được: mỗi trang chạy hết không lỗi, trang 2 và 3 chạy lại một khoá qua tham số URL."""
    testing = pytest.importorskip("streamlit.testing.v1")
    at = testing.AppTest.from_file(str(REPO / "app" / "app.py"), default_timeout=300)
    for name, value in {"cohort": "gse10245", "n_t": "5", "k": "3", "split": "1", "subset": "2", "trang": page, "chay": "1",
                        "ghichu": "1"}.items():          # dải cảnh báo đang tạm ẩn mặc định; ?ghichu=1 hiện lại
        at.query_params[name] = value
    at.run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert at.warning[0].value == core.DISCLAIMER
    if page != "1":
        assert any("AUROC" in m.value or "P(LUSC)" in m.label for m in at.metric)
