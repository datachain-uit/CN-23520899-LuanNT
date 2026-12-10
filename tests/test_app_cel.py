"""Chức năng 4 của ứng dụng minh hoạ (QĐ344, Review 09/12 Bảng 3): từ tệp CEL đến dự đoán.

Ngưỡng (f), (g), (h) nằm ở app/cel/checks.py và được commit trước khi notebook Kaggle chạy (g), (h).
Test cần dữ liệu thật (KLTN_DATA_ROOT, KLTN_RQ2_RESULTS, KLTN_CEL_RESULTS) hoặc R (Rscript, KLTN_CEL_REF) tự bỏ qua khi thiếu.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.cel import checks as K


def _checks(r=(0.99, 0.99, 0.99), p_cel=(0.10, 0.80, 0.30), p_locked=(0.11, 0.79, 0.31)) -> pd.DataFrame:
    n = len(r)
    return pd.DataFrame({"sample_id": [f"GSM{i}" for i in range(n)], "r_all": r, "dabs_panel_median": [0.1] * n,
                         "dabs_panel_max": [0.2] * n, "p_mvp_cel": p_cel, "p_mvp_locked": p_locked,
                         "p_to_cel": p_cel, "p_to_locked": p_locked})


AUC_OK = ({"mvp": 0.95, "target_only": 0.90}, {"mvp": 0.951, "target_only": 0.905})


def test_thresholds_frozen():
    assert K.KEY == ("gse37745", 0, 0, "5", 5)
    assert K.TOL_F == 1e-6
    assert K.R_MIN == 0.98
    assert K.DP_MAX == 0.05
    assert K.DAUC_MAX == 0.01
    assert K.TOL_RMA == 1e-6


def test_evaluate_pass():
    out = K.evaluate(_checks(), *AUC_OK, panels_equal=True, gamma_equal=True)
    assert out["g"] and out["h"]
    assert out["n"] == 3 and out["label_mismatch"] == []
    assert out["r_min"] == pytest.approx(0.99)
    assert out["dp_max"] == pytest.approx(0.01)


def test_evaluate_fail_label():
    out = K.evaluate(_checks(p_cel=(0.51, 0.80, 0.30), p_locked=(0.49, 0.79, 0.31)), *AUC_OK, panels_equal=True, gamma_equal=True)
    assert out["g"] and not out["h"]
    assert out["label_mismatch"] == ["GSM0"]


def test_evaluate_fail_r():
    out = K.evaluate(_checks(r=(0.99, 0.97, 0.99)), *AUC_OK, panels_equal=True, gamma_equal=True)
    assert not out["g"]


def test_evaluate_fail_auroc_and_panel():
    bad_auc = ({"mvp": 0.95, "target_only": 0.90}, {"mvp": 0.97, "target_only": 0.90})
    assert not K.evaluate(_checks(), *bad_auc, panels_equal=True, gamma_equal=True)["h"]
    assert not K.evaluate(_checks(), *AUC_OK, panels_equal=False, gamma_equal=True)["h"]
    assert not K.evaluate(_checks(), *AUC_OK, panels_equal=True, gamma_equal=False)["h"]


def _cel_results() -> Path | None:
    env = os.environ.get("KLTN_CEL_RESULTS")
    return Path(env) if env and Path(env).exists() else None


@pytest.mark.skipif(_cel_results() is None, reason="cần KLTN_CEL_RESULTS (gói kết quả của notebook Kaggle)")
def test_package_summary():
    from app.cel import stages_io
    src = _cel_results()
    summary = json.loads(stages_io.read_text(src, "summary.json"))
    checks = pd.read_csv(stages_io.open_member(src, "checks.csv"))
    assert {"f", "g", "h", "n"} <= set(summary)
    assert summary["n"] == 57 and len(checks) == 57
    again = K.evaluate(checks, summary["auroc_cel"], summary["auroc_locked"], panels_equal=summary["panels_equal"],
                       gamma_equal=summary["gamma_equal"])
    assert (again["g"], again["h"]) == (summary["g"], summary["h"])


# ------------------------------------------------------------------------------------------------- Task 2: bảng probe (f)
def _toy_expression():
    # probe × mẫu; G1 có 2 probe (p2 phương sai lớn hơn), G2 có 2 probe (q1 có NaN nên bị bỏ), G3 một probe
    expr = pd.DataFrame({"S1": [1.0, 1.0, np.nan, 5.0, 7.0], "S2": [1.1, 3.0, 2.0, 5.5, 7.5], "S3": [0.9, 6.0, 4.0, 6.0, 8.0]},
                        index=["p1", "p2", "q1", "q2", "r1"])
    symbols = pd.Series({"p1": "G1", "p2": "G1", "q1": "G2", "q2": "G2", "r1": "G3", "zz": "G9"})
    return expr, symbols


def test_build_probe_map_picks_max_variance():
    from app.cel import probe_map as P
    expr, symbols = _toy_expression()
    m = P.build_probe_map(expr, symbols).set_index("gene").probeset.to_dict()
    assert m == {"G1": "p2", "G2": "q2", "G3": "r1"}


def test_build_matches_collapse():
    from app.cel import probe_map as P
    expr, symbols = _toy_expression()
    m = P.build_probe_map(expr, symbols)
    ref = P.collapse_probes(expr, symbols)
    for s in expr.columns:
        got = P.apply_probe_map(expr[s], m, ref.columns.to_numpy())
        np.testing.assert_array_equal(got.astype(np.float32), ref.loc[s].to_numpy())


def test_apply_probe_map_order():
    from app.cel import probe_map as P
    expr, symbols = _toy_expression()
    m = P.build_probe_map(expr, symbols)
    got = P.apply_probe_map(expr["S2"], m, np.array(["G3", "G1"]))
    np.testing.assert_array_equal(got, [7.5, 3.0])


def test_apply_probe_map_missing_gene():
    from app.cel import probe_map as P
    expr, symbols = _toy_expression()
    m = P.build_probe_map(expr, symbols)
    with pytest.raises(ValueError, match="GENE_X"):
        P.apply_probe_map(expr["S1"], m, np.array(["G1", "GENE_X"]))


def test_check_f_toy():
    from types import SimpleNamespace
    from app.cel import probe_map as P
    expr, symbols = _toy_expression()
    m = P.build_probe_map(expr, symbols)
    ref = P.collapse_probes(expr, symbols)
    ds = SimpleNamespace(sample_ids=np.array(["S1", "S3"]), genes=ref.columns.to_numpy(), X=ref.loc[["S1", "S3"]].to_numpy(dtype=float).copy())
    assert P.check_f(m, expr, ds)["passed"]
    ds.X[1, 0] += 1e-3
    out = P.check_f(m, expr, ds)
    assert not out["passed"] and out["max_abs"] == pytest.approx(1e-3, rel=1e-3)


def test_luad_lusc_samples_exact_match():
    from app.cel import probe_map as P
    meta = pd.DataFrame({"Sample_characteristics_ch1_1": ["gender: male"] * 4,
                         "Sample_characteristics_ch1_2": ["histology: adeno", "histology: squamous", "histology: large", "histology: adeno x"]},
                        index=pd.Index(["A", "B", "C", "D"], name="sample_id"))
    assert P.luad_lusc_samples(meta) == ["A", "B"]
