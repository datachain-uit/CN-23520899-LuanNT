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
