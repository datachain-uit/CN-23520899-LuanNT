"""scripts/make_additional_file_2.py và scripts/make_analysis_log.py trên dữ liệu giả."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
from test_rq2_tables import synthetic  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


af2, log = _load("make_additional_file_2"), _load("make_analysis_log")


def _per(levels=("5", "pool")):
    return synthetic(cohort="gse30219", n_splits=5, n_subsets=4, n_ts=levels, ks=(2, 3, 5), seed=1, arms=())[0]


def test_sd_is_over_runs_after_averaging_k():
    per = _per()
    t = af2.level_metrics({"gse30219": per}, {"target-only": "target_only"})
    r = t[(t.n_t == "5") & (t.k == "2 3 5") & (t.metric == "auroc")].iloc[0]
    rows = per[(per.gamma_rule == "fixed") & (per.gamma == 0) & (per.prefilter_space == "target") & (per.n_t == "5")]
    v = rows.groupby(["split", "subset"]).auroc.mean()
    assert (r.n, r["mean"], r.sd) == (20, pytest.approx(v.mean()), pytest.approx(v.std(ddof=1)))


def test_full_pool_uses_five_splits():
    t = af2.level_metrics({"gse30219": _per()}, {"target-only": "target_only"})
    assert set(t[t.n_t == "pool"].n) == {5} and set(t[t.n_t == "5"].n) == {20}


def test_missing_metric_stops():
    per = _per()
    per.loc[per.index[0], "auroc"] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        af2.level_metrics({"gse30219": per}, {"target-only": "target_only", "source-weighted": "mvp", "fixed": "mvp|fixed|0|source"})


def test_unknown_comparison_stops():
    with pytest.raises(KeyError):
        af2.named(pd.DataFrame({"comparison": ["something_new"]}), {"target_only": ("source-weighted", "target-only")})


def test_split_level_rows_are_dropped_when_old_unit_was_the_run():
    d = pd.DataFrame({"n_t": ["5", "pool"], "delta": [1.0, 2.0]})
    assert list(af2.few_shot(d).n_t) == ["5"]


def test_agreement_gate():
    a = pd.DataFrame({"cohort": ["x", "y"], "v": [1.0, 2.0]})
    af2.must_agree("same", a, a.rename(columns={"v": "w"}), ["cohort"], [("v", "w")])
    with pytest.raises(SystemExit, match="G9"):
        af2.must_agree("G9", a, pd.DataFrame({"cohort": ["x", "y"], "w": [1.0, 2.1]}), ["cohort"], [("v", "w")])
    with pytest.raises(SystemExit, match="G9"):
        af2.must_agree("G9", a.head(1), pd.DataFrame({"cohort": ["x", "y"], "w": [1.0, 2.0]}), ["cohort"], [("v", "w")])


@pytest.mark.parametrize("bad", ["m5_cv", "MVP higher", "gộp", "W6", "e8_sex", "QD97", "D3"])
def test_internal_names_and_vietnamese_are_rejected(bad):
    with pytest.raises(SystemExit):
        af2.check_text({"AUROC": [("t", pd.DataFrame({"Label": [bad]}))]})


def test_gene_symbols_are_not_mistaken_for_internal_names():
    af2.check_text({"Genes": [("t", pd.DataFrame({"Gene": ["MVP", "D3", "E2F1"], "Strategy": ["target-only"] * 3}))]})


def test_workbook_round_trip(tmp_path):
    t = pd.DataFrame({"Cohort": ["GSE1", "GSE2"], "Samples per class": ["5", "pool"], "Mean": [0.123456789, 1234.5], "SE": [np.nan, 0.1], "Fixed": [True, False]})
    sheets = {"Read me": [("Contents", pd.DataFrame({"Sheet": ["AUROC"]}))], "AUROC": [("First", t), ("Second", t)]}
    p = af2.write_workbook(tmp_path / "a.xlsx", sheets)
    af2.verify_workbook(p, sheets)
    ws = load_workbook(p)["AUROC"]
    assert ws["B4"].value == "full pool" and ws["B3"].value == 5 and ws["D3"].value is None
    cells = [c for row in ws.iter_rows() for c in row]
    assert all(c.fill.fill_type is None for c in cells) and not any("," in c.number_format for c in cells)
    changed = {**sheets, "AUROC": [("First", t.assign(Mean=[0.2, 1.0])), ("Second", t)]}
    with pytest.raises(SystemExit):
        af2.verify_workbook(p, changed)


# ------------------------------------------------------------------------------------------------- nhật ký
def _row(**kw):
    return {"dong": "3", "script_uploaded_utc": "2026-11-09 01:56:52", "results_opened_utc": "2026-11-09 01:57:53", **kw}


def test_log_rejects_unexplained_order_violation():
    late = _row(results_opened_utc="2026-11-09 01:56:50")
    log.check_order([_row()], {})
    with pytest.raises(SystemExit, match="3"):
        log.check_order([late], {})
    log.check_order([late], {"3": "lý do"})


def test_log_rejects_a_reason_for_a_row_in_order():
    with pytest.raises(SystemExit, match="3"):
        log.check_order([_row()], {"3": "lý do"})


def test_first_push_takes_earliest_descendant():
    rows = [("r", "2026-11-09T07:47:30Z", "push", "refs/heads/b", "ccc"), ("r", "2026-11-09T01:56:52Z", "push", "refs/heads/b", "bbb"),
            ("r", "2026-11-08T16:36:03Z", "push", "refs/heads/b", "aaa"), ("r", "2026-11-08T17:00:00Z", "branch_deletion", "refs/heads/b", "0" * 40)]
    order = "aaa bbb ccc".split()
    hit = log.first_push("bbb", rows, lambda x, after: after in order and order.index(x) <= order.index(after))
    assert hit[1] == "2026-11-09T01:56:52Z" and hit[4] == "bbb"
    assert log.first_push("zzz", rows, lambda x, after: False) is None


def test_log_has_the_rows_of_the_template():
    assert [r["dong"] for r in log.ROWS] == [*"123456789", "E1", "E2", "E3", "E7", "E8"]
    assert log.COLUMNS == ["dong", "buoc_trong_bang_s4", "script", "commit", "script_uploaded_utc", "nguon_uploaded", "results_opened_utc",
                           "nguon_opened", "ghi_chu"]
    assert "2026-11-11" in next(r["note"] for r in log.ROWS if r["dong"] == "7")
