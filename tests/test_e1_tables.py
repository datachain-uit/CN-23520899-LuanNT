"""scripts/make_e1_tables.py (phiếu 25/12/2026, việc E1) trên dữ liệu giả. Viết trước khi script mở gói thật."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef, roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
from test_rq2_tables import synthetic  # noqa: E402


def _load():
    spec = importlib.util.spec_from_file_location("make_e1_tables_under_test", REPO / "scripts" / "make_e1_tables.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


m = _load()


def _panels(rows):
    """rows: [(split, arm, genes)] ở n_T = 5, k = 2, subset 0."""
    per, genes = [], []
    for split, arm, panel in rows:
        method, rule, gamma = ("mvp", "m5_pos", 1.0) if arm == "mvp" else (arm, "none", np.nan)
        key = {"split": split, "subset": 0, "n_t": "5", "k": 2, "method": method, "gamma": gamma, "prefilter_space": "source"}
        per.append({**key, "gamma_rule": rule})
        genes += [{**key, "gene": g} for g in panel]
    return pd.DataFrame(per), pd.DataFrame(genes)


# ------------------------------------------------------------------------------------------------- AUROC đơn gen
def test_single_gene_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    X, y = np.round(rng.normal(size=(30, 4)), 1), np.array([1] * 12 + [0] * 18)
    assert m.single_gene_auroc(X, y) == pytest.approx([roc_auc_score(y, X[:, j]) for j in range(4)])


def test_oriented_auroc_uses_direction_of_the_source():
    t = m.gene_info(pd.Series({"UP": 0.9, "DOWN": 0.3}), pd.Series({"UP": 0.8, "DOWN": 0.1}), pd.Series({"UP": 1.0}))
    assert t.loc["UP", "auroc_target_oriented"] == pytest.approx(0.9)
    assert t.loc["DOWN", "auroc_target_oriented"] == pytest.approx(0.7)     # ở nguồn gen giảm trong LUSC
    assert np.isnan(t.loc["DOWN", "pi_source"])


# ------------------------------------------------------------------------------------------------- (a) gen thay thế
def test_replacements_count_genes_in_and_out():
    per, genes = _panels([(0, "mvp", ["A", "C"]), (0, "select_on_source", ["A", "B"]), (1, "mvp", ["A", "B"]), (1, "select_on_source", ["A", "B"])])
    info = m.gene_info(pd.Series({"A": 0.9, "B": 0.8, "C": 0.6}), pd.Series({"A": 0.9, "B": 0.9, "C": 0.9}), pd.Series({"A": 1.0, "B": 0.7, "C": 0.2}))
    g, s = m.replacements(per, genes, info, "gse42127", ["5"], [2])
    g = g.set_index(["direction", "gene"])
    assert set(g.index) == {("brought_in", "C"), ("left_out", "B")}
    assert g.loc[("brought_in", "C"), "n_runs"] == 1 and g.loc[("brought_in", "C"), "share_of_runs"] == 0.5
    r = s.iloc[0]
    assert r.n_runs == 2 and r.mean_genes_replaced == 0.5
    assert r.pi_brought_in == pytest.approx(0.2) and r.pi_left_out == pytest.approx(0.7)
    assert r.auroc_brought_in == pytest.approx(0.6) and r.auroc_left_out == pytest.approx(0.8)


# ------------------------------------------------------------------------------------------------- (b) gen có π cao
def test_high_pi_lists_union_of_genes_in_every_cohort():
    info = {"c1": m.gene_info(pd.Series({"A": 0.9, "B": 0.8}), pd.Series({"A": 0.9, "B": 0.9}), pd.Series({"A": 0.9, "B": 0.1})),
            "c2": m.gene_info(pd.Series({"B": 0.7}), pd.Series({"A": 0.9, "B": 0.9}), pd.Series({"B": 0.6}))}
    t = m.high_pi(info).set_index(["cohort", "gene"])
    assert set(t.index) == {(c, g) for c in ("c1", "c2") for g in ("A", "B")}
    assert not t.loc[("c2", "A"), "on_platform"] and t.loc[("c1", "A"), "high_pi_here"] and not t.loc[("c1", "B"), "high_pi_here"]


# ------------------------------------------------------------------------------------------------- (c) tỉ lệ sai theo lớp
def test_confusion_candidates_always_contain_the_truth():
    rng = np.random.default_rng(3)
    y = np.array([1] * 14 + [0] * 42)
    for _ in range(200):
        s = np.clip(rng.normal(0.35 + 0.3 * y, 0.25), 0, 1)
        pred = (s >= 0.5).astype(int)
        got = m.confusion_candidates(balanced_accuracy_score(y, pred), matthews_corrcoef(y, pred), roc_auc_score(y, s), 42, 14)
        assert (int((pred[y == 0] == 1).sum()), int((pred[y == 1] == 0).sum())) in got


def test_auroc_removes_impossible_confusions():
    # LUAD 42, LUSC 14: (LUSC đúng 14, LUAD đúng 18) và (9, 33) có cùng bacc và MCC; AUROC 0,99 chỉ khớp với cặp đầu
    b = (14 / 14 + 18 / 42) / 2
    y = np.r_[np.ones(14), np.zeros(42)]
    pred = np.r_[np.ones(14), np.ones(24), np.zeros(18)]
    mcc = matthews_corrcoef(y, pred)
    assert set(m.confusion_candidates(b, mcc, 0.72, 42, 14)) == {(24, 0), (9, 5)}
    assert m.confusion_candidates(b, mcc, 0.99, 42, 14) == [(24, 0)]


def test_error_rates_by_class_report_bounds_and_threshold():
    y = np.r_[np.ones(6), np.zeros(5)]
    pred = np.r_[np.ones(5), 0, 1, np.zeros(4)]
    base = {"split": 0, "n_t": "5", "method": "select_on_source", "gamma": np.nan, "gamma_rule": "none", "prefilter_space": "source",
            "bacc": balanced_accuracy_score(y, pred), "mcc": matthews_corrcoef(y, pred), "auroc": 0.8, "threshold": 0.5}
    per = pd.DataFrame([{**base, "subset": s, "k": k} for s in (0, 1) for k in (2, 3, 5)])
    t = m.class_errors(per, {0: (5, 6)}, "gse42127", ["5"], [2, 3, 5], arms={"select_on_source": "select_on_source"})
    r = t[t.k == "2 3 5"].iloc[0]
    assert r.n_runs == 6 and r.threshold == "0.5" and r.n_ambiguous == 0
    assert r.err_luad_low == r.err_luad_high == pytest.approx(0.2) and r.err_lusc_low == pytest.approx(1 / 6)


def test_errors_at_half_come_from_scores():
    per, sc = synthetic(cohort="gse37745", n_ts=("5",), ks=(2,), arms=("d3",), chosen={(0, 0, "5", 2): 2.0})
    t = m.class_errors_at_half(per, sc, "gse37745", ["5"], [2], arms={"source_weighted": "mvp"})
    want = []
    for (split, subset), g in per[per.gamma_rule == "m5_pos"].groupby(["split", "subset"]):
        gam = g.gamma.item()
        s = sc[(sc.method == "mvp") & (sc.gamma == gam) & (sc.prefilter_space == "source") & (sc.split == split) & (sc.subset == subset)]
        want.append((s[s.y_true == 0].score >= 0.5).mean())
    r = t[t.k == "2"].iloc[0]
    assert r.n_runs == 4 and r.err_luad == pytest.approx(np.mean(want))


# ------------------------------------------------------------------------------------------------- dữ liệu đầu vào
def test_expression_hash_must_match_locked_config(tmp_path):
    d = tmp_path / "gse42127"
    d.mkdir()
    for f in ("expression.h5", "metadata.csv"):
        (d / f).write_bytes(f.encode())
    good = {f"/kaggle/x/gse42127/{f}": m.sha256(d / f) for f in ("expression.h5", "metadata.csv")}
    m.check_hashes(d, good)
    with pytest.raises(SystemExit):
        m.check_hashes(d, {**good, "/kaggle/x/gse42127/expression.h5": "0" * 64})
    with pytest.raises(SystemExit):
        m.check_hashes(d, {})


def _fake_inputs(tmp_path):
    import json
    import zipfile

    from rq2_fake_zip import COHORTS, N_GENES, PREFIX, _csv, cohort_data, genes_for, write_rq2_zip

    rng = np.random.default_rng(5)
    names = [f"G{j}" for j in range(N_GENES)]
    data = tmp_path / "experiment-data-v3"
    locked = {}
    for rel in [f"experiment-data-geo-target/{c}" for c in COHORTS] + ["experiment-data-perm/tcga_luad_lusc_primary_tumor"]:
        d = data / rel
        d.mkdir(parents=True)
        ids = [f"s{i}" for i in range(20)]
        pd.DataFrame(rng.normal(size=(20, N_GENES)), index=ids, columns=names).to_hdf(d / "expression.h5", key="expression")
        pd.DataFrame({"sample_id": ids, "patient_id": ids, "label": [0, 1] * 10}).to_csv(d / "metadata.csv", index=False)
        locked.update({f"/kaggle/{rel}/{f}": m.sha256(d / f) for f in m.DATA_FILES})
    main = cohort_data(ks=(2, 3, 4, 5, 10))
    w6 = tmp_path / "w6.zip"
    with zipfile.ZipFile(w6, "w") as zf:
        for c, (per, sc) in main.items():
            base = f"{PREFIX}RQ2_mvp_20/{c}/"
            zf.writestr(base + "rq2_mvp_per_run.csv", _csv(per.assign(threshold=0.5)))
            zf.writestr(base + "rq2_mvp_selected_genes.csv", _csv(genes_for(per)))
            zf.writestr(base + "rq2_source_pi.csv", _csv(pd.DataFrame({"gene": names, "pi": rng.uniform(size=N_GENES), "C_q": 0.1})))
            zf.writestr(base + "config.json", json.dumps({"provenance": {"data_sha256": locked}}))
            sp = sc.drop_duplicates(["split", "sample_id"])[["split", "sample_id", "y_true"]].rename(columns={"y_true": "label"})
            zf.writestr(f"{PREFIX}W6_splits_20/{c}/fewshot_splits.csv", _csv(sp.assign(n_t="5", subset=0, role="test")))
    return w6, write_rq2_zip(tmp_path / "rq2.zip", main), data


def test_main_writes_all_tables(tmp_path, monkeypatch):
    from rq2_fake_zip import patch_run

    w6, rq2, data = _fake_inputs(tmp_path)
    patch_run(monkeypatch, m, tmp_path / "out")
    assert m.main(["--w6", str(w6), "--rq2", str(rq2), "--data", str(data)]) == 0
    out = tmp_path / "out" / "E1_tables"
    assert {p.name for p in out.iterdir()} == {"e1a_replacements_genes.csv", "e1a_replacements_summary.csv", "e1b_high_pi_genes.csv",
                                               "e1c_class_errors.csv", "e1c_class_errors_at_half.csv", "config.json"}
    for name in ("e1a_replacements_summary", "e1c_class_errors", "e1c_class_errors_at_half"):
        assert set(pd.read_csv(out / f"{name}.csv").cohort) == {"gse42127", "gse37745"}
