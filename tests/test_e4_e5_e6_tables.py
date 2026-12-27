"""scripts/make_e4_tables.py, make_e5_tables.py, make_e6_tables.py (phiếu 25/12/2026) trên dữ liệu giả."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
from rq2_fake_zip import COHORTS, cohort_data, genes_for, patch_run, write_rq2_zip  # noqa: E402
from test_rq2_tables import synthetic  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


e4, e5, e6 = _load("make_e4_tables"), _load("make_e5_tables"), _load("make_e6_tables")


def _pool_level(cohort, seed=1):
    return synthetic(cohort=cohort, n_splits=5, n_subsets=4, n_ts=("pool",), ks=(2, 3, 5), seed=seed, arms=())


# ------------------------------------------------------------------------------------------------- E4
def test_full_pool_has_one_value_per_split():
    per, sc = _pool_level("gse30219")
    c = e4.differences({"gse30219": (per, sc)}, [("vs_target_only", "mvp", "target_only")], n_boot=50)["cells"].iloc[0]
    a = per[per.gamma_rule == "m5_pos"].set_index(["split", "subset", "k"]).auroc
    b = per[(per.gamma_rule == "fixed") & (per.gamma == 0) & (per.prefilter_space == "target")].set_index(["split", "subset", "k"]).auroc
    v = (a - b).groupby("split").mean()
    assert c.n_runs == 5 and c.delta == pytest.approx(v.mean())
    assert c.se_splits == pytest.approx(v.std(ddof=1) / np.sqrt(5))
    assert c.ci95_splits_high - c.delta == pytest.approx(2.7764451 * c.se_splits, rel=1e-6)      # t, 4 bậc tự do


def test_duplicated_subsets_do_not_shrink_the_standard_error():
    per, sc = _pool_level("gse30219")
    one_p, one_s = per[per.subset == 0], sc[sc.subset == 0]
    four = (pd.concat([one_p.assign(subset=i) for i in range(4)]), pd.concat([one_s.assign(subset=i) for i in range(4)]))
    spec = [("vs_target_only", "mvp", "target_only")]
    x, y = (e4.differences({"gse30219": d}, spec, n_boot=200)["cells"].iloc[0] for d in ((one_p, one_s), four))
    assert (x.delta, x.se, x.se_splits) == pytest.approx((y.delta, y.se, y.se_splits))


def test_metrics_report_five_splits():
    per, _ = _pool_level("gse30219")
    t = e4.metrics({"gse30219": per}, {"source_weighted": "mvp"})
    r = t[(t.k == "2 3 5") & (t.metric == "auroc")].iloc[0]
    v = per[per.gamma_rule == "m5_pos"].groupby("split").auroc.mean()
    assert r.n_splits == 5 and r["mean"] == pytest.approx(v.mean()) and r.sd == pytest.approx(v.std(ddof=1))


# ------------------------------------------------------------------------------------------------- E5
def test_gene_frequency_sums_to_k():
    per, sc = synthetic(cohort="gse37745", n_ts=("5",), ks=(5, 10), arms=("d3",))
    genes = genes_for(per)
    pi = pd.Series({f"G{j}": j / 40 for j in range(39)})
    t = e5.gene_frequency(per, genes, pi, "gse37745", ("5",), (5, 10))
    assert set(t.arm) == {"source_weighted", "target_only", "select_on_source", "pooled"}
    assert (t.groupby(["arm", "k"]).frequency.sum() - t.groupby(["arm", "k"]).k.first()).abs().max() < 1e-12
    r = t[(t.arm == "select_on_source") & (t.k == 5) & (t.gene == "G3")].iloc[0]
    assert r.frequency == 1 and r.n_runs == 4 and r.pi_source == pytest.approx(3 / 40)


def test_summary_counts_pi_and_panels():
    freq = pd.DataFrame([{"cohort": "c", "n_t": "5", "k": 5, "arm": a, "gene": g, "n_selected": n, "n_runs": 10, "frequency": n / 10, "pi_source": p}
                         for a, g, n, p in (("source_weighted", "HNF1B", 10, 0.9), ("source_weighted", "X", 5, 0.0), ("target_only", "X", 2, 0.0))])
    s = e5.panel_summary(freq).set_index("quantity").value
    assert s["distinct genes, source_weighted"] == 2 and s["distinct genes, target_only"] == 1
    assert s["share of panels with HNF1B, source_weighted"] == 1.0
    assert s["genes per panel with pi >= 0.5, source_weighted"] == 1.0
    assert s["share of selected genes with pi = 0, source_weighted"] == pytest.approx(5 / 15)


# ------------------------------------------------------------------------------------------------- E6
def test_exact_k_and_times():
    base = {"cohort": "c", "n_t": "5", "k": 2, "method": "mvp", "prefilter_space": "source"}
    per = pd.DataFrame([{**base, "gamma_rule": "m5_pos", "gamma": 1.0, "exact_k": i > 0, "n_filled": 0, "select_time_s": 10.0 + i} for i in range(4)]
                       + [{**base, "gamma_rule": "fixed", "gamma": 1.0, "exact_k": True, "n_filled": 0, "select_time_s": 0.5},
                          {**base, "gamma_rule": "fixed", "gamma": 0.0, "exact_k": True, "n_filled": 0, "select_time_s": 99.0}])
    r = e6.summary({"c": per}).set_index(["cohort", "n_t"]).loc[("all", "5")]
    assert (r.n_rows, r.n_exact_k, r.n_filled_rows) == (4, 3, 0)
    assert r.median_time_with_gamma_choice_s == 11.5 and r.median_time_fixed_gamma_s == 0.5


# ------------------------------------------------------------------------------------------------- trọn luồng
def test_mains_write_tables(tmp_path, monkeypatch):
    main = cohort_data(ks=(2, 3, 4, 5, 10))
    for i, c in enumerate(COHORTS):
        per, sc = synthetic(cohort=c, n_splits=5, n_subsets=4, n_ts=("pool",), ks=(2, 3, 4, 5, 10), seed=90 + i, arms=())
        main[c] = (pd.concat([main[c][0], per], ignore_index=True).assign(exact_k=True, n_filled=0, select_time_s=1.0),
                   pd.concat([main[c][1], sc], ignore_index=True))
    rq2 = write_rq2_zip(tmp_path / "rq2.zip", main)
    import zipfile

    from rq2_fake_zip import N_GENES, PREFIX, _csv
    with zipfile.ZipFile(rq2, "a") as zf:
        for c in COHORTS:
            zf.writestr(f"{PREFIX}RQ2_mvp/{c}/rq2_source_pi.csv", _csv(pd.DataFrame({"gene": [f"G{j}" for j in range(N_GENES)], "pi": 0.5})))
    for mod, files in ((e4, {"e4_differences_cells.csv", "e4_differences_pooled.csv", "e4_metrics.csv", "e4_subset_agreement.csv"}),
                       (e5, {"e5_gene_frequency.csv", "e5_summary.csv"}), (e6, {"e6_exact_k_and_time.csv", "e6_request_check.csv"})):
        patch_run(monkeypatch, mod, tmp_path / "out")
        extra = ["--n-boot", "10"] if mod is e4 else []
        assert mod.main(["--rq2", str(rq2), *extra]) == 0
        got = {p.name for p in (tmp_path / "out" / mod.OUT).iterdir()}
        assert got == files | {"config.json"}
