"""scripts/make_stability_published_tables.py (phiếu 26/12/2026, việc E7) trên dữ liệu giả; gồm cổng G3."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def _load():
    spec = importlib.util.spec_from_file_location("make_stability_published_under_test", REPO / "scripts" / "make_stability_published_tables.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


m = _load()


def fake(n_ts=("5", "10"), d=200, seed=0):
    """Phương pháp: luôn một panel. Ba nhánh còn lại: panel ngẫu nhiên."""
    rng = np.random.default_rng(seed)
    per, genes = [], []
    arms = {"mvp": ("mvp", 1.0, "m5_pos", "source"), "target_only": ("mvp", 0.0, "fixed", "target"),
            "ptlasso": ("ptlasso", np.nan, "none", "source"), "transglm": ("transglm", np.nan, "none", "source")}
    for n_t in n_ts:
        for split in range(5):
            for subset in range(4):
                for k in m.K_AVG:
                    for arm, (method, gamma, rule, space) in arms.items():
                        key = {"split": split, "subset": subset, "n_t": n_t, "k": k, "method": method, "gamma": gamma, "prefilter_space": space}
                        per.append({**key, "gamma_rule": rule})
                        panel = range(k) if arm == "mvp" else rng.choice(d, k, replace=False)
                        genes += [{**key, "gene": f"G{j}"} for j in panel]
    return pd.DataFrame(per), pd.DataFrame(genes)


def test_g3_identical_panels_give_one():
    assert m.m4._phi([["A", "B"]] * 20, 16479)["stability"] == pytest.approx(1.0)


def test_g3_random_panels_give_zero():
    rng = np.random.default_rng(1)
    phi = [m.m4._phi([[f"G{j}" for j in rng.choice(16479, 5, replace=False)] for _ in range(20)], 16479)["stability"] for _ in range(100)]
    assert abs(np.mean(phi)) < 0.01


def test_cells_average_phi_and_se_over_k():
    per, genes = fake()
    t = m.cells({"gse30219": per}, {"gse30219": genes}, {"gse30219": 200}, n_boot=50)
    r = t[t.n_t == "5"].iloc[0]
    st = [[m.m4._phi(m.m4._panels(per, genes, "5", k, a), 200) for k in m.K_AVG] for a in ("mvp", "ptlasso")]
    assert r.phi_mvp == pytest.approx(1.0) and r.phi_ptlasso == pytest.approx(np.mean([x["stability"] for x in st[1]]))
    assert r.delta_vs_ptlasso == pytest.approx(r.phi_mvp - r.phi_ptlasso)
    assert r.se_vs_ptlasso == pytest.approx(np.mean([np.hypot(a["se"], b["se"]) for a, b in zip(*st)]))
    assert r.boot_low_vs_ptlasso <= r.boot_high_vs_ptlasso and r.n_runs == 20


def test_g2_stops_when_a_panel_is_missing():
    per, genes = fake()
    drop = (per.method == "ptlasso") & (per.split == 4) & (per.subset == 3) & (per.k == 2) & (per.n_t == "5")
    with pytest.raises(SystemExit):
        m.cells({"gse30219": per[~drop]}, {"gse30219": genes}, {"gse30219": 200}, n_boot=5)


def test_g1_stops_on_any_difference():
    per, genes = fake()
    t = m.cells({"gse30219": per}, {"gse30219": genes}, {"gse30219": 200}, n_boot=5)
    ref = t[["cohort", "n_t", "phi_mvp", "phi_target_only"]].copy()
    assert m.gate_g1(t, ref) == 2
    ref.loc[0, "phi_target_only"] += 1e-9
    with pytest.raises(SystemExit):
        m.gate_g1(t, ref)
    with pytest.raises(SystemExit):
        m.gate_g1(t, ref.iloc[1:])


def test_pooled_covers_gpl570_and_all_cohorts():
    data = {c: fake(n_ts=("5", "40"), seed=i) for i, c in enumerate(("gse10245", "gse30219", "gse37745", "gse42127"))}
    t = m.cells({c: v[0] for c, v in data.items()}, {c: v[1] for c, v in data.items()}, {c: 200 for c in data}, n_boot=5)
    t.loc[:, "se_vs_ptlasso"] = [0.01 * (i + 1) for i in range(len(t))]
    p = m.pooled(t)
    assert set(p.n_t) == {"5"} and set(p.pool_set) == {"gpl570", "all4"}
    r = p[(p.comparison == "vs_ptlasso") & (p.pool_set == "gpl570")].iloc[0]
    want = t[(t.n_t == "5") & (t.cohort != "gse42127")].delta_vs_ptlasso.mean()
    assert r.delta_eq == pytest.approx(want) and r.n_cohorts == 3
