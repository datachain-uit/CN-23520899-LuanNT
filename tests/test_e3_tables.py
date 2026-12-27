"""scripts/make_e3_tables.py (phiếu 25/12/2026, việc E3) trên dữ liệu giả. Viết trước khi script mở gói thật."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
from rq2_fake_zip import COHORTS, cohort_data, patch_run, shuffled_data, write_rq4_zip  # noqa: E402
from test_qd182_tables import PERM, d3_random, write_d3_zip  # noqa: E402


def _load():
    spec = importlib.util.spec_from_file_location("make_e3_tables_under_test", REPO / "scripts" / "make_e3_tables.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


m = _load()


def _mean_diff(per, d3, method, n_t):
    keys = ["split", "subset", "k"]
    a = per[(per.gamma_rule == "m5_pos") & (per.n_t == n_t) & per.k.isin([2, 3, 5])].set_index(keys).auroc
    b = d3[(d3.method == method) & (d3.n_t == n_t) & d3.k.isin([2, 3, 5])].set_index(keys).auroc
    return (a - b).mean()


@pytest.fixture(scope="module")
def fake():
    main = cohort_data()
    return main, shuffled_data(main), d3_random(main)


def test_delta_is_permuted_method_minus_permuted_simple_transfer(fake):
    _, shuf, d3 = fake
    cells = m.tables(shuf, d3, n_boot=20)["cells"].set_index(["cohort", "comparison", "n_t"])
    assert len(cells) == 22                                       # 11 ô (cohort, n_T) × 2 đối chứng
    for comp, method in (("vs_select_on_source", "select_on_source"), ("vs_pooled", "pooled")):
        got = cells.loc[("gse37745", comp, "10")].delta
        assert got == pytest.approx(_mean_diff(shuf["gse37745"][0], d3["gse37745"][0], method, "10"), abs=1e-12)


def test_pooled_uses_gpl570_and_two_weightings(fake):
    _, shuf, d3 = fake
    t = m.tables(shuf, d3, n_boot=20)
    p = t["pooled"]
    r = p[(p.comparison == "vs_pooled") & (p.n_t == "5") & (p.pool_set == "gpl570")].iloc[0]
    c = t["cells"]
    c = c[(c.comparison == "vs_pooled") & (c.n_t == "5") & (c.cohort != "gse42127")]
    w = 1 / c.se**2
    assert r.cohorts == "gse10245 gse30219 gse37745"
    assert r.delta_eq == pytest.approx(c.delta.mean())
    assert r.delta_ivw == pytest.approx((w * c.delta).sum() / w.sum())
    assert r.ci95_eq_low < r.delta_eq < r.ci95_eq_high


def test_request_check_flags_only_values_that_round_differently():
    cells = pd.DataFrame([{"cohort": c, "comparison": comp, "n_t": n, "delta": v} for (c, comp, n), v in m.REQUEST_MEANS.items()])
    assert len(cells) == 22
    assert m.check_request(cells)["agrees"].all()
    cells.loc[0, "delta"] += 0.002
    assert m.check_request(cells)["agrees"].sum() == 21


def test_missing_cells_stop_the_run(fake):
    _, shuf, d3 = fake
    per, sc = d3["gse30219"]
    broken = {**d3, "gse30219": (per[per.n_t != "20"], sc)}
    with pytest.raises(SystemExit):
        m.tables(shuf, broken, n_boot=5)


def test_main_writes_tables_and_opening_time(fake, tmp_path, monkeypatch):
    main, shuf, d3 = fake
    rq4 = write_rq4_zip(tmp_path / "rq4.zip", main, shuffled=shuf)
    d3z = write_d3_zip(tmp_path / "d3.zip", d3)
    patch_run(monkeypatch, m, tmp_path / "out")
    assert m.main(["--rq4", str(rq4), "--d3", str(d3z), "--n-boot", "10"]) == 0
    out = tmp_path / "out" / "E3_tables"
    assert {p.name for p in out.iterdir()} == {"e3_cells.csv", "e3_pooled.csv", "e3_request_check.csv", "config.json"}
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert cfg["results_opened_at_utc"] and set(cfg["permutation_check"]) == set(COHORTS)


def test_main_stops_before_reading_when_permutations_differ(fake, tmp_path, monkeypatch):
    main, shuf, d3 = fake
    rq4 = write_rq4_zip(tmp_path / "rq4.zip", main, shuffled=shuf)
    d3z = write_d3_zip(tmp_path / "d3.zip", d3, cfg={**PERM, "shuffle_seed": 8})
    patch_run(monkeypatch, m, tmp_path / "out")
    with pytest.raises(SystemExit):
        m.main(["--rq4", str(rq4), "--d3", str(d3z), "--n-boot", "10"])
    assert not (tmp_path / "out" / "E3_tables").exists()
