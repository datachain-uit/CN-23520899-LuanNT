"""scripts/make_w6_tables.py (W6, Review 20/11 Bảng 7, QĐ234) trên dữ liệu tổng hợp: nhãn, Holm, trung bình qua k, gộp, quy tắc đọc
R1, R2 và hai cổng (G1, G2 không đạt thì thoát mã 1, không ghi bảng). Viết và commit trước khi mở đầu ra W6 (thứ tự mù)."""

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
from rq2_fake_zip import patch_run  # noqa: E402
from survey_v2.stats import holm  # noqa: E402


def _load():
    spec = importlib.util.spec_from_file_location("make_w6_tables_under_test", REPO / "scripts" / "make_w6_tables.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


m = _load()
COHORTS = ("gse10245", "gse30219", "gse37745", "gse42127")
N_TS = {"gse10245": ("5", "10")}
METRIC_COLS = ("bacc", "mcc", "logloss", "brier")


def n_ts(cohort):
    return N_TS.get(cohort, ("5", "10", "20"))


# ------------------------------------------------------------------------------------------------- dữ liệu tổng hợp
def synthetic_per_run(cohort: str, seed: int, effects: dict, n_splits: int = 20) -> pd.DataFrame:
    """Mọi nhánh của W6 trên n_splits lần chia × 4 tập con × k ∈ {2, 3, 4, 5, 10}. effects: {nhánh: dịch AUROC so với target-only}."""
    rng = np.random.default_rng(seed)
    rows = []
    for n_t in n_ts(cohort):
        for split in range(n_splits):
            split_shift = rng.normal(0, 0.02)
            for subset in range(4):
                for k in (2, 3, 4, 5, 10):
                    base = 0.85 + split_shift + rng.normal(0, 0.01)

                    def row(method, rule, gamma, space, auroc):
                        return {"cohort": cohort, "split": split, "seed": 42 + split, "subset": subset, "n_t": n_t, "k": k, "method": method,
                                "gamma": gamma, "gamma_rule": rule, "prefilter_space": space, "auroc": float(auroc),
                                **{c: float(rng.random()) for c in METRIC_COLS}}

                    to = base
                    mvp = base + effects.get("mvp", 0.0) + rng.normal(0, 0.003)
                    rows.append(row("mvp", "fixed", 0.0, "target", to))
                    for g in (0.0, 0.5, 2.0):
                        rows.append(row("mvp", "fixed", g, "source", base + rng.normal(0, 0.01)))
                    rows.append(row("mvp", "fixed", 1.0, "source", mvp))
                    rows.append(row("mvp", "m5_pos", 1.0, "source", mvp))
                    rows.append(row("mvp", "m5_cv", 1.0, "source", mvp))
                    for arm in ("select_on_source", "pooled"):
                        rows.append(row(arm, "none", np.nan, "source", base + effects.get(arm, 0.0) + rng.normal(0, 0.003)))
    return pd.DataFrame(rows)


def genes_of(per: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in per[(per.gamma_rule == "fixed") | per.method.isin(["select_on_source", "pooled"])].itertuples():
        rows += [{"cohort": r.cohort, "split": r.split, "subset": r.subset, "n_t": r.n_t, "k": r.k, "method": r.method, "gamma": r.gamma,
                  "prefilter_space": r.prefilter_space, "rank": i + 1, "gene": f"G{(r.split + i) % 50}"} for i in range(r.k)]
    return pd.DataFrame(rows)


def report_ok(cohorts=COHORTS) -> pd.DataFrame:
    return pd.DataFrame([{"cohort": c, "arm": a, "reference": "x", "split": 0, "subset": 0, "n_t": "5", "k": 2, "max_abs_diff": 0.0,
                          "worst_metric": "", "status": "ok", "note": ""} for c in cohorts for a in m.G2_ARMS])


def write_inputs(tmp: Path, monkeypatch, effects: dict, ref_edit=None, w6_cfg_edit=None, report=None, w6_pi=b"gene,pi\nG1,0.5\n"):
    """Thư mục W6 (RQ2_mvp_20) và tham chiếu (RQ2_mvp): tham chiếu = dòng lần chia 0–4 của W6, thêm ihc và n_T = 40 (phải bị bỏ qua)."""
    w6_root, ref_root = tmp / "w6" / m.W6_DIR, tmp / "ref" / m.REF_DIR
    ref_pi = b"gene,pi\nG1,0.5\n"
    monkeypatch.setattr(m, "PI_SHA256", {c: m.sha256_bytes(ref_pi) for c in COHORTS})
    monkeypatch.setattr(m, "SPLITS_SHA256", {c: f"splits-{c}" for c in COHORTS})
    for i, c in enumerate(COHORTS):
        per = synthetic_per_run(c, 100 + i, effects)
        genes = genes_of(per)
        d = w6_root / c
        d.mkdir(parents=True)
        per.to_csv(d / "rq2_mvp_per_run.csv", index=False)
        genes.to_csv(d / "rq2_mvp_selected_genes.csv", index=False)
        (d / "rq2_source_pi.csv").write_bytes(w6_pi)
        cfg = {"fewshot_splits_sha256": f"splits-{c}", "traceable": True, "commit_hash": "w6c0mm1t"}
        if w6_cfg_edit:
            cfg = w6_cfg_edit(c, cfg)
        (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        ref_per = per[per.split < 5].copy()
        extra = ref_per[(ref_per.method == "pooled")].copy()
        ihc = extra.assign(method="ihc_4", auroc=0.5)
        n40 = extra.assign(n_t="40")
        ref_per = pd.concat([ref_per, ihc, n40], ignore_index=True)
        ref_genes = pd.concat([genes[genes.split < 5], genes_of(ihc), genes_of(n40)], ignore_index=True)
        if ref_edit:
            ref_per, ref_genes = ref_edit(c, ref_per, ref_genes)
        r = ref_root / c
        r.mkdir(parents=True)
        ref_per.to_csv(r / "rq2_mvp_per_run.csv", index=False)
        ref_genes.to_csv(r / "rq2_mvp_selected_genes.csv", index=False)
        (r / "rq2_source_pi.csv").write_bytes(ref_pi)
    (report if report is not None else report_ok()).to_csv(w6_root / "rq2_equality_report.csv", index=False)
    return w6_root, ref_root


def run_main(tmp, monkeypatch, w6_root, ref_root, n_boot=50):
    patch_run(monkeypatch, m, tmp / "out")
    return m.main(["--input", str(w6_root), "--reference", str(ref_root), "--n-boot", str(n_boot)])


EFFECTS_UP = {"mvp": 0.05, "select_on_source": 0.0, "pooled": 0.0}


# ------------------------------------------------------------------------------------------------- nhãn, kiểm định
@pytest.mark.parametrize("p, mean, lo, hi, label", [
    (0.01, 0.02, 0.012, 0.03, "MVP higher"),
    (0.01, -0.02, -0.03, -0.012, "MVP lower"),
    (0.20, 0.001, -0.004, 0.006, "practically equivalent"),
    (0.20, 0.02, -0.002, 0.04, "inconclusive"),
    (0.01, 0.005, -0.004, 0.009, "practically equivalent"),   # p nhỏ nhưng |Δ| < biên: không phải higher
    (0.04, 0.011, -0.009, 0.009, "MVP higher"),               # higher ưu tiên trước equivalent
    (np.nan, 0.05, 0.02, 0.08, "inconclusive"),
])
def test_split_label_rules(p, mean, lo, hi, label):
    assert m.split_label(p, mean, lo, hi) == label


def test_wilcoxon_all_zero_is_one_and_exact_otherwise():
    assert m.wilcoxon_two_sided(np.zeros(20)) == 1.0
    d = np.arange(1, 21, dtype=float)
    assert m.wilcoxon_two_sided(d) == pytest.approx(2 / 2 ** 20)     # mọi Δ > 0, không hoà hạng: p chính xác = 2·(1/2)^20


def test_wilcoxon_matches_enumeration_when_ranks_tie():
    from itertools import product

    from scipy.stats import rankdata

    d = np.array([0.01, 0.01, -0.02, 0.03, 0.03, 0.03, -0.01, 0.05])
    r = rankdata(np.abs(d))
    w = r[d > 0].sum()
    null = np.array([sum(x for x, s in zip(r, signs) if s) for signs in product((0, 1), repeat=len(d))])
    want = min(1.0, 2 * min((null >= w).mean(), (null <= w).mean()))
    assert m.wilcoxon_two_sided(d) == pytest.approx(want, abs=1e-15)


def test_wilcoxon_ignores_floating_point_noise():
    d = np.array([0.01, 0.01, -0.02, 0.03, 0.03, 0.03, -0.01, 0.05, 0.0])
    noise = np.array([1, -2, 3, -1, 2, 0, -3, 1, 2]) * 1e-17
    assert m.wilcoxon_two_sided(d + noise) == m.wilcoxon_two_sided(d)


def test_split_values_average_subsets_and_k_2_3_5_only():
    rows = []
    for split in range(m.N_SPLITS):
        for subset in range(m.N_SUBSETS):
            for k in m.K_ALL:
                diff = 100.0 if k in (4, 10) else 0.01 * split + 0.001 * subset + 0.0001 * k
                rows.append({"split": split, "subset": subset, "n_t": "5", "k": k, "auroc_a": 0.9, "auroc_b": 0.9 - diff, "diff": diff})
    sv = m.split_values(pd.DataFrame(rows))
    expect = [0.01 * s + 0.001 * 1.5 + 0.0001 * (2 + 3 + 5) / 3 for s in range(m.N_SPLITS)]
    assert np.allclose(sv.sort_values("split").delta, expect)


def test_split_values_strict_needs_every_split_subset_and_k():
    rows = [{"split": s, "subset": u, "n_t": "5", "k": k, "auroc_a": 0.9, "auroc_b": 0.8, "diff": 0.1}
            for s in range(m.N_SPLITS) for u in range(m.N_SUBSETS) for k in m.K_AVG]
    m.split_values(pd.DataFrame(rows))
    with pytest.raises(ValueError):
        m.split_values(pd.DataFrame(rows[:-1]))
    with pytest.raises(ValueError):
        m.split_values(pd.DataFrame([r for r in rows if r["split"] != 7]))


def test_pool_equal_weights_ivw_and_zero_se():
    rng = np.random.default_rng(0)
    by = {"a": rng.normal(0.02, 0.01, 20), "b": rng.normal(0.00, 0.03, 20), "c": rng.normal(0.01, 0.02, 20)}
    out = m.pool(by, 500, 1)
    assert out["delta_eq"] == pytest.approx(np.mean([v.mean() for v in by.values()]))
    w = np.array([out[f"weight_{c}"] for c in "abc"])
    assert w.sum() == pytest.approx(1.0) and w[0] > w[1]            # cohort ít biến động nặng ký hơn
    assert out["ci95_eq_low"] < out["delta_eq"] < out["ci95_eq_high"] and 0 <= out["i2"] <= 1
    flat = m.pool({"a": np.full(20, 0.01), "b": rng.normal(0, 0.01, 20)}, 100, 1)
    assert np.isnan(flat["delta_ivw"]) and not np.isnan(flat["delta_eq"])


# ------------------------------------------------------------------------------------------------- main: đạt cổng
def test_main_writes_all_tables_and_r1_robust(tmp_path, monkeypatch):
    w6, ref = write_inputs(tmp_path, monkeypatch, EFFECTS_UP)
    assert run_main(tmp_path, monkeypatch, w6, ref) == 0
    out = tmp_path / "out" / m.OUT_DIR
    assert {p.stem for p in out.glob("*.csv")} == {"w6_gate_g1", "w6_split_values", "w6_cells", "w6_pooled", "w6_by_k", "w6_5_vs_20",
                                                   "w6_descriptive", "w6_decisions"}
    g1 = pd.read_csv(out / "w6_gate_g1.csv", encoding="utf-8-sig")
    assert (g1.status == "ok").all() and set(g1.check) == {"per_run_metrics", "panel_genes", "source_pi_sha256", "splits_sha256", "traceable"}
    cells = pd.read_csv(out / "w6_cells.csv", dtype={"n_t": str}, encoding="utf-8-sig")
    assert cells.groupby("comparison").size().to_dict() == {"C1": 11, "C2": 11, "C3": 11}
    assert (cells.n_splits == 20).all() and set(cells.label) <= set(m.LABELS)
    for _, g in cells.groupby("comparison"):                           # Holm trong từng so sánh qua 11 ô
        assert np.allclose(g.p_holm.to_numpy(), holm(g.p_wilcoxon.to_numpy()))
    assert (cells.loc[cells.comparison == "C1", "label"] == "MVP higher").all()
    dec = pd.read_csv(out / "w6_decisions.csv", encoding="utf-8-sig").set_index("rule")
    assert dec.loc["R1", "outcome"] == "robust"
    pooled = pd.read_csv(out / "w6_pooled.csv", dtype={"n_t": str}, encoding="utf-8-sig")
    gpl = pooled[pooled["pool"] == "gpl570"]
    assert len(gpl) == 9 and set(gpl[gpl.n_t == "20"].n_cohorts) == {2}   # GSE10245 không có n_T = 20
    g42 = pooled[pooled["pool"] == "gse42127"].merge(cells[cells.cohort == "gse42127"], on=["comparison", "n_t"])
    assert np.allclose(g42.delta_eq, g42.mean_delta) and np.allclose(g42.ci95_eq_low, g42.ci_low)   # báo riêng, đúng số của ô
    sv = pd.read_csv(out / "w6_split_values.csv", dtype={"n_t": str}, encoding="utf-8-sig")
    mean_sv = sv.groupby(["comparison", "cohort", "n_t"]).delta_s.mean().reset_index().merge(cells, on=["comparison", "cohort", "n_t"])
    assert np.allclose(mean_sv.delta_s, mean_sv.mean_delta)
    five = pd.read_csv(out / "w6_5_vs_20.csv", encoding="utf-8-sig")
    assert (five.n_splits_0_4 == 5).all() and (five.n_splits_0_19 == 20).all()
    by_k = pd.read_csv(out / "w6_by_k.csv", encoding="utf-8-sig")
    assert set(by_k.k) == set(m.K_ALL)
    desc = pd.read_csv(out / "w6_descriptive.csv", encoding="utf-8-sig")
    assert "p_wilcoxon" not in desc and "label" not in desc and "m5_cv_vs_mvp" in set(desc.comparison)   # R3: chỉ mô tả
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert cfg["g1"]["passed"] and cfg["results_opened_at_utc"].endswith("UTC") and cfg["k_avg"] == [2, 3, 5]
    assert cfg["splits_sha256_in_w6_config"]["gse30219"] == "splits-gse30219" and "Nadeau" in cfg["limitation"]


def test_r1_and_r2_not_robust_when_mvp_is_lower(tmp_path, monkeypatch):
    w6, ref = write_inputs(tmp_path, monkeypatch, {"mvp": -0.05, "select_on_source": 0.0, "pooled": 0.0})
    assert run_main(tmp_path, monkeypatch, w6, ref) == 0
    out = tmp_path / "out" / m.OUT_DIR
    cells = pd.read_csv(out / "w6_cells.csv", encoding="utf-8-sig")
    assert (cells.label == "MVP lower").all()
    dec = pd.read_csv(out / "w6_decisions.csv", encoding="utf-8-sig").set_index("rule")
    assert dec.loc["R1", "outcome"] == "not robust" and dec.loc["R2", "outcome"] == "not robust"


def test_r2_robust_when_mvp_equals_simple_transfer(tmp_path, monkeypatch):
    w6, ref = write_inputs(tmp_path, monkeypatch, {"mvp": 0.0, "select_on_source": 0.0, "pooled": 0.0})
    assert run_main(tmp_path, monkeypatch, w6, ref) == 0
    dec = pd.read_csv(tmp_path / "out" / m.OUT_DIR / "w6_decisions.csv", encoding="utf-8-sig").set_index("rule")
    assert dec.loc["R2", "outcome"] == "robust" and dec.loc["R1", "outcome"] == "not robust"


def test_descriptive_includes_r_baselines(tmp_path, monkeypatch):
    w6, ref = write_inputs(tmp_path, monkeypatch, EFFECTS_UP)
    r_root = tmp_path / "r" / m.R_DIR
    for i, c in enumerate(COHORTS):
        per = synthetic_per_run(c, 300 + i, {})
        to = per[(per.method == "mvp") & (per.gamma_rule == "fixed") & (per.gamma == 0) & (per.prefilter_space == "target") & per.n_t.isin(["5", "10"])]
        r = pd.concat([to.assign(method="ptlasso", gamma=np.nan, gamma_rule="none"), to.assign(method="transglm", gamma=np.nan, gamma_rule="none")])
        (r_root / c).mkdir(parents=True)
        r.to_csv(r_root / c / "e7_r_per_run.csv", index=False)
    patch_run(monkeypatch, m, tmp_path / "out")
    assert m.main(["--input", str(w6), "--reference", str(ref), "--r-input", str(r_root), "--n-boot", "20"]) == 0
    desc = pd.read_csv(tmp_path / "out" / m.OUT_DIR / "w6_descriptive.csv", dtype={"n_t": str}, encoding="utf-8-sig")
    pt = desc[desc.comparison == "mvp_vs_ptlasso"]
    assert len(pt) == 8 and set(pt.n_t) == {"5", "10"}


# ------------------------------------------------------------------------------------------------- R0: cổng không đạt
def _bump_metric(c, per, genes):
    if c == "gse30219":
        i = per.index[(per.method == "mvp") & (per.gamma_rule == "m5_pos") & (per.split == 3)][0]
        per.loc[i, "auroc"] += 1e-9
    return per, genes


def _swap_gene(c, per, genes):
    if c == "gse37745":
        genes.loc[genes.index[0], "gene"] = "OTHER"
    return per, genes


def _drop_row(c, per, genes):
    if c == "gse42127":
        per = per.drop(per.index[(per.method == "pooled") & (per.split == 1)][:1])
    return per, genes


@pytest.mark.parametrize("kwargs, check", [
    ({"ref_edit": _bump_metric}, "per_run_metrics"),
    ({"ref_edit": _swap_gene}, "panel_genes"),
    ({"ref_edit": _drop_row}, "per_run_metrics"),
    ({"w6_pi": b"gene,pi\nG1,0.4\n"}, "source_pi_sha256"),
    ({"w6_cfg_edit": lambda c, cfg: {**cfg, "fewshot_splits_sha256": "khac"} if c == "gse10245" else cfg}, "splits_sha256"),
    ({"w6_cfg_edit": lambda c, cfg: {**cfg, "traceable": False}}, "traceable"),
], ids=["metric", "gene", "missing_row", "pi", "splits", "traceable"])
def test_g1_failure_exits_1_without_tables(tmp_path, monkeypatch, kwargs, check):
    w6, ref = write_inputs(tmp_path, monkeypatch, EFFECTS_UP, **kwargs)
    assert run_main(tmp_path, monkeypatch, w6, ref) == 1
    out = tmp_path / "out" / m.OUT_DIR
    assert {p.stem for p in out.glob("*.csv")} == {"w6_gate_g1", "w6_gate_g1_mismatches"}
    bad = pd.read_csv(out / "w6_gate_g1_mismatches.csv", encoding="utf-8-sig")
    assert check in set(bad.check)
    assert json.loads((out / "config.json").read_text(encoding="utf-8"))["g1"]["passed"] is False


@pytest.mark.parametrize("report", [
    report_ok().assign(status=["ok"] * 11 + ["diff"]),
    report_ok()[report_ok().arm != "pooled"],
    pd.DataFrame(columns=report_ok().columns),
], ids=["diff", "missing_arm", "empty"])
def test_g2_failure_exits_1_without_tables(tmp_path, monkeypatch, report):
    w6, ref = write_inputs(tmp_path, monkeypatch, EFFECTS_UP, report=report)
    assert run_main(tmp_path, monkeypatch, w6, ref) == 1
    out = tmp_path / "out" / m.OUT_DIR
    assert {p.stem for p in out.glob("*.csv")} == {"w6_gate_g1"}
    assert json.loads((out / "config.json").read_text(encoding="utf-8"))["g2"]["passed"] is False


def test_constants_match_review_table_7():
    """16 ký tự đầu của bốn mã băm bản chia ghi trong Bảng 7; lưới và quy tắc đọc."""
    assert {c: h[:16] for c, h in m.SPLITS_SHA256.items()} == {"gse10245": "fac02157021713f7", "gse30219": "2697bd76fcbcf4dc",
                                                               "gse37745": "d440d79199e5b2d6", "gse42127": "95eb914a60d07f2c"}
    assert m.K_AVG == (2, 3, 5) and m.N_T == ("5", "10", "20") and m.N_SPLITS == 20 and m.MARGIN == 0.01 and m.N_BOOT == 2000
    assert [c for c, _, _ in m.REGISTERED] == ["C1", "C2", "C3"] and m.ARMS["mvp"][1] == "m5_pos"
    kj = importlib.util.spec_from_file_location("kaggle_jobs_w6", REPO / "scripts" / "kaggle_jobs.py")
    mod = importlib.util.module_from_spec(kj)
    sys.modules[kj.name] = mod
    kj.loader.exec_module(mod)
    assert mod.W6_SPLITS_SHA256 == m.SPLITS_SHA256 and mod.RQ2_PI_SHA256 == m.PI_SHA256
