"""E8 (bài 2, 26/12/2026): --source-label của scripts/run_rq2_mvp.py và các cổng của scripts/check_e8_gate.py, chạy đầu-cuối trên dữ liệu tổng hợp nhỏ.

Nguồn giả có cột sex và sáu gen mang tên gen nhiễm sắc thể Y, lệch mạnh theo giới, nên nguồn trả lời rất tốt câu hỏi "nam hay nữ". Không dùng cho kết quả bài.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

COHORT, P, PREFILTER = "gse10245", 400, 120
Y_GENES = ("RPS4Y1", "DDX3Y", "KDM5D", "UTY", "EIF1AY", "USP9Y")
GRID = ["--datasets", COHORT, "--k", "2", "5", "--gamma", "0", "1", "--prefilter", str(PREFILTER), "--save-scores"]
KEY = ["split", "subset", "n_t", "method", "gamma_rule", "prefilter_space", "gamma", "k"]


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    root = tmp_path_factory.mktemp("kltn_e8")
    mp.setenv("KLTN_DATA_ROOT", str(root))
    mp.setenv("KLTN_ALLOW_UNPUSHED", "1")
    mp.setenv("KLTN_ALLOW_UNTRACKED", "1")
    mp.setenv("KLTN_STRICT_N", "0")
    for m in list(sys.modules):
        if m.startswith("scripts.") or m == "scripts" or m.startswith("survey_v2.runlog") or m.startswith("run_") or m == "provenance":
            del sys.modules[m]
    sys.path.insert(0, str(REPO / "scripts"))
    from survey_v2 import config as C, synthetic
    from survey_v2.data import load_dataset
    from survey_v2.fewshot import build_fewshot_manifest

    rng = np.random.default_rng(2026)
    informative = rng.choice(P, size=15, replace=False)
    genes = np.array([f"G{j:05d}" for j in range(P)])
    genes[informative[:4]] = ["NKX2-1", "TP63", "NAPSA", "KRT5"]
    src = synthetic.make_dataset(root, C.SOURCE_DATASET, n=160, p=P, effect=0.9, seed=10, informative=informative, genes=genes, with_folds=False, prevalence=0.5)
    tgt = synthetic.make_geo_target(root, COHORT, genes, genes[informative], n=60, effect=0.9, seed=22)
    xs, xt = (pd.read_hdf(d / "expression.h5") for d in (src, tgt))
    meta = pd.read_csv(src / "metadata.csv")
    male = rng.random(len(meta)) < np.where(meta.label == 1, 0.7, 0.45)               # như TCGA: LUSC nhiều nam hơn
    meta["sex"] = np.where(male, "male", "female")
    quiet = [g for g in xs.columns if g in set(xt.columns) and g not in set(genes[informative])][:len(Y_GENES)]
    names = dict(zip(quiet, Y_GENES))
    xs, xt = xs.rename(columns=names), xt.rename(columns=names)
    for g in Y_GENES:
        xs[g] = (8 + 5.0 * male + rng.normal(0, 0.4, len(xs))).astype(np.float32)
    xs.to_hdf(src / "expression.h5", key="expression", mode="w")
    xt.to_hdf(tgt / "expression.h5", key="expression", mode="w")
    meta.sample(frac=1, random_state=1).to_csv(src / "metadata.csv", index=False)     # thứ tự dòng khác expression.h5: nhãn phải ghép theo sample_id
    ds = load_dataset(root, COHORT)
    build_fewshot_manifest(COHORT, ds.sample_ids, ds.groups, ds.y).to_csv(ds.data_dir / "fewshot_splits.csv", index=False)
    yield root
    mp.undo()


def _load(name):
    sys.modules.pop(name, None)
    return importlib.import_module(name)


def _source(root):
    from survey_v2 import config as C
    from survey_v2.data import load_dataset
    return load_dataset(root, C.SOURCE_DATASET, gene_space=None)


def _truth(root, source):
    from survey_v2 import config as C
    from survey_v2.data import resolve_dataset_dir
    meta = pd.read_csv(resolve_dataset_dir(root, C.SOURCE_DATASET) / "metadata.csv").set_index("sample_id")
    return meta.loc[source.sample_ids]


@pytest.fixture(scope="module")
def runs(data_root):
    """Lần chạy chính (nhãn thật), lần chạy cổng G1, và hai nhánh ở hai nguồn giới tính."""
    mvp = _load("run_rq2_mvp")
    mvp.main([*GRID, "--arms", "mvp", "d3"])
    mvp.main([*GRID, "--arms", "mvp", "d3", "--n-t", "5", "--source-label", "class", "--out", "RQ2_e8_gate"])
    for mode, label in (("sexlabel", "sex"), ("sexbalanced", "sex_balanced")):
        mvp.main([*GRID, "--arms", "mvp", "--source-label", label, "--out", f"RQ2_mvp_{mode}"])
        mvp.main([*GRID, "--arms", "d3", "--source-label", label, "--out", f"RQ2_d3_{mode}"])
    return data_root / "results" / "survey_v2"


def _per(root, folder):
    return pd.read_csv(root / folder / COHORT / "rq2_mvp_per_run.csv", dtype={"n_t": str}, float_precision="round_trip")


def _cfg(root, folder):
    return json.loads((root / folder / COHORT / "config.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------------- nhãn nguồn
def test_sex_label_follows_sample_id_and_leaves_the_source_unchanged(data_root):
    mvp, source = _load("run_rq2_mvp"), _source(data_root)
    before = source.y.copy()
    new, info = mvp.relabelled_source(source, "sex")
    truth = _truth(data_root, source)
    assert np.array_equal(new.y, (truth.sex == "male").to_numpy(int)) and np.array_equal(source.y, before)
    assert np.array_equal(new.X, source.X) and list(new.sample_ids) == list(source.sample_ids) and new.files_sha256 == source.files_sha256
    assert info["source_label"] == "sex" and info["source_label_counts"] == {"female": int((new.y == 0).sum()), "male": int((new.y == 1).sum())}
    assert sum(sum(v.values()) for v in info["source_label_by_class"].values()) == source.n and info["source_label_seed"] is None
    assert info["source_label_class_agreement"] == pytest.approx(np.mean(new.y == source.y))


def test_balanced_source_has_as_many_men_as_women_in_each_class(data_root):
    from survey_v2 import config as C
    mvp, source = _load("run_rq2_mvp"), _source(data_root)
    a, info = mvp.relabelled_source(source, "sex_balanced")
    b, _ = mvp.relabelled_source(source, "sex_balanced")
    assert list(a.sample_ids) == list(b.sample_ids) and info["source_label_seed"] == C.seed_for(C.cohort_id(source.name), 0, 0, 22)
    order = [list(source.sample_ids).index(s) for s in a.sample_ids]
    assert order == sorted(order) and len(set(order)) == a.n and np.array_equal(a.X, source.X[order])
    truth = _truth(data_root, source)
    full = pd.crosstab(truth["class"], truth.sex)
    for cls, counts in info["source_label_by_class"].items():
        assert counts["female"] == counts["male"] == full.loc[cls].min()
    assert info["source_label_class_agreement"] == pytest.approx(0.5)              # giới tính không còn liên quan tới mô học


def test_missing_or_unknown_sex_stops(data_root, tmp_path):
    from dataclasses import replace
    mvp, source = _load("run_rq2_mvp"), _source(data_root)
    truth = _truth(data_root, source).reset_index()
    truth.drop(columns="sex").to_csv(tmp_path / "metadata.csv", index=False)
    with pytest.raises(ValueError, match="cột sex"):
        mvp.relabelled_source(replace(source, data_dir=tmp_path), "sex")
    truth.loc[3, "sex"] = np.nan
    truth.to_csv(tmp_path / "metadata.csv", index=False)
    with pytest.raises(ValueError, match="1 mẫu"):
        mvp.relabelled_source(replace(source, data_dir=tmp_path), "sex")
    with pytest.raises(ValueError):
        mvp.relabelled_source(source, "class")


def test_source_label_needs_its_own_folder_and_only_arms_that_read_the_source():
    mvp = _load("run_rq2_mvp")
    ok = ["--arms", "mvp", "d3", "--source-label", "sex", "--out", "RQ2_x"]
    assert mvp.parse_args(ok).source_label == "sex" and mvp.parse_args([]).source_label == "class"
    for bad in (["--arms", "mvp", "--source-label", "sex"], ["--source-label", "sex", "--out", "RQ2_x"], [*ok, "--shuffle-source-labels"],
                ["--arms", "mvp", "--source-label", "sex", "--out", "RQ2_x", "--exclude-genes", "KRT5"], ["--source-label", "stage", "--out", "RQ2_x"]):
        with pytest.raises(SystemExit):
            mvp.parse_args(bad)


# --------------------------------------------------------------------------------------------- chạy đầu-cuối
def test_class_label_is_the_locked_path(runs):
    main, gate = _per(runs, "RQ2_mvp"), _per(runs, "RQ2_e8_gate")
    cols = [c for c in main.columns if c != "select_time_s"]
    a, b = (f[f.n_t == "5"][cols].sort_values(KEY).reset_index(drop=True) for f in (main, gate))
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert "source_label" not in _cfg(runs, "RQ2_e8_gate") and not (runs / "RQ2_e8_gate" / COHORT / "source_label.txt").exists()


@pytest.mark.parametrize("mode,label", [("sexlabel", "sex"), ("sexbalanced", "sex_balanced")])
def test_sex_label_changes_what_the_source_supports_and_not_target_only(runs, data_root, mode, label):
    main, own = _per(runs, "RQ2_mvp"), _per(runs, f"RQ2_mvp_{mode}")
    to = lambda f: f[(f.gamma_rule == "fixed") & (f.gamma == 0) & (f.prefilter_space == "target") & (f.method == "mvp")].set_index(["split", "subset", "n_t", "k"]).auroc.sort_index()  # noqa: E731
    pd.testing.assert_series_equal(to(main), to(own), check_exact=True)
    pi = pd.read_csv(runs / f"RQ2_mvp_{mode}" / COHORT / "rq2_source_pi.csv").set_index("gene").pi.sort_values(ascending=False)
    assert pi.iloc[0] >= 0.9 and set(pi.index[:3]) <= set(Y_GENES)
    genes = pd.read_csv(runs / f"RQ2_d3_{mode}" / COHORT / "rq2_mvp_selected_genes.csv")
    assert set(genes[(genes.method == "select_on_source") & (genes.k == 2)].gene) <= set(Y_GENES)
    cfg = _cfg(runs, f"RQ2_mvp_{mode}")
    assert cfg["source_label"] == label and cfg["n_source"] == sum(cfg["source_label_counts"].values()) and "source_labels_shuffled" not in cfg
    assert set(_per(runs, f"RQ2_d3_{mode}").method) == {"select_on_source", "pooled"}


def test_a_folder_keeps_one_source_label_and_resumes(runs):
    mvp = _load("run_rq2_mvp")
    before = (runs / "RQ2_mvp_sexlabel" / COHORT / "rq2_mvp_per_run.csv").read_bytes()
    mvp.main([*GRID, "--arms", "mvp", "--source-label", "sex", "--out", "RQ2_mvp_sexlabel"])
    assert (runs / "RQ2_mvp_sexlabel" / COHORT / "rq2_mvp_per_run.csv").read_bytes() == before
    with pytest.raises(SystemExit, match="Dùng --out khác"):
        mvp.main([*GRID, "--arms", "mvp", "--source-label", "sex_balanced", "--out", "RQ2_mvp_sexlabel"])
    with pytest.raises(SystemExit, match="Dùng --out khác"):
        mvp.main([*GRID, "--arms", "mvp", "--source-label", "sex", "--out", "RQ2_e8_gate"])


# --------------------------------------------------------------------------------------------- cổng
def _gate(monkeypatch, runs):
    gate = _load("check_e8_gate")
    modes = {m: (label, _cfg(runs, f"RQ2_mvp_{m}")["source_label_by_class"]) for m, (label, _) in gate.MODES.items()}
    monkeypatch.setattr(gate, "MODES", modes)
    return gate


def test_gates_pass_on_complete_runs(runs, monkeypatch, capsys):
    gate = _gate(monkeypatch, runs)
    assert gate.main(["--mode", "class", "--results-root", str(runs)]) == 0
    for mode in gate.MODES:
        assert gate.main(["--mode", mode, "--results-root", str(runs), "--cohorts", COHORT]) == 0
        saved = json.loads((runs / f"e8_gate_{mode}.json").read_text(encoding="utf-8"))
        assert saved["passed"] and {x["gate"] for x in saved["checks"]} == {"G2", "G3", "G4"}
    assert "auroc" not in capsys.readouterr().out.lower()                              # cổng không để lộ kết quả


def test_gates_stop_on_a_wrong_value_a_missing_row_or_a_weak_source(runs, monkeypatch, tmp_path):
    import shutil
    gate = _gate(monkeypatch, runs)
    root = tmp_path / "r"
    for f in ("RQ2_mvp", "RQ2_e8_gate", "RQ2_mvp_sexlabel", "RQ2_d3_sexlabel"):
        shutil.copytree(runs / f, root / f)

    def edit(folder, name, change):
        path = root / folder / COHORT / name
        keep = path.read_bytes()
        d = pd.read_csv(path, dtype={"n_t": str} if name.endswith("run.csv") else None, float_precision="round_trip")
        change(d).to_csv(path, index=False)
        code = gate.main(["--mode", "class" if folder == "RQ2_e8_gate" else "sexlabel", "--results-root", str(root), "--cohorts", COHORT])
        path.write_bytes(keep)
        return code

    assert edit("RQ2_e8_gate", "rq2_mvp_per_run.csv", lambda d: d.assign(auroc=d.auroc + 1e-9)) == 1
    assert edit("RQ2_e8_gate", "rq2_mvp_per_run.csv", lambda d: d.iloc[1:]) == 1
    assert edit("RQ2_mvp_sexlabel", "rq2_mvp_per_run.csv", lambda d: d.assign(brier=d.brier + 1e-9)) == 1
    assert edit("RQ2_d3_sexlabel", "rq2_mvp_per_run.csv", lambda d: d.iloc[1:]) == 1
    assert edit("RQ2_mvp_sexlabel", "rq2_source_pi.csv", lambda d: d.assign(pi=d.pi * 0.5)) == 1
    assert gate.main(["--mode", "sexlabel", "--results-root", str(root), "--cohorts", COHORT]) == 0


def test_gate_counts_match_the_tcga_table():
    """515 LUAD (276 nữ, 239 nam) và 501 LUSC (130 nữ, 371 nam): 406 nữ, 610 nam; bản cân bằng 738 mẫu."""
    from survey_v2 import config as C
    gate = _load("check_e8_gate")
    full, half = (gate.MODES[m][1] for m in ("sexlabel", "sexbalanced"))
    assert tuple(sum(full[c].values()) for c in ("LUAD", "LUSC")) == C.DATASET_EXPECTED_N[C.SOURCE_DATASET]
    assert [sum(v[s] for v in full.values()) for s in ("female", "male")] == [406, 610]
    assert all(half[c] == dict.fromkeys(("female", "male"), min(full[c].values())) for c in full) and sum(sum(v.values()) for v in half.values()) == 738
