"""scripts/make_e8_tables.py trên zip giả: ghép cặp, quy tắc đọc R1-R3, cổng G5, các lần dừng. Viết và commit trước khi mở kết quả E8."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
from rq2_fake_zip import COHORTS, N_GENES, PREFIX, _csv, _write_folder, cohort_data, patch_run, shuffled_data, write_rq2_zip  # noqa: E402
from test_rq2_tables import synthetic  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


m = _load("make_e8_tables")
PERM = {"source_labels_shuffled": True, "shuffle_seed": 7, "shuffle_label_agreement": 0.5, "source_sha256": {"metadata.csv": "x"}}
SEX = {"source_label": "sex", "source_label_counts": {"female": 406, "male": 610}, "source_label_by_class": {}, "source_label_seed": None, "source_sha256": {"metadata.csv": "x"}, "n_source": 1016, "source_label_class_agreement": 0.637}
BAL = {**SEX, "source_label": "sex_balanced", "source_label_seed": 5, "n_source": 738, "source_label_class_agreement": 0.5}


def d3_data(main: dict, seed0: int, shift: float = 0.0) -> dict:
    out = {}
    for i, (c, (per_main, _)) in enumerate(main.items()):
        n_ts = tuple(v for v in sorted(per_main.n_t.astype(str).unique(), key=int) if v in m.N_T)
        per, sc = synthetic(cohort=c, n_ts=n_ts, ks=(2, 3, 4, 5), seed=seed0 + i, arms=("d3",))
        keep = per.method.isin(m.SIMPLE)
        out[c] = (per[keep].reset_index(drop=True), sc[sc.method.isin(m.SIMPLE)].reset_index(drop=True))
    return out


def add_pi(zf: zipfile.ZipFile, folder: str, top: float) -> None:
    for i, c in enumerate(COHORTS):
        pi = np.round(np.random.default_rng(i).random(N_GENES) * 0.4, 2)
        pi[:3] = top
        zf.writestr(f"{PREFIX}{folder}/{c}/rq2_source_pi.csv", _csv(pd.DataFrame({"gene": [f"G{j}" for j in range(N_GENES)], "pi": pi, "C_q": 0.1})))


def write_source(path: Path, source: str, mvp: dict, d3: dict, cfg: dict, cfg_d3: dict | None = None, top: float = 1.0) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        _write_folder(zf, m.FOLDERS[source][0], mvp, cfg, seed=100)
        _write_folder(zf, m.FOLDERS[source][1], d3, cfg_d3 or cfg, seed=200)
        add_pi(zf, m.FOLDERS[source][0], top)
    return path


@pytest.fixture(scope="module")
def zips(tmp_path_factory):
    d = tmp_path_factory.mktemp("e8")
    main = cohort_data()
    write_rq2_zip(d / "rq2.zip", main)
    with zipfile.ZipFile(d / "rq2.zip", "a") as zf:
        add_pi(zf, "RQ2_mvp", 1.0)
    data = {s: (shuffled_data(main, seed0=70 + 10 * i), d3_data(main, 300 + 10 * i)) for i, s in enumerate(m.FOLDERS)}
    for s, cfg in (("permuted", PERM), ("sex", SEX), ("sex_balanced", BAL)):
        write_source(d / f"{s}.zip", s, *data[s], cfg, top=0.4 if s == "permuted" else 1.0)
    return d, main, data


def argv(d: Path, **new) -> list:
    a = {"--rq2": d / "rq2.zip", "--permuted-mvp": d / "permuted.zip", "--permuted-d3": d / "permuted.zip", "--sex": d / "sex.zip", "--sex-balanced": d / "sex_balanced.zip", "--n-boot": 10}
    a.update({f"--{k.replace('_', '-')}": v for k, v in new.items()})
    return [str(x) for pair in a.items() for x in pair]


# --------------------------------------------------------------------------------------------- hiệu ghép cặp
def test_difference_is_the_mean_over_runs_of_the_mean_over_k(zips):
    _, main, data = zips
    cells = m.tables(m.merge(main, {s: data[s] for s in ("permuted", "sex")}), ("permuted", "sex"), n_boot=10)["cells"]
    pick = lambda f, q: f.query(q).query("n_t == '10' and k in [2, 3, 5]").set_index(["split", "subset", "k"]).auroc  # noqa: E731
    own = lambda s: pick(data[s][0]["gse37745"][0], "method == 'mvp' and gamma_rule == 'm5_pos'")  # noqa: E731
    sos = pick(data["sex"][1]["gse37745"][0], "method == 'select_on_source'")
    to = pick(main["gse37745"][0], "gamma_rule == 'fixed' and gamma == 0 and prefilter_space == 'target'")
    want = {"weighted_minus_target_only__sex": own("sex") - to, "weighted_minus_select_on_source__sex": own("sex") - sos,
            "select_on_source_minus_target_only__sex": sos - to, "weighted__sex_minus_permuted": own("sex") - own("permuted")}
    got = cells[(cells.cohort == "gse37745") & (cells.n_t == "10")].set_index("comparison").delta
    for name, d in want.items():
        assert got[name] == pytest.approx(d.groupby(level=["split", "subset"]).mean().mean(), abs=1e-12), name


def test_every_cell_of_every_source_is_reported(zips):
    _, main, data = zips
    cells = m.tables(m.merge(main, data), tuple(data), n_boot=5)["cells"]
    assert len(cells) == 11 * (3 * 8 + 2 * 4) and cells.groupby("comparison").size().eq(11).all()


def test_gate_g5_uses_the_locked_scripts(zips, tmp_path, monkeypatch):
    """Bảng đã khoá của nguồn hoán vị, sinh bằng đúng các hàm đã dùng khi đó, phải cho cùng hiệu với script này."""
    d, main, data = zips
    qd182, qd126 = _load("make_qd182_tables"), _load("make_qd126_tables")
    perm, d3 = data["permuted"]
    frames = {"RQ4_tables/rq4_h4b_cells.csv": m.m4.h4b_tables(perm, 5)["cells"], "RQ2_qd182_tables/qd182_cells.csv": qd182.tables(qd182.merge(main, perm, d3), 5)["cells"],
              "RQ2_qd126_tables/qd126b_fallback_cells.csv": qd126.fallback_tables(main, perm, 5)["cells"]}

    def write(name, change=0.0):
        with zipfile.ZipFile(tmp_path / name, "w") as zf:
            for member, f in frames.items():
                zf.writestr(PREFIX + member, _csv(f.assign(delta=f.delta + change)))
        return tmp_path / name

    patch_run(monkeypatch, m, tmp_path / "out")
    assert m.main([*argv(d, locked_tables=write("ok.zip")), "--only-permuted"]) == 0
    cfg = json.loads((tmp_path / "out" / "RQ2_e8_tables" / "config.json").read_text(encoding="utf-8"))
    assert cfg["locked_cells_match"] == 4 * 11 and cfg["sources"] == ["permuted"]
    with pytest.raises(SystemExit, match="G5"):
        m.main([*argv(d, locked_tables=write("bad.zip", 1e-9)), "--only-permuted"])


# --------------------------------------------------------------------------------------------- quy tắc đọc
def _pooled(**bounds) -> pd.DataFrame:
    """Bản gộp giả: mọi khoảng nằm trên 0, trừ các ô ghi trong bounds = {tên so sánh: (n_t, cách gộp, cận dưới, cận trên)}."""
    rows = []
    for name, *_ in m.specs(tuple(m.FOLDERS)):
        for n_t in m.N_T:
            r = {"comparison": name, "n_t": n_t, "pool_set": "gpl570", "cohorts": "x", "ivw_undefined": False}
            for w in ("ivw", "eq"):
                r.update({f"ci95_{w}_low": 0.01, f"ci95_{w}_high": 0.05, f"lower_{w}": 0.012})
            rows.append(r)
    out = pd.DataFrame(rows).set_index(["comparison", "n_t"])
    for name, (n_t, w, low, high) in bounds.items():
        out.loc[(name, n_t), [f"ci95_{w}_low", f"ci95_{w}_high", f"lower_{w}"]] = [low, high, low]
    return out.reset_index()


def _label(pooled, rule, n_t, source):
    x = m.labels(pooled).set_index(["rule", "n_t", "source"]).label
    return x[(rule, n_t, source)]


def test_r1_needs_both_strategies_both_weightings_and_both_sources():
    assert all(_label(_pooled(), "R1", n, "both") == m.R1[True] for n in m.N_T)
    for name in ("weighted_minus_select_on_source__sex", "weighted_minus_pooled__sex_balanced"):
        for w in ("ivw", "eq"):
            p = _pooled(**{name: ("10", w, -0.001, 0.05)})
            assert _label(p, "R1", "10", "both") == m.R1[False] and _label(p, "R1", "5", "both") == m.R1[True]
            other = "sex_balanced" if name.endswith("__sex") else "sex"
            assert _label(p, "R1", "10", other) == m.R1[True]


def test_r1_ignores_an_undefined_inverse_variance_estimate():
    p = _pooled(**{"weighted_minus_pooled__sex": ("20", "ivw", np.nan, np.nan)})
    p.loc[(p.comparison == "weighted_minus_pooled__sex") & (p.n_t == "20"), "ivw_undefined"] = True
    assert _label(p, "R1", "20", "both") == m.R1[True]
    p.loc[(p.comparison == "weighted_minus_pooled__sex") & (p.n_t == "20"), "ci95_eq_low"] = -0.001
    assert _label(p, "R1", "20", "both") == m.R1[False]


def test_r2_uses_the_margin_and_r3_the_whole_interval():
    assert _label(_pooled(**{"option_minus_target_only__sex": ("5", "eq", -0.0099, 0.0)}), "R2", "5", "both") == m.R2[True]
    assert _label(_pooled(**{"option_minus_target_only__sex": ("5", "eq", -0.0101, 0.0)}), "R2", "5", "both") == m.R2[False]
    name = "weighted__sex_minus_permuted"
    assert _label(_pooled(), "R3", "5", "sex") == "better than permuted"
    p = _pooled(**{name: ("5", "eq", -0.05, -0.01)})
    assert _label(p, "R3", "5", "sex") == "no clear difference"                       # chỉ một cách gộp nằm dưới 0
    p.loc[(p.comparison == name) & (p.n_t == "5"), ["ci95_ivw_low", "ci95_ivw_high"]] = [-0.05, -0.01]
    assert _label(p, "R3", "5", "sex") == "worse than permuted" and _label(p, "R3", "5", "sex_balanced") == "better than permuted"


# --------------------------------------------------------------------------------------------- lần chạy đầy đủ và các lần dừng
def test_main_writes_all_tables(zips, tmp_path, monkeypatch):
    d, _, _ = zips
    monkeypatch.setattr(m, "Y_GENES", ("G0", "G1"))
    patch_run(monkeypatch, m, tmp_path / "out")
    assert m.main(argv(d)) == 0
    out = tmp_path / "out" / "RQ2_e8_tables"
    names = {"e8_cells", "e8_pooled", "e8_labels", "e8_source_summary", "e8_source_genes", "e8_panels", "e8_stability", "e8_gamma"}
    t = {p.stem: pd.read_csv(p, encoding="utf-8-sig", dtype={"n_t": str}) for p in out.glob("*.csv")}
    assert set(t) == names
    assert set(t["e8_labels"].rule) == {"R1", "R2", "R3"} and len(t["e8_labels"]) == 3 * (3 + 3 + 2)
    s = t["e8_source_summary"].set_index(["source", "cohort"])
    assert (s.loc["sex", "genes_pi_ge_0.9"] == 3).all() and (s.loc["permuted", "genes_pi_ge_0.5"] == 0).all() and (s.loc["sex", "y_genes_pi_ge_0.5"] == 2).all()
    assert len(t["e8_source_genes"]) == 3 * 4 * 20 and len(t["e8_panels"]) == 3 * 11 * 4
    phi = t["e8_stability"]
    assert (phi[phi.arm == "select_on_source"].phi.round(12) == 1).all() and len(phi) == 11 * (1 + 3 * 4)
    g = t["e8_gamma"].groupby(["source", "cohort", "n_t", "arm"]).share.sum()
    assert np.allclose(g, 1)
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert cfg["seed_key"] == "e8" and cfg["results_opened_at_utc"].endswith("UTC") and len(cfg["input_sha256"]) == 4 and "sau khi đã xem" in cfg["decision"]


def test_same_data_as_permuted_gives_no_difference(zips, tmp_path, monkeypatch):
    d, _, data = zips
    write_source(tmp_path / "same.zip", "sex", *data["permuted"], SEX)
    patch_run(monkeypatch, m, tmp_path / "out")
    assert m.main(argv(d, sex=tmp_path / "same.zip")) == 0
    cells = pd.read_csv(tmp_path / "out" / "RQ2_e8_tables" / "e8_cells.csv", encoding="utf-8-sig")
    assert (cells[cells.comparison.str.contains("__sex_minus_permuted")].delta == 0).all()
    lab = pd.read_csv(tmp_path / "out" / "RQ2_e8_tables" / "e8_labels.csv", encoding="utf-8-sig", dtype={"n_t": str})
    assert (lab[(lab.rule == "R3") & (lab.source == "sex")].label == "no clear difference").all()


def test_wrong_inputs_stop_before_results_are_opened(zips, tmp_path, monkeypatch, capsys):
    d, _, data = zips
    patch_run(monkeypatch, m, tmp_path / "out")
    mvp, d3 = data["sex"]
    cases = {"label": (mvp, d3, BAL, None), "arms": (mvp, d3, SEX, {**SEX, "source_label_counts": {"female": 1, "male": 2}})}
    short = dict(d3); per, sc = short["gse30219"]; short["gse30219"] = (per.iloc[1:], sc)
    cases["row"] = (mvp, short, SEX, None)
    moved = dict(mvp); per, sc = moved["gse10245"]
    to = m.is_target_only(per) & (per.gamma_rule == "fixed")
    moved["gse10245"] = (per.assign(auroc=per.auroc.where(~to, per.auroc + 1e-6)), sc)
    cases["target_only"] = (moved, d3, SEX, None)
    for name, (a, b, cfg, cfg_d3) in cases.items():
        write_source(tmp_path / f"{name}.zip", "sex", a, b, cfg, cfg_d3)
        with pytest.raises(SystemExit):
            m.main(argv(d, sex=tmp_path / f"{name}.zip"))
    assert "mở kết quả" not in capsys.readouterr().out
    with pytest.raises(SystemExit):
        m.parse_args(["--rq2", "a", "--permuted-mvp", "b", "--permuted-d3", "c", "--sex", "d"])
