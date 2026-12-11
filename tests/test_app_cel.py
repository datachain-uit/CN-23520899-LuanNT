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


# ------------------------------------------------------------------------------------------------- Task 3: kết quả công đoạn 0–5
def _fake_stage_dir(d: Path, sample="GSM1") -> Path:
    d.mkdir(parents=True)
    (d / "stages.json").write_text(json.dumps({"sample": sample, "n_cells": 12, "mu": 60.0, "sigma": 10.0, "alpha": 0.01,
                                               "rma_check_max_abs": 0.0, "bg_check_max_rel": 0.0}), encoding="utf-8")
    pd.DataFrame(np.arange(12.0).reshape(3, 4)).to_csv(d / "image.csv", index=False, header=False)
    pd.DataFrame({"stage": ["raw", "bg"], "bin_left": [0.0, 0.0], "bin_right": [1.0, 1.0], "count": [3, 4], "ref_count": [3.0, 4.0]}).to_csv(d / "hist.csv", index=False)
    pd.DataFrame({"which": ["m0", "mu"], "x": [1.0, 2.0], "density": [0.1, 0.2]}).to_csv(d / "kde.csv", index=False)
    pd.DataFrame({"q": [1.0, 2.0, 3.0]}).to_csv(d / "ref_quantiles.csv", index=False)
    pd.DataFrame({"probeset": ["p1", "p2"], "value": [8.5, 9.25]}).to_csv(d / "probeset.csv", index=False)
    pd.DataFrame({"probeset": ["p1"], "probe": [1], "pm_raw": [400.0], "pm_bg": [339.0], "pm_q": [512.0], "pm_log2": [9.0],
                  "probe_effect": [0.0]}).to_csv(d / "detail.csv", index=False)
    return d


def test_pack_load_roundtrip(tmp_path):
    from app.cel import stages_io as S
    out = S.pack_sample(_fake_stage_dir(tmp_path / "raw"), tmp_path / "pkg")
    assert out == tmp_path / "pkg" / "GSM1"
    assert S.list_samples(tmp_path / "pkg") == ["GSM1"]
    st = S.load_sample(tmp_path / "pkg", "GSM1")
    assert st.meta["mu"] == 60.0
    np.testing.assert_array_equal(st.image, np.arange(12.0).reshape(3, 4))
    assert st.probeset.to_dict() == {"p1": 8.5, "p2": 9.25}
    assert list(st.hist.stage) == ["raw", "bg"] and list(st.kde.which) == ["m0", "mu"]
    np.testing.assert_array_equal(st.ref_quantiles, [1.0, 2.0, 3.0])
    assert st.detail.pm_bg.iloc[0] == 339.0


def test_load_from_zip(tmp_path):
    import shutil
    from app.cel import stages_io as S
    S.pack_sample(_fake_stage_dir(tmp_path / "raw"), tmp_path / "pkg")
    (tmp_path / "pkg" / "summary.json").write_text('{"n": 1}', encoding="utf-8")
    z = shutil.make_archive(str(tmp_path / "bundle"), "zip", tmp_path / "pkg")
    assert S.list_samples(Path(z)) == ["GSM1"]
    assert S.load_sample(Path(z), "GSM1").probeset["p2"] == 9.25
    assert json.loads(S.read_text(Path(z), "summary.json")) == {"n": 1}


def test_load_missing_sample(tmp_path):
    from app.cel import stages_io as S
    S.pack_sample(_fake_stage_dir(tmp_path / "raw"), tmp_path / "pkg")
    with pytest.raises(FileNotFoundError, match="GSM9"):
        S.load_sample(tmp_path / "pkg", "GSM9")


@pytest.mark.skipif(not (os.environ.get("KLTN_CEL_REF") and __import__("shutil").which("Rscript")), reason="cần Rscript và KLTN_CEL_REF")
def test_rscript_smoke(tmp_path):
    import subprocess
    ref = sorted(Path(os.environ["KLTN_CEL_REF"]).glob("*.CEL*"))
    (tmp_path / "ref.txt").write_text("\n".join(map(str, ref[1:4])), encoding="utf-8")
    (tmp_path / "detail.txt").write_text("", encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "app" / "cel" / "rma_stages.R"
    r = subprocess.run(["Rscript", str(script), "--new", str(ref[0]), "--ref-list", str(tmp_path / "ref.txt"), "--out", str(tmp_path / "out"),
                        "--detail", str(tmp_path / "detail.txt")], capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stderr[-2000:]
    meta = json.loads((tmp_path / "out" / "stages.json").read_text(encoding="utf-8"))
    assert meta["rma_check_max_abs"] <= K.TOL_RMA


# ------------------------------------------------------------------------------------------------- Task 4: công đoạn 6–8
def test_with_row_no_mutation_toy():
    from types import SimpleNamespace
    from app import core
    from app.cel import cel_core as CC
    ds = SimpleNamespace(sample_ids=np.array(["A", "B", "C"]))
    ctx = core.MvpContext(genes=np.array(["G1", "G2"]), Xt=np.arange(6.0).reshape(3, 2), yt=np.array([0, 1, 0]), pre=np.array([0, 1]))
    context = (ds, ctx, 7, ["job"])
    ds2, ctx2, cid2, jobs2 = CC.with_row(context, "B", np.array([9.0, 9.5]))
    np.testing.assert_array_equal(ctx.Xt, np.arange(6.0).reshape(3, 2))
    np.testing.assert_array_equal(ctx2.Xt[1], [9.0, 9.5])
    np.testing.assert_array_equal(ctx2.Xt[[0, 2]], ctx.Xt[[0, 2]])
    assert (ds2, cid2, jobs2) == (ds, 7, ["job"])
    with pytest.raises(ValueError, match="ZZ"):
        CC.with_row(context, "ZZ", np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="2"):
        CC.with_row(context, "A", np.array([1.0]))


def _need_real():
    missing = [n for n in ("KLTN_DATA_ROOT", "KLTN_RQ2_RESULTS") if not os.environ.get(n) or not Path(os.environ[n]).exists()]
    if missing:
        pytest.skip(f"cần dữ liệu thật: đặt {', '.join(missing)}")


@pytest.fixture(scope="module")
def demo_key():
    _need_real()
    from app import core
    cohort, split, subset, n_t, k = K.KEY
    context = core.load_context(cohort)
    pi = core.load_pi(cohort, context[1])
    locked = core.rerun_key(cohort, split, subset, n_t, k, context=context, pi=pi)
    return context, pi, locked


def _stages_from(vector_by_gene: pd.Series):
    """CelStages giả: giá trị probeset = giá trị gen qua bảng probe thật (để kiểm công đoạn 6–8 không cần R)."""
    from app.cel import stages_io as S
    pm = pd.read_csv(Path(__file__).resolve().parents[1] / "app" / "cel" / "gse37745_probe_map.csv")
    pm = pm[pm.gene.isin(vector_by_gene.index)]
    ps = pd.Series(vector_by_gene.loc[pm.gene].to_numpy(), index=pm.probeset.to_numpy())
    return S.CelStages(meta={"sample": "x"}, image=np.zeros((1, 1)), hist=pd.DataFrame(), kde=pd.DataFrame(), ref_quantiles=np.zeros(1),
                       probeset=ps, detail=pd.DataFrame())


def test_with_row_identity(demo_key):
    from app.cel import cel_core as CC
    context, pi, locked = demo_key
    ds, ctx = context[0], context[1]
    sid = str(locked.scores.sample_id.iloc[3])
    row = list(map(str, ds.sample_ids)).index(sid)
    st = _stages_from(pd.Series(ctx.Xt[row], index=ctx.genes))
    res = CC.score_cel(st, CC.load_probe_map(), context, pi, sid)
    ref = locked.scores.set_index(locked.scores.sample_id.astype(str)).loc[sid]
    assert res.p_mvp == pytest.approx(float(ref.score_mvp), abs=1e-12)
    assert res.p_to == pytest.approx(float(ref.score_target_only), abs=1e-12)


def test_with_row_isolated(demo_key):
    from app.cel import cel_core as CC
    context, pi, locked = demo_key
    ds, ctx = context[0], context[1]
    sid = str(locked.scores.sample_id.iloc[0])
    row = list(map(str, ds.sample_ids)).index(sid)
    noisy = ctx.Xt[row] + np.random.default_rng(0).normal(0, 0.5, len(ctx.genes))
    res = CC.score_cel(_stages_from(pd.Series(noisy, index=ctx.genes)), CC.load_probe_map(), context, pi, sid)
    assert res.run.gamma == locked.gamma
    for arm in ("mvp", "target_only"):
        assert res.run.panels[arm].gene.tolist() == locked.panels[arm].gene.tolist()
    a = res.run.scores.set_index(res.run.scores.sample_id.astype(str))
    b = locked.scores.set_index(locked.scores.sample_id.astype(str))
    others = [s for s in b.index if s != sid]
    np.testing.assert_array_equal(a.loc[others, ["score_mvp", "score_target_only"]].to_numpy(), b.loc[others, ["score_mvp", "score_target_only"]].to_numpy())
    assert abs(a.loc[sid, "score_mvp"] - b.loc[sid, "score_mvp"]) > 0


def test_consistency_row(demo_key):
    from app.cel import cel_core as CC
    context, pi, locked = demo_key
    ds, ctx = context[0], context[1]
    sid = str(locked.scores.sample_id.iloc[1])
    row = list(map(str, ds.sample_ids)).index(sid)
    res = CC.score_cel(_stages_from(pd.Series(ctx.Xt[row], index=ctx.genes)), CC.load_probe_map(), context, pi, sid)
    out = CC.consistency(res, locked, ctx.Xt[row], CC.panel_genes(locked))
    assert set(out) == {"sample_id", "r_all", "dabs_panel_median", "dabs_panel_max", "p_mvp_cel", "p_mvp_locked", "p_to_cel", "p_to_locked"}
    assert out["r_all"] == pytest.approx(1.0) and out["dabs_panel_max"] == 0.0


# ------------------------------------------------------------------------------------------------- Task 6: trang 4
def test_run_upload_rejects_non_cel(tmp_path, monkeypatch):
    import subprocess
    from app import cel_page as CP
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("không được gọi Rscript")))
    with pytest.raises(CP.CelInputError):
        CP.run_upload(np.random.default_rng(0).bytes(4096), tmp_path, [])
    with pytest.raises(CP.CelInputError, match="HG-U133"):
        CP.run_upload(b"[CEL]\nVersion=3\n[HEADER]\nDatHeader=HG-U133A.1sq\n" + b"0" * 2000, tmp_path, [])


def test_r_available_reason(monkeypatch, tmp_path):
    from app import cel_page as CP
    monkeypatch.setattr(CP, "rscript", lambda: None)
    ok, why = CP.r_available()
    assert not ok and "Rscript" in why
    monkeypatch.setattr(CP, "rscript", lambda: "/usr/bin/Rscript")
    monkeypatch.setenv("KLTN_CEL_REF", str(tmp_path))
    ok, why = CP.r_available()
    assert not ok and "KLTN_CEL_REF" in why
    (tmp_path / "a.CEL.gz").write_bytes(b"x")
    monkeypatch.setattr(CP, "_missing_r_packages", lambda exe, libs: ("affy", "hgu133plus2cdf"))
    ok, why = CP.r_available()
    assert not ok and "affy" in why and "R_LIBS_USER" in why          # báo đúng gói thiếu và cách trỏ thư viện
    monkeypatch.setattr(CP, "_missing_r_packages", lambda exe, libs: ())
    assert CP.r_available() == (True, "")


def test_rscript_found_outside_path(monkeypatch, tmp_path):
    """Trên Windows trình cài R không thêm bin vào PATH: tìm bản R mới nhất trong thư mục cài đặt."""
    import shutil
    from app import cel_page as CP
    monkeypatch.delenv("KLTN_RSCRIPT", raising=False)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    for v in ("R-4.4.1", "R-4.6.2"):
        (tmp_path / v / "bin").mkdir(parents=True)
        (tmp_path / v / "bin" / "Rscript.exe").write_bytes(b"")
    monkeypatch.setattr(CP, "R_INSTALL_ROOTS", (tmp_path,))
    assert CP.rscript() == str(tmp_path / "R-4.6.2" / "bin" / "Rscript.exe")
    monkeypatch.setenv("KLTN_RSCRIPT", str(tmp_path / "R-4.4.1" / "bin" / "Rscript.exe"))
    assert CP.rscript().endswith("R-4.4.1\\bin\\Rscript.exe") or CP.rscript().endswith("R-4.4.1/bin/Rscript.exe")


def test_page_missing_results(monkeypatch, tmp_path):
    _need_real()
    pytest.importorskip("streamlit", reason="cần streamlit (requirements-app.txt)")
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("KLTN_CEL_RESULTS", str(tmp_path / "khong_co.zip"))
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "app.py"), default_timeout=300)
    at.query_params["trang"] = "4"
    at.run()
    assert not at.exception
    assert any("KLTN_CEL_RESULTS" in e.value for e in at.error)


@pytest.fixture(scope="module")
def fake_package(demo_key, tmp_path_factory):
    """Gói kết quả giả cho 2 bệnh nhân Te_T: probeset = giá trị của bản dựng qua bảng probe; hình công đoạn 0–5 là số giả."""
    from app.cel import stages_io as S
    context, pi, locked = demo_key
    ds, ctx = context[0], context[1]
    root = tmp_path_factory.mktemp("cel_pkg")
    pm = pd.read_csv(Path(__file__).resolve().parents[1] / "app" / "cel" / "gse37745_probe_map.csv")
    pm = pm[pm.gene.isin(set(map(str, ctx.genes)))]
    ids = [str(s) for s in locked.scores.sample_id[:2]]
    for sid in ids:
        raw = _fake_stage_dir(tmp_path_factory.mktemp("raw") / sid, sample=sid)
        row = pd.Series(ctx.Xt[list(map(str, ds.sample_ids)).index(sid)], index=list(map(str, ctx.genes)))
        pd.DataFrame({"probeset": pm.probeset, "value": row.loc[pm.gene].to_numpy()}).to_csv(raw / "probeset.csv", index=False)
        S.pack_sample(raw, root)
    return root, ids


def test_page_renders_sample(fake_package, monkeypatch):
    pytest.importorskip("streamlit", reason="cần streamlit (requirements-app.txt)")
    from streamlit.testing.v1 import AppTest
    root, ids = fake_package
    monkeypatch.setenv("KLTN_CEL_RESULTS", str(root))
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "app.py"), default_timeout=600)
    at.query_params["trang"] = "4"
    at.run()
    assert not at.exception, at.exception
    html = lambda: " ".join(e.proto.body for e in at.get("html"))
    assert "① Đọc tệp CEL" in html() and "③ Hiệu chỉnh nền" not in html()    # mặc định bước 1, chỉ một thẻ công đoạn
    for i, mark in enumerate(("①", "②", "③", "④", "⑤", "⑥", "⑦"), start=1):
        at.button(key=f"buoc_{i}").click().run()
        assert not at.exception, at.exception
        cards = [m for m in ("①", "②", "③", "④", "⑤", "⑥", "⑦") if f'<h4>{m}' in html()]
        assert cards == [mark], (i, cards)                                      # bấm bước i → chỉ thẻ của bước i
        assert at.button(key=f"buoc_{i}").proto.type == "primary"
    assert "Kiểm nhất quán" in html()
    assert any(abs(float(m.value.replace(",", ".")) - 1.0) < 1e-9 for m in at.metric if m.label == "r Pearson (mọi gen)")


@pytest.mark.skipif(not (os.environ.get("KLTN_CEL_REF") and os.environ.get("KLTN_CEL_RESULTS") and __import__("shutil").which("Rscript")),
                    reason="cần Rscript, KLTN_CEL_REF và KLTN_CEL_RESULTS")
def test_upload_matches_precomputed(demo_key):
    from app import cel_page as CP
    from app.cel import cel_core as CC, stages_io as S
    context, pi, locked = demo_key
    sid = str(locked.scores.sample_id.iloc[0])
    cel = Path(os.environ["KLTN_CEL_TE"]) / sid if os.environ.get("KLTN_CEL_TE") else None
    if cel is None or not cel.exists():
        pytest.skip("đặt KLTN_CEL_TE (thư mục tệp CEL của Te_T, tên tệp = GSM)")
    st = CP.run_upload(cel.read_bytes(), Path(os.environ["KLTN_CEL_REF"]), [])
    pre = S.load_sample(Path(os.environ["KLTN_CEL_RESULTS"]), sid)
    pmap = CC.load_probe_map()
    a = CC.score_cel(st, pmap, context, pi, sid)
    b = CC.score_cel(pre, pmap, context, pi, sid)
    np.testing.assert_allclose(a.gene_vector, b.gene_vector, atol=1e-6)
    assert abs(a.p_mvp - b.p_mvp) <= 1e-9 and abs(a.p_to - b.p_to) <= 1e-9


@pytest.mark.parametrize("theme", ["a", "b", "c"])
def test_page4_themes(fake_package, monkeypatch, theme):
    pytest.importorskip("streamlit", reason="cần streamlit (requirements-app.txt)")
    from streamlit.testing.v1 import AppTest
    root, ids = fake_package
    monkeypatch.setenv("KLTN_CEL_RESULTS", str(root))
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "app.py"), default_timeout=600)
    at.query_params["trang"] = "4"
    at.query_params["giaodien"] = theme
    at.query_params["buoc"] = "3"
    at.query_params["ghichu"] = "1"
    at.run()
    assert not at.exception, at.exception
    html = " ".join(e.proto.body for e in at.get("html"))
    assert len([b for b in at.button if b.key and b.key.startswith("buoc_")]) == 7
    assert "Kiểm nhất quán" in html and "Từ tệp CEL đến dự đoán" in html and "<h4>③" in html and "<h4>①" not in html
    assert len(at.warning) == 1 and "GPL570" in at.warning[0].value        # một dải cảnh báo, không chồng hai hộp


def test_tab_switch_reuses_scores(fake_package, monkeypatch):
    """Chuyển tab không chấm điểm lại (cache theo bệnh nhân) và quay lại tab cũ ra đúng số cũ."""
    pytest.importorskip("streamlit", reason="cần streamlit (requirements-app.txt)")
    from streamlit.testing.v1 import AppTest
    from app.cel import cel_core as CC
    from app import cel_page as CP
    root, ids = fake_package
    monkeypatch.setenv("KLTN_CEL_RESULTS", str(root))
    CP._scored.clear()
    calls = []
    real = CC.score_cel
    monkeypatch.setattr(CC, "score_cel", lambda *a, **k: calls.append(a[-1]) or real(*a, **k))
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "app.py"), default_timeout=600)
    at.query_params["trang"] = "4"
    at.run()
    at.button(key="buoc_3").click().run()
    first = [(m.label, m.value) for m in at.metric]
    for i in (5, 7, 1, 3):
        at.button(key=f"buoc_{i}").click().run()
        assert not at.exception, at.exception
    assert [(m.label, m.value) for m in at.metric] == first
    assert len(calls) == 1, calls                      # chỉ chấm một lần cho bệnh nhân đang xem


def test_score_cache_key_follows_package_change(tmp_path):
    from app import cel_page as CP
    (tmp_path / "GSM1").mkdir()
    f = tmp_path / "GSM1" / "stages.json"
    f.write_text("{}")
    before = CP._stamp(tmp_path, "GSM1")
    import os, time
    os.utime(f, (time.time() + 60, time.time() + 60))
    assert CP._stamp(tmp_path, "GSM1") > before       # gói đổi → khoá cache đổi → chấm lại
