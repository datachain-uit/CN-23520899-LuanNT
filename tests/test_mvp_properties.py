"""Kiểm chứng các tính chất M1–M6 của MVP (QĐ337; Review 04/12 Mục 5.5, Bảng 6) trên dữ liệu tổng hợp nhỏ.

Đây chỉ là mã kiểm thử: không sửa survey_v2/ hay scripts/. Mỗi test ứng với một mệnh đề của mục "Tính chất của phương pháp"
(Chương 4 khoá luận; chứng minh đầy đủ ở Phụ lục C):

M1 đổi thang      — nghiệm L1-LR trên X/w, đổi về β = β̃/w, thoả điều kiện KKT của bài toán L1 có trọng số trên X.
M2 lồng nhau      — γ = 0 cho w_j = 1, lưới C mặc định, và panel trùng L1-LR không trọng số trên cùng các cột.
M3 vào đường hệ số — với lớp cân bằng, β = 0 khi và chỉ khi C ≤ C_min = min_j 4 w_j / (n |d_j|); gen đầu tiên vào đường là
                    gen làm cực đại |d_j| (π_j + ε)^γ.
M4 đúng k gen     — với mọi γ và mọi k của lưới (kể cả k vượt mức bão hoà của L1), |S_k| = k, số lần khớp ≤ |lưới| + 6·|K|.
M5 không phụ thuộc Te_T — thay Te_T bằng nhiễu không làm đổi panel, γ được chọn hay đường γ; chỉ AUROC trên Te_T đổi.
M6 chi phí        — mỗi L_T cần (1 + |F|)·|Γ| đường L1 với γ > 0 (18 khi n_min ≤ 10, 48 khi lớn hơn), mỗi đường 26 + e_γ lần khớp,
                    e_γ = ⌈γ·log10(1/ε)/0,2⌉ ∈ {4, 7, 14}.
"""

from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from survey_v2 import config as C  # noqa: E402
from survey_v2 import methods as M  # noqa: E402
from survey_v2 import mvp  # noqa: E402
from survey_v2.mvp import (BASE_C_GRID, C_GRID_MAX_LOG_STEP, PI_EPSILON, penalty_weights, select_weighted,  # noqa: E402
                           weighted_c_grid)

GAMMAS_POS = (0.5, 1.0, 2.0)
K_GRID = (2, 3, 4, 5, 10)


def _data(n_per: int = 10, p: int = 30, seed: int = 0, n_inf: int = 6, effect: float = 1.2):
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1], n_per)
    X = rng.normal(size=(2 * n_per, p))
    X[y == 1, :n_inf] += effect * np.linspace(1.0, 0.4, n_inf)
    return X, y


def _z(X):
    mu, sd = M.zscore_fit(X)
    return M.zscore_apply(X, mu, sd)


def _fit(Xs, y, c, seed=0):
    m = M._l1_factory(seed)(c)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(Xs, y)
    return float(m.intercept_[0]), np.ravel(m.coef_).copy()


def _grad(Xz, y, b, beta):
    """∂/∂β_j của Σ_i c_{y_i} log-loss_i, với c_y = n / (2 n_y) như class_weight="balanced"."""
    n = len(y)
    c = np.where(y == 1, n / (2 * np.sum(y == 1)), n / (2 * np.sum(y == 0)))
    p = 1.0 / (1.0 + np.exp(-(Xz @ beta + b)))
    return Xz.T @ (c * (p - y))


# ----------------------------------------------------------------------------------------------------------- M1
@pytest.mark.parametrize("gamma", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("c", [0.3, 1.0, 5.0])
def test_m1_rescaled_solution_satisfies_weighted_kkt(gamma, c):
    X, y = _data(seed=1)
    Xz = _z(X)
    pi = np.random.default_rng(7).uniform(0, 1, X.shape[1])
    w = penalty_weights(pi, gamma)
    m = M._l1_factory(0)(c)
    m.set_params(tol=1e-12, max_iter=100000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(Xz / w, y)
    b, beta_t = float(m.intercept_[0]), np.ravel(m.coef_)
    beta = beta_t / w                                                     # β_j = β̃_j / w_j
    g = c * _grad(Xz, y, b, beta)                                         # liblinear: Σ|β̃| + C Σ c_y loss
    on, off = beta != 0, beta == 0
    assert on.any()
    # KKT của bài toán có trọng số trên X: C g_j = −w_j sign(β_j) khi β_j ≠ 0; |C g_j| ≤ w_j khi β_j = 0
    np.testing.assert_allclose(g[on], -w[on] * np.sign(beta[on]), rtol=1e-4, atol=1e-6)
    assert np.all(np.abs(g[off]) <= w[off] * (1 + 1e-4) + 1e-6)
    assert np.array_equal(np.flatnonzero(beta), np.flatnonzero(beta_t))   # cùng tập gen


# ----------------------------------------------------------------------------------------------------------- M2
def test_m2_gamma_zero_is_unweighted_l1_on_same_columns():
    X, y = _data(seed=2)
    pi = np.random.default_rng(3).uniform(0, 1, X.shape[1])
    assert np.all(penalty_weights(pi, 0.0) == 1.0)
    assert np.array_equal(weighted_c_grid(penalty_weights(pi, 0.0)), BASE_C_GRID)
    seed = 11
    mvp0 = select_weighted(X, y, pi, 0.0, list(K_GRID), seed)                       # MVP với γ = 0, π bất kỳ
    flat = M.select_sparse_exact_k(_z(X), y, list(K_GRID), "l1_lr", seed=seed)    # L1-LR không trọng số (target-only / TO_nguồn)
    for k in K_GRID:
        assert np.array_equal(mvp0.panels[k], flat.panels[k]), k
        assert mvp0.info["C"][k] == flat.info["C"][k]


# ----------------------------------------------------------------------------------------------------------- M3
def _c_min(Xz, y, w):
    d = Xz[y == 1].mean(0) - Xz[y == 0].mean(0)
    ratio = 4 * w / (len(y) * np.abs(d))
    return float(ratio.min()), d, ratio


@pytest.mark.parametrize("gamma", [0.0, 1.0, 2.0])
def test_m3_entry_condition_and_first_gene(gamma):
    X, y = _data(seed=4, p=12)
    Xz = _z(X)
    d = Xz[y == 1].mean(0) - Xz[y == 0].mean(0)
    pi = np.full(X.shape[1], 0.1)
    pi[int(np.argsort(-np.abs(d))[3])] = 1.0          # gen thứ tư theo |d_j| có π lớn: với γ đủ lớn, nó vào trước
    w = penalty_weights(pi, gamma)
    c_min, d, ratio = _c_min(Xz, y, w)
    first = int(np.argmin(ratio))
    assert first == int(np.argmax(np.abs(d) * (pi + PI_EPSILON) ** gamma))
    second = np.partition(ratio, 1)[1]
    assert second > c_min * 1.05                       # dữ liệu có khoảng cách đủ để kiểm gen đầu tiên
    _, below = _fit(Xz / w, y, c_min * (1 - 1e-3))
    assert np.all(below == 0)
    _, above = _fit(Xz / w, y, c_min * 1.02)
    assert np.flatnonzero(above).tolist() == [first]
    if gamma == 2.0:
        assert first != int(np.argmax(np.abs(d)))     # trọng số đổi thứ tự vào đường so với γ = 0


def test_m3_holds_for_balanced_weights_with_unequal_classes():
    rng = np.random.default_rng(5)
    y = np.r_[np.zeros(8, int), np.ones(14, int)]
    X = rng.normal(size=(len(y), 10)); X[y == 1, :3] += 1.0
    Xz = _z(X)
    # với lớp lệch, class_weight="balanced" vẫn cho p_0 = 1/2 tại β = 0; g_j = −(n/4)·d_j
    d = Xz[y == 1].mean(0) - Xz[y == 0].mean(0)
    np.testing.assert_allclose(_grad(Xz, y, 0.0, np.zeros(Xz.shape[1])), -(len(y) / 4) * d, rtol=1e-12, atol=1e-12)
    c_min, _, _ = _c_min(Xz, y, np.ones(Xz.shape[1]))
    assert np.all(_fit(Xz, y, c_min * (1 - 1e-3))[1] == 0)
    assert np.any(_fit(Xz, y, c_min * 1.05)[1] != 0)


# ----------------------------------------------------------------------------------------------------------- M4
@pytest.mark.parametrize("gamma", [0.0, 0.5, 1.0, 2.0])
def test_m4_exactly_k_genes_and_bounded_fits(gamma, monkeypatch):
    X, y = _data(seed=6, n_per=6, p=40)                      # n = 12: k = 10 và k = 25 buộc L1 bão hoà, F-test bổ sung
    pi = np.random.default_rng(8).uniform(0, 1, X.shape[1]); pi[0] = 0.0
    ks = list(K_GRID) + [25]
    calls = []
    orig = M._l1_factory
    monkeypatch.setattr(M, "_l1_factory", lambda seed: (lambda c: (calls.append(c), orig(seed)(c))[1]))
    sel = select_weighted(X, y, pi, gamma, ks, seed=3)
    grid = weighted_c_grid(penalty_weights(pi, gamma))
    for k in ks:
        panel = np.asarray(sel.panels[k])
        assert len(panel) == k and len(set(panel.tolist())) == k and panel.min() >= 0 and panel.max() < X.shape[1]
    assert len(calls) <= len(grid) + 6 * len(ks)
    assert any(sel.info["n_filled"][k] > 0 for k in ks)       # nhánh bổ sung bằng F-test được kiểm thật


# ----------------------------------------------------------------------------------------------------------- M5
@pytest.fixture(scope="module")
def run_rq2():
    mp = pytest.MonkeyPatch()
    mp.setenv("KLTN_ALLOW_UNPUSHED", "1")
    mp.setenv("KLTN_ALLOW_UNTRACKED", "1")
    sys.path.insert(0, str(REPO / "scripts"))
    import importlib
    mod = importlib.import_module("scripts.run_rq2_mvp")
    yield mod
    mp.undo()


def _toy_context(seed=9, n_per=30, p=150, n_pre=80):
    rng = np.random.default_rng(seed)
    yt = np.repeat([0, 1], n_per)
    Xt = rng.normal(size=(2 * n_per, p)); Xt[yt == 1, :8] += 1.0
    genes = np.array([f"G{j:04d}" for j in range(p)])
    pre = np.sort(rng.choice(p, n_pre, replace=False))
    pre = np.unique(np.r_[pre, np.arange(8)])[:n_pre]
    ids = np.array([f"S{i:03d}" for i in range(2 * n_per)])
    ctx = SimpleNamespace(genes=genes, Xt=Xt, yt=yt, pre=pre)
    ds = SimpleNamespace(name="toy", sample_ids=ids)
    pi = rng.uniform(0, 1, len(pre)); pi[:4] = 0.9
    train = np.r_[np.flatnonzero(yt == 0)[:5], np.flatnonzero(yt == 1)[:5]]
    test = np.setdiff1d(np.arange(2 * n_per), train)
    return ctx, ds, pi, ids[train], ids[test], test


def test_m5_panel_does_not_depend_on_test_set(run_rq2):
    ctx, ds, pi, train_ids, test_ids, te = _toy_context()
    args = dict(k_list=[2, 5], gammas=list(run_rq2.GAMMA_GRID), done_fixed=set(), done_cv=set(), done_arms=set(), prefilter=40,
                save_scores=True, gamma_rule="cv", arms=["mvp"])
    rows_a, genes_a, scores_a, path_a = run_rq2.run_arms(ctx, ds, 0, pi, 0, 42, 0, "5", train_ids, test_ids, **args)
    noisy = SimpleNamespace(**vars(ctx))
    noisy.Xt = ctx.Xt.copy()
    noisy.Xt[te] = np.random.default_rng(123).normal(size=(len(te), ctx.Xt.shape[1])) * 5.0       # Te_T thành nhiễu
    rows_b, genes_b, scores_b, path_b = run_rq2.run_arms(noisy, ds, 0, pi, 0, 42, 0, "5", train_ids, test_ids, **args)

    def panels(gene_rows):
        return sorted((r["gamma"], r["prefilter_space"], r["k"], r.get("rank", 0), r["gene"]) for r in gene_rows)

    assert genes_a and panels(genes_a) == panels(genes_b)
    key = lambda r: (r["gamma"], r["prefilter_space"], r["k"], r["gamma_rule"])
    assert {key(r): (r["gamma"], r["n_selected"]) for r in rows_a} == {key(r): (r["gamma"], r["n_selected"]) for r in rows_b}
    strip = lambda rows: [{k: v for k, v in r.items()} for r in rows]
    assert strip(path_a) == strip(path_b)                                                       # đường γ chỉ đọc L_T
    assert any(abs(a["auroc"] - b["auroc"]) > 1e-6 for a, b in zip(rows_a, rows_b))             # Te_T có được dùng để đánh giá


# ----------------------------------------------------------------------------------------------------------- M6
@pytest.mark.parametrize("gamma,e", [(0.5, 4), (1.0, 7), (2.0, 14)])
def test_m6_grid_extension(gamma, e):
    assert e == math.ceil(gamma * math.log10(1 / PI_EPSILON) / C_GRID_MAX_LOG_STEP)
    pi = np.r_[0.0, np.linspace(0.1, 1.0, 9)]                 # có gen π = 0 nên max w_j = ε^(−γ)
    assert len(weighted_c_grid(penalty_weights(pi, gamma))) == len(BASE_C_GRID) + e == 26 + e


@pytest.mark.parametrize("n_per,n_parts,total", [(5, 5, 18), (20, 15, 48)])
def test_m6_number_of_l1_paths_per_training_set(n_per, n_parts, total, monkeypatch):
    X, y = _data(seed=10, n_per=n_per, p=40)
    pi = np.r_[0.0, np.random.default_rng(2).uniform(0, 1, X.shape[1] - 1)]
    pre = np.arange(X.shape[1])
    grids = []
    orig = M._coef_path
    monkeypatch.setattr(M, "_coef_path", lambda f, Xm, ym, g: (grids.append(len(g)), orig(f, Xm, ym, g))[1])
    mvp.gamma_path(X, y, pi, pre, GAMMAS_POS, [2, 5], prefilter=30, seed=1)        # |F| đường cho mỗi γ
    assert len(mvp.inner_splits(y, 1)) == n_parts
    for g in GAMMAS_POS:                                                           # một đường trên toàn bộ L_T cho mỗi γ
        select_weighted(X, y, pi, g, [2, 5], seed=1)
    assert len(grids) == (1 + n_parts) * len(GAMMAS_POS) == total
    expected = {26 + math.ceil(g * math.log10(1 / PI_EPSILON) / C_GRID_MAX_LOG_STEP) for g in GAMMAS_POS}
    assert set(grids) == expected
    assert C.SMALL_N_T_MAX == 10
