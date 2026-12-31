"""Fast checks of the building blocks. Run with:  pytest -q"""

import numpy as np
import pytest
from scipy.integrate import quad

from autodml_did import estimate_att, run_monte_carlo, simulate_panel, true_att
from autodml_did.dgp import covariate_matrix, true_riesz
from autodml_did.dictionary import Dictionary
from autodml_did.kernels import bandwidth, epanechnikov, gaussian, kernel_weights
from autodml_did.riesz import fit_rho, riesz_moments


def test_dgp_shape_reproducible_and_support():
    a, b = simulate_panel(500, p=20, seed=3), simulate_panel(500, p=20, seed=3)
    assert a.equals(b)
    assert a.shape == (500, 23)
    treated = a.loc[a.ctrl == 0, "D"]
    assert (treated > 0).all() and (treated < 2).all()
    assert (a.loc[a.ctrl == 1, "D"] == 0).all()
    assert 0.4 < a.ctrl.mean() < 0.7
    note = simulate_panel(500, p=20, seed=3, dose="notebook")
    assert note.loc[note.ctrl == 0, "D"].max() < 1.1


def test_true_att():
    assert true_att(0.9) == pytest.approx(-0.405)


@pytest.mark.parametrize("k", [epanechnikov, gaussian])
def test_kernels_integrate_to_one(k):
    assert quad(k, -10, 10)[0] == pytest.approx(1.0, abs=1e-6)


def test_kernel_weights_and_bandwidth():
    D = np.array([0.0, 0.9, 0.95, 2.0])
    K = kernel_weights(D, 0.9, h=0.1)
    assert K[0] == 0 and K[3] == 0 and K[1] == pytest.approx(7.5)
    assert bandwidth(np.r_[np.zeros(5), np.linspace(0.5, 1.5, 95)], n=100) > 0


def test_dictionary_shapes_and_no_leakage():
    X = np.random.default_rng(0).normal(size=(200, 8))
    d1 = Dictionary("linear_squares").fit(X[:100])
    assert d1.transform(X[100:]).shape == (100, 17)
    assert np.allclose(d1.transform(X[:5])[:, 0], 1.0)
    d2 = Dictionary("poly", degree=2, n_components=3).fit(X)
    assert d2.transform(X).shape == (200, 10)        # 1 + 3 + 6


def test_riesz_balances_moments():
    """The Lasso first-order condition: G rho is close to M (approximate balancing)."""
    rng = np.random.default_rng(1)
    n = 4000
    x = rng.normal(size=(n, 3))
    ctrl = (rng.random(n) < 0.5).astype(int)
    K = np.where(ctrl == 1, 0.0, np.exp(0.5 * x[:, 0]) * rng.random(n))
    B = Dictionary("linear_squares").fit_transform(x)
    rho = fit_rho(B, K, ctrl, c1=0.5)
    G, M = riesz_moments(B, K, ctrl)
    assert np.max(np.abs(G @ rho - M)) < 0.1 * np.max(np.abs(M))


def test_autodml_recovers_att_with_good_outcome_model():
    data = simulate_panel(4000, p=10, seed=11)
    out = estimate_att(data, 0.9, learners="lasso", methods=("autodml",), riesz_cv=False)
    row = out.iloc[0]
    assert abs(row["att"] - true_att(0.9)) < 4 * row["se"]
    assert row["ci_low"] < row["att"] < row["ci_high"]


def test_riesz_tracks_truth():
    """Estimated a_hat correlates with the true a_0 on controls."""
    from autodml_did.kernels import kernel_weights as kw
    data = simulate_panel(6000, p=5, seed=5)
    X, D, ctrl = covariate_matrix(data), data.D.to_numpy(), data.ctrl.to_numpy()
    K = kw(D, 0.9, bandwidth(D))
    basis = Dictionary("linear_squares").fit(X)
    a_hat = basis.transform(X) @ fit_rho(basis.transform(X), K, ctrl)
    a_true = true_riesz(X, 0.9)
    on = ctrl == 1
    assert np.corrcoef(a_hat[on], a_true[on])[0, 1] > 0.8


def test_monte_carlo_cache_and_resume(tmp_path):
    cfg = {"n": 600, "p": 5, "learners": "lasso", "methods": ["autodml"], "riesz_cv": False}
    first = run_monte_carlo(cfg, n_reps=2, n_jobs=1, cache_dir=tmp_path, progress=False)
    files = list(tmp_path.rglob("rep_*.pkl"))
    assert len(files) == 2 and len(first) == 2
    again = run_monte_carlo(cfg, n_reps=2, n_jobs=1, cache_dir=tmp_path, progress=False)
    assert again[["att", "se"]].equals(first[["att", "se"]])
