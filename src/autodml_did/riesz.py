"""Riesz representer by minimum-distance Lasso (the "auto" in Auto-DML).

Intuition
---------
Zhang's debiasing term reweights control units by
    a_0(X) = f_h(d | X) / P(D = 0 | X),
which DML gets by estimating a conditional density and a propensity score and
then dividing one by the other. Dividing by an estimated propensity is unstable
when P(D = 0 | X) is small. Auto-DML instead learns a_0(X) directly, as the
function that makes controls *look like* units with dose near d (a balancing
problem), without ever estimating or inverting a propensity score.

Technically
-----------
Approximate a_0(X) by b(X)'rho. Because E[1{D=0} a_0(X) b(X)] = E[K_h(D-d) b(X)],
the population least-squares problem min_rho E[1{D=0} (a_0(X) - b(X)'rho)^2]
only needs observable moments:

    rho_hat = argmin_rho  rho'G rho - 2 rho'M + 2 r_L sum_j psi_j |rho_j|
    G = E_n[1{D=0} b(X) b(X)'],     M = E_n[K_h(D-d) b(X)].

This is the localized form of Chernozhukov, Newey & Singh (2022), in the spirit
of Klosin (2021): the dictionary contains functions of X only, and the kernel
and control indicator enter through M and G rather than as extra columns.

The penalty follows the iterative procedure in Chernozhukov, Newey & Singh (2022,
Appendix A.1): r_L = c1 / sqrt(n) * Phi^{-1}(1 - c2 / (2p)) with data-driven
loadings psi_j, and c1 optionally chosen by cross-validating the Riesz loss.
"""

import numpy as np
from scipy.stats import norm
from sklearn.linear_model import Lasso
from sklearn.model_selection import KFold


def riesz_moments(B, K, ctrl):
    """G = E_n[ctrl b b'] and M = E_n[K b] for dictionary matrix B (n x p)."""
    n = len(B)
    Bc = B[ctrl == 1]
    return Bc.T @ Bc / n, B.T @ K / n


def riesz_loss(B, K, ctrl, rho):
    """Out-of-sample Riesz loss E_n[-2 K a(X) + ctrl a(X)^2] with a(X) = b(X)'rho.

    It equals E[ctrl (a - a_0)^2] minus a constant, so smaller is better.
    """
    a = B @ rho
    return np.mean(-2.0 * K * a + ctrl * a**2)


class _QuadraticLasso:
    """Solve min_rho rho'G rho - 2 rho'M + 2 r sum_j w_j |rho_j| with sklearn's fast Lasso.

    Write G = A'A (eigendecomposition) and y = A^{-T} M, so the objective equals
    ||y - A rho||^2 - ||y||^2 + penalty: an ordinary Lasso with p "rows". A tiny
    ridge keeps A invertible when G is near-singular.
    """

    def __init__(self, G, M, ridge=1e-6):
        vals, vecs = np.linalg.eigh(G + ridge * np.eye(len(G)))
        root = np.sqrt(np.clip(vals, ridge, None))
        self.A = root[:, None] * vecs.T           # A'A = G (+ ridge)
        self.y = (vecs.T @ M) / root               # A' y = M
        self.p = len(M)
        self._lasso = Lasso(fit_intercept=False, warm_start=True, max_iter=20000, tol=1e-7)

    def solve(self, r, weights, start=None):
        # rescale columns so a weighted L1 penalty becomes a plain one
        A_w = self.A / weights
        self._lasso.set_params(alpha=r / self.p)
        if start is not None:
            self._lasso.coef_ = start * weights
        self._lasso.fit(A_w, self.y)
        return self._lasso.coef_ / weights


def fit_rho(B, K, ctrl, c1=1.0, c2=0.1, c3=0.1, max_iter=10, tol=1e-6, low_dim=None):
    """Iterative-penalty Riesz Lasso (Chernozhukov, Newey & Singh 2022, App. A.1.1).

    Parameters
    ----------
    B : (n, p) dictionary matrix with the intercept in column 0.
    K : (n,) kernel weights K_h(D - d).
    ctrl : (n,) control indicator 1{D = 0}.
    c1, c2, c3 : penalty constants; c1 scales r_L, c3 shrinks the intercept's loading.

    Returns
    -------
    rho : (p,) coefficients, so that a_hat(X) = b(X)'rho.
    """
    n, p = B.shape
    G, M = riesz_moments(B, K, ctrl)
    solver = _QuadraticLasso(G, M)

    # 1. initialize with a small sub-dictionary (unpenalized least squares)
    k = low_dim or max(2, p // 40)
    rho = np.zeros(p)
    rho[:k] = np.linalg.lstsq(G[:k, :k], M[:k], rcond=None)[0]

    r = c1 / np.sqrt(n) * norm.ppf(1.0 - c2 / (2.0 * p))
    for _ in range(max_iter):
        # 2. penalty loadings: sd of each moment's per-observation score (+0.2 for stability)
        a = B @ rho
        scores = (ctrl * a)[:, None] * B - K[:, None] * B
        loadings = np.sqrt(np.mean(scores**2, axis=0)) + 0.2
        loadings[0] *= c3
        new = solver.solve(r, loadings, start=rho)
        if np.max(np.abs(new - rho)) < tol:
            rho = new
            break
        rho = new
    return rho


def fit_rho_cv(B, K, ctrl, c1_grid=(1.25, 1.0, 0.75, 0.5), n_folds=5, seed=0, **kwargs):
    """Choose c1 by cross-validating the Riesz loss (CNS 2022, App. A.1.2), then refit.

    Returns
    -------
    rho : (p,) coefficients fitted on all of B with the chosen c1.
    best_c1 : float
    """
    folds = list(KFold(n_folds, shuffle=True, random_state=seed).split(B))
    losses = []
    for c1 in c1_grid:
        loss = 0.0
        for tr, te in folds:
            rho = fit_rho(B[tr], K[tr], ctrl[tr], c1=c1, **kwargs)
            loss += riesz_loss(B[te], K[te], ctrl[te], rho) * len(te)
        losses.append(loss / len(B))
    best_c1 = c1_grid[int(np.argmin(losses))]
    return fit_rho(B, K, ctrl, c1=best_c1, **kwargs), best_c1
