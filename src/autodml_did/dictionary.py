"""Dictionaries b(X) for the Riesz representer.

Auto-DML approximates the Riesz representer as a linear combination b(X)'rho.
The dictionary only needs to be rich enough to approximate alpha_0(X); it does
not need to be the same learner as the outcome regression.

All transformations (standardization, PCA) are fit on the training folds only
and then applied to the held-out fold, so no information leaks across folds.
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


class Dictionary:
    """Build b(X) = [1, polynomial terms of (standardized, optionally PCA-reduced) X].

    Parameters
    ----------
    kind : {"linear_squares", "poly"}
        "linear_squares": [1, X_j, X_j^2] for every covariate (2p + 1 columns).
            Scales to many covariates.
        "poly": all monomials up to `degree` of the first `n_components`
            principal components (the choice in preliminary.ipynb: 10 PCs, degree 3,
            286 columns).
    degree : int
        Polynomial degree for kind="poly".
    n_components : int or None
        Number of principal components for kind="poly" (None = use all of X).
    """

    def __init__(self, kind="linear_squares", degree=3, n_components=10):
        self.kind, self.degree, self.n_components = kind, degree, n_components

    def fit(self, X):
        self.scaler_ = StandardScaler().fit(X)
        Z = self.scaler_.transform(X)
        if self.kind == "poly":
            self.pca_ = PCA(self.n_components).fit(Z) if self.n_components else None
            Z = self.pca_.transform(Z) if self.pca_ is not None else Z
            self.poly_ = PolynomialFeatures(self.degree, include_bias=False).fit(Z)
            Z = self.poly_.transform(Z)
        elif self.kind == "linear_squares":
            Z = np.hstack([Z, Z**2])
        else:
            raise ValueError("kind must be 'linear_squares' or 'poly'")
        # second standardization so every column is on the same scale for the Lasso
        self.col_scaler_ = StandardScaler().fit(Z)
        return self

    def transform(self, X):
        Z = self.scaler_.transform(X)
        if self.kind == "poly":
            Z = self.pca_.transform(Z) if self.pca_ is not None else Z
            Z = self.poly_.transform(Z)
        else:
            Z = np.hstack([Z, Z**2])
        Z = self.col_scaler_.transform(Z)
        return np.hstack([np.ones((len(Z), 1)), Z])      # intercept first

    def fit_transform(self, X):
        return self.fit(X).transform(X)
