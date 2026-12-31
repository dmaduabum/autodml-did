"""Kernels and the bandwidth rule.

K_h(D - d) = K((D - d) / h) / h gives large weight to units with dose near d.
Controls (D = 0) get weight 0 whenever d > h, which holds for the doses we target.
"""

import numpy as np


def epanechnikov(u):
    """Epanechnikov kernel: 0.75 (1 - u^2) on |u| <= 1, else 0 (bounded support)."""
    u = np.asarray(u, dtype=float)
    return np.where(np.abs(u) <= 1.0, 0.75 * (1.0 - u**2), 0.0)


def gaussian(u):
    """Gaussian kernel (unbounded support; Klosin 2021 prefers it to avoid implicit trimming)."""
    u = np.asarray(u, dtype=float)
    return np.exp(-0.5 * u**2) / np.sqrt(2.0 * np.pi)


KERNELS = {"epanechnikov": epanechnikov, "gaussian": gaussian}


def kernel_weights(D, d, h, kernel="epanechnikov"):
    """K_h(D - d) for every unit."""
    return KERNELS[kernel]((np.asarray(D, dtype=float) - d) / h) / h


def bandwidth(D, n=None, c=1.06, rate=-0.25):
    """Undersmoothing rule from Zhang (2025): h = c * sd(positive doses) * n^rate.

    The default rate -1/4 shrinks faster than the MSE-optimal -1/5, so the O(h^2)
    smoothing bias is negligible relative to the standard error.
    """
    D = np.asarray(D, dtype=float)
    n = len(D) if n is None else n
    return c * np.std(D[D > 0]) * n**rate
