"""Fuzzy c-means and density-peaks clustering (Rodriguez & Laio 2014), plus an
out-of-sample assignment rule shared by all four clustering -> SVM pipelines.

These are the author's own published pipeline families (kumar2024spectral,
kumar2026dpc) plus K-Means and FCM; they are given a fair implementation here and
their scaling limits are measured rather than assumed.
"""
import numpy as np
from scipy.spatial.distance import cdist


def fuzzy_cmeans(X, k, m=2.0, n_iter=100, tol=1e-5, seed=0):
    rng = np.random.default_rng(seed)
    n = len(X)
    U = rng.random((n, k)); U /= U.sum(1, keepdims=True)
    C = None
    for _ in range(n_iter):
        Um = U ** m
        C = (Um.T @ X) / Um.sum(0)[:, None]
        D = cdist(X, C) + 1e-12
        Unew = 1.0 / (D ** (2 / (m - 1)))
        Unew /= Unew.sum(1, keepdims=True)
        if np.abs(Unew - U).max() < tol:
            U = Unew
            break
        U = Unew
    return C, U


def density_peaks(X, k, percent=2.0, seed=0):
    """Density-peaks clustering: local density rho (Gaussian kernel, cutoff from the
    `percent`-th percentile of pairwise distances) and distance delta to the nearest
    point of higher density; the k points with the largest rho*delta become centres."""
    D = cdist(X, X)
    dc = np.percentile(D[np.triu_indices_from(D, 1)], percent)
    rho = np.exp(-(D / dc) ** 2).sum(1) - 1.0
    order = np.argsort(-rho)
    delta = np.full(len(X), np.inf)
    delta[order[0]] = D[order[0]].max()
    for i in range(1, len(order)):
        prev = order[:i]
        delta[order[i]] = D[order[i], prev].min()
    gamma = rho * delta
    centres = np.argsort(-gamma)[:k]
    return X[centres], dict(dc=float(dc), gamma_top=gamma[centres].tolist())


def assign_nearest(X, centres):
    return cdist(X, centres).argmin(1)
