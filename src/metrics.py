# -*- coding: utf-8 -*-
"""Evaluation metrics: AUC/DeLong, Brier, calibration and threshold operating points."""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score, roc_curve


# ---------------------------------------------------------------------------
# DeLong AUC and paired comparison
# ---------------------------------------------------------------------------
def _compute_midrank(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i + 1
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1)
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T + 1
    return T2


def _fast_delong(pred_sorted: np.ndarray, m: int):
    n = pred_sorted.shape[1]
    n_neg = n - m
    k = pred_sorted.shape[0]
    tx = np.empty((k, m))
    ty = np.empty((k, n_neg))
    tz = np.empty((k, n))
    for r in range(k):
        tx[r, :] = _compute_midrank(pred_sorted[r, :m])
        ty[r, :] = _compute_midrank(pred_sorted[r, m:])
        tz[r, :] = _compute_midrank(pred_sorted[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n_neg - (m + 1.0) / 2.0 / n_neg
    v01 = (tz[:, :m] - tx) / n_neg
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.atleast_2d(np.cov(v01))
    sy = np.atleast_2d(np.cov(v10))
    cov = sx / m + sy / n_neg
    return aucs, cov, v01, v10


def delong_auc(y: np.ndarray, p: np.ndarray, level: float = 0.95) -> dict:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    order = np.argsort(-y, kind="mergesort")
    pred = p[order][None, :]
    m = int(y.sum())
    aucs, cov, _, _ = _fast_delong(pred, m)
    se = float(np.sqrt(max(cov[0, 0], 0)))
    zc = stats.norm.ppf(1 - (1 - level) / 2)
    return {"auc": float(aucs[0]), "se": se, "ci_low": float(aucs[0] - zc * se),
            "ci_high": float(aucs[0] + zc * se)}


def delong_paired(y: np.ndarray, p1: np.ndarray, p2: np.ndarray, level: float = 0.95) -> dict:
    """Paired DeLong test for AUC(p1) - AUC(p2)."""
    y = np.asarray(y, dtype=int)
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    order = np.argsort(-y, kind="mergesort")
    pred = np.vstack([p1[order], p2[order]])
    m = int(y.sum())
    aucs, cov, _, _ = _fast_delong(pred, m)
    diff = float(aucs[0] - aucs[1])
    se = float(np.sqrt(max(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1], 1e-12)))
    z = diff / se
    pval = float(2 * stats.norm.sf(abs(z)))
    zc = stats.norm.ppf(1 - (1 - level) / 2)
    return {"diff": diff, "se": se, "z": z, "p": pval,
            "ci_low": diff - zc * se, "ci_high": diff + zc * se,
            "auc1": float(aucs[0]), "auc2": float(aucs[1])}


# ---------------------------------------------------------------------------
# Brier score and calibration
# ---------------------------------------------------------------------------
def brier(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return float(np.mean((p - y) ** 2))


def brier_skill(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    p0 = y.mean()
    null = float(np.mean((p0 - y) ** 2))
    return float(1 - brier(y, p) / null) if null > 0 else float("nan")


def _fit_logit_simple(X: np.ndarray, y: np.ndarray, ridge: float = 1e-8,
                      max_iter: int = 100, tol: float = 1e-9) -> dict:
    """Small Newton/IRLS logistic fit used only for calibration intercept/slope."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, p = X.shape
    b = np.zeros(p)
    if np.all(X[:, 0] == 1):
        b[0] = logit(np.clip(y.mean(), 1e-4, 1 - 1e-4))
    penalty = np.ones(p)
    penalty[0] = 0.0
    for _ in range(max_iter):
        mu = expit(X @ b)
        W = np.clip(mu * (1 - mu), 1e-9, None)
        grad = X.T @ (y - mu) - ridge * b * penalty
        H = (X * W[:, None]).T @ X + ridge * np.diag(penalty)
        step = np.linalg.solve(H, grad)
        b = b + step
        if np.max(np.abs(step)) < tol:
            break
    mu = expit(X @ b)
    return {"beta": b, "fitted": mu}


def calibration_intercept_slope(y: np.ndarray, p: np.ndarray) -> dict:
    """Calibration-in-the-large (slope fixed at 1) and calibration slope."""
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    lp = logit(p)
    n = len(y)
    # intercept, slope fixed to 1: logistic model with offset lp, no covariates
    # equivalent to fitting a constant on the logit scale with offset.
    b0 = logit(np.clip(y.mean(), 1e-4, 1 - 1e-4))
    for _ in range(100):
        mu = expit(b0 + lp)
        grad = np.sum(y - mu)
        hess = np.sum(mu * (1 - mu))
        step = grad / max(hess, 1e-9)
        b0 += step
        if abs(step) < 1e-9:
            break
    fit_s = _fit_logit_simple(np.column_stack([np.ones(n), lp]), y)
    return {
        "calibration_intercept": float(b0),
        "calibration_slope": float(fit_s["beta"][1]),
        "calibration_slope_intercept": float(fit_s["beta"][0]),
    }


# ---------------------------------------------------------------------------
# Thresholds and classification metrics
# ---------------------------------------------------------------------------
def wilson_ci(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    z = stats.norm.ppf(1 - (1 - level) / 2)
    p = k / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return (float(centre - half), float(centre + half))


def youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, thresholds = roc_curve(y, p)
    j = tpr - fpr
    idx = int(np.argmax(j))
    return float(thresholds[idx])


def classification_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y, dtype=int)
    pred = (np.asarray(p, dtype=float) >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    ppv = tp / (tp + fp) if (tp + fp) else float("nan")
    npv = tn / (tn + fn) if (tn + fn) else float("nan")
    return {"threshold": float(threshold), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "sensitivity": float(sens), "specificity": float(spec),
            "ppv": float(ppv), "npv": float(npv),
            "flag_rate": float((tp + fp) / len(y))}


def evaluate_predictions(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    auc = delong_auc(y, p)
    return {
        "auc": auc["auc"], "auc_ci_low": auc["ci_low"], "auc_ci_high": auc["ci_high"],
        "brier": brier(y, p), "brier_skill": brier_skill(y, p),
        **calibration_intercept_slope(y, p),
        **classification_metrics(y, p, threshold),
    }
