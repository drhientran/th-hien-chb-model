"""
Fast DeLong test for comparing two correlated ROC AUCs.

Implements the O(n log n) algorithm of Sun & Xu (2014), IEEE Signal Process Lett
21:1389-1393, for the variance/covariance of correlated AUCs (DeLong et al. 1988,
Biometrics 44:837-845). Used for the paired AUROC comparisons and the proxy-leakage
sensitivity analyses (removing AST / FIB-4).

No external dependency beyond numpy and scipy.
"""
from __future__ import annotations
import numpy as np
from scipy import stats


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def delong_var_cov(y_true, *probs):
    """Return (aucs, covariance_matrix) for one or two score vectors.

    Parameters
    ----------
    y_true : array-like of {0,1}, shape (N,)
    *probs : one or two array-likes of predicted scores, each shape (N,)

    Returns
    -------
    aucs : ndarray, shape (k,)
    cov  : ndarray, shape (k, k)  -- variance/covariance of the AUC estimates
    """
    order = (-np.asarray(y_true)).argsort(kind="mergesort")
    label = np.asarray(y_true)[order]
    m = int(label.sum())
    n = len(label) - m
    if m == 0 or n == 0:
        raise ValueError("Both classes must be present.")
    preds = np.vstack([np.asarray(p, dtype=float)[order] for p in probs])  # (k, N)
    k = preds.shape[0]
    pos = preds[:, :m]
    neg = preds[:, m:]
    tx = np.array([_compute_midrank(pos[r]) for r in range(k)])
    ty = np.array([_compute_midrank(neg[r]) for r in range(k)])
    tz = np.array([_compute_midrank(preds[r]) for r in range(k)])
    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1) / 2.0) / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    cov = sx / m + sy / n
    return aucs, np.atleast_2d(cov)


def delong_test(y_true, prob_a, prob_b):
    """Paired DeLong test comparing AUC(prob_a) with AUC(prob_b).

    Returns
    -------
    delta    : float  -- AUC(a) - AUC(b)
    ci       : (low, high) 95% CI for the difference (normal approximation)
    p_value  : float  -- two-sided p-value
    aucs     : ndarray (2,) -- [AUC(a), AUC(b)]
    """
    aucs, cov = delong_var_cov(y_true, prob_a, prob_b)
    delta = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    se = float(np.sqrt(var)) if var > 0 else 0.0
    z = delta / se if se > 0 else 0.0
    p_value = float(2 * stats.norm.sf(abs(z)))
    ci = (delta - 1.96 * se, delta + 1.96 * se)
    return float(delta), ci, p_value, aucs


def auc_ci(y_true, prob, alpha: float = 0.05):
    """Single-AUC DeLong confidence interval."""
    aucs, cov = delong_var_cov(y_true, prob)
    se = float(np.sqrt(cov[0, 0]))
    z = stats.norm.ppf(1 - alpha / 2)
    a = float(aucs[0])
    return a, (max(0.0, a - z * se), min(1.0, a + z * se))


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, 200)
    p_full = np.clip(0.5 * y + rng.normal(0, 0.3, 200), 0, 1)
    p_red = np.clip(0.4 * y + rng.normal(0, 0.3, 200), 0, 1)
    d, ci, pv, aucs = delong_test(y, p_full, p_red)
    print(f"AUC_full={aucs[0]:.3f}  AUC_reduced={aucs[1]:.3f}")
    print(f"deltaAUROC={d:.3f} (95%CI {ci[0]:.3f}-{ci[1]:.3f}); DeLong P={pv:.3f}")
