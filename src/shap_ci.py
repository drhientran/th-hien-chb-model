"""
Bootstrap 95% confidence intervals for mean absolute SHAP values.

Tree-based SHAP (Lundberg et al. 2017 NeurIPS; 2020 Nat Mach Intell) gives a single
attribution per observation; the uncertainty of the *mean* absolute attribution is
obtained by resampling the out-of-fold observations (B = 2000 by default) and taking
percentile intervals.

IMPORTANT: apply TreeExplainer to the underlying tree model (the RandomForest), NOT
to the probability-calibration wrapper.
"""
from __future__ import annotations
import numpy as np


def shap_mean_abs_ci(shap_values_class1: np.ndarray,
                     feature_names,
                     n_boot: int = 2000,
                     seed: int = 42,
                     ci: float = 95.0):
    """Point estimate and bootstrap CI of mean|SHAP| per feature.

    Parameters
    ----------
    shap_values_class1 : ndarray, shape (n_samples, n_features)
        Per-observation SHAP values for the positive class.
    feature_names : list[str]
    n_boot : int
    seed : int  -- should equal the global RANDOM_STATE for reproducibility
    ci : float  -- central interval width (e.g. 95.0)

    Returns
    -------
    dict: feature -> {"mean_abs": float, "ci_low": float, "ci_high": float}
    """
    sv = np.asarray(shap_values_class1, dtype=float)
    n, p = sv.shape
    point = np.abs(sv).mean(axis=0)
    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, p))
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        boot[b] = np.abs(sv[idx]).mean(axis=0)
    lo_q = (100 - ci) / 2
    hi_q = 100 - lo_q
    lo, hi = np.percentile(boot, [lo_q, hi_q], axis=0)
    out = {}
    for j, name in enumerate(feature_names):
        out[name] = {"mean_abs": float(point[j]),
                     "ci_low": float(lo[j]),
                     "ci_high": float(hi[j])}
    return out


def explain_tree_model(base_tree_model, X):
    """Compute class-1 SHAP values for a fitted tree model.

    Returns ndarray (n_samples, n_features).
    """
    import shap
    explainer = shap.TreeExplainer(base_tree_model)
    sv = explainer.shap_values(X)
    if isinstance(sv, list):          # older API: [class0, class1]
        return np.asarray(sv[1])
    sv = np.asarray(sv)
    if sv.ndim == 3:                  # newer API: (n, p, n_classes)
        return sv[:, :, 1]
    return sv


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    sv = rng.normal(0, 0.1, (244, 3)) + np.array([0.15, 0.14, 0.11])
    res = shap_mean_abs_ci(sv, ["AST", "GGT", "qHBsAg"])
    for k, v in res.items():
        print(f"{k}: {v['mean_abs']:.3f} (95%CI {v['ci_low']:.3f}-{v['ci_high']:.3f})")
