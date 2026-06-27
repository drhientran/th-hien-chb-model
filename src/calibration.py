"""
Calibration and clinical-utility metrics.

- calibration slope and intercept (logistic recalibration)
- Brier score
- Integrated Calibration Index (ICI; Austin & Steyerberg 2019, Stat Med 38:4051)
- decision-curve net benefit (Vickers & Elkin 2006)
- BCa bootstrap helper for any scalar metric

Dependencies: numpy, scipy, scikit-learn.
"""
from __future__ import annotations
import numpy as np
from scipy import stats
from sklearn.isotonic import IsotonicRegression


def _logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def calibration_slope_intercept(y_true, prob):
    """Calibration slope (free) and calibration intercept (slope fixed at 1).

    slope:     coefficient of logit(prob) in the logistic fit y ~ a + b*logit(prob)
    intercept: 'calibration-in-the-large' = intercept of y ~ a + 1*logit(prob)
               (slope constrained to 1, logit(prob) entered as an offset).

    Both are obtained by Newton-Raphson on the unpenalised logistic likelihood
    (no external solver, version-stable).
    """
    y = np.asarray(y_true, dtype=float)
    z = _logit(prob)

    # --- free slope + intercept: design = [1, z] ---
    Xd = np.column_stack([np.ones_like(z), z])
    beta = np.zeros(2)
    for _ in range(100):
        eta = Xd @ beta
        mu = 1 / (1 + np.exp(-eta))
        W = mu * (1 - mu)
        grad = Xd.T @ (y - mu)
        H = -(Xd.T * W) @ Xd
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            break
        beta -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    slope = float(beta[1])

    # --- intercept with slope fixed at 1 (offset = z) ---
    a = 0.0
    for _ in range(100):
        eta = a + z
        mu = 1 / (1 + np.exp(-eta))
        grad = np.sum(y - mu)
        hess = -np.sum(mu * (1 - mu))
        if abs(hess) < 1e-12:
            break
        d = grad / hess
        a -= d
        if abs(d) < 1e-10:
            break
    intercept = float(a)
    return slope, intercept


def brier_score(y_true, prob):
    y = np.asarray(y_true, dtype=float)
    return float(np.mean((np.asarray(prob, dtype=float) - y) ** 2))


def integrated_calibration_index(y_true, prob):
    """ICI via isotonic smoothing of observed vs predicted."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(prob, dtype=float)
    iso = IsotonicRegression(out_of_bounds="clip").fit(p, y)
    return float(np.mean(np.abs(iso.predict(p) - p)))


def net_benefit(y_true, prob, threshold):
    """Decision-curve net benefit at a single threshold probability."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    n = len(y)
    pred_pos = p >= threshold
    tp = np.sum(pred_pos & (y == 1))
    fp = np.sum(pred_pos & (y == 0))
    w = threshold / (1 - threshold)
    return float(tp / n - (fp / n) * w)


def net_benefit_curve(y_true, prob, thresholds=None):
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.40, 36)
    model = np.array([net_benefit(y_true, prob, t) for t in thresholds])
    prev = np.mean(np.asarray(y_true, dtype=float))
    treat_all = np.array([prev - (1 - prev) * (t / (1 - t)) for t in thresholds])
    return thresholds, model, treat_all  # treat_none == 0


def bca_bootstrap(y_true, prob, stat_fn, n_boot=2000, seed=42, alpha=0.05):
    """Bias-corrected and accelerated bootstrap CI for stat_fn(y, p)."""
    y = np.asarray(y_true)
    p = np.asarray(prob)
    n = len(y)
    theta_hat = stat_fn(y, p)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[b] = stat_fn(y[idx], p[idx])
    # bias-correction
    z0 = stats.norm.ppf(np.mean(boots < theta_hat))
    # acceleration via jackknife
    jack = np.empty(n)
    for i in range(n):
        m = np.ones(n, dtype=bool)
        m[i] = False
        jack[i] = stat_fn(y[m], p[m])
    jbar = jack.mean()
    num = np.sum((jbar - jack) ** 3)
    den = 6 * (np.sum((jbar - jack) ** 2) ** 1.5)
    acc = num / den if den != 0 else 0.0
    zl, zu = stats.norm.ppf(alpha / 2), stats.norm.ppf(1 - alpha / 2)
    a1 = stats.norm.cdf(z0 + (z0 + zl) / (1 - acc * (z0 + zl)))
    a2 = stats.norm.cdf(z0 + (z0 + zu) / (1 - acc * (z0 + zu)))
    lo, hi = np.percentile(boots, [100 * a1, 100 * a2])
    return float(theta_hat), (float(lo), float(hi))


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, 244)
    p = np.clip(0.3 + 0.4 * y + rng.normal(0, 0.2, 244), 0.01, 0.99)
    s, i = calibration_slope_intercept(y, p)
    print(f"slope={s:.2f}  intercept={i:.2f}  Brier={brier_score(y,p):.3f}  ICI={integrated_calibration_index(y,p):.3f}")
    th, mod, ta = net_benefit_curve(y, p)
    print("net benefit @0.15:", round(net_benefit(y, p, 0.15), 3))
