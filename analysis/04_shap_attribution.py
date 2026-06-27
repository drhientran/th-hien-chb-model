"""
04_shap_attribution.py — tree-based SHAP with bootstrap 95% CIs (Figure 4, item B9).

TreeExplainer is applied to the underlying RandomForest (not the calibration wrapper).
"""
from __future__ import annotations
import numpy as np, importlib, os, sys
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.shap_ci import explain_tree_model, shap_mean_abs_ci
import config as prep

if __name__ == "__main__":
    df = prep.load_cohort()
    if prep.TARGET not in df.columns:
        df[prep.TARGET] = prep.define_label(df)
    X = df[prep.FEATURES_3].to_numpy(float); y = df[prep.TARGET].to_numpy(int)

    scaler = RobustScaler().fit(X); Xs = scaler.transform(X)
    rf = RandomForestClassifier(n_estimators=200, max_features="sqrt",
                                min_samples_leaf=2, class_weight="balanced",
                                random_state=prep.RANDOM_STATE).fit(Xs, y)
    sv = explain_tree_model(rf, Xs)                      # (n, 3)
    res = shap_mean_abs_ci(sv, prep.FEATURES_3, n_boot=prep.N_BOOT, seed=prep.RANDOM_STATE)
    for name, r in res.items():
        print(f"{name:14s} meanABS={r['mean_abs']:.3f} (95%CI {r['ci_low']:.3f}-{r['ci_high']:.3f})")
