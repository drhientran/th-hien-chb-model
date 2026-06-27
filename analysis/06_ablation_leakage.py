"""
06_ablation_leakage.py — feature ablation (Figure 3) and proxy-leakage
sensitivity tests (items B7, B8) via the paired DeLong test.

B7: remove AST from the 3-marker model.
B8: remove FIB-4 from the 17-variable model.
"""
from __future__ import annotations
import numpy as np, importlib, os, sys
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RepeatedStratifiedKFold
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.delong import delong_test, auc_ci
import config as prep


def oof(feats, df, y):
    X = df[feats].to_numpy(float)
    cv = RepeatedStratifiedKFold(n_splits=prep.N_OUTER, n_repeats=prep.N_REPEATS, random_state=prep.RANDOM_STATE)
    s = np.zeros(len(y)); c = np.zeros(len(y))
    for tr, te in cv.split(X, y):
        pipe = Pipeline([("sc", RobustScaler()),
                         ("rf", RandomForestClassifier(n_estimators=200, max_features="sqrt",
                                                       min_samples_leaf=2, class_weight="balanced",
                                                       random_state=prep.RANDOM_STATE))])
        pipe.fit(X[tr], y[tr]); s[te] += pipe.predict_proba(X[te])[:, 1]; c[te] += 1
    return s / np.clip(c, 1, None)


if __name__ == "__main__":
    df = prep.load_cohort()
    if prep.TARGET not in df.columns:
        df[prep.TARGET] = prep.define_label(df)
    y = df[prep.TARGET].to_numpy(int)

    p_full = oof(prep.FEATURES_3, df, y)
    p_noAST = oof([f for f in prep.FEATURES_3 if f != "AST"], df, y)
    d, ci, pv, aucs = delong_test(y, p_full, p_noAST)
    print(f"[B7] full={aucs[0]:.3f} no-AST={aucs[1]:.3f} | dAUROC={d:.3f} (95%CI {ci[0]:.3f}-{ci[1]:.3f}); DeLong P={pv:.3f}")

    p_full17 = oof(prep.FEATURES_17, df, y)
    p_noFIB4 = oof([f for f in prep.FEATURES_17 if f != "FIB4"], df, y)
    d2, ci2, pv2, aucs2 = delong_test(y, p_full17, p_noFIB4)
    print(f"[B8] full17={aucs2[0]:.3f} no-FIB4={aucs2[1]:.3f} | dAUROC={d2:.3f} (95%CI {ci2[0]:.3f}-{ci2[1]:.3f}); DeLong P={pv2:.3f}")
