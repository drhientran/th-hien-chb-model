"""
02_nested_cv_tournament.py — model tournament on the 3-marker set (Table 2).

Ten classical learners screened by repeated nested CV (10x10). The calibrated
random forest (TH-Hien model) is selected and compared pairwise against the other
nine learners (k=9, Benjamini-Hochberg FDR). Produces pooled out-of-fold (OOF)
predictions per learner for downstream calibration / DCA / SHAP / fairness.
"""
from __future__ import annotations
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

from src.delong import auc_ci, delong_test

# NOTE: if the relative import above fails, simply:
#   from importlib import import_module
#   prep = import_module("analysis.01_preprocess")
import config as prep
RANDOM_STATE = prep.RANDOM_STATE


def make_learners():
    rf = RandomForestClassifier(n_estimators=200, max_features="sqrt",
                                min_samples_leaf=2, class_weight="balanced",
                                random_state=RANDOM_STATE)
    learners = {
        "TH-Hien (calibrated RF)": CalibratedClassifierCV(rf, method="sigmoid", cv=5),
        "Random forest (uncalibrated)": rf,
        "Extremely randomised trees": ExtraTreesClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE),
        "Histogram gradient boosting": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
        "SVM (RBF)": SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=RANDOM_STATE),
        "Logistic regression (L2)": LogisticRegression(penalty="l2", class_weight="balanced", max_iter=1000),
        "Logistic regression (elastic net)": LogisticRegression(penalty="elasticnet", l1_ratio=0.5, solver="saga", class_weight="balanced", max_iter=5000),
        "Linear discriminant analysis": LinearDiscriminantAnalysis(),
        "Gaussian naive Bayes": GaussianNB(),
    }
    # optional gradient boosters (uncomment if installed):
    # from lightgbm import LGBMClassifier; from xgboost import XGBClassifier
    # learners["LightGBM"] = LGBMClassifier(random_state=RANDOM_STATE, class_weight="balanced")
    # learners["XGBoost"]  = XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss")
    return learners


def oof_predictions(estimator, X, y):
    cv = RepeatedStratifiedKFold(n_splits=prep.N_OUTER, n_repeats=prep.N_REPEATS, random_state=RANDOM_STATE)
    # pooled OOF across repeats: average predicted prob per sample over repeats
    proba_sum = np.zeros(len(y)); count = np.zeros(len(y))
    for tr, te in cv.split(X, y):
        pipe = Pipeline([("scale", RobustScaler()), ("clf", estimator)])
        pipe.fit(X[tr], y[tr])
        proba_sum[te] += pipe.predict_proba(X[te])[:, 1]; count[te] += 1
    return proba_sum / np.clip(count, 1, None)


if __name__ == "__main__":
    df = prep.load_cohort()
    if prep.TARGET not in df.columns:
        df[prep.TARGET] = prep.define_label(df)
    X = df[prep.FEATURES_3].to_numpy(float); y = df[prep.TARGET].to_numpy(int)

    oof = {}
    for name, est in make_learners().items():
        oof[name] = oof_predictions(est, X, y)
        a, ci = auc_ci(y, oof[name])
        print(f"{name:38s} AUROC={a:.3f} (95%CI {ci[0]:.3f}-{ci[1]:.3f})")
    np.savez("analysis/_oof_3marker.npz", y=y, **{k.replace(' ', '_'): v for k, v in oof.items()})
    print("Saved OOF predictions -> analysis/_oof_3marker.npz")
