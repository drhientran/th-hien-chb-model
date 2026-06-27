"""
05_fairness_audit.py — equalised-odds (true-positive-rate) gaps by sex and age,
with subgroup-specific operating points (Figure 7).
"""
from __future__ import annotations
import numpy as np, importlib, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as prep


def tpr(y, yhat):
    pos = y == 1
    return float((yhat[pos] == 1).mean()) if pos.any() else float("nan")


def gap_by_group(y, p, group, thr_global):
    out = {}
    for g in np.unique(group):
        m = group == g
        out[g] = tpr(y[m], (p[m] >= thr_global).astype(int))
    return out, abs(list(out.values())[0] - list(out.values())[1])


if __name__ == "__main__":
    df = prep.load_cohort()
    if prep.TARGET not in df.columns:
        df[prep.TARGET] = prep.define_label(df)
    d = np.load("analysis/_oof_3marker.npz")
    y = d["y"]; p = d["TH-Hien_(calibrated_RF)"] if "TH-Hien_(calibrated_RF)" in d else d[list(d.keys())[1]]
    thr = 0.5   # >>> AUTHOR INPUT: your Youden / global operating threshold
    sex = df["sex"].to_numpy(); age50 = (df["age"].to_numpy() >= 50).astype(int)
    print("Sex TPRs:", gap_by_group(y, p, sex, thr))
    print("Age TPRs:", gap_by_group(y, p, age50, thr))
