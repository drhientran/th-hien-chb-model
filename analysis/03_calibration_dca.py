"""
03_calibration_dca.py — calibration (slope, intercept, Brier, ICI) and
decision-curve analysis for the TH-Hien model (Figures 5 & 6, Table 3 calibration row).

Fills manuscript items: calibration intercept (+BCa CI) and ICI (the two numbers
currently missing from Results), plus the DCA net-benefit curve.
"""
from __future__ import annotations
import numpy as np, importlib, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.calibration import (calibration_slope_intercept, brier_score,
                             integrated_calibration_index, net_benefit_curve,
                             bca_bootstrap)
import config as prep

if __name__ == "__main__":
    d = np.load("analysis/_oof_3marker.npz")
    y = d["y"]; p = d["TH-Hien_(calibrated_RF)"] if "TH-Hien_(calibrated_RF)" in d else d[list(d.keys())[1]]

    slope, intercept = calibration_slope_intercept(y, p)
    _, slope_ci = bca_bootstrap(y, p, lambda yy, pp: calibration_slope_intercept(yy, pp)[0],
                                n_boot=prep.N_BOOT, seed=prep.RANDOM_STATE)
    _, int_ci = bca_bootstrap(y, p, lambda yy, pp: calibration_slope_intercept(yy, pp)[1],
                              n_boot=prep.N_BOOT, seed=prep.RANDOM_STATE)
    brier = brier_score(y, p)
    ici = integrated_calibration_index(y, p)

    print(f"Calibration slope     = {slope:.2f} (95%CI {slope_ci[0]:.2f}-{slope_ci[1]:.2f})")
    print(f"Calibration intercept = {intercept:.2f} (95%CI {int_ci[0]:.2f}-{int_ci[1]:.2f})  <-- item B-C")
    print(f"Brier score           = {brier:.3f}")
    print(f"ICI                   = {ici:.3f}                                      <-- item B-C")

    th, nb_model, nb_all = net_benefit_curve(y, p)
    core = (th >= 0.10) & (th <= 0.25)
    print(f"DCA net benefit over 10-25%: min={nb_model[core].min():+.3f}")
