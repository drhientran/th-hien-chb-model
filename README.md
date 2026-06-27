# The TH-Hien Model

**Machine Learning With Quantitative HBsAg and Routine Markers for Active Chronic Hepatitis B: The TH-Hien Model**

A parsimonious, leakage-controlled diagnostic prediction model that classifies *active* hepatitis B e antigen (HBeAg)-negative chronic hepatitis B (CHB) in treatment-naïve adults using three routinely available markers — aspartate aminotransferase (AST), gamma-glutamyl transferase (GGT) and quantitative HBsAg (qHBsAg).

> **Manuscript:** submitted to *World Journal of Hepatology* (Baishideng Publishing Group).
> **Study design:** single-centre, cross-sectional diagnostic prediction-model development with internal validation, reported to TRIPOD+AI and STROBE.
> **Cohort:** N = 244 treatment-naïve HBeAg-negative adults (43 active, 17.6%).
> **Headline result:** pooled out-of-fold AUROC 0.809 (95% CI 0.733–0.886); 0.632+ optimism-corrected AUROC 0.846; calibration slope 1.05; Brier 0.109; rule-out NPV 95.2%.

---

## What this repository contains

```
th-hien-chb-model/
├── README.md                  ← this file
├── LICENSE                    ← MIT (code)
├── CITATION.cff               ← citation metadata (GitHub "Cite this repository")
├── requirements.txt           ← Python dependencies
├── .gitignore                 ← excludes data, secrets, caches
├── data/
│   ├── README.md              ← data-availability statement
│   └── data_dictionary.csv    ← variable definitions, units, roles
├── src/                       ← reusable, validated statistical utilities
│   ├── delong.py              ← fast DeLong test (paired AUROC comparison + 95% CI)
│   ├── shap_ci.py             ← bootstrap 95% CI for mean|SHAP|
│   └── calibration.py         ← calibration slope/intercept, Brier, ICI, DCA net benefit
├── analysis/                  ← pipeline scripts (run in order)
│   ├── 01_preprocess.py
│   ├── 02_nested_cv_tournament.py
│   ├── 03_calibration_dca.py
│   ├── 04_shap_attribution.py
│   ├── 05_fairness_audit.py
│   └── 06_ablation_leakage.py
└── figures/                   ← generated figures (Figures 1–7)
```

The `src/` utilities are complete and validated. The `analysis/` scripts contain the full pipeline structure with the exact methodology described in the manuscript; **insert your data-loading path** at the marked `# >>> AUTHOR INPUT` lines (the raw clinical dataset is not redistributed here — see `data/README.md`).

---

## Methods summary

- **Label (active CHB):** ALT above the sex-specific upper limit of normal **and** HBV DNA ≥ 2000 IU/mL (EASL phase criteria). ALT and HBV DNA and all their derivatives are **excluded from every model** to prevent definitional leakage.
- **Primary model (TH-Hien):** sigmoid-calibrated random forest on {AST, GGT, log10 qHBsAg}; EPV = 14.3.
- **Sensitivity model:** 17 variables (adds ARFI, FIB-4, platelets, age, sex, BMI, comorbidities, HBV duration); EPV = 2.5.
- **Internal validation:** repeated nested cross-validation (10×10), pooled out-of-fold AUROC with DeLong CI; 0.632+ bootstrap optimism correction (B = 1000).
- **Calibration:** slope, intercept, Brier, integrated calibration index, BCa bootstrap (2000 resamples).
- **Clinical utility:** decision-curve analysis (threshold 5–40%; clinically relevant 10–25%).
- **Explainability:** tree-based SHAP with 2000-resample bootstrap 95% CIs.
- **Fairness:** equalised-odds difference across sex and age, with subgroup-specific operating points.

---

## Reproducing the analysis

```bash
# 1. Environment (Python 3.12)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Point the pipeline at your dataset
#    edit the DATA_PATH at the top of analysis/01_preprocess.py

# 3. Run in order
python analysis/01_preprocess.py
python analysis/02_nested_cv_tournament.py     # model tournament + Table 2
python analysis/03_calibration_dca.py          # calibration, Brier, ICI, DCA  -> Figures 5,6
python analysis/04_shap_attribution.py         # SHAP + bootstrap CIs           -> Figure 4
python analysis/05_fairness_audit.py           # equalised-odds gaps            -> Figure 7
python analysis/06_ablation_leakage.py         # ablation + DeLong leakage tests -> Figure 3
```

All randomness is controlled by a single seed set in `analysis/01_preprocess.py` (`RANDOM_STATE`).

---

## Data availability

The raw individual-level clinical data cannot be shared publicly because they contain potentially identifying health information and are governed by the approving ethics committee. A complete **data dictionary** is provided in `data/data_dictionary.csv`. De-identified derived data sufficient to reproduce the reported estimates are available **from the corresponding author on reasonable request, subject to approval by the Ethics Committee in Biomedical Research of Tam Anh General Hospital, Ho Chi Minh City**.

## Ethics

Approved by the Ethics Committee in Biomedical Research of Tam Anh General Hospital, Ho Chi Minh City (Approval No. 39/2025/CN-TAHCM, 22 October 2025).

## Citation

If you use this code, please cite the manuscript (see `CITATION.cff`) and this archived repository (Zenodo DOI to be inserted after release).

## License

Code is released under the MIT License (`LICENSE`). The data dictionary and documentation are released under CC-BY-4.0.
