"""01_preprocess.py — sanity check: load cohort, derive label, print cohort summary."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as prep

if __name__ == "__main__":
    df = prep.load_cohort()
    if prep.TARGET not in df.columns:
        df[prep.TARGET] = prep.define_label(df)
    n = len(df); pos = int(df[prep.TARGET].sum())
    print(f"Cohort N={n} | active={pos} ({100*pos/n:.1f}%) | "
          f"EPV(3-marker)={pos/len(prep.FEATURES_3):.1f} EPV(17-var)={pos/len(prep.FEATURES_17):.1f}")
