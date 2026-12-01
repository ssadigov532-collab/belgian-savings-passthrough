"""
Step 3c - Robustness check: does the ODE result depend on where the sample starts?

Analysis 1 solves the ODE forward from January 2021. That start date is a choice.
Here we re-estimate (k, alpha, beta) for the savings-account series with four
different start dates (2019-01, 2020-01, 2021-01, 2022-01) and compare the
long-run pass-through beta and the half-life ln2 / k.

If the numbers stay close, the main conclusion ("Belgian savers got about a fifth
of the hikes, with a half-life of about half a year") does not depend on the
start date.

Output:
  results/robustness_start_date.csv

Run:  python src/05_robustness_start_date.py   (after 01 and 02)
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "rates_monthly.csv"
RESULTS = ROOT / "results"

# Reuse the exact same ODE solver and estimator as Analysis 1.
_spec = importlib.util.spec_from_file_location("ode_model", ROOT / "src" / "02_ode_model.py")
ode = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ode)

STARTS = ["2019-01", "2020-01", "2021-01", "2022-01"]
SERIES = {"BE_savings": "Belgium", "DE_savings": "Germany",
          "NL_savings": "Netherlands", "U2_savings": "Euro area"}


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    full = pd.read_csv(DATA, index_col="month")

    rows = []
    for start in STARTS:
        df = full.loc[start:]
        policy = df["ECB_DFR"].to_numpy()
        for col, cname in SERIES.items():
            obs = df[col].to_numpy()
            (k, a, b), _, _, r2, _ = ode.fit(obs, policy)
            rows.append({
                "series": col, "country": cname, "sample_start": start,
                "n_months": len(obs), "k": k,
                "half_life_months": np.log(2) / k,
                "beta_long_run": b, "alpha": a, "R2": r2,
                "adjusts_within_month": bool(k >= ode.K_MAX - 1e-6),
            })

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "robustness_start_date.csv", index=False, float_format="%.4f")

    wide = out.pivot(index="country", columns="sample_start",
                     values=["beta_long_run", "half_life_months"]).round(2)
    print(wide.to_string())


if __name__ == "__main__":
    main()
