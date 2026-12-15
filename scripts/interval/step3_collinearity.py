"""Pooled correlations and VIF diagnostics. Repeated observations within provinces limit inference from nominal p-values."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

DEFAULT_DIR = Path("outputs/interval")
DEFAULT_INPUT = DEFAULT_DIR / "Step2_Master_31province_5period_panel.csv"

FIELDS = {
    "DPC1_per_year": "dSSN",
    "DPC2_per_year": "dGM",
    "DPC3_per_year": "dIPLG",
    "DPC4_per_year": "dRW",
    "GCR_pp_per_year": "GCR",
    "LCR_pp_per_year": "LCR",
}
PCS = list(FIELDS)[:4]
FULL = list(FIELDS)


def read_panel(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Second-step panel file not found: {path}")
    df = pd.read_csv(path, encoding="utf-8-sig")
    required = ["Province", "StartYear", "EndYear", *FULL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing Step2 fields: {missing}; actual columns: {list(df.columns)}")
    if df.duplicated(["Province", "StartYear", "EndYear"]).any():
        raise ValueError("Duplicate province-period records in Step2 panel")
    for c in ["StartYear", "EndYear", *FULL]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if df[required[1:]].isna().any().any() or not np.isfinite(df[FULL].to_numpy(float)).all():
        raise ValueError("Missing/non-finite values in core fields: inspect Step2_Master")
    if (df.EndYear <= df.StartYear).any():
        raise ValueError("EndYear must be later than StartYear")
    expected = {(2000, 2005), (2005, 2010), (2010, 2015), (2015, 2020), (2020, 2023)}
    if set(zip(df.StartYear.astype(int), df.EndYear.astype(int))) != expected:
        raise ValueError("Unexpected analysis intervals: expected five specified periods")
    if len(df) != 155 or df.Province.nunique() != 31:
        raise ValueError(f"Expected 155 records / 31 provinces; got {len(df)} / {df.Province.nunique()}")
    if (df[["GCR_pp_per_year", "LCR_pp_per_year"]] < -1e-10).any().any():
        raise ValueError("Physical gain/loss rates should be nonnegative")
    return df


def correlation_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for a, b in combinations(FULL, 2):
        x = df[a].to_numpy(float)
        y = df[b].to_numpy(float)
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            raise ValueError(f"Cannot calculate correlations for constant field: {a} or {b}")
        pr = pearsonr(x, y)
        sr = spearmanr(x, y)
        focus = (a in PCS and b in FULL[4:]) or (b in PCS and a in FULL[4:])
        rows.append(
            {
                "Group": "CACD_vs_PCA" if focus else "Other_predictor_pairs",
                "Variable_1": FIELDS[a],
                "Variable_2": FIELDS[b],
                "Pearson_r": float(pr.statistic),
                "Pearson_p_nominal": float(pr.pvalue),
                "Spearman_rho": float(sr.statistic),
                "Spearman_p_nominal": float(sr.pvalue),
                "Absolute_Pearson_r": abs(float(pr.statistic)),
                "Pairwise_abs_r_ge_0p8": bool(abs(pr.statistic) >= 0.8),
                "N": len(df),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(["Group", "Variable_1", "Variable_2"], ascending=[True, True, True])
        .reset_index(drop=True)
    )


def vif_table(df: pd.DataFrame, cols: list[str], model: str) -> pd.DataFrame:
    x = df[cols].to_numpy(float)
    std = x.std(axis=0, ddof=1)
    if (std <= 1e-12).any():
        bad = [FIELDS[c] for c, s in zip(cols, std) if s <= 1e-12]
        raise ValueError(f"Constant predictors in {model}: {bad}")
    z = (x - x.mean(axis=0)) / std
    cond = float(np.linalg.cond(z))
    rank = int(np.linalg.matrix_rank(z))
    rows = []
    for j, c in enumerate(cols):
        y = z[:, j]
        other = np.delete(z, j, axis=1)
        beta, *_ = np.linalg.lstsq(other, y, rcond=None)
        r2 = float(1 - np.sum((y - other @ beta) ** 2) / np.sum(y**2))
        r2 = max(0.0, min(1.0, r2))
        vif = float(1 / (1 - r2)) if r2 < 1 - 1e-12 else float("inf")
        rows.append(
            {
                "Model": model,
                "Variable": FIELDS[c],
                "VIF": vif,
                "Tolerance": 1 / vif if np.isfinite(vif) else 0.0,
                "R2_regressed_on_other_predictors": r2,
                "VIF_ge_5": bool(vif >= 5),
                "VIF_ge_10": bool(vif >= 10),
                "Standardized_design_condition_number": cond,
                "Predictor_matrix_rank": rank,
                "Number_of_predictors": len(cols),
                "N": len(df),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step3 correlation & global multicollinearity only")
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="Step2 main analysis panel CSV")
    parser.add_argument(
        "--outdir", default=str(DEFAULT_DIR), help="Directory for only two output CSV tables"
    )
    args = parser.parse_args()
    source = Path(args.input)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    df = read_panel(source)
    cor = correlation_table(df)
    vif = pd.concat(
        [
            vif_table(df, PCS, "M0_original_4PC"),
            vif_table(df, FULL, "M2_integrated_4PC_plus_GCR_LCR"),
        ],
        ignore_index=True,
    )
    cor_file = out / "Step3_Correlation.csv"
    vif_file = out / "Step3_VIF_Diagnostics.csv"
    cor.to_csv(cor_file, index=False, encoding="utf-8-sig", float_format="%.9g")
    vif.to_csv(vif_file, index=False, encoding="utf-8-sig", float_format="%.9g")

    print("STEP3 COMPLETE")
    print(f"Input: {source}\nRecords: {len(df)}, Provinces: {df.Province.nunique()}, Intervals: 5")
    print(f"Correlation: {cor_file} ({len(cor)} predictor pairs)")
    print(f"VIF diagnostics: {vif_file} ({len(vif)} model/variable entries)")
    for model, piece in vif.groupby("Model", sort=False):
        print(
            f"{model}: max VIF={piece.VIF.max():.3f}; standardized condition number={piece.Standardized_design_condition_number.iloc[0]:.3f}"
        )
    if vif["VIF_ge_5"].any():
        print("Warning: at least one VIF >= 5; review correlation structure before modeling")
    else:
        print("All global VIF < 5. This does NOT prove local GTWR coefficients are stable.")
    print("Nominal correlation p-values ignore repeated observations by province; treat as descriptive.")


if __name__ == "__main__":
    main()
