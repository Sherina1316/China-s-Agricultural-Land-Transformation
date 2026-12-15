"""Verify numerical outputs by explicit keys against the corresponding supplementary worksheets."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd

PANEL = "Step2_Master_31province_5period_panel"
CHECKS = [
    (2, "PCA_Interval_Changes", PANEL, ["Province", "Period"]),
    (3, "M0_M1_M2_Panel_155", PANEL, ["Province", "Period"]),
    (
        3,
        "GTWR_Local_All_2790",
        "Step6_Selected_GTWR_Local_Coefficients",
        ["Province", "Period", "Outcome", "Model"],
    ),
    (5, "FE_Added_CACD_Tests", "Step4_CACD_Joint_Tests", ["Outcome"]),
    (5, "M2_vs_M0_ProvinceCV", "Step6_Selected_M2_vs_M0_Comparison", ["Outcome"]),
    (
        5,
        "Bandwidth_Grid_30",
        "Step6_Bandwidth_Selection",
        ["SpatialBandwidth_km", "TemporalBandwidth_years"],
    ),
    (5, "GCR_LCR_Stability", "Step6_GCR_LCR_Stability_Summary", ["Outcome", "Variable"]),
    (6, "GTWR_Change_Summary", "Step6_Selected_GTWR_Model_Summary", ["Outcome", "Model"]),
    (6, "M2_Median_Coefficients", "Step6_Selected_M2_Coefficient_Summary", ["Outcome", "Variable"]),
    (6, "FE_VIF", "Step4_FE_Within_VIF", ["Model", "Variable"]),
    (6, "Pairwise_Corr", "Step3_Correlation", ["Variable_1", "Variable_2"]),
]


def compare(actual, expected, keys):
    for col in keys:
        if pd.api.types.is_numeric_dtype(expected[col]):
            actual[col] = pd.to_numeric(actual[col], errors="raise").astype(float)
            expected[col] = expected[col].astype(float)
    a = actual.set_index(keys, verify_integrity=True).sort_index()
    e = expected.set_index(keys, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(a.index, e.index, exact=False)
    if not set(e.columns).issubset(a.columns):
        raise ValueError(f"Missing columns: {set(e.columns) - set(a.columns)}")
    for col in e:
        if pd.api.types.is_numeric_dtype(e[col]) and not pd.api.types.is_bool_dtype(e[col]):
            np.testing.assert_allclose(
                a[col].to_numpy(float),
                e[col].to_numpy(float),
                rtol=1e-7,
                atol=1e-8,
                equal_nan=True,
                err_msg=col,
            )
        else:
            pd.testing.assert_series_equal(
                a[col].astype("string"), e[col].astype("string"), check_dtype=False
            )
    return len(e)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", type=Path, default=Path("outputs/interval"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    for i in (2, 3, 5, 6):
        ap.add_argument(f"--sd{i}", type=Path)
    args = ap.parse_args()
    checks = CHECKS.copy()
    if (args.outdir / "Annual_Decomposition.csv").is_file():
        checks.append((5, "Annual_Decomposition", "Annual_Decomposition", ["Year"]))
    failed = []
    for num, sheet, name, keys in checks:
        path = getattr(args, f"sd{num}") or args.data_dir / f"Supplementary Data {num}.xlsx"
        a = pd.read_csv(args.outdir / (name + ".csv"))
        b = pd.read_excel(path, sheet_name=sheet)
        try:
            n = compare(a, b, keys)
            print(f"PASS  SD{num}  {sheet}  ({n} records)")
        except (ValueError, AssertionError, TypeError) as e:
            print(f"FAIL  SD{num}  {sheet}  {e}")
            failed.append(sheet)
    if failed:
        raise SystemExit("Differences found: " + ", ".join(failed))
    print(f"All {len(checks)} comparisons passed.")


if __name__ == "__main__":
    main()
