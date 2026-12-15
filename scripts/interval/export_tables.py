"""Rebuild manuscript comparison tables from calculated model outputs."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from step2_panel import canonical_province, PROVINCE_ORDER
from step5_gtwr import YCOL, PERIODS


def decomposition(areas, book, out):
    """Accumulate adjacent-year terms using the same 31 provincial inputs at every date."""
    years = list(range(2000, 2024))
    c = areas.pivot(index="Province", columns="Year", values="Cropland_kha").reindex(
        index=PROVINCE_ORDER, columns=years
    )
    series = {}
    with pd.ExcelFile(book) as sown:
        for year in years:
            raw = sown.parse(str(year), usecols=["Province", "Sown_all(kha)"]).dropna(subset=["Province"])
            raw["Province"] = raw.Province.map(canonical_province)
            if len(raw) != 31 or set(raw.Province) != set(PROVINCE_ORDER):
                raise ValueError(f"Expected 31 unique provinces for {year}. Check aggregate rows.")
            series[year] = pd.to_numeric(raw.set_index("Province")["Sown_all(kha)"])
    s = pd.DataFrame(series).reindex(index=PROVINCE_ORDER)
    if not all(np.isfinite(x.values).all() and x.min().min() > 0 for x in (c, s)):
        raise ValueError("Incomplete or nonpositive cropland or sown-area series")
    for x, name in [(s, "sown"), (c, "cropland")]:
        x.rename_axis("Province").to_csv(out / f"province_{name}_kha.csv")
    y = pd.DataFrame({"Cropland_kha": c.sum(), "Sown_kha": s.sum()}).rename_axis("Year")
    y["S_over_C"] = y.Sown_kha / y.Cropland_kha
    y["DI_pp"] = 100 * (y.Sown_kha / y.Sown_kha.iloc[0] - y.Cropland_kha / y.Cropland_kha.iloc[0])
    y.to_csv(out / "Annual_provincial_sums.csv")
    dc = y.Cropland_kha.diff()
    dr = y.S_over_C.diff()
    h = pd.DataFrame(
        {
            "Observed_delta_S_kha": y.Sown_kha.diff(),
            "Extent_effect_kha": y.S_over_C.shift() * dc,
            "Use_intensity_effect_kha": y.Cropland_kha.shift() * dr,
            "Interaction_effect_kha": dc * dr,
        }
    ).iloc[1:]
    h["Reconstructed_delta_S_kha"] = h.iloc[:, 1:].sum(axis=1)
    np.testing.assert_allclose(h.Observed_delta_S_kha, h.Reconstructed_delta_S_kha, atol=1e-7, rtol=1e-10)
    h.to_csv(out / "Annual_Decomposition.csv")
    h.cumsum().join(y.DI_pp).to_csv(out / "Cumulative_Decomposition.csv")
    vals = {
        "C_2000_Mha": y.Cropland_kha.loc[2000] / 1000,
        "C_2023_Mha": y.Cropland_kha.loc[2023] / 1000,
        "S_provincial_sum_2000_Mha": y.Sown_kha.loc[2000] / 1000,
        "S_provincial_sum_2023_Mha": y.Sown_kha.loc[2023] / 1000,
        **{k.replace("_kha", "_Mha"): v / 1000 for k, v in h.sum().items()},
        "residual_Mha": (h.Observed_delta_S_kha - h.Reconstructed_delta_S_kha).sum() / 1000,
        "DI_2023_pp": y.DI_pp.loc[2023],
    }
    return pd.DataFrame([vals])


def export(out, anchors=None, areas=None, sown=None):
    def read(name):
        return pd.read_csv(out / (name + ".csv"))

    tables = {}
    selected = read("Step6_Selected_GTWR_Model_Summary")
    r = selected.pivot(index="Outcome", columns="Model", values="InSample_R2")
    r.columns = [x[:2] + "_R2" for x in r.columns]
    errors = read("Step6_Selected_M2_vs_M0_Comparison").set_index("Outcome").loc[list(YCOL)]
    tables["Table5"] = r.loc[list(YCOL)].join(errors.drop(columns="M2_improves_prediction")).reset_index()
    if anchors:
        transitions = pd.read_csv(anchors)
        t = transitions.groupby("Period")[["Gain_kha", "Loss_kha"]].sum().loc[PERIODS] / 1000.0
        t.columns = ["Gain_Mha", "Loss_Mha"]
        t["Net_Mha"] = t.Gain_Mha - t.Loss_Mha
        t["Minimum_paired_coverage"] = transitions.groupby("Period").CommonValidFraction.min()
        tables["S9"] = t.reset_index()
    v = read("Step4_FE_Within_VIF")
    tables["S10"] = v.loc[v.Model == "M2_integrated", ["Variable", "FE_within_VIF"]]
    within = read("Step4_Model_Comparison").pivot(index="Outcome", columns="Model", values="R2_within")
    within.columns = [x[:2] + "_within_R2" for x in within.columns]
    joint = read("Step4_CACD_Joint_Tests").set_index("Outcome")
    tables["S11"] = (
        within.loc[list(YCOL), ["M0_within_R2", "M2_within_R2"]]
        .join(joint[["Cluster_robust_F", "Joint_p_nominal", "Joint_p_BH_FDR_6_outcomes"]])
        .reset_index()
    )
    tables["S12"] = errors.drop(columns="M1_NRMSE").reset_index()
    stab = read("Step6_GCR_LCR_Stability_Summary")
    grid = read("Step6_Bandwidth_Selection")
    keys = ["SpatialBandwidth_km", "TemporalBandwidth_years"]
    sens = read("Step6_GCR_LCR_Sensitivity").merge(
        grid.loc[grid.Eligible, keys], on=keys, validate="many_to_one"
    )
    # Direction class (near-zero within +/-0.05) differs from strict mathematical sign.
    b = stab[
        [
            "Outcome",
            "Variable",
            "EligibleBandwidths",
            "BaselineMedian",
            "ChosenMedian",
            "ShareBandwidthsSameMedianDirection_asBaseline",
        ]
    ]
    merged = sens.merge(b, on=["Outcome", "Variable"], validate="many_to_one")
    merged["ShareSameStrictSign"] = np.sign(merged.MedianBeta) == np.sign(merged.BaselineMedian)
    shares = merged.groupby(["Outcome", "Variable"]).ShareSameStrictSign.mean().reset_index()
    tables["S13"] = b.merge(shares, validate="one_to_one")
    if sown:
        if not areas:
            raise ValueError("Sown-area decomposition requires annual CACD cropland areas.")
        tables["S14_provincial_sums"] = decomposition(pd.read_csv(areas), sown, out)
    local = read("Step6_Selected_GTWR_Local_Coefficients")
    m = local[(local.Model == "M2_integrated") & (local.QC == "PASS")].copy()
    m["BothNegative"] = (m.Beta_GCR < 0) & (m.Beta_LCR < 0)
    tables["Local_sign_counts"] = (
        m.groupby("Outcome")
        .BothNegative.agg(["count", "sum"])
        .rename(columns={"count": "PassQC", "sum": "BothNegative"})
        .reset_index()
    )
    with pd.ExcelWriter(out / "Interval_tables.xlsx", engine="openpyxl") as writer:
        for name, data in tables.items():
            data.to_excel(writer, sheet_name=name, index=False, freeze_panes=(1, 1))
            data.to_csv(out / (name + ".csv"), index=False)
            ws = writer.sheets[name]
            ws.auto_filter.ref = ws.dimensions
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = max(16, len(col[0].value) + 3)
    print("Tables:", ", ".join(tables))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", type=Path, default=Path("outputs/interval"))
    ap.add_argument("--anchors", type=Path)
    ap.add_argument("--areas", type=Path)
    ap.add_argument("--sown-book", type=Path)
    args = ap.parse_args()
    export(args.outdir, args.anchors, args.areas, args.sown_book)
