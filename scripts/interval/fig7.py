"""Draw the six M2 panels from the selected refit, including every province and interval."""

from pathlib import Path
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

from step5_gtwr import PERIODS, XCOL, YCOL

ZONES = Path(__file__).resolve().parents[2] / "configs/interval_climate_zones.csv"
KEYS = ["Province", "Period", "Outcome"]
BETAS = ["Beta_" + v for v in XCOL]


def prepare(local, zones):
    m = local[local.Model == "M2_integrated"].copy()
    if (
        len(zones) != 31
        or zones.Province.duplicated().any()
        or zones[["Province", "ClimateZone"]].isna().any().any()
    ):
        raise ValueError("Expected exactly one climate-zone assignment per province.")
    zones = pd.concat([group for _, group in zones.groupby("ClimateZone", sort=False)], ignore_index=True)
    idx = pd.MultiIndex.from_product([zones.Province, PERIODS, list(YCOL)], names=KEYS)
    m = m.set_index(KEYS)
    if not m.index.is_unique or len(m) != len(idx) or len(idx.difference(m.index)):
        raise ValueError(
            "Expected 930 unique province/interval/outcome rows matching the climate mapping."
        )
    m = m.reindex(idx)
    good = m.QC.eq("PASS")
    if not good.any() or not np.isfinite(m.loc[good, BETAS].to_numpy(float)).all():
        raise ValueError("Non-finite or missing M2 coefficients in passing fits.")
    m.loc[~good, BETAS] = np.nan
    m = m.reset_index().merge(zones, on="Province", validate="many_to_one")
    return m, zones


def render(out, zone_path=ZONES):
    m, zones = prepare(
        pd.read_csv(out / "Step6_Selected_GTWR_Local_Coefficients.csv"), pd.read_csv(zone_path)
    )
    long = m.melt(
        id_vars=KEYS + ["ClimateZone", "QC"],
        value_vars=BETAS,
        var_name="Predictor",
        value_name="Coefficient",
    )
    long["Predictor"] = long.Predictor.str.removeprefix("Beta_")
    long.to_csv(out / "Fig7_cells.csv", index=False)
    for group in ["ClimateZone", "Period"]:
        long.groupby([group, "Outcome", "Predictor"], sort=False).Coefficient.agg(
            ["median", "count"]
        ).to_csv(out / f"Fig7_by_{group}.csv")
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    cmap = LinearSegmentedColormap.from_list(
        "coeff",
        [
            "#2166ac",
            "#4393c3",
            "#92c5de",
            "#d1e5f0",
            "#f7f7f7",
            "#fddbc7",
            "#f4a582",
            "#d6604d",
            "#b2182b",
        ],
        257,
    )
    cmap.set_bad("#b3b3b3")
    lim = max(1.0, np.ceil(10 * long.Coefficient.abs().max()) / 10.0)
    fig, axes = plt.subplots(1, 6, figsize=(18, 13))
    fig.subplots_adjust(left=0.147, right=0.885, bottom=0.085, top=0.945, wspace=0.075)
    cuts = zones.groupby("ClimateZone", sort=False).size()
    for k, (ax, name) in enumerate(zip(axes, YCOL)):
        z = m[m.Outcome == name][BETAS].to_numpy(float)
        im = ax.imshow(z, aspect="auto", cmap=cmap, interpolation="nearest", vmin=-lim, vmax=lim)
        ax.set_xticks(range(6), ["ΔSSN", "ΔGM", "ΔIPLG", "ΔRW", "GCR", "LCR"], rotation=45, ha="right")
        ax.set_yticks(np.arange(2, 155, 5))
        if k == 0:
            ax.set_yticklabels(zones.Province, fontsize=10)
        else:
            ax.set_yticklabels([])
        for y in range(5, 155, 5):
            ax.axhline(y - 0.5, color="#667787", lw=0.4)
        for x in range(1, 6):
            ax.axvline(x - 0.5, color="white", lw=0.4)
        start = 0
        for zone, n in cuts.items():
            if k == 0:
                ax.text(
                    -0.65,
                    start + 2.5 * n - 0.5,
                    zone,
                    transform=ax.get_yaxis_transform(),
                    ha="center",
                    va="center",
                    rotation=90,
                    fontsize=9,
                    weight="bold",
                    color="#243b52",
                )
            start += 5 * n
            if start < 155:
                ax.axhline(start - 0.5, color="#1d3041", lw=1.1)
        ax.tick_params(length=0, pad=5)
        ax.set_title(name, fontsize=14, weight="bold", pad=9, color="#18344c")
        for spine in ax.spines.values():
            spine.set_color("#9aaab3")
    cax = fig.add_axes([0.91, 0.538, 0.012, 0.34])
    fig.colorbar(im, cax=cax, ticks=np.linspace(-lim, lim, 5))
    fig.text(0.907, 0.896, "Standardized\ncoefficient", size=11, weight="bold")
    fig.text(0.907, 0.443, "Intervals\ntop to bottom", size=11, weight="bold")
    for j, period in enumerate(PERIODS):
        fig.text(0.907, 0.41 - 0.029 * j, period.replace("-", "–"), size=10)
    if m.QC.ne("PASS").any():
        fig.text(0.907, 0.20, "Grey = failed QC", size=10)
    for ext in ("pdf", "png"):
        fig.savefig(out / ("Fig7_M2." + ext), dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Fig. 7: {len(m)} fits, {long.Coefficient.count()} of {len(long)} coefficients displayed.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", type=Path, default=Path("outputs/interval"))
    ap.add_argument("--zones", type=Path, default=ZONES)
    args = ap.parse_args()
    render(args.outdir, args.zones)
