"""Figure 2a-c. Display all provinces or the ten highest and lowest net changes."""

import argparse
from pathlib import Path
import re


import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import Patch

from scipy.stats import linregress


# =====================================================
# User settings
# =====================================================

# Step1 CACD-v1 annual province areas, 2000-2023 (geodesic area, kha)
DEFAULT_OUT = Path("outputs/interval")
FONT = (
    "Times New Roman"
    if any(f.name == "Times New Roman" for f in mpl.font_manager.fontManager.ttflist)
    else "DejaVu Serif"
)
INPUT_SCALE_TO_KHA = 1.0
STABLE_TOL_KHA = 1e-9

FIG_DPI = 300
SAVE_FORMATS = ("png", "pdf")

# =====================================================
# Nature-style palette
# =====================================================

NAVY = "#1B365D"
DEEP_BLUE = "#264653"
TEAL = "#2A9D8F"
GOLD = "#D4A017"
ORANGE = "#C76D3A"
RED = "#A63A2B"

LIGHT_GRAY = "#ECECEC"
MID_GRAY = "#CFCFCF"
CHARCOAL = "#222222"

NATURE_CMAP = LinearSegmentedColormap.from_list(
    "NatureBalance", ["#264653", "#4C6F7A", "#EAEAEA", "#D9A441", "#A63A2B"], N=256
)

# =====================================================
# Global style
# =====================================================


def set_nature_style():
    mpl.rcParams.update(
        {
            "font.family": FONT,
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "figure.dpi": FIG_DPI,
            "savefig.dpi": FIG_DPI,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#222222",
            "axes.linewidth": 1.1,
            "axes.titlesize": 24,
            "axes.titleweight": "bold",
            "axes.labelsize": 22,
            "xtick.labelsize": 19,
            "ytick.labelsize": 19,
            "legend.fontsize": 19,
            "lines.linewidth": 2.8,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.width": 1.0,
            "ytick.major.width": 1.0,
            "xtick.major.size": 6,
            "ytick.major.size": 6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )


# =====================================================
# Utilities
# =====================================================


def despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def panel_label(ax, label):
    ax.text(
        -0.12,
        1.08,
        label,
        transform=ax.transAxes,
        fontsize=28,
        fontweight="bold",
        va="top",
        ha="left",
        color="#111111",
    )


def italicize_yticklabels(ax):
    for label in ax.get_yticklabels():
        label.set_fontstyle("italic")
        label.set_fontfamily(FONT)


def save_figure(fig, out_base: Path):
    out_base.parent.mkdir(parents=True, exist_ok=True)

    for ext in SAVE_FORMATS:
        fig.savefig(
            str(out_base.with_suffix(f".{ext}")), dpi=FIG_DPI, bbox_inches="tight", facecolor="white"
        )


# =====================================================
# Reading data
# =====================================================


def read_table(input_file, sheet_name=0):
    path = Path(input_file)

    if not path.exists():
        raise FileNotFoundError(path)

    suffix = path.suffix.lower()

    if suffix in [".xlsx", ".xls"]:
        return pd.read_excel(path, sheet_name=sheet_name)

    elif suffix == ".csv":
        return pd.read_csv(path, encoding="utf-8-sig")

    else:
        raise ValueError("Unsupported file format")


def find_first_matching_column(columns, candidates):
    normalized = {str(c).strip().lower(): c for c in columns}

    for cand in candidates:
        key = cand.strip().lower()
        if key in normalized:
            return normalized[key]

    return None


def detect_year_columns(columns, start_year=2000, end_year=2023):
    year_cols = []

    for c in columns:
        s = str(c).strip()
        if re.fullmatch(r"(19|20)\d{2}", s):
            y = int(s)
            if start_year <= y <= end_year:
                year_cols.append(c)

    return sorted(year_cols, key=lambda x: int(str(x)))


# =====================================================
# Statistics
# =====================================================


def row_trend_stats(years, values):
    x = np.asarray(years, dtype=float)
    y = np.asarray(values, dtype=float)

    mask = np.isfinite(x) & np.isfinite(y)

    if mask.sum() < 3:
        return np.nan, np.nan, np.nan, np.nan

    res = linregress(x[mask], y[mask])

    return (res.slope, res.intercept, res.rvalue, res.pvalue)


# =====================================================
# Core analysis
# =====================================================


def build_summary(df, province_col, fid_col, year_cols):
    years = [int(str(c)) for c in year_cols]

    keep_cols = [c for c in [fid_col, province_col] if c is not None] + year_cols

    df = df[keep_cols].copy()

    for c in year_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce") * INPUT_SCALE_TO_KHA

    records = []

    for _, row in df.iterrows():
        province = row[province_col]
        series = row[year_cols].to_numpy(dtype=float)

        annual_delta = np.diff(series)
        expansion = np.clip(annual_delta, 0, None)
        contraction = np.clip(-annual_delta, 0, None)

        gross_expansion = np.sum(expansion)
        gross_contraction = np.sum(contraction)

        turnover = gross_expansion + gross_contraction

        slope, intercept, rvalue, pvalue = row_trend_stats(years, series)

        records.append(
            {
                "Province": province,
                "Area_2000": series[0],
                "Area_2023": series[-1],
                "Net_Change": series[-1] - series[0],
                "Gross_Expansion": gross_expansion,
                "Gross_Contraction": gross_contraction,
                "Turnover": turnover,
                "Slope": slope,
                "Pvalue": pvalue,
            }
        )

    summary = pd.DataFrame(records)

    national = pd.DataFrame({"Year": years, "National_Area": df[year_cols].sum(axis=0).values})

    delta = df[year_cols].diff(axis=1).iloc[:, 1:]
    delta.columns = [int(str(c)) for c in delta.columns]
    delta.insert(0, "Province", df[province_col].values)

    return summary, national, delta, years


# =====================================================
# FIGURE 1
# =====================================================


def plot_overview(summary, national, delta, years, out_dir, extremes=False):
    fig = plt.figure(figsize=(24, 10) if extremes else (26, 13.5))

    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.25, 1.9], wspace=0.52)

    # =================================================
    # a
    # =================================================

    ax1 = fig.add_subplot(gs[0, 0])
    panel_label(ax1, "a")

    x = national["Year"]
    y = national["National_Area"]

    ax1.plot(x, y, color=NAVY, marker="o", markersize=7, markerfacecolor="white", markeredgewidth=1.8)

    ax1.fill_between(x, y, y.min(), color=NAVY, alpha=0.08)

    ax1.set_title("National cropland trend", pad=18, fontsize=24)
    ax1.set_xlabel("Year", labelpad=10, fontsize=22)
    ax1.set_ylabel("Cropland area (kha)", labelpad=12, fontsize=22)

    ax1.grid(axis="y", color="#E8E8E8", linewidth=0.9)

    ax1.tick_params(axis="x", pad=8)
    ax1.tick_params(axis="y", pad=8)

    ax1.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))

    despine(ax1)

    # =================================================
    # b
    # =================================================

    ax2 = fig.add_subplot(gs[0, 1])
    panel_label(ax2, "b")

    s = summary.sort_values("Net_Change", ascending=True)
    y_pos = np.arange(len(s))

    colors = np.where(s["Net_Change"] >= 0, TEAL, ORANGE)

    ax2.hlines(y=y_pos, xmin=0, xmax=s["Net_Change"], color=MID_GRAY, linewidth=2.5)

    ax2.scatter(s["Net_Change"], y_pos, s=90, c=colors, edgecolor="white", linewidth=1.0, zorder=5)

    ax2.axvline(0, color=CHARCOAL, linewidth=1.1)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(s["Province"], fontsize=19, fontfamily=FONT)
    italicize_yticklabels(ax2)

    ax2.set_title("Province-level net change", pad=18, fontsize=24)
    ax2.set_xlabel("Net change (kha)", labelpad=10, fontsize=22)
    ax2.tick_params(axis="y", pad=8)
    ax2.grid(axis="x", color="#E8E8E8", linewidth=0.8)

    despine(ax2)

    legend_handles = [
        Patch(facecolor=TEAL, edgecolor="none", label="Expansion"),
        Patch(facecolor=ORANGE, edgecolor="none", label="Contraction"),
    ]

    ax2.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.18),
        ncol=2,
        frameon=False,
        fontsize=19,
        handlelength=2.2,
        columnspacing=2.4,
        labelspacing=1.2,
    )

    # =================================================
    # c heatmap
    # =================================================

    ax3 = fig.add_subplot(gs[0, 2])
    panel_label(ax3, "c")

    if summary["Province"].duplicated().any() or len(summary) != 31:
        raise ValueError("Fig. 2 requires 31 distinct province-level regions")
    if set(summary.Province) != set(delta.Province):
        raise ValueError("Province mismatch between annual changes and net summary")
    if extremes:
        top_exp = summary.nlargest(10, "Net_Change")
        top_con = summary.nsmallest(10, "Net_Change")
        selected = pd.concat([top_exp, top_con])
        order = selected.sort_values("Net_Change", ascending=False)["Province"].tolist()
        if len(set(order)) != 20:
            raise ValueError("Ties have caused overlap between the two sets of 10 provinces")
    else:
        order = summary.sort_values("Net_Change", ascending=False)["Province"].tolist()
    year_cols = [c for c in delta.columns if isinstance(c, int)]

    heat = delta.set_index("Province").loc[order, year_cols].to_numpy(dtype=float)

    if heat.shape != (len(order), 23):
        raise ValueError(f"Expected Fig. 2c heatmap shape ({len(order)}, 23), got {heat.shape}")
    vmax = np.nanpercentile(np.abs(heat), 98)

    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)

    im = ax3.imshow(heat, aspect="auto", cmap=NATURE_CMAP, norm=norm, interpolation="none")

    ax3.set_title("Annual net-area change", pad=18, fontsize=24)

    tick_idx = np.arange(0, len(year_cols), 4)

    ax3.set_xticks(tick_idx)
    ax3.set_xticklabels([str(year_cols[i]) for i in tick_idx], fontsize=19, fontfamily=FONT)

    ax3.set_yticks(np.arange(len(order)))
    ax3.set_yticklabels(order, fontsize=19 if extremes else 17, fontfamily=FONT)
    italicize_yticklabels(ax3)

    ax3.tick_params(axis="y", pad=8)
    ax3.tick_params(axis="x", pad=8)

    ax3.set_xlabel("Year", labelpad=10, fontsize=22)
    ax3.set_ylabel("Province", labelpad=10, fontsize=22)

    ax3.set_xticks(np.arange(-0.5, len(year_cols), 1), minor=True)
    ax3.set_yticks(np.arange(-0.5, len(order), 1), minor=True)

    ax3.grid(which="minor", color="white", linewidth=0.4)

    ax3.tick_params(which="minor", bottom=False, left=False)

    despine(ax3)

    cbar = fig.colorbar(im, ax=ax3, fraction=0.030, pad=0.045)

    cbar.set_label("Annual change (kha)", fontsize=20, labelpad=18)

    cbar.ax.tick_params(labelsize=17, pad=6)

    # =================================================
    # title
    # =================================================

    fig.suptitle(
        "CACD-v1 cropland dynamics across China (2000–2023)", fontsize=25, fontweight="bold", y=0.985
    )

    fig.subplots_adjust(top=0.82, bottom=0.14, left=0.06, right=0.98)

    save_figure(fig, out_dir / "Fig2_abc_CACDv1_2000_2023")

    plt.close(fig)


# =====================================================
# FIGURE 2
# =====================================================


def plot_expansion_contraction(summary, out_dir):
    exp = summary[summary["Net_Change"] > 0].sort_values("Net_Change")

    con = summary[summary["Net_Change"] < 0].sort_values("Net_Change", ascending=False)

    fig = plt.figure(figsize=(20, 12))

    gs = fig.add_gridspec(1, 2, wspace=0.22)

    # ================================================
    # Expansion
    # ================================================

    ax1 = fig.add_subplot(gs[0, 0])
    panel_label(ax1, "a")

    y = np.arange(len(exp))

    ax1.barh(y, exp["Net_Change"], color=TEAL, edgecolor="white", linewidth=0.8, height=0.72)

    ax1.set_yticks(y)
    ax1.set_yticklabels(exp["Province"], fontsize=19, fontfamily=FONT)
    italicize_yticklabels(ax1)

    ax1.set_title("Expansion provinces", pad=18, fontsize=24)
    ax1.set_xlabel("Net expansion (kha)", labelpad=12, fontsize=22)

    ax1.grid(axis="x", color="#E8E8E8")
    ax1.tick_params(axis="y", pad=8)

    despine(ax1)

    xmax = exp["Net_Change"].max()

    for i, v in enumerate(exp["Net_Change"]):
        ax1.text(
            v + 0.015 * xmax, i, f"{v:.1f}", fontsize=17, fontweight="semibold", va="center", ha="left"
        )

    # ================================================
    # Contraction
    # ================================================

    ax2 = fig.add_subplot(gs[0, 1])
    panel_label(ax2, "b")

    y = np.arange(len(con))

    ax2.barh(y, con["Net_Change"], color=ORANGE, edgecolor="white", linewidth=0.8, height=0.72)

    ax2.set_yticks(y)
    ax2.set_yticklabels(con["Province"], fontsize=19, fontfamily=FONT)
    italicize_yticklabels(ax2)

    ax2.set_title("Contraction provinces", pad=18, fontsize=24)
    ax2.set_xlabel("Net contraction (kha)", labelpad=12, fontsize=22)

    ax2.grid(axis="x", color="#E8E8E8")
    ax2.tick_params(axis="y", pad=8)

    despine(ax2)

    xmin = con["Net_Change"].min()

    for i, v in enumerate(con["Net_Change"]):
        ax2.text(
            v - 0.015 * abs(xmin),
            i,
            f"{v:.1f}",
            fontsize=17,
            fontweight="semibold",
            va="center",
            ha="right",
        )

    fig.suptitle(
        "Province-level cropland expansion and contraction", fontsize=24, fontweight="bold", y=0.97
    )

    fig.subplots_adjust(top=0.88, left=0.08, right=0.98, bottom=0.08)

    save_figure(fig, out_dir / "Fig2_expansion_contraction")

    plt.close(fig)


# =====================================================
# CACD-v1 annual-area input adapter
# =====================================================


def read_cacd_v1_yearly_areas(path):
    """Read Step1 province-year geodesic areas; convert to the original
    Fig2 plotting script's expected wide shape: FID, Province, 2000..2023.

    This is an area-based annual NET change analysis, NOT true 0->1/1->0
    pixel transition mapping. True gross gain/loss belongs to Step1
    CACD_true_anchor_transitions.csv, and must not be inferred from
    provincial net-difference signs.
    """
    long = pd.read_csv(path, encoding="utf-8-sig")
    required = {"Province", "Year", "Cropland_kha", "ValidFraction"}
    if not required.issubset(long.columns):
        raise ValueError("CACD Step1 CSV missing: " + ", ".join(sorted(required - set(long.columns))))
    long = long.copy()
    long["Province"] = long["Province"].astype(str).str.strip().replace({"Tianjing": "Tianjin"})
    long["Year"] = pd.to_numeric(long["Year"], errors="raise").astype(int)
    long["Cropland_kha"] = pd.to_numeric(long["Cropland_kha"], errors="raise")
    long["ValidFraction"] = pd.to_numeric(long["ValidFraction"], errors="raise")

    years = list(range(2000, 2024))
    long = long[long["Year"].isin(years)]
    if (
        len(long) != 31 * len(years)
        or long["Province"].nunique() != 31
        or long.groupby("Province")["Year"].nunique().min() != len(years)
        or long.duplicated(["Province", "Year"]).any()
    ):
        raise ValueError("Expected complete 31 provinces x 24 unique annual records (2000-2023).")
    if not (long["ValidFraction"] >= 0.97).all():
        raise ValueError("CACD Step1 spatial valid coverage is below the 97% threshold.")
    if not (long["Cropland_kha"].ge(0) & np.isfinite(long["Cropland_kha"])).all():
        raise ValueError("Missing, infinite or negative cropland areas.")

    wide = long.pivot(index="Province", columns="Year", values="Cropland_kha")
    wide = wide.reindex(columns=years).sort_index()
    wide.columns = [str(y) for y in years]
    wide = wide.reset_index()
    wide.insert(0, "FID", np.arange(1, len(wide) + 1))
    return wide


# =====================================================
# MAIN
# =====================================================


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=DEFAULT_OUT / "CACD_province_year_area_geodesic.csv"
    )
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUT / "fig2")
    parser.add_argument(
        "--extremes",
        action="store_true",
        help="Alternative top/bottom 10 display, in a separate directory.",
    )
    args = parser.parse_args()
    OUTPUT_DIR = args.outdir / "extremes" if args.extremes else args.outdir
    set_nature_style()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = read_cacd_v1_yearly_areas(args.input)

    fid_col = find_first_matching_column(df.columns, ["FID", "fid", "ID"])

    province_col = find_first_matching_column(df.columns, ["Province", "province", "省份", "地区"])

    year_cols = detect_year_columns(df.columns, 2000, 2023)

    summary, national, delta, years = build_summary(df, province_col, fid_col, year_cols)
    print(f"Fig. 2c: {20 if args.extremes else 31} provinces x {delta.shape[1] - 1} annual-change years")

    # Previous plotter accumulated positive/negative PROVINCE-LEVEL
    # annual net changes, which are NOT true raster pixel gross gain/loss.
    # Relabel these ancillary columns to prevent incorrect interpretation.
    summary = summary.rename(
        columns={
            "Gross_Expansion": "SumPositiveAnnualProvinceNetChange_kha",
            "Gross_Contraction": "SumNegativeAnnualProvinceNetChange_kha",
            "Turnover": "SumAbsAnnualProvinceNetChange_kha",
        }
    )
    summary.to_csv(
        OUTPUT_DIR / "Fig2_CACDv1_province_2000_2023_net_summary.csv", index=False, encoding="utf-8-sig"
    )

    plot_overview(summary, national, delta, years, OUTPUT_DIR, extremes=args.extremes)

    # Manuscript Fig.2a-c only; standalone expansion/contraction panel
    # belongs to a different figure and is not regenerated here.
    national.to_csv(
        OUTPUT_DIR / "Fig2_CACDv1_national_yearly_area.csv", index=False, encoding="utf-8-sig"
    )
    delta.to_csv(
        OUTPUT_DIR / "Fig2_CACDv1_province_annual_net_change.csv", index=False, encoding="utf-8-sig"
    )
    print(
        "CACD-v1 total 2000 (million ha):",
        round(float(national.loc[national["Year"] == 2000, "National_Area"].iloc[0]) / 1000, 4),
    )
    print(
        "CACD-v1 total 2023 (million ha):",
        round(float(national.loc[national["Year"] == 2023, "National_Area"].iloc[0]) / 1000, 4),
    )

    print("Analysis complete.")
    print("Output:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
