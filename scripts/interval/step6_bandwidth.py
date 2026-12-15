"""Screen the bandwidth grid with blocked CV and refit all three models using a common selected bandwidth."""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path("outputs/interval")
BASE_SPACE = 2500.0
BASE_TIME = 10.0
PREDICTORS = ("GCR", "LCR")
VERSION = "Step6_bandwidth_reestimation_2026-12-10_v1"


def import_step5(path):
    if not path.is_file():
        raise FileNotFoundError(
            "Pass the Step 5 implementation via --step5-script. Missing: " + str(path)
        )
    spec = importlib.util.spec_from_file_location("step5_original_gtwr_impl", str(path))
    impl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(impl)
    return impl


def parse_bws(value):
    try:
        result = sorted(set(float(x.strip()) for x in value.split(",") if x.strip()))
    except ValueError:
        raise argparse.ArgumentTypeError(
            "Use comma-separated numerical bandwidths, e.g. 900,1400,1900,2500"
        )
    if not result or any((not np.isfinite(x)) or x <= 0 for x in result):
        raise argparse.ArgumentTypeError("Provide positive bandwidths")
    return result


def check_ids(df):
    assert len(df) == 155 and df.Province.nunique() == 31 and df.Period.nunique() == 5
    assert not df.duplicated(["Province", "Period"]).any()


def safe_spearman(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    valid = np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 5 or np.nanstd(a[valid]) < 1e-12 or np.nanstd(b[valid]) < 1e-12:
        return np.nan
    return float(spearmanr(a[valid], b[valid]).statistic)


def local_sign_agreement(base, current, field):
    a = base.set_index(["Province", "Period"])[["QC", field]].rename(columns={"QC": "QB", field: "BB"})
    b = current.set_index(["Province", "Period"])[["QC", field]].rename(columns={"QC": "QC", field: "BC"})
    m = a.join(b, how="inner")
    m = m[(m.QB == "PASS") & (m.QC == "PASS") & np.isfinite(m.BB) & np.isfinite(m.BC)]
    if len(m) == 0:
        return dict(AgreementAll=np.nan, AgreementNontrivial=np.nan, N_common=0, N_nontrivial=0)
    strong = (m.BB.abs() >= 0.05) & (m.BC.abs() >= 0.05)
    both_sign = np.sign(m.BB) == np.sign(m.BC)
    return dict(
        AgreementAll=float(both_sign.mean()),
        AgreementNontrivial=float(both_sign[strong].mean()) if strong.any() else np.nan,
        N_common=int(len(m)),
        N_nontrivial=int(strong.sum()),
    )


def variation_metrics(loc, bline, outcome, variable, space_bw, time_bw):
    field = "Beta_" + variable
    valid = loc[loc.QC == "PASS"].copy()
    values = valid[field].dropna().astype(float)
    basevalid = bline[bline.QC == "PASS"].copy()
    prov = valid.groupby("Province")[field].mean()
    baseprov = basevalid.groupby("Province")[field].mean()
    common = prov.index.intersection(baseprov.index)
    paired = local_sign_agreement(bline, loc, field)
    prov_sd = float(prov.std(ddof=1)) if len(prov) >= 3 else np.nan
    base_sd = float(baseprov.std(ddof=1)) if len(baseprov) >= 3 else np.nan
    spatial_per_period = valid.groupby("Period")[field].std(ddof=1)
    temporal_per_prov = valid.groupby("Province")[field].std(ddof=1)
    return dict(
        SpatialBandwidth_km=space_bw,
        TemporalBandwidth_years=time_bw,
        Outcome=outcome,
        Variable=variable,
        N_local_passed=int(len(values)),
        FractionLocalPass=float(len(values) / 155),
        MedianBeta=float(values.median()) if len(values) else np.nan,
        P25Beta=float(values.quantile(0.25)) if len(values) else np.nan,
        P75Beta=float(values.quantile(0.75)) if len(values) else np.nan,
        PositiveFraction=float((values > 0).mean()) if len(values) else np.nan,
        NearZeroFraction_AbsBetaUnder005=float((values.abs() < 0.05).mean()) if len(values) else np.nan,
        MedianDirection="positive"
        if len(values) and values.median() > 0.05
        else "negative"
        if len(values) and values.median() < -0.05
        else "near_zero",
        ProvinceMeanSD=prov_sd,
        ProvinceMeanSD_vs_Baseline=(prov_sd / base_sd if base_sd > 1e-12 else np.nan),
        MeanWithinPeriodSpatialSD=float(spatial_per_period.mean()) if len(spatial_per_period) else np.nan,
        MeanWithinProvinceTemporalSD=float(temporal_per_prov.mean())
        if len(temporal_per_prov)
        else np.nan,
        ProvinceRankSpearman_vs_Baseline=safe_spearman(prov.reindex(common), baseprov.reindex(common)),
        ProvinceMeanSignAgreement_vs_Baseline=(
            float((np.sign(prov.reindex(common)) == np.sign(baseprov.reindex(common))).mean())
            if len(common)
            else np.nan
        ),
        LocalSignAgreement_vs_Baseline=paired["AgreementAll"],
        LocalSignAgreementNontrivial_vs_Baseline=paired["AgreementNontrivial"],
        N_common_LocalFits=paired["N_common"],
        N_common_BothAbsBetaGE005=paired["N_nontrivial"],
    )


def prepare_baseline(mod, df, max_condition, max_vif):
    baseline = {}
    print("Compute baseline M2 (2500 km, 10 years) from Step5 implementation ...", flush=True)
    for outcome in mod.YCOL:
        loc, _ = mod.estimate_one(
            df,
            outcome,
            "M2_integrated",
            mod.MODELS["M2_integrated"],
            BASE_SPACE,
            BASE_TIME,
            max_condition,
            max_vif,
        )
        baseline[outcome] = loc
    return baseline


def calc_grid(mod, df, sbws, tbws, baseline, min_pass, w_prov, max_condition, max_vif):
    rows = []
    sens = []
    n_total = len(sbws) * len(tbws)
    count = 0
    start = time.perf_counter()
    for space_bw in sbws:
        for time_bw in tbws:
            count += 1
            print(
                f"[GRID {count:02}/{n_total}] space={space_bw:g} km / time={time_bw:g} yrs ...",
                flush=True,
            )
            for outcome in mod.YCOL:
                loc, summary = mod.estimate_one(
                    df,
                    outcome,
                    "M2_integrated",
                    mod.MODELS["M2_integrated"],
                    space_bw,
                    time_bw,
                    max_condition,
                    max_vif,
                )
                cvp = mod.blocked_cv(
                    df,
                    outcome,
                    "M2_integrated",
                    mod.MODELS["M2_integrated"],
                    space_bw,
                    time_bw,
                    max_condition,
                    max_vif,
                    "Province",
                )
                cvt = mod.blocked_cv(
                    df,
                    outcome,
                    "M2_integrated",
                    mod.MODELS["M2_integrated"],
                    space_bw,
                    time_bw,
                    max_condition,
                    max_vif,
                    "Period",
                )
                row = {
                    **summary,
                    "ProvinceCV_NRMSE": cvp["NRMSE"],
                    "ProvinceCV_Coverage": cvp["Coverage"],
                    "ProvinceCV_R2": cvp["CV_R2_on_predicted_subset"],
                    "PeriodCV_NRMSE": cvt["NRMSE"],
                    "PeriodCV_Coverage": cvt["Coverage"],
                    "PeriodCV_R2": cvt["CV_R2_on_predicted_subset"],
                    "BalancedCV_NRMSE": w_prov * cvp["NRMSE"] + (1 - w_prov) * cvt["NRMSE"]
                    if np.isfinite(cvp["NRMSE"]) and np.isfinite(cvt["NRMSE"])
                    else np.nan,
                    "StrictEligible_PerOutcome": bool(
                        summary["FractionPassQC"] >= min_pass
                        and cvp["Coverage"] == 1
                        and cvt["Coverage"] == 1
                        and np.isfinite(cvp["NRMSE"])
                        and np.isfinite(cvt["NRMSE"])
                    ),
                }
                rows.append(row)
                for var in PREDICTORS:
                    sens.append(
                        variation_metrics(loc, baseline[outcome], outcome, var, space_bw, time_bw)
                    )
    print(f"Grid completed in {time.perf_counter() - start:.1f} sec", flush=True)
    grid = pd.DataFrame(rows)
    sensitivities = pd.DataFrame(sens)
    grouped = []
    for (s, t), subset in grid.groupby(["SpatialBandwidth_km", "TemporalBandwidth_years"], sort=True):
        eligible = bool(subset["StrictEligible_PerOutcome"].all() and len(subset) == len(mod.YCOL))
        grouped.append(
            dict(
                SpatialBandwidth_km=s,
                TemporalBandwidth_years=t,
                Outcomes=int(len(subset)),
                Eligible=eligible,
                MinimumPassFraction=float(subset.FractionPassQC.min()),
                MaximumLocalVIF=float(subset.MaximumLocalVIF.max()),
                MaximumCondition=float(subset.MaximumCondition.max()),
                MinimumEffectiveN=float(subset.MedianEffectiveN.min()),
                ProvinceCV_MeanNRMSE=float(subset.ProvinceCV_NRMSE.mean()),
                PeriodCV_MeanNRMSE=float(subset.PeriodCV_NRMSE.mean()),
                BalancedCV_MeanNRMSE=float(subset.BalancedCV_NRMSE.mean()),
                MinProvinceCV_Coverage=float(subset.ProvinceCV_Coverage.min()),
                MinPeriodCV_Coverage=float(subset.PeriodCV_Coverage.min()),
            )
        )
    sel = pd.DataFrame(grouped)
    sel = sel.sort_values(
        ["Eligible", "BalancedCV_MeanNRMSE", "SpatialBandwidth_km", "TemporalBandwidth_years"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)
    if not sel.Eligible.any():
        return grid, sensitivities, sel, None
    chosen = sel[sel.Eligible].iloc[0]
    return grid, sensitivities, sel, chosen


def reestimate_full(mod, df, s, t, outdir, max_condition, max_vif):
    locs = []
    summaries = []
    cvs = []
    for outcome in mod.YCOL:
        for name, variables in mod.MODELS.items():
            print(f"[REFIT] {outcome} / {name}  spatial={s:g}, temporal={t:g}", flush=True)
            local, summary = mod.estimate_one(df, outcome, name, variables, s, t, max_condition, max_vif)
            locs.append(local)
            summaries.append(summary)
            for holdout in ["Province", "Period"]:
                cvs.append(
                    mod.blocked_cv(df, outcome, name, variables, s, t, max_condition, max_vif, holdout)
                )
    local = pd.concat(locs, ignore_index=True)
    smry = pd.DataFrame(summaries)
    cv = pd.DataFrame(cvs)
    mod.save_csv(local, outdir / "Step6_Selected_GTWR_Local_Coefficients.csv")
    mod.save_csv(smry, outdir / "Step6_Selected_GTWR_Model_Summary.csv")
    mod.save_csv(cv, outdir / "Step6_Selected_GTWR_Blocked_CV.csv")
    wide = cv[cv.Holdout == "Province"].pivot(index="Outcome", columns="Model", values="NRMSE")
    wide = wide.rename(
        columns={"M0_4PC_change": "M0_NRMSE", "M1_CACD_only": "M1_NRMSE", "M2_integrated": "M2_NRMSE"}
    )
    wide["M2_minus_M0_NRMSE"] = wide.M2_NRMSE - wide.M0_NRMSE
    wide["M2_improves_prediction"] = wide.M2_minus_M0_NRMSE < 0
    mod.save_csv(wide.reset_index(), outdir / "Step6_Selected_M2_vs_M0_Comparison.csv")
    out = []
    for outcome in mod.YCOL:
        z = local[(local.Outcome == outcome) & (local.Model == "M2_integrated") & (local.QC == "PASS")]
        for variable in mod.MODELS["M2_integrated"]:
            values = z["Beta_" + variable].dropna()
            out.append(
                dict(
                    Outcome=outcome,
                    Variable=variable,
                    N_passed=len(values),
                    Fraction_passed=len(values) / 155.0,
                    Median_beta_std=float(values.median()) if len(values) else np.nan,
                    P25_beta_std=float(values.quantile(0.25)) if len(values) else np.nan,
                    P75_beta_std=float(values.quantile(0.75)) if len(values) else np.nan,
                    Positive_fraction=float((values > 0).mean()) if len(values) else np.nan,
                )
            )
    mod.save_csv(pd.DataFrame(out), outdir / "Step6_Selected_M2_Coefficient_Summary.csv")
    return local, smry, cv, wide


def make_plots(sel, sens, chosen, outdir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # CV score grid; marked eligible cells and selected choice
    svals = sorted(sel.SpatialBandwidth_km.unique())
    tvals = sorted(sel.TemporalBandwidth_years.unique())
    lookup = sel.set_index(["SpatialBandwidth_km", "TemporalBandwidth_years"])
    arr = np.array(
        [
            [
                lookup.loc[(s, t), "BalancedCV_MeanNRMSE"] if lookup.loc[(s, t), "Eligible"] else np.nan
                for t in tvals
            ]
            for s in svals
        ]
    )
    fig, ax = plt.subplots(figsize=(8.3, 5.4))
    cm = plt.get_cmap("viridis").copy()
    cm.set_bad("#eeeeee")
    im = ax.imshow(arr, aspect="auto", cmap=cm)
    for i, s in enumerate(svals):
        for j, t in enumerate(tvals):
            val = arr[i, j]
            if np.isfinite(val):
                ax.text(
                    j,
                    i,
                    f"{val:.3f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if val > np.nanquantile(arr, 0.55) else "black",
                )
            else:
                ax.text(j, i, "QC fail", ha="center", va="center", fontsize=8, color="#6c6c6c")
    xx = tvals.index(float(chosen.TemporalBandwidth_years))
    yy = svals.index(float(chosen.SpatialBandwidth_km))
    ax.add_patch(plt.Rectangle((xx - 0.48, yy - 0.48), 0.96, 0.96, fill=False, lw=2.8, edgecolor="red"))
    ax.set_xticks(range(len(tvals)), [f"{t:g}" for t in tvals])
    ax.set_yticks(range(len(svals)), [f"{s:g}" for s in svals])
    ax.set_xlabel("Temporal bandwidth (years)")
    ax.set_ylabel("Spatial bandwidth (km)")
    ax.set_title("M2 blocked cross-validation: balanced normalized RMSE")
    fig.colorbar(im, ax=ax, label="Mean NRMSE (lower better)")
    fig.tight_layout()
    fig.savefig(outdir / "Step6_Bandwidth_CV_Heatmap.png", dpi=220, bbox_inches="tight")
    fig.savefig(outdir / "Step6_Bandwidth_CV_Heatmap.pdf", bbox_inches="tight")
    plt.close(fig)
    # GCR/LCR coefficient medians across candidates
    outcomes = list(sens.Outcome.unique())
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.1), sharex=True)
    for ax, out in zip(axes.flat, outcomes):
        for v, marker in [("GCR", "o"), ("LCR", "s")]:
            subset = sens[(sens.Outcome == out) & (sens.Variable == v)]
            # Average over temporal bandwidth options at each space bandwidth
            grouped = (
                subset.groupby("SpatialBandwidth_km")["MedianBeta"]
                .agg(["mean", "min", "max"])
                .sort_index()
            )
            ax.plot(grouped.index, grouped["mean"], marker=marker, label=v)
            ax.fill_between(grouped.index, grouped["min"], grouped["max"], alpha=0.12)
        ax.axhline(0, color="grey", lw=0.9)
        ax.axvline(chosen.SpatialBandwidth_km, color="black", ls=":", lw=1)
        ax.set_title(out)
        ax.grid(alpha=0.18)
    axes[0, 0].legend(loc="best")
    fig.supxlabel("Spatial bandwidth (km)")
    fig.supylabel("Median standardized coefficient")
    fig.suptitle("GCR / LCR bandwidth sensitivity (temporal-bw range shown)")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(outdir / "Step6_GCR_LCR_Bandwidth_Medians.png", dpi=220, bbox_inches="tight")
    fig.savefig(outdir / "Step6_GCR_LCR_Bandwidth_Medians.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default=str(ROOT / "Step2_Master_31province_5period_panel.csv"))
    p.add_argument("--outdir", default=str(ROOT))
    p.add_argument("--step5-script", default=None)
    p.add_argument("--spatial-bws", type=parse_bws, default=parse_bws("900,1400,1900,2500,3200,4000"))
    p.add_argument("--temporal-bws", type=parse_bws, default=parse_bws("3,5,7,10,15"))
    p.add_argument("--min-pass-fraction", type=float, default=0.95)
    p.add_argument("--selection-weight-province", type=float, default=0.5)
    p.add_argument(
        "--selection-policy",
        choices=["min-cv", "locality-near-optimal"],
        default="locality-near-optimal",
        help="min-cv: select minimum CV; locality-near-optimal: select smallest spatial bandwidth within CV tolerance",
    )
    p.add_argument(
        "--cv-tolerance-percent",
        type=float,
        default=0.5,
        help="Allowed percentage increase in balanced CV NRMSE for the locality-prioritized choice; default 0.5%%",
    )
    p.add_argument("--max-condition", type=float, default=50.0)
    p.add_argument("--max-local-vif", type=float, default=10.0)
    p.add_argument("--no-figures", action="store_true")
    args = p.parse_args()
    if not (0 <= args.selection_weight_province <= 1):
        p.error("selection weight must be in [0,1]")
    if not (0 < args.min_pass_fraction <= 1):
        p.error("min pass fraction must be in (0,1]")
    if args.cv_tolerance_percent < 0:
        p.error("CV tolerance percent must be non-negative")
    if BASE_SPACE not in args.spatial_bws or BASE_TIME not in args.temporal_bws:
        p.error("For baseline sensitivity, include 2500 in --spatial-bws and 10 in --temporal-bws")
    here = Path(__file__).resolve().parent
    step5path = Path(args.step5_script) if args.step5_script else here / "step5_gtwr.py"
    mod = import_step5(step5path)
    df = mod.read_data(Path(args.input))
    check_ids(df)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    print("Source panel:", args.input, flush=True)
    print("Source GTWR function:", step5path, flush=True)
    print(
        f"Candidate grid: {len(args.spatial_bws)} × {len(args.temporal_bws)} = {len(args.spatial_bws) * len(args.temporal_bws)}",
        flush=True,
    )
    base = prepare_baseline(mod, df, args.max_condition, args.max_local_vif)
    grid, sens, selection, chosen = calc_grid(
        mod,
        df,
        args.spatial_bws,
        args.temporal_bws,
        base,
        args.min_pass_fraction,
        args.selection_weight_province,
        args.max_condition,
        args.max_local_vif,
    )
    mod.save_csv(grid, outdir / "Step6_BandwidthGrid_ModelAndCV.csv")
    mod.save_csv(sens, outdir / "Step6_GCR_LCR_Sensitivity.csv")
    if chosen is None:
        mod.save_csv(selection, outdir / "Step6_Bandwidth_Selection.csv")
        raise RuntimeError(
            "No bandwidth passed strict QC and complete blocked CV. Examine Step6_Bandwidth_Selection.csv; broaden candidate bandwidth range."
        )
    bestcv = chosen.copy()
    bestscore = float(bestcv.BalancedCV_MeanNRMSE)
    selection["CV_Excess_Percent"] = 100 * (selection.BalancedCV_MeanNRMSE / bestscore - 1)
    selection["Within_CV_Tolerance"] = selection.Eligible & (
        selection.CV_Excess_Percent <= args.cv_tolerance_percent + 1e-10
    )
    if args.selection_policy == "locality-near-optimal":
        # A transparent trade-off, NOT selection based on expected GCR/LCR signs.
        # Among CV-near-optimal QC-passing candidates choose the narrowest spatial BW,
        # then shorter temporal BW; the user can choose --selection-policy min-cv.
        chosen = (
            selection[selection.Within_CV_Tolerance]
            .sort_values(["SpatialBandwidth_km", "TemporalBandwidth_years", "BalancedCV_MeanNRMSE"])
            .iloc[0]
        )
    selection["BestCV"] = (selection.SpatialBandwidth_km == float(bestcv.SpatialBandwidth_km)) & (
        selection.TemporalBandwidth_years == float(bestcv.TemporalBandwidth_years)
    )
    selection["SelectedForRefit"] = (
        selection.SpatialBandwidth_km == float(chosen.SpatialBandwidth_km)
    ) & (selection.TemporalBandwidth_years == float(chosen.TemporalBandwidth_years))
    mod.save_csv(selection, outdir / "Step6_Bandwidth_Selection.csv")
    s = float(chosen.SpatialBandwidth_km)
    t = float(chosen.TemporalBandwidth_years)
    print(
        f"\nCV MINIMUM: spatial={bestcv.SpatialBandwidth_km:g} km; temporal={bestcv.TemporalBandwidth_years:g} years; score={bestscore:.6f}",
        flush=True,
    )
    print(
        f"REFIT SELECTED ({args.selection_policy}): spatial={s:g} km; temporal={t:g} years; score={chosen.BalancedCV_MeanNRMSE:.6f}; excess={chosen.CV_Excess_Percent:.3f}%",
        flush=True,
    )
    # across *all eligible* alternative bandwidths: stability statistics for GCR/LCR
    elig = selection[selection.Eligible][["SpatialBandwidth_km", "TemporalBandwidth_years"]]
    ss = sens.merge(elig, on=["SpatialBandwidth_km", "TemporalBandwidth_years"], how="inner")
    stability = []
    for (out, var), sub in ss.groupby(["Outcome", "Variable"], sort=True):
        baseline = sub[
            (sub.SpatialBandwidth_km == BASE_SPACE) & (sub.TemporalBandwidth_years == BASE_TIME)
        ]
        ref = baseline.iloc[0] if len(baseline) else None
        current = sub[(sub.SpatialBandwidth_km == s) & (sub.TemporalBandwidth_years == t)].iloc[0]
        signs = sub.MedianDirection
        nonzero = signs[signs != "near_zero"]
        stability.append(
            dict(
                Outcome=out,
                Variable=var,
                EligibleBandwidths=len(sub),
                BaselineMedian=float(ref.MedianBeta) if ref is not None else np.nan,
                ChosenMedian=float(current.MedianBeta),
                BaselineDirection=str(ref.MedianDirection) if ref is not None else "",
                ChosenDirection=str(current.MedianDirection),
                SameMedianDirection_vs_Baseline=(str(ref.MedianDirection) == str(current.MedianDirection))
                if ref is not None
                else np.nan,
                ShareBandwidthsSameMedianDirection_asBaseline=(
                    float((signs == ref.MedianDirection).mean()) if ref is not None else np.nan
                ),
                ShareBandwidthsNearZeroMedian=float((signs == "near_zero").mean()),
                ShareNonzeroBandwidthsSameSignAsBaseline=(
                    float((nonzero == ref.MedianDirection).mean())
                    if len(nonzero) and ref is not None
                    else np.nan
                ),
                MedianLocalSignAgreement_vs_Baseline=float(sub.LocalSignAgreement_vs_Baseline.median()),
                MinLocalSignAgreement_vs_Baseline=float(sub.LocalSignAgreement_vs_Baseline.min()),
                ChosenLocalSignAgreement_vs_Baseline=float(current.LocalSignAgreement_vs_Baseline),
                ChosenProvinceRankSpearman_vs_Baseline=float(current.ProvinceRankSpearman_vs_Baseline),
                MedianProvinceRankSpearman_vs_Baseline=float(
                    sub.ProvinceRankSpearman_vs_Baseline.median()
                ),
                ChosenProvinceMeanSD=float(current.ProvinceMeanSD),
                ChosenProvinceMeanSD_vs_Baseline=float(current.ProvinceMeanSD_vs_Baseline),
                ChosenMeanWithinPeriodSpatialSD=float(current.MeanWithinPeriodSpatialSD),
                ChosenNearZeroFraction=float(current.NearZeroFraction_AbsBetaUnder005),
            )
        )
    stable = pd.DataFrame(stability)
    mod.save_csv(stable, outdir / "Step6_GCR_LCR_Stability_Summary.csv")
    loc, summary, cv, cmp = reestimate_full(mod, df, s, t, outdir, args.max_condition, args.max_local_vif)
    meta = {
        "version": VERSION,
        "input_path": str(args.input),
        "GTWR_core": str(step5path),
        "samples": 155,
        "provinces": 31,
        "periods": 5,
        "outcomes": list(mod.YCOL),
        "baseline": {"spatial_km": BASE_SPACE, "temporal_years": BASE_TIME},
        "selection_method": "CV minimum, or locality-prioritized smallest spatial bandwidth within relative CV tolerance; all choices restricted to QC eligible candidates",
        "selection_policy": args.selection_policy,
        "cv_tolerance_percent": args.cv_tolerance_percent,
        "cv_best_spatial_km": float(bestcv.SpatialBandwidth_km),
        "cv_best_temporal_years": float(bestcv.TemporalBandwidth_years),
        "cv_best_balanced_nrmse": bestscore,
        "selected_cv_excess_percent": float(chosen.CV_Excess_Percent),
        "selection_weight_province": args.selection_weight_province,
        "minimum_pass_fraction_per_outcome": args.min_pass_fraction,
        "selected_spatial_km": s,
        "selected_temporal_years": t,
        "selected_balanced_cv_mean_nrmse": float(chosen.BalancedCV_MeanNRMSE),
        "selected_province_cv_mean_nrmse": float(chosen.ProvinceCV_MeanNRMSE),
        "selected_period_cv_mean_nrmse": float(chosen.PeriodCV_MeanNRMSE),
        "spatial_candidates_km": args.spatial_bws,
        "temporal_candidates_years": args.temporal_bws,
        "eligible_candidates": int(selection.Eligible.sum()),
        "caution": "CV used for tuning is NOT an independent unbiased final generalization estimate. Bandwidth selection does not establish significance or causality.",
    }
    (outdir / "Step6_Selected_Bandwidth.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not args.no_figures:
        make_plots(selection, sens, chosen, outdir)
    print("\nSTEP6 COMPLETE. Existing Step5 results have NOT been overwritten.", flush=True)
    print("Selected bandwidth:", s, "km,", t, "years", flush=True)
    print("Main revised Fig7 input:", outdir / "Step6_Selected_GTWR_Local_Coefficients.csv", flush=True)
    print("Sensitivity table:", outdir / "Step6_GCR_LCR_Stability_Summary.csv", flush=True)
    print("Selection table:", outdir / "Step6_Bandwidth_Selection.csv", flush=True)
    if s in [min(args.spatial_bws), max(args.spatial_bws)] or t in [
        min(args.temporal_bws),
        max(args.temporal_bws),
    ]:
        print(
            "WARNING: Selected optimum lies on tested-grid boundary. Consider extending grid before a definitive claim.",
            flush=True,
        )
    if ((summary.Model == "M2_integrated") & (summary.FractionPassQC < args.min_pass_fraction)).any():
        print(
            "WARNING: Selected bandwidth had a QC pass fraction below the specified threshold (unexpected).",
            flush=True,
        )
    print("Descriptive interval-change GTWR only: no causality/local-p-value claims.", flush=True)


if __name__ == "__main__":
    main()
