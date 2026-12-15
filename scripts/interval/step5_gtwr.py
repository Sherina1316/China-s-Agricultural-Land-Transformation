"""Interval-change GTWR with a Gaussian kernel, local diagnostics and blocked prediction checks."""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("outputs/interval")
XCOL = {
    "dSSN": "DPC1_per_year",
    "dGM": "DPC2_per_year",
    "dIPLG": "DPC3_per_year",
    "dRW": "DPC4_per_year",
    "GCR": "GCR_pp_per_year",
    "LCR": "LCR_pp_per_year",
}
YCOL = {
    "CWE": "DCWE_per_year",
    "SDR": "DSDR_per_year",
    "RHI": "DRHI_per_year",
    "HQ": "DHQ_per_year",
    "CS": "DCS_per_year",
    "NDR": "DNDR_per_year",
}
MODELS = {
    "M0_4PC_change": ["dSSN", "dGM", "dIPLG", "dRW"],
    "M1_CACD_only": ["GCR", "LCR"],
    "M2_integrated": ["dSSN", "dGM", "dIPLG", "dRW", "GCR", "LCR"],
}
PERIODS = ["2000-2005", "2005-2010", "2010-2015", "2015-2020", "2020-2023"]


def read_data(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Step2 panel missing: {path}")
    df = pd.read_csv(path, encoding="utf-8-sig")
    cols = [
        "Province",
        "Period",
        "StartYear",
        "EndYear",
        "MidYear",
        "x",
        "y",
        *XCOL.values(),
        *YCOL.values(),
    ]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Step2 panel missing columns: {missing}")
    df["Province"] = df["Province"].astype(str).str.strip()
    df["Period"] = df["Period"].astype(str).str.strip()
    if (
        len(df) != 155
        or df.Province.nunique() != 31
        or set(df.Period) != set(PERIODS)
        or df.duplicated(["Province", "Period"]).any()
        or (df.groupby("Province").Period.nunique() != 5).any()
    ):
        raise ValueError("Expected 155 unique rows for 31 provinces and five intervals")
    for col in cols[2:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    numeric = [c for c in cols if c not in ["Province", "Period"]]
    if not np.isfinite(df[numeric].to_numpy(float)).all():
        raise ValueError("Non-finite input in Step 2 panel")
    if not ((df.x.between(-180, 180)) & (df.y.between(-90, 90))).all():
        raise ValueError("Expected WGS84 longitude and latitude")
    if not (df["EndYear"].to_numpy() > df["StartYear"].to_numpy()).all():
        raise ValueError("Invalid start or end year")
    if not np.allclose(df.MidYear, (df.StartYear + df.EndYear) / 2):
        raise ValueError("MidYear inconsistent with interval endpoints")
    for period in PERIODS:
        begin, end = map(int, period.split("-"))
        subset = df.loc[df.Period == period]
        if not (subset.StartYear.eq(begin) & subset.EndYear.eq(end)).all():
            raise ValueError("Period label does not match its endpoints")
        if "Duration" in subset and not subset.Duration.eq(end - begin).all():
            raise ValueError("Duration does not match interval endpoints")
    for k, v in {**XCOL, **YCOL}.items():
        df[k] = df[v].astype(float)
    if {"GCR_pct", "LCR_pct", "Duration"}.issubset(df.columns):
        for v in ["GCR", "LCR"]:
            if not np.allclose(df[f"{v}_pct"] / df["Duration"], df[v]):
                raise ValueError(f"{v} annualized rate disagrees with total")
    return df.sort_values(["Province", "StartYear"]).reset_index(drop=True)


def haversine_matrix(lon_1, lat_1, lon_2, lat_2):
    a = np.radians(np.asarray(lat_1, float))[:, None]
    b = np.radians(np.asarray(lat_2, float))[None, :]
    dlo = np.radians(np.asarray(lon_2, float))[None, :] - np.radians(np.asarray(lon_1, float))[:, None]
    dla = b - a
    hh = np.sin(dla / 2) ** 2 + np.cos(a) * np.cos(b) * np.sin(dlo / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(np.clip(hh, 0, 1)))


def weight_matrix(training: pd.DataFrame, query: pd.DataFrame, space_bw: float, time_bw: float):
    ds = haversine_matrix(query.x, query.y, training.x, training.y)
    dt = np.abs(query.MidYear.to_numpy(float)[:, None] - training.MidYear.to_numpy(float)[None, :])
    return np.exp(-0.5 * ((ds / space_bw) ** 2 + (dt / time_bw) ** 2))


def standard_fit(training: pd.DataFrame, xvars, outcome):
    xx = training[xvars].to_numpy(float)
    yy = training[outcome].to_numpy(float)
    mean = xx.mean(axis=0)
    sd = xx.std(axis=0, ddof=1)
    ym = float(yy.mean())
    ys = float(yy.std(ddof=1))
    if np.any(sd <= 1e-15) or ys <= 1e-15:
        raise ValueError(f"{outcome} / {xvars} contains a constant variable")
    return mean, sd, ym, ys


def local_estimate(trainX, trainY, queryX, W, xvars, max_condition=50.0, max_vif=10.0, diagnostics=True):
    """Local regression coefficients on globally/training standardized data.

    Important: local VIF/condition numbers are diagnostics; coefficients from
    numerically deficient fits are NA. VIF > 10 is flagged but retained so
    readers can inspect its behaviour; high-VIF fits are excluded from plots.
    """
    n_train, p = trainX.shape
    xt = np.column_stack([np.ones(n_train), trainX])
    xq = np.column_stack([np.ones(len(queryX)), queryX])
    betas = np.full((len(queryX), p + 1), np.nan)
    predicted = np.full(len(queryX), np.nan)
    neff = np.full(len(queryX), np.nan)
    condition = np.full(len(queryX), np.nan)
    max_vifs = np.full(len(queryX), np.nan)
    quality = []
    minimum_effective = max(20, 3 * (p + 1))
    for i in range(len(queryX)):
        w = W[i]
        sw = np.sqrt(w)
        neff[i] = w.sum() ** 2 / float(w @ w) if (w @ w) > 0 else 0.0
        xw = xt * sw[:, None]
        yw = trainY * sw
        condition[i] = float(np.linalg.cond(xw))
        if neff[i] < minimum_effective:
            quality.append("LOW_EFFECTIVE_N")
            continue
        if not np.isfinite(condition[i]) or condition[i] > max_condition:
            quality.append("HIGH_CONDITION")
            continue
        if np.linalg.matrix_rank(xw) < p + 1:
            quality.append("RANK_DEFICIENT")
            continue
        if diagnostics:
            vifs = []
            for col in range(1, p + 1):
                others = [k for k in range(p + 1) if k != col]
                residual = (
                    xw[:, col] - xw[:, others] @ np.linalg.lstsq(xw[:, others], xw[:, col], rcond=None)[0]
                )
                ssres = float(residual @ residual)
                mean_w = float((w @ xt[:, col]) / w.sum())
                sstot = float(w @ ((xt[:, col] - mean_w) ** 2))
                vifs.append(sstot / ssres if ssres > 1e-14 * sstot else np.inf)
            max_vifs[i] = max(vifs)
        beta = np.linalg.lstsq(xw, yw, rcond=1e-12)[0]
        betas[i] = beta
        predicted[i] = xq[i] @ beta
        if diagnostics and max_vifs[i] > max_vif:
            quality.append("HIGH_LOCAL_VIF")
        else:
            quality.append("PASS")
    return predicted, betas, neff, condition, max_vifs, np.asarray(quality)


def estimate_one(df, outcome, model, variables, space_bw, time_bw, cond_max, vif_max):
    xm, xs, ym, ys = standard_fit(df, variables, outcome)
    tx = (df[variables].to_numpy(float) - xm) / xs
    ty = (df[outcome].to_numpy(float) - ym) / ys
    w = weight_matrix(df, df, space_bw, time_bw)
    pred, beta, neff, cond, localvif, qc = local_estimate(
        tx, ty, tx, w, variables, cond_max, vif_max, True
    )
    o = df[["Province", "Period", "StartYear", "EndYear", "MidYear", "x", "y"]].copy()
    o["Outcome"] = outcome
    o["Model"] = model
    o["Actual_standardized"] = ty
    o["Fitted_standardized"] = pred
    o["Residual_standardized"] = ty - pred
    o["EffectiveN"] = neff
    o["ConditionNumber"] = cond
    o["MaxLocalVIF"] = localvif
    o["QC"] = qc
    for k, name in enumerate(["Intercept"] + variables):
        o["Beta_" + name] = beta[:, k]
    # fitted raw values and raw residual; coefficients remain standardized
    o["Fitted_original_units"] = pred * ys + ym
    o["Residual_original_units"] = df[outcome].to_numpy() - o["Fitted_original_units"]
    good = (qc == "PASS") & np.isfinite(pred)
    all_finite = np.isfinite(pred)
    metrics = dict(
        Outcome=outcome,
        Model=model,
        N=len(df),
        Predictors=len(variables),
        SpatialBandwidth_km=space_bw,
        TemporalBandwidth_years=time_bw,
        PassedQC=int(good.sum()),
        FractionPassQC=float(good.mean()),
        FittedCoverage=float(all_finite.mean()),
        MaximumCondition=float(np.nanmax(cond)),
        MaximumLocalVIF=float(np.nanmax(localvif)) if np.isfinite(localvif).any() else np.nan,
        MedianEffectiveN=float(np.median(neff)),
    )
    if all_finite.all():
        resid = df[outcome].to_numpy() - o["Fitted_original_units"].to_numpy()
        metrics["InSample_RMSE"] = float(np.sqrt(np.mean(resid**2)))
        metrics["InSample_NRMSE"] = metrics["InSample_RMSE"] / ys
        metrics["InSample_R2"] = float(
            1 - np.sum(resid**2) / np.sum((df[outcome] - df[outcome].mean()) ** 2)
        )
    else:
        for k in ["InSample_RMSE", "InSample_NRMSE", "InSample_R2"]:
            metrics[k] = np.nan
    return o, metrics


def blocked_cv(df, outcome, model, variables, space_bw, time_bw, cond_max, vif_max, scheme):
    from sklearn.model_selection import GroupKFold

    group = df["Province"] if scheme == "Province" else df["Period"]
    n_splits = 5
    cv = GroupKFold(n_splits=n_splits)
    y = df[outcome].to_numpy(float)
    ypred = np.full(len(df), np.nan)
    for tr, te in cv.split(df, groups=group):
        train = df.iloc[tr]
        test = df.iloc[te]
        xm, xs, ym, ys = standard_fit(train, variables, outcome)
        x_train = (train[variables].to_numpy(float) - xm) / xs
        x_query = (test[variables].to_numpy(float) - xm) / xs
        y_train = (train[outcome].to_numpy(float) - ym) / ys
        W = weight_matrix(train, test, space_bw, time_bw)
        pred, _, _, _, _, _ = local_estimate(
            x_train, y_train, x_query, W, variables, cond_max, vif_max, diagnostics=False
        )
        ypred[te] = pred * ys + ym
    valid = np.isfinite(ypred)
    result = dict(
        Outcome=outcome,
        Model=model,
        Holdout=scheme,
        N=len(y),
        Predictions=int(valid.sum()),
        Coverage=float(valid.mean()),
        SpatialBandwidth_km=space_bw,
        TemporalBandwidth_years=time_bw,
    )
    if valid.any():
        err = y[valid] - ypred[valid]
        result["RMSE"] = float(np.sqrt(np.mean(err**2)))
        result["NRMSE"] = result["RMSE"] / float(y.std(ddof=1))
        result["MAE"] = float(np.mean(np.abs(err)))
        result["CV_R2_on_predicted_subset"] = (
            float(1 - np.sum(err**2) / np.sum((y[valid] - y[valid].mean()) ** 2))
            if valid.sum() > 1
            else np.nan
        )
    else:
        result.update(RMSE=np.nan, NRMSE=np.nan, MAE=np.nan, CV_R2_on_predicted_subset=np.nan)
    return result


def save_csv(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig")


def make_figure(df_coef, summary, outdir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    vars_ = MODELS["M2_integrated"]
    ylabels = list(YCOL)
    mat = np.full((len(ylabels), len(vars_)), np.nan)
    nvalid = np.zeros(mat.shape, int)
    for i, y in enumerate(ylabels):
        subset = df_coef[
            (df_coef.Outcome == y) & (df_coef.Model == "M2_integrated") & (df_coef.QC == "PASS")
        ]
        for j, v in enumerate(vars_):
            val = subset["Beta_" + v].dropna()
            nvalid[i, j] = len(val)
            if len(val) > 0:
                mat[i, j] = val.median()
    if not np.isfinite(mat).any():
        warnings.warn("M2 has no QC-passing fits. Skipping diagnostics plot.")
        return
    fig, ax = plt.subplots(figsize=(9.3, 5.7))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#eeeeee")
    vmax = max(float(np.nanpercentile(np.abs(mat), 95)), 0.1)
    img = ax.imshow(mat, aspect="auto", cmap=cmap, norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax))
    ax.set_xticks(np.arange(len(vars_)), vars_, fontsize=10)
    ax.set_yticks(np.arange(len(ylabels)), ylabels, fontsize=11)
    ax.set_title("GTWR | Median standardized local coefficients (M2)", pad=14, fontsize=12)
    for i in range(len(ylabels)):
        for j in range(len(vars_)):
            if np.isfinite(mat[i, j]):
                ax.text(
                    j,
                    i,
                    f"{mat[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if abs(mat[i, j]) > 0.7 * vmax else "#252525",
                )
    ax.axvline(3.5, color="black", lw=1.1, linestyle="--")
    cb = fig.colorbar(img, ax=ax, shrink=0.81, pad=0.03)
    cb.set_label("Coefficient (standardized)", fontsize=10)
    fig.text(
        0.08,
        0.014,
        "Descriptive local associations; cells are province-period medians among QC-passing estimates. No local p-values.",
        fontsize=8,
    )
    fig.tight_layout(rect=[0, 0.035, 1, 1])
    fig.savefig(outdir / "Step5_M2_Median_Diagnostic.png", dpi=300, bbox_inches="tight")
    fig.savefig(outdir / "Step5_M2_Median_Diagnostic.pdf", bbox_inches="tight")
    plt.close(fig)
    return mat, nvalid


def main():
    p = argparse.ArgumentParser(description="Step5 independent local GTWR coefficient estimation")
    p.add_argument("--input", default=str(ROOT / "Step2_Master_31province_5period_panel.csv"))
    p.add_argument("--outdir", default=str(ROOT))
    p.add_argument("--spatial-bw", type=float, default=2500.0)
    p.add_argument("--temporal-bw", type=float, default=10.0)
    p.add_argument("--max-condition", type=float, default=50.0)
    p.add_argument("--max-local-vif", type=float, default=10.0)
    p.add_argument("--skip-cv", action="store_true")
    p.add_argument("--no-figure", action="store_true")
    args = p.parse_args()
    if args.spatial_bw <= 0 or args.temporal_bw <= 0:
        p.error("bandwidth must be positive")
    df = read_data(Path(args.input))
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    localrows = []
    sums = []
    cvs = []
    for y in YCOL:
        for model, variables in MODELS.items():
            print(f"Fit {y} / {model}...", flush=True)
            z, summ = estimate_one(
                df,
                y,
                model,
                variables,
                args.spatial_bw,
                args.temporal_bw,
                args.max_condition,
                args.max_local_vif,
            )
            localrows.append(z)
            sums.append(summ)
            if not args.skip_cv:
                for scheme in ["Province", "Period"]:
                    cvs.append(
                        blocked_cv(
                            df,
                            y,
                            model,
                            variables,
                            args.spatial_bw,
                            args.temporal_bw,
                            args.max_condition,
                            args.max_local_vif,
                            scheme,
                        )
                    )
    loc = pd.concat(localrows, ignore_index=True)
    sumdf = pd.DataFrame(sums)
    save_csv(loc, outdir / "Step5_GTWR_Local_Coefficients.csv")
    save_csv(sumdf, outdir / "Step5_GTWR_Model_Summary.csv")
    if cvs:
        cvdf = pd.DataFrame(cvs)
        save_csv(cvdf, outdir / "Step5_GTWR_Blocked_CV.csv")
        wide = cvdf[cvdf.Holdout == "Province"].pivot(index="Outcome", columns="Model", values="NRMSE")
        wide = wide.rename(
            columns={"M0_4PC_change": "M0_NRMSE", "M1_CACD_only": "M1_NRMSE", "M2_integrated": "M2_NRMSE"}
        )
        wide["M2_minus_M0_NRMSE"] = wide.M2_NRMSE - wide.M0_NRMSE
        wide["M2_improves_prediction"] = wide["M2_minus_M0_NRMSE"] < 0
        save_csv(wide.reset_index(), outdir / "Step5_M2_vs_M0_Comparison.csv")
    # coefficient summary for paper -- passing estimates only
    paper = []
    for outcome in YCOL:
        subset = loc[(loc.Outcome == outcome) & (loc.Model == "M2_integrated")]
        passes = subset[subset.QC == "PASS"]
        for v in MODELS["M2_integrated"]:
            z = passes["Beta_" + v].dropna()
            paper.append(
                dict(
                    Outcome=outcome,
                    Variable=v,
                    N_passed=len(z),
                    Fraction_passed=len(z) / len(subset),
                    Median_beta_std=float(z.median()) if len(z) else np.nan,
                    P25_beta_std=float(z.quantile(0.25)) if len(z) else np.nan,
                    P75_beta_std=float(z.quantile(0.75)) if len(z) else np.nan,
                    Positive_fraction=float((z > 0).mean()) if len(z) else np.nan,
                )
            )
    save_csv(pd.DataFrame(paper), outdir / "Step5_M2_Coefficient_Summary.csv")
    if not args.no_figure:
        make_figure(loc, sumdf, outdir)
    if (sumdf.FractionPassQC < 0.9).any():
        print(
            "WARNING: some models have <90% local fits passing QC; do NOT interpret these local coefficients as stable.",
            flush=True,
        )
    print("STEP5 COMPLETE: 155 rows, 31 provinces, 6 outcomes, 3 models.", flush=True)
    print(f"Output: {outdir}", flush=True)
    print(
        "Bandwidth fixed for reproducible comparison, not claimed to be optimized or equal to original manuscript GTWR.",
        flush=True,
    )
    print(
        "M2 local coefficients descriptive; do not interpret as causal effects or local significance.",
        flush=True,
    )


if __name__ == "__main__":
    main()
