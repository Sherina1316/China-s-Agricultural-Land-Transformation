"""Two-way fixed effects, province-clustered inference, within VIF and auxiliary grouped prediction checks."""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from sklearn.model_selection import GroupKFold

DEFAULT_DIR = Path("outputs/interval")
XMAP = {
    "dSSN": "DPC1_per_year",
    "dGM": "DPC2_per_year",
    "dIPLG": "DPC3_per_year",
    "dRW": "DPC4_per_year",
    "GCR": "GCR_pp_per_year",
    "LCR": "LCR_pp_per_year",
}
YMAP = {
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


def read_panel(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing panel: {path}\nRun Step 2 first.")
    d = pd.read_csv(path, encoding="utf-8-sig")
    req = ["Province", "Period", "StartYear", "EndYear", *XMAP.values(), *YMAP.values()]
    absent = [c for c in req if c not in d]
    if absent:
        raise ValueError(f"Missing Step 2 fields: {absent}\nColumns: {list(d.columns)}")
    d["Province"] = d["Province"].astype(str).str.strip()
    d["Period"] = d["Period"].astype(str).str.strip()
    if d.duplicated(["Province", "Period"]).any():
        raise ValueError("Province + Period must be unique")
    if set(d["Period"]) != set(PERIODS):
        raise ValueError(f"Period must match the five intervals, found {sorted(d['Period'].unique())}")
    for c in [*XMAP.values(), *YMAP.values()]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    for alias, source in {**XMAP, **YMAP}.items():
        d[alias] = d[source]
    needed = list(XMAP) + list(YMAP)
    if not np.isfinite(d[needed].to_numpy(float)).all():
        bad = d.loc[~np.isfinite(d[needed].to_numpy(float)).all(axis=1), ["Province", "Period"]]
        raise ValueError(
            f"Non-finite predictors or outcomes. Inspect the source rows:\n{bad.to_string(index=False)}"
        )
    d = d.sort_values(["Province", "StartYear"]).reset_index(drop=True)
    n_prov, n = d["Province"].nunique(), len(d)
    if n != 155 or n_prov != 31:
        raise ValueError(f"Expected 31 provinces and 155 rows, got {n_prov} provinces / {n} rows")
    each = d.groupby("Province")["Period"].nunique()
    if not (each == 5).all():
        raise ValueError("Each province must span five intervals")
    # GCR_pct/LCR_pct to pp/year consistency check
    if {"GCR_pct", "LCR_pct", "Duration"}.issubset(d.columns):
        for x in ["GCR", "LCR"]:
            err = d[f"{x}_pct"].to_numpy() / d["Duration"].to_numpy() - d[f"{x}_pp_per_year"].to_numpy()
            if np.nanmax(abs(err)) > 1e-7:
                raise ValueError(f"{x} annualized rates inconsistent with interval totals")
    return d


def standardize_inplace(d: pd.DataFrame):
    scales = {}
    for c in [*XMAP, *YMAP]:
        mu = float(d[c].mean())
        sd = float(d[c].std(ddof=1))
        if not np.isfinite(sd) or sd <= 1e-15:
            raise ValueError(f"Zero variance in {c}")
        d[f"z_{c}"] = (d[c] - mu) / sd
        scales[c] = {"mean": mu, "sd": sd}
    return scales


def fixed_effects_matrix(d: pd.DataFrame) -> np.ndarray:
    province = pd.get_dummies(d["Province"], drop_first=True, dtype=float)
    period = pd.get_dummies(d["Period"], drop_first=True, dtype=float)
    return np.column_stack([np.ones(len(d)), province.to_numpy(), period.to_numpy()])


def within_vif(d: pd.DataFrame) -> pd.DataFrame:
    """Residualize predictors on province and interval indicators before calculating VIF."""
    fe = fixed_effects_matrix(d)
    pinv_fe = np.linalg.pinv(fe)
    rows = []
    for model_name in ["M0_4PC_change", "M2_integrated"]:
        xs = MODELS[model_name]
        x = d[[f"z_{v}" for v in xs]].to_numpy(float)
        w = x - fe @ (pinv_fe @ x)
        rank = int(np.linalg.matrix_rank(w))
        svals = np.linalg.svd(w, compute_uv=False)
        cond = float(svals[0] / svals[-1]) if svals[-1] > 1e-12 else np.inf
        for j, v in enumerate(xs):
            yy = w[:, j]
            others = np.delete(w, j, axis=1)
            if len(xs) < 2 or np.var(yy) < 1e-20:
                vif = np.nan
            else:
                bhat = np.linalg.lstsq(others, yy, rcond=None)[0]
                resid = yy - others @ bhat
                rss = float(resid @ resid)
                tss = float(yy @ yy)
                vif = tss / rss if rss > 1e-15 * tss else np.inf
            rows.append(
                dict(
                    Model=model_name,
                    Variable=v,
                    FE_within_VIF=vif,
                    VIF_ge_5=bool(vif >= 5),
                    VIF_ge_10=bool(vif >= 10),
                    FE_residualized_design_condition_number=cond,
                    FE_residualized_design_rank=rank,
                    Number_of_predictors=len(xs),
                    N=len(d),
                )
            )
    return pd.DataFrame(rows)


def fit_models(d: pd.DataFrame, scales: dict):
    coefs, comps, fits = [], [], {}
    for yname in YMAP:
        fits[yname] = {}
        for model_name, vars_ in MODELS.items():
            rhs = " + ".join([f"z_{v}" for v in vars_])
            formula = f"z_{yname} ~ {rhs} + C(Province) + C(Period)"
            # small sample: use t and CR1 clustered covariance at province level
            result = smf.ols(formula, data=d).fit(
                cov_type="cluster",
                cov_kwds={"groups": d["Province"], "use_correction": True, "df_correction": True},
                use_t=True,
            )
            fits[yname][model_name] = result
            f = fixed_effects_matrix(d)
            vy = d[f"z_{yname}"].to_numpy(float)
            residual_y = vy - f @ (np.linalg.pinv(f) @ vy)
            ss_within = float(residual_y @ residual_y)
            sse = float(result.resid @ result.resid)
            within_r2 = 1 - sse / ss_within if ss_within > 0 else np.nan
            mse_raw = float(np.mean((result.resid.to_numpy(float) * scales[yname]["sd"]) ** 2))
            comps.append(
                dict(
                    Outcome=yname,
                    Model=model_name,
                    N=len(d),
                    Provinces=d.Province.nunique(),
                    Periods=d.Period.nunique(),
                    Predictors=len(vars_),
                    R2_within=within_r2,
                    R2_overall=result.rsquared,
                    Adjusted_R2_overall=result.rsquared_adj,
                    In_sample_RMSE_raw=np.sqrt(mse_raw),
                    In_sample_NRMSE_by_outcome_SD=np.sqrt(mse_raw) / scales[yname]["sd"],
                    SSE_standardized=sse,
                    Residual_DF=result.df_resid,
                )
            )
            for v in vars_:
                key = f"z_{v}"
                b = float(result.params[key])
                se = float(result.bse[key])
                p = float(result.pvalues[key])
                low, high = map(float, result.conf_int(alpha=0.05).loc[key])
                mult = scales[yname]["sd"] / scales[v]["sd"]
                coefs.append(
                    dict(
                        Outcome=yname,
                        Model=model_name,
                        Variable=v,
                        Beta_standardized=b,
                        SE_clustered_standardized=se,
                        CI95_low_standardized=low,
                        CI95_high_standardized=high,
                        Beta_raw_per_unit=mult * b,
                        CI95_low_raw=mult * low,
                        CI95_high_raw=mult * high,
                        P_clustered_nominal=p,
                        Significance_0p05=(p < 0.05),
                        N=len(d),
                        Cluster_count=d.Province.nunique(),
                    )
                )
    coef_df = pd.DataFrame(coefs)
    coef_df["P_BH_FDR_M2_36_tests"] = np.nan
    mask = coef_df.Model.eq("M2_integrated")
    coef_df.loc[mask, "P_BH_FDR_M2_36_tests"] = multipletests(
        coef_df.loc[mask, "P_clustered_nominal"].values, method="fdr_bh"
    )[1]
    cmp = pd.DataFrame(comps)
    comparison = []
    for yname in YMAP:
        m0 = fits[yname]["M0_4PC_change"]
        m2 = fits[yname]["M2_integrated"]
        # Joint null: both new physical cropland terms = 0, with clustered covariance
        wt = m2.f_test("z_GCR = 0, z_LCR = 0")
        fstat = float(np.asarray(wt.fvalue).reshape(-1)[0])
        pval = float(np.asarray(wt.pvalue).reshape(-1)[0])
        sse0 = float(m0.resid @ m0.resid)
        sse2 = float(m2.resid @ m2.resid)
        comparison.append(
            dict(
                Outcome=yname,
                Joint_H0="GCR=0 and LCR=0, conditional on four PC changes and FE",
                Cluster_robust_F=fstat,
                Joint_p_nominal=pval,
                Partial_R2_added_CACD=(sse0 - sse2) / sse0,
                Delta_within_R2=float(
                    cmp.loc[(cmp.Outcome == yname) & (cmp.Model == "M2_integrated"), "R2_within"].iloc[0]
                    - cmp.loc[(cmp.Outcome == yname) & (cmp.Model == "M0_4PC_change"), "R2_within"].iloc[
                        0
                    ]
                ),
                Cluster_count=d.Province.nunique(),
                N=len(d),
            )
        )
    joint = pd.DataFrame(comparison)
    joint["Joint_p_BH_FDR_6_outcomes"] = multipletests(joint["Joint_p_nominal"].values, method="fdr_bh")[
        1
    ]
    return coef_df, cmp, joint


def crossval_by_province(d: pd.DataFrame, folds=5) -> pd.DataFrame:
    """Predict unseen provinces using period indicators and pooled slopes. Omit province fixed effects."""
    groups = d["Province"].to_numpy()
    cv = GroupKFold(n_splits=folds)
    periods = pd.Categorical(d["Period"], categories=PERIODS)
    pdummy = pd.get_dummies(periods, drop_first=True, dtype=float).to_numpy()
    out = []
    for yname in YMAP:
        y = d[yname].to_numpy(float)
        for model_name, vars_ in MODELS.items():
            allpred = np.full(len(d), np.nan)
            rmses = []
            for tr, te in cv.split(d, y, groups=groups):
                xtr = d.iloc[tr][vars_].to_numpy(float)
                xte = d.iloc[te][vars_].to_numpy(float)
                mu = xtr.mean(axis=0)
                sd = xtr.std(axis=0, ddof=1)
                if np.any(sd < 1e-15):
                    raise ValueError("Zero variance in training fold")
                xtr = (xtr - mu) / sd
                xte = (xte - mu) / sd
                xtr = np.column_stack([np.ones(len(tr)), xtr, pdummy[tr]])
                xte = np.column_stack([np.ones(len(te)), xte, pdummy[te]])
                beta = np.linalg.lstsq(xtr, y[tr], rcond=None)[0]
                allpred[te] = xte @ beta
                rmses.append(float(np.sqrt(np.mean((y[te] - allpred[te]) ** 2))))
            if not np.isfinite(allpred).all():
                raise ValueError("Incomplete CV coverage")
            rmse = float(np.sqrt(np.mean((y - allpred) ** 2)))
            mae = float(np.mean(np.abs(y - allpred)))
            sdy = float(y.std(ddof=1))
            r2 = 1 - float(np.sum((y - allpred) ** 2) / np.sum((y - y.mean()) ** 2))
            out.append(
                dict(
                    Outcome=yname,
                    Model=model_name,
                    CV="5-fold GroupKFold by Province",
                    Model_for_CV="Pooled OLS + Period dummies; NO Province FE",
                    N=len(y),
                    Provinces=d.Province.nunique(),
                    RMSE=rmse,
                    NRMSE_by_full_outcome_SD=rmse / sdy,
                    MAE=mae,
                    CV_R2=r2,
                    Fold_RMSE_mean=np.mean(rmses),
                    Fold_RMSE_std=np.std(rmses, ddof=1),
                )
            )
    return pd.DataFrame(out)


def write_notes(out: Path, d: pd.DataFrame, within: pd.DataFrame, joint: pd.DataFrame):
    maxv = float(within.loc[within.Model == "M2_integrated", "FE_within_VIF"].max())
    content = f"""CACD Step4 methods and QC
=========================
Sample: {len(d)} observations = {d.Province.nunique()} provinces x {d.Period.nunique()} disjoint periods.
Time: 2000-2005, 2005-2010, 2010-2015, 2015-2020, 2020-2023.
Each PC and response uses endpoint change divided by interval duration.
GCR/LCR: percentage POINTS per year (0.48 means 0.48 percentage points/year, not 48%).

M0: four PCA score changes (dSSN, dGM, dIPLG, dRW).
M1: physically observed CACD GCR/LCR.
M2: four PCA score changes + GCR/LCR.
Main estimation: pooled OLS with province FE and period FE; SE clustered by province (31 clusters).
All six dependent outcomes are analyzed separately on the SAME 155 rows.
All coefficient regressors and outcomes standardized with FULL sample SD (ddof=1).
Original-unit coefficient derived from standardized beta * SD(Y)/SD(X).
Unadjusted P values and FDR-adjusted p values are provided, not causal evidence.
Within R2 removes province+period FE before measuring variation explained by regressors.
Joint test M2:GCR=0,LCR=0 conditional on four PC changes, province and period FE.
FE-within max VIF (M2): {maxv:.4f}. Check this before interpreting locally varying GTWR coefficients.

Separate prediction comparison: five-fold leave-province-group-out CV using POOLED OLS + period indicators.
Province FE cannot be used for predicting entirely unseen provinces; CV deliberately omits them.
CV R2 can be negative. CV is not the within-FE model's crossvalidated score.

Limitations: observational association only; changes are simultaneous; interval differences may not
remove reverse causality, unobserved time-varying confounding or shared land-cover input dependence.
Regression is global province-period model, NOT geographically & temporally weighted regression.
GTWR and local condition-number tests belong to Step5.
Do not describe outcome regressions as 'impacts' without causal identification.

WARNING if max FE-within VIF>=5: joint regression may have unstable coefficients conditional on FE.
"""
    (out / "Step4_Methods_and_QC.txt").write_text(content, encoding="utf-8-sig")


def run(args):
    input_path = Path(args.input)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    d = read_panel(input_path)
    scales = standardize_inplace(d)
    within = within_vif(d)
    coef, cmp, joint = fit_models(d, scales)
    within.to_csv(out / "Step4_FE_Within_VIF.csv", index=False, encoding="utf-8-sig")
    coef.to_csv(out / "Step4_TWFE_Coefficients.csv", index=False, encoding="utf-8-sig")
    cmp.to_csv(out / "Step4_Model_Comparison.csv", index=False, encoding="utf-8-sig")
    joint.to_csv(out / "Step4_CACD_Joint_Tests.csv", index=False, encoding="utf-8-sig")
    if not args.skip_cv:
        cv = crossval_by_province(d, folds=5)
        cv.to_csv(out / "Step4_Province_Blocked_CV.csv", index=False, encoding="utf-8-sig")
    write_notes(out, d, within, joint)
    print("STEP4 COMPLETE", f"{len(d)} rows, {d.Province.nunique()} provinces")
    print("Main coefficients:", out / "Step4_TWFE_Coefficients.csv")
    print("Model comparison:", out / "Step4_Model_Comparison.csv")
    print("Added CACD joint tests:", out / "Step4_CACD_Joint_Tests.csv")
    print("FE-within VIF:", out / "Step4_FE_Within_VIF.csv")
    if not args.skip_cv:
        print("Blocked CV:", out / "Step4_Province_Blocked_CV.csv")
    print(
        "Max FE-within VIF M2 =",
        round(within.loc[within.Model == "M2_integrated", "FE_within_VIF"].max(), 4),
    )
    print("Step5 will estimate local GTWR; do not confuse it with this Step4 global model.")


def main():
    p = argparse.ArgumentParser(description="CACD Step4: M0/M1/M2 with province & period FE")
    p.add_argument("--input", default=str(DEFAULT_DIR / "Step2_Master_31province_5period_panel.csv"))
    p.add_argument("--outdir", default=str(DEFAULT_DIR))
    p.add_argument("--skip-cv", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
