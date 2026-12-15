"""Join existing PCA scores, six outcomes and endpoint cropland transitions. Preserve the original PCA axes."""

from __future__ import annotations
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

OUT = Path("outputs/interval")
PROJECT = Path("data/raw")
PCA_DIR = Path("outputs/pca")
PCA_DEFAULT = PCA_DIR / "pca_results_complete.xlsx"
# If a Scores sheet has only IDs, year-major rows follow this exact province order.
PROVINCE_ORDER = (
    "Beijing",
    "Tianjin",
    "Hebei",
    "Shanxi",
    "Inner Mongolia",
    "Liaoning",
    "Jilin",
    "Heilongjiang",
    "Shanghai",
    "Jiangsu",
    "Zhejiang",
    "Anhui",
    "Fujian",
    "Jiangxi",
    "Shandong",
    "Henan",
    "Hubei",
    "Hunan",
    "Guangdong",
    "Guangxi",
    "Hainan",
    "Chongqing",
    "Sichuan",
    "Guizhou",
    "Yunnan",
    "Tibet",
    "Shaanxi",
    "Gansu",
    "Qinghai",
    "Ningxia",
    "Xinjiang",
)
YEARS = (2000, 2005, 2010, 2015, 2020, 2023)
PAIRS = list(zip(YEARS[:-1], YEARS[1:]))
PCS = ("PC1", "PC2", "PC3", "PC4")
RESPONSES = ("CWE", "SDR", "RHI", "HQ", "CS", "NDR")
TRANSLATIONS = {
    "北京": "Beijing",
    "天津": "Tianjin",
    "河北": "Hebei",
    "山西": "Shanxi",
    "内蒙古": "Inner Mongolia",
    "辽宁": "Liaoning",
    "吉林": "Jilin",
    "黑龙江": "Heilongjiang",
    "上海": "Shanghai",
    "江苏": "Jiangsu",
    "浙江": "Zhejiang",
    "安徽": "Anhui",
    "福建": "Fujian",
    "江西": "Jiangxi",
    "山东": "Shandong",
    "河南": "Henan",
    "湖北": "Hubei",
    "湖南": "Hunan",
    "广东": "Guangdong",
    "广西": "Guangxi",
    "海南": "Hainan",
    "重庆": "Chongqing",
    "四川": "Sichuan",
    "贵州": "Guizhou",
    "云南": "Yunnan",
    "西藏": "Tibet",
    "陕西": "Shaanxi",
    "甘肃": "Gansu",
    "青海": "Qinghai",
    "宁夏": "Ningxia",
    "新疆": "Xinjiang",
}
ALIASES = {
    "tianjing": "Tianjin",
    "tianjin": "Tianjin",
    "inner mongolia": "Inner Mongolia",
    "neimenggu": "Inner Mongolia",
    "nei mongol": "Inner Mongolia",
    "xizang": "Tibet",
    "guangxi zhuang": "Guangxi",
    "ningxia hui": "Ningxia",
    "xinjiang uygur": "Xinjiang",
}


def canonical_province(value):
    s = str(value).strip().replace("\u3000", " ").replace("_", " ")
    for suf in ("维吾尔自治区", "壮族自治区", "回族自治区", "自治区", "特别行政区", "省", "市"):
        if s.endswith(suf):
            s = s[: -len(suf)]
            break
    if s in TRANSLATIONS:
        return TRANSLATIONS[s]
    return ALIASES.get(s.lower(), s.title())


def resolve_pca_path(explicit):
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"PCA workbook not found: {path}")
        return path
    if PCA_DEFAULT.is_file():
        return PCA_DEFAULT
    for path in (
        OUT / "pca_results_complete.xlsx",
        PCA_DIR / "Supplementary Data 2.xlsx",
        OUT / "Supplementary Data 2.xlsx",
        PROJECT / "Supplementary Data 2.xlsx",
    ):
        if path.is_file():
            return path
    raise FileNotFoundError(f"PCA workbook missing: {PCA_DEFAULT}. Pass --pca-book FULL_PATH")


def resolve_gtwr_path(explicit):
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"GTWR workbook not found: {path}")
        return path
    path = PROJECT / "Supplementary Data 3.xlsx"
    if path.is_file():
        return path
    raise FileNotFoundError("Supply --gtwr-book with the six GTWR_input_* sheets.")


def strict_numeric(df, fields, label):
    for field in fields:
        if field not in df.columns:
            raise ValueError(f"{label}: missing column '{field}'. Available={list(df.columns)}")
        df[field] = pd.to_numeric(df[field], errors="coerce")
        if not np.isfinite(df[field].to_numpy(dtype=float)).all():
            raise ValueError(f"{label}: missing/non-numeric values in {field}")
    return df


def load_levels(pca_path, gtwr_path):
    sheets = pd.ExcelFile(pca_path).sheet_names
    if "Scores" in sheets:
        scores = pd.read_excel(pca_path, sheet_name="Scores")
        needed = {"id", *PCS}
        if not needed.issubset(scores.columns):
            raise ValueError(f"Scores sheet missing fields: {needed - set(scores.columns)}")
        scores = scores[["id", *PCS]].copy()
        strict_numeric(scores, ["id", *PCS], "Scores")
        if len(scores) != 186 or scores["id"].duplicated().any():
            raise ValueError("Scores must contain 186 unique ID values")
        if not (scores["id"] % 1 == 0).all():
            raise ValueError("Expected integer score IDs.")
        scores["id"] = scores["id"].astype(int)
        if set(scores["id"]) != set(range(1, 187)):
            raise ValueError("Scores ID must cover integers 1..186")
        scores = scores.sort_values("id").reset_index(drop=True)
        scores["Year"] = [YEARS[(i - 1) // 31] for i in scores["id"]]
        scores["Seq"] = [(i - 1) % 31 for i in scores["id"]]
        scores["Province"] = [PROVINCE_ORDER[(i - 1) % 31] for i in scores["id"]]
        scores = scores[["Year", "Seq", "Province", *PCS]]
        print("PCA Scores: reconstructed province and year from verified IDs 1..186")
    elif "PCA_scores" in sheets or "component_scores" in sheets:
        sheet = "PCA_scores" if "PCA_scores" in sheets else "component_scores"
        scores = pd.read_excel(pca_path, sheet_name=sheet)
        scores.columns = [
            {"province": "Province", "year": "Year"}.get(str(c).lower(), c) for c in scores.columns
        ]
        if not set(PCS).issubset(scores.columns):
            scores = scores.rename(columns=dict(zip(("SSN", "GM", "IPLG", "RW"), PCS)))
        required = ["Year", "Province", *PCS]
        if not set(required).issubset(scores.columns):
            raise ValueError(f"PCA_scores missing: {set(required) - set(scores.columns)}")
        scores = scores[required].copy()
        strict_numeric(scores, ["Year", *PCS], "PCA_scores")
        scores["Year"] = scores["Year"].astype(int)
        # cityID follows the canonical province order, regardless of row order in the sheet.
        scores["Province"] = scores["Province"].map(canonical_province)
        scores["Seq"] = scores["Province"].map({p: i for i, p in enumerate(PROVINCE_ORDER)})
    else:
        raise ValueError(f"Missing Scores, PCA_scores or component_scores. Sheets={sheets}")
    if sorted(scores.Year.unique()) != list(YEARS):
        raise ValueError(f"Wrong PCA years: {sorted(scores.Year.unique())}")
    if scores.duplicated(["Province", "Year"]).any() or scores.duplicated(["Year", "Seq"]).any():
        raise ValueError("Duplicate PCA provinces/years or sequence IDs")
    if len(scores) != 31 * len(YEARS):
        raise ValueError(f"Expected 186 PCA scores, got {len(scores)}")

    result = scores.drop(columns="Seq").copy()
    for resp in RESPONSES:
        sheet = f"GTWR_input_{resp}"
        d = pd.read_excel(gtwr_path, sheet_name=sheet)
        require = {"time", "cityID", "x", "y", resp, *PCS}
        if not require.issubset(d.columns):
            raise ValueError(f"{sheet}: missing {sorted(require - set(d.columns))}")
        d = d.rename(columns={"time": "Year", "cityID": "Seq"})
        strict_numeric(d, ["Year", "Seq", "x", "y", resp, *PCS], sheet)
        d["Year"] = d["Year"].astype(int)
        d["Seq"] = d["Seq"].astype(int)
        if len(d) != 186 or d.duplicated(["Year", "Seq"]).any():
            raise ValueError(f"{sheet}: expected 186 unique year/sequence rows")
        joint = d.merge(
            scores, on=["Year", "Seq"], how="inner", validate="one_to_one", suffixes=("", "_pca")
        )
        if len(joint) != 186:
            raise ValueError(f"{sheet}: mismatch between PCA order and GTWR cityID")
        for pc in PCS:
            if not np.allclose(
                joint[pc].to_numpy(float), joint[f"{pc}_pca"].to_numpy(float), atol=5e-5, rtol=0
            ):
                raise ValueError(
                    f"{sheet}: {pc} differs from original PCA; province order likely mismatched"
                )
        part = joint[["Province", "Year", "x", "y", resp]].copy()
        if resp == RESPONSES[0]:
            result = result.merge(part, on=["Province", "Year"], validate="one_to_one")
        else:
            # Verify spatial coordinates are the same across six response-variable sheets.
            c = result[["Province", "Year", "x", "y"]].merge(
                part[["Province", "Year", "x", "y"]],
                on=["Province", "Year"],
                validate="one_to_one",
                suffixes=("_base", "_new"),
            )
            for coord in ("x", "y"):
                if not np.allclose(c[f"{coord}_base"], c[f"{coord}_new"], atol=1e-5, rtol=0):
                    raise ValueError(f"{sheet}: inconsistent {coord} coordinates")
            result = result.merge(
                part[["Province", "Year", resp]], on=["Province", "Year"], validate="one_to_one"
            )
    if result.isna().any().any() or len(result) != 186:
        raise ValueError("PCA/GTWR combination has missing values or wrong number of records")
    return result.sort_values(["Province", "Year"]).reset_index(drop=True)


def load_cacd(path):
    if not path.is_file():
        raise FileNotFoundError(f"Step1 has not produced required result: {path}")
    raw = pd.read_csv(path, encoding="utf-8-sig")
    mandatory = [
        "Province",
        "StartYear",
        "EndYear",
        "GCR_pct_per_year",
        "LCR_pct_per_year",
        "GCR_pct",
        "LCR_pct",
        "NCR_pct",
        "TCR_pct",
        "Balance_error_kha",
    ]
    if not set(mandatory).issubset(raw.columns):
        raise ValueError(f"Step1 CSV missing {set(mandatory) - set(raw.columns)}")
    raw = raw.copy()
    raw["Province"] = raw.Province.map(canonical_province)
    strict_numeric(raw, [v for v in mandatory if v != "Province"], "Step1 CACD")
    raw["StartYear"] = raw["StartYear"].astype(int)
    raw["EndYear"] = raw["EndYear"].astype(int)
    if raw.duplicated(["Province", "StartYear", "EndYear"]).any():
        raise ValueError("Step1 duplicate province/period records")
    if len(raw) != 155 or raw.Province.nunique() != 31:
        raise ValueError(
            f"Expected 155 records/31 provinces; got {len(raw)} records/{raw.Province.nunique()} provinces"
        )
    expect = set(PAIRS)
    bad = [(int(a), int(b)) for a, b in zip(raw.StartYear, raw.EndYear) if (int(a), int(b)) not in expect]
    if bad:
        raise ValueError(f"Unexpected time periods in CACD: {bad[:10]}")
    if (raw[["GCR_pct", "LCR_pct"]] < -1e-7).any().any():
        raise ValueError("Negative GCR/LCR; inspect Step1")
    if not np.allclose(raw.GCR_pct - raw.LCR_pct, raw.NCR_pct, rtol=1e-7, atol=1e-6):
        raise ValueError("Step1 identity NCR = GCR-LCR failed")
    if not np.allclose(raw.GCR_pct + raw.LCR_pct, raw.TCR_pct, rtol=1e-7, atol=1e-6):
        raise ValueError("Step1 identity TCR = GCR+LCR failed")
    if np.max(np.abs(raw.Balance_error_kha)) > 1e-3:
        raise ValueError("Unexpectedly large Step1 pixel-area balance error")
    duration = raw.EndYear - raw.StartYear
    for key in ["GCR", "LCR"]:
        if not np.allclose(
            raw[key + "_pct"] / duration, raw[key + "_pct_per_year"], rtol=1e-7, atol=1e-6
        ):
            raise ValueError(f"Inconsistent annualized {key} rate")
    if (
        "CommonValidFraction" in raw
        and not pd.to_numeric(raw.CommonValidFraction).between(0.97, 1 + 1e-9).all()
    ):
        raise ValueError("Common-valid coverage outside [97%, 100%]")
    return raw


def build_panel(levels, cacd):
    by = levels.set_index(["Province", "Year"])
    left = set(cacd.Province.unique())
    right = set(levels.Province.unique())
    if left != right:
        raise ValueError(
            f"Province names don't match. Only in CACD={sorted(left - right)}; "
            f"only in PCA={sorted(right - left)}"
        )
    records = []
    for _, r in cacd.iterrows():
        p, a, b = r.Province, int(r.StartYear), int(r.EndYear)
        if (p, a) not in by.index or (p, b) not in by.index:
            raise ValueError(f"Missing matching PCA or response: {p} {a}-{b}")
        at_a, at_b = by.loc[(p, a)], by.loc[(p, b)]
        years = b - a
        rec = dict(
            Province=p,
            Period=f"{a}-{b}",
            StartYear=a,
            EndYear=b,
            Duration=years,
            MidYear=(a + b) / 2,
            x=at_b.x,
            y=at_b.y,
        )
        for pc in PCS:
            rec[f"D{pc}_per_year"] = (at_b[pc] - at_a[pc]) / years
        for outcome in RESPONSES:
            rec[f"D{outcome}_per_year"] = (at_b[outcome] - at_a[outcome]) / years
        for name in ("GCR", "LCR", "NCR", "TCR"):
            rec[f"{name}_pct"] = r[f"{name}_pct"]
            rec[f"{name}_pp_per_year"] = r[f"{name}_pct"] / years
        rec["Gain_kha"] = r.get("Gain_kha", np.nan)
        rec["Loss_kha"] = r.get("Loss_kha", np.nan)
        rec["Balance_error_kha"] = r.Balance_error_kha
        records.append(rec)
    panel = pd.DataFrame(records).sort_values(["Province", "StartYear"]).reset_index(drop=True)
    expected_rows = {(p, a, b) for p in right for a, b in PAIRS}
    present_rows = set(zip(panel.Province, panel.StartYear, panel.EndYear))
    if expected_rows != present_rows:
        raise ValueError(
            f"Missing/extra province-period rows: {len(expected_rows - present_rows)}, {len(present_rows - expected_rows)}"
        )
    required = (
        [f"D{p}_per_year" for p in PCS]
        + [f"D{o}_per_year" for o in RESPONSES]
        + [f"{x}_pp_per_year" for x in ("GCR", "LCR")]
    )
    if not np.isfinite(panel[required].to_numpy(float)).all():
        raise ValueError("Step2 panel has missing or infinite core predictors/outcomes")
    # The two physical rates are supplied by Step1; do not recompute from net area.
    return panel


def main():
    ap = argparse.ArgumentParser(
        description="Step2 only: original PCA scores + true CACD GCR/LCR + six ecological outcomes"
    )
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--cacd", default=str(OUT / "CACD_true_anchor_transitions.csv"))
    ap.add_argument("--pca-book", default="")
    ap.add_argument("--gtwr-book", default="")
    args = ap.parse_args()
    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    pca_path = resolve_pca_path(args.pca_book)
    gtwr_path = resolve_gtwr_path(args.gtwr_book)
    print(f"PCA: {pca_path}\nGTWR source: {gtwr_path}\nStep1: {args.cacd}\nOutput: {output}")
    levels = load_levels(pca_path, gtwr_path)
    cacd = load_cacd(Path(args.cacd))
    panel = build_panel(levels, cacd)
    levels.to_csv(output / "Step2_original_6year_PCA_and_outcomes.csv", index=False, encoding="utf-8-sig")
    panel.to_csv(output / "Step2_Master_31province_5period_panel.csv", index=False, encoding="utf-8-sig")
    view = [
        "Province",
        "Period",
        "StartYear",
        "EndYear",
        "Duration",
        "x",
        "y",
        "DPC1_per_year",
        "DPC2_per_year",
        "DPC3_per_year",
        "DPC4_per_year",
        "GCR_pp_per_year",
        "LCR_pp_per_year",
    ]
    panel[view].to_csv(output / "Step2_PCA_CACD_changes.csv", index=False, encoding="utf-8-sig")
    summary_cols = [
        "DPC1_per_year",
        "DPC2_per_year",
        "DPC3_per_year",
        "DPC4_per_year",
        "GCR_pp_per_year",
        "LCR_pp_per_year",
    ]
    summary = panel.groupby("Period", sort=False)[summary_cols].agg(["mean", "std", "median"])
    summary.columns = [f"{name}_{stat}" for name, stat in summary.columns]
    summary.reset_index().to_csv(output / "Step2_period_summary.csv", index=False, encoding="utf-8-sig")
    qc = pd.DataFrame(
        [
            {"Check": "PCA source observations", "Result": len(levels), "Expected": 186},
            {"Check": "CACD source observations", "Result": len(cacd), "Expected": 155},
            {"Check": "Merged province-period observations", "Result": len(panel), "Expected": 155},
            {"Check": "Distinct provinces", "Result": panel.Province.nunique(), "Expected": 31},
            {"Check": "Distinct intervals", "Result": panel.Period.nunique(), "Expected": 5},
            {
                "Check": "Maximum absolute area balance error (kha)",
                "Result": panel.Balance_error_kha.abs().max(),
                "Expected": 0,
            },
        ]
    )
    qc.to_csv(output / "Step2_Data_QC.csv", index=False, encoding="utf-8-sig")
    print("\nSTEP2 COMPLETE: 186 original PCA/outcome levels, 155 province-period records")
    print("Main next-step input:", output / "Step2_Master_31province_5period_panel.csv")
    print("Reminder: descriptive associations and changes are NOT causal effects.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nSTEP2 FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
