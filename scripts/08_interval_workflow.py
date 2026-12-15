"""Run the CACD interval analysis from rasters, a Step 1 workbook, or a prepared panel."""

import argparse
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PARTS = HERE / "interval"
MASTER = "Step2_Master_31province_5period_panel.csv"
AREA = "CACD_province_year_area_geodesic.csv"
ANCHOR = "CACD_true_anchor_transitions.csv"


def execute(script, *args):
    command = [sys.executable, str(PARTS / script), *map(str, args)]
    print("\nRunning", script, flush=True)
    subprocess.run(command, check=True, env={**os.environ, "MPLBACKEND": "Agg", "PYTHONUTF8": "1"})


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--mode", choices=["panel", "tables", "rasters"], default="panel")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("outputs/interval"),
        help="Use an empty directory to keep runs separate.",
    )
    parser.add_argument(
        "--panel", type=Path, help="Step 2 CSV or Supplementary Data 3 workbook with M0_M1_M2_Panel_155"
    )
    parser.add_argument("--pca-book", type=Path, help="Supplementary Data 2.xlsx")
    parser.add_argument("--gtwr-book", type=Path, help="Supplementary Data 3.xlsx")
    parser.add_argument("--step1-book", type=Path, help="CACD_Step1_Results.xlsx")
    parser.add_argument(
        "--sown-book",
        type=Path,
        help="Optional Supplementary Data 1.xlsx for the province-sum decomposition and Figure 3 diagnostics",
    )
    parser.add_argument(
        "--tif-input", type=Path, help="Annual raster directory or a single 24-band stack"
    )
    parser.add_argument("--province-shp", type=Path)
    parser.add_argument("--province-field", default="name")
    parser.add_argument(
        "--max-invalid-fraction",
        type=float,
        default=0.03,
        help="Maximum invalid-area fraction for each raster and pair (at most 0.03)",
    )
    parser.add_argument("--zones", type=Path, default=HERE.parent / "configs/interval_climate_zones.csv")
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Skip optional graphics. Raster extraction still produces its own QA plots.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Check input paths, sheets and Python dependencies without running models",
    )
    a = parser.parse_args()
    raw = a.data_dir
    out = a.outdir
    pca = a.pca_book or raw / "Supplementary Data 2.xlsx"
    gtwr = a.gtwr_book or raw / "Supplementary Data 3.xlsx"
    panel_src = a.panel or gtwr
    book = a.step1_book or raw / "CACD_Step1_Results.xlsx"
    rasters = a.tif_input or raw / "CACD_rasters"
    boundary = a.province_shp or raw / "boundaries/china_provinces.shp"
    if a.mode == "panel" and any([a.sown_book, a.step1_book, a.pca_book, a.tif_input, a.province_shp]):
        parser.error("Use --mode tables or rasters to reconstruct the panel from source data.")
    if a.mode != "panel" and a.panel:
        parser.error("--panel applies only to --mode panel.")
    if a.mode != "tables" and a.step1_book:
        parser.error("--step1-book applies only to --mode tables.")
    if a.mode != "rasters" and (a.tif_input or a.province_shp):
        parser.error("Set --mode rasters to use geographic inputs.")
    if not 0 <= a.max_invalid_fraction <= 0.03:
        parser.error("Expected 0 to 0.03 for this analysis.")
    files = [panel_src] if a.mode == "panel" else [pca, gtwr]
    if a.mode == "tables":
        files.append(book)
    if a.mode == "rasters":
        files.extend([rasters, boundary])
    if a.sown_book:
        files.append(a.sown_book)
    if not a.no_figures:
        files.append(a.zones)
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        parser.error("Missing inputs:\n" + "\n".join(missing))

    def sheets(path, needed):
        with pd.ExcelFile(path) as xl:
            missing = set(needed) - set(xl.sheet_names)
            if missing:
                parser.error(f"{path} lacks {sorted(missing)}")

    if a.mode == "panel":
        if panel_src.suffix.lower() != ".csv":
            sheets(panel_src, ["M0_M1_M2_Panel_155"])
    else:
        sheets(gtwr, ["GTWR_input_" + y for y in ("CWE", "SDR", "RHI", "HQ", "CS", "NDR")])
        with pd.ExcelFile(pca) as xl:
            if not {"PCA_scores", "Scores", "component_scores"}.intersection(xl.sheet_names):
                parser.error("Missing PCA scores sheet.")
    if a.mode == "tables":
        sheets(book, ["Five_period_transitions", "Annual_cropland_area", "Annual_transitions"])
    if a.sown_book:
        sheets(a.sown_book, [str(y) for y in range(2000, 2024)])
    packages = "numpy pandas scipy scikit-learn statsmodels matplotlib openpyxl".split()
    if a.mode == "rasters":
        packages += " geopandas rasterio shapely pyproj tqdm".split()
    try:
        versions = {key: version(key) for key in packages}
    except PackageNotFoundError as exc:
        parser.error(str(exc))
    if a.check_only:
        print(
            "Input paths, sheet names and package metadata checked. Raster contents and row values are checked at run time."
        )
        return
    if out.exists() and any(out.iterdir()):
        parser.error("Choose an empty --outdir to avoid mixing results.")
    out.mkdir(parents=True, exist_ok=True)
    panel = out / MASTER
    metadata = {
        "mode": a.mode,
        "python": platform.python_version(),
        "versions": versions,
        "inputs": [x.name for x in files],
        "max_invalid_fraction": a.max_invalid_fraction if a.mode != "panel" else None,
    }
    (out / "Run_inputs.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if a.mode == "panel":
        if panel_src.suffix.lower() == ".csv":
            frame = pd.read_csv(panel_src)
        else:
            frame = pd.read_excel(panel_src, sheet_name="M0_M1_M2_Panel_155")
        frame.to_csv(panel, index=False, encoding="utf-8-sig")
    elif a.mode == "rasters":
        execute(
            "step1_transitions.py",
            "--tif-input",
            rasters,
            "--province-shp",
            boundary,
            "--province-field",
            a.province_field,
            "--output-dir",
            out,
            "--max-invalid-fraction",
            a.max_invalid_fraction,
        )
    else:
        with pd.ExcelFile(book) as xl:
            for sheet, filename, n, col in [
                ("Five_period_transitions", ANCHOR, 155, "CommonValidFraction"),
                ("Annual_cropland_area", AREA, 744, "ValidFraction"),
                ("Annual_transitions", "CACD_true_annual_transitions.csv", 713, "CommonValidFraction"),
            ]:
                t = xl.parse(sheet)
                if len(t) != n or not t[col].between(1 - a.max_invalid_fraction, 1 + 1e-9).all():
                    raise ValueError(f"Unexpected row count or insufficient coverage in {sheet}")
                t.to_csv(out / filename, index=False, float_format="%.12g", encoding="utf-8-sig")
    if a.mode != "panel":
        execute(
            "step2_panel.py",
            "--pca-book",
            pca,
            "--gtwr-book",
            gtwr,
            "--cacd",
            out / ANCHOR,
            "--out-dir",
            out,
        )
        if not a.no_figures:
            execute("fig2.py", "--input", out / AREA, "--outdir", out / "fig2")
    for script, flag in [
        ("step3_collinearity.py", None),
        ("step4_fixed_effects.py", None),
        ("step5_gtwr.py", "--no-figure"),
        ("step6_bandwidth.py", "--no-figures"),
    ]:
        execute(script, "--input", panel, "--outdir", out, *([flag] if flag and a.no_figures else []))
    opts = [] if a.mode == "panel" else ["--anchors", out / ANCHOR, "--areas", out / AREA]
    if a.sown_book:
        opts.extend(["--sown-book", a.sown_book])
    execute("export_tables.py", "--outdir", out, *opts)
    if not a.no_figures:
        execute("fig7.py", "--outdir", out, "--zones", a.zones)
        if a.sown_book:
            execute(
                "../02_cropland_sown_area_diagnostics.py",
                "--cropland",
                out / "province_cropland_kha.csv",
                "--sown",
                out / "province_sown_kha.csv",
                "--output-dir",
                out / "fig3",
                "--quiet",
            )
    print("Completed interval analysis:", out.resolve())


if __name__ == "__main__":
    main()
