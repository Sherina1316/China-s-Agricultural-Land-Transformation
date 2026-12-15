# Cropland transitions and agricultural use in China

## What this workflow covers

The reference-year analysis in the original workflow and the interval analysis address different questions. The latter matches annualized changes in four agricultural-use components and six outcomes to cropland gain and loss rates derived independently from CACD-v1. The six endpoints are 2000, 2005, 2010, 2015, 2020 and 2023. There are 31 provinces × 5 intervals = 155 observations. A component change is the change in an existing score, with no new PCA fit.

Run commands from the repository root with Python 3.12. The interval workflow uses separate requirements so the original workflow can still run with its original dependencies.

~~~bash
python -m venv .venv
# Git Bash on Windows
source .venv/Scripts/activate
# On Linux or macOS use: source .venv/bin/activate
python -m pip install -r requirements-interval.txt
python scripts/08_interval_workflow.py --help
~~~

## Input routes

Choose one route. Output folders must be empty or new. All source files are local inputs. The code does not download or redistribute imagery, boundaries or study workbooks.

| Route | Local files under data/raw | Stages |
|---|---|---|
| panel | Supplementary Data 3.xlsx, sheet M0_M1_M2_Panel_155, or a Step 2 CSV | 3–6, Figure 7, Table 5, S10–S13 |
| tables | CACD_Step1_Results.xlsx, Supplementary Data 2.xlsx and Supplementary Data 3.xlsx | 2–6, Figures 2 and 7, Table 5, S9–S13 |
| rasters | CACD_rasters/, boundaries/china_provinces.shp and its sidecars, Supplementary Data 2.xlsx and Supplementary Data 3.xlsx | 1–6, Figures 2 and 7, Table 5, S9–S13 |

Supplying Supplementary Data 1.xlsx via `--sown-book` in tables or rasters mode adds the annual and cumulative decomposition, a province-sum version of S14 and the original Figure 3 diagnostics. The original reference-year figures are not required for these steps.

### Refit directly from the supplementary panel

~~~bash
python scripts/08_interval_workflow.py --mode panel --check-only
python scripts/08_interval_workflow.py --mode panel --outdir outputs/interval
~~~

To supply a separate CSV, add `--panel path/to/Step2_Master_31province_5period_panel.csv`. A workbook can also be given to `--panel`. To suppress optional graphics, add `--no-figures`. The input check inspects paths, sheet names and package metadata. Data values and geometry are checked during the run.

### Reconstruct the panel from existing Step 1 results

~~~bash
python scripts/08_interval_workflow.py --mode tables --sown-book "data/raw/Supplementary Data 1.xlsx" --outdir outputs/from_tables
~~~

The Step 1 workbook supplies Five_period_transitions (155 rows), Annual_transitions (713 rows) and Annual_cropland_area (744 rows). Omit `--sown-book` if the annual sown-area series is unavailable. Use `--step1-book`, `--pca-book` or `--gtwr-book` for custom paths.

### Reconstruct transitions from annual maps

~~~bash
python -m pip install -r requirements-interval-geo.txt
python scripts/interval/step1_transitions.py --self-test
python scripts/interval/step1_transitions.py --inspect --tif-input data/raw/CACD_rasters --output-dir outputs/inspect
python scripts/08_interval_workflow.py --mode rasters --province-field name --sown-book "data/raw/Supplementary Data 1.xlsx" --outdir outputs/from_rasters
~~~

Use 24 aligned annual files named CACD-v1-2000.tif through CACD-v1-2023.tif, or point `--tif-input` at one chronological 24-band file. The study uses north-up WGS84 geographic grids and 31 province-level polygons. Supply the correct province-name field via `--province-field` and a custom vector path via `--province-shp`. The code treats 0 as valid non-cropland and 1 as cropland. Other classes are excluded. Check data encoding, the band-year manifest and all geometry-repair reports. Inputs that encode missing observations as class 0 must be recoded first.

The packaged coverage setting requires at least 97% valid area for each province-year and each endpoint pair. Use `--max-invalid-fraction 0.005` for a stricter 99.5% check. The separate GTWR bandwidth quality rule below concerns local fits, not raster coverage.

## Data alignment and estimators

1. [Pixel transitions](../scripts/interval/step1_transitions.py) sums geodesic pixel areas by province. Gains (0 to 1) and losses (1 to 0) are evaluated only on pixels valid at both endpoints. A hectare can enter multiple interval totals. Gross turnover sums endpoint gains and losses across intervals. It is distinct from unique area and from the sum of 23 one-year switches.
2. [Panel assembly](../scripts/interval/step2_panel.py) uses Supplementary Data 2 sheet PCA_scores with Year, Province and PC1–PC4. The legacy Scores sheet requires id 1–186 in year-major order, following PROVINCE_ORDER in the script. A component_scores sheet with province/year labels and PC1–PC4 or SSN, GM, IPLG, RW is also accepted. Scores are checked against all six GTWR_input_* sheets in Supplementary Data 3. Each sheet needs cityID (0–30), time, x (longitude), y (latitude), PC1–PC4 and the corresponding outcome. Independently refitted or reoriented PCA scores can fail this check. Use the original scores for replication.
3. [Collinearity](../scripts/interval/step3_collinearity.py) reports pooled pairwise correlations and VIFs. Ordinary correlation p-values are descriptive in this repeated-measures sample.
4. [Fixed effects](../scripts/interval/step4_fixed_effects.py) fits province and interval effects, with province-clustered standard errors and a finite-sample correction. The joint F test concerns both transition coefficients in M2, conditional on the four component changes. The six joint tests receive Benjamini–Hochberg adjustment. The separate pooled prediction exercise omits province effects in order to predict unseen provinces. It is separate from the GTWR comparison in Table 5.
5. [Baseline GTWR](../scripts/interval/step5_gtwr.py) uses Gaussian weights with haversine distances and midpoint-year differences. With spatial distance d, time difference t and respective bandwidths h and b, the weight is exp(−0.5 × [(d/h)² + (t/b)²]). The baseline is 2,500 km and 10 years. The median-coefficient plot at this stage is diagnostic.
6. [Bandwidth selection](../scripts/interval/step6_bandwidth.py) imports Step 5 and evaluates M2 for six distances (900, 1,400, 1,900, 2,500, 3,200 and 4,000 km) and five durations (3, 5, 7, 10 and 15 years). Each outcome must have at least 95% local fits passing QC, complete predictions and finite errors in both validation schemes. The balanced score averages province- and interval-blocked NRMSE equally across six outcomes. Among eligible scores within 0.5% of the minimum, the narrowest spatial bandwidth is chosen, followed by the shortest temporal bandwidth. All three models are then refitted at this shared bandwidth. To assess the minimum-only rule, run Step 6 separately with `--selection-policy min-cv` and a separate output directory.

For each interval of length D years, GCR and LCR equal 100 × area gained or lost divided by initial cropland area on the common-valid mask and by D. The units are percentage points per year. Scores and outcomes use (end − start)/D. The last interval spans three years. M0 uses changes in SSN, GM, IPLG and RW. M1 uses GCR and LCR. M2 uses all six predictors. Outcomes are CWE, SDR, RHI, HQ, CS and NDR.

GTWR uses five grouped folds for provinces and five folds for intervals. Predictor and response standardization is fitted within each training fold. Pooled RMSE in original units is normalized by the sample standard deviation of the full response. Local estimation requires full rank, effective sample size at least max(20, 3 × (p + 1)) and a weighted design condition number at most 50. Local VIF above 10 flags an estimate for exclusion from coefficient summaries and plots. The VIF filter is not used to select CV predictions. Cross-validation informs tuning and model comparison. Independent external validation and causal inference would require further evidence.

## Outputs and checks

| Result | Source |
|---|---|
| Fig. 2a–c | fig2/Fig2_abc_CACDv1_2000_2023.png and PDF, with all 31 regions in panel c |
| Fig. 3 diagnostics | fig3/figures from the original 02 script. The province-sum decomposition uses the observed series throughout. |
| Fig. 7 | Fig7_M2.png and PDF, Fig7_cells.csv, Fig7_by_ClimateZone.csv and Fig7_by_Period.csv |
| Table 5 | Selected-bandwidth in-sample R², held-out-province NRMSE and the M2 minus M0 difference |
| Tables S9–S12 | Five-interval area accounting, within-FE VIF, joint tests and province CV, respectively |
| Table S13 | Median coefficients across bandwidths, original direction-class agreement and strict-sign agreement |
| S14_provincial_sums | Annual area changes and accounting contributions accumulated over adjacent years |
| Audit | Run_inputs.json, Step6_Selected_Bandwidth.json, all stage CSVs, Interval_tables.xlsx and individual table CSVs |

The alternative top/bottom ten display for Fig. 2c is available in a separate subfolder. Both variants use the full 31-province series for panels a and b.

~~~bash
python scripts/interval/fig2.py --input outputs/from_tables/CACD_province_year_area_geodesic.csv --outdir outputs/from_tables/fig2 --extremes
~~~

Figure 7 uses the selected M2 coefficients. Five stripes run from the earliest interval at the top to the latest at the bottom in each province. The climate mapping is stored in [interval_climate_zones.csv](../configs/interval_climate_zones.csv). The Python plot requires no R installation. To render the companion R version, install tidyverse, readxl, ggh4x, scales and cowplot and run `Rscript scripts/interval/fig7.R outputs/interval`. A custom CSV or a workbook with sheet Fig.6e23 and columns Gene and group2 may be supplied as the second argument.

**Interpretation of Table S13.** The archived selection workflow groups median coefficients into negative (below −0.05), near zero (−0.05 to +0.05 inclusive) and positive (above +0.05). The original direction-agreement column compares these classes with the baseline. ShareSameStrictSign compares mathematical signs directly. Neither measure is a significance test.

**Area accounting.** The optional decomposition adds annual extent, intensity and interaction terms. The supplied provincial series sums to 169.990917 million ha in 2023. The separately reported national figure of 171.62 million ha has a different aggregation basis. The program never rescales provincial inputs or substitutes national totals into the decomposition.

To test without study data, install the interval requirements and run the first command. The verification command additionally needs revised Supplementary Data 2, 3, 5 and 6 workbooks in data/raw. It compares values by keys with numeric tolerances of 1e−7 relative and 1e−8 absolute. It checks 11 worksheets, plus the annual decomposition if available. Use `--sd2`, `--sd3`, `--sd5` or `--sd6` for custom workbook paths.

~~~bash
python -m pytest -q
python scripts/interval/verify_results.py --outdir outputs/from_tables
~~~

The reference run retained 22 of 30 bandwidth pairs. The minimum was 2,500 km and 10 years. The selected pair was 1,900 km and 10 years. Expected outputs include 2,790 local rows across three models, 930 M2 rows and 5,580 coefficient cells. These are checks on the reference inputs, not targets for fitting new data.
