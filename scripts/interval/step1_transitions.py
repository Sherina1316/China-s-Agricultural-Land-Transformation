"""Geodesic cropland areas and pixel transitions from annual binary CACD-v1 maps."""

from __future__ import annotations

import argparse
import logging
import re
import sys
from contextlib import ExitStack
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from pyproj import Geod
from rasterio.errors import WindowError
from rasterio.features import geometry_mask, geometry_window
from rasterio.windows import Window, transform as window_transform
from shapely.geometry import mapping, MultiPolygon, Polygon, GeometryCollection
from shapely.validation import explain_validity
from shapely.ops import unary_union

try:
    from shapely import make_valid as shapely_make_valid  # Shapely >= 2
except ImportError:
    try:
        from shapely.validation import make_valid as shapely_make_valid  # Shapely 1.8+
    except ImportError:
        shapely_make_valid = None
from tqdm.auto import tqdm

# ====== Default paths from repository root ======
TIF_INPUT = Path("data/raw/CACD_rasters")
PROVINCE_SHP = Path("data/raw/boundaries/china_provinces.shp")
PROVINCE_FIELD = "name"
OUTPUT_DIR = Path("outputs/interval")
# ========================================================================
YEARS = list(range(2000, 2024))
ANCHORS = [2000, 2005, 2010, 2015, 2020, 2023]
KHA_M2 = 10_000_000.0  # 1 kha = 1e7 m2, NOT 1e6.
METRICS = (
    "Gain_kha",
    "Loss_kha",
    "StableCropland_kha",
    "StableNoncropland_kha",
    "C0_common_kha",
    "C1_common_kha",
    "CommonValidArea_kha",
    "InvalidPairArea_kha",
)

CH_EN = {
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


def province_name(value):
    s = str(value).strip().replace("　", " ").replace("_", " ")
    for tail in ("维吾尔自治区", "壮族自治区", "回族自治区", "自治区", "特别行政区", "省", "市"):
        if s.endswith(tail):
            s = s[: -len(tail)]
            break
    if s in CH_EN:
        return CH_EN[s]
    aliases = {
        "tianjing": "Tianjin",
        "inner mongolia": "Inner Mongolia",
        "nei mongol": "Inner Mongolia",
        "neimenggu": "Inner Mongolia",
        "xizang": "Tibet",
        "xinjiang uygur": "Xinjiang",
        "guangxi zhuang": "Guangxi",
        "ningxia hui": "Ningxia",
    }
    return aliases.get(s.lower(), s.title())


def _label_year(text):
    """Parse a single unambiguous year from a band label or per-band metadata."""
    if not text:
        return None
    matches = {int(z) for z in re.findall(r"(?<!\d)((?:19|20)\d{2})(?!\d)", str(text))}
    hits = matches.intersection(YEARS)
    return next(iter(hits)) if len(hits) == 1 else None


def discover_inputs(input_path):
    """Return year -> (absolute TIFF path, 1-based band index).

    For a multi-band stack, parse 24 distinct labeled bands if possible;
    otherwise assume chronological bands 1..24 and WARN prominently.
    For a directory, require 24 separate single-band annual TIFFs.
    """
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(
            f"Input path does not exist: {input_path}\nVerify the exact path, file extension and drive."
        )
    if input_path.is_file():
        if input_path.suffix.lower() not in (".tif", ".tiff"):
            raise ValueError(f"Not a GeoTIFF: {input_path}")
        with rasterio.open(input_path) as s:
            nb = s.count
            logging.info(
                "OPEN INPUT: %s | bands=%s | raster=%sx%s | CRS=%s | nodata=%s",
                input_path,
                nb,
                s.width,
                s.height,
                s.crs,
                s.nodata,
            )
            if nb == 1:
                raise ValueError(
                    "The supplied TIFF has ONLY ONE raster band. One binary map "
                    "cannot supply 24 annual maps or 2000-2023 conversions. "
                    "If the 24 annual files are elsewhere, pass --tif-input PATH_TO_DIRECTORY. "
                    "If it is a compressed archive, extract it first. "
                    "Run with --inspect to see the actual metadata."
                )
            if nb != len(YEARS):
                raise ValueError(
                    f"The supplied TIFF has {nb} bands, expected exactly {len(YEARS)}. "
                    "Supply 24 separate yearly files in a directory, or a 24-band TIFF."
                )
            tagged = {}
            for b in range(1, nb + 1):
                desc = s.descriptions[b - 1]
                tags = s.tags(b)
                options = [desc]
                for k in (
                    "year",
                    "Year",
                    "YEAR",
                    "date",
                    "Date",
                    "DATE",
                    "name",
                    "Name",
                    "BAND_NAME",
                    "description",
                ):
                    if k in tags:
                        options.append(tags[k])
                hits = {hit for val in options if (hit := _label_year(val)) is not None}
                if len(hits) > 1:
                    raise ValueError(f"Contradictory band {b} labels: {options}")
                if hits:
                    tagged[b] = hits.pop()
            if len(tagged) == nb:
                if len(set(tagged.values())) != nb or set(tagged.values()) != set(YEARS):
                    raise ValueError(f"Band labels are duplicate or incomplete: {tagged}")
                mapping = {year: (input_path, band) for band, year in tagged.items()}
                mapping_type = "24 explicitly labeled bands"
            elif tagged:
                # Never silently override partial / conflicting band metadata.
                raise ValueError(
                    f"Only {len(tagged)} of 24 bands have year labels ({tagged}). "
                    "Please add consistent year descriptions to every band, "
                    "or provide a TIFF whose 24 bands have no year labels and verified chronological order."
                )
            else:
                logging.warning(
                    "NO PER-BAND YEAR LABELS: assuming band 1=2000, "
                    "band 2=2001, ..., band 24=2023. "
                    "Confirm source band order before publication!"
                )
                mapping = {year: (input_path, year - YEARS[0] + 1) for year in YEARS}
                mapping_type = "chronological band order ASSUMED, verify!"
            logging.info("Detected 24-year TIFF stack: %s", mapping_type)
            return mapping, mapping_type
    if input_path.is_dir():
        found = {}
        for p in sorted(input_path.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in (".tif", ".tiff"):
                continue
            y = _label_year(p.stem)
            if y is None:
                continue
            if y in found:
                raise ValueError(f"Duplicate TIFFs for {y}: {found[y]} and {p}")
            with rasterio.open(p) as s:
                if s.count != 1:
                    raise ValueError(f"Directory-year TIFF {p} has {s.count} bands; expected one")
            found[y] = p
        missing = sorted(set(YEARS) - set(found))
        if missing:
            raise FileNotFoundError(
                f"Missing annual TIFFs for years {missing} under {input_path}. "
                "Use a complete 24-band stack or all 24 annual files."
            )
        return {y: (found[y], 1) for y in YEARS}, "24 individual yearly TIFFs"
    raise ValueError(f"Unsupported input: {input_path}")


def verify_alignment(sources, specs, mapping_type):
    base = sources[0]
    if base.crs is None or base.crs.to_epsg() != 4326:
        raise ValueError(f"Expected WGS84 EPSG:4326 raster, found {base.crs}")
    tr = base.transform
    if not (tr.a > 0 and tr.e < 0 and abs(tr.b) < 1e-12 and abs(tr.d) < 1e-12):
        raise ValueError("Only north-up, non-rotated EPSG:4326 rasters are supported")
    rows = []
    for year, src in zip(YEARS, sources):
        p, band = specs[year]
        if not (1 <= band <= src.count):
            raise ValueError(f"Year {year} band {band} out of range for {p}")
        if (
            src.width != base.width
            or src.height != base.height
            or src.crs != base.crs
            or not np.allclose(tuple(src.transform), tuple(base.transform), rtol=0, atol=1e-11)
        ):
            raise ValueError(f"Raster {year} is not on the same grid as year 2000")
        rows.append(
            {
                "Year": year,
                "TIF": str(p),
                "Band": band,
                "YearMapping": mapping_type,
                "BandDescription": src.descriptions[band - 1],
                "Width": src.width,
                "Height": src.height,
                "CRS": str(src.crs),
                "PixelWidth_degree": src.transform.a,
                "PixelHeight_degree": abs(src.transform.e),
                "NoData_metadata": src.nodata,
                "Dtype": str(src.dtypes[band - 1]),
            }
        )
        if src.nodata == 0:
            logging.warning(
                "%s band %s sets NoData=0, but the classification defines 0 as VALID "
                "noncropland. Valid footprint is restricted to province polygons; "
                "verify 0 is not also used for missing values.",
                year,
                band,
            )
    return pd.DataFrame(rows)


def _polygonal_only(g):
    """Keep polygon parts of make_valid output (which can be a GeometryCollection)."""
    if g is None or g.is_empty:
        return None
    if isinstance(g, (Polygon, MultiPolygon)):
        return g
    if isinstance(g, GeometryCollection):
        pieces = [_polygonal_only(part) for part in g.geoms]
        pieces = [z for z in pieces if z is not None and not z.is_empty]
        if not pieces:
            return None
        merged = unary_union(pieces)
        return _polygonal_only(merged)
    return None  # Lines and points cannot represent provincial area.


def _repair_polygon(g, province):
    """Repair a malformed geometry without losing valid polygon pieces."""
    if g is None or g.is_empty:
        raise ValueError(f"Empty province geometry for {province}")
    if not g.is_valid:
        if shapely_make_valid is not None:
            g = shapely_make_valid(g)
        else:
            logging.warning(
                "Shapely make_valid unavailable, using buffer(0) for %s; "
                "upgrade Shapely to preserve polygon pieces reliably",
                province,
            )
            g = g.buffer(0)
    g = _polygonal_only(g)
    if g is None or g.is_empty or not g.is_valid:
        raise ValueError(f"Could not repair province polygon for {province}")
    return g


def load_provinces(path, field, enforce_31=True, report_path=None, allow_large_geometry_repair=False):
    """Read and validate province polygons; repair invalid rings and log a QC report.

    The source SHP is never modified. A >2% change in approximate polygon area
    (for a positive original area) blocks the run unless explicitly approved.
    Before/after geometry area of an INVALID polygon is only a warning proxy,
    not a reliable map-accuracy assessment.
    """
    if not path.exists():
        raise FileNotFoundError(f"Province vector does not exist: {path}")
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        raise ValueError("Province SHP has no defined CRS: do not guess its original CRS")
    if field not in gdf.columns:
        alternatives = [c for c in gdf.columns if str(c).lower() == field.lower()]
        if alternatives:
            field = alternatives[0]
        else:
            raise KeyError(f"Province name field '{field}' missing. Available: {list(gdf.columns)}")
    if gdf.geometry.isna().any() or gdf.geometry.is_empty.any():
        raise ValueError(
            "Province SHP contains null or empty geometries, which cannot be safely auto-repaired"
        )
    gdf["Province"] = gdf[field].map(province_name)
    invalid_before = int((~gdf.geometry.is_valid).sum())
    repaired_geoms = []
    issues = []
    for idx, row in gdf.iterrows():
        name = row["Province"]
        before = row.geometry
        reason = "Valid" if before.is_valid else explain_validity(before)
        after = _repair_polygon(before, name)
        repaired_geoms.append(after)
        # Compute a before/after proxy in source CRS; when degrees are used,
        # the percentage ratio is still a useful flag but not a physical area.
        original_area = float(before.area)
        fixed_area = float(after.area)
        relative_pct = (
            100 * abs(fixed_area - original_area) / original_area if original_area > 0 else float("nan")
        )
        issues.append(
            {
                "FeatureIndex": str(idx),
                "Province": name,
                "Valid_before": bool(before.is_valid),
                "Validity_reason_before": reason,
                "GeometryType_before": before.geom_type,
                "GeometryType_after": after.geom_type,
                "Valid_after": bool(after.is_valid),
                "Original_area_sourceCRS_units_squared": original_area,
                "Repaired_area_sourceCRS_units_squared": fixed_area,
                "Relative_area_change_pct_APPROX": relative_pct,
            }
        )
    gdf = gdf.set_geometry(gpd.GeoSeries(repaired_geoms, index=gdf.index, crs=gdf.crs))
    # Convert to WGS84 only AFTER repairing malformed geometries.
    gdf = gdf.to_crs("EPSG:4326")
    gdf = gdf[["Province", "geometry"]].dissolve(by="Province", as_index=False)
    gdf = gdf.set_geometry(gdf.geometry.map(lambda g: _repair_polygon(g, "dissolved province")))
    if not gdf.geometry.is_valid.all():
        raise AssertionError("Province polygons still invalid after repair and dissolve")
    if enforce_31 and len(gdf) != 31:
        raise ValueError(
            f"Found {len(gdf)} distinct provinces; expected 31. "
            "Check the SHP and names (or run with --allow-other-count for a test)"
        )
    report = pd.DataFrame(issues)
    if report_path is not None:
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report.to_csv(report_path, index=False, encoding="utf-8-sig")
    logging.info(
        "Loaded %d provinces; repaired %d invalid SHP features; QC: %s",
        len(gdf),
        invalid_before,
        report_path or "(not requested)",
    )
    if invalid_before:
        examples = report[~report.Valid_before]
        for _, row in examples.head(12).iterrows():
            logging.warning(
                "REPAIRED %s: %s; approx area shift=%.5g%%",
                row.Province,
                row.Validity_reason_before,
                row.Relative_area_change_pct_APPROX,
            )
    # Warn/block only when there is positive original area; geometry may have a
    # misleading raw area if self-crossing and must be reviewed if a large shift.
    serious = report[(~report.Valid_before) & (report.Relative_area_change_pct_APPROX > 2.0)]
    if len(serious) and not allow_large_geometry_repair:
        raise ValueError(
            f"{len(serious)} repaired SHP features changed source-CRS planar "
            "area by more than 2%. Inspect Province_geometry_repair_QC.csv "
            "and source polygons before analysis. After verifying, retry with "
            "--allow-large-geometry-repair if the change is acceptable. "
            "The original SHP has NOT been overwritten."
        )
    return gdf


def wgs84_pixel_areas_by_row(src):
    """Exact per-cell WGS84 ellipsoid polygon area for one pixel at every latitude row.

    Valid only for EPSG:4326 unrotated north-up rasters; unit = thousand hectares.
    Geodesic edges approximate very short parallels at sub-km resolution.
    """
    geod = Geod(ellps="WGS84")
    tr = src.transform
    lon = tr.c
    output = np.empty(src.height, dtype="float64")
    for row in tqdm(range(src.height), desc="WGS84 row pixel areas", leave=False):
        top = tr.f + row * tr.e
        bottom = top + tr.e
        a_m2, _ = geod.polygon_area_perimeter(
            [lon, lon + tr.a, lon + tr.a, lon], [top, top, bottom, bottom]
        )
        output[row] = abs(a_m2) / KHA_M2
    if not np.isfinite(output).all() or (output <= 0).any():
        raise ValueError("Invalid geodesic pixel areas; inspect raster geotransform")
    return output


def weighted_area(mask, row_areas):
    """Boolean pixel count by row, weighted by WGS84 cell area. Units: kha."""
    return float(np.dot(np.count_nonzero(mask, axis=1), row_areas))


def transition_update(metrics, slot, a, b, region, row_areas):
    """Update one pair of years, restricting both years to a COMMON valid footprint."""
    valid_a = (a == 0) | (a == 1)
    valid_b = (b == 0) | (b == 1)
    both = region & valid_a & valid_b
    m = {
        "Gain_kha": both & (a == 0) & (b == 1),
        "Loss_kha": both & (a == 1) & (b == 0),
        "StableCropland_kha": both & (a == 1) & (b == 1),
        "StableNoncropland_kha": both & (a == 0) & (b == 0),
        "C0_common_kha": both & (a == 1),
        "C1_common_kha": both & (b == 1),
        "CommonValidArea_kha": both,
        "InvalidPairArea_kha": region & ~(valid_a & valid_b),
    }
    for key, selector in m.items():
        metrics[key][slot] += weighted_area(selector, row_areas)


def make_metrics(n):
    return {k: np.zeros(n, dtype="float64") for k in METRICS}


def process_province(province, geom, sources, bands, geodesic_rows, tile, base):
    """Read each year ONCE per province tile, accumulating all 23 annual + 5 anchor pairs."""
    try:
        bounds = geometry_window(base, [mapping(geom)])
    except WindowError:
        raise ValueError(f"Province {province} is outside raster extent")
    x0, y0 = max(0, int(bounds.col_off)), max(0, int(bounds.row_off))
    x1 = min(base.width, int(bounds.col_off + bounds.width))
    y1 = min(base.height, int(bounds.row_off + bounds.height))
    if x0 >= x1 or y0 >= y1:
        raise ValueError(f"Empty province raster window for {province}")
    yearly_area = np.zeros(len(YEARS), dtype="float64")
    yearly_valid = np.zeros(len(YEARS), dtype="float64")
    total_mask_area = 0.0
    annual = make_metrics(len(YEARS) - 1)
    anchor = make_metrics(len(ANCHORS) - 1)
    anchor_slot = {y: i - 1 for i, y in enumerate(ANCHORS) if i > 0}
    bounds_shape = mapping(geom)
    row_starts = list(range(y0, y1, tile))
    col_starts = list(range(x0, x1, tile))
    n_tiles = len(row_starts) * len(col_starts)
    for row in tqdm(row_starts, desc=f"{province} tiles", leave=False):
        height = min(tile, y1 - row)
        row_weights = geodesic_rows[row : row + height]
        for col in col_starts:
            width = min(tile, x1 - col)
            window = Window(col, row, width, height)
            region = geometry_mask(
                [bounds_shape],
                out_shape=(height, width),
                transform=window_transform(window, base.transform),
                invert=True,
                all_touched=False,
            )
            if not region.any():
                continue
            total_mask_area += weighted_area(region, row_weights)
            prev = None
            period_start = None
            for yi, (year, src, band) in enumerate(zip(YEARS, sources, bands)):
                arr = src.read(band, window=window, masked=False)
                valid = (arr == 0) | (arr == 1)
                yearly_area[yi] += weighted_area(region & (arr == 1), row_weights)
                yearly_valid[yi] += weighted_area(region & valid, row_weights)
                if yi:
                    transition_update(annual, yi - 1, prev, arr, region, row_weights)
                if year == ANCHORS[0]:
                    period_start = arr
                elif year in anchor_slot:
                    transition_update(anchor, anchor_slot[year], period_start, arr, region, row_weights)
                    period_start = arr
                prev = arr
    if total_mask_area <= 0:
        raise ValueError(f"No province pixels inside raster for {province}")
    logging.info("%s: %d candidate tiles; included area %.2f kha", province, n_tiles, total_mask_area)
    area_rows = []
    for i, year in enumerate(YEARS):
        valid_fraction = yearly_valid[i] / total_mask_area
        area_rows.append(
            dict(
                Province=province,
                Year=year,
                Cropland_kha=yearly_area[i],
                ValidArea_kha=yearly_valid[i],
                ProvinceRasterArea_kha=total_mask_area,
                ValidFraction=valid_fraction,
            )
        )

    def assemble(stats, intervals, grouping):
        rows = []
        for j, (start, end) in enumerate(intervals):
            r = {k: float(stats[k][j]) for k in METRICS}
            c0, c1 = r["C0_common_kha"], r["C1_common_kha"]
            if c0 <= 0:
                raise ValueError(f"Zero valid initial cropland: {province} {start}-{end}")
            duration = end - start
            r.update(
                Province=province,
                StartYear=start,
                EndYear=end,
                Period=f"{start}-{end}",
                Duration=duration,
                TransitionType=grouping,
                C0_total_kha=yearly_area[start - YEARS[0]],
                C1_total_kha=yearly_area[end - YEARS[0]],
                GCR_pct=100 * r["Gain_kha"] / c0,
                LCR_pct=100 * r["Loss_kha"] / c0,
                NCR_pct=100 * (c1 - c0) / c0,
                TCR_pct=100 * (r["Gain_kha"] + r["Loss_kha"]) / c0,
                CommonValidFraction=r["CommonValidArea_kha"] / total_mask_area,
            )
            for key in ("GCR", "LCR", "NCR", "TCR"):
                r[f"{key}_pct_per_year"] = r[f"{key}_pct"] / duration
            # Full pixel-level identities must hold to numerical precision.
            r["Balance_error_kha"] = (c1 - c0) - (r["Gain_kha"] - r["Loss_kha"])
            r["ClassArea_error_kha"] = r["CommonValidArea_kha"] - (
                r["Gain_kha"] + r["Loss_kha"] + r["StableCropland_kha"] + r["StableNoncropland_kha"]
            )
            max_error = 1e-7 * max(c0, r["CommonValidArea_kha"], 1.0)
            if abs(r["Balance_error_kha"]) > max_error or abs(r["ClassArea_error_kha"]) > max_error:
                raise AssertionError(f"Area identity broken at {province} {start}-{end}: {r}")
            rows.append(r)
        return rows

    annual_pairs = list(zip(YEARS[:-1], YEARS[1:]))
    anchor_pairs = list(zip(ANCHORS[:-1], ANCHORS[1:]))
    return (area_rows, assemble(annual, annual_pairs, "Annual"), assemble(anchor, anchor_pairs, "Anchor"))


def export_outputs(outdir, manifest, year_df, annual_df, anchor_df, invalid_limit):
    def write(df, name):
        df.to_csv(outdir / name, index=False, encoding="utf-8-sig", float_format="%.12g")

    year_df = year_df.sort_values(["Province", "Year"]).reset_index(drop=True)
    annual_df = annual_df.sort_values(["Province", "StartYear"]).reset_index(drop=True)
    anchor_df = anchor_df.sort_values(["Province", "StartYear"]).reset_index(drop=True)
    write(manifest, "Raster_manifest.csv")
    write(year_df, "CACD_province_year_area_geodesic.csv")
    wide = year_df.pivot(index="Province", columns="Year", values="Cropland_kha").reset_index()
    wide.columns = [str(c) for c in wide.columns]
    write(wide, "crop_area_RECALCULATED_kha.csv")
    write(annual_df, "CACD_true_annual_transitions.csv")
    write(anchor_df, "CACD_true_anchor_transitions.csv")
    # Sum of YEAR-BY-YEAR switches (can count the SAME cell multiple times).
    sub = []
    for a, b in zip(ANCHORS[:-1], ANCHORS[1:]):
        ss = annual_df[(annual_df.StartYear >= a) & (annual_df.EndYear <= b)]
        c = ss.groupby("Province", as_index=False)[["Gain_kha", "Loss_kha"]].sum()
        c = c.rename(columns={"Gain_kha": "AnnualEventsGain_kha", "Loss_kha": "AnnualEventsLoss_kha"})
        c["StartYear"] = a
        c["EndYear"] = b
        sub.append(c)
    events = pd.concat(sub, ignore_index=True).merge(
        anchor_df[["Province", "StartYear", "EndYear", "Gain_kha", "Loss_kha"]],
        on=["Province", "StartYear", "EndYear"],
        validate="one_to_one",
    )
    events["ExcessGainEvents_kha"] = events.AnnualEventsGain_kha - events.Gain_kha
    events["ExcessLossEvents_kha"] = events.AnnualEventsLoss_kha - events.Loss_kha
    write(events, "CACD_within_period_repeated_events.csv")
    # Export all step 1 tables in one workbook.
    try:
        with pd.ExcelWriter(outdir / "CACD_Step1_Results.xlsx", engine="openpyxl") as writer:
            for df, sheet in [
                (anchor_df, "Five_period_transitions"),
                (annual_df, "Annual_transitions"),
                (year_df, "Annual_cropland_area"),
                (events, "Repeated_event_check"),
                (manifest, "Raster_manifest"),
            ]:
                df.to_excel(writer, sheet_name=sheet, index=False)
    except ImportError:
        logging.warning("openpyxl not installed: skipped XLSX; all CSV files were written")
    # Critical QC: a normal year should have a valid footprint throughout the province.
    worst_year = year_df.loc[year_df.ValidFraction.idxmin()]
    worst_pair = pd.concat([annual_df, anchor_df], ignore_index=True)
    worst_pair = worst_pair.loc[worst_pair.CommonValidFraction.idxmin()]
    logging.info(
        "Min valid year fraction: %.7f at %s %s",
        worst_year.ValidFraction,
        worst_year.Province,
        worst_year.Year,
    )
    logging.info(
        "Min common valid pair fraction: %.7f at %s %s",
        worst_pair.CommonValidFraction,
        worst_pair.Province,
        worst_pair.Period,
    )
    qc = pd.DataFrame(
        [
            dict(
                Check="year_min_valid_fraction",
                Value=float(worst_year.ValidFraction),
                MinimumRequired=1 - invalid_limit,
                Details=f"{worst_year.Province} {worst_year.Year}",
            ),
            dict(
                Check="pair_min_common_valid_fraction",
                Value=float(worst_pair.CommonValidFraction),
                MinimumRequired=1 - invalid_limit,
                Details=f"{worst_pair.Province} {worst_pair.Period}",
            ),
            dict(
                Check="max_abs_pixel_balance_error_kha",
                Value=float(anchor_df.Balance_error_kha.abs().max()),
                MinimumRequired=np.nan,
                Details="Should be effectively zero",
            ),
        ]
    )
    write(qc, "CACD_Step1_QC.csv")
    if worst_year.ValidFraction < 1 - invalid_limit or worst_pair.CommonValidFraction < 1 - invalid_limit:
        raise RuntimeError(
            f"Raster invalid area exceeds {invalid_limit * 100:.2f}% in a province/year or pair. "
            "CSV/XLSX diagnostics have been written, but review NoData/coverage before publication. "
            "Only increase --max-invalid-fraction if scientifically justified."
        )
    make_figures(outdir, year_df, anchor_df)
    return anchor_df


def make_figures(outdir, year_df, anchor_df):
    figdir = outdir / "figures"
    figdir.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    yearly = year_df.groupby("Year", as_index=False).Cropland_kha.sum()
    total = anchor_df.groupby(["StartYear", "EndYear"], as_index=False)[
        ["Gain_kha", "Loss_kha", "C0_common_kha"]
    ].sum()
    total["GCR_annual_pct"] = (
        100 * total.Gain_kha / total.C0_common_kha / (total.EndYear - total.StartYear)
    )
    total["LCR_annual_pct"] = (
        100 * total.Loss_kha / total.C0_common_kha / (total.EndYear - total.StartYear)
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    axes[0].plot(yearly.Year, yearly.Cropland_kha / 1000, color="#24476e", marker="o", ms=3)
    axes[0].set_xlabel("Year")
    axes[0].set_ylabel("Cropland extent (million ha)")
    axes[0].set_title("a  National cropland extent")
    x = np.arange(len(total))
    axes[1].bar(x - 0.19, total.GCR_annual_pct, width=0.37, label="Gross gain", color="#2a9d8f")
    axes[1].bar(x + 0.19, total.LCR_annual_pct, width=0.37, label="Gross loss", color="#c76d3a")
    axes[1].set_xticks(x, [f"{r.StartYear}–{r.EndYear}" for r in total.itertuples()], rotation=25)
    axes[1].set_ylabel("Annualized turnover (% of baseline cropland / yr)")
    axes[1].set_title("b  Actual pixel conversions")
    axes[1].legend(frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"Step1_national_physical_changes.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    # Provinces × intervals, true gross rates not net-area changes.
    periods = [f"{a}-{b}" for a, b in zip(ANCHORS[:-1], ANCHORS[1:])]
    provinces = sorted(anchor_df.Province.unique())
    fig, axes = plt.subplots(1, 2, figsize=(11, 8), sharey=True, constrained_layout=True)
    for ax, col, title in zip(
        axes,
        ("GCR_pct_per_year", "LCR_pct_per_year"),
        ("a  Gross cropland gain", "b  Gross cropland loss"),
    ):
        pivot = anchor_df.pivot(index="Province", columns="Period", values=col).reindex(
            index=provinces, columns=periods
        )
        arr = pivot.to_numpy(dtype=float)
        vmax = float(np.nanpercentile(arr, 95))
        im = ax.imshow(
            arr, interpolation="nearest", aspect="auto", cmap="YlGnBu", vmin=0, vmax=max(vmax, 1e-10)
        )
        ax.set_yticks(np.arange(len(provinces)), labels=provinces)
        ax.set_xticks(np.arange(len(periods)), labels=periods, rotation=40, ha="right")
        ax.set_title(title)
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label("% / year")
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"Step1_provincial_GCR_LCR_heatmaps.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run(args):
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(outdir / "Step1_run.log", encoding="utf-8"),
        ],
        force=True,
    )
    if args.inspect:
        input_path = Path(args.tif_input)
        if not input_path.exists():
            raise FileNotFoundError(f"CACD input does not exist: {input_path}")
        if input_path.is_dir():
            candidates = sorted(
                p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() in (".tif", ".tiff")
            )
            print(f"\nCACD directory: {input_path} | TIFF count={len(candidates)}")
            years_seen = {}
            for p in candidates:
                year = _label_year(p.stem)
                print(f"  {year if year is not None else 'UNRECOGNIZED'}: {p.name}")
                if year in YEARS:
                    years_seen.setdefault(year, []).append(str(p))
            missing = sorted(set(YEARS) - set(years_seen))
            duplicates = {year: paths for year, paths in years_seen.items() if len(paths) > 1}
            print("Detected years:", sorted(years_seen))
            print("Missing years:", missing if missing else "NONE")
            print("Duplicate year files:", duplicates if duplicates else "NONE")
            print("Expected: CACD-v1-2000.tif ... CACD-v1-2023.tif")
            print()
            return
        with rasterio.open(input_path) as src:
            print("\n====== CACD INPUT INSPECTION ======")
            print("Source:", args.tif_input)
            print("Raster size:", src.width, "x", src.height)
            print("Bands:", src.count, "/ CRS:", src.crs)
            print("Transform:", src.transform)
            print("NoData:", src.nodata)
            print("Descriptions:", src.descriptions)
            print("Dataset tags:", src.tags())
            if src.count == 1:
                print("NOTICE: 1 band only; cannot calculate 24-year transitions from this TIFF alone.")
            elif src.count == 24:
                print(
                    "NOTICE: 24 bands. Confirm band/year mapping in descriptions or chronological order."
                )
            else:
                print("NOTICE: expected 24 bands, please verify the source contents.")
            print("===================================\n")
        return
    specs, mapping_type = discover_inputs(Path(args.tif_input))
    provinces = load_provinces(
        Path(args.province_shp),
        args.province_field,
        enforce_31=not args.allow_other_count,
        report_path=outdir / "Province_geometry_repair_QC.csv",
        allow_large_geometry_repair=args.allow_large_geometry_repair,
    )
    all_area, all_annual, all_anchor = [], [], []
    with ExitStack() as stack:
        unique_paths = list(dict.fromkeys(specs[y][0] for y in YEARS))
        open_handles = {p: stack.enter_context(rasterio.open(p)) for p in unique_paths}
        sources = [open_handles[specs[y][0]] for y in YEARS]
        bands = [specs[y][1] for y in YEARS]
        manifest = verify_alignment(sources, specs, mapping_type)
        manifest.to_csv(outdir / "Raster_manifest.csv", index=False, encoding="utf-8-sig")
        weights = wgs84_pixel_areas_by_row(sources[0])
        for rec in tqdm(
            provinces.itertuples(index=False), total=len(provinces), desc="Province progress"
        ):
            area, annual, anchor = process_province(
                rec.Province, rec.geometry, sources, bands, weights, args.tile, sources[0]
            )
            all_area.extend(area)
            all_annual.extend(annual)
            all_anchor.extend(anchor)
            pd.DataFrame(all_anchor).to_csv(
                outdir / "_Step1_anchor_checkpoint.csv", index=False, encoding="utf-8-sig"
            )
    results = export_outputs(
        outdir,
        manifest,
        pd.DataFrame(all_area),
        pd.DataFrame(all_annual),
        pd.DataFrame(all_anchor),
        args.max_invalid_fraction,
    )
    logging.info(
        "Step1 COMPLETE: %d anchor records, %d annual records; output: %s",
        len(results),
        len(all_annual),
        outdir,
    )


def self_test():
    """Small reproducible two-province, 24-year synthetic test (NOT research results)."""
    import tempfile
    from rasterio.transform import from_origin
    from shapely.geometry import box

    with tempfile.TemporaryDirectory(prefix="cacd_step1_test_") as d:
        root = Path(d)
        tifs = root / "tifs"
        tifs.mkdir()
        transform = from_origin(110, 40, 0.05, 0.05)
        a = np.zeros((6, 8), dtype=np.uint8)
        a[0, 0] = 1
        a[0, 1] = 1
        a[1, 0] = 1
        a[2, 4] = 1
        for year in YEARS:
            v = a.copy()
            if year >= 2001:
                v[0, 0] = 0  # loss in province A
                v[3, 4] = 1  # gain in province B
            if year >= 2002:
                v[0, 2] = 1  # gain in A
            if year >= 2004:
                v[0, 0] = 1  # re-gain in A
            if year >= 2019:
                v[2, 4] = 0  # loss in B
            with rasterio.open(
                tifs / f"CACD_{year}.tif",
                "w",
                driver="GTiff",
                height=6,
                width=8,
                count=1,
                dtype="uint8",
                crs="EPSG:4326",
                transform=transform,
            ) as dst:
                dst.write(v, 1)
        polygons = gpd.GeoDataFrame(
            {"name": ["A", "B"]},
            geometry=[box(110, 39.7, 110.2, 40), box(110.2, 39.7, 110.4, 40)],
            crs="EPSG:4326",
        )
        shp = root / "provinces.gpkg"
        polygons.to_file(shp, driver="GPKG")
        # Explicit invalid-polygon regression test: self-crossing bow-tie.
        from shapely.geometry import Polygon

        bowtie = Polygon([(110.0, 39.7), (110.2, 40.0), (110.0, 40.0), (110.2, 39.7), (110.0, 39.7)])
        assert not bowtie.is_valid
        repaired = _repair_polygon(bowtie, "synthetic invalid geometry")
        assert repaired.is_valid and repaired.area > 0
        arg = argparse.Namespace(
            output_dir=str(root / "out"),
            tif_input=str(tifs),
            inspect=False,
            province_shp=str(shp),
            province_field="name",
            tile=3,
            allow_other_count=True,
            max_invalid_fraction=0.005,
            allow_large_geometry_repair=False,
        )
        run(arg)
        anchors = pd.read_csv(root / "out" / "CACD_true_anchor_transitions.csv")
        row_a = anchors[(anchors.Province == "A") & (anchors.StartYear == 2000)].iloc[0]
        row_b = anchors[(anchors.Province == "B") & (anchors.StartYear == 2000)].iloc[0]
        assert row_a.Gain_kha > 0 and abs(row_a.Loss_kha) < 1e-9
        assert row_b.Gain_kha > 0 and abs(row_b.Loss_kha) < 1e-9
        assert np.allclose(anchors.Balance_error_kha, 0, atol=1e-9)
        events = pd.read_csv(root / "out" / "CACD_within_period_repeated_events.csv")
        assert (
            events[(events.Province == "A") & (events.StartYear == 2000)].iloc[0].ExcessLossEvents_kha > 0
        )
        # Second test: a genuine 24-band TIFF stack with the exact same yearly pixels.
        stack_path = root / "CACD-v1-2000至2023.tif"
        with rasterio.open(tifs / "CACD_2000.tif") as base_src:
            meta = base_src.meta.copy()
        meta.update(count=24)
        with rasterio.open(stack_path, "w", **meta) as dst:
            for band, year in enumerate(YEARS, start=1):
                with rasterio.open(tifs / f"CACD_{year}.tif") as src_y:
                    dst.write(src_y.read(1), band)
                dst.set_band_description(band, f"CACD {year}")
        arg.tif_input = str(stack_path)
        arg.output_dir = str(root / "out_stack")
        run(arg)
        anchor_stack = pd.read_csv(root / "out_stack" / "CACD_true_anchor_transitions.csv")
        for key in (
            "Gain_kha",
            "Loss_kha",
            "C0_common_kha",
            "C1_common_kha",
            "GCR_pct_per_year",
            "LCR_pct_per_year",
        ):
            assert np.allclose(anchors[key], anchor_stack[key], rtol=1e-10, atol=1e-9), key
        print("SELF-TEST PASSED: annual TIFFs AND 24-band TIFF produce identical results")


def main():
    parser = argparse.ArgumentParser(
        description="Step 1: CACD-v1 annual 2000..2023 WGS84 0/1 GeoTIFFs: true province-level gains/losses"
    )
    parser.add_argument(
        "--tif-input",
        default=str(TIF_INPUT),
        help="Path to directory containing CACD-v1-2000.tif ... CACD-v1-2023.tif (or optional 24-band TIFF)",
    )
    parser.add_argument("--tif-root", dest="tif_input", help=argparse.SUPPRESS)
    parser.add_argument("--province-shp", default=str(PROVINCE_SHP))
    parser.add_argument("--province-field", default=PROVINCE_FIELD)
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--tile", type=int, default=1024, help="Raster window edge in pixels")
    parser.add_argument(
        "--max-invalid-fraction",
        type=float,
        default=0.03,
        help="Maximum invalid fraction inside any province/year or pair",
    )
    parser.add_argument(
        "--allow-other-count",
        action="store_true",
        help="ONLY for pilot tests with fewer than 31 provinces",
    )
    parser.add_argument(
        "--allow-large-geometry-repair",
        action="store_true",
        help="Proceed despite >2%% approximate area changes of repaired province polygons; manual review required",
    )
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Only inspect input TIFF, band-year mapping; do not calculate",
    )
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if not 0 <= args.max_invalid_fraction < 1:
            parser.error("Invalid area fraction must be in [0, 1).")
        if args.tile < 64:
            raise ValueError("--tile must be >=64 (unless using --self-test)")
        run(args)


if __name__ == "__main__":
    main()
