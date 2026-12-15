"""Small deterministic checks independent of the source rasters and supplementary files."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "interval"))
from step2_panel import PCS, YEARS, PAIRS, RESPONSES, PROVINCE_ORDER, build_panel, load_cacd
from step5_gtwr import MODELS, XCOL, YCOL, local_estimate, read_data, weight_matrix
from step6_bandwidth import parse_bws
from fig7 import prepare, ZONES
from verify_results import compare


def example():
    levels = []
    trans = []
    for i, p in enumerate(PROVINCE_ORDER):
        for j, y in enumerate(YEARS):
            levels.append(
                dict(Province=p, Year=y, x=80 + i, y=32, **{k: j * (i + 1) for k in (*PCS, *RESPONSES)})
            )
        for a, b in PAIRS:
            trans.append(
                dict(
                    Province=p,
                    StartYear=a,
                    EndYear=b,
                    Period=f"{a}-{b}",
                    GCR_pct=3.0,
                    LCR_pct=2.0,
                    NCR_pct=1.0,
                    TCR_pct=5.0,
                    GCR_pct_per_year=3 / (b - a),
                    LCR_pct_per_year=2 / (b - a),
                    Balance_error_kha=0.0,
                    CommonValidFraction=0.98,
                )
            )
    return pd.DataFrame(levels), pd.DataFrame(trans)


def test_durations_and_gross_rates():
    levels, trans = example()
    d = build_panel(levels, trans)
    assert len(d) == 155
    last = d[d.StartYear == 2020]
    assert last.Duration.eq(3).all() and last.MidYear.eq(2021.5).all()
    assert last.GCR_pp_per_year.eq(1.0).all()
    assert d[d.StartYear == 2015].GCR_pp_per_year.eq(0.6).all()
    assert np.allclose(d.TCR_pp_per_year, d.GCR_pp_per_year + d.LCR_pp_per_year)
    assert np.allclose(d.NCR_pp_per_year, d.GCR_pp_per_year - d.LCR_pp_per_year)


@pytest.mark.parametrize(
    "key,invalid", [("CommonValidFraction", 0.9), ("NCR_pct", 8.0), ("GCR_pct_per_year", 99.0)]
)
def test_bad_input_rejected(tmp_path, key, invalid):
    _, trans = example()
    trans.loc[0, key] = invalid
    f = tmp_path / "test.csv"
    trans.to_csv(f, index=False)
    with pytest.raises(ValueError):
        load_cacd(f)


def test_mismatched_labels(tmp_path):
    d = build_panel(*example())
    d.loc[0, "Period"] = "2020-2023"
    f = tmp_path / "test.csv"
    d.to_csv(f, index=False)
    with pytest.raises(ValueError):
        read_data(f)


def test_local_estimator_and_weights():
    d = build_panel(*example())
    w = weight_matrix(d, d, 1900, 10)
    assert np.allclose(w, w.T) and np.allclose(np.diag(w), 1.0)
    x = np.linspace(-1, 1, 155)[:, None]
    pred, beta, *_, qc = local_estimate(x, 1 + 2 * x[:, 0], x, w, ["x"])
    assert np.all(qc == "PASS")
    np.testing.assert_allclose(beta[:, 1], 2.0)
    np.testing.assert_allclose(pred, 1 + 2 * x[:, 0], atol=1e-12)


def test_model_definitions_and_bandwidths():
    assert MODELS["M2_integrated"] == MODELS["M0_4PC_change"] + MODELS["M1_CACD_only"] == list(XCOL)
    assert parse_bws("2500,1900,1900") == [1900.0, 2500.0]


def test_figure_layout():
    m = build_panel(*example())[["Province", "Period"]]
    m = m.merge(pd.DataFrame({"Outcome": list(YCOL)}), how="cross")
    m["QC"] = "PASS"
    m["Model"] = "M2_integrated"
    for k in XCOL:
        m["Beta_" + k] = 0.1
    z = pd.read_csv(ZONES)
    frame, _ = prepare(m, z)
    assert len(frame) * len(XCOL) == 5580
    assert frame[frame.Province == "Tianjin"].ClimateZone.eq("WTSR").all()
    with pytest.raises(ValueError):
        prepare(m.iloc[1:], z)


def test_keyed_numeric_verification():
    a = pd.DataFrame({"id": [2, 1], "x": [1.0, 3.0]})
    b = pd.DataFrame({"id": [1.0, 2.0], "x": [3.0, 1.0]})
    assert compare(a, b, ["id"]) == 2
    a.loc[0, "x"] += 0.01
    with pytest.raises(AssertionError):
        compare(a, b, ["id"])
