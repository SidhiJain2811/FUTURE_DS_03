"""Tests for marketing channel metrics, rankings, zero-spend, and missing financials."""

import numpy as np
import pandas as pd
import pytest

from modules.channel_analysis import analyze_channels


def test_channel_metrics_rankings_and_lead_waste_flag():
    df = pd.DataFrame({
        "channel": ["Organic Search", "Social Media", "Paid Search", "Referral"],
        "visitors": [5000.0, 8000.0, 4000.0, 1000.0],
        "leads": [200.0, 400.0, 200.0, 80.0],
        "mqls": [120.0, 80.0, 100.0, 60.0],
        "customers": [20.0, 4.0, 10.0, 16.0],
        "marketing_cost": [1000.0, 6000.0, 5000.0, 800.0],
        "revenue": [40000.0, 3000.0, 15000.0, 32000.0],
    })
    res = analyze_channels(df)

    assert res.available
    assert res.cost_available
    assert res.revenue_available

    tbl = res.table.set_index("Channel")
    assert tbl.loc["Organic Search", "CAC"] == pytest.approx(50.0)
    assert tbl.loc["Paid Search", "CAC"] == pytest.approx(500.0)
    assert tbl.loc["Social Media", "ROI (%)"] == pytest.approx(-50.0)
    assert tbl.loc["Referral", "Lead-to-Customer (%)"] == pytest.approx(20.0)

    # Channel contribution shares sum to 100%
    assert tbl["Lead Share (%)"].sum() == pytest.approx(100.0, abs=0.05)
    assert tbl["Customer Share (%)"].sum() == pytest.approx(100.0, abs=0.05)

    assert res.highlights["best_performing"]["channel"] == "Organic Search"
    assert res.highlights["best_efficiency"]["channel"] == "Referral"
    assert res.highlights["highest_cac"]["channel"] == "Social Media"
    assert any(item["channel"] == "Social Media" for item in res.lead_waste_channels)


def test_channel_handles_missing_cost_and_zero_spend_honestly():
    df_no_fin = pd.DataFrame({
        "channel": ["Email Marketing", "Direct Traffic"],
        "leads": [100.0, 50.0],
        "customers": [10.0, 5.0],
    })
    res1 = analyze_channels(df_no_fin)
    assert not res1.cost_available
    assert not res1.revenue_available
    assert res1.table["CAC"].isna().all()
    assert res1.table["ROI (%)"].isna().all()

    df_zero_spend = pd.DataFrame({
        "channel": ["Direct Traffic", "Paid Search"],
        "leads": [100.0, 100.0],
        "customers": [10.0, 5.0],
        "marketing_cost": [0.0, 1000.0],
        "revenue": [5000.0, 2000.0],
    })
    res2 = analyze_channels(df_zero_spend)
    tbl = res2.table.set_index("Channel")
    # Zero spend -> ROI is undefined (NaN), NOT inf or 0%
    assert pd.isna(tbl.loc["Direct Traffic", "ROI (%)"])
    assert tbl.loc["Paid Search", "ROI (%)"] == pytest.approx(100.0)
    assert any("Zero reported paid spend" in n for n in res2.notes)
