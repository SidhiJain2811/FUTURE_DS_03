"""Tests for funnel conversion, drop-off, zero denominators, and population handling."""

import numpy as np
import pandas as pd
import pytest

from modules.column_mapping import detect_population_notes, suggest_column_mapping
from modules.funnel_analysis import compute_funnel_summary, safe_pct


def test_exact_funnel_conversion_and_dropoff_math():
    df = pd.DataFrame({
        "visitors": [1000.0, 1000.0],
        "leads": [100.0, 100.0],
        "mqls": [60.0, 40.0],
        "opportunities": [25.0, 25.0],
        "customers": [10.0, 10.0],
        "marketing_cost": [5000.0, 5000.0],
        "revenue": [25000.0, 15000.0],
    })
    mapping = {k: k for k in df.columns}
    summary = compute_funnel_summary(df, mapping, granularity="aggregate")

    assert summary.valid
    assert summary.total_visitors == 2000.0
    assert summary.total_leads == 200.0
    assert summary.total_qualified_leads == 100.0
    assert summary.total_opportunities == 50.0
    assert summary.total_customers == 20.0

    # Overall CR = 20 / 2000 * 100 = 1.0%
    assert summary.overall_conversion_rate == pytest.approx(1.0)
    assert summary.overall_cac == pytest.approx(500.0)
    assert summary.overall_roi_pct == pytest.approx(300.0)  # (40k - 10k) / 10k * 100

    st_tbl = summary.stage_table.set_index("stage_key")
    assert st_tbl.loc["leads", "Stage Conversion (%)"] == pytest.approx(10.0)
    assert st_tbl.loc["leads", "Drop-off Rate (%)"] == pytest.approx(90.0)
    assert st_tbl.loc["leads", "Lost Users"] == pytest.approx(1800.0)
    assert st_tbl.loc["leads", "Stage Retention (%)"] == pytest.approx(10.0)

    assert st_tbl.loc["mqls", "Stage Conversion (%)"] == pytest.approx(50.0)
    assert st_tbl.loc["mqls", "Drop-off Rate (%)"] == pytest.approx(50.0)
    assert st_tbl.loc["customers", "Cumulative Conversion (%)"] == pytest.approx(1.0)

    assert summary.biggest_bottleneck is not None
    assert summary.biggest_bottleneck["from_stage_key"] == "visitors"
    assert summary.biggest_bottleneck["to_stage_key"] == "leads"


def test_zero_denominator_returns_none_or_nan():
    assert safe_pct(10, 0) is None
    assert safe_pct(10, None) is None
    assert safe_pct(None, 100) is None

    df = pd.DataFrame({
        "visitors": [0.0],
        "leads": [0.0],
        "customers": [0.0],
        "marketing_cost": [0.0],
        "revenue": [0.0],
    })
    mapping = {k: k for k in df.columns}
    summary = compute_funnel_summary(df, mapping, granularity="aggregate")

    assert summary.valid
    assert summary.overall_conversion_rate is None
    assert summary.overall_cac is None
    assert summary.overall_roi_pct is None
    assert pd.isna(summary.stage_table.loc[1, "Stage Conversion (%)"])
    assert pd.isna(summary.stage_table.loc[1, "Drop-off Rate (%)"])


def test_incomplete_funnel_stages_do_not_fabricate_overall_cr():
    df = pd.DataFrame({
        "leads": [200.0],
        "customers": [20.0],
    })
    mapping = {"leads": "leads", "customers": "customers"}
    summary = compute_funnel_summary(df, mapping, granularity="aggregate")

    assert summary.valid
    # No visitors column -> overall visitor-to-customer CR must remain None
    assert summary.overall_conversion_rate is None
    # Completion rate uses earliest/latest mapped stages cleanly
    assert summary.funnel_completion_rate == pytest.approx(10.0)
    assert summary.cost_available is False
    assert summary.revenue_available is False
    assert summary.total_marketing_cost is None
    assert summary.total_revenue is None


def test_record_level_stage_label_deduplicates_unique_ids():
    df = pd.DataFrame({
        "lead_id": ["L1", "L1", "L2", "L3", "L4"],
        "stage_label": ["Lead", "Customer", "MQL", "Lead", "Opportunity"],
    })
    mapping = {"lead_id": "lead_id", "stage_label": "stage_label"}
    summary = compute_funnel_summary(df, mapping, granularity="record_level")

    assert summary.valid
    counts = dict(zip(summary.stage_table["stage_key"], summary.stage_table["Count"]))
    # L1 reached Customer so counted at all earlier stages; L4 reached Opportunity; L2 MQL; L3 Lead
    assert counts["leads"] == 4.0
    assert counts["mqls"] == 3.0
    assert counts["opportunities"] == 2.0
    assert counts["customers"] == 1.0


def test_sessions_header_triggers_population_assumption_note():
    mapping = suggest_column_mapping(["date", "website_sessions", "signups", "orders"])
    notes = detect_population_notes(mapping)
    assert any("session" in n.lower() for n in notes)


def test_attribution_lag_warning_when_step_exceeds_100_pct():
    df = pd.DataFrame({
        "leads": [10.0],
        "opportunities": [5.0],
        "customers": [8.0],
    })
    mapping = {"leads": "leads", "opportunities": "opportunities", "customers": "customers"}
    summary = compute_funnel_summary(df, mapping, granularity="aggregate")

    assert any(">100%" in w for w in summary.warnings)
