"""Tests for the deterministic, rule-based business recommendation engine."""

import pandas as pd

from modules.channel_analysis import analyze_channels
from modules.funnel_analysis import compute_funnel_summary
from modules.recommendation_engine import generate_recommendations


def test_recommendations_cover_core_patterns_with_all_five_fields():
    df = pd.DataFrame({
        "channel": ["Social Media", "Referral", "Paid Search"],
        "visitors": [20000.0, 2000.0, 10000.0],
        "leads": [300.0, 100.0, 150.0],          # Low overall V2L = 550 / 32000 = 1.72%
        "mqls": [60.0, 75.0, 70.0],              # Low overall L2M = 205 / 550 = 37.3%
        "opportunities": [20.0, 40.0, 35.0],
        "customers": [2.0, 15.0, 4.0],           # Low O2C = 21 / 95 = 22.1%
        "marketing_cost": [9000.0, 500.0, 7000.0],
        "revenue": [4000.0, 30000.0, 8000.0],    # Social Media negative ROI
    })
    mapping = {k: k for k in ("visitors", "leads", "mqls", "opportunities", "customers", "marketing_cost", "revenue")}
    funnel = compute_funnel_summary(df, mapping)
    channels = analyze_channels(df)
    recs = generate_recommendations(funnel, channels)

    assert len(recs) >= 4
    categories = {r.category for r in recs}
    assert "Top-of-Funnel Conversion" in categories
    assert "Lead Qualification" in categories
    assert "Sales Conversion" in categories
    assert "Channel Lead Quality" in categories
    assert "Budget Efficiency" in categories

    for rec in recs:
        assert rec.priority in ("High", "Medium", "Low")
        assert rec.observed_problem.strip()
        assert rec.supporting_metric.strip()
        assert rec.possible_reason.strip()
        assert rec.recommended_action.strip()
        assert rec.expected_benefit.strip()
        # Verify recommendations don't fabricate promised lift percentages
        assert "will increase conversion by" not in rec.expected_benefit.lower()
        assert "guaranteed" not in rec.expected_benefit.lower()
