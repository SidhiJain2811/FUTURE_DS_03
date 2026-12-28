"""Tests for dataset validation and auditable cleaning pipeline."""

import numpy as np
import pandas as pd

from modules.column_mapping import suggest_column_mapping
from modules.data_cleaning import CleaningOptions, clean_dataset
from modules.data_validation import validate_dataset


def test_validation_detects_missing_values_and_duplicates():
    raw = pd.DataFrame({
        "date": ["2025-01-01", "2025-01-01", "2025-01-02"],
        "channel": ["Paid Search", "Paid Search", "Organic Search"],
        "visitors": [100, 100, np.nan],
        "leads": [10, 10, 5],
        "customers": [2, 2, 1],
    })
    mapping = suggest_column_mapping(list(raw.columns))
    report = validate_dataset(raw, mapping)

    assert report.is_valid
    assert report.duplicate_row_count == 1
    assert any(i.category == "Duplicates" for i in report.issues)
    assert any(i.category == "Missing Values" and i.column == "visitors" for i in report.issues)


def test_validation_flags_invalid_types_negatives_and_bad_dates():
    raw = pd.DataFrame({
        "date": ["2025-01-01", "not-a-date", "2025-01-03"],
        "channel": ["Paid Search", "paid search ", "Email"],
        "visitors": [200, "abc", -15],
        "leads": [20, 10, 5],
        "marketing_cost": ["$1,200.50", -50, 300],
    })
    mapping = suggest_column_mapping(list(raw.columns))
    report = validate_dataset(raw, mapping)

    assert report.is_valid  # warnings, not fatal blockers
    assert report.invalid_date_count == 1
    assert report.invalid_numeric_counts.get("visitors") == 1
    assert report.negative_value_counts.get("visitors") == 1
    assert report.negative_value_counts.get("marketing_cost") == 1
    assert len(report.inconsistent_channels) == 1


def test_validation_detects_funnel_hierarchy_violation():
    raw = pd.DataFrame({
        "date": ["2025-01-01", "2025-01-02"],
        "channel": ["Email", "Email"],
        "visitors": [100, 50],
        "leads": [12, 8],
        "customers": [2, 15],  # > leads on row 2
    })
    mapping = suggest_column_mapping(list(raw.columns))
    report = validate_dataset(raw, mapping)

    assert report.is_valid
    assert len(report.funnel_violation_details) == 1
    assert report.funnel_violation_details[0]["row_violations"] == 1
    assert any(i.category == "Funnel Relationship" for i in report.issues)


def test_validation_errors_on_insufficient_stages_or_duplicate_mapping():
    raw = pd.DataFrame({
        "date": ["2025-01-01"],
        "channel": ["Organic Search"],
        "visitors": [100],
    })
    mapping = suggest_column_mapping(list(raw.columns))
    report = validate_dataset(raw, mapping)
    assert not report.is_valid
    assert any(i.category == "Mandatory Columns" and i.severity == "error" for i in report.issues)

    # Duplicate assignment
    bad_map = {"visitors": "visitors", "leads": "visitors"}
    report2 = validate_dataset(raw, bad_map)
    assert not report2.is_valid
    assert any(i.category == "Column Mapping" and i.severity == "error" for i in report2.issues)


def test_cleaning_preserves_raw_df_and_never_fabricates_numeric_missing():
    raw = pd.DataFrame({
        "date": ["2025-01-01", "2025-01-01", "2025-01-02", "2025-01-03"],
        "channel": [" paid search ", "paid search", "Organic", "email"],
        "campaign": [None, None, "SEO", "Digest"],
        "visitors": [100, 100, -5, "bad"],
        "leads": [10, 10, 4, 6],
        "marketing_cost": ["$500", "$500", np.nan, "250.25"],
    })
    raw_snapshot = raw.copy(deep=True)
    mapping = suggest_column_mapping(list(raw.columns))
    result = clean_dataset(raw, mapping, CleaningOptions())

    # Raw input must be untouched
    pd.testing.assert_frame_equal(raw, raw_snapshot)

    assert result.original_row_count == 4
    assert result.duplicates_removed == 1
    assert result.processed_row_count == 3
    assert result.negative_cells_nulled == 1
    assert result.invalid_numeric_cells == 1

    # Channels normalized consistently
    assert set(result.cleaned_df["channel"].tolist()) == {"Paid Search", "Organic Search", "Email Marketing"}

    # Missing marketing_cost stays NaN (never imputed as 0)
    organic_cost = result.cleaned_df.loc[result.cleaned_df["channel"] == "Organic Search", "marketing_cost"].iloc[0]
    assert pd.isna(organic_cost)

    # Audit log is non-empty
    assert len(result.operations_log) >= 3
