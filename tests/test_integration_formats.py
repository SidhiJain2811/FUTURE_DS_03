"""Integration tests covering file formats, custom headers, filters, trends, and exports."""

import io
from pathlib import Path

import pandas as pd
import pytest

from modules.channel_analysis import analyze_channels
from modules.column_mapping import suggest_column_mapping
from modules.data_cleaning import clean_dataset
from modules.data_loader import DataLoadError, load_dataset, load_sample_dataset
from modules.data_validation import validate_dataset
from modules.funnel_analysis import compute_funnel_summary
from modules.recommendation_engine import generate_recommendations
from modules.report_generator import (
    generate_cleaned_csv_bytes,
    generate_pdf_report,
    generate_summary_text,
)
from modules.trend_analysis import compute_trends


def test_sample_dataset_end_to_end_pipeline():
    raw, meta = load_sample_dataset()
    assert meta["raw_rows"] == 2200
    mapping = suggest_column_mapping(list(raw.columns))
    validation = validate_dataset(raw, mapping)
    assert validation.is_valid
    assert validation.duplicate_row_count == 10
    assert validation.invalid_date_count == 0
    assert len(validation.inconsistent_channels) >= 4
    assert validation.negative_value_counts

    cleaned = clean_dataset(raw, mapping)
    assert cleaned.duplicates_removed == 10
    assert cleaned.processed_row_count == 2190
    assert cleaned.cleaned_df["channel"].nunique() == 6

    funnel = compute_funnel_summary(cleaned.cleaned_df, mapping, validation.granularity)
    assert funnel.valid
    assert funnel.overall_conversion_rate is not None
    assert funnel.cost_available and funnel.revenue_available

    channels = analyze_channels(cleaned.cleaned_df, validation.granularity)
    assert channels.available
    assert any(item["channel"] == "Social Media" for item in channels.lead_waste_channels)

    for freq in ("Daily", "Weekly", "Monthly"):
        tr = compute_trends(cleaned.cleaned_df, frequency=freq)
        assert not tr.empty
        assert "Lead-to-Customer (%)" in tr.columns

    recs = generate_recommendations(funnel, channels, compute_trends(cleaned.cleaned_df, "Monthly"))
    assert len(recs) >= 3

    # Verify PDF, TXT, and CSV export generation
    filter_summary = {"Date Range": "2025-01-01 to 2025-12-31", "Channels": "All (6)"}
    csv_bytes = generate_cleaned_csv_bytes(cleaned.cleaned_df)
    assert b"Organic Search" in csv_bytes

    txt = generate_summary_text(funnel, channels, recs, cleaned, filter_summary, meta["filename"])
    assert "Social Media" in txt

    pdf_bytes = generate_pdf_report(funnel, channels, recs, cleaned, filter_summary, meta["filename"])
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 5000


def test_load_valid_xlsx_and_custom_column_names(tmp_path: Path):
    df = pd.DataFrame({
        "Event Date": ["2025-03-01", "2025-03-02", "2025-03-03"],
        "UTM Source": ["Organic Search", "Paid Search", "Email"],
        "Ad Campaign": ["Spring Blog", "Q1 Brand", "Newsletter"],
        "Unique Visitors": [500, 400, 200],
        "Form Submissions": [25, 20, 15],
        "Qualified Lead Count": [12, 8, 10],
        "Closed Won": [3, 2, 4],
        "Ad Spend": [150, 900, 80],
        "ARR": [9000, 6000, 12000],
    })
    xlsx_path = tmp_path / "custom_funnel.xlsx"
    df.to_excel(xlsx_path, index=False, engine="openpyxl")

    loaded, meta = load_dataset(xlsx_path)
    assert meta["format"] == "XLSX"
    assert len(loaded) == 3

    mapping = suggest_column_mapping(list(loaded.columns))
    assert mapping["date"] == "Event Date"
    assert mapping["channel"] == "UTM Source"
    assert mapping["campaign"] == "Ad Campaign"
    assert mapping["visitors"] == "Unique Visitors"
    assert mapping["leads"] == "Form Submissions"
    assert mapping["mqls"] == "Qualified Lead Count"
    assert mapping["customers"] == "Closed Won"
    assert mapping["marketing_cost"] == "Ad Spend"
    assert mapping["revenue"] == "ARR"

    validation = validate_dataset(loaded, mapping)
    assert validation.is_valid


def test_empty_header_only_and_invalid_files_raise_clean_errors():
    with pytest.raises(DataLoadError):
        load_dataset(b"", filename="empty.csv")

    with pytest.raises(DataLoadError):
        load_dataset(b"date,channel,visitors,leads\n", filename="header_only.csv")

    with pytest.raises(DataLoadError):
        load_dataset(b"not a valid file", filename="notes.pdf")

    with pytest.raises(DataLoadError):
        load_dataset(b"corrupted binary bytes", filename="broken.xlsx")

    with pytest.raises(DataLoadError):
        load_dataset(b"corrupted binary bytes", filename="broken.xls")


def test_filter_consistency_reflected_in_exports():
    raw, meta = load_sample_dataset()
    mapping = suggest_column_mapping(list(raw.columns))
    cleaned = clean_dataset(raw, mapping)

    # Filter down to a single channel + Q1
    sub = cleaned.cleaned_df[
        (cleaned.cleaned_df["channel"] == "Referral")
        & (cleaned.cleaned_df["date"] >= "2025-01-01")
        & (cleaned.cleaned_df["date"] <= "2025-03-31")
    ].copy()

    funnel_full = compute_funnel_summary(cleaned.cleaned_df, mapping)
    funnel_sub = compute_funnel_summary(sub, mapping)

    assert funnel_sub.total_visitors < funnel_full.total_visitors
    assert funnel_sub.total_customers == sub["customers"].sum()

    csv_out = pd.read_csv(io.BytesIO(generate_cleaned_csv_bytes(sub)))
    assert set(csv_out["channel"].unique()) == {"Referral"}
    assert len(csv_out) == len(sub)


def test_filter_to_empty_subset_and_pdf_generation_safe():
    raw, meta = load_sample_dataset()
    mapping = suggest_column_mapping(list(raw.columns))
    cleaned = clean_dataset(raw, mapping)

    empty_sub = cleaned.cleaned_df[cleaned.cleaned_df["channel"] == "Nonexistent Channel"].copy()
    funnel = compute_funnel_summary(empty_sub, mapping)
    assert not funnel.valid
    ch = analyze_channels(empty_sub)
    assert not ch.available
    tr = compute_trends(empty_sub, "Monthly")
    assert tr.empty
    recs = generate_recommendations(funnel, ch, tr)
    assert len(recs) == 1
    assert recs[0].category == "Data Readiness"

    pdf_bytes = generate_pdf_report(funnel, ch, recs, cleaned, {"Channels": "None"}, meta["filename"])
    assert pdf_bytes.startswith(b"%PDF-")


def test_record_level_binary_flags_with_duplicate_ids():
    raw = pd.DataFrame({
        "visitor_id": ["V1", "V1", "V2", "V3", "V4"],
        "channel": ["Organic", "Organic", "Paid Search", "Paid Search", "Email"],
        "visitors": [1, 1, 1, 1, 1],
        "leads": [1, 1, 1, 0, 1],
        "customers": [1, 0, 0, 0, 1],
    })
    mapping = suggest_column_mapping(list(raw.columns))
    validation = validate_dataset(raw, mapping)
    assert validation.granularity == "record_level"
    cleaned = clean_dataset(raw, mapping)
    funnel = compute_funnel_summary(cleaned.cleaned_df, mapping, validation.granularity)
    counts = dict(zip(funnel.stage_table["stage_key"], funnel.stage_table["Count"]))
    assert counts["visitors"] == 4.0
    assert counts["leads"] == 3.0
    assert counts["customers"] == 2.0
