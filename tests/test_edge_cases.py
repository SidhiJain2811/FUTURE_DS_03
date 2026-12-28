"""Reliability and edge-case tests covering new features and tricky real-world datasets."""

import io
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

from modules.channel_analysis import analyze_campaigns, analyze_channels
from modules.column_mapping import suggest_column_mapping
from modules.data_cleaning import CleaningOptions, clean_dataset
from modules.data_loader import list_excel_sheets, load_dataset, load_sample_dataset
from modules.data_validation import validate_dataset
from modules.funnel_analysis import compute_funnel_summary
from modules.recommendation_engine import generate_recommendations
from modules.report_generator import generate_excel_report
from modules.trend_analysis import compute_trends, compute_trends_by_channel


def test_campaign_drilldown_identifies_high_cac_non_brand_campaign():
    raw, _ = load_sample_dataset()
    mapping = suggest_column_mapping(list(raw.columns))
    cln = clean_dataset(raw, mapping)
    camp = analyze_campaigns(cln.cleaned_df, "aggregate")

    assert not camp.empty
    assert {"Channel", "Campaign", "leads", "customers", "CAC", "ROI (%)"}.issubset(camp.columns)
    paid = camp[camp["Channel"] == "Paid Search"].set_index("Campaign")
    assert "Non-Brand Solutions" in paid.index
    assert "Brand Search" in paid.index
    # Non-Brand Paid Search should have higher CAC than Brand Search
    assert paid.loc["Non-Brand Solutions", "CAC"] > paid.loc["Brand Search", "CAC"]


def test_excel_export_contains_all_styled_sheets_and_respects_filters():
    raw, meta = load_sample_dataset()
    mapping = suggest_column_mapping(list(raw.columns))
    cln = clean_dataset(raw, mapping)
    sub = cln.cleaned_df[cln.cleaned_df["channel"].isin(["Email Marketing", "Referral"])].copy()

    fun = compute_funnel_summary(sub, mapping, "aggregate")
    ch = analyze_channels(sub, "aggregate")
    camp = analyze_campaigns(sub, "aggregate")
    recs = generate_recommendations(fun, ch, compute_trends(sub, "Monthly"))

    xlsx_bytes = generate_excel_report(
        filtered_df=sub,
        funnel=fun,
        channel_result=ch,
        campaign_df=camp,
        recommendations=recs,
        cleaning_result=cln,
        filter_summary={"Channels": "Email Marketing, Referral"},
        dataset_name=meta["filename"],
    )

    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    expected_sheets = {
        "Executive Summary",
        "Funnel Breakdown",
        "Channel Performance",
        "Campaign Performance",
        "Recommendations",
        "Data Quality Log",
        "Filtered Data",
    }
    assert expected_sheets.issubset(set(wb.sheetnames))

    # Filtered Data sheet matches active filtered row count (+ header row)
    ws_data = wb["Filtered Data"]
    assert ws_data.max_row == len(sub) + 1


def test_multi_sheet_excel_listing_and_content_hash_differentiation(tmp_path: Path):
    sheet_a = pd.DataFrame({"date": ["2025-01-01"], "channel": ["Email"], "visitors": [100], "leads": [10]})
    sheet_b = pd.DataFrame({"date": ["2025-02-01"], "channel": ["Referral"], "visitors": [200], "leads": [30]})
    path = tmp_path / "multi_sheet.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        sheet_a.to_excel(writer, sheet_name="Jan_Data", index=False)
        sheet_b.to_excel(writer, sheet_name="Feb_Data", index=False)

    sheets = list_excel_sheets(path, path.name)
    assert sheets == ["Jan_Data", "Feb_Data"]

    df_b, meta_b = load_dataset(path, sheet_name="Feb_Data")
    assert meta_b["sheet_name"] == "Feb_Data"
    assert df_b["channel"].iloc[0] == "Referral"

    # Two distinct CSVs with identical byte lengths must produce different content hashes
    csv_1 = b"date,channel,visitors,leads\n2025-01-01,Email,100,10\n"
    csv_2 = b"date,channel,visitors,leads\n2025-01-01,Email,200,10\n"
    assert len(csv_1) == len(csv_2)
    _, m1 = load_dataset(csv_1, filename="same.csv")
    _, m2 = load_dataset(csv_2, filename="same.csv")
    assert m1["file_hash"] != m2["file_hash"]


def test_single_row_and_all_nan_financials_never_crash():
    raw = pd.DataFrame({
        "date": ["2025-05-10"],
        "channel": ["Café Promo"],
        "campaign": ["Spring Launch"],
        "visitors": [50],
        "leads": [5],
        "customers": [1],
        "marketing_cost": [None],
        "revenue": [None],
    })
    mapping = suggest_column_mapping(list(raw.columns))
    val = validate_dataset(raw, mapping)
    assert val.is_valid
    cln = clean_dataset(raw, mapping)
    fun = compute_funnel_summary(cln.cleaned_df, mapping, val.granularity)
    assert fun.valid
    assert fun.cost_available is False
    assert fun.revenue_available is False
    ch = analyze_channels(cln.cleaned_df, val.granularity)
    assert ch.available
    assert ch.table["CAC"].isna().all()
    tr = compute_trends_by_channel(cln.cleaned_df, frequency="Monthly", metric="leads")
    assert len(tr) == 1


def test_cleaning_options_toggle_negative_retention():
    raw = pd.DataFrame({
        "date": ["2025-01-01", "2025-01-02"],
        "channel": ["Paid Search", "Paid Search"],
        "leads": [10, 5],
        "customers": [2, 1],
        "revenue": [1000.0, -200.0],  # refund example
    })
    mapping = suggest_column_mapping(list(raw.columns))

    res_null = clean_dataset(raw, mapping, CleaningOptions(null_negative_values=True))
    assert res_null.negative_cells_nulled == 1
    assert res_null.cleaned_df["revenue"].isna().sum() == 1

    res_keep = clean_dataset(raw, mapping, CleaningOptions(null_negative_values=False))
    assert res_keep.negative_cells_nulled == 0
    assert res_keep.cleaned_df["revenue"].sum() == pytest.approx(800.0)


def test_channel_split_trends_consistency():
    raw, _ = load_sample_dataset()
    mapping = suggest_column_mapping(list(raw.columns))
    cln = clean_dataset(raw, mapping)
    total_tr = compute_trends(cln.cleaned_df, "Monthly")
    split_tr = compute_trends_by_channel(cln.cleaned_df, "Monthly", metric="customers")

    assert not split_tr.empty
    assert split_tr["customers"].sum() == pytest.approx(total_tr["customers"].sum())
