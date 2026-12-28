"""Reusable, auditable data cleaning pipeline for marketing funnel datasets."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from modules.column_mapping import NUMERIC_FIELDS, build_mapped_dataframe


# Common channel aliases mapped to consistent display labels.
# Keeps unknown custom channels title-cased instead of forcing them into wrong buckets.
CHANNEL_CANONICAL_MAP: dict[str, str] = {
    "organic": "Organic Search",
    "organic search": "Organic Search",
    "seo": "Organic Search",
    "paid search": "Paid Search",
    "sem": "Paid Search",
    "ppc": "Paid Search",
    "google ads": "Paid Search",
    "search ads": "Paid Search",
    "paid_search": "Paid Search",
    "social": "Social Media",
    "social media": "Social Media",
    "paid social": "Paid Social",
    "facebook": "Social Media",
    "instagram": "Social Media",
    "linkedin": "Social Media",
    "email": "Email Marketing",
    "email marketing": "Email Marketing",
    "newsletter": "Email Marketing",
    "referral": "Referral",
    "referrals": "Referral",
    "partner": "Referral",
    "affiliate": "Referral",
    "direct": "Direct Traffic",
    "direct traffic": "Direct Traffic",
    "none": "Direct Traffic",
    "display": "Display Ads",
    "display ads": "Display Ads",
}


@dataclass
class CleaningOptions:
    remove_duplicates: bool = True
    drop_empty_rows: bool = True
    normalize_categories: bool = True
    null_negative_values: bool = True
    fill_missing_campaign: bool = True
    fill_missing_channel: bool = True


@dataclass
class CleaningResult:
    cleaned_df: pd.DataFrame
    original_row_count: int
    processed_row_count: int
    duplicates_removed: int
    empty_rows_removed: int
    invalid_numeric_cells: int
    negative_cells_nulled: int
    invalid_dates_nulled: int
    missing_values_before: int
    missing_values_after: int
    outlier_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    operations_log: list[dict[str, str]] = field(default_factory=list)
    invalid_records_flagged: int = 0


def normalize_channel_value(value: object) -> object:
    """Normalize whitespace, casing, and common shorthand aliases for channel names."""
    if pd.isna(value):
        return np.nan
    text = re.sub(r"\s+", " ", str(value).strip())
    if not text:
        return np.nan
    lookup = text.lower().replace("_", " ").replace("-", " ")
    lookup = re.sub(r"\s+", " ", lookup).strip()
    if lookup in CHANNEL_CANONICAL_MAP:
        return CHANNEL_CANONICAL_MAP[lookup]
    return text.title()


def normalize_text_label(value: object) -> object:
    """Trim repeated whitespace while preserving intentional campaign acronyms/casing."""
    if pd.isna(value):
        return np.nan
    text = re.sub(r"\s+", " ", str(value).strip())
    return text if text else np.nan


def parse_numeric_series(series: pd.Series) -> tuple[pd.Series, int]:
    """Convert messy numeric strings ($, commas, %) to float without inventing zeros."""
    raw_str = series.astype(str).str.strip()
    missing_tokens = {"", "na", "n/a", "null", "none", "nan", "-", "--"}
    is_actually_missing = series.isna() | raw_str.str.lower().isin(missing_tokens)

    cleaned = (
        raw_str
        .str.replace(r"[$,€£₹,]", "", regex=True)
        .str.replace(r"%$", "", regex=True)
    )
    cleaned = cleaned.where(~is_actually_missing, np.nan)
    parsed = pd.to_numeric(cleaned, errors="coerce")
    invalid_count = int((~is_actually_missing & parsed.isna()).sum())
    return parsed.astype(float), invalid_count


def detect_iqr_outliers(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Flag numeric outliers using the standard 1.5 * IQR rule.

    Outliers are reported for review — never silently deleted, because big campaign
    days or enterprise deals are often genuine business events.
    """
    target_cols = columns if columns is not None else [c for c in NUMERIC_FIELDS if c in df.columns]
    rows: list[dict] = []

    for col in target_cols:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(series) < 8:
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        if iqr <= 0:
            continue
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_mask = (series < lower) | (series > upper)
        count = int(outlier_mask.sum())
        if count > 0:
            rows.append(
                {
                    "Field": col,
                    "Outlier Count": count,
                    "Share (%)": round(count / len(series) * 100.0, 2),
                    "Q1": round(q1, 2),
                    "Q3": round(q3, 2),
                    "Lower Fence": round(max(0.0, lower), 2),
                    "Upper Fence": round(upper, 2),
                    "Max Value": round(float(series.max()), 2),
                }
            )

    return pd.DataFrame(rows)


def clean_dataset(
    raw_df: pd.DataFrame,
    mapping: dict[str, str | None],
    options: CleaningOptions | None = None,
) -> CleaningResult:
    """Create a cleaned, standardized copy of raw_df according to mapping and options.

    Principles:
    - Never mutates raw_df.
    - Never fabricates missing numeric values (e.g., leaves missing cost/revenue as NaN).
    - Records every transformation in `operations_log`.
    """
    opts = options or CleaningOptions()
    log: list[dict[str, str]] = []

    original_count = int(len(raw_df))
    work = build_mapped_dataframe(raw_df, mapping)

    if work.empty:
        return CleaningResult(
            cleaned_df=work,
            original_row_count=original_count,
            processed_row_count=0,
            duplicates_removed=0,
            empty_rows_removed=0,
            invalid_numeric_cells=0,
            negative_cells_nulled=0,
            invalid_dates_nulled=0,
            missing_values_before=0,
            missing_values_after=0,
            operations_log=[{"Step": "Projection", "Detail": "No columns mapped for cleaning.", "Impact": "0 rows"}],
        )

    missing_before = int(work.isna().sum().sum())

    # 1. Remove completely blank rows
    empty_rows_removed = 0
    if opts.drop_empty_rows:
        # Check mapped columns only, treating whitespace-only strings as empty
        empty_mask = pd.Series(True, index=work.index)
        for col in work.columns:
            s = work[col]
            col_empty = s.isna() | (s.astype(str).str.strip() == "")
            empty_mask &= col_empty
        empty_rows_removed = int(empty_mask.sum())
        if empty_rows_removed > 0:
            work = work.loc[~empty_mask].copy()
            log.append(
                {
                    "Step": "Drop Empty Rows",
                    "Detail": "Removed rows where all mapped columns were blank.",
                    "Impact": f"{empty_rows_removed} row(s) removed",
                }
            )

    # 2. Remove exact duplicate rows on mapped fields (before or after trimming?)
    # First strip categorical whitespace so ' Paid Search ' and 'Paid Search' are caught accurately
    if opts.normalize_categories:
        channel_changed = 0
        if "channel" in work.columns:
            before_vals = work["channel"].astype("string")
            work["channel"] = work["channel"].map(normalize_channel_value)
            after_vals = work["channel"].astype("string")
            channel_changed = int(((before_vals != after_vals) & before_vals.notna()).sum())
            if channel_changed > 0:
                log.append(
                    {
                        "Step": "Normalize Channels",
                        "Detail": "Trimmed whitespace, standardized casing, and mapped common shorthand aliases.",
                        "Impact": f"{channel_changed} cell(s) standardized",
                    }
                )
        for text_col in ("campaign", "stage_label"):
            if text_col in work.columns:
                before_vals = work[text_col].astype("string")
                work[text_col] = work[text_col].map(normalize_text_label)
                after_vals = work[text_col].astype("string")
                changed = int(((before_vals != after_vals) & before_vals.notna()).sum())
                if changed > 0:
                    log.append(
                        {
                            "Step": f"Trim {text_col.replace('_', ' ').title()}",
                            "Detail": "Removed leading/trailing and duplicate internal spaces.",
                            "Impact": f"{changed} cell(s) cleaned",
                        }
                    )

    # Clean ID columns (strip whitespace, preserve exact casing)
    for id_col in ("visitor_id", "lead_id"):
        if id_col in work.columns:
            work[id_col] = work[id_col].map(normalize_text_label)

    # 3. Parse dates cleanly
    invalid_dates_nulled = 0
    if "date" in work.columns:
        non_null_date = work["date"].notna() & (work["date"].astype(str).str.strip() != "")
        parsed_dates = pd.to_datetime(work["date"], errors="coerce", format="mixed")
        invalid_dates_nulled = int((non_null_date & parsed_dates.isna()).sum())
        work["date"] = parsed_dates
        log.append(
            {
                "Step": "Parse Dates",
                "Detail": "Converted date column to standardized datetime64 format.",
                "Impact": (
                    f"{invalid_dates_nulled} invalid date(s) set to NaT"
                    if invalid_dates_nulled
                    else "All non-empty dates valid"
                ),
            }
        )

    # 4. Parse numeric columns and flag/null invalid entries without fabricating replacements
    invalid_numeric_cells = 0
    negative_cells_nulled = 0
    flagged_invalid_rows = pd.Series(False, index=work.index)

    for col in NUMERIC_FIELDS:
        if col not in work.columns:
            continue
        parsed, bad_count = parse_numeric_series(work[col])
        if bad_count > 0:
            raw_non_null = work[col].notna() & (work[col].astype(str).str.strip() != "")
            flagged_invalid_rows |= raw_non_null & parsed.isna()
            invalid_numeric_cells += bad_count
            log.append(
                {
                    "Step": f"Parse Numeric ({col})",
                    "Detail": "Stripped currency symbols/commas and coerced invalid text entries to NaN.",
                    "Impact": f"{bad_count} invalid cell(s) set to NaN",
                }
            )

        neg_mask = parsed < 0
        neg_count = int(neg_mask.sum())
        if neg_count > 0:
            flagged_invalid_rows |= neg_mask
            if opts.null_negative_values:
                parsed = parsed.mask(neg_mask, np.nan)
                negative_cells_nulled += neg_count
                log.append(
                    {
                        "Step": f"Exclude Negatives ({col})",
                        "Detail": "Replaced invalid negative numbers with NaN instead of altering valid totals.",
                        "Impact": f"{neg_count} negative cell(s) nulled",
                    }
                )
            else:
                log.append(
                    {
                        "Step": f"Flag Negatives ({col})",
                        "Detail": "Retained negative values as requested; inspect carefully.",
                        "Impact": f"{neg_count} negative cell(s) kept",
                    }
                )
        work[col] = parsed

    # 5. Remove exact duplicate rows (checked after parsing/standardization)
    duplicates_removed = 0
    if opts.remove_duplicates:
        dup_mask = work.duplicated()
        duplicates_removed = int(dup_mask.sum())
        if duplicates_removed > 0:
            work = work.loc[~dup_mask].copy()
            flagged_invalid_rows = flagged_invalid_rows.loc[work.index]
            log.append(
                {
                    "Step": "Remove Duplicates",
                    "Detail": "Dropped exact duplicate records across mapped columns.",
                    "Impact": f"{duplicates_removed} duplicate row(s) removed",
                }
            )

    # 6. Label missing categorical dimensions explicitly (never invent numeric metrics)
    if opts.fill_missing_channel and "channel" in work.columns:
        miss_ch = int(work["channel"].isna().sum())
        if miss_ch > 0:
            work["channel"] = work["channel"].fillna("Unknown Channel")
            log.append(
                {
                    "Step": "Label Missing Channel",
                    "Detail": "Labeled blank channel values as 'Unknown Channel' so rows remain traceable.",
                    "Impact": f"{miss_ch} cell(s) labeled",
                }
            )

    if opts.fill_missing_campaign and "campaign" in work.columns:
        miss_cp = int(work["campaign"].isna().sum())
        if miss_cp > 0:
            work["campaign"] = work["campaign"].fillna("Unspecified")
            log.append(
                {
                    "Step": "Label Missing Campaign",
                    "Detail": "Labeled blank campaign values as 'Unspecified' (no data invented).",
                    "Impact": f"{miss_cp} cell(s) labeled",
                }
            )

    # 7. Outlier detection (report-only; never dropped)
    outlier_summary = detect_iqr_outliers(work)
    if not outlier_summary.empty:
        total_flagged = int(outlier_summary["Outlier Count"].sum())
        log.append(
            {
                "Step": "Outlier Review (IQR)",
                "Detail": "Flagged extreme observations using 1.5x IQR for manual review; all retained.",
                "Impact": f"{total_flagged} value(s) across {len(outlier_summary)} field(s)",
            }
        )

    work = work.reset_index(drop=True)
    missing_after = int(work.isna().sum().sum())

    if not log:
        log.append(
            {
                "Step": "No Changes Needed",
                "Detail": "Dataset passed cleaning checks with no modifications required.",
                "Impact": "0 changes",
            }
        )

    invalid_flagged = int(flagged_invalid_rows.sum())
    return CleaningResult(
        cleaned_df=work,
        original_row_count=original_count,
        processed_row_count=int(len(work)),
        duplicates_removed=duplicates_removed,
        empty_rows_removed=empty_rows_removed,
        invalid_numeric_cells=invalid_numeric_cells,
        negative_cells_nulled=negative_cells_nulled,
        invalid_dates_nulled=invalid_dates_nulled,
        missing_values_before=missing_before,
        missing_values_after=missing_after,
        outlier_summary=outlier_summary,
        operations_log=log,
        invalid_records_flagged=invalid_flagged,
    )
