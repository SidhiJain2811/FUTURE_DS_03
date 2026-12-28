"""Non-destructive data quality and marketing funnel validation checks."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from modules.column_mapping import (
    FIELD_BY_KEY,
    FUNNEL_STAGE_ORDER,
    NUMERIC_FIELDS,
    detect_data_granularity,
    detect_population_notes,
    find_duplicate_assignments,
    get_available_stages,
    get_stage_display_name,
)
from modules.data_cleaning import CHANNEL_CANONICAL_MAP


@dataclass
class ValidationIssue:
    severity: str  # "error", "warning", "info"
    category: str
    message: str
    affected_count: int = 0
    column: str | None = None


@dataclass
class ValidationReport:
    is_valid: bool
    granularity: str
    granularity_note: str
    row_count: int
    column_count: int
    issues: list[ValidationIssue] = field(default_factory=list)
    missing_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    duplicate_row_count: int = 0
    duplicate_id_counts: dict[str, int] = field(default_factory=dict)
    invalid_numeric_counts: dict[str, int] = field(default_factory=dict)
    negative_value_counts: dict[str, int] = field(default_factory=dict)
    invalid_date_count: int = 0
    inconsistent_channels: list[str] = field(default_factory=list)
    funnel_violation_details: list[dict] = field(default_factory=list)
    population_notes: list[str] = field(default_factory=list)
    completely_empty_rows: int = 0

    @property
    def error_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "warning")

    @property
    def info_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "info")


def _parse_numeric_probe(series: pd.Series) -> tuple[pd.Series, int]:
    """Attempt numeric parsing after stripping currency symbols, commas, and spaces.

    Returns (numeric_series, count_of_values_that_failed_parsing).
    """
    non_null = series.notna() & (series.astype(str).str.strip() != "")
    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace(r"[$,€£₹,]", "", regex=True)
        .str.replace(r"%$", "", regex=True)
    )
    cleaned = cleaned.where(non_null, np.nan)
    # Handle plain missing tokens
    missing_tokens = {"na", "n/a", "null", "none", "nan", "-", "--", ""}
    is_token_missing = cleaned.astype(str).str.strip().str.lower().isin(missing_tokens)
    cleaned = cleaned.where(~is_token_missing, np.nan)
    non_null = non_null & ~is_token_missing

    parsed = pd.to_numeric(cleaned, errors="coerce")
    invalid_count = int((non_null & parsed.isna()).sum())
    return parsed, invalid_count


def _canonical_channel_key(value: str) -> str:
    text = re.sub(r"\s+", " ", value.strip().lower().replace("_", " ").replace("-", " "))
    text = re.sub(r"[^a-z0-9 ]+", "", text).strip()
    if text in CHANNEL_CANONICAL_MAP:
        return CHANNEL_CANONICAL_MAP[text].lower()
    return text


def validate_dataset(raw_df: pd.DataFrame, mapping: dict[str, str | None]) -> ValidationReport:
    """Inspect a raw dataset against the user's column mapping without modifying raw_df."""
    issues: list[ValidationIssue] = []

    if raw_df is None or raw_df.empty:
        issues.append(
            ValidationIssue(
                severity="error",
                category="Dataset",
                message="The dataset contains no rows to analyze.",
                affected_count=0,
            )
        )
        return ValidationReport(
            is_valid=False,
            granularity="insufficient",
            granularity_note="No rows available.",
            row_count=0,
            column_count=0 if raw_df is None else len(raw_df.columns),
            issues=issues,
        )

    # Check duplicate mapping assignments
    dup_assignments = find_duplicate_assignments(mapping)
    for src_col, fields in dup_assignments:
        field_names = ", ".join(FIELD_BY_KEY[f].label for f in fields if f in FIELD_BY_KEY)
        issues.append(
            ValidationIssue(
                severity="error",
                category="Column Mapping",
                message=(
                    f"Source column '{src_col}' is mapped to multiple fields ({field_names}). "
                    "Assign each source column to at most one field."
                ),
                column=src_col,
            )
        )

    # Check mapped columns actually exist
    for key, src_col in mapping.items():
        if src_col and src_col not in raw_df.columns:
            issues.append(
                ValidationIssue(
                    severity="error",
                    category="Column Mapping",
                    message=f"Mapped column '{src_col}' for '{FIELD_BY_KEY[key].label}' does not exist in the dataset.",
                    column=src_col,
                )
            )

    granularity, granularity_note = detect_data_granularity(raw_df, mapping)
    available_stages = get_available_stages(mapping)
    has_stage_label = bool(mapping.get("stage_label") and mapping["stage_label"] in raw_df.columns)

    if len(available_stages) < 2 and not has_stage_label:
        issues.append(
            ValidationIssue(
                severity="error",
                category="Mandatory Columns",
                message=(
                    "At least two funnel stage columns (for example, Visitors and Leads, "
                    "or Leads and Customers) or one record-level Stage column are required "
                    "to compute funnel conversions."
                ),
            )
        )

    # Missing mandatory analytical dimensions (warnings, not hard blockers)
    if not mapping.get("date"):
        issues.append(
            ValidationIssue(
                severity="warning",
                category="Optional Dimension",
                message="No Date column is mapped. Date filters and Trend Analysis will be disabled.",
            )
        )
    if not mapping.get("channel"):
        issues.append(
            ValidationIssue(
                severity="warning",
                category="Optional Dimension",
                message="No Marketing Channel column is mapped. Channel Analysis will be limited.",
            )
        )

    # Empty rows
    completely_empty = int(raw_df.isna().all(axis=1).sum())
    if completely_empty > 0:
        issues.append(
            ValidationIssue(
                severity="warning",
                category="Missing Values",
                message=f"Found {completely_empty} completely empty row(s).",
                affected_count=completely_empty,
            )
        )

    # Missing values table (across all source columns)
    missing_rows = []
    for col in raw_df.columns:
        s = raw_df[col]
        blank_str = s.astype(str).str.strip().eq("") & s.notna() if s.dtype == object or str(s.dtype) == "string" else pd.Series(False, index=s.index)
        null_count = int((s.isna() | blank_str).sum())
        pct = (null_count / len(raw_df) * 100.0) if len(raw_df) else 0.0
        mapped_to = next((FIELD_BY_KEY[k].label for k, v in mapping.items() if v == col), "Unmapped")
        missing_rows.append(
            {
                "Column": col,
                "Mapped Field": mapped_to,
                "Data Type": str(s.dtype),
                "Missing Count": null_count,
                "Missing %": round(pct, 2),
            }
        )
    missing_summary = pd.DataFrame(missing_rows).sort_values(
        by=["Missing Count", "Column"], ascending=[False, True]
    ).reset_index(drop=True)

    mapped_missing = missing_summary[
        (missing_summary["Mapped Field"] != "Unmapped") & (missing_summary["Missing Count"] > 0)
    ]
    for _, row in mapped_missing.iterrows():
        issues.append(
            ValidationIssue(
                severity="warning",
                category="Missing Values",
                message=(
                    f"Column '{row['Column']}' ({row['Mapped Field']}) has "
                    f"{int(row['Missing Count'])} missing value(s) ({row['Missing %']:.1f}%)."
                ),
                affected_count=int(row["Missing Count"]),
                column=str(row["Column"]),
            )
        )

    # Exact duplicate rows
    dup_count = int(raw_df.duplicated().sum())
    if dup_count > 0:
        issues.append(
            ValidationIssue(
                severity="warning",
                category="Duplicates",
                message=(
                    f"Detected {dup_count} exact duplicate row(s). "
                    "Duplicates can inflate aggregate funnel counts if left unaddressed."
                ),
                affected_count=dup_count,
            )
        )

    # Duplicate IDs (helpful info for record-level data)
    duplicate_id_counts: dict[str, int] = {}
    for id_key in ("visitor_id", "lead_id"):
        src_col = mapping.get(id_key)
        if src_col and src_col in raw_df.columns:
            non_null_ids = raw_df[src_col].dropna()
            dup_ids = int(non_null_ids.duplicated().sum())
            if dup_ids > 0:
                duplicate_id_counts[id_key] = dup_ids
                issues.append(
                    ValidationIssue(
                        severity="info",
                        category="Duplicate IDs",
                        message=(
                            f"Column '{src_col}' has {dup_ids} repeated ID value(s). "
                            "In record-level mode, conversions deduplicate by unique ID."
                        ),
                        affected_count=dup_ids,
                        column=src_col,
                    )
                )

    # Date validation
    invalid_date_count = 0
    date_col = mapping.get("date")
    if date_col and date_col in raw_df.columns:
        non_null_date = raw_df[date_col].notna() & (raw_df[date_col].astype(str).str.strip() != "")
        parsed_dates = pd.to_datetime(raw_df[date_col], errors="coerce", format="mixed")
        invalid_date_count = int((non_null_date & parsed_dates.isna()).sum())
        if invalid_date_count > 0:
            issues.append(
                ValidationIssue(
                    severity="warning",
                    category="Date Format",
                    message=(
                        f"{invalid_date_count} value(s) in '{date_col}' could not be parsed as valid dates."
                    ),
                    affected_count=invalid_date_count,
                    column=date_col,
                )
            )
        elif non_null_date.any():
            valid_dates = parsed_dates.dropna()
            future_count = int((valid_dates > pd.Timestamp.today().normalize() + pd.Timedelta(days=365)).sum())
            if future_count > 0:
                issues.append(
                    ValidationIssue(
                        severity="info",
                        category="Date Range",
                        message=f"{future_count} row(s) contain dates more than 1 year in the future.",
                        affected_count=future_count,
                        column=date_col,
                    )
                )

    # Numeric fields validation (non-numeric strings & negative values)
    parsed_numerics: dict[str, pd.Series] = {}
    invalid_numeric_counts: dict[str, int] = {}
    negative_value_counts: dict[str, int] = {}

    for field_key in NUMERIC_FIELDS:
        src_col = mapping.get(field_key)
        if not src_col or src_col not in raw_df.columns:
            continue
        parsed, bad_count = _parse_numeric_probe(raw_df[src_col])
        parsed_numerics[field_key] = parsed
        if bad_count > 0:
            invalid_numeric_counts[field_key] = bad_count
            issues.append(
                ValidationIssue(
                    severity="warning",
                    category="Data Types",
                    message=(
                        f"Column '{src_col}' ({FIELD_BY_KEY[field_key].label}) has "
                        f"{bad_count} non-numeric value(s) that cannot be converted cleanly."
                    ),
                    affected_count=bad_count,
                    column=src_col,
                )
            )

        neg_count = int((parsed < 0).sum())
        if neg_count > 0:
            negative_value_counts[field_key] = neg_count
            note = " (unless refunds/credits are represented as negative values)" if field_key == "revenue" else ""
            issues.append(
                ValidationIssue(
                    severity="warning",
                    category="Negative Values",
                    message=(
                        f"Column '{src_col}' ({FIELD_BY_KEY[field_key].label}) contains "
                        f"{neg_count} negative value(s){note}."
                    ),
                    affected_count=neg_count,
                    column=src_col,
                )
            )

    # Inconsistent channel casing/whitespace/variants
    inconsistent_channels: list[str] = []
    channel_col = mapping.get("channel")
    if channel_col and channel_col in raw_df.columns:
        raw_vals = raw_df[channel_col].dropna().astype(str).unique().tolist()
        groups: dict[str, set[str]] = {}
        for val in raw_vals:
            key = _canonical_channel_key(val)
            if not key:
                continue
            groups.setdefault(key, set()).add(val)
        for variants in groups.values():
            if len(variants) > 1:
                sorted_vars = sorted(variants)
                inconsistent_channels.append(" / ".join(repr(v) for v in sorted_vars))
        if inconsistent_channels:
            issues.append(
                ValidationIssue(
                    severity="warning",
                    category="Categorical Consistency",
                    message=(
                        f"Found {len(inconsistent_channels)} channel naming inconsistenc"
                        f"{'y' if len(inconsistent_channels) == 1 else 'ies'} "
                        "(differences in casing, spacing, or punctuation): "
                        + "; ".join(inconsistent_channels[:5])
                        + ("..." if len(inconsistent_channels) > 5 else "")
                    ),
                    affected_count=len(inconsistent_channels),
                    column=channel_col,
                )
            )

    # Funnel relationship check: downstream stage should normally not exceed upstream stage
    funnel_violation_details: list[dict] = []
    ordered_present = [s for s in FUNNEL_STAGE_ORDER if s in parsed_numerics]
    if granularity == "aggregate" and len(ordered_present) >= 2:
        for i in range(len(ordered_present) - 1):
            prev_k = ordered_present[i]
            curr_k = ordered_present[i + 1]
            prev_s = parsed_numerics[prev_k]
            curr_s = parsed_numerics[curr_k]
            both_valid = prev_s.notna() & curr_s.notna() & (prev_s >= 0) & (curr_s >= 0)
            row_violations = int((both_valid & (curr_s > prev_s)).sum())
            prev_sum = float(prev_s[prev_s >= 0].sum()) if (prev_s >= 0).any() else 0.0
            curr_sum = float(curr_s[curr_s >= 0].sum()) if (curr_s >= 0).any() else 0.0
            agg_violation = curr_sum > prev_sum and prev_sum > 0

            if row_violations > 0 or agg_violation:
                prev_label = get_stage_display_name(prev_k, mapping)
                curr_label = get_stage_display_name(curr_k, mapping)
                funnel_violation_details.append(
                    {
                        "upstream_stage": prev_label,
                        "downstream_stage": curr_label,
                        "row_violations": row_violations,
                        "aggregate_violation": agg_violation,
                        "upstream_total": prev_sum,
                        "downstream_total": curr_sum,
                    }
                )
                msg = (
                    f"Funnel hierarchy anomaly: '{curr_label}' exceeds '{prev_label}' "
                    f"in {row_violations} row(s)"
                )
                if agg_violation:
                    msg += f" and in total ({curr_sum:,.0f} > {prev_sum:,.0f})"
                msg += (
                    ". In real marketing data this often reflects attribution lag across dates "
                    "or inconsistent tracking tags — review before interpreting step conversion > 100%."
                )
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        category="Funnel Relationship",
                        message=msg,
                        affected_count=row_violations,
                    )
                )

    # Population / assumption notes
    population_notes = detect_population_notes(mapping)
    for note in population_notes:
        issues.append(
            ValidationIssue(
                severity="info",
                category="Measurement Assumption",
                message=note,
            )
        )

    is_valid = all(issue.severity != "error" for issue in issues)
    return ValidationReport(
        is_valid=is_valid,
        granularity=granularity,
        granularity_note=granularity_note,
        row_count=int(len(raw_df)),
        column_count=int(len(raw_df.columns)),
        issues=issues,
        missing_summary=missing_summary,
        duplicate_row_count=dup_count,
        duplicate_id_counts=duplicate_id_counts,
        invalid_numeric_counts=invalid_numeric_counts,
        negative_value_counts=negative_value_counts,
        invalid_date_count=invalid_date_count,
        inconsistent_channels=inconsistent_channels,
        funnel_violation_details=funnel_violation_details,
        population_notes=population_notes,
        completely_empty_rows=completely_empty,
    )
