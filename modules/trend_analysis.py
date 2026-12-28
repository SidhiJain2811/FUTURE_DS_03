"""Time-series trend calculations (daily, weekly, monthly) for funnel metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from modules.column_mapping import FUNNEL_STAGE_ORDER


PERIOD_RULES = {
    "Daily": "D",
    "Weekly": "W-MON",
    "Monthly": "ME",
}


def compute_trends(
    df: pd.DataFrame,
    frequency: str = "Monthly",
) -> pd.DataFrame:
    """Aggregate funnel metrics by Daily, Weekly, or Monthly periods.

    Returns an empty DataFrame if no valid date column is present.
    """
    if df is None or df.empty or "date" not in df.columns:
        return pd.DataFrame()

    rule = PERIOD_RULES.get(frequency, "ME")
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work = work.dropna(subset=["date"])
    if work.empty:
        return pd.DataFrame()

    numeric_cols = [c for c in (*FUNNEL_STAGE_ORDER, "marketing_cost", "revenue") if c in work.columns]
    if not numeric_cols:
        return pd.DataFrame()

    for col in numeric_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    grouped = (
        work.groupby(pd.Grouper(key="date", freq=rule), dropna=True)[numeric_cols]
        .sum(min_count=1)
        .reset_index()
        .sort_values("date")
    )

    # Keep only periods that actually contain at least one observed value
    grouped = grouped.dropna(how="all", subset=numeric_cols).reset_index(drop=True)
    if grouped.empty:
        return grouped

    # Period-over-period conversion rates (zero-denominator safe)
    if "visitors" in grouped.columns and "leads" in grouped.columns:
        grouped["Visitor-to-Lead (%)"] = np.where(
            grouped["visitors"] > 0,
            (grouped["leads"] / grouped["visitors"]) * 100.0,
            np.nan,
        ).round(2)

    if "leads" in grouped.columns and "mqls" in grouped.columns:
        grouped["Lead-to-MQL (%)"] = np.where(
            grouped["leads"] > 0,
            (grouped["mqls"] / grouped["leads"]) * 100.0,
            np.nan,
        ).round(2)

    if "leads" in grouped.columns and "customers" in grouped.columns:
        grouped["Lead-to-Customer (%)"] = np.where(
            grouped["leads"] > 0,
            (grouped["customers"] / grouped["leads"]) * 100.0,
            np.nan,
        ).round(2)

    if "visitors" in grouped.columns and "customers" in grouped.columns:
        grouped["Overall CR (%)"] = np.where(
            grouped["visitors"] > 0,
            (grouped["customers"] / grouped["visitors"]) * 100.0,
            np.nan,
        ).round(2)

    if "marketing_cost" in grouped.columns and "customers" in grouped.columns:
        grouped["CAC"] = np.where(
            grouped["customers"] > 0,
            grouped["marketing_cost"] / grouped["customers"],
            np.nan,
        ).round(2)

    if "leads" in grouped.columns:
        window = 7 if frequency == "Daily" else 3
        grouped["Leads Moving Avg"] = grouped["leads"].rolling(window=window, min_periods=1).mean().round(1)

    # Human-readable period label for charts and exported tables
    if frequency == "Monthly":
        grouped["Period Label"] = grouped["date"].dt.strftime("%b %Y")
    elif frequency == "Weekly":
        grouped["Period Label"] = grouped["date"].dt.strftime("%Y-%m-%d")
    else:
        grouped["Period Label"] = grouped["date"].dt.strftime("%Y-%m-%d")

    return grouped


def summarize_period_change(trend_df: pd.DataFrame, metric_col: str) -> dict | None:
    """Compare the latest period against the prior period for a given metric."""
    if trend_df.empty or metric_col not in trend_df.columns or len(trend_df) < 2:
        return None
    valid = trend_df.dropna(subset=[metric_col])
    if len(valid) < 2:
        return None
    prev_val = float(valid.iloc[-2][metric_col])
    curr_val = float(valid.iloc[-1][metric_col])
    if prev_val <= 0:
        return None
    pct_change = ((curr_val - prev_val) / prev_val) * 100.0
    return {
        "previous_label": str(valid.iloc[-2]["Period Label"]),
        "current_label": str(valid.iloc[-1]["Period Label"]),
        "previous_value": prev_val,
        "current_value": curr_val,
        "pct_change": round(pct_change, 2),
    }


def compute_trends_by_channel(
    df: pd.DataFrame,
    frequency: str = "Monthly",
    metric: str = "customers",
) -> pd.DataFrame:
    """Aggregate a single funnel metric over time split by marketing channel."""
    if df is None or df.empty or "date" not in df.columns or "channel" not in df.columns:
        return pd.DataFrame()
    if metric not in df.columns:
        return pd.DataFrame()

    rule = PERIOD_RULES.get(frequency, "ME")
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work["channel"] = work["channel"].fillna("Unknown Channel").astype(str)
    work[metric] = pd.to_numeric(work[metric], errors="coerce")
    work = work.dropna(subset=["date"])
    if work.empty:
        return pd.DataFrame()

    grouped = (
        work.groupby([pd.Grouper(key="date", freq=rule), "channel"], dropna=True)[metric]
        .sum(min_count=1)
        .reset_index()
        .dropna(subset=[metric])
        .sort_values(["date", "channel"])
    )
    return grouped
