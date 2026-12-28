"""Core marketing funnel calculations supporting aggregate and record-level datasets."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from modules.column_mapping import FUNNEL_STAGE_ORDER, get_stage_display_name


@dataclass
class FunnelSummary:
    valid: bool
    granularity: str
    stage_table: pd.DataFrame
    total_visitors: float | None = None
    total_leads: float | None = None
    total_qualified_leads: float | None = None
    total_sqls: float | None = None
    total_opportunities: float | None = None
    total_customers: float | None = None
    overall_conversion_rate: float | None = None  # Customers / Visitors * 100
    funnel_completion_rate: float | None = None   # Last available / First available * 100
    first_stage_label: str | None = None
    last_stage_label: str | None = None
    biggest_bottleneck: dict | None = None
    largest_user_drop: dict | None = None
    total_marketing_cost: float | None = None
    total_revenue: float | None = None
    overall_cac: float | None = None
    overall_roi_pct: float | None = None
    overall_roas: float | None = None
    cost_available: bool = False
    revenue_available: bool = False
    assumptions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def safe_pct(numerator: float | None, denominator: float | None) -> float | None:
    """Return numerator / denominator * 100, or None if denominator is missing or <= 0."""
    if numerator is None or denominator is None:
        return None
    if pd.isna(numerator) or pd.isna(denominator) or denominator <= 0:
        return None
    return float((numerator / denominator) * 100.0)


def safe_ratio(numerator: float | None, denominator: float | None) -> float | None:
    """Return numerator / denominator, or None if denominator is missing or <= 0."""
    if numerator is None or denominator is None:
        return None
    if pd.isna(numerator) or pd.isna(denominator) or denominator <= 0:
        return None
    return float(numerator / denominator)


def _match_stage_label(raw_label: object) -> str | None:
    """Map free-text lifecycle stage values to canonical ordered stage keys."""
    if pd.isna(raw_label):
        return None
    text = re.sub(r"[^a-z0-9 ]+", " ", str(raw_label).strip().lower())
    text = re.sub(r"\s+", " ", text).strip()
    if any(tok in text for tok in ("customer", "closed won", "won", "purchased", "converted", "paid")):
        return "customers"
    if any(tok in text for tok in ("opportunity", "opp", "proposal", "negotiation", "demo", "pipeline")):
        return "opportunities"
    if "sql" in text or "sales qualified" in text or "sal" == text:
        return "sqls"
    if "mql" in text or "marketing qualified" in text or "qualified" in text:
        return "mqls"
    if "lead" in text or "signup" in text or "sign up" in text or "inquiry" in text:
        return "leads"
    if any(tok in text for tok in ("visitor", "visit", "session", "traffic", "awareness", "view")):
        return "visitors"
    return None


def _sum_if_available(df: pd.DataFrame, col: str) -> float | None:
    if col not in df.columns:
        return None
    series = pd.to_numeric(df[col], errors="coerce").dropna()
    if series.empty:
        return None
    return float(series.sum())


def _extract_stage_counts(
    df: pd.DataFrame,
    mapping: dict[str, str | None],
    granularity: str,
) -> tuple[list[tuple[str, str, float]], list[str], list[str]]:
    """Return (ordered [(key, label, count)], assumptions, warnings)."""
    assumptions: list[str] = []
    warnings: list[str] = []
    counts: list[tuple[str, str, float]] = []

    id_col = "lead_id" if "lead_id" in df.columns else ("visitor_id" if "visitor_id" in df.columns else None)

    if granularity == "record_level" and "stage_label" in df.columns and not any(
        s in df.columns for s in FUNNEL_STAGE_ORDER
    ):
        mapped_stages = df["stage_label"].map(_match_stage_label)
        unmatched = int((df["stage_label"].notna() & mapped_stages.isna()).sum())
        if unmatched > 0:
            warnings.append(
                f"{unmatched} record(s) had unrecognized stage labels and were excluded from stage counts."
            )

        stage_rank = {k: idx for idx, k in enumerate(FUNNEL_STAGE_ORDER)}
        ranks = mapped_stages.map(stage_rank)
        present_keys = [k for k in FUNNEL_STAGE_ORDER if (mapped_stages == k).any()]

        if id_col:
            # Cumulative funnel: a record that reached SQL also passed through earlier present stages
            tmp = pd.DataFrame({"id": df[id_col], "rank": ranks}).dropna(subset=["id", "rank"])
            per_id = tmp.groupby("id", as_index=False)["rank"].max()
            for key in present_keys:
                r = stage_rank[key]
                cnt = float((per_id["rank"] >= r).sum())
                counts.append((key, get_stage_display_name(key, mapping), cnt))
            assumptions.append(
                f"Computed cumulative unique counts using '{mapping.get(id_col, id_col)}'. "
                "A record reaching a later stage is counted in all earlier stages present."
            )
        else:
            for key in present_keys:
                r = stage_rank[key]
                cnt = float((ranks >= r).sum())
                counts.append((key, get_stage_display_name(key, mapping), cnt))
            assumptions.append(
                "No unique ID column was mapped, so cumulative stage counts reflect row counts. "
                "Verify rows are not duplicated across events."
            )
        return counts, assumptions, warnings

    if granularity == "record_level" and id_col:
        for key in FUNNEL_STAGE_ORDER:
            if key not in df.columns:
                continue
            flags = pd.to_numeric(df[key], errors="coerce").fillna(0) > 0
            unique_ids = df.loc[flags, id_col].dropna().nunique()
            counts.append((key, get_stage_display_name(key, mapping), float(unique_ids)))
        assumptions.append(
            f"Counted distinct '{mapping.get(id_col, id_col)}' values where stage flag > 0."
        )
        return counts, assumptions, warnings

    # Standard aggregate mode
    for key in FUNNEL_STAGE_ORDER:
        if key not in df.columns:
            continue
        val = _sum_if_available(df, key)
        if val is None:
            warnings.append(
                f"Column '{get_stage_display_name(key, mapping)}' has no valid numeric values in the current filter selection."
            )
            continue
        counts.append((key, get_stage_display_name(key, mapping), val))

    if counts:
        assumptions.append(
            "Stage volumes are summed from aggregated rows matching the active filters. "
            "If the source contains daily totals, visitor sums reflect visitor-days rather than cross-day deduplicated people."
        )
    return counts, assumptions, warnings


def compute_funnel_summary(
    df: pd.DataFrame,
    mapping: dict[str, str | None],
    granularity: str = "aggregate",
    selected_stages: list[str] | None = None,
) -> FunnelSummary:
    """Compute full marketing funnel metrics safely and transparently."""
    if df is None or df.empty:
        return FunnelSummary(
            valid=False,
            granularity=granularity,
            stage_table=pd.DataFrame(),
            warnings=["No rows match the current filter selection."],
        )

    raw_counts, assumptions, warnings = _extract_stage_counts(df, mapping, granularity)

    if selected_stages:
        filtered = [item for item in raw_counts if item[0] in selected_stages]
        if len(filtered) >= 2:
            raw_counts = filtered
            assumptions.append(
                "Funnel view reflects the user-selected stage subset; overall KPIs are computed on those stages."
            )

    # Financial aggregates (distinguish missing/unavailable from real zero!)
    cost_total = _sum_if_available(df, "marketing_cost")
    revenue_total = _sum_if_available(df, "revenue")
    cost_available = cost_total is not None
    revenue_available = revenue_total is not None

    if len(raw_counts) < 2:
        warnings.append(
            "At least two funnel stages with valid data are required to compute stage conversion and drop-off rates."
        )
        return FunnelSummary(
            valid=False,
            granularity=granularity,
            stage_table=pd.DataFrame(),
            total_marketing_cost=cost_total,
            total_revenue=revenue_total,
            cost_available=cost_available,
            revenue_available=revenue_available,
            assumptions=assumptions,
            warnings=warnings,
        )

    first_count = raw_counts[0][2]
    stage_rows: list[dict] = []
    stage_lookup: dict[str, float] = {}

    for idx, (stage_key, label, count) in enumerate(raw_counts):
        stage_lookup[stage_key] = count
        if idx == 0:
            prev_count = None
            step_conv = 100.0 if count > 0 else None
            drop_off_pct = 0.0 if count > 0 else None
            lost_users = 0.0
            retention_rate = 100.0 if count > 0 else None
        else:
            prev_count = raw_counts[idx - 1][2]
            step_conv = safe_pct(count, prev_count)
            retention_rate = step_conv
            if prev_count is not None and prev_count > 0:
                lost_users = prev_count - count
                drop_off_pct = float(((prev_count - count) / prev_count) * 100.0)
            else:
                lost_users = None
                drop_off_pct = None

            if step_conv is not None and step_conv > 100.0:
                warnings.append(
                    f"Step conversion from '{raw_counts[idx - 1][1]}' to '{label}' is "
                    f"{step_conv:.1f}% (>100%), indicating more downstream records than upstream. "
                    "This typically happens with cross-period attribution lag or mismatched tracking."
                )

        cum_rate = safe_pct(count, first_count)

        stage_rows.append(
            {
                "stage_key": stage_key,
                "Stage": label,
                "Count": count,
                "Previous Count": prev_count,
                "Lost Users": lost_users,
                "Stage Conversion (%)": round(step_conv, 2) if step_conv is not None else np.nan,
                "Drop-off Rate (%)": round(drop_off_pct, 2) if drop_off_pct is not None else np.nan,
                "Stage Retention (%)": round(retention_rate, 2) if retention_rate is not None else np.nan,
                "Cumulative Conversion (%)": round(cum_rate, 2) if cum_rate is not None else np.nan,
            }
        )

    stage_df = pd.DataFrame(stage_rows)

    # Identify biggest bottleneck (highest drop-off rate among valid transitions 0-100%)
    transitions = stage_df.iloc[1:].copy()
    valid_transitions = transitions[
        transitions["Drop-off Rate (%)"].notna() & (transitions["Drop-off Rate (%)"] >= 0)
    ]

    biggest_bottleneck: dict | None = None
    largest_user_drop: dict | None = None
    if not valid_transitions.empty:
        worst_idx = valid_transitions["Drop-off Rate (%)"].idxmax()
        prev_label = stage_df.loc[worst_idx - 1, "Stage"]
        biggest_bottleneck = {
            "from_stage": str(prev_label),
            "to_stage": str(stage_df.loc[worst_idx, "Stage"]),
            "from_stage_key": str(stage_df.loc[worst_idx - 1, "stage_key"]),
            "to_stage_key": str(stage_df.loc[worst_idx, "stage_key"]),
            "drop_off_rate": float(stage_df.loc[worst_idx, "Drop-off Rate (%)"]),
            "conversion_rate": float(stage_df.loc[worst_idx, "Stage Conversion (%)"]),
            "lost_users": float(stage_df.loc[worst_idx, "Lost Users"]),
        }

        drop_idx = valid_transitions["Lost Users"].idxmax()
        largest_user_drop = {
            "from_stage": str(stage_df.loc[drop_idx - 1, "Stage"]),
            "to_stage": str(stage_df.loc[drop_idx, "Stage"]),
            "lost_users": float(stage_df.loc[drop_idx, "Lost Users"]),
            "drop_off_rate": float(stage_df.loc[drop_idx, "Drop-off Rate (%)"]),
        }

    # Overall CR strictly = Customers / Visitors * 100 when both exist
    total_visitors = stage_lookup.get("visitors")
    total_leads = stage_lookup.get("leads")
    total_mqls = stage_lookup.get("mqls")
    total_sqls = stage_lookup.get("sqls")
    total_opps = stage_lookup.get("opportunities")
    total_customers = stage_lookup.get("customers")

    overall_cr = safe_pct(total_customers, total_visitors)
    completion_rate = safe_pct(raw_counts[-1][2], raw_counts[0][2])

    # Financial efficiency metrics
    overall_cac = safe_ratio(cost_total, total_customers) if cost_available else None
    overall_roi_pct = (
        safe_pct(revenue_total - cost_total, cost_total)
        if (cost_available and revenue_available and cost_total is not None and cost_total > 0)
        else None
    )
    overall_roas = (
        safe_ratio(revenue_total, cost_total)
        if (cost_available and revenue_available and cost_total is not None and cost_total > 0)
        else None
    )

    return FunnelSummary(
        valid=True,
        granularity=granularity,
        stage_table=stage_df,
        total_visitors=total_visitors,
        total_leads=total_leads,
        total_qualified_leads=total_mqls,
        total_sqls=total_sqls,
        total_opportunities=total_opps,
        total_customers=total_customers,
        overall_conversion_rate=overall_cr,
        funnel_completion_rate=completion_rate,
        first_stage_label=raw_counts[0][1],
        last_stage_label=raw_counts[-1][1],
        biggest_bottleneck=biggest_bottleneck,
        largest_user_drop=largest_user_drop,
        total_marketing_cost=cost_total,
        total_revenue=revenue_total,
        overall_cac=overall_cac,
        overall_roi_pct=overall_roi_pct,
        overall_roas=overall_roas,
        cost_available=cost_available,
        revenue_available=revenue_available,
        assumptions=assumptions,
        warnings=warnings,
    )
