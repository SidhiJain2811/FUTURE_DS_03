"""Marketing channel performance, acquisition cost, ROI, and efficiency rankings."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from modules.column_mapping import FUNNEL_STAGE_ORDER
from modules.funnel_analysis import safe_pct, safe_ratio


@dataclass
class ChannelAnalysisResult:
    available: bool
    table: pd.DataFrame
    highlights: dict[str, dict | None] = field(default_factory=dict)
    lead_waste_channels: list[dict] = field(default_factory=list)
    cost_available: bool = False
    revenue_available: bool = False
    notes: list[str] = field(default_factory=list)


def _sum_or_nan(series: pd.Series) -> float:
    valid = pd.to_numeric(series, errors="coerce").dropna()
    if valid.empty:
        return np.nan
    return float(valid.sum())


def analyze_channels(
    df: pd.DataFrame,
    granularity: str = "aggregate",
) -> ChannelAnalysisResult:
    """Compute per-channel funnel and unit-economics metrics without fabricating missing fields."""
    if df is None or df.empty or "channel" not in df.columns:
        return ChannelAnalysisResult(
            available=False,
            table=pd.DataFrame(),
            notes=["No Marketing Channel column is available for breakdown analysis."],
        )

    work = df.copy()
    work["channel"] = work["channel"].fillna("Unknown Channel").astype(str)

    present_stages = [s for s in FUNNEL_STAGE_ORDER if s in work.columns]
    has_cost = "marketing_cost" in work.columns and pd.to_numeric(work["marketing_cost"], errors="coerce").notna().any()
    has_revenue = "revenue" in work.columns and pd.to_numeric(work["revenue"], errors="coerce").notna().any()

    id_col = "lead_id" if "lead_id" in work.columns else ("visitor_id" if "visitor_id" in work.columns else None)

    rows: list[dict] = []
    for channel_name, grp in work.groupby("channel", sort=True):
        row: dict[str, object] = {"Channel": channel_name}

        for stage in present_stages:
            if granularity == "record_level" and id_col:
                flags = pd.to_numeric(grp[stage], errors="coerce").fillna(0) > 0
                row[stage] = float(grp.loc[flags, id_col].dropna().nunique())
            else:
                row[stage] = _sum_or_nan(grp[stage])

        cost = _sum_or_nan(grp["marketing_cost"]) if has_cost else np.nan
        rev = _sum_or_nan(grp["revenue"]) if has_revenue else np.nan

        row["marketing_cost"] = cost
        row["revenue"] = rev

        visitors = row.get("visitors", np.nan)
        leads = row.get("leads", np.nan)
        mqls = row.get("mqls", np.nan)
        opps = row.get("opportunities", np.nan)
        customers = row.get("customers", np.nan)

        v2l = safe_pct(leads, visitors)
        l2mql = safe_pct(mqls, leads)
        l2c = safe_pct(customers, leads)
        overall_cr = safe_pct(customers, visitors)

        row["Visitor-to-Lead (%)"] = round(v2l, 2) if v2l is not None else np.nan
        row["Lead-to-MQL (%)"] = round(l2mql, 2) if l2mql is not None else np.nan
        row["Lead-to-Customer (%)"] = round(l2c, 2) if l2c is not None else np.nan
        row["Overall CR (%)"] = round(overall_cr, 2) if overall_cr is not None else np.nan

        # Unit economics — strictly NaN when data missing or denominator <= 0
        if has_cost and pd.notna(cost):
            cpl = safe_ratio(cost, leads) if leads is not None and pd.notna(leads) else None
            cac = safe_ratio(cost, customers) if customers is not None and pd.notna(customers) else None
            row["CPL"] = round(cpl, 2) if cpl is not None else np.nan
            row["CAC"] = round(cac, 2) if cac is not None else np.nan
        else:
            row["CPL"] = np.nan
            row["CAC"] = np.nan

        if has_revenue and pd.notna(rev) and customers is not None and pd.notna(customers) and customers > 0:
            row["Revenue per Customer"] = round(float(rev / customers), 2)
        else:
            row["Revenue per Customer"] = np.nan

        if has_cost and has_revenue and pd.notna(cost) and pd.notna(rev) and cost > 0:
            row["ROI (%)"] = round(((rev - cost) / cost) * 100.0, 2)
            row["ROAS"] = round(rev / cost, 2)
        else:
            row["ROI (%)"] = np.nan
            row["ROAS"] = np.nan

        rows.append(row)

    table = pd.DataFrame(rows)

    # Channel contribution shares (%)
    if "leads" in table.columns and table["leads"].notna().any():
        total_leads = table["leads"].sum()
        table["Lead Share (%)"] = (
            (table["leads"] / total_leads * 100.0).round(2) if total_leads > 0 else np.nan
        )
    if "customers" in table.columns and table["customers"].notna().any():
        total_cust = table["customers"].sum()
        table["Customer Share (%)"] = (
            (table["customers"] / total_cust * 100.0).round(2) if total_cust > 0 else np.nan
        )
    if has_revenue and table["revenue"].notna().any():
        total_rev = table["revenue"].sum()
        table["Revenue Share (%)"] = (
            (table["revenue"] / total_rev * 100.0).round(2) if total_rev > 0 else np.nan
        )

    # Sort primarily by customers if available, else leads, else first stage
    sort_col = (
        "customers"
        if "customers" in table.columns
        else ("leads" if "leads" in table.columns else (present_stages[0] if present_stages else "Channel"))
    )
    table = table.sort_values(by=sort_col, ascending=False, na_position="last").reset_index(drop=True)

    # Channel highlights
    highlights: dict[str, dict | None] = {
        "best_performing": None,
        "lowest_performing": None,
        "highest_cac": None,
        "best_efficiency": None,
        "best_roi": None,
    }
    notes: list[str] = []

    if "customers" in table.columns and table["customers"].notna().any():
        cust_valid = table[table["customers"].notna() & (table["customers"] >= 0)]
        if not cust_valid.empty:
            top_row = cust_valid.loc[cust_valid["customers"].idxmax()]
            highlights["best_performing"] = {
                "channel": str(top_row["Channel"]),
                "customers": float(top_row["customers"]),
                "leads": float(top_row["leads"]) if "leads" in top_row and pd.notna(top_row["leads"]) else None,
                "l2c": float(top_row["Lead-to-Customer (%)"]) if pd.notna(top_row["Lead-to-Customer (%)"]) else None,
                "revenue": float(top_row["revenue"]) if has_revenue and pd.notna(top_row["revenue"]) else None,
            }

            if len(cust_valid) > 1:
                # Choose lowest-performing by conversion if leads exist, else by customers
                if "leads" in cust_valid.columns and cust_valid["Lead-to-Customer (%)"].notna().any():
                    meaningful = cust_valid[cust_valid["leads"].fillna(0) > 0]
                    pool = meaningful if not meaningful.empty else cust_valid
                    low_row = pool.loc[pool["Lead-to-Customer (%)"].idxmin()]
                    highlights["lowest_performing"] = {
                        "channel": str(low_row["Channel"]),
                        "customers": float(low_row["customers"]),
                        "leads": float(low_row["leads"]) if pd.notna(low_row["leads"]) else None,
                        "l2c": float(low_row["Lead-to-Customer (%)"]) if pd.notna(low_row["Lead-to-Customer (%)"]) else None,
                        "metric": "Lead-to-Customer CR",
                    }

                    eff_row = pool.loc[pool["Lead-to-Customer (%)"].idxmax()]
                    highlights["best_efficiency"] = {
                        "channel": str(eff_row["Channel"]),
                        "l2c": float(eff_row["Lead-to-Customer (%)"]) if pd.notna(eff_row["Lead-to-Customer (%)"]) else None,
                        "customers": float(eff_row["customers"]),
                    }
                else:
                    low_row = cust_valid.loc[cust_valid["customers"].idxmin()]
                    highlights["lowest_performing"] = {
                        "channel": str(low_row["Channel"]),
                        "customers": float(low_row["customers"]),
                        "metric": "Customers",
                    }
    elif "leads" in table.columns and table["leads"].notna().any():
        top_row = table.loc[table["leads"].idxmax()]
        highlights["best_performing"] = {
            "channel": str(top_row["Channel"]),
            "leads": float(top_row["leads"]),
            "customers": None,
        }
        if len(table) > 1:
            low_row = table.loc[table["leads"].idxmin()]
            highlights["lowest_performing"] = {
                "channel": str(low_row["Channel"]),
                "leads": float(low_row["leads"]),
                "metric": "Leads",
            }

    if has_cost:
        paid_cac = table[table["CAC"].notna() & (table["marketing_cost"].fillna(0) > 0)]
        if not paid_cac.empty:
            hi_row = paid_cac.loc[paid_cac["CAC"].idxmax()]
            highlights["highest_cac"] = {
                "channel": str(hi_row["Channel"]),
                "cac": float(hi_row["CAC"]),
                "cost": float(hi_row["marketing_cost"]),
                "customers": float(hi_row["customers"]) if "customers" in hi_row and pd.notna(hi_row["customers"]) else None,
            }
        zero_spend = table[table["marketing_cost"].fillna(-1) == 0]["Channel"].tolist()
        if zero_spend:
            notes.append(
                f"Zero reported paid spend for: {', '.join(zero_spend)}. "
                "ROI and ROAS are marked unavailable (undefined denominator) rather than infinity or 0%."
            )
    else:
        notes.append("Marketing cost is unavailable in this dataset; CAC, CPL, ROI, and ROAS cannot be computed.")

    if not has_revenue:
        notes.append("Revenue is unavailable in this dataset; revenue contribution, ROI, and ROAS cannot be computed.")

    if has_cost and has_revenue and table["ROI (%)"].notna().any():
        roi_row = table.loc[table["ROI (%)"].idxmax()]
        highlights["best_roi"] = {
            "channel": str(roi_row["Channel"]),
            "roi_pct": float(roi_row["ROI (%)"]),
            "roas": float(roi_row["ROAS"]) if pd.notna(roi_row["ROAS"]) else None,
        }

    # Detect "high leads, poor customer conversion" channels
    lead_waste_channels: list[dict] = []
    if "leads" in table.columns and "customers" in table.columns:
        valid_lc = table[table["leads"].notna() & (table["leads"] > 0) & table["Lead-to-Customer (%)"].notna()]
        if len(valid_lc) >= 2:
            median_leads = float(valid_lc["leads"].median())
            avg_l2c = float(
                (valid_lc["customers"].sum() / valid_lc["leads"].sum()) * 100.0
            ) if valid_lc["leads"].sum() > 0 else 0.0
            for _, row in valid_lc.iterrows():
                l2c_val = float(row["Lead-to-Customer (%)"])
                lead_share = float(row["Lead Share (%)"]) if "Lead Share (%)" in row and pd.notna(row["Lead Share (%)"]) else 0.0
                cust_share = float(row["Customer Share (%)"]) if "Customer Share (%)" in row and pd.notna(row["Customer Share (%)"]) else 0.0
                if float(row["leads"]) >= median_leads and avg_l2c > 0 and l2c_val <= avg_l2c * 0.65:
                    lead_waste_channels.append(
                        {
                            "channel": str(row["Channel"]),
                            "leads": float(row["leads"]),
                            "customers": float(row["customers"]),
                            "l2c": l2c_val,
                            "avg_l2c": round(avg_l2c, 2),
                            "lead_share": lead_share,
                            "customer_share": cust_share,
                            "cost": float(row["marketing_cost"]) if has_cost and pd.notna(row["marketing_cost"]) else None,
                        }
                    )

    return ChannelAnalysisResult(
        available=True,
        table=table,
        highlights=highlights,
        lead_waste_channels=lead_waste_channels,
        cost_available=has_cost,
        revenue_available=has_revenue,
        notes=notes,
    )


def analyze_campaigns(
    df: pd.DataFrame,
    granularity: str = "aggregate",
) -> pd.DataFrame:
    """Compute campaign-level funnel & unit-economics metrics (optionally paired with channel).

    Reuses the same safe math conventions as channel analysis without inventing missing fields.
    """
    if df is None or df.empty or "campaign" not in df.columns:
        return pd.DataFrame()

    work = df.copy()
    work["campaign"] = work["campaign"].fillna("Unspecified").astype(str)
    has_channel = "channel" in work.columns
    if has_channel:
        work["channel"] = work["channel"].fillna("Unknown Channel").astype(str)

    present_stages = [s for s in FUNNEL_STAGE_ORDER if s in work.columns]
    has_cost = "marketing_cost" in work.columns and pd.to_numeric(work["marketing_cost"], errors="coerce").notna().any()
    has_revenue = "revenue" in work.columns and pd.to_numeric(work["revenue"], errors="coerce").notna().any()
    id_col = "lead_id" if "lead_id" in work.columns else ("visitor_id" if "visitor_id" in work.columns else None)

    group_cols = ["channel", "campaign"] if has_channel else ["campaign"]
    rows: list[dict] = []

    for keys, grp in work.groupby(group_cols, sort=True):
        if has_channel:
            ch_name, camp_name = keys
            row: dict[str, object] = {"Channel": ch_name, "Campaign": camp_name}
        else:
            row = {"Campaign": keys if isinstance(keys, str) else keys[0]}

        for stage in present_stages:
            if granularity == "record_level" and id_col:
                flags = pd.to_numeric(grp[stage], errors="coerce").fillna(0) > 0
                row[stage] = float(grp.loc[flags, id_col].dropna().nunique())
            else:
                row[stage] = _sum_or_nan(grp[stage])

        cost = _sum_or_nan(grp["marketing_cost"]) if has_cost else np.nan
        rev = _sum_or_nan(grp["revenue"]) if has_revenue else np.nan
        row["marketing_cost"] = cost
        row["revenue"] = rev

        visitors = row.get("visitors", np.nan)
        leads = row.get("leads", np.nan)
        customers = row.get("customers", np.nan)

        v2l = safe_pct(leads, visitors)
        l2c = safe_pct(customers, leads)
        row["Visitor-to-Lead (%)"] = round(v2l, 2) if v2l is not None else np.nan
        row["Lead-to-Customer (%)"] = round(l2c, 2) if l2c is not None else np.nan

        if has_cost and pd.notna(cost):
            cac = safe_ratio(cost, customers) if customers is not None and pd.notna(customers) else None
            row["CAC"] = round(cac, 2) if cac is not None else np.nan
        else:
            row["CAC"] = np.nan

        if has_cost and has_revenue and pd.notna(cost) and pd.notna(rev) and cost > 0:
            row["ROI (%)"] = round(((rev - cost) / cost) * 100.0, 2)
        else:
            row["ROI (%)"] = np.nan

        rows.append(row)

    out = pd.DataFrame(rows)
    sort_col = (
        "customers"
        if "customers" in out.columns
        else ("leads" if "leads" in out.columns else (present_stages[0] if present_stages else "Campaign"))
    )
    return out.sort_values(by=sort_col, ascending=False, na_position="last").reset_index(drop=True)
