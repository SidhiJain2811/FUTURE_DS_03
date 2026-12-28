"""Rule-based analytical observations and business recommendations.

Every finding is computed directly from observed funnel, channel, and trend metrics.
No generative AI, external APIs, or speculative percentage-lift guarantees are used.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from modules.channel_analysis import ChannelAnalysisResult
from modules.funnel_analysis import FunnelSummary, safe_pct


@dataclass
class Recommendation:
    priority: str  # "High", "Medium", "Low"
    category: str
    title: str
    observed_problem: str
    supporting_metric: str
    possible_reason: str
    recommended_action: str
    expected_benefit: str


def _fmt_num(val: float | None) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{val:,.0f}"


def _fmt_currency(val: float | None) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"${val:,.2f}"


def generate_recommendations(
    funnel: FunnelSummary,
    channel_result: ChannelAnalysisResult,
    trend_df: pd.DataFrame | None = None,
) -> list[Recommendation]:
    """Produce prioritized, metric-backed recommendations from active analysis results."""
    recs: list[Recommendation] = []

    if not funnel.valid or funnel.stage_table.empty:
        recs.append(
            Recommendation(
                priority="High",
                category="Data Readiness",
                title="Insufficient funnel stages for diagnostic analysis",
                observed_problem="Fewer than two valid funnel stages are currently available after filtering.",
                supporting_metric="Valid mapped stages: < 2",
                possible_reason="Required columns are unmapped, empty, or filtered down to zero observations.",
                recommended_action=(
                    "Map at least two sequential funnel stages (for example, Visitors and Leads, or "
                    "Leads and Customers) on the Data Quality / Upload view, or broaden active filters."
                ),
                expected_benefit="Enables accurate step conversion, drop-off, and bottleneck reporting.",
            )
        )
        return recs

    stage_map = {
        row["stage_key"]: row
        for _, row in funnel.stage_table.iterrows()
    }

    # 1. Check Visitors -> Leads conversion
    if "visitors" in stage_map and "leads" in stage_map:
        v_cnt = float(stage_map["visitors"]["Count"])
        l_cnt = float(stage_map["leads"]["Count"])
        v2l = safe_pct(l_cnt, v_cnt)
        if v2l is not None and v2l < 3.5:
            lost = v_cnt - l_cnt
            recs.append(
                Recommendation(
                    priority="High" if v2l < 2.0 else "Medium",
                    category="Top-of-Funnel Conversion",
                    title="Low visitor-to-lead conversion rate",
                    observed_problem=(
                        f"Traffic volume is substantial ({_fmt_num(v_cnt)}), yet only a small share "
                        f"converts into leads ({_fmt_num(l_cnt)})."
                    ),
                    supporting_metric=(
                        f"Visitor-to-Lead CR: {v2l:.2f}% ({_fmt_num(lost)} visitors did not convert)."
                    ),
                    possible_reason=(
                        "Landing pages may lack message match with incoming ads/search intent, "
                        "calls to action may be unclear or buried, forms may ask for too much information, "
                        "or mobile page load speed may be hurting engagement."
                    ),
                    recommended_action=(
                        "Audit the highest-traffic landing pages first: align headline copy with "
                        "acquisition source intent, simplify lead-capture forms to essential fields, "
                        "make primary CTAs prominent above the fold, and test clearer value-proposition proof."
                    ),
                    expected_benefit=(
                        "Captures more qualified demand from existing traffic without increasing top-of-funnel media spend."
                    ),
                )
            )

    # 2. Check Leads -> MQL / Qualified Leads
    if "leads" in stage_map and "mqls" in stage_map:
        l_cnt = float(stage_map["leads"]["Count"])
        m_cnt = float(stage_map["mqls"]["Count"])
        l2m = safe_pct(m_cnt, l_cnt)
        if l2m is not None and l2m < 45.0:
            drop_pct = 100.0 - l2m
            recs.append(
                Recommendation(
                    priority="High" if l2m < 30.0 else "Medium",
                    category="Lead Qualification",
                    title="High share of leads fail qualification criteria",
                    observed_problem=(
                        f"{_fmt_num(l_cnt - m_cnt)} of {_fmt_num(l_cnt)} captured leads do not progress "
                        f"to {stage_map['mqls']['Stage']}."
                    ),
                    supporting_metric=(
                        f"Lead-to-Qualified CR: {l2m:.2f}% (Drop-off: {drop_pct:.1f}%)."
                    ),
                    possible_reason=(
                        "Broad audience targeting, gated content attracting non-buyers (e.g., students or job seekers), "
                        "or uncalibrated lead-scoring rules between marketing and sales."
                    ),
                    recommended_action=(
                        "Review demographic/firmographic attributes of disqualified leads by source, "
                        "tighten targeting and negative keywords, add one qualifying field to high-volume forms, "
                        "and revisit MQL scoring thresholds jointly with sales."
                    ),
                    expected_benefit=(
                        "Shifts marketing effort and sales follow-up capacity toward higher-intent prospects."
                    ),
                )
            )

    # 3. Check MQL -> SQL handoff if both exist
    if "mqls" in stage_map and "sqls" in stage_map:
        m_cnt = float(stage_map["mqls"]["Count"])
        s_cnt = float(stage_map["sqls"]["Count"])
        m2s = safe_pct(s_cnt, m_cnt)
        if m2s is not None and m2s < 55.0:
            recs.append(
                Recommendation(
                    priority="Medium",
                    category="Marketing-Sales Handoff",
                    title="Drop-off between MQL and SQL acceptance",
                    observed_problem=(
                        f"Only {_fmt_num(s_cnt)} of {_fmt_num(m_cnt)} MQLs are accepted as SQLs by sales."
                    ),
                    supporting_metric=f"MQL-to-SQL CR: {m2s:.2f}% ({_fmt_num(m_cnt - s_cnt)} lost at handoff).",
                    possible_reason=(
                        "Slow lead routing/follow-up SLA, inconsistent SQL acceptance criteria, "
                        "or leads lacking buying urgency despite passing marketing engagement scoring."
                    ),
                    recommended_action=(
                        "Track speed-to-lead response times, establish a clear SLA for outbound contact, "
                        "and run a bi-weekly review of rejected MQL reason codes in the CRM."
                    ),
                    expected_benefit=(
                        "Reduces friction between marketing and sales and keeps qualified pipeline from cooling off."
                    ),
                )
            )

    # 4. Check Opportunities -> Customers (closing efficiency)
    if "opportunities" in stage_map and "customers" in stage_map:
        o_cnt = float(stage_map["opportunities"]["Count"])
        c_cnt = float(stage_map["customers"]["Count"])
        win_rate = safe_pct(c_cnt, o_cnt)
        if win_rate is not None and win_rate < 35.0:
            recs.append(
                Recommendation(
                    priority="High" if win_rate < 22.0 else "Medium",
                    category="Sales Conversion",
                    title="Low opportunity-to-customer win rate",
                    observed_problem=(
                        f"Sales opportunities ({_fmt_num(o_cnt)}) are not closing into paying customers "
                        f"at an efficient rate ({_fmt_num(c_cnt)} won)."
                    ),
                    supporting_metric=(
                        f"Opportunity-to-Customer CR: {win_rate:.2f}% ({_fmt_num(o_cnt - c_cnt)} deals lost or stalled)."
                    ),
                    possible_reason=(
                        "Pricing/packaging objections, gaps in competitive differentiation, stalled follow-up "
                        "cadences, or premature opportunity creation before budget/authority is confirmed."
                    ),
                    recommended_action=(
                        "Analyze closed-lost reason codes by deal stage and channel, standardize late-stage "
                        "follow-up and proposal review steps, and test clearer pricing/ROI justification collateral."
                    ),
                    expected_benefit=(
                        "Extracts more closed revenue from pipeline that has already been funded and qualified."
                    ),
                )
            )

    # 5. Funnel hierarchy anomaly check (>100% step conversion)
    abnormal = funnel.stage_table[
        funnel.stage_table["Stage Conversion (%)"].notna()
        & (funnel.stage_table["Stage Conversion (%)"] > 100.0)
    ]
    if not abnormal.empty:
        row = abnormal.iloc[0]
        recs.append(
            Recommendation(
                priority="High",
                category="Tracking & Attribution",
                title="Downstream stage exceeds upstream stage",
                observed_problem=(
                    f"'{row['Stage']}' records ({_fmt_num(row['Count'])}) exceed the preceding stage "
                    f"({_fmt_num(row['Previous Count'])})."
                ),
                supporting_metric=f"Observed step conversion: {row['Stage Conversion (%)']:.1f}% (>100%).",
                possible_reason=(
                    "Cross-period attribution lag (deals closing in the selected range from earlier leads), "
                    "offline CRM imports missing top-of-funnel tags, or inconsistent tracking pixels."
                ),
                recommended_action=(
                    "Switch to cohort-based tracking tied to original lead creation date where possible, "
                    "and reconcile CRM stage definitions with analytics event counts."
                ),
                expected_benefit=(
                    "Improves trust in conversion reporting and prevents budget decisions based on distorted rates."
                ),
            )
        )

    # 6. Channel-level diagnostics
    if channel_result.available and not channel_result.table.empty:
        ct = channel_result.table

        # High leads, low customer conversion
        for item in channel_result.lead_waste_channels:
            cost_note = (
                f" with {_fmt_currency(item['cost'])} in reported spend"
                if item.get("cost") is not None
                else ""
            )
            recs.append(
                Recommendation(
                    priority="High",
                    category="Channel Lead Quality",
                    title=f"{item['channel']} drives high lead volume but converts poorly",
                    observed_problem=(
                        f"{item['channel']} generates {item['lead_share']:.1f}% of leads "
                        f"but only {item['customer_share']:.1f}% of customers{cost_note}."
                    ),
                    supporting_metric=(
                        f"Lead-to-Customer CR: {item['l2c']:.2f}% vs. portfolio average "
                        f"{item['avg_l2c']:.2f}% ({_fmt_num(item['leads'])} leads → "
                        f"{_fmt_num(item['customers'])} customers)."
                    ),
                    possible_reason=(
                        "Audience targeting may be skewed toward low-intent browsers, creative hooks may "
                        "over-promise relative to the actual offer, or nurturing sequences may not fit this channel's mindset."
                    ),
                    recommended_action=(
                        f"Segment {item['channel']} campaigns to separate top-of-funnel awareness from "
                        "conversion offers, audit creative/landing-page alignment, suppress low-quality placements, "
                        "and tighten remarketing or email-nurture follow-up before sales handoff."
                    ),
                    expected_benefit=(
                        "Reallocates budget and sales time away from low-converting volume toward higher-intent acquisition."
                    ),
                )
            )

        # Negative ROI channels (only when both cost and revenue exist)
        if channel_result.cost_available and channel_result.revenue_available and "ROI (%)" in ct.columns:
            neg_roi = ct[ct["ROI (%)"].notna() & (ct["ROI (%)"] < 0)].sort_values("ROI (%)")
            for _, row in neg_roi.iterrows():
                recs.append(
                    Recommendation(
                        priority="High",
                        category="Budget Efficiency",
                        title=f"Negative marketing ROI on {row['Channel']}",
                        observed_problem=(
                            f"Expenditure on {row['Channel']} exceeds its attributed revenue in the selected period."
                        ),
                        supporting_metric=(
                            f"ROI: {row['ROI (%)']:.1f}% | Spend: {_fmt_currency(row['marketing_cost'])} | "
                            f"Revenue: {_fmt_currency(row['revenue'])} | CAC: {_fmt_currency(row['CAC'])}."
                        ),
                        possible_reason=(
                            "Rising bid costs, broad targeting, low average deal value relative to acquisition cost, "
                            "or long sales cycles whose revenue hasn't been realized inside the selected window."
                        ),
                        recommended_action=(
                            f"Pause underperforming campaigns within {row['Channel']}, audit keyword/audience "
                            "spend concentration, and confirm whether delayed pipeline revenue accounts for the gap "
                            "before cutting core brand or high-intent demand capture."
                        ),
                        expected_benefit=(
                            "Protects marketing budget efficiency and improves blended return on marketing spend."
                        ),
                    )
                )

        # Highest CAC vs median CAC (only when >=2 paid channels exist)
        if channel_result.cost_available and "CAC" in ct.columns:
            paid = ct[ct["CAC"].notna() & (ct["marketing_cost"].fillna(0) > 0)]
            if len(paid) >= 2:
                median_cac = float(paid["CAC"].median())
                hi = paid.loc[paid["CAC"].idxmax()]
                if median_cac > 0 and float(hi["CAC"]) >= median_cac * 1.45:
                    # Avoid duplicating exact same channel if already flagged negative ROI? Keep distinct focus if actionable
                    already_neg = any(
                        r.category == "Budget Efficiency" and hi["Channel"] in r.title
                        for r in recs
                    )
                    if not already_neg:
                        recs.append(
                            Recommendation(
                                priority="Medium",
                                category="Acquisition Cost",
                                title=f"Elevated CAC on {hi['Channel']}",
                                observed_problem=(
                                    f"{hi['Channel']} carries the highest cost per acquired customer "
                                    "among active paid channels."
                                ),
                                supporting_metric=(
                                    f"CAC: {_fmt_currency(hi['CAC'])} vs. paid-channel median "
                                    f"{_fmt_currency(median_cac)} ({_fmt_num(hi['customers'])} customers)."
                                ),
                                possible_reason=(
                                    "Competitive auction dynamics, lower downstream close rates, or broad-match "
                                    "spend absorbing clicks without matching buyer intent."
                                ),
                                recommended_action=(
                                    f"Break down {hi['Channel']} at campaign level, shift budget from high-CAC "
                                    "ad groups to top-converting queries/audiences, and monitor LTV:CAC ratio if available."
                                ),
                                expected_benefit=(
                                    "Lowers blended customer acquisition cost while maintaining acquisition volume."
                                ),
                            )
                        )

        # Highlight top efficiency winner worth scaling
        best_eff = channel_result.highlights.get("best_efficiency")
        if best_eff and best_eff.get("l2c") is not None:
            ch_name = best_eff["channel"]
            ch_row = ct[ct["Channel"] == ch_name].iloc[0]
            share_txt = (
                f"{ch_row['Lead Share (%)']:.1f}% of leads"
                if "Lead Share (%)" in ct.columns and pd.notna(ch_row["Lead Share (%)"])
                else f"{_fmt_num(ch_row.get('leads'))} leads"
            )
            roi_txt = (
                f" | ROI: {ch_row['ROI (%)']:.1f}%"
                if "ROI (%)" in ct.columns and pd.notna(ch_row["ROI (%)"])
                else ""
            )
            recs.append(
                Recommendation(
                    priority="Low",
                    category="Growth Opportunity",
                    title=f"Scale proven efficiency in {ch_name}",
                    observed_problem=(
                        f"{ch_name} demonstrates the strongest lead-to-customer conversion efficiency "
                        f"while representing {share_txt}."
                    ),
                    supporting_metric=(
                        f"Lead-to-Customer CR: {best_eff['l2c']:.2f}% | "
                        f"Customers: {_fmt_num(best_eff['customers'])}{roi_txt}."
                    ),
                    possible_reason=(
                        "High buyer intent, warmer referral/organic trust, or tighter audience-to-offer fit."
                    ),
                    recommended_action=(
                        f"Explore incremental, controlled expansion of {ch_name} (for example, deeper content/SEO "
                        "coverage, expanded partner incentives, or stronger lifecycle touchpoints) while monitoring "
                        "marginal conversion rates as volume grows."
                    ),
                    expected_benefit=(
                        "Directs incremental growth investment toward channels that already convert efficiently."
                    ),
                )
            )

    # 7. Trend deterioration check (latest vs prior 3-period average)
    if trend_df is not None and not trend_df.empty and len(trend_df) >= 4:
        if "Lead-to-Customer (%)" in trend_df.columns:
            valid_cr = trend_df.dropna(subset=["Lead-to-Customer (%)"])
            if len(valid_cr) >= 4:
                recent_val = float(valid_cr.iloc[-1]["Lead-to-Customer (%)"])
                prior_avg = float(valid_cr.iloc[-4:-1]["Lead-to-Customer (%)"].mean())
                if prior_avg > 0 and recent_val < prior_avg * 0.78:
                    recs.append(
                        Recommendation(
                            priority="Medium",
                            category="Trend Alert",
                            title="Recent dip in lead-to-customer conversion rate",
                            observed_problem=(
                                f"Conversion efficiency in the latest period ({valid_cr.iloc[-1]['Period Label']}) "
                                "is noticeably below the prior three-period average."
                            ),
                            supporting_metric=(
                                f"Latest Lead-to-Customer CR: {recent_val:.2f}% vs. prior 3-period average "
                                f"{prior_avg:.2f}%."
                            ),
                            possible_reason=(
                                "Seasonal slowdown, a recent shift in channel mix toward lower-intent traffic, "
                                "or incomplete conversion maturity for leads generated near the end of the period."
                            ),
                            recommended_action=(
                                "Compare channel share and landing-page conversion for the latest period against "
                                "the prior baseline, and allow mature attribution time before making permanent budget cuts."
                            ),
                            expected_benefit=(
                                "Catches emerging conversion leaks early before they compound across subsequent periods."
                            ),
                        )
                    )

    # Sort by priority order
    rank = {"High": 0, "Medium": 1, "Low": 2}
    recs.sort(key=lambda r: rank.get(r.priority, 3))
    return recs
