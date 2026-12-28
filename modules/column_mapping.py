"""Schema definitions and alias-based column mapping for arbitrary marketing datasets."""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class FieldSpec:
    key: str
    label: str
    group: str
    description: str
    aliases: tuple[str, ...]
    numeric: bool = False
    is_date: bool = False
    is_id: bool = False


FIELD_SPECS: tuple[FieldSpec, ...] = (
    FieldSpec(
        key="date",
        label="Date",
        group="Dimensions & IDs",
        description="Reporting date or event timestamp for trends and date filtering.",
        aliases=(
            "date",
            "report_date",
            "event_date",
            "created_date",
            "lead_date",
            "day",
            "period",
            "week",
            "month",
            "timestamp",
            "created_at",
            "activity_date",
        ),
        is_date=True,
    ),
    FieldSpec(
        key="channel",
        label="Marketing Channel",
        group="Dimensions & IDs",
        description="Acquisition channel (e.g., Organic Search, Paid Search, Email).",
        aliases=(
            "channel",
            "marketing_channel",
            "traffic_source",
            "source",
            "utm_source",
            "utm_medium",
            "medium",
            "acquisition_channel",
            "lead_source",
            "channel_group",
            "default_channel_group",
        ),
    ),
    FieldSpec(
        key="campaign",
        label="Campaign",
        group="Dimensions & IDs",
        description="Campaign name or identifier for granular filtering.",
        aliases=(
            "campaign",
            "campaign_name",
            "utm_campaign",
            "ad_campaign",
            "initiative",
            "promo",
            "program",
            "campaign_id",
        ),
    ),
    FieldSpec(
        key="visitor_id",
        label="Visitor ID",
        group="Dimensions & IDs",
        description="Unique visitor identifier (for record-level datasets).",
        aliases=(
            "visitor_id",
            "user_id",
            "client_id",
            "anonymous_id",
            "cookie_id",
            "session_user_id",
            "prospect_id",
            "contact_id",
        ),
        is_id=True,
    ),
    FieldSpec(
        key="lead_id",
        label="Lead ID",
        group="Dimensions & IDs",
        description="Unique lead / CRM record identifier (for record-level datasets).",
        aliases=(
            "lead_id",
            "crm_id",
            "inquiry_id",
            "deal_id",
            "opportunity_id",
            "customer_id",
            "account_id",
            "record_id",
        ),
        is_id=True,
    ),
    FieldSpec(
        key="stage_label",
        label="Funnel Stage (Record-Level)",
        group="Dimensions & IDs",
        description="Single stage column if each row represents one user/lead and its reached stage.",
        aliases=(
            "stage",
            "funnel_stage",
            "lifecycle_stage",
            "lead_stage",
            "lead_status",
            "status",
            "event_type",
            "event_name",
            "current_stage",
        ),
    ),
    FieldSpec(
        key="visitors",
        label="Website Visitors",
        group="Funnel Stages",
        description="Count of website visitors (unique visitors preferred over raw sessions).",
        aliases=(
            "visitors",
            "website_visitors",
            "unique_visitors",
            "site_visitors",
            "visits",
            "traffic",
            "users",
            "sessions",
            "website_sessions",
            "web_visitors",
            "total_visitors",
            "reach",
        ),
        numeric=True,
    ),
    FieldSpec(
        key="leads",
        label="Leads",
        group="Funnel Stages",
        description="Count of captured leads (form fills, sign-ups, demos, inquiries).",
        aliases=(
            "leads",
            "total_leads",
            "new_leads",
            "raw_leads",
            "lead_count",
            "signups",
            "sign_ups",
            "inquiries",
            "form_submissions",
            "contacts",
            "prospects",
        ),
        numeric=True,
    ),
    FieldSpec(
        key="mqls",
        label="Marketing Qualified Leads (MQL)",
        group="Funnel Stages",
        description="Leads meeting marketing qualification criteria (or generic Qualified Leads).",
        aliases=(
            "mqls",
            "mql",
            "marketing_qualified_leads",
            "qualified_leads",
            "qual_leads",
            "ql",
            "marketing_qualified",
            "mql_count",
            "qualified_lead_count",
        ),
        numeric=True,
    ),
    FieldSpec(
        key="sqls",
        label="Sales Qualified Leads (SQL)",
        group="Funnel Stages",
        description="Leads accepted and qualified by sales.",
        aliases=(
            "sqls",
            "sql",
            "sales_qualified_leads",
            "sales_qualified",
            "sal",
            "sales_accepted_leads",
            "sql_count",
        ),
        numeric=True,
    ),
    FieldSpec(
        key="opportunities",
        label="Opportunities",
        group="Funnel Stages",
        description="Active sales opportunities / pipeline deals created.",
        aliases=(
            "opportunities",
            "opportunity",
            "opps",
            "opp_count",
            "deals",
            "pipeline_deals",
            "proposals",
            "demos_completed",
            "sales_opportunities",
        ),
        numeric=True,
    ),
    FieldSpec(
        key="customers",
        label="Paying Customers",
        group="Funnel Stages",
        description="Closed-won deals / converted paying customers.",
        aliases=(
            "customers",
            "customer",
            "paying_customers",
            "new_customers",
            "conversions",
            "won_deals",
            "closed_won",
            "purchases",
            "orders",
            "converted_leads",
            "customer_count",
            "sales",
        ),
        numeric=True,
    ),
    FieldSpec(
        key="marketing_cost",
        label="Marketing Cost / Spend",
        group="Financial Metrics",
        description="Media or campaign expenditure for CAC and ROI calculations.",
        aliases=(
            "marketing_cost",
            "cost",
            "spend",
            "ad_spend",
            "marketing_spend",
            "budget_spent",
            "campaign_cost",
            "media_spend",
            "investment",
            "expenditure",
            "total_cost",
            "amount_spent",
        ),
        numeric=True,
    ),
    FieldSpec(
        key="revenue",
        label="Revenue",
        group="Financial Metrics",
        description="Attributed revenue generated by converted customers.",
        aliases=(
            "revenue",
            "total_revenue",
            "sales_revenue",
            "attributed_revenue",
            "arr",
            "mrr",
            "deal_value",
            "booking_value",
            "income",
            "order_value",
            "gmv",
        ),
        numeric=True,
    ),
)

FIELD_BY_KEY: dict[str, FieldSpec] = {spec.key: spec for spec in FIELD_SPECS}

FUNNEL_STAGE_ORDER: tuple[str, ...] = (
    "visitors",
    "leads",
    "mqls",
    "sqls",
    "opportunities",
    "customers",
)

STAGE_DISPLAY_NAMES: dict[str, str] = {
    "visitors": "Website Visitors",
    "leads": "Leads",
    "mqls": "Marketing Qualified Leads",
    "sqls": "Sales Qualified Leads",
    "opportunities": "Opportunities",
    "customers": "Paying Customers",
}

NUMERIC_FIELDS: tuple[str, ...] = tuple(spec.key for spec in FIELD_SPECS if spec.numeric)
REQUIRED_MINIMUM_STAGES = 2


def _normalize_header(name: str) -> str:
    """Lowercase and collapse separators to underscores for alias matching."""
    text = str(name).strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def suggest_column_mapping(columns: list[str]) -> dict[str, str | None]:
    """Suggest a best-effort mapping from standard field keys to source column names.

    Each source column can only be auto-assigned once. Exact alias matches take
    priority over substring/token matches so ambiguous columns aren't hijacked.
    """
    normalized_cols = {col: _normalize_header(col) for col in columns}
    mapping: dict[str, str | None] = {spec.key: None for spec in FIELD_SPECS}
    used_columns: set[str] = set()

    # Pass 1: exact normalized match against field key or aliases
    for spec in FIELD_SPECS:
        alias_set = {spec.key, *spec.aliases}
        for col, norm in normalized_cols.items():
            if col in used_columns:
                continue
            if norm in alias_set:
                mapping[spec.key] = col
                used_columns.add(col)
                break

    # Pass 2: high-confidence containment match (avoid very short aliases causing false hits)
    for spec in FIELD_SPECS:
        if mapping[spec.key] is not None:
            continue
        best_col = None
        best_score = 0
        for col, norm in normalized_cols.items():
            if col in used_columns or not norm:
                continue
            norm_tokens = set(norm.split("_"))
            for alias in spec.aliases:
                if len(alias) < 4:
                    continue
                alias_tokens = set(alias.split("_"))
                # Prefer full alias substring inside header or matching all tokens
                if alias in norm:
                    score = len(alias) + 10
                    if score > best_score:
                        best_score = score
                        best_col = col
                elif alias_tokens and alias_tokens.issubset(norm_tokens):
                    score = len(alias)
                    if score > best_score:
                        best_score = score
                        best_col = col
        if best_col is not None and best_score >= 6:
            mapping[spec.key] = best_col
            used_columns.add(best_col)

    return mapping


def get_stage_display_name(stage_key: str, mapping: dict[str, str | None]) -> str:
    """Use honest labels — e.g. 'Qualified Leads' if source column wasn't labeled MQL."""
    if stage_key == "mqls":
        src = (mapping.get("mqls") or "").lower()
        has_sql = bool(mapping.get("sqls"))
        if src and not has_sql and "mql" not in src and "marketing" not in src:
            return "Qualified Leads"
    if stage_key == "visitors":
        src = (mapping.get("visitors") or "").lower()
        if "session" in src and "visitor" not in src:
            return "Website Sessions"
    return STAGE_DISPLAY_NAMES.get(stage_key, stage_key.title())


def detect_data_granularity(df: pd.DataFrame, mapping: dict[str, str | None]) -> tuple[str, str]:
    """Identify whether data is an aggregated summary table or record-level rows.

    Returns (granularity, explanation) where granularity is one of:
    'aggregate', 'record_level', or 'insufficient'.
    """
    mapped_stage_cols = [
        k for k in FUNNEL_STAGE_ORDER if mapping.get(k) and mapping[k] in df.columns
    ]
    has_ids = bool(mapping.get("visitor_id") or mapping.get("lead_id"))
    has_stage_label = bool(mapping.get("stage_label") and mapping["stage_label"] in df.columns)

    # Check if mapped stage columns hold binary flags (0/1 or bool) or integer counts > 1
    if mapped_stage_cols:
        max_vals: list[float] = []
        for k in mapped_stage_cols:
            col = mapping[k]
            numeric = pd.to_numeric(df[col], errors="coerce").dropna()
            if not numeric.empty:
                max_vals.append(float(numeric.max()))
        looks_binary = bool(max_vals) and all(v <= 1.0 for v in max_vals)

        if has_ids and looks_binary:
            return (
                "record_level",
                "Detected unique IDs alongside binary stage flags (0/1). "
                "Funnel counts will deduplicate by ID at each stage.",
            )
        return (
            "aggregate",
            "Detected numeric funnel count columns. Each row is treated as an aggregated "
            "period/segment summary, and stage totals are summed across filtered rows.",
        )

    if has_stage_label:
        id_note = (
            "unique IDs" if has_ids else "row counts (no unique ID column mapped)"
        )
        return (
            "record_level",
            f"Detected a single funnel stage column; stage volumes will be counted using {id_note}.",
        )

    return (
        "insufficient",
        "Fewer than two funnel stage columns (or a record-level stage column) are mapped.",
    )


def detect_population_notes(mapping: dict[str, str | None]) -> list[str]:
    """Return analytical warnings about measurement populations based on source headers."""
    notes: list[str] = []
    visitors_col = (mapping.get("visitors") or "").lower()
    if visitors_col:
        if "session" in visitors_col and "visitor" not in visitors_col:
            notes.append(
                f"Top-of-funnel column '{mapping['visitors']}' looks like website sessions "
                "rather than unique visitors. Repeat visits from the same person can inflate "
                "the denominator and understate visitor-to-lead conversion."
            )
        elif "event" in visitors_col or "click" in visitors_col or "impression" in visitors_col:
            notes.append(
                f"Top-of-funnel column '{mapping['visitors']}' looks like event/click/impression "
                "counts rather than unique visitors. Interpret top-of-funnel conversion rates accordingly."
            )

    if mapping.get("visitor_id") and mapping.get("visitors"):
        notes.append(
            f"Both '{mapping['visitor_id']}' (ID) and '{mapping['visitors']}' (count) are mapped. "
            "Check that you are not double-counting aggregate traffic alongside row-level IDs."
        )

    if mapping.get("customers") and not mapping.get("visitors"):
        notes.append(
            "No visitors column is mapped, so overall visitor-to-customer conversion cannot be calculated. "
            "Completion rate will use the earliest available mapped stage as the baseline."
        )

    if mapping.get("marketing_cost") and not mapping.get("revenue"):
        notes.append(
            "Revenue is not mapped. ROI and ROAS will be marked unavailable rather than zero."
        )

    if mapping.get("revenue") and not mapping.get("marketing_cost"):
        notes.append(
            "Marketing cost is not mapped. CAC, CPL, ROI, and ROAS will be marked unavailable rather than zero."
        )

    return notes


def build_mapped_dataframe(df: pd.DataFrame, mapping: dict[str, str | None]) -> pd.DataFrame:
    """Return a copy of df renamed/projected to standardized internal field keys.

    Does not alter the original DataFrame. Unmapped optional columns are omitted.
    """
    selected: dict[str, pd.Series] = {}
    for spec in FIELD_SPECS:
        src_col = mapping.get(spec.key)
        if src_col and src_col in df.columns:
            selected[spec.key] = df[src_col].copy()
    return pd.DataFrame(selected, index=df.index.copy())


def find_duplicate_assignments(mapping: dict[str, str | None]) -> list[tuple[str, list[str]]]:
    """Identify source columns accidentally mapped to more than one target field."""
    reverse: dict[str, list[str]] = {}
    for field_key, src_col in mapping.items():
        if src_col:
            reverse.setdefault(src_col, []).append(field_key)
    return [(src, keys) for src, keys in reverse.items() if len(keys) > 1]


def get_available_stages(mapping: dict[str, str | None]) -> list[str]:
    """Return ordered list of funnel stage keys present in the mapping."""
    return [stage for stage in FUNNEL_STAGE_ORDER if mapping.get(stage)]
