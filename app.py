"""Marketing Funnel & Conversion Performance Analysis Dashboard (Future Interns Task 3)."""

from __future__ import annotations

import hashlib
import html
import importlib
import sys
from pathlib import Path

# Anchor project root on sys.path so running `streamlit run path/to/app.py`
# works reliably from any working directory.
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import streamlit as st

st.set_page_config(
    page_title="Marketing Funnel Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)

_MISSING_DEPS: list[str] = []
for _pkg in ("pandas", "numpy", "plotly", "matplotlib", "openpyxl", "xlrd", "reportlab"):
    try:
        importlib.import_module(_pkg)
    except ImportError:
        _MISSING_DEPS.append(_pkg)

if _MISSING_DEPS:
    st.error(
        "Missing required Python package(s): "
        + ", ".join(_MISSING_DEPS)
        + ". Install dependencies with `pip install -r requirements.txt` and restart the app."
    )
    st.stop()

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


# Reload local helper modules in dependency order if any file changed on disk
# while Streamlit stayed running (prevents stale sys.modules ImportErrors).
_LOCAL_MODULE_ORDER = (
    "modules.column_mapping",
    "modules.data_loader",
    "modules.data_cleaning",
    "modules.data_validation",
    "modules.funnel_analysis",
    "modules.channel_analysis",
    "modules.trend_analysis",
    "modules.recommendation_engine",
    "modules.report_generator",
)

# Persist file mtimes across Streamlit reruns via a process-level dict attached to sys
_MTIME_REGISTRY: dict[str, float] = getattr(sys, "_future_ds03_module_mtimes", {})
if not hasattr(sys, "_future_ds03_module_mtimes"):
    sys._future_ds03_module_mtimes = _MTIME_REGISTRY  # type: ignore[attr-defined]


def _ensure_fresh_local_modules() -> bool:
    """Reload changed local modules in strict dependency order; returns True if reloaded."""
    changed = False
    for mod_name in _LOCAL_MODULE_ORDER:
        rel_path = BASE_DIR / (mod_name.replace(".", "/") + ".py")
        if not rel_path.exists():
            continue
        mtime = rel_path.stat().st_mtime
        prev_mtime = _MTIME_REGISTRY.get(mod_name)
        if mod_name in sys.modules and prev_mtime is not None and mtime > prev_mtime:
            changed = True
            break

    # Also detect a stale cached module loaded before this guard existed (e.g., missing new exports)
    if not changed:
        expected_symbols = {
            "modules.channel_analysis": ("analyze_channels", "analyze_campaigns"),
            "modules.trend_analysis": ("compute_trends", "compute_trends_by_channel"),
            "modules.report_generator": ("generate_pdf_report", "generate_excel_report"),
        }
        for mod_name, symbols in expected_symbols.items():
            mod = sys.modules.get(mod_name)
            if mod is not None and any(not hasattr(mod, sym) for sym in symbols):
                changed = True
                break

    if changed:
        for mod_name in _LOCAL_MODULE_ORDER:
            mod = sys.modules.get(mod_name)
            if mod is not None:
                importlib.reload(mod)
        st.cache_data.clear()
        # Reset dataclass instances that may reference pre-reload class definitions
        st.session_state.pop("cleaning_options", None)

    for mod_name in _LOCAL_MODULE_ORDER:
        rel_path = BASE_DIR / (mod_name.replace(".", "/") + ".py")
        if rel_path.exists():
            _MTIME_REGISTRY[mod_name] = rel_path.stat().st_mtime
    return changed


_ensure_fresh_local_modules()

from modules.channel_analysis import ChannelAnalysisResult, analyze_campaigns, analyze_channels
from modules.column_mapping import (
    FIELD_SPECS,
    FUNNEL_STAGE_ORDER,
    get_available_stages,
    get_stage_display_name,
    suggest_column_mapping,
)
from modules.data_cleaning import CleaningOptions, CleaningResult, clean_dataset
from modules.data_loader import DataLoadError, list_excel_sheets, load_dataset, load_sample_dataset
from modules.data_validation import ValidationReport, validate_dataset
from modules.funnel_analysis import FunnelSummary, compute_funnel_summary
from modules.recommendation_engine import Recommendation, generate_recommendations
from modules.report_generator import (
    generate_cleaned_csv_bytes,
    generate_excel_report,
    generate_pdf_report,
    generate_summary_text,
)
from modules.trend_analysis import compute_trends, compute_trends_by_channel, summarize_period_change


CSS_PATH = BASE_DIR / "assets" / "styles.css"

PAGES = [
    "Overview",
    "Funnel Analysis",
    "Channel Analysis",
    "Trend Analysis",
    "Business Insights",
    "Data Quality",
]

PALETTE = {
    "navy": "#0F1C2E",
    "blue": "#2563EB",
    "blue_light": "#60A5FA",
    "purple": "#6D28D9",
    "purple_light": "#8B5CF6",
    "teal": "#0F766E",
    "amber": "#D97706",
    "red": "#DC2626",
    "slate": "#64748B",
    "grid": "#E6ECF5",
}

CHANNEL_COLORS = [
    "#2563EB",
    "#6D28D9",
    "#0F766E",
    "#3B82F6",
    "#8B5CF6",
    "#475569",
    "#D97706",
]


def _load_styles() -> None:
    if CSS_PATH.exists():
        st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def _fmt_int(val: float | None) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{val:,.0f}"


def _fmt_pct(val: float | None, decimals: int = 2) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{val:.{decimals}f}%"


def _fmt_currency(val: float | None, compact: bool = False) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    if compact and abs(val) >= 1_000_000:
        return f"${val / 1_000_000:,.2f}M"
    if compact and abs(val) >= 10_000:
        return f"${val / 1_000:,.1f}K"
    return f"${val:,.2f}"


def _render_header(title: str, subtitle: str, source_label: str, row_count: int) -> None:
    st.markdown(
        f"""
        <div class="page-header">
            <div>
                <h1>{html.escape(title)}</h1>
                <div class="page-subtitle">{html.escape(subtitle)}</div>
            </div>
            <div class="source-pill">{html.escape(source_label)} &middot; {row_count:,} filtered rows</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_kpi_card(label: str, value: str, note: str = "", accent: str = "blue") -> str:
    cls = {
        "blue": "kpi-card",
        "purple": "kpi-card accent-purple",
        "navy": "kpi-card accent-navy",
        "muted": "kpi-card accent-muted",
    }.get(accent, "kpi-card")
    note_html = f'<div class="kpi-note">{html.escape(note)}</div>' if note else ""
    return (
        f'<div class="{cls}">'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f"{note_html}"
        "</div>"
    )


def _style_plotly(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=16, r=28, t=58, b=22),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#1E293B"),
        title=dict(font=dict(size=14, color="#0F1C2E"), x=0.01, xanchor="left", y=0.96, yanchor="top"),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0.0, font=dict(size=11)),
        xaxis=dict(gridcolor=PALETTE["grid"], linecolor="#CBD5E1", zeroline=False),
        yaxis=dict(gridcolor=PALETTE["grid"], linecolor="#CBD5E1", zeroline=False),
    )
    return fig


def _source_badge_label(meta: dict) -> str:
    label = meta["filename"]
    if meta.get("sheet_name") not in (None, 0):
        label = f"{label} ({meta['sheet_name']})"
    return label


def _filter_state_fingerprint(
    dataset_key: str,
    mapping: dict[str, str | None],
    cleaning_options: CleaningOptions,
    filter_summary: dict[str, str],
    filtered_rows: int,
) -> str:
    raw = repr((dataset_key, sorted(mapping.items()), cleaning_options, sorted(filter_summary.items()), filtered_rows))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


@st.cache_data(show_spinner=False, max_entries=12)
def _build_cached_exports(
    cache_key: str,
    _filtered_df: pd.DataFrame,
    _funnel: FunnelSummary,
    _channel_result: ChannelAnalysisResult,
    _campaign_df: pd.DataFrame,
    _recommendations: list[Recommendation],
    _cleaning_result: CleaningResult,
    filter_summary: dict[str, str],
    dataset_name: str,
) -> dict[str, bytes | str | None]:
    """Generate CSV, TXT, XLSX, and PDF exports once per unique filter/data state."""
    out: dict[str, bytes | str | None] = {"csv": None, "txt": None, "xlsx": None, "pdf": None, "error": None}
    errors: list[str] = []
    try:
        out["csv"] = generate_cleaned_csv_bytes(_filtered_df)
    except Exception as exc:
        errors.append(f"CSV: {exc}")
    try:
        out["txt"] = generate_summary_text(
            funnel=_funnel,
            channel_result=_channel_result,
            recommendations=_recommendations,
            cleaning_result=_cleaning_result,
            filter_summary=filter_summary,
            dataset_name=dataset_name,
        ).encode("utf-8")
    except Exception as exc:
        errors.append(f"Summary: {exc}")
    try:
        out["xlsx"] = generate_excel_report(
            filtered_df=_filtered_df,
            funnel=_funnel,
            channel_result=_channel_result,
            campaign_df=_campaign_df,
            recommendations=_recommendations,
            cleaning_result=_cleaning_result,
            filter_summary=filter_summary,
            dataset_name=dataset_name,
        )
    except Exception as exc:
        errors.append(f"Excel: {exc}")
    try:
        out["pdf"] = generate_pdf_report(
            funnel=_funnel,
            channel_result=_channel_result,
            recommendations=_recommendations,
            cleaning_result=_cleaning_result,
            filter_summary=filter_summary,
            dataset_name=dataset_name,
        )
    except Exception as exc:
        errors.append(f"PDF: {exc}")

    if errors:
        out["error"] = " | ".join(errors)
    return out
def _init_state() -> None:
    if "source_mode" not in st.session_state:
        st.session_state["source_mode"] = "sample"
    if "dataset_key" not in st.session_state:
        st.session_state["dataset_key"] = None
    if "raw_df" not in st.session_state:
        st.session_state["raw_df"] = None
    if "file_meta" not in st.session_state:
        st.session_state["file_meta"] = None
    if "col_mapping" not in st.session_state:
        st.session_state["col_mapping"] = {}
    if "show_mapping_panel" not in st.session_state:
        st.session_state["show_mapping_panel"] = False
    if "cleaning_options" not in st.session_state:
        st.session_state["cleaning_options"] = CleaningOptions()
    if "uploader_version" not in st.session_state:
        st.session_state["uploader_version"] = 0
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = PAGES[0]


def _set_active_dataset(raw_df: pd.DataFrame, meta: dict, dataset_key: str, open_mapper: bool) -> None:
    st.session_state["raw_df"] = raw_df
    st.session_state["file_meta"] = meta
    st.session_state["dataset_key"] = dataset_key
    st.session_state["col_mapping"] = suggest_column_mapping(list(raw_df.columns))
    st.session_state["show_mapping_panel"] = open_mapper
    # Clear old filter widget states so new dataset ranges load cleanly
    for k in ("filter_date_range", "filter_channels", "filter_campaigns", "filter_stages"):
        st.session_state.pop(k, None)


def _reset_filters() -> None:
    for k in ("filter_date_range", "filter_channels", "filter_campaigns", "filter_stages"):
        st.session_state.pop(k, None)


def _render_sidebar_source_controls() -> None:
    st.sidebar.markdown('<div class="sidebar-section-label">Data Source</div>', unsafe_allow_html=True)
    mode = st.sidebar.radio(
        "Dataset source",
        options=["Sample dataset", "Upload file"],
        index=0 if st.session_state["source_mode"] == "sample" else 1,
        label_visibility="collapsed",
        key="source_radio",
    )

    if mode == "Sample dataset":
        st.session_state["source_mode"] = "sample"
        if st.session_state["dataset_key"] != "sample_marketing_data":
            try:
                sample_df, meta = load_sample_dataset()
                _set_active_dataset(sample_df, meta, "sample_marketing_data", open_mapper=False)
            except DataLoadError as exc:
                st.error(f"Could not load sample dataset: {exc}")
                st.stop()
    else:
        st.session_state["source_mode"] = "upload"
        uploaded = st.sidebar.file_uploader(
            "CSV, XLSX, or XLS",
            type=["csv", "xlsx", "xls"],
            key=f"file_uploader_{st.session_state['uploader_version']}",
            help="Original uploaded files are never modified or overwritten.",
        )
        if uploaded is not None:
            file_bytes = uploaded.getvalue()
            sheet_name: str | int = 0
            try:
                sheets = list_excel_sheets(file_bytes, uploaded.name)
                if len(sheets) > 1:
                    sheet_name = st.sidebar.selectbox("Worksheet", options=sheets, key="excel_sheet_select")
                content_hash = hashlib.sha256(file_bytes).hexdigest()[:16]
                new_key = f"{uploaded.name}:{content_hash}:{sheet_name}"
                if st.session_state["dataset_key"] != new_key:
                    df_up, meta = load_dataset(file_bytes, filename=uploaded.name, sheet_name=sheet_name)
                    _set_active_dataset(df_up, meta, new_key, open_mapper=True)
            except DataLoadError as exc:
                st.sidebar.error(str(exc))
                st.error(f"Upload failed: {exc}")
                if st.session_state["raw_df"] is None:
                    st.stop()
        elif st.session_state["raw_df"] is None or st.session_state["dataset_key"] == "sample_marketing_data":
            st.info("Upload a CSV, XLSX, or XLS file from the sidebar to begin, or switch back to the sample dataset.")
            st.stop()

    col_a, col_b = st.sidebar.columns(2)
    with col_a:
        if st.button("Map cols", width="stretch", help="Review or adjust column mapping"):
            st.session_state["show_mapping_panel"] = not st.session_state["show_mapping_panel"]
    with col_b:
        if st.button("New upload", width="stretch", help="Upload another dataset"):
            st.session_state["uploader_version"] += 1
            st.session_state["source_mode"] = "upload"
            st.session_state["raw_df"] = None
            st.session_state["dataset_key"] = None
            st.rerun()


def _render_column_mapping_panel(raw_df: pd.DataFrame, meta: dict) -> None:
    """Allow users to inspect the raw dataset preview and customize column mappings."""
    with st.expander("Dataset preview & column mapping", expanded=st.session_state["show_mapping_panel"]):
        st.caption(
            f"Loaded **{meta['filename']}** ({meta['format']}, {meta['raw_rows']:,} rows, {meta['raw_columns']} columns). "
            "Map your columns to the standard fields below. Leave optional fields as '— Not mapped —'."
        )

        st.dataframe(raw_df.head(8), width="stretch", hide_index=True)

        options = [None] + list(raw_df.columns)
        def _fmt_opt(x: str | None) -> str:
            return "— Not mapped —" if x is None else x

        current = dict(st.session_state["col_mapping"])
        groups = ["Dimensions & IDs", "Funnel Stages", "Financial Metrics"]
        updated: dict[str, str | None] = {}

        with st.form("mapping_form"):
            for grp in groups:
                st.markdown(f"**{grp}**")
                specs = [s for s in FIELD_SPECS if s.group == grp]
                cols = st.columns(3)
                for idx, spec in enumerate(specs):
                    cur_val = current.get(spec.key)
                    sel_idx = options.index(cur_val) if cur_val in options else 0
                    with cols[idx % 3]:
                        updated[spec.key] = st.selectbox(
                            spec.label,
                            options=options,
                            index=sel_idx,
                            format_func=_fmt_opt,
                            help=spec.description,
                            key=f"map_{spec.key}_{st.session_state['dataset_key']}",
                        )

            c1, c2, _ = st.columns([1.2, 1.4, 3])
            with c1:
                applied = st.form_submit_button("Apply mapping", type="primary", width="stretch")
            with c2:
                auto_reset = st.form_submit_button("Auto-detect again", width="stretch")

        if applied:
            st.session_state["col_mapping"] = updated
            st.session_state["show_mapping_panel"] = False
            _reset_filters()
            st.rerun()
        if auto_reset:
            st.session_state["col_mapping"] = suggest_column_mapping(list(raw_df.columns))
            _reset_filters()
            st.rerun()


def _apply_filters(
    cleaned_df: pd.DataFrame,
    mapping: dict[str, str | None],
) -> tuple[pd.DataFrame, list[str] | None, dict[str, str]]:
    """Render sidebar filters and return (filtered_df, selected_stages, filter_summary)."""
    st.sidebar.markdown('<div class="sidebar-section-label">Filters</div>', unsafe_allow_html=True)
    filtered = cleaned_df.copy()
    summary: dict[str, str] = {}

    # Date range filter
    if "date" in filtered.columns and filtered["date"].notna().any():
        valid_dates = filtered["date"].dropna()
        min_d = valid_dates.min().date()
        max_d = valid_dates.max().date()
        selected_dates = st.sidebar.date_input(
            "Date range",
            value=(min_d, max_d),
            min_value=min_d,
            max_value=max_d,
            key="filter_date_range",
        )
        if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2:
            start_d, end_d = selected_dates
            filtered = filtered[
                filtered["date"].notna()
                & (filtered["date"].dt.date >= start_d)
                & (filtered["date"].dt.date <= end_d)
            ]
            summary["Date Range"] = f"{start_d} to {end_d}"
        elif isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 1:
            start_d = selected_dates[0]
            filtered = filtered[filtered["date"].notna() & (filtered["date"].dt.date >= start_d)]
            summary["Date Range"] = f"From {start_d}"
        else:
            summary["Date Range"] = f"{min_d} to {max_d}"
    else:
        summary["Date Range"] = "Not available"

    # Channel filter
    if "channel" in filtered.columns and filtered["channel"].notna().any():
        all_channels = sorted(filtered["channel"].dropna().astype(str).unique().tolist())
        sel_channels = st.sidebar.multiselect(
            "Marketing channel",
            options=all_channels,
            default=all_channels,
            key="filter_channels",
        )
        if sel_channels and len(sel_channels) < len(all_channels):
            filtered = filtered[filtered["channel"].isin(sel_channels)]
            summary["Channels"] = ", ".join(sel_channels)
        elif not sel_channels:
            filtered = filtered.iloc[0:0]
            summary["Channels"] = "None selected"
        else:
            summary["Channels"] = f"All ({len(all_channels)})"
    else:
        summary["Channels"] = "Not available"

    # Campaign filter (scoped to channels selected so user never picks empty combinations by accident)
    if "campaign" in filtered.columns and filtered["campaign"].notna().any():
        all_campaigns = sorted(filtered["campaign"].dropna().astype(str).unique().tolist())
        sel_campaigns = st.sidebar.multiselect(
            "Campaign",
            options=all_campaigns,
            default=all_campaigns,
            key="filter_campaigns",
        )
        if sel_campaigns and len(sel_campaigns) < len(all_campaigns):
            filtered = filtered[filtered["campaign"].isin(sel_campaigns)]
            summary["Campaigns"] = ", ".join(sel_campaigns[:4]) + ("..." if len(sel_campaigns) > 4 else "")
        elif not sel_campaigns:
            filtered = filtered.iloc[0:0]
            summary["Campaigns"] = "None selected"
        else:
            summary["Campaigns"] = f"All ({len(all_campaigns)})"
    else:
        summary["Campaigns"] = "Not available"

    # Funnel stage filter
    avail_stages = get_available_stages(mapping)
    selected_stages: list[str] | None = None
    if len(avail_stages) >= 2:
        stage_labels = {k: get_stage_display_name(k, mapping) for k in avail_stages}
        chosen = st.sidebar.multiselect(
            "Funnel stages",
            options=avail_stages,
            default=avail_stages,
            format_func=lambda k: stage_labels[k],
            key="filter_stages",
            help="Select at least 2 sequential stages to slice funnel metrics.",
        )
        if len(chosen) >= 2:
            # Maintain canonical stage order
            selected_stages = [s for s in FUNNEL_STAGE_ORDER if s in chosen]
            if len(selected_stages) < len(avail_stages):
                summary["Stages"] = " -> ".join(stage_labels[s] for s in selected_stages)
            else:
                summary["Stages"] = "All mapped stages"
        else:
            summary["Stages"] = "All mapped stages (min 2 needed)"
            if len(chosen) == 1:
                st.sidebar.caption("Keep at least 2 stages selected to compute conversion rates.")

    st.sidebar.button("Reset filters", on_click=_reset_filters, width="stretch")
    return filtered, selected_stages, summary


def _render_sidebar_exports(
    cache_key: str,
    filtered_df: pd.DataFrame,
    funnel: FunnelSummary,
    channel_result: ChannelAnalysisResult,
    campaign_df: pd.DataFrame,
    recommendations: list[Recommendation],
    cleaning_result: CleaningResult,
    filter_summary: dict[str, str],
    dataset_name: str,
) -> None:
    st.sidebar.markdown('<div class="sidebar-section-label">Exports (Filtered)</div>', unsafe_allow_html=True)

    exports = _build_cached_exports(
        cache_key=cache_key,
        _filtered_df=filtered_df,
        _funnel=funnel,
        _channel_result=channel_result,
        _campaign_df=campaign_df,
        _recommendations=recommendations,
        _cleaning_result=cleaning_result,
        filter_summary=filter_summary,
        dataset_name=dataset_name,
    )

    if exports["csv"] is not None:
        st.sidebar.download_button(
            label="Cleaned CSV",
            data=exports["csv"],
            file_name="cleaned_marketing_funnel.csv",
            mime="text/csv",
            width="stretch",
        )
    if exports["xlsx"] is not None:
        st.sidebar.download_button(
            label="Excel workbook (.xlsx)",
            data=exports["xlsx"],
            file_name="marketing_funnel_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )
    if exports["txt"] is not None:
        st.sidebar.download_button(
            label="Analytical summary (.txt)",
            data=exports["txt"],
            file_name="funnel_analysis_summary.txt",
            mime="text/plain",
            width="stretch",
        )
    if exports["pdf"] is not None:
        st.sidebar.download_button(
            label="Executive PDF report",
            data=exports["pdf"],
            file_name="marketing_funnel_report.pdf",
            mime="application/pdf",
            width="stretch",
        )
    if exports.get("error"):
        st.sidebar.warning(f"Some exports unavailable: {exports['error']}")


def _page_overview(
    funnel: FunnelSummary,
    channel_result: ChannelAnalysisResult,
    trend_df: pd.DataFrame,
    meta: dict,
    filtered_rows: int,
) -> None:
    _render_header(
        "Executive Overview",
        "Key acquisition, funnel conversion, and revenue efficiency metrics for the active selection.",
        _source_badge_label(meta),
        filtered_rows,
    )

    # Row 1: Funnel volume + conversion rate
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(_render_kpi_card("Total Visitors", _fmt_int(funnel.total_visitors), "Top-of-funnel volume", "blue"), unsafe_allow_html=True)
    with c2:
        v2l_note = ""
        if funnel.total_visitors and funnel.total_leads is not None and funnel.total_visitors > 0:
            v2l_note = f"{funnel.total_leads / funnel.total_visitors * 100:.2f}% of visitors"
        st.markdown(_render_kpi_card("Total Leads", _fmt_int(funnel.total_leads), v2l_note, "blue"), unsafe_allow_html=True)
    with c3:
        mql_note = ""
        if funnel.total_leads and funnel.total_qualified_leads is not None and funnel.total_leads > 0:
            mql_note = f"{funnel.total_qualified_leads / funnel.total_leads * 100:.1f}% of leads"
        st.markdown(_render_kpi_card("Qualified Leads", _fmt_int(funnel.total_qualified_leads), mql_note, "purple"), unsafe_allow_html=True)
    with c4:
        cust_note = ""
        if funnel.total_leads and funnel.total_customers is not None and funnel.total_leads > 0:
            cust_note = f"{funnel.total_customers / funnel.total_leads * 100:.2f}% of leads"
        st.markdown(_render_kpi_card("Customers", _fmt_int(funnel.total_customers), cust_note, "purple"), unsafe_allow_html=True)
    with c5:
        if funnel.overall_conversion_rate is not None:
            cr_label, cr_val, cr_note = "Overall CR", _fmt_pct(funnel.overall_conversion_rate), "Customers / Visitors"
        else:
            cr_label = "Completion Rate"
            cr_val = _fmt_pct(funnel.funnel_completion_rate)
            cr_note = f"{funnel.first_stage_label} to {funnel.last_stage_label}" if funnel.first_stage_label else ""
        st.markdown(_render_kpi_card(cr_label, cr_val, cr_note, "navy"), unsafe_allow_html=True)

    # Row 2: Financials (clearly distinguishing unavailable from zero)
    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        val = _fmt_currency(funnel.total_marketing_cost, compact=True) if funnel.cost_available else "Unavailable"
        note = "Reported campaign spend" if funnel.cost_available else "Cost column not mapped"
        st.markdown(_render_kpi_card("Marketing Expenditure", val, note, "navy" if funnel.cost_available else "muted"), unsafe_allow_html=True)
    with f2:
        val = _fmt_currency(funnel.total_revenue, compact=True) if funnel.revenue_available else "Unavailable"
        note = "Attributed customer revenue" if funnel.revenue_available else "Revenue column not mapped"
        st.markdown(_render_kpi_card("Total Revenue", val, note, "navy" if funnel.revenue_available else "muted"), unsafe_allow_html=True)
    with f3:
        val = _fmt_currency(funnel.overall_cac) if funnel.overall_cac is not None else "Unavailable"
        note = "Blended spend / customers" if funnel.overall_cac is not None else "Requires spend & customers > 0"
        st.markdown(_render_kpi_card("Blended CAC", val, note, "blue" if funnel.overall_cac is not None else "muted"), unsafe_allow_html=True)
    with f4:
        val = _fmt_pct(funnel.overall_roi_pct, decimals=1) if funnel.overall_roi_pct is not None else "Unavailable"
        note = f"ROAS: {funnel.overall_roas:.2f}x" if funnel.overall_roas is not None else "Requires spend > 0 & revenue"
        st.markdown(_render_kpi_card("Blended ROI", val, note, "purple" if funnel.overall_roi_pct is not None else "muted"), unsafe_allow_html=True)

    if funnel.warnings:
        for w in funnel.warnings[:2]:
            st.warning(w)

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    left, right = st.columns([1.08, 1.0])

    with left:
        if funnel.valid and not funnel.stage_table.empty:
            fig = go.Figure(
                go.Funnel(
                    y=funnel.stage_table["Stage"],
                    x=funnel.stage_table["Count"],
                    textposition="auto",
                    textinfo="value+percent initial",
                    constraintext="outside",
                    marker=dict(color=["#1D4ED8", "#2563EB", "#4361EE", "#5B4AE3", "#6D28D9", "#4C1D95"][: len(funnel.stage_table)]),
                    hovertemplate="<b>%{y}</b><br>Count: %{x:,.0f}<br>% of first stage: %{percentInitial:.2%}<extra></extra>",
                )
            )
            fig.update_layout(title="Funnel Stage Progression")
            _style_plotly(fig, height=345)
            fig.update_layout(margin=dict(l=16, r=52, t=54, b=20))
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("Funnel visualization requires at least two mapped stages with valid data.")

    with right:
        if channel_result.available and not channel_result.table.empty:
            ct = channel_result.table.copy()
            metric_col = "customers" if "customers" in ct.columns and ct["customers"].notna().any() else (
                "leads" if "leads" in ct.columns else None
            )
            if metric_col:
                ct = ct.sort_values(metric_col, ascending=True)
                fig_ch = px.bar(
                    ct,
                    x=metric_col,
                    y="Channel",
                    orientation="h",
                    title=f"Contribution by Channel ({metric_col.title()})",
                    color="Lead-to-Customer (%)" if "Lead-to-Customer (%)" in ct.columns and ct["Lead-to-Customer (%)"].notna().any() else None,
                    color_continuous_scale=["#93C5FD", "#2563EB", "#6D28D9"],
                    text_auto=",.0f",
                )
                fig_ch.update_traces(textposition="outside", cliponaxis=False)
                _style_plotly(fig_ch, height=345)
                max_ch = float(ct[metric_col].max()) if ct[metric_col].notna().any() else 1.0
                fig_ch.update_layout(
                    xaxis_title=metric_col.title(),
                    yaxis_title="",
                    xaxis=dict(range=[0, max_ch * 1.24]),
                    coloraxis_colorbar=dict(title="L2C %", thickness=12, len=0.72),
                )
                st.plotly_chart(fig_ch, width="stretch")
        else:
            st.info("Map a Marketing Channel column to compare channel contribution.")

    # Compact monthly trend strip
    if not trend_df.empty and "leads" in trend_df.columns:
        fig_t = go.Figure()
        fig_t.add_trace(
            go.Scatter(
                x=trend_df["date"],
                y=trend_df["leads"],
                name="Leads",
                mode="lines+markers",
                line=dict(color=PALETTE["blue"], width=2.4),
                marker=dict(size=6),
            )
        )
        if "customers" in trend_df.columns:
            fig_t.add_trace(
                go.Scatter(
                    x=trend_df["date"],
                    y=trend_df["customers"],
                    name="Customers",
                    mode="lines+markers",
                    line=dict(color=PALETTE["purple"], width=2.4),
                    marker=dict(size=6),
                    yaxis="y2",
                )
            )
            fig_t.update_layout(
                yaxis2=dict(
                    title="Customers",
                    overlaying="y",
                    side="right",
                    showgrid=False,
                )
            )
        fig_t.update_layout(title="Monthly Leads & Customer Acquisition Trend", yaxis_title="Leads")
        _style_plotly(fig_t, height=280)
        st.plotly_chart(fig_t, width="stretch")


def _page_funnel(funnel: FunnelSummary, meta: dict, filtered_rows: int) -> None:
    _render_header(
        "Funnel Analysis",
        "Stage-by-stage conversion rates, retention, lost users, and bottleneck diagnostics.",
        _source_badge_label(meta),
        filtered_rows,
    )

    if not funnel.valid or funnel.stage_table.empty:
        st.warning("Not enough valid funnel stages are available to compute conversion and drop-off analysis.")
        for w in funnel.warnings:
            st.caption(f"• {w}")
        return

    if funnel.biggest_bottleneck:
        b = funnel.biggest_bottleneck
        drop_detail = (
            f" Highest absolute volume loss: {funnel.largest_user_drop['from_stage']} → "
            f"{funnel.largest_user_drop['to_stage']} ({funnel.largest_user_drop['lost_users']:,.0f} users)."
            if funnel.largest_user_drop
            else ""
        )
        st.markdown(
            f"""
            <div class="callout-banner">
                <div class="callout-label">Biggest Conversion Bottleneck</div>
                <div class="callout-text">
                    <strong>{html.escape(b['from_stage'])} → {html.escape(b['to_stage'])}</strong> drops
                    <strong>{b['drop_off_rate']:.2f}%</strong> of entering volume
                    ({b['lost_users']:,.0f} lost, step conversion {b['conversion_rate']:.2f}%).{html.escape(drop_detail)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    left, right = st.columns([1.15, 1.0])
    with left:
        fig = go.Figure(
            go.Funnel(
                y=funnel.stage_table["Stage"],
                x=funnel.stage_table["Count"],
                textposition="auto",
                textinfo="value+percent previous+percent initial",
                constraintext="outside",
                marker=dict(color=["#1D4ED8", "#2563EB", "#4361EE", "#5B4AE3", "#6D28D9", "#4C1D95"][: len(funnel.stage_table)]),
            )
        )
        fig.update_layout(title="Interactive Conversion Funnel")
        _style_plotly(fig, height=390)
        fig.update_layout(margin=dict(l=16, r=58, t=54, b=22))
        st.plotly_chart(fig, width="stretch")

    with right:
        transitions = funnel.stage_table.iloc[1:].copy()
        if not transitions.empty:
            transitions["Transition"] = (
                funnel.stage_table["Stage"].iloc[:-1].values + " → " + transitions["Stage"].values
            )
            bar_colors = [
                PALETTE["red"] if (
                    funnel.biggest_bottleneck
                    and row["stage_key"] == funnel.biggest_bottleneck["to_stage_key"]
                ) else PALETTE["blue"]
                for _, row in transitions.iterrows()
            ]
            fig_drop = go.Figure()
            fig_drop.add_trace(
                go.Bar(
                    x=transitions["Transition"],
                    y=transitions["Drop-off Rate (%)"],
                    name="Drop-off Rate (%)",
                    marker_color=bar_colors,
                    text=[f"{v:.1f}%" if pd.notna(v) else "N/A" for v in transitions["Drop-off Rate (%)"]],
                    textposition="outside",
                )
            )
            fig_drop.update_layout(
                title="Stage-to-Stage Drop-off Rate (%)",
                yaxis_title="Drop-off (%)",
                xaxis_tickangle=-18,
            )
            _style_plotly(fig_drop, height=390)
            st.plotly_chart(fig_drop, width="stretch")

    st.subheader("Funnel Performance Summary")
    display_cols = [
        "Stage",
        "Count",
        "Previous Count",
        "Lost Users",
        "Stage Conversion (%)",
        "Drop-off Rate (%)",
        "Stage Retention (%)",
        "Cumulative Conversion (%)",
    ]
    st.dataframe(
        funnel.stage_table[display_cols].style.format(
            {
                "Count": "{:,.0f}",
                "Previous Count": lambda x: "—" if pd.isna(x) else f"{x:,.0f}",
                "Lost Users": lambda x: "—" if pd.isna(x) else f"{x:,.0f}",
                "Stage Conversion (%)": lambda x: "N/A" if pd.isna(x) else f"{x:.2f}%",
                "Drop-off Rate (%)": lambda x: "N/A" if pd.isna(x) else f"{x:.2f}%",
                "Stage Retention (%)": lambda x: "N/A" if pd.isna(x) else f"{x:.2f}%",
                "Cumulative Conversion (%)": lambda x: "N/A" if pd.isna(x) else f"{x:.2f}%",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    with st.expander("Formulas & population assumptions"):
        st.markdown(
            "- **Stage conversion rate** = `Current stage / Previous stage × 100`\n"
            "- **Drop-off rate** = `(Previous stage − Current stage) / Previous stage × 100`\n"
            "- **Stage retention rate** = `Current stage / Previous stage × 100` (step retention)\n"
            "- **Overall conversion rate** = `Customers / Visitors × 100` (computed only when both exist)\n"
            "- Zero denominators return `N/A` rather than `0%` or infinity."
        )
        for a in funnel.assumptions:
            st.caption(f"• {a}")
        for w in funnel.warnings:
            st.warning(w)


def _page_channels(
    channel_result: ChannelAnalysisResult,
    campaign_df: pd.DataFrame,
    meta: dict,
    filtered_rows: int,
) -> None:
    _render_header(
        "Channel Analysis",
        "Compare lead volume, conversion efficiency, acquisition cost, revenue, and campaign drill-downs.",
        _source_badge_label(meta),
        filtered_rows,
    )

    if not channel_result.available or channel_result.table.empty:
        st.info("Map a Marketing Channel column to unlock channel-level performance comparisons.")
        return

    hl = channel_result.highlights
    cards = [
        ("Best Performing", hl.get("best_performing"), lambda d: f"{_fmt_int(d.get('customers'))} customers" if d.get("customers") is not None else f"{_fmt_int(d.get('leads'))} leads"),
        ("Lowest Performing", hl.get("lowest_performing"), lambda d: f"{d.get('l2c'):.2f}% L2C" if d.get("l2c") is not None else f"{_fmt_int(d.get('customers') or d.get('leads'))} {d.get('metric', '')}"),
        ("Best Efficiency", hl.get("best_efficiency"), lambda d: f"{d['l2c']:.2f}% Lead-to-Customer" if d.get("l2c") is not None else "N/A"),
        ("Highest CAC", hl.get("highest_cac"), lambda d: f"{_fmt_currency(d['cac'])} / customer"),
    ]
    cols = st.columns(4)
    for col, (tag, data, fmt_fn) in zip(cols, cards):
        with col:
            if data:
                st.markdown(
                    f"""
                    <div class="highlight-card">
                        <div class="hl-tag">{html.escape(tag)}</div>
                        <div class="hl-name">{html.escape(str(data['channel']))}</div>
                        <div class="hl-metric">{html.escape(fmt_fn(data))}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="highlight-card">
                        <div class="hl-tag">{html.escape(tag)}</div>
                        <div class="hl-name">Unavailable</div>
                        <div class="hl-metric">Required metric not in dataset</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    if channel_result.lead_waste_channels:
        names = ", ".join(item["channel"] for item in channel_result.lead_waste_channels)
        st.markdown(
            f"""
            <div class="callout-banner" style="margin-top:0.8rem">
                <div class="callout-label">High Leads, Low Conversion Flag</div>
                <div class="callout-text">
                    <strong>{html.escape(names)}</strong> generate(s) above-median lead volume while converting
                    well below the portfolio average lead-to-customer rate. Review targeting and lead quality before scaling spend.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    ct = channel_result.table.copy()
    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    tab_summary, tab_campaigns, tab_matrix = st.tabs(
        ["Channel Performance", "Campaign Drill-Down", "Volume vs. Efficiency"]
    )

    with tab_summary:
        r1c1, r1c2 = st.columns(2)
        with r1c1:
            if "leads" in ct.columns and "customers" in ct.columns:
                fig_lc = go.Figure()
                fig_lc.add_trace(go.Bar(x=ct["Channel"], y=ct["leads"], name="Leads", marker_color=PALETTE["blue"]))
                fig_lc.add_trace(go.Bar(x=ct["Channel"], y=ct["customers"], name="Customers", marker_color=PALETTE["purple"]))
                fig_lc.update_layout(title="Leads vs. Customers by Channel", barmode="group", yaxis_title="Count")
                _style_plotly(fig_lc, height=340)
                st.plotly_chart(fig_lc, width="stretch")
            elif "leads" in ct.columns:
                fig_l = px.bar(ct, x="Channel", y="leads", title="Leads by Channel", color_discrete_sequence=[PALETTE["blue"]])
                _style_plotly(fig_l, height=340)
                st.plotly_chart(fig_l, width="stretch")

        with r1c2:
            if "Lead-to-Customer (%)" in ct.columns and ct["Lead-to-Customer (%)"].notna().any():
                cr_df = ct.dropna(subset=["Lead-to-Customer (%)"]).sort_values("Lead-to-Customer (%)", ascending=True)
                fig_cr = px.bar(
                    cr_df,
                    x="Lead-to-Customer (%)",
                    y="Channel",
                    orientation="h",
                    title="Lead-to-Customer Conversion Rate (%)",
                    color_discrete_sequence=[PALETTE["purple"]],
                    text=[f"{v:.2f}%" for v in cr_df["Lead-to-Customer (%)"]],
                )
                fig_cr.update_traces(textposition="outside", cliponaxis=False)
                _style_plotly(fig_cr, height=340)
                max_cr = float(cr_df["Lead-to-Customer (%)"].max()) if not cr_df.empty else 10.0
                fig_cr.update_layout(
                    yaxis_title="",
                    xaxis=dict(range=[0, max_cr * 1.25]),
                    margin=dict(l=16, r=42, t=58, b=22),
                )
                st.plotly_chart(fig_cr, width="stretch")
            else:
                st.info("Lead-to-Customer conversion requires both Leads and Customers columns.")

        if channel_result.cost_available or channel_result.revenue_available:
            r2c1, r2c2 = st.columns(2)
            with r2c1:
                if channel_result.cost_available and ct["CAC"].notna().any():
                    cac_df = ct[ct["CAC"].notna()].sort_values("CAC", ascending=False)
                    fig_cac = go.Figure()
                    fig_cac.add_trace(
                        go.Bar(
                            x=cac_df["Channel"],
                            y=cac_df["CAC"],
                            name="CAC ($)",
                            marker_color=PALETTE["blue"],
                            text=[f"${v:,.0f}" for v in cac_df["CAC"]],
                            textposition="outside",
                        )
                    )
                    fig_cac.update_layout(title="Customer Acquisition Cost (CAC) by Channel", yaxis_title="USD per Customer")
                    _style_plotly(fig_cac, height=330)
                    st.plotly_chart(fig_cac, width="stretch")
                elif channel_result.cost_available:
                    cost_df = ct.dropna(subset=["marketing_cost"]).sort_values("marketing_cost", ascending=False)
                    fig_cost = px.bar(cost_df, x="Channel", y="marketing_cost", title="Marketing Cost by Channel", color_discrete_sequence=[PALETTE["blue"]])
                    _style_plotly(fig_cost, height=330)
                    st.plotly_chart(fig_cost, width="stretch")

            with r2c2:
                if channel_result.cost_available and channel_result.revenue_available:
                    comp = ct.dropna(subset=["marketing_cost", "revenue"], how="all")
                    fig_fin = go.Figure()
                    fig_fin.add_trace(go.Bar(x=comp["Channel"], y=comp["marketing_cost"], name="Marketing Cost", marker_color="#94A3B8"))
                    fig_fin.add_trace(go.Bar(x=comp["Channel"], y=comp["revenue"], name="Revenue", marker_color=PALETTE["purple"]))
                    fig_fin.update_layout(title="Spend vs. Attributed Revenue", barmode="group", yaxis_title="USD")
                    _style_plotly(fig_fin, height=330)
                    st.plotly_chart(fig_fin, width="stretch")
                elif channel_result.revenue_available:
                    rev_df = ct.dropna(subset=["revenue"]).sort_values("revenue", ascending=False)
                    fig_rev = px.bar(rev_df, x="Channel", y="revenue", title="Revenue by Channel", color_discrete_sequence=[PALETTE["purple"]])
                    _style_plotly(fig_rev, height=330)
                    st.plotly_chart(fig_rev, width="stretch")

        st.subheader("Channel Metrics Table")
        ordered_cols = [
            "Channel", "visitors", "leads", "mqls", "sqls", "opportunities", "customers",
            "Lead Share (%)", "Customer Share (%)", "Visitor-to-Lead (%)", "Lead-to-MQL (%)",
            "Lead-to-Customer (%)", "marketing_cost", "CAC", "revenue", "Revenue Share (%)", "ROI (%)",
        ]
        display_cols = [c for c in ordered_cols if c in ct.columns]
        if not channel_result.cost_available:
            display_cols = [c for c in display_cols if c not in ("marketing_cost", "CAC", "ROI (%)")]
        if not channel_result.revenue_available:
            display_cols = [c for c in display_cols if c not in ("revenue", "Revenue Share (%)", "ROI (%)")]

        rename_map = {
            "visitors": "Visitors", "leads": "Leads", "mqls": "MQLs", "sqls": "SQLs",
            "opportunities": "Opportunities", "customers": "Customers",
            "marketing_cost": "Cost ($)", "revenue": "Revenue ($)",
        }
        show_df = ct[display_cols].rename(columns=rename_map)
        fmt_dict = {}
        for col in show_df.columns:
            if col in ("Visitors", "Leads", "MQLs", "SQLs", "Opportunities", "Customers"):
                fmt_dict[col] = lambda x: "N/A" if pd.isna(x) else f"{x:,.0f}"
            elif col in ("Cost ($)", "Revenue ($)", "CAC"):
                fmt_dict[col] = lambda x: "N/A" if pd.isna(x) else f"${x:,.2f}"
            elif col.endswith("(%)"):
                fmt_dict[col] = lambda x: "N/A" if pd.isna(x) else f"{x:.2f}%"
        st.dataframe(show_df.style.format(fmt_dict), width="stretch", hide_index=True)

        for note in channel_result.notes:
            st.caption(f"Note: {note}")

    with tab_campaigns:
        if campaign_df.empty:
            st.info("Map a Campaign column to inspect campaign-level conversion efficiency and CAC.")
        else:
            st.caption("Compare individual campaigns inside each channel to spot winners and high-CAC outliers.")
            plot_col = "CAC" if channel_result.cost_available and campaign_df["CAC"].notna().any() else (
                "Lead-to-Customer (%)" if campaign_df["Lead-to-Customer (%)"].notna().any() else None
            )
            if plot_col:
                c_plot = campaign_df.dropna(subset=[plot_col]).sort_values(plot_col, ascending=True)
                fig_camp = px.bar(
                    c_plot,
                    x=plot_col,
                    y="Campaign",
                    color="Channel" if "Channel" in c_plot.columns else None,
                    orientation="h",
                    title=f"Campaign Comparison by {plot_col}",
                    color_discrete_sequence=CHANNEL_COLORS,
                )
                _style_plotly(fig_camp, height=max(320, min(520, len(c_plot) * 32 + 90)))
                fig_camp.update_layout(yaxis_title="")
                st.plotly_chart(fig_camp, width="stretch")

            camp_rename = {
                "visitors": "Visitors", "leads": "Leads", "mqls": "MQLs", "sqls": "SQLs",
                "opportunities": "Opportunities", "customers": "Customers",
                "marketing_cost": "Cost ($)", "revenue": "Revenue ($)",
            }
            camp_cols = [c for c in campaign_df.columns if not (
                (not channel_result.cost_available and c in ("marketing_cost", "CAC", "ROI (%)"))
                or (not channel_result.revenue_available and c in ("revenue", "ROI (%)"))
            )]
            camp_show = campaign_df[camp_cols].rename(columns=camp_rename)
            c_fmt = {}
            for col in camp_show.columns:
                if col in ("Visitors", "Leads", "MQLs", "SQLs", "Opportunities", "Customers"):
                    c_fmt[col] = lambda x: "N/A" if pd.isna(x) else f"{x:,.0f}"
                elif col in ("Cost ($)", "Revenue ($)", "CAC"):
                    c_fmt[col] = lambda x: "N/A" if pd.isna(x) else f"${x:,.2f}"
                elif col.endswith("(%)"):
                    c_fmt[col] = lambda x: "N/A" if pd.isna(x) else f"{x:.2f}%"
            st.dataframe(camp_show.style.format(c_fmt), width="stretch", hide_index=True)

    with tab_matrix:
        if "leads" in ct.columns and "Lead-to-Customer (%)" in ct.columns:
            m_df = ct.dropna(subset=["leads", "Lead-to-Customer (%)"]).copy()
            if not m_df.empty:
                size_col = "customers" if "customers" in m_df.columns and m_df["customers"].fillna(0).max() > 0 else None
                fig_mx = px.scatter(
                    m_df,
                    x="leads",
                    y="Lead-to-Customer (%)",
                    size=size_col,
                    color="Channel",
                    text="Channel",
                    title="Lead Volume vs. Conversion Efficiency (Bubble = Customers)",
                    color_discrete_sequence=CHANNEL_COLORS,
                    size_max=48,
                )
                fig_mx.update_traces(textposition="top center")
                med_leads = float(m_df["leads"].median())
                avg_l2c = float(m_df["Lead-to-Customer (%)"].mean())
                fig_mx.add_vline(x=med_leads, line_dash="dash", line_color="#94A3B8", opacity=0.7)
                fig_mx.add_hline(y=avg_l2c, line_dash="dash", line_color="#94A3B8", opacity=0.7)
                _style_plotly(fig_mx, height=400)
                fig_mx.update_layout(xaxis_title="Total Leads", yaxis_title="Lead-to-Customer CR (%)", showlegend=False)
                st.plotly_chart(fig_mx, width="stretch")
                st.caption("Top-right: scale winners. Bottom-right: high lead volume with weak conversion (audit quality). Top-left: high efficiency, lower volume.")
            else:
                st.info("Not enough non-null lead and conversion metrics for the matrix plot.")
        else:
            st.info("Need both Leads and Customers columns to build the volume vs. efficiency matrix.")


def _page_trends(filtered_df: pd.DataFrame, meta: dict, filtered_rows: int) -> None:
    _render_header(
        "Trend Analysis",
        "Track daily, weekly, and monthly momentum across lead generation, customers, and conversion rates.",
        _source_badge_label(meta),
        filtered_rows,
    )

    if "date" not in filtered_df.columns or not filtered_df["date"].notna().any():
        st.info("No valid Date column is mapped in the current dataset. Map a Date column to view trends.")
        return

    freq = st.radio("Aggregation granularity", ["Daily", "Weekly", "Monthly"], index=2, horizontal=True)
    trend_df = compute_trends(filtered_df, frequency=freq)

    if trend_df.empty:
        st.warning("No time-series data matches the current filters.")
        return

    # Period-over-period delta strip
    dcols = st.columns(3)
    for col, (metric, label, is_pct) in zip(
        dcols,
        [("leads", "Leads", False), ("customers", "Customers", False), ("Lead-to-Customer (%)", "Lead-to-Customer CR", True)],
    ):
        with col:
            chg = summarize_period_change(trend_df, metric)
            if chg:
                val_txt = f"{chg['current_value']:.2f}%" if is_pct else f"{chg['current_value']:,.0f}"
                sign = "+" if chg["pct_change"] >= 0 else ""
                note = f"{sign}{chg['pct_change']:.1f}% vs {chg['previous_label']}"
                st.markdown(_render_kpi_card(f"Latest {label}", val_txt, note, "blue" if not is_pct else "purple"), unsafe_allow_html=True)
            else:
                st.markdown(_render_kpi_card(f"Latest {label}", "N/A", "Need 2+ periods to compare", "muted"), unsafe_allow_html=True)

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    if "leads" in trend_df.columns:
        fig_l = go.Figure()
        fig_l.add_trace(
            go.Scatter(
                x=trend_df["date"],
                y=trend_df["leads"],
                name="Leads",
                mode="lines+markers" if freq != "Daily" else "lines",
                line=dict(color=PALETTE["blue"], width=2.1 if freq != "Daily" else 1.2),
                opacity=0.85 if freq == "Daily" else 1.0,
            )
        )
        if "Leads Moving Avg" in trend_df.columns:
            win_lbl = "7-day moving avg" if freq == "Daily" else "3-period moving avg"
            fig_l.add_trace(
                go.Scatter(
                    x=trend_df["date"],
                    y=trend_df["Leads Moving Avg"],
                    name=win_lbl,
                    mode="lines",
                    line=dict(color=PALETTE["navy"], width=2.2, dash="dash"),
                )
            )
        fig_l.update_layout(title=f"{freq} Lead Generation Trend", yaxis_title="Leads")
        _style_plotly(fig_l, height=320)
        st.plotly_chart(fig_l, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        if "customers" in trend_df.columns:
            fig_c = px.bar(
                trend_df,
                x="date",
                y="customers",
                title=f"{freq} Customer Acquisition",
                color_discrete_sequence=[PALETTE["purple"]],
            )
            fig_c.update_layout(yaxis_title="Customers", xaxis_title="")
            _style_plotly(fig_c, height=300)
            st.plotly_chart(fig_c, width="stretch")

    with c2:
        cr_options = [c for c in ("Visitor-to-Lead (%)", "Lead-to-MQL (%)", "Lead-to-Customer (%)", "Overall CR (%)") if c in trend_df.columns and trend_df[c].notna().any()]
        if cr_options:
            fig_cr = go.Figure()
            colors_seq = [PALETTE["blue"], PALETTE["purple"], PALETTE["teal"], PALETTE["amber"]]
            for i, col_name in enumerate(cr_options):
                fig_cr.add_trace(
                    go.Scatter(
                        x=trend_df["date"],
                        y=trend_df[col_name],
                        name=col_name.replace(" (%)", ""),
                        mode="lines+markers" if freq == "Monthly" else "lines",
                        line=dict(color=colors_seq[i % len(colors_seq)], width=2.0),
                    )
                )
            fig_cr.update_layout(title=f"{freq} Conversion Rate Trends (%)", yaxis_title="Rate (%)")
            _style_plotly(fig_cr, height=300)
            st.plotly_chart(fig_cr, width="stretch")
        else:
            st.info("Need at least two stages to plot conversion rate trends.")

    if "channel" in filtered_df.columns:
        metric_options = [m for m in ("leads", "customers", "revenue") if m in filtered_df.columns]
        if metric_options:
            split_metric = st.selectbox(
                "Channel trend metric",
                options=metric_options,
                format_func=lambda m: m.title(),
                key="trend_channel_metric",
            )
            ch_trend = compute_trends_by_channel(filtered_df, frequency=freq, metric=split_metric)
            if not ch_trend.empty:
                fig_cht = px.area(
                    ch_trend,
                    x="date",
                    y=split_metric,
                    color="channel",
                    title=f"{freq} {split_metric.title()} by Marketing Channel",
                    color_discrete_sequence=CHANNEL_COLORS,
                )
                fig_cht.update_layout(yaxis_title=split_metric.title(), xaxis_title="", legend_title="")
                _style_plotly(fig_cht, height=320)
                st.plotly_chart(fig_cht, width="stretch")

    with st.expander("View aggregated trend table"):
        show_cols = [c for c in trend_df.columns if c != "date"]
        st.dataframe(trend_df[show_cols], width="stretch", hide_index=True)


def _page_insights(
    recommendations: list[Recommendation],
    funnel: FunnelSummary,
    channel_result: ChannelAnalysisResult,
    meta: dict,
    filtered_rows: int,
) -> None:
    _render_header(
        "Business Insights & Recommendations",
        "Deterministic, metric-backed observations generated directly from your filtered dataset — no external APIs.",
        _source_badge_label(meta),
        filtered_rows,
    )

    # Compact summary counts
    high_cnt = sum(1 for r in recommendations if r.priority == "High")
    med_cnt = sum(1 for r in recommendations if r.priority == "Medium")
    low_cnt = sum(1 for r in recommendations if r.priority == "Low")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(_render_kpi_card("Total Findings", str(len(recommendations)), "Rule-based diagnostics", "navy"), unsafe_allow_html=True)
    with k2:
        st.markdown(_render_kpi_card("High Priority", str(high_cnt), "Immediate friction / waste", "purple"), unsafe_allow_html=True)
    with k3:
        st.markdown(_render_kpi_card("Medium Priority", str(med_cnt), "Targeted optimization", "blue"), unsafe_allow_html=True)
    with k4:
        st.markdown(_render_kpi_card("Growth Opportunities", str(low_cnt), "Channels worth scaling", "muted"), unsafe_allow_html=True)

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    if not recommendations:
        st.success("No major conversion bottlenecks or channel inefficiencies triggered under the active filters.")
        return

    filter_priority = st.multiselect(
        "Filter by priority",
        options=["High", "Medium", "Low"],
        default=["High", "Medium", "Low"],
    )
    shown = [r for r in recommendations if r.priority in filter_priority]

    for rec in shown:
        p_cls = f"priority-{rec.priority.lower()}"
        b_cls = f"badge-{rec.priority.lower()}"
        st.markdown(
            f"""
            <div class="rec-card {p_cls}">
                <div class="rec-header">
                    <div class="rec-title">{html.escape(rec.title)} <span style="font-weight:400; color:#64748B; font-size:0.82rem;">· {html.escape(rec.category)}</span></div>
                    <span class="rec-badge {b_cls}">{html.escape(rec.priority)} priority</span>
                </div>
                <div class="rec-metric-strip"><strong>Supporting metric:</strong> {html.escape(rec.supporting_metric)}</div>
                <div class="rec-grid">
                    <div><strong>Observed problem:</strong> {html.escape(rec.observed_problem)}</div>
                    <div><strong>Possible reason:</strong> {html.escape(rec.possible_reason)}</div>
                    <div><strong>Recommended action:</strong> {html.escape(rec.recommended_action)}</div>
                    <div><strong>Expected business benefit:</strong> {html.escape(rec.expected_benefit)}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.caption(
        "Recommendations intentionally avoid fabricated percentage-lift promises. "
        "Validate changes via controlled A/B tests or cohort holdouts."
    )


def _page_data_quality(
    raw_df: pd.DataFrame,
    validation: ValidationReport,
    cleaning: CleaningResult,
    mapping: dict[str, str | None],
    meta: dict,
    filtered_rows: int,
) -> None:
    _render_header(
        "Data Quality & Audit Log",
        "Inspect validation warnings, column mapping, cleaning operations, and outliers. Original uploaded data is preserved unchanged.",
        _source_badge_label(meta),
        filtered_rows,
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.markdown(_render_kpi_card("Original Rows", f"{cleaning.original_row_count:,}", f"{meta['raw_columns']} raw columns", "navy"), unsafe_allow_html=True)
    with k2:
        st.markdown(_render_kpi_card("Processed Rows", f"{cleaning.processed_row_count:,}", f"{filtered_rows:,} after filters", "blue"), unsafe_allow_html=True)
    with k3:
        st.markdown(_render_kpi_card("Duplicates", f"{cleaning.duplicates_removed:,}", f"{validation.duplicate_row_count:,} detected raw", "purple"), unsafe_allow_html=True)
    with k4:
        st.markdown(_render_kpi_card("Missing Cells", f"{cleaning.missing_values_after:,}", f"Was {cleaning.missing_values_before:,} pre-clean", "muted"), unsafe_allow_html=True)
    with k5:
        invalid_tot = cleaning.invalid_numeric_cells + cleaning.negative_cells_nulled + cleaning.invalid_dates_nulled
        st.markdown(_render_kpi_card("Invalid Values", f"{invalid_tot:,}", f"{validation.warning_count} warnings, {validation.error_count} errors", "purple" if invalid_tot else "blue"), unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="callout-banner info" style="margin-top:0.8rem">
            <div class="callout-label">Detected Dataset Structure · {html.escape(validation.granularity.replace('_', ' ').title())}</div>
            <div class="callout-text">{html.escape(validation.granularity_note)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Validation Issues", "Missing Values", "Cleaning Log & Outliers", "Cleaning Controls", "Column Mapping & Preview"]
    )

    with tab1:
        if not validation.issues:
            st.success("No validation errors or warnings found in the uploaded dataset.")
        else:
            issue_rows = [
                {
                    "Severity": i.severity.upper(),
                    "Category": i.category,
                    "Column": i.column or "—",
                    "Affected": i.affected_count if i.affected_count else "—",
                    "Message": i.message,
                }
                for i in validation.issues
            ]
            st.dataframe(pd.DataFrame(issue_rows), width="stretch", hide_index=True)

    with tab2:
        st.dataframe(validation.missing_summary, width="stretch", hide_index=True)

    with tab3:
        st.markdown("**Cleaning Operations Performed**")
        st.dataframe(pd.DataFrame(cleaning.operations_log), width="stretch", hide_index=True)
        st.markdown("**IQR Outlier Review (Retained, Not Deleted)**")
        if not cleaning.outlier_summary.empty:
            st.dataframe(cleaning.outlier_summary, width="stretch", hide_index=True)
        else:
            st.caption("No significant numeric outliers detected under the 1.5× IQR rule.")

    with tab4:
        st.caption(
            "Adjust how the non-destructive cleaning pipeline treats edge cases. Changes apply to a working copy "
            "and update all pages and exports immediately — the uploaded file is never altered."
        )
        cur_opts: CleaningOptions = st.session_state["cleaning_options"]
        with st.form("cleaning_options_form"):
            oc1, oc2 = st.columns(2)
            with oc1:
                opt_dups = st.checkbox("Remove exact duplicate rows", value=cur_opts.remove_duplicates)
                opt_empty = st.checkbox("Drop completely empty rows", value=cur_opts.drop_empty_rows)
                opt_norm = st.checkbox("Normalize channel names & whitespace", value=cur_opts.normalize_categories)
            with oc2:
                opt_neg = st.checkbox(
                    "Exclude negative numeric values (set to NaN)",
                    value=cur_opts.null_negative_values,
                    help="Uncheck if negative revenue represents legitimate refunds/credits.",
                )
                opt_ch = st.checkbox("Label blank channels as 'Unknown Channel'", value=cur_opts.fill_missing_channel)
                opt_cp = st.checkbox("Label blank campaigns as 'Unspecified'", value=cur_opts.fill_missing_campaign)
            save_opts = st.form_submit_button("Apply cleaning rules", type="primary")
        if save_opts:
            st.session_state["cleaning_options"] = CleaningOptions(
                remove_duplicates=opt_dups,
                drop_empty_rows=opt_empty,
                normalize_categories=opt_norm,
                null_negative_values=opt_neg,
                fill_missing_campaign=opt_cp,
                fill_missing_channel=opt_ch,
            )
            st.rerun()

    with tab5:
        map_rows = [
            {
                "Target Field": spec.label,
                "Source Column": mapping.get(spec.key) or "Not mapped",
                "Group": spec.group,
            }
            for spec in FIELD_SPECS
        ]
        st.dataframe(pd.DataFrame(map_rows), width="stretch", hide_index=True)
        st.markdown("**Original Raw Preview (Unmodified)**")
        st.dataframe(raw_df.head(15), width="stretch", hide_index=True)


def main() -> None:
    _load_styles()
    _init_state()

    # Sidebar brand
    st.sidebar.markdown(
        """
        <div class="sidebar-brand">
            <div class="brand-tag">Future Interns &middot; Task 3</div>
            <div class="brand-title">Marketing Funnel Analytics</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.sidebar.radio("Navigation", PAGES, label_visibility="collapsed", key="nav_page")
    _render_sidebar_source_controls()

    raw_df = st.session_state["raw_df"]
    meta = st.session_state["file_meta"]
    if raw_df is None or meta is None:
        st.stop()

    # Preview & column mapping controls (expanded automatically for newly uploaded files)
    _render_column_mapping_panel(raw_df, meta)

    mapping = st.session_state["col_mapping"]
    validation = validate_dataset(raw_df, mapping)

    if not validation.is_valid:
        st.error("Please resolve the column mapping / dataset errors below before viewing funnel charts.")
        for issue in validation.issues:
            if issue.severity == "error":
                st.error(f"**{issue.category}:** {issue.message}")
        st.stop()

    # Cleaning pipeline runs strictly on a copy; original raw_df is untouched
    cleaning = clean_dataset(raw_df, mapping, st.session_state["cleaning_options"])

    # Sidebar filters (shared uniformly across every page & every download)
    filtered_df, selected_stages, filter_summary = _apply_filters(cleaning.cleaned_df, mapping)

    # Core analytics calculated once per rerun from the same filtered dataset
    funnel = compute_funnel_summary(
        filtered_df,
        mapping=mapping,
        granularity=validation.granularity,
        selected_stages=selected_stages,
    )
    channel_result = analyze_channels(filtered_df, granularity=validation.granularity)
    campaign_df = analyze_campaigns(filtered_df, granularity=validation.granularity)
    monthly_trends = compute_trends(filtered_df, frequency="Monthly")
    recommendations = generate_recommendations(funnel, channel_result, monthly_trends)

    export_key = _filter_state_fingerprint(
        dataset_key=str(st.session_state["dataset_key"]),
        mapping=mapping,
        cleaning_options=st.session_state["cleaning_options"],
        filter_summary=filter_summary,
        filtered_rows=len(filtered_df),
    )

    _render_sidebar_exports(
        cache_key=export_key,
        filtered_df=filtered_df,
        funnel=funnel,
        channel_result=channel_result,
        campaign_df=campaign_df,
        recommendations=recommendations,
        cleaning_result=cleaning,
        filter_summary=filter_summary,
        dataset_name=_source_badge_label(meta),
    )

    if filtered_df.empty:
        st.warning("No records match your current filter selection. Broaden or reset the filters in the sidebar.")
        return

    if page == "Overview":
        _page_overview(funnel, channel_result, monthly_trends, meta, len(filtered_df))
    elif page == "Funnel Analysis":
        _page_funnel(funnel, meta, len(filtered_df))
    elif page == "Channel Analysis":
        _page_channels(channel_result, campaign_df, meta, len(filtered_df))
    elif page == "Trend Analysis":
        _page_trends(filtered_df, meta, len(filtered_df))
    elif page == "Business Insights":
        _page_insights(recommendations, funnel, channel_result, meta, len(filtered_df))
    elif page == "Data Quality":
        _page_data_quality(raw_df, validation, cleaning, mapping, meta, len(filtered_df))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if type(exc).__name__ in ("StopException", "RerunException", "ScriptControlException"):
            raise
        st.error(
            f"An unexpected error occurred while running the dashboard: {exc}. "
            "Check your uploaded dataset format or reset filters from the sidebar."
        )
        with st.expander("Technical details"):
            st.exception(exc)
