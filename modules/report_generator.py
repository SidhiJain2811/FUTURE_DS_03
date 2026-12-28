"""Export generators for cleaned CSV, analytical summary, and PDF executive report."""

from __future__ import annotations

import io
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from modules.channel_analysis import ChannelAnalysisResult
from modules.data_cleaning import CleaningResult
from modules.funnel_analysis import FunnelSummary
from modules.recommendation_engine import Recommendation


NAVY = colors.HexColor("#0F1C2E")
BLUE = colors.HexColor("#2563EB")
PURPLE = colors.HexColor("#6D28D9")
SLATE = colors.HexColor("#475569")
LIGHT_BG = colors.HexColor("#F4F6FA")
BORDER = colors.HexColor("#CBD5E1")
HIGH_BADGE = colors.HexColor("#FEE2E2")
MED_BADGE = colors.HexColor("#FEF3C7")
LOW_BADGE = colors.HexColor("#DBEAFE")


def _pdf_safe(text: object) -> str:
    """Escape XML chars and replace non-Latin-1 punctuation for Helvetica safety."""
    s = str(text)
    s = (
        s.replace("\u2192", "->")
        .replace("\u2014", "-")
        .replace("\u2013", "-")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return s


def _fmt_num(val: float | None) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{val:,.0f}"


def _fmt_pct(val: float | None) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{val:.2f}%"


def _fmt_curr(val: float | None) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"${val:,.2f}"


def generate_cleaned_csv_bytes(filtered_df: pd.DataFrame) -> bytes:
    """Serialize the currently filtered cleaned DataFrame as UTF-8 CSV bytes."""
    buf = io.StringIO()
    filtered_df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def generate_summary_text(
    funnel: FunnelSummary,
    channel_result: ChannelAnalysisResult,
    recommendations: list[Recommendation],
    cleaning_result: CleaningResult | None,
    filter_summary: dict[str, str],
    dataset_name: str = "Dataset",
) -> str:
    """Build a concise plain-text analytical summary reflecting active filters."""
    lines: list[str] = [
        "MARKETING FUNNEL & CONVERSION PERFORMANCE SUMMARY",
        "=" * 52,
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Source:    {dataset_name}",
        "",
        "ACTIVE FILTERS",
        "-" * 52,
    ]
    for k, v in filter_summary.items():
        lines.append(f"  {k}: {v}")

    lines.extend(["", "HEADLINE KPIs", "-" * 52])
    lines.append(f"  Website Visitors:          {_fmt_num(funnel.total_visitors)}")
    lines.append(f"  Leads:                     {_fmt_num(funnel.total_leads)}")
    lines.append(f"  Qualified Leads (MQL):     {_fmt_num(funnel.total_qualified_leads)}")
    if funnel.total_sqls is not None:
        lines.append(f"  Sales Qualified (SQL):     {_fmt_num(funnel.total_sqls)}")
    if funnel.total_opportunities is not None:
        lines.append(f"  Opportunities:             {_fmt_num(funnel.total_opportunities)}")
    lines.append(f"  Paying Customers:          {_fmt_num(funnel.total_customers)}")
    lines.append(f"  Overall CR (Cust/Vis):     {_fmt_pct(funnel.overall_conversion_rate)}")
    lines.append(
        f"  Funnel Completion Rate:    {_fmt_pct(funnel.funnel_completion_rate)}"
        + (f" ({funnel.first_stage_label} -> {funnel.last_stage_label})" if funnel.first_stage_label else "")
    )
    if funnel.cost_available:
        lines.append(f"  Total Marketing Spend:     {_fmt_curr(funnel.total_marketing_cost)}")
        lines.append(f"  Blended CAC:               {_fmt_curr(funnel.overall_cac)}")
    else:
        lines.append("  Total Marketing Spend:     Unavailable (not mapped)")
    if funnel.revenue_available:
        lines.append(f"  Total Attributed Revenue:  {_fmt_curr(funnel.total_revenue)}")
    else:
        lines.append("  Total Attributed Revenue:  Unavailable (not mapped)")
    if funnel.overall_roi_pct is not None:
        lines.append(f"  Blended ROI:               {_fmt_pct(funnel.overall_roi_pct)}")

    if funnel.valid and not funnel.stage_table.empty:
        lines.extend(["", "STAGE-WISE FUNNEL BREAKDOWN", "-" * 52])
        for _, row in funnel.stage_table.iterrows():
            lines.append(
                f"  {row['Stage']:<28} Count: {_fmt_num(row['Count']):>10} | "
                f"Step CR: {_fmt_pct(row['Stage Conversion (%)']):>8} | "
                f"Drop-off: {_fmt_pct(row['Drop-off Rate (%)']):>8} | "
                f"Lost: {_fmt_num(row['Lost Users']):>9}"
            )
        if funnel.biggest_bottleneck:
            b = funnel.biggest_bottleneck
            lines.append(
                f"\n  Biggest Bottleneck: {b['from_stage']} -> {b['to_stage']} "
                f"({b['drop_off_rate']:.2f}% drop-off, {_fmt_num(b['lost_users'])} lost)"
            )

    if channel_result.available and not channel_result.table.empty:
        lines.extend(["", "CHANNEL PERFORMANCE", "-" * 52])
        for _, row in channel_result.table.iterrows():
            parts = [f"  {str(row['Channel']):<18}"]
            if "leads" in row:
                parts.append(f"Leads: {_fmt_num(row['leads']):>7}")
            if "customers" in row:
                parts.append(f"Cust: {_fmt_num(row['customers']):>6}")
            parts.append(f"L2C: {_fmt_pct(row.get('Lead-to-Customer (%)')):>7}")
            if channel_result.cost_available:
                parts.append(f"CAC: {_fmt_curr(row.get('CAC')):>10}")
            if channel_result.cost_available and channel_result.revenue_available:
                parts.append(f"ROI: {_fmt_pct(row.get('ROI (%)')):>8}")
            lines.append(" | ".join(parts))

    if cleaning_result is not None:
        lines.extend([
            "",
            "DATA QUALITY SNAPSHOT",
            "-" * 52,
            f"  Original rows:             {cleaning_result.original_row_count:,}",
            f"  Processed rows:            {cleaning_result.processed_row_count:,}",
            f"  Duplicates removed:        {cleaning_result.duplicates_removed:,}",
            f"  Empty rows removed:        {cleaning_result.empty_rows_removed:,}",
            f"  Invalid numeric cells:     {cleaning_result.invalid_numeric_cells:,}",
            f"  Negative cells nulled:     {cleaning_result.negative_cells_nulled:,}",
        ])

    if recommendations:
        lines.extend(["", "KEY RECOMMENDATIONS", "-" * 52])
        for idx, rec in enumerate(recommendations, start=1):
            lines.append(f"  {idx}. [{rec.priority}] {rec.title} ({rec.category})")
            lines.append(f"     Problem: {rec.observed_problem}")
            lines.append(f"     Metric:  {rec.supporting_metric}")
            lines.append(f"     Reason:  {rec.possible_reason}")
            lines.append(f"     Action:  {rec.recommended_action}")
            lines.append(f"     Benefit: {rec.expected_benefit}")
            lines.append("")

    if funnel.assumptions:
        lines.extend(["METHODOLOGY & ASSUMPTIONS", "-" * 52])
        for a in funnel.assumptions:
            lines.append(f"  - {a}")

    return "\n".join(lines)


def _render_funnel_chart_png(funnel: FunnelSummary) -> io.BytesIO | None:
    if not funnel.valid or funnel.stage_table.empty:
        return None
    df = funnel.stage_table.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.8, 2.7), dpi=160)
    fig.patch.set_facecolor("white")

    y = np.arange(len(df))
    counts = df["Count"].values
    palette = ["#6D28D9", "#5B4AE3", "#4361EE", "#3376F0", "#2563EB", "#1D4ED8"]
    bar_colors = [palette[i % len(palette)] for i in range(len(df))]

    bars = ax.barh(y, counts, color=bar_colors, height=0.6, edgecolor="none")
    ax.set_yticks(y)
    ax.set_yticklabels(df["Stage"].tolist(), fontsize=8.5, color="#1E293B")
    ax.set_xlabel("Volume", fontsize=8, color="#475569")
    ax.set_title("Marketing Funnel Stage Volumes", fontsize=10, fontweight="bold", color="#0F1C2E", pad=8)

    max_val = float(np.nanmax(counts)) if len(counts) else 1.0
    ax.set_xlim(0, max_val * 1.28)
    for bar, (_, row) in zip(bars, df.iterrows()):
        cnt = row["Count"]
        cum = row["Cumulative Conversion (%)"]
        label = f"{cnt:,.0f}" + (f"  ({cum:.1f}%)" if pd.notna(cum) else "")
        ax.text(
            bar.get_width() + max_val * 0.02,
            bar.get_y() + bar.get_height() / 2,
            label,
            va="center",
            fontsize=7.5,
            color="#334155",
        )

    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(axis="x", labelsize=7.5, colors="#64748B")

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def _render_channel_chart_png(channel_result: ChannelAnalysisResult) -> io.BytesIO | None:
    if not channel_result.available or channel_result.table.empty:
        return None
    ct = channel_result.table.copy()
    if "Lead-to-Customer (%)" not in ct.columns or not ct["Lead-to-Customer (%)"].notna().any():
        return None
    ct = ct.dropna(subset=["Lead-to-Customer (%)"]).sort_values("Lead-to-Customer (%)", ascending=True)
    if ct.empty:
        return None

    fig, ax = plt.subplots(figsize=(6.8, 2.5), dpi=160)
    fig.patch.set_facecolor("white")

    y = np.arange(len(ct))
    vals = ct["Lead-to-Customer (%)"].values
    ax.barh(y, vals, color="#2563EB", height=0.58)
    ax.set_yticks(y)
    ax.set_yticklabels(ct["Channel"].tolist(), fontsize=8.5, color="#1E293B")
    ax.set_xlabel("Lead-to-Customer Conversion Rate (%)", fontsize=8, color="#475569")
    ax.set_title("Channel Conversion Efficiency (Lead-to-Customer %)", fontsize=10, fontweight="bold", color="#0F1C2E", pad=8)

    max_val = float(np.nanmax(vals)) if len(vals) else 1.0
    ax.set_xlim(0, max_val * 1.25)
    for i, val in enumerate(vals):
        ax.text(val + max_val * 0.02, i, f"{val:.2f}%", va="center", fontsize=7.5, color="#334155")

    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(axis="x", labelsize=7.5, colors="#64748B")

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def generate_pdf_report(
    funnel: FunnelSummary,
    channel_result: ChannelAnalysisResult,
    recommendations: list[Recommendation],
    cleaning_result: CleaningResult | None,
    filter_summary: dict[str, str],
    dataset_name: str = "sample_marketing_data.csv",
) -> bytes:
    """Generate a clean executive PDF report reflecting the active filters."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.5 * inch,
        bottomMargin=0.5 * inch,
        title="Marketing Funnel & Conversion Performance Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=17,
        leading=21,
        textColor=colors.white,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#CBD5E1"),
    )
    section_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        leading=14,
        textColor=NAVY,
        spaceBefore=12,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "BodySmall",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.2,
        leading=11,
        textColor=colors.HexColor("#334155"),
    )
    cell_style = ParagraphStyle(
        "CellText",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.4,
        leading=9.5,
        textColor=colors.HexColor("#1E293B"),
    )
    meta_style = ParagraphStyle(
        "MetaText",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.5,
        leading=10,
        textColor=SLATE,
    )

    story: list = []

    # Header Banner
    banner_content = [
        [Paragraph(_pdf_safe("Marketing Funnel & Conversion Performance Report"), title_style)],
        [
            Paragraph(
                _pdf_safe(
                    f"Source: {dataset_name}  |  Generated: {datetime.now().strftime('%d %b %Y, %H:%M')}"
                ),
                subtitle_style,
            )
        ],
    ]
    banner = Table(banner_content, colWidths=[7.4 * inch])
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                ("TOPPADDING", (0, 0), (0, 0), 12),
                ("BOTTOMPADDING", (0, 0), (0, 0), 2),
                ("TOPPADDING", (0, 1), (0, 1), 0),
                ("BOTTOMPADDING", (0, 1), (0, 1), 11),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 8))

    # Active Filter Line
    filter_parts = [f"<b>{_pdf_safe(k)}:</b> {_pdf_safe(v)}" for k, v in filter_summary.items()]
    story.append(Paragraph(" | ".join(filter_parts), meta_style))
    story.append(Spacer(1, 8))

    # Headline KPI strip
    kpi_items = [
        ("Visitors", _fmt_num(funnel.total_visitors)),
        ("Leads", _fmt_num(funnel.total_leads)),
        ("Qualified Leads", _fmt_num(funnel.total_qualified_leads)),
        ("Customers", _fmt_num(funnel.total_customers)),
        ("Overall CR", _fmt_pct(funnel.overall_conversion_rate)),
    ]
    if funnel.cost_available:
        kpi_items.append(("Spend", _fmt_curr(funnel.total_marketing_cost)))
    if funnel.revenue_available:
        kpi_items.append(("Revenue", _fmt_curr(funnel.total_revenue)))

    col_w = (7.4 * inch) / len(kpi_items)
    kpi_table = Table(
        [
            [lbl for lbl, _ in kpi_items],
            [val for _, val in kpi_items],
        ],
        colWidths=[col_w] * len(kpi_items),
    )
    kpi_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#E2E8F0")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, 0), 7.2),
                ("TEXTCOLOR", (0, 0), (-1, 0), SLATE),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 1), (-1, 1), 9.2),
                ("TEXTCOLOR", (0, 1), (-1, 1), NAVY),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, 0), 6),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
                ("TOPPADDING", (0, 1), (-1, 1), 1),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 6),
            ]
        )
    )
    story.append(kpi_table)

    # Funnel Performance Section
    story.append(Paragraph("1. Funnel Conversion & Drop-Off Breakdown", section_style))
    funnel_png = _render_funnel_chart_png(funnel)
    if funnel_png is not None:
        img = Image(funnel_png, width=6.9 * inch, height=2.6 * inch)
        story.append(img)
        story.append(Spacer(1, 5))

    if funnel.valid and not funnel.stage_table.empty:
        f_data = [["Stage", "Count", "Lost Users", "Step CR", "Drop-off", "Cumul. CR"]]
        for _, row in funnel.stage_table.iterrows():
            f_data.append(
                [
                    _pdf_safe(row["Stage"]),
                    _fmt_num(row["Count"]),
                    _fmt_num(row["Lost Users"]),
                    _fmt_pct(row["Stage Conversion (%)"]),
                    _fmt_pct(row["Drop-off Rate (%)"]),
                    _fmt_pct(row["Cumulative Conversion (%)"]),
                ]
            )
        ft = Table(
            f_data,
            colWidths=[2.3 * inch, 1.0 * inch, 1.0 * inch, 1.0 * inch, 1.05 * inch, 1.05 * inch],
            repeatRows=1,
        )
        ft.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 7.8),
                    ("FONTSIZE", (0, 1), (-1, -1), 7.6),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                    ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
                    ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(ft)

        if funnel.biggest_bottleneck:
            b = funnel.biggest_bottleneck
            story.append(Spacer(1, 5))
            story.append(
                Paragraph(
                    _pdf_safe(
                        f"Primary Bottleneck: {b['from_stage']} -> {b['to_stage']} has the largest "
                        f"drop-off rate at {b['drop_off_rate']:.2f}% ({_fmt_num(b['lost_users'])} lost)."
                    ),
                    body_style,
                )
            )
    else:
        story.append(Paragraph("Insufficient funnel stages to compute stage conversions.", body_style))

    # Channel Analysis Section
    if channel_result.available and not channel_result.table.empty:
        story.append(Paragraph("2. Channel Performance Summary", section_style))
        ch_png = _render_channel_chart_png(channel_result)
        if ch_png is not None:
            story.append(Image(ch_png, width=6.9 * inch, height=2.35 * inch))
            story.append(Spacer(1, 5))

        headers = ["Channel"]
        col_keys = ["Channel"]
        if "leads" in channel_result.table.columns:
            headers.append("Leads")
            col_keys.append("leads")
        if "customers" in channel_result.table.columns:
            headers.append("Cust.")
            col_keys.append("customers")
        headers.append("L2C CR")
        col_keys.append("Lead-to-Customer (%)")
        if channel_result.cost_available:
            headers.extend(["Spend", "CAC"])
            col_keys.extend(["marketing_cost", "CAC"])
        if channel_result.revenue_available:
            headers.append("Revenue")
            col_keys.append("revenue")
        if channel_result.cost_available and channel_result.revenue_available:
            headers.append("ROI")
            col_keys.append("ROI (%)")

        c_rows = [headers]
        for _, row in channel_result.table.iterrows():
            formatted: list[str] = []
            for key in col_keys:
                val = row.get(key)
                if key == "Channel":
                    formatted.append(_pdf_safe(val))
                elif key in ("leads", "customers"):
                    formatted.append(_fmt_num(val))
                elif key in ("marketing_cost", "CAC", "revenue"):
                    formatted.append(_fmt_curr(val))
                else:
                    formatted.append(_fmt_pct(val))
            c_rows.append(formatted)

        cw = (7.4 * inch) / len(headers)
        widths = [1.55 * inch] + [((7.4 * inch) - 1.55 * inch) / max(1, len(headers) - 1)] * (len(headers) - 1)
        ct = Table(c_rows, colWidths=widths, repeatRows=1)
        ct.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 7.3),
                    ("FONTSIZE", (0, 1), (-1, -1), 7.2),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                    ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
                    ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                    ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ]
            )
        )
        story.append(ct)

    # Recommendations Section
    story.append(Paragraph("3. Actionable Business Recommendations", section_style))
    if recommendations:
        for idx, rec in enumerate(recommendations[:8], start=1):
            badge_bg = HIGH_BADGE if rec.priority == "High" else (MED_BADGE if rec.priority == "Medium" else LOW_BADGE)
            block = Table(
                [
                    [
                        Paragraph(
                            _pdf_safe(f"{idx}. [{rec.priority.upper()}] {rec.title}  ({rec.category})"),
                            ParagraphStyle(
                                "RecTitle",
                                parent=cell_style,
                                fontName="Helvetica-Bold",
                                fontSize=7.8,
                                textColor=NAVY,
                            ),
                        )
                    ],
                    [
                        Paragraph(
                            _pdf_safe(
                                f"<b>Observed:</b> {rec.observed_problem}<br/>"
                                f"<b>Metric:</b> {rec.supporting_metric}<br/>"
                                f"<b>Possible Reason:</b> {rec.possible_reason}<br/>"
                                f"<b>Recommended Action:</b> {rec.recommended_action}<br/>"
                                f"<b>Expected Benefit:</b> {rec.expected_benefit}"
                            ),
                            cell_style,
                        )
                    ],
                ],
                colWidths=[7.4 * inch],
            )
            block.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), badge_bg),
                        ("BACKGROUND", (0, 1), (-1, 1), colors.white),
                        ("BOX", (0, 0), (-1, -1), 0.45, BORDER),
                        ("LEFTPADDING", (0, 0), (-1, -1), 8),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                        ("TOPPADDING", (0, 0), (-1, 0), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, 0), 3),
                        ("TOPPADDING", (0, 1), (-1, 1), 4),
                        ("BOTTOMPADDING", (0, 1), (-1, 1), 5),
                    ]
                )
            )
            story.append(block)
            story.append(Spacer(1, 5))
    else:
        story.append(Paragraph("No critical anomalies or optimization flags triggered under active filters.", body_style))

    # Data Quality & Assumptions Footer
    story.append(Paragraph("4. Data Quality & Methodology Notes", section_style))
    if cleaning_result is not None:
        dq_text = (
            f"Original rows: {cleaning_result.original_row_count:,} | "
            f"Processed rows: {cleaning_result.processed_row_count:,} | "
            f"Duplicates removed: {cleaning_result.duplicates_removed:,} | "
            f"Invalid numeric cells nulled: {cleaning_result.invalid_numeric_cells:,} | "
            f"Negative cells nulled: {cleaning_result.negative_cells_nulled:,}"
        )
        story.append(Paragraph(_pdf_safe(dq_text), meta_style))
        story.append(Spacer(1, 3))

    for assumption in funnel.assumptions:
        story.append(Paragraph(_pdf_safe(f"- {assumption}"), meta_style))
    for warn in funnel.warnings[:4]:
        story.append(Paragraph(_pdf_safe(f"- Note: {warn}"), meta_style))

    doc.build(story)
    buf.seek(0)
    return buf.read()


def generate_excel_report(
    filtered_df: pd.DataFrame,
    funnel: FunnelSummary,
    channel_result: ChannelAnalysisResult,
    campaign_df: pd.DataFrame | None,
    recommendations: list[Recommendation],
    cleaning_result: CleaningResult | None,
    filter_summary: dict[str, str],
    dataset_name: str = "sample_marketing_data.csv",
) -> bytes:
    """Create a formatted multi-sheet Excel workbook reflecting active filters."""
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    buf = io.BytesIO()
    header_fill = PatternFill(start_color="0F1C2E", end_color="0F1C2E", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=10)
    sub_fill = PatternFill(start_color="EEF2F7", end_color="EEF2F7", fill_type="solid")
    bold_font = Font(bold=True, size=10, color="0F1C2E")

    def _style_sheet(ws, num_formats: dict[str, str] | None = None) -> None:
        ws.views.sheetView[0].showGridLines = True
        ws.freeze_panes = "A2"
        if ws.max_row < 1:
            return
        headers = [str(ws.cell(row=1, column=c).value or "") for c in range(1, ws.max_column + 1)]
        for c_idx in range(1, ws.max_column + 1):
            cell = ws.cell(row=1, column=c_idx)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=False)

        for c_idx, header in enumerate(headers, start=1):
            fmt = (num_formats or {}).get(header)
            max_len = len(header)
            for r_idx in range(2, ws.max_row + 1):
                cell = ws.cell(row=r_idx, column=c_idx)
                val = cell.value
                if val is not None:
                    max_len = max(max_len, min(len(str(val)), 55))
                if fmt and isinstance(val, (int, float)):
                    cell.number_format = fmt
            ws.column_dimensions[get_column_letter(c_idx)].width = min(max(max_len + 3, 12), 56)

    # Build summary KPI table
    kpi_rows = [
        {"Metric": "Source Dataset", "Value": dataset_name},
        {"Metric": "Generated At", "Value": datetime.now().strftime("%Y-%m-%d %H:%M")},
        {"Metric": "Filtered Rows", "Value": int(len(filtered_df))},
    ]
    for k, v in filter_summary.items():
        kpi_rows.append({"Metric": f"Filter: {k}", "Value": v})
    kpi_rows.extend([
        {"Metric": "Website Visitors", "Value": funnel.total_visitors},
        {"Metric": "Leads", "Value": funnel.total_leads},
        {"Metric": "Qualified Leads (MQL)", "Value": funnel.total_qualified_leads},
        {"Metric": "Sales Qualified Leads (SQL)", "Value": funnel.total_sqls},
        {"Metric": "Opportunities", "Value": funnel.total_opportunities},
        {"Metric": "Paying Customers", "Value": funnel.total_customers},
        {"Metric": "Overall Conversion Rate (%)", "Value": round(funnel.overall_conversion_rate, 4) if funnel.overall_conversion_rate is not None else None},
        {"Metric": "Funnel Completion Rate (%)", "Value": round(funnel.funnel_completion_rate, 4) if funnel.funnel_completion_rate is not None else None},
        {"Metric": "Total Marketing Spend ($)", "Value": funnel.total_marketing_cost if funnel.cost_available else "Unavailable"},
        {"Metric": "Total Revenue ($)", "Value": funnel.total_revenue if funnel.revenue_available else "Unavailable"},
        {"Metric": "Blended CAC ($)", "Value": round(funnel.overall_cac, 2) if funnel.overall_cac is not None else "Unavailable"},
        {"Metric": "Blended ROI (%)", "Value": round(funnel.overall_roi_pct, 2) if funnel.overall_roi_pct is not None else "Unavailable"},
    ])
    summary_df = pd.DataFrame(kpi_rows)

    rec_rows = [
        {
            "Priority": r.priority,
            "Category": r.category,
            "Title": r.title,
            "Observed Problem": r.observed_problem,
            "Supporting Metric": r.supporting_metric,
            "Possible Reason": r.possible_reason,
            "Recommended Action": r.recommended_action,
            "Expected Benefit": r.expected_benefit,
        }
        for r in recommendations
    ]
    rec_df = pd.DataFrame(rec_rows) if rec_rows else pd.DataFrame(columns=["Priority", "Category", "Title", "Observed Problem"])

    dq_rows = cleaning_result.operations_log if cleaning_result is not None else []
    dq_df = pd.DataFrame(dq_rows) if dq_rows else pd.DataFrame(columns=["Step", "Detail", "Impact"])

    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Executive Summary", index=False)
        _style_sheet(writer.sheets["Executive Summary"])
        for r_idx in range(2, writer.sheets["Executive Summary"].max_row + 1):
            m_cell = writer.sheets["Executive Summary"].cell(row=r_idx, column=1)
            m_cell.font = bold_font
            m_cell.fill = sub_fill

        if funnel.valid and not funnel.stage_table.empty:
            f_out = funnel.stage_table.drop(columns=["stage_key"], errors="ignore")
            f_out.to_excel(writer, sheet_name="Funnel Breakdown", index=False)
            _style_sheet(
                writer.sheets["Funnel Breakdown"],
                {
                    "Count": "#,##0",
                    "Previous Count": "#,##0",
                    "Lost Users": "#,##0",
                    "Stage Conversion (%)": '0.00"%"',
                    "Drop-off Rate (%)": '0.00"%"',
                    "Stage Retention (%)": '0.00"%"',
                    "Cumulative Conversion (%)": '0.00"%"',
                },
            )

        if channel_result.available and not channel_result.table.empty:
            channel_result.table.to_excel(writer, sheet_name="Channel Performance", index=False)
            _style_sheet(
                writer.sheets["Channel Performance"],
                {
                    "visitors": "#,##0",
                    "leads": "#,##0",
                    "mqls": "#,##0",
                    "sqls": "#,##0",
                    "opportunities": "#,##0",
                    "customers": "#,##0",
                    "marketing_cost": "$#,##0.00",
                    "revenue": "$#,##0.00",
                    "CPL": "$#,##0.00",
                    "CAC": "$#,##0.00",
                    "Revenue per Customer": "$#,##0.00",
                    "ROI (%)": '0.00"%"',
                },
            )

        if campaign_df is not None and not campaign_df.empty:
            campaign_df.to_excel(writer, sheet_name="Campaign Performance", index=False)
            _style_sheet(
                writer.sheets["Campaign Performance"],
                {
                    "visitors": "#,##0",
                    "leads": "#,##0",
                    "mqls": "#,##0",
                    "sqls": "#,##0",
                    "opportunities": "#,##0",
                    "customers": "#,##0",
                    "marketing_cost": "$#,##0.00",
                    "revenue": "$#,##0.00",
                    "CAC": "$#,##0.00",
                    "ROI (%)": '0.00"%"',
                },
            )

        rec_df.to_excel(writer, sheet_name="Recommendations", index=False)
        _style_sheet(writer.sheets["Recommendations"])
        ws_rec = writer.sheets["Recommendations"]
        for r_idx in range(2, ws_rec.max_row + 1):
            for c_idx in range(4, ws_rec.max_column + 1):
                ws_rec.cell(row=r_idx, column=c_idx).alignment = Alignment(wrap_text=True, vertical="top")

        dq_df.to_excel(writer, sheet_name="Data Quality Log", index=False)
        _style_sheet(writer.sheets["Data Quality Log"])

        # Filtered data sheet (cap safely at 50k rows to prevent giant Excel blobs)
        export_data = filtered_df.head(50_000).copy()
        if "date" in export_data.columns:
            export_data["date"] = pd.to_datetime(export_data["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        export_data.to_excel(writer, sheet_name="Filtered Data", index=False)
        _style_sheet(writer.sheets["Filtered Data"])

    buf.seek(0)
    return buf.read()
