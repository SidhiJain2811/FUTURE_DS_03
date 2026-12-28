# Marketing Funnel & Conversion Performance Analysis

**Future Interns — Data Science & Analytics Track (Task 3 / `FUTURE_DS_03`)**

An interactive marketing funnel analytics dashboard built with Python, Pandas, NumPy, Plotly, ReportLab, and Streamlit. It ingests custom CSV, XLSX, or XLS marketing datasets, validates data quality without altering the original file, computes stage-wise conversions and channel unit economics, and generates deterministic, metric-backed business recommendations.

---

## Key Features

- **Flexible Ingestion & Column Mapping**: Supports CSV, XLSX, and XLS (including multi-sheet Excel selection). Auto-detects common column name variants (`utm_source`, `form_submissions`, `ad_spend`, `closed_won`, `arr`, etc.) with manual override and raw preview before analysis.
- **Granularity & Population Awareness**:
  - Supports **aggregated** period/segment tables (`visitors`, `leads`, `mqls`, `sqls`, `opportunities`, `customers`).
  - Supports **record-level** CRM tables (unique `visitor_id` / `lead_id` with binary flags or a single lifecycle `stage` column) and deduplicates counts by ID.
  - Flags top-of-funnel population caveats (for example, `sessions` vs. unique `visitors`) instead of hiding assumptions.
- **Non-Destructive Validation & Cleaning**: Checks missing values, exact duplicate rows, duplicate IDs, non-numeric entries, negative numbers, invalid dates, inconsistent channel naming, funnel hierarchy violations (`downstream > upstream`), and IQR outliers. Keeps a step-by-step audit log and never fabricates missing financial values.
- **Six-Page BI Dashboard**:
  1. **Overview** — headline funnel counts, overall CR, expenditure, revenue, CAC, ROI, funnel visual, channel contribution, and monthly momentum.
  2. **Funnel Analysis** — interactive funnel chart, stage-wise conversion, drop-off, retention, lost users, biggest bottleneck, and formula notes.
  3. **Channel Analysis** — three tabs: *Channel Performance* (leads vs. customers, conversion efficiency, CAC, spend vs. revenue, contribution shares), *Campaign Drill-Down* (campaign-level efficiency and CAC comparison), and *Volume vs. Efficiency* (bubble quadrant matrix).
  4. **Trend Analysis** — daily, weekly, and monthly views with moving averages, conversion rate trends, and channel-split stacked area trends.
  5. **Business Insights** — rule-based findings (no external APIs or LLM calls), each detailing observed problem, supporting metric, possible reason, recommended action, and expected benefit.
  6. **Data Quality** — validation issues, missingness profile, cleaning operations log, IQR outlier review, interactive **Cleaning Controls** (duplicates, empty rows, channel normalization, negative refund handling), active column mapping, and unmodified raw preview.
- **Uniform Filters & Cached Exports**: Date range, marketing channel, campaign, and funnel stage filters apply consistently across all six pages and all downloads (**cleaned CSV**, formatted multi-sheet **Excel workbook `.xlsx`**, plain-text **analytical summary**, and **executive PDF report** with embedded Matplotlib charts). Exports are cached per filter state for responsive page switching and wrapped defensively so edge-case datasets never break rendering.

---

## Funnel & Channel Formulas

| Metric | Formula | Zero / Missing Handling |
|---|---|---|
| Stage Conversion Rate | `Current stage / Previous stage × 100` | `N/A` if previous is missing or `<= 0` |
| Drop-off Rate | `(Previous − Current) / Previous × 100` | `N/A` if previous is missing or `<= 0` |
| Lost Users | `Previous − Current` | `N/A` if previous is missing or `<= 0` |
| Stage Retention Rate | `Current stage / Previous stage × 100` | Same step ratio as stage conversion |
| Overall Conversion Rate | `Customers / Visitors × 100` | Only computed when both exist; otherwise completion rate is labeled explicitly |
| Customer Acquisition Cost (CAC) | `Marketing Cost / Customers` | `N/A` if cost unavailable or customers `<= 0` |
| Return on Investment (ROI) | `(Revenue − Cost) / Cost × 100` | `N/A` if cost/revenue unavailable or cost `== 0` |

> **Note on zero vs. unavailable:** Missing `marketing_cost` or `revenue` columns remain `NaN` (`Unavailable`) and are never turned into `$0`. Zero-spend organic/direct channels show undefined ROI (`N/A`) rather than infinity or `0%`.

---

## Bundled Sample Dataset Findings

The included dataset (`data/sample_marketing_data.csv`) simulates a full year (Jan–Dec 2025) of daily B2B SaaS funnel data across six channels, along with a realistic handful of data issues (10 duplicate rows, 5 inconsistent channel spellings, 8 blank campaigns, 6 blank cost cells, 2 negative values, and 3 attribution-lag rows where `customers > opportunities`).

After cleaning (**2,200 raw rows → 2,190 processed rows**):

| Metric | Value |
|---|---|
| Website Visitors | 408,858 |
| Leads | 17,576 (4.30% of visitors) |
| Marketing Qualified Leads (MQL) | 8,199 (46.65% of leads) |
| Sales Qualified Leads (SQL) | 4,453 (54.31% of MQLs) |
| Opportunities | 2,717 (61.02% of SQLs) |
| Paying Customers | 950 (34.97% of opportunities; **0.23%** overall) |
| Marketing Expenditure | $266,223.30 |
| Attributed Revenue | $4,251,958.86 |
| Blended CAC / ROI | $280.24 / 1,497.1% |

**Standout channel observations:**
- **Social Media** generated the highest lead volume (**4,546 leads**) on **$84,051.87** of spend, yet closed only **29 customers** (**0.64%** lead-to-customer CR, **-1.15% ROI**, **$2,898.34 CAC**). Classic high-volume, low-intent lead-gen drag.
- **Paid Search** drove strong volume (**3,682 leads**, **112 customers**) but required **$147,264.53** (55% of total spend), pushing CAC to **$1,314.86** and L2C to **3.04%**.
- **Referral** had the highest conversion efficiency (**15.13%** lead-to-customer CR, **212 customers**, **$50.21 CAC**).
- **Email Marketing** delivered the most customers (**271**) and highest revenue (**$1,200,582.86**) at **$36.16 CAC**.
- **Organic Search** scaled cleanly (**251 customers**, **$57.62 CAC**, **6.84%** L2C).
- **Direct Traffic** reported **$0** paid media spend, so ROI is rightly shown as `N/A`.

---

## Project Structure

```text
FUTURE_DS_03/
├── app.py                        # Multi-page Streamlit application
├── requirements.txt
├── README.md
├── .streamlit/config.toml        # Light canvas + blue/purple accent theme
├── assets/
│   └── styles.css                # Dark navy sidebar and clean BI card styles
├── data/
│   └── sample_marketing_data.csv # 2025 daily multi-channel funnel dataset
├── modules/
│   ├── data_loader.py            # CSV / XLSX / XLS reader + sheet listing
│   ├── column_mapping.py         # Alias-based schema mapping + granularity check
│   ├── data_validation.py        # Non-destructive quality & hierarchy checks
│   ├── data_cleaning.py          # Auditable cleaning pipeline + IQR outliers
│   ├── funnel_analysis.py        # Funnel metrics (aggregate & record-level)
│   ├── channel_analysis.py       # Channel KPIs, CAC, ROI, waste flags
│   ├── trend_analysis.py         # Daily, weekly, monthly aggregations
│   ├── recommendation_engine.py  # Rule-based diagnostic insights
│   └── report_generator.py       # CSV, TXT summary, and ReportLab PDF exports
├── tests/
│   ├── test_data_validation.py
│   ├── test_funnel_analysis.py
│   ├── test_channel_analysis.py
│   ├── test_recommendations.py
│   ├── test_integration_formats.py
│   └── test_edge_cases.py
└── reports/                      # Output directory placeholder
```

---

## Running Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Running Tests

```bash
pytest -v
```

All 26 automated tests cover funnel conversion math, drop-off math, zero denominators, missing values, duplicates, invalid types/negatives/dates, inconsistent channels, funnel hierarchy violations, missing optional columns, record-level deduplication, multi-sheet XLSX loading, SHA-256 content-hash collision prevention, single-row/unicode/all-NaN financial datasets, campaign drill-down, interactive cleaning toggles, channel-split trend consistency, empty/corrupted files, filtering consistency, recommendations, and CSV/TXT/XLSX/PDF exports.
