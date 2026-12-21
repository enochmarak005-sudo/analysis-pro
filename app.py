import hashlib
import io
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

APP_NAME = "Analysis Pro"
APP_VERSION = "1.0"
MISSING = "(missing)"
MAX_OPTIONS = 200          # above this, a text search box is used instead of a multiselect
SCATTER_SAMPLE = 20_000
PALETTE = ["#6C5CE7", "#00D2FF", "#FD79A8", "#FDCB6E", "#55EFC4", "#A29BFE"]

st.set_page_config(page_title=f"{APP_NAME} {APP_VERSION}", page_icon="📊", layout="wide")

# ---------- Theme ----------
st.markdown(
    """
<style>
    :root {
        --bg: #0E1117; --panel: #161B26; --card: #1C2331; --border: #2A3348;
        --accent: #6C5CE7; --accent-2: #00D2FF; --text: #F3F5F9; --muted: #9AA4B2;
    }
    .stApp { background-color: var(--bg); color: var(--text); }
    [data-testid="stSidebar"] { background-color: var(--panel); border-right: 1px solid var(--border); }
    [data-testid="stHeader"] { background: transparent; }
    footer { visibility: hidden; }

    [data-testid="stMetric"] {
        background: var(--card); border: 1px solid var(--border);
        border-radius: 12px; padding: 14px 16px;
    }
    [data-testid="stMetricLabel"] { color: var(--muted); }

    .stButton > button, .stDownloadButton > button {
        background: var(--accent); color: #FFFFFF; border: none;
        border-radius: 10px; font-weight: 600; padding: 0.45rem 1rem;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background: #8A7CFF; color: #FFFFFF;
    }

    .stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid var(--border); }
    .stTabs [data-baseweb="tab"] { color: var(--muted); font-weight: 500; }
    .stTabs [aria-selected="true"] { color: var(--text) !important; }

    .app-header {
        display: flex; align-items: center; gap: 16px;
        padding: 6px 0 18px 0; border-bottom: 1px solid var(--border); margin-bottom: 20px;
    }
    .app-badge {
        width: 56px; height: 56px; border-radius: 14px; flex-shrink: 0;
        background: linear-gradient(135deg, var(--accent), var(--accent-2));
        display: flex; align-items: center; justify-content: center; font-size: 28px;
    }
    .app-title { font-size: 1.7rem; font-weight: 700; line-height: 1.1; }
    .app-sub { color: var(--muted); font-size: 0.95rem; margin-top: 4px; }
    .version-pill {
        display: inline-block; margin-left: 8px; padding: 2px 10px; border-radius: 999px;
        background: var(--card); border: 1px solid var(--border);
        font-size: 0.75rem; color: var(--accent-2); vertical-align: middle;
    }
    .section-note { color: var(--muted); font-size: 0.9rem; margin-bottom: 8px; }
</style>
<div class="app-header">
    <div class="app-badge">📊</div>
    <div>
        <div class="app-title">Analysis Pro <span class="version-pill">v1.0</span></div>
        <div class="app-sub">Upload a dataset, filter it, explore it, and export the results.</div>
    </div>
</div>
""",
    unsafe_allow_html=True,
)


# ---------- Data loading (cached on bytes) ----------
@st.cache_data(show_spinner="Reading workbook...")
def get_sheets(raw: bytes) -> list[str]:
    return pd.ExcelFile(io.BytesIO(raw)).sheet_names


@st.cache_data(show_spinner="Parsing data...")
def load(raw: bytes, name: str, sheet) -> pd.DataFrame:
    buf = io.BytesIO(raw)
    if name.lower().endswith(".csv"):
        df = pd.read_csv(buf)
    else:
        df = pd.read_excel(buf, sheet_name=sheet)

    # Clean up headers: strip spaces, make duplicate names unique
    seen, cols = {}, []
    for c in df.columns:
        c = str(c).strip() or "unnamed"
        n = seen.get(c, 0)
        seen[c] = n + 1
        cols.append(c if n == 0 else f"{c}_{n}")
    df.columns = cols

    # Drop fully empty rows and columns (common in Excel exports)
    df = df.dropna(how="all").dropna(axis=1, how="all")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Text columns that are really dates become datetime columns
        for col in df.select_dtypes(include=["object", "string"]).columns:
            s = df[col]
            non_null = s.notna().sum()
            if non_null == 0:
                continue
            if pd.to_numeric(s, errors="coerce").notna().sum() / non_null > 0.8:
                continue  # mostly numbers stored as text: leave alone
            parsed = pd.to_datetime(s, errors="coerce")
            if parsed.notna().sum() / non_null > 0.8:
                df[col] = parsed

    # Timezone-aware dates are made naive so they filter cleanly
    for col in df.columns:
        if isinstance(df[col].dtype, pd.DatetimeTZDtype):
            df[col] = df[col].dt.tz_localize(None)
    return df


def keyed(series: pd.Series) -> pd.Series:
    """Text version of a column, with blanks shown as '(missing)'."""
    return series.astype(str).where(series.notna(), MISSING)


def show(fig, height: int = 440):
    fig.update_layout(
        template="plotly_dark",
        colorway=PALETTE,
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, config={"displaylogo": False})


# ---------- Upload ----------
uploaded = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx", "xls"])
if not uploaded:
    st.info("Upload a file to get started.")
    st.stop()

raw = uploaded.getvalue()
is_csv = uploaded.name.lower().endswith(".csv")

st.sidebar.markdown(f"### {APP_NAME}")
st.sidebar.caption(f"Version {APP_VERSION}")
st.sidebar.divider()

sheet = 0
if not is_csv:
    try:
        sheets = get_sheets(raw)
    except Exception as e:
        st.error(f"This workbook could not be opened: {e}")
        st.stop()
    sheet = st.sidebar.selectbox("Sheet", sheets)

# Widget keys are scoped to the file and sheet, so switching files
# never reuses stale selections from the previous dataset.
SCOPE = hashlib.md5(f"{uploaded.name}|{len(raw)}|{sheet}".encode()).hexdigest()[:8]


def wkey(name: str) -> str:
    return f"{SCOPE}:{name}"


try:
    df0 = load(raw, uploaded.name, sheet)
except Exception as e:
    st.error(f"This file could not be read: {e}")
    st.stop()

if df0.empty or df0.shape[1] == 0:
    st.error("This file or sheet has no usable data.")
    st.stop()


# ---------- Filters ----------
def reset_filters():
    # Removing the filter widget keys returns every filter to its default
    for k in list(st.session_state.keys()):
        if k.startswith(("f:", "r:", "s:", "d:")):
            del st.session_state[k]


def apply_filters(base: pd.DataFrame) -> pd.DataFrame:
    df = base
    st.sidebar.markdown("#### Filters")
    st.sidebar.button("↺ Reset filters", on_click=reset_filters, use_container_width=True)

    # Text and category columns
    for col in base.select_dtypes(include=["object", "string", "category"]).columns:
        options = sorted(keyed(base[col]).unique())
        if len(options) > MAX_OPTIONS:
            q = st.sidebar.text_input(f"Search {col}", key=f"s:{SCOPE}:{col}",
                                      placeholder="Type to search")
            if q:
                df = df[df[col].astype(str).str.contains(q, case=False, na=False, regex=False)]
        else:
            sel = st.sidebar.multiselect(col, options, default=options, key=f"f:{SCOPE}:{col}")
            df = df[keyed(df[col]).isin(sel)]

    # Date columns
    for col in base.select_dtypes(include="datetime").columns:
        lo, hi = base[col].min(), base[col].max()
        if pd.isna(lo):
            continue
        val = st.sidebar.date_input(
            f"{col} (date range)",
            value=(lo.date(), hi.date()),
            min_value=lo.date(),
            max_value=hi.date(),
            key=f"d:{SCOPE}:{col}",
        )
        if isinstance(val, tuple) and len(val) == 2:
            start = pd.Timestamp(val[0])
            end = pd.Timestamp(val[1]) + pd.Timedelta(days=1)
            s = df[col]
            df = df[((s >= start) & (s < end)) | s.isna()]

    # Numeric columns
    for col in base.select_dtypes(include=np.number).columns:
        lo, hi = float(base[col].min()), float(base[col].max())
        if pd.isna(lo) or lo == hi:
            continue
        rng = st.sidebar.slider(f"{col} range", lo, hi, (lo, hi), key=f"r:{SCOPE}:{col}")
        s = df[col]
        df = df[s.between(*rng) | s.isna()]

    return df


df = apply_filters(df0)

st.sidebar.divider()
st.sidebar.download_button(
    "⬇️ Download filtered CSV",
    df.to_csv(index=False).encode(),
    "filtered.csv",
    "text/csv",
    use_container_width=True,
)

st.markdown(
    f'<div class="section-note">Showing <b>{len(df):,}</b> of {len(df0):,} rows '
    f'&middot; {df.shape[1]} columns</div>',
    unsafe_allow_html=True,
)

if df.empty:
    st.warning("No rows match the current filters. Adjust or reset them in the sidebar.")
    st.stop()

num_cols = df.select_dtypes(include=np.number).columns.tolist()
cat_cols = df.select_dtypes(include=["object", "string", "category"]).columns.tolist()
dt_cols = df.select_dtypes(include="datetime").columns.tolist()
all_cols = df.columns.tolist()

t_over, t_chart, t_group, t_clean, t_out, t_fc, t_ins = st.tabs([
    "Overview", "Charts", "Group & Pivot", "Cleaning", "Outliers", "Forecast", "Insights",
])

# ---------- Overview ----------
with t_over:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", f"{df.shape[1]:,}")
    c3.metric("Missing cells", f"{df.isna().mean().mean():.1%}")
    c4.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")

    st.subheader("Data preview")
    st.dataframe(df.head(500), hide_index=True, use_container_width=True)

    with st.expander("Column types and missing values"):
        info = pd.DataFrame({
            "dtype": df.dtypes.astype(str),
            "missing %": (df.isna().mean() * 100).round(1),
            "unique": df.nunique(),
        })
        st.dataframe(info, use_container_width=True)

    if num_cols:
        st.subheader("Summary statistics")
        st.dataframe(df[num_cols].describe().T, use_container_width=True)

# ---------- Charts ----------
with t_chart:
    kind = st.selectbox(
        "Chart type",
        ["Histogram", "Box plot", "Scatter", "Top categories", "Trend over time"],
        key=wkey("ch_kind"),
    )
    fig = None

    if kind == "Histogram" and num_cols:
        c = st.selectbox("Column", num_cols, key=wkey("ch_h"))
        fig = px.histogram(df, x=c, nbins=50)

    elif kind == "Box plot" and num_cols:
        y = st.selectbox("Value", num_cols, key=wkey("ch_b"))
        x = st.selectbox("Group by (optional)", ["None"] + cat_cols, key=wkey("ch_bx"))
        fig = px.box(df, y=y, x=None if x == "None" else keyed(df[x]))

    elif kind == "Scatter" and len(num_cols) >= 2:
        x = st.selectbox("X axis", num_cols, key=wkey("ch_sx"))
        y = st.selectbox("Y axis", num_cols, index=1, key=wkey("ch_sy"))
        color = st.selectbox("Color (optional)", ["None"] + cat_cols, key=wkey("ch_sc"))
        sample = df.sample(min(len(df), SCATTER_SAMPLE), random_state=0)
        st.caption(f"Plotting {len(sample):,} sampled points.")
        fig = px.scatter(sample, x=x, y=y,
                         color=None if color == "None" else keyed(sample[color]))

    elif kind == "Top categories" and cat_cols:
        c = st.selectbox("Category", cat_cols, key=wkey("ch_cat"))
        top = keyed(df[c]).value_counts().head(20).rename_axis(c).reset_index(name="Count")
        fig = px.bar(top, x=c, y="Count")

    elif kind == "Trend over time" and dt_cols and num_cols:
        d = st.selectbox("Date", dt_cols, key=wkey("ch_td"))
        y = st.selectbox("Value", num_cols, key=wkey("ch_ty"))
        fig = px.line(df[[d, y]].dropna().sort_values(d), x=d, y=y)

    else:
        st.info("This dataset doesn't have the column types this chart needs.")

    if fig is not None:
        show(fig)

# ---------- Group & Pivot ----------
with t_group:
    st.subheader("Group and aggregate")
    g_cols = st.multiselect("Group by", all_cols, key=wkey("g_by"))
    agg_opts = [c for c in num_cols if c not in g_cols]

    if g_cols and agg_opts:
        agg_col = st.selectbox("Aggregate column", agg_opts, key=wkey("g_agg"))
        func = st.selectbox("Function", ["sum", "mean", "median", "count", "min", "max"],
                            key=wkey("g_fn"))
        out = df.groupby(g_cols, observed=True, dropna=False)[agg_col].agg(func).reset_index()
        st.dataframe(out, hide_index=True, use_container_width=True)

        if len(out) <= 500:
            chart = out.nlargest(30, agg_col).copy()
            chart["Group"] = chart[g_cols].astype(str).agg(" · ".join, axis=1)
            show(px.bar(chart, x="Group", y=agg_col))
        else:
            st.caption("Chart hidden: more than 500 groups. Narrow the grouping to chart it.")
    elif g_cols:
        st.info("Add a numeric column outside the grouping to aggregate.")

    st.subheader("Pivot table")
    if cat_cols and num_cols:
        idx = st.selectbox("Rows", cat_cols, key=wkey("pv_i"))
        col_opts = ["None"] + [c for c in cat_cols if c != idx]
        colc = st.selectbox("Columns (optional)", col_opts, key=wkey("pv_c"))
        val = st.selectbox("Values", num_cols, key=wkey("pv_v"))

        if df[idx].nunique() > 200 or (colc != "None" and df[colc].nunique() > 50):
            st.warning("Too many unique values for a readable pivot. Filter the data first.")
        else:
            pv = pd.pivot_table(
                df, index=idx, columns=None if colc == "None" else colc,
                values=val, aggfunc="sum", fill_value=0, observed=True,
            )
            st.dataframe(pv, use_container_width=True)

# ---------- Cleaning ----------
with t_clean:
    st.markdown(
        '<div class="section-note">Cleaning creates a separate copy for download. '
        'The other tabs keep using the filtered data.</div>',
        unsafe_allow_html=True,
    )
    miss = df.isna().sum()
    miss = miss[miss > 0]
    st.subheader("Missing values")
    if miss.empty:
        st.success("No missing values in the filtered data.")
    else:
        st.dataframe(miss.rename("missing").to_frame(), use_container_width=True)

    st.subheader("Build a cleaned copy")
    steps = st.multiselect(
        "Steps",
        ["Trim whitespace in text", "Drop duplicate rows",
         "Fill numeric gaps with median", "Drop rows with any missing value"],
        default=["Drop duplicate rows"],
        key=wkey("cl_steps"),
    )
    cleaned = df.copy()
    if "Trim whitespace in text" in steps:
        for c in cat_cols:
            cleaned[c] = cleaned[c].astype("string").str.strip()
    if "Drop duplicate rows" in steps:
        cleaned = cleaned.drop_duplicates()
    if "Fill numeric gaps with median" in steps and num_cols:
        cleaned[num_cols] = cleaned[num_cols].fillna(cleaned[num_cols].median())
    if "Drop rows with any missing value" in steps:
        cleaned = cleaned.dropna()

    st.write(f"**{len(cleaned):,}** rows after cleaning")
    st.download_button(
        "⬇️ Download cleaned CSV",
        cleaned.to_csv(index=False).encode(),
        "cleaned.csv",
        "text/csv",
    )

# ---------- Outliers ----------
with t_out:
    if not num_cols:
        st.info("No numeric columns to check for outliers.")
    else:
        c = st.selectbox("Column", num_cols, key=wkey("out_c"))
        method = st.radio("Method", ["IQR (1.5×)", "Z-score (|z| > 3)"],
                          horizontal=True, key=wkey("out_m"))
        x = df[c]
        if method.startswith("IQR"):
            q1, q3 = x.quantile([0.25, 0.75])
            iqr = q3 - q1
            mask = (x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)
        else:
            std = x.std(ddof=0)
            mask = ((x - x.mean()) / std).abs() > 3 if std and not pd.isna(std) \
                else pd.Series(False, index=x.index)
        mask = mask.fillna(False).astype(bool)

        m1, m2 = st.columns(2)
        m1.metric("Outliers", f"{int(mask.sum()):,}")
        m2.metric("Share of rows", f"{mask.mean():.1%}")
        show(px.box(df, y=c, points="outliers"))
        st.subheader("Flagged rows")
        st.dataframe(df[mask], hide_index=True, use_container_width=True)

# ---------- Forecast ----------
with t_fc:
    if not (dt_cols and num_cols):
        st.info("Forecasting needs a date column and a numeric column.")
    else:
        dcol = st.selectbox("Date column", dt_cols, key=wkey("fc_d"))
        vcol = st.selectbox("Value column", num_cols, key=wkey("fc_v"))
        horizon = st.slider("Months ahead", 1, 24, 6, key=wkey("fc_h"))

        monthly = (df[[dcol, vcol]].dropna(subset=[dcol])
                   .set_index(dcol)[vcol].resample("MS").mean())
        valid = monthly.notna().values
        n_valid = int(valid.sum())

        if n_valid < 3:
            st.warning("At least 3 months with data are needed to fit a trend.")
        else:
            pos = np.arange(len(monthly))
            slope, intercept = np.polyfit(pos[valid], monthly.values[valid], 1)
            fidx = pd.date_range(monthly.index[0], periods=len(monthly) + horizon, freq="MS")
            trend = slope * np.arange(len(fidx)) + intercept

            plot = pd.DataFrame({
                "Actual": monthly.reindex(fidx).values,
                "Linear trend": trend,
            }, index=fidx).rename_axis("Month").reset_index()
            show(px.line(plot, x="Month", y=["Actual", "Linear trend"]))
            st.caption("Linear trend on monthly averages. It ignores seasonality, "
                       "so treat it as a rough guide.")

# ---------- Insights ----------
with t_ins:
    findings = []

    miss_pct = df.isna().mean()
    for c in miss_pct[miss_pct > 0.2].index:
        findings.append(f"**{c}** is {miss_pct[c]:.0%} empty")

    const = [c for c in all_cols if df[c].nunique(dropna=True) <= 1]
    if const:
        findings.append("Columns with no variation: " + ", ".join(map(str, const)))

    dups = int(df.duplicated().sum())
    if dups:
        findings.append(f"{dups:,} duplicate rows")

    if len(num_cols) >= 2:
        corr = df[num_cols].corr()
        upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
        strong = upper[upper.abs() > 0.7].sort_values(key=lambda s: s.abs(), ascending=False)
        for (a, b), r in strong.head(10).items():
            direction = "positively" if r > 0 else "negatively"
            findings.append(f"**{a}** and **{b}** are strongly {direction} correlated (r = {r:.2f})")

        st.subheader("Correlation matrix")
        fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1,
                        color_continuous_scale="RdBu_r")
        show(fig, height=500)

    st.subheader("Key findings")
    if findings:
        for f in findings:
            st.markdown(f"- {f}")
    else:
        st.write("Nothing stands out in the filtered data.")
