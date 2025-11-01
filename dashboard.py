# dashboard.py — SEED workbook (sparse dates)
# DAILY section first (now includes rollup: Portfolio Total vs TSX Index)
# Intraday TSX chart, 2-dec % with alpha-only coloring,
# guaranteed Cons Disc & Telecom benchmarks, ticker in holdings.
# Title/subtitle updated for SEED.

import io, datetime as dt
from typing import Dict, List, Optional, Tuple
import numpy as np, pandas as pd
import plotly.express as px, plotly.graph_objects as go
import streamlit as st, yfinance as yf

APP_TITLE = "SEED Portfolio Updates"
SUB_TITLE = "Developed by Olivier Pontbriand, Strategist"
DEFAULT_TZ = "America/Toronto"
TSX_COMPOSITE = "^GSPTSE"

# Canonical sector names + aliases
SECTOR_ALIASES = {
    "Communication Services": "Telecom Services",
    "Telecommunications": "Telecom Services",
    "Telecommunication Services": "Telecom Services",
    "Consumer Discretionary": "Consumer Discretionary",
    "Consumer Staples": "Consumer Staples",
    "Energy": "Energy",
    "Financials": "Financials",
    "Industrials": "Industrials",
    "Information Technology": "Information Technology",
    "Materials": "Materials",
    "Real Estate": "Real Estate",
    "Utilities": "Utilities",
    "Healthcare": "Healthcare",
}
def normalize_sector(s: str) -> str:
    return SECTOR_ALIASES.get(s.strip(), s.strip())

# Sector indices (try first) and ETF/composite fallbacks
SECTOR_INDEX_CANDIDATES: Dict[str, List[str]] = {
    "Telecom Services": ["^TTTS"],            # TSX Capped Telecom Index (if Yahoo exposes it)
    "Consumer Discretionary": ["^TTCD"],      # TSX Capped Consumer Discretionary
    "Healthcare": ["^TTHC"],                  # TSX Capped Health Care
}
SECTOR_FALLBACKS: Dict[str, List[str]] = {
    "Telecom Services": ["BCE.TO", "RCI-B.TO", "T.TO"],  # equal-weight composite
    "Consumer Discretionary": ["ZCD.TO"],                # ETF proxy
    "Healthcare": ["WELL.TO", "CSH-UN.TO", "SIA.TO"],    # composite proxy
}
# Extra hard fallback for Consumer Discretionary (robust TSX composite)
CONSUMER_DISC_HARD_FALLBACK: List[str] = ["CTC-A.TO", "MG.TO", "DOO.TO", "QSR.TO", "LNR.TO", "GIL.TO"]

SECTOR_BENCHMARKS_BASE: Dict[str, List[str]] = {
    "Consumer Staples": ["XST.TO"],
    "Energy": ["XEG.TO"],
    "Financials": ["XFN.TO"],
    "Industrials": ["ZIN.TO"],
    "Information Technology": ["XIT.TO"],
    "Materials": ["XMA.TO"],
    "Real Estate": ["XRE.TO"],
    "Utilities": ["ZUT.TO"],
}

ALL_SECTORS = [
    "Telecom Services", "Consumer Discretionary", "Consumer Staples", "Energy",
    "Financials", "Industrials", "Information Technology", "Materials",
    "Real Estate", "Utilities", "Healthcare"
]

# ----------------- Robust Yahoo fetch -----------------
def _to_dt_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.index = pd.to_datetime(out.index).tz_localize(None)
    return out

def fetch_prices(tickers: List[str], start: Optional[str] = None, end: Optional[str] = None) -> pd.DataFrame:
    if not tickers: return pd.DataFrame()
    data = yf.download(tickers, start=start, end=end, interval="1d",
                       auto_adjust=True, progress=False, group_by="ticker",
                       threads=True, actions=False)
    if isinstance(data.columns, pd.MultiIndex):
        close = data.xs("Close", axis=1, level=1) if ("Close" in data.columns.get_level_values(1)) else data.xs("close", axis=1, level=1)
    else:
        if "Close" in data.columns: close = data[["Close"]]; close.columns = [tickers[0]]
        elif "close" in data.columns: close = data[["close"]]; close.columns = [tickers[0]]
        else:
            num = [c for c in data.columns if pd.api.types.is_numeric_dtype(data[c])]
            if not num: return pd.DataFrame()
            close = data[[num[0]]]; close.columns = [tickers[0]]
    close = _to_dt_index(close).sort_index().ffill(limit=3).dropna(how="all")
    for c in list(close.columns):
        if close[c].dropna().shape[0] < 3:
            close = close.drop(columns=c)
    return close

def fetch_intraday_series(ticker: str):
    """
    Try 1-day x 1-minute; fallback to 5 days x 5-min; finally last two daily points.
    Returns a pandas Series indexed by timestamp.
    """
    try:
        df = yf.download(ticker, period="1d", interval="1m", auto_adjust=True, progress=False, threads=True)
        if not df.empty and "Close" in df.columns:
            s = df["Close"]
            return _to_dt_index(s.to_frame()).iloc[:,0]
    except Exception:
        pass
    try:
        df = yf.download(ticker, period="5d", interval="5m", auto_adjust=True, progress=False, threads=True)
        if not df.empty and "Close" in df.columns:
            s = df["Close"]
            return _to_dt_index(s.to_frame()).iloc[:,0]
    except Exception:
        pass
    d = fetch_prices([ticker], start=(pd.Timestamp.today() - pd.Timedelta(days=7)).strftime("%Y-%m-%d"))
    if not d.empty:
        return d.iloc[:,0]
    return pd.Series(dtype=float)

# ----------------- Sparse helpers -----------------
def previous_available(series: pd.Series, target: pd.Timestamp, window_days: int = 14) -> Optional[pd.Timestamp]:
    s = series.dropna()
    s = s.loc[:target]
    if s.empty: return None
    candidate = s.index[-1]
    return candidate if (target - candidate).days <= window_days else None

def ytd_anchor(series: pd.Series) -> Optional[pd.Timestamp]:
    s = series.dropna()
    if s.empty: return None
    year = s.index[-1].year
    s_year = s[s.index.year == year]
    return s_year.index.min() if not s_year.empty else None

def pct_return(series: pd.Series, t0: pd.Timestamp, t1: pd.Timestamp) -> Optional[float]:
    try:
        s = series.dropna()
        p1 = s.loc[:t1].iloc[-1]
        p0 = s.loc[:t0].iloc[-1]
        if p0 == 0 or pd.isna(p0) or pd.isna(p1): return None
        return (p1 / p0) - 1.0
    except Exception:
        return None

# ----------------- Parse SEED “Daily Updates” -----------------
def detect_date_cols(df: pd.DataFrame, start_col:int=4):
    candidate_row = None
    for r in range(min(12, df.shape[0])):
        vals = df.iloc[r, start_col:].tolist()
        flags = [isinstance(v, (pd.Timestamp, dt.date, dt.datetime)) for v in vals]
        if sum(flags) >= 3: candidate_row = r; break
    idxs, labels = [], []
    for c in range(start_col, df.shape[1]):
        v = df.iat[candidate_row, c] if candidate_row is not None else None
        if isinstance(v, (pd.Timestamp, dt.date, dt.datetime)):
            idxs.append(c); labels.append(pd.to_datetime(v))
        else:
            idxs.append(c); labels.append(None)
    return idxs, labels

def parse_seed_daily_updates(xls_bytes: io.BytesIO):
    df = pd.read_excel(xls_bytes, sheet_name="Daily Updates", header=None)
    date_col_idxs, date_labels = detect_date_cols(df, start_col=4)
    if any(isinstance(x, pd.Timestamp) for x in date_labels):
        dl = pd.Series(date_labels).ffill().bfill()
        date_index = pd.to_datetime(dl.tolist())
    else:
        date_index = pd.Index(range(len(date_col_idxs)))

    current_sector = None
    sector_totals = {}
    portfolio_vals = []
    holdings_rows = []

    def row_is_sector_header(v) -> bool:
        return isinstance(v, str) and normalize_sector(v) in (ALL_SECTORS + list(SECTOR_ALIASES.keys()))

    for r in range(df.shape[0]):
        v0 = df.iat[r, 0]
        if row_is_sector_header(v0):
            current_sector = normalize_sector(v0); continue
        v3 = df.iat[r, 3] if df.shape[1] > 3 else None

        if isinstance(v0, str) and v0.strip().lower() == "total" and current_sector:
            vals = pd.to_numeric(df.iloc[r, date_col_idxs], errors="coerce").tolist()
            sector_totals[current_sector] = vals
            continue

        if isinstance(v0, str) and v0.strip().lower() == "portfolio" and str(v3).strip().lower() == "total":
            vals = pd.to_numeric(df.iloc[r, date_col_idxs], errors="coerce").tolist()
            portfolio_vals = vals
            continue

        # Holdings: [name, ticker?, current_price, quantity, value, dates...]
        c1 = df.iat[r, 1] if df.shape[1] > 1 else None  # ticker candidate
        c2 = df.iat[r, 2] if df.shape[1] > 2 else None
        c3 = df.iat[r, 3] if df.shape[1] > 3 else None
        c4 = df.iat[r, 4] if df.shape[1] > 4 else None
        if current_sector and isinstance(v0, str) and pd.api.types.is_number(c2) and pd.api.types.is_number(c3):
            name = v0.strip()
            ticker = str(c1).strip() if isinstance(c1, str) and len(str(c1).strip()) > 0 else ""
            price = float(c2) if pd.notna(c2) else np.nan
            qty = float(c3) if pd.notna(c3) else np.nan
            val = float(c4) if pd.notna(c4) else (price * qty if pd.notna(price) and pd.notna(qty) else np.nan)
            holdings_rows.append({
                "name": name, "ticker": ticker, "sector": current_sector,
                "quantity": qty, "current_price": price, "current_value": val
            })

    def to_series(vals: List[float]) -> pd.Series:
        s = pd.Series(vals, index=date_index, dtype="float64")
        s = s.replace(0.0, np.nan).dropna().sort_index()
        return s

    portfolio_series = to_series(portfolio_vals) if portfolio_vals else pd.Series(dtype=float)
    sector_series = {normalize_sector(sec): to_series(vals) for sec, vals in sector_totals.items() if to_series(vals).shape[0] > 0}

    holdings_table = pd.DataFrame(holdings_rows)
    if not holdings_table.empty:
        tot = holdings_table["current_value"].sum()
        if tot and tot > 0: holdings_table["weight"] = holdings_table["current_value"] / tot

    return portfolio_series, sector_series, holdings_table

# ----------------- Risk metrics -----------------
# ----- Frequency/anchor-aware risk metrics -----

class RiskMetrics:
    def __init__(self, beta, sharpe, stdev_annual, max_drawdown, freq_used: str, anchor_used: str, n_periods: int):
        self.beta = beta
        self.sharpe = sharpe
        self.stdev_annual = stdev_annual
        self.max_drawdown = max_drawdown
        self.freq_used = freq_used          # "daily" | "weekly" | "monthly"
        self.anchor_used = anchor_used      # "month-start" | "month-end" | "-"
        self.n_periods = n_periods

def _infer_freq(idx: pd.DatetimeIndex) -> str:
    if len(idx) < 3:
        return "monthly"
    gaps = np.diff(idx.values).astype("timedelta64[D]").astype(int)
    med = np.median(gaps)
    if med <= 3:
        return "daily"
    elif med <= 10:
        return "weekly"
    else:
        return "monthly"

def _infer_month_anchor(series: pd.Series) -> str:
    """Heuristic: first-of-month if median day <= 7; else month-end."""
    if series.empty:
        return "month-end"
    dom = pd.Series(series.index.day)
    return "month-start" if dom.median() <= 7 else "month-end"

def _annualization_factor(freq: str) -> float:
    return {"daily": 252.0, "weekly": 52.0, "monthly": 12.0}[freq]

def _resample_to_freq(s: pd.Series, freq: str, anchor: str) -> pd.Series:
    s = s.dropna().sort_index()
    if s.empty:
        return s
    if freq == "daily":
        cal = pd.date_range(s.index.min(), s.index.max(), freq="B")
        return s.reindex(cal).ffill()
    if freq == "weekly":
        return s.resample("W-FRI").last().ffill()
    # monthly
    if anchor == "month-start":
        return s.resample("MS").first().ffill()
    else:
        return s.resample("M").last().ffill()

def compute_risk_metrics(portfolio: pd.Series,
                         bench: pd.Series,
                         risk_free_annual: float = 0.0) -> RiskMetrics:
    p_raw = portfolio.dropna().sort_index()
    m_raw = bench.dropna().sort_index()
    if p_raw.empty or m_raw.empty:
        return RiskMetrics(None, None, None, None, "monthly", "-", 0)

    # infer cadence from overlap envelope
    base_idx = p_raw.index.union(m_raw.index).unique().sort_values()
    freq = _infer_freq(base_idx)

    # choose monthly anchor consistently
    anchor = "-"
    if freq == "monthly":
        anchor = _infer_month_anchor(p_raw)  # portfolio drives the choice

    p = _resample_to_freq(p_raw, freq, anchor)
    m = _resample_to_freq(m_raw, freq, anchor)

    common = p.index.intersection(m.index)
    p = p.loc[common]
    m = m.loc[common]

    rp = p.pct_change().dropna()
    rm = m.pct_change().dropna()
    ret = pd.concat([rp, rm], axis=1, join="inner").dropna()
    n = ret.shape[0]
    if n < 8:
        return RiskMetrics(None, None, None, None, freq, anchor, n)
    ret.columns = ["p", "m"]

    # per-period risk-free and excess returns
    per_year = _annualization_factor(freq)
    rf_period = (1.0 + risk_free_annual) ** (1.0 / per_year) - 1.0
    ex_p = ret["p"] - rf_period
    ex_m = ret["m"] - rf_period

    # beta (cov/var) with sample variance
    var_m = np.var(ex_m, ddof=1)
    beta = (np.cov(ex_p, ex_m, ddof=1)[0, 1] / var_m) if var_m > 0 else None

    # Sharpe and σ (annualized)
    mu, sd = ex_p.mean(), ex_p.std(ddof=1)
    sharpe = (mu / sd) * np.sqrt(per_year) if sd and sd > 0 else None
    stdev_annual = sd * np.sqrt(per_year) if sd and sd > 0 else None

    # Max drawdown on the resampled path (not excess)
    curve = (1 + ret["p"]).cumprod()
    peak = curve.cummax()
    mdd = (curve / peak - 1).min() if not curve.empty else None

    return RiskMetrics(beta, sharpe, stdev_annual, mdd, freq, anchor, n)

def compute_beta_recent_daily(portfolio: pd.Series,
                              bench: pd.Series,
                              days: int = 15) -> tuple[Optional[float], int]:
    """
    Beta from recent daily returns only (last ~15 calendar days).
    Uses plain OLS slope of rp ~ rm.
    Returns (beta, n_obs) or (None, n) if not enough points.
    """
    p = portfolio.dropna().sort_index()
    m = bench.dropna().sort_index()
    if p.empty or m.empty:
        return (None, 0)

    end = min(p.index.max(), m.index.max())
    start = end - pd.Timedelta(days=days)

    p = p.loc[(p.index >= start) & (p.index <= end)]
    m = m.loc[(m.index >= start) & (m.index <= end)]

    common = p.index.intersection(m.index)
    if len(common) < 6:
        return (None, len(common))

    rp = p.loc[common].pct_change().dropna()
    rm = m.loc[common].pct_change().dropna()
    common2 = rp.index.intersection(rm.index)
    if len(common2) < 5:
        return (None, len(common2))

    ex_p = rp.loc[common2]
    ex_m = rm.loc[common2]
    var_m = np.var(ex_m, ddof=1)
    beta = (np.cov(ex_p, ex_m, ddof=1)[0, 1] / var_m) if var_m > 0 else None
    return (float(beta) if beta is not None else None, len(common2))



# ----------------- UI -----------------
st.set_page_config(page_title=APP_TITLE, layout="wide")
st.title(APP_TITLE)
st.caption(SUB_TITLE)

with st.sidebar:
    file = st.file_uploader("Upload Excel/CSV", type=["xlsx","xls","csv"])
    fetch_tsx = st.checkbox("Fetch TSX benchmarks", value=True)
    start_date = st.date_input("History start", value=(pd.Timestamp.today() - pd.Timedelta(days=550))).strftime("%Y-%m-%d")

if not file:
    st.info("Upload your file to begin.")
    st.stop()

portfolio_series, sector_series, holdings_table = parse_seed_daily_updates(file)

# ----------------- DAILY SECTION (FIRST) -----------------
st.subheader("Daily")

def last_two_ret(s: pd.Series) -> Optional[float]:
    s = s.dropna().sort_index()
    if s.shape[0] < 2: return None
    p1, p0 = float(s.iloc[-1]), float(s.iloc[-2])
    if p0 == 0: return None
    return p1/p0 - 1.0

def fetch_sector_benchmark(sector: str, start: str) -> Optional[pd.Series]:
    sec = normalize_sector(sector)
    # 1) Index candidates
    for ticker in SECTOR_INDEX_CANDIDATES.get(sec, []):
        px = fetch_prices([ticker], start=start)
        if not px.empty: return px.iloc[:,0]
    # 2) First fallback group
    fall = SECTOR_FALLBACKS.get(sec) or SECTOR_BENCHMARKS_BASE.get(sec)
    if fall:
        px = fetch_prices(fall, start=start)
        if not px.empty:
            if px.shape[1] > 1:
                eq = px.pct_change().dropna().mean(axis=1)
                return (1+eq).cumprod()
            return px.iloc[:,0]
    # 3) Hard fallback for Consumer Discretionary (robust composite)
    if sec == "Consumer Discretionary":
        px = fetch_prices(CONSUMER_DISC_HARD_FALLBACK, start=start)
        if not px.empty:
            eq = px.pct_change().dropna().mean(axis=1)
            return (1+eq).cumprod()
    return None

# Build daily portfolio sector returns from workbook sector totals
daily_port_rows = []
for sec in ALL_SECTORS:
    s = sector_series.get(sec)
    r = last_two_ret(s) if s is not None else None
    daily_port_rows.append({"Sector": sec, "Daily Portfolio": r})
daily_port_df = pd.DataFrame(daily_port_rows)

# Build daily TSX sector returns
daily_tsx_rows = []
if fetch_tsx:
    start_lookback = (pd.Timestamp.today() - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
    for sec in ALL_SECTORS:
        s = fetch_sector_benchmark(sec, start=start_lookback)
        r = last_two_ret(s) if s is not None else None
        daily_tsx_rows.append({"Sector": sec, "Daily TSX": r})
daily_tsx_df = pd.DataFrame(daily_tsx_rows) if fetch_tsx else pd.DataFrame(columns=["Sector","Daily TSX"])

# Merge and compute alpha
daily_tbl = daily_port_df.merge(daily_tsx_df, on="Sector", how="left")
daily_tbl["Daily Alpha"] = daily_tbl["Daily Portfolio"] - daily_tbl["Daily TSX"]

# ---- NEW: add rollup row: Portfolio Total vs TSX Index ----
portfolio_total_ret = last_two_ret(portfolio_series) if not portfolio_series.empty else None
tsx_daily_series = fetch_prices([TSX_COMPOSITE], start=(pd.Timestamp.today() - pd.Timedelta(days=7)).strftime("%Y-%m-%d"))
tsx_daily_ret = last_two_ret(tsx_daily_series.iloc[:,0]) if (fetch_tsx and not tsx_daily_series.empty) else None
roll = {
    "Sector": "Portfolio Total",
    "Daily Portfolio": portfolio_total_ret,
    "Daily TSX": tsx_daily_ret,
    "Daily Alpha": (portfolio_total_ret - tsx_daily_ret) if (portfolio_total_ret is not None and tsx_daily_ret is not None) else None
}
daily_tbl = pd.concat([daily_tbl, pd.DataFrame([roll])], ignore_index=True)

# Format with 2 decimals; alpha-only coloring
def fmt_pct2(x):
    return "" if pd.isna(x) else f"{x*100:.2f}%"

disp = daily_tbl.copy()
styler = disp.style.format({
    "Daily Portfolio": fmt_pct2, "Daily TSX": fmt_pct2, "Daily Alpha": fmt_pct2
})
green = "color:#12B886; font-weight:600;"
red   = "color:#FA5252; font-weight:600;"
def alpha_only_style(row):
    styles = [""] * len(row)
    idx = {c:i for i,c in enumerate(disp.columns)}
    a = row.get("Daily Alpha")
    if pd.notna(a):
        styles[idx["Daily Alpha"]] = green if a > 0 else (red if a < 0 else "")
    return styles
styler = styler.apply(alpha_only_style, axis=1)

st.write(styler)

# Intraday TSX chart for the day
tsx_intraday = fetch_intraday_series(TSX_COMPOSITE) if fetch_tsx else pd.Series(dtype=float)
if not tsx_intraday.empty and tsx_intraday.shape[0] >= 2:
    fig_day = go.Figure()
    fig_day.add_trace(go.Scatter(x=tsx_intraday.index, y=tsx_intraday.values, mode="lines", name="TSX"))
    fig_day.update_layout(title="TSX Composite — Today", xaxis_title="Time", yaxis_title="Index Level")
    st.plotly_chart(fig_day, use_container_width=True)
else:
    st.caption("Intraday TSX data unavailable; showing daily tables only.")

# ----------------- OVERVIEW -----------------
st.subheader("Portfolio Overview")
if portfolio_series.empty:
    st.error("Could not reconstruct a portfolio time series from the upload.")
else:
    pv = portfolio_series.dropna().sort_index()
    last = pv.index[-1]
    now = pv.iloc[-1]
    prev_idx = previous_available(pv, last - pd.Timedelta(days=1), window_days=7)
    week_idx = previous_available(pv, last - pd.Timedelta(days=7), window_days=14)
    ytd_idx = ytd_anchor(pv)

    def chg(a, b):
        if a is None or b is None: return (np.nan, np.nan)
        v = pv.loc[a]; u = pv.loc[b]
        if pd.isna(v) or pd.isna(u) or u == 0: return (np.nan, np.nan)
        return (v - u, v/u - 1.0)

    daily_val, daily_pct = chg(last, prev_idx) if prev_idx else (np.nan, np.nan)
    weekly_val, weekly_pct = chg(last, week_idx) if week_idx else (np.nan, np.nan)
    ytd_val, ytd_pct = chg(last, ytd_idx) if ytd_idx else (np.nan, np.nan)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Value", f"${now:,.2f}")
    c2.metric("Daily Change", f"${daily_val:,.2f}" if pd.notna(daily_val) else "—",
              f"{daily_pct*100:,.2f}%" if pd.notna(daily_pct) else "—")
    c3.metric("Weekly Change", f"${weekly_val:,.2f}" if pd.notna(weekly_val) else "—",
              f"{weekly_pct*100:,.2f}%" if pd.notna(weekly_pct) else "—")
    c4.metric("YTD Change", f"${ytd_val:,.2f}" if pd.notna(ytd_val) else "—",
              f"{ytd_pct*100:,.2f}%" if pd.notna(ytd_pct) else "—")

# ----------------- WEEKLY/YTD SECTIONS -----------------
st.subheader("Sector Performance")

def sector_perf_from_totals(sector_ts: Dict[str,pd.Series]) -> pd.DataFrame:
    rows = []
    for sec, s in sector_ts.items():
        sec_norm = normalize_sector(sec)
        s = s.sort_index()
        if s.shape[0] < 2: continue
        last = s.index[-1]
        w_idx = previous_available(s, last - pd.Timedelta(days=7), window_days=14)
        y_idx = ytd_anchor(s)
        r_w = pct_return(s, w_idx, last) if w_idx else None
        r_y = pct_return(s, y_idx, last) if y_idx else None
        rows.append({"sector": sec_norm, "weekly_port": r_w, "ytd_port": r_y})
    return pd.DataFrame(rows)

perf_port = sector_perf_from_totals(sector_series) if sector_series else pd.DataFrame()

def compute_tsx_sector_returns() -> pd.DataFrame:
    start = (pd.Timestamp.today() - pd.Timedelta(days=550)).strftime("%Y-%m-%d")
    out = []
    for sec in ALL_SECTORS:
        s = fetch_sector_benchmark(sec, start=start)
        if s is None or s.dropna().shape[0] < 3:
            out.append({"sector": sec, "weekly_tsx": None, "ytd_tsx": None}); continue
        s = s.dropna().sort_index()
        last = s.index[-1]
        w_idx = previous_available(s, last - pd.Timedelta(days=7), window_days=14)
        y_idx = ytd_anchor(s)
        r_w = pct_return(s, w_idx, last) if w_idx else None
        r_y = pct_return(s, y_idx, last) if y_idx else None
        out.append({"sector": sec, "weekly_tsx": r_w, "ytd_tsx": r_y})
    return pd.DataFrame(out)

perf_tsx = compute_tsx_sector_returns() if fetch_tsx else pd.DataFrame()

if perf_port.empty and perf_tsx.empty:
    st.info("No sector data available yet.")
else:
    if not perf_port.empty: perf_port["sector"] = perf_port["sector"].map(normalize_sector)
    if not perf_tsx.empty: perf_tsx["sector"] = perf_tsx["sector"].map(normalize_sector)
    perf = perf_port.merge(perf_tsx, on="sector", how="left") if not perf_port.empty else perf_tsx
    perf = perf.sort_values("sector")

    # Alpha columns
    for a, b, d in [
        ("weekly_port", "weekly_tsx", "weekly_alpha"),
        ("ytd_port", "ytd_tsx", "ytd_alpha")
    ]:
        if a in perf.columns and b in perf.columns:
            perf[d] = perf[a] - perf[b]
        else:
            perf[d] = np.nan

    # Friendly headers + 2-decimal percent formatting
    cols_order = ["sector", "weekly_port", "weekly_tsx", "weekly_alpha", "ytd_port", "ytd_tsx", "ytd_alpha"]
    perf_view = perf[cols_order].copy()
    display_names = {
        "sector": "Sector",
        "weekly_port": "Weekly Portfolio",
        "weekly_tsx": "Weekly TSX",
        "weekly_alpha": "Weekly Alpha",
        "ytd_port": "YTD Portfolio",
        "ytd_tsx": "YTD TSX",
        "ytd_alpha": "YTD Alpha",
    }
    perf_disp = perf_view.rename(columns=display_names)

    def fmt_pct2(x):
        return "" if pd.isna(x) else f"{x*100:.2f}%"

    styler = perf_disp.style.format({
        "Weekly Portfolio": fmt_pct2, "Weekly TSX": fmt_pct2, "Weekly Alpha": fmt_pct2,
        "YTD Portfolio": fmt_pct2, "YTD TSX": fmt_pct2, "YTD Alpha": fmt_pct2
    })

    green = "color:#12B886; font-weight:600;"
    red   = "color:#FA5252; font-weight:600;"

    def alpha_only_style2(row):
        styles = [""] * len(row)
        idx = {c:i for i,c in enumerate(perf_disp.columns)}
        wa = row.get("Weekly Alpha")
        if pd.notna(wa):
            styles[idx["Weekly Alpha"]] = green if wa > 0 else (red if wa < 0 else "")
        ya = row.get("YTD Alpha")
        if pd.notna(ya):
            styles[idx["YTD Alpha"]] = green if ya > 0 else (red if ya < 0 else "")
        return styles

    styler = styler.apply(alpha_only_style2, axis=1)
    st.write(styler)

    # Weekly bars
    wlong = pd.melt(perf, id_vars=["sector"],
                    value_vars=[c for c in ["weekly_port","weekly_tsx"] if c in perf.columns],
                    var_name="Series", value_name="Weekly Return")
    if not wlong.empty:
        wlong["Series"] = wlong["Series"].map({"weekly_port":"Portfolio","weekly_tsx":"TSX"})
        st.plotly_chart(px.bar(wlong, x="sector", y="Weekly Return", color="Series",
                               barmode="group", title="Weekly Sector Performance: Portfolio vs TSX"),
                        use_container_width=True)

    # YTD bars
    ylong = pd.melt(perf, id_vars=["sector"],
                    value_vars=[c for c in ["ytd_port","ytd_tsx"] if c in perf.columns],
                    var_name="Series", value_name="YTD Return")
    if not ylong.empty:
        ylong["Series"] = ylong["Series"].map({"ytd_port":"Portfolio","ytd_tsx":"TSX"})
        st.plotly_chart(px.bar(ylong, x="sector", y="YTD Return", color="Series",
                               barmode="group", title="Year-to-Date Sector Performance: Portfolio vs TSX"),
                        use_container_width=True)

# ----------------- Portfolio vs TSX (YTD + last 8 days) -----------------
st.subheader("Portfolio vs TSX Composite")

def plot_portfolio_vs_tsx(pv: pd.Series, tsx: pd.Series, title: str):
    common_idx = pv.index.intersection(tsx.index)
    if len(common_idx) < 2:
        st.info("Not enough overlapping dates with TSX to plot.")
        return
    pv2, tsx2 = pv.loc[common_idx], tsx.loc[common_idx]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=pv2.index, y=pv2/pv2.iloc[0], mode="lines", name="Portfolio"))
    fig.add_trace(go.Scatter(x=tsx2.index, y=tsx2/tsx2.iloc[0], mode="lines", name="TSX"))
    fig.update_layout(title=title, xaxis_title="Date", yaxis_title="Index (start=1.0)")
    st.plotly_chart(fig, use_container_width=True)

if not portfolio_series.empty and fetch_tsx:
    bench = fetch_prices([TSX_COMPOSITE], start=(pd.Timestamp.today() - pd.Timedelta(days=550)).strftime("%Y-%m-%d"))
    if bench.empty:
        st.warning("Could not fetch TSX Composite.")
    else:
        tsx = bench.iloc[:,0].dropna().sort_index()
        pv = portfolio_series.dropna().sort_index()

        # YTD view starting Jan-1 (first available point that year)
        y_anchor = ytd_anchor(pv)
        if y_anchor:
            pv_ytd = pv.loc[pv.index >= y_anchor]
            tsx_ytd = tsx.loc[tsx.index >= y_anchor]
            plot_portfolio_vs_tsx(pv_ytd, tsx_ytd, "Indexed Value since Jan-1 (start = 1.0)")

        # Last 8 days view
        if pv.shape[0] >= 2:
            end_dt = pv.index[-1]
            start_8 = end_dt - pd.Timedelta(days=8)
            pv_8 = pv.loc[pv.index >= start_8]
            tsx_8 = tsx.loc[tsx.index >= start_8]
            plot_portfolio_vs_tsx(pv_8, tsx_8, "Indexed Value — Past 8 Days (start = 1.0)")


# Risk metrics (frequency + anchor aware for Sharpe/σ/MDD; recent-daily beta if available)
st.subheader("Risk Metrics")
ref_p = pv_ytd if y_anchor else pv
ref_m = tsx_ytd if y_anchor else tsx

rm = compute_risk_metrics(ref_p, ref_m, risk_free_annual=0.0)

# Try recent daily beta first (uses last ~15 calendar days), else fall back to rm.beta
beta_daily, n_beta = compute_beta_recent_daily(pv, tsx, days=15)
beta_show = beta_daily if beta_daily is not None else rm.beta

c1, c2, c3, c4 = st.columns(4)
c1.metric("Beta vs TSX", f"{beta_show:.2f}" if beta_show is not None else "—")
c2.metric("Sharpe (ann.)", f"{rm.sharpe:.2f}" if rm.sharpe is not None else "—")
c3.metric("σ (ann.)", f"{rm.stdev_annual:.2%}" if rm.stdev_annual is not None else "—")
c4.metric("Max Drawdown", f"{rm.max_drawdown:.2%}" if rm.max_drawdown is not None else "—")

if beta_daily is not None:
    st.caption(f"β from recent daily returns (n={n_beta}); Sharpe/σ/MDD from {rm.freq_used} cadence ({rm.anchor_used}).")
else:
    st.caption(f"β from {rm.freq_used} cadence ({rm.anchor_used}); Sharpe/σ/MDD same. Periods used: {rm.n_periods}.")


# ----------------- Holdings -----------------
st.subheader("Holdings")
if 'holdings_table' in locals() and not holdings_table.empty:
    if "ticker" not in holdings_table.columns:
        holdings_table["ticker"] = ""
    show = holdings_table.copy()
    money = ["current_price","current_value"]; pct_cols = ["weight"]
    for c in show.columns:
        if c in money: show[c] = show[c].map(lambda x: f"${x:,.2f}" if pd.notna(x) else "")
        if c in pct_cols: show[c] = show[c].map(lambda x: f"{x*100:,.2f}%" if pd.notna(x) else "")
    ordered = [c for c in ["ticker","name","sector","quantity","current_price","current_value","weight"] if c in show.columns]
    st.dataframe(show[ordered], use_container_width=True, hide_index=True)
else:
    st.caption("Holdings come from sector sections in the workbook.")

# ----------------- Export -----------------
st.subheader("Export")
if 'holdings_table' in locals() and not holdings_table.empty:
    st.download_button("Download holdings as CSV",
                       holdings_table.to_csv(index=False).encode("utf-8"),
                       file_name="holdings_export.csv", mime="text/csv")
