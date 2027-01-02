"""Pure calculation helpers for Fundamental & Technical stock metrics.

Fixes carried over from the original Stock.ipynb review:
1. Payout Ratio is always stored in percent (%) and safely handles None.
2. Dividends and annual average closing prices are joined by exact calendar Year
   instead of positional .iloc indexing.
3. Both D/E Ratio definitions are computed and stored separately:
   - de_liabilities: Total Liabilities (NMI) / Stockholders Equity
   - de_debt: Total Debt / Stockholders Equity
4. EPS CAGR requires both start and end EPS > 0 and drops NaNs before indexing.
5. FCF 3Y consecutive check aligns dates between Operating Cash Flow and CapEx
   and handles NaN values safely.
6. Technical RSI uses Wilder's smoothing (ewm alpha=1/period, adjust=False) and
   MACD/EMAs use adjust=False to match TradingView / standard charting platforms.
7. All outputs are flat scalar values (no embedded pd.Series or np.ndarray).
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Optional

import numpy as np
import pandas as pd


def to_float(value: Any) -> Optional[float]:
    """Safely convert a value to a finite Python float, or None."""
    try:
        if value is None:
            return None
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    except (TypeError, ValueError):
        return None


def round_opt(value: Optional[float], ndigits: int = 2) -> Optional[float]:
    """Round a float if not None."""
    if value is None:
        return None
    return round(value, ndigits)


def pick_row(df: Optional[pd.DataFrame], candidates: list[str]) -> Optional[pd.Series]:
    """Return the first matching row Series from a yfinance statement DataFrame."""
    if df is None or df.empty:
        return None
    idx = df.index
    for name in candidates:
        if name in idx:
            row = df.loc[name]
            # Handle rare duplicate index rows
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            return row
    return None


def sort_statement_cols_desc(series: pd.Series) -> pd.Series:
    """Sort a yfinance statement row newest-date-first and drop NaNs."""
    s = pd.Series(series).dropna()
    if s.empty:
        return s
    try:
        dt_index = pd.to_datetime(s.index)
        s = s.copy()
        s.index = dt_index
        s = s.sort_index(ascending=False)
    except Exception:
        pass
    return s


def latest_value(df: Optional[pd.DataFrame], candidates: list[str]) -> Optional[float]:
    """Return the most recent non-NaN value from candidate rows."""
    row = pick_row(df, candidates)
    if row is None:
        return None
    s = sort_statement_cols_desc(row)
    if s.empty:
        return None
    return to_float(s.iloc[0])


def values_recent(
    df: Optional[pd.DataFrame],
    candidates: list[str],
    n: int,
) -> list[float]:
    """Return up to n most recent non-NaN float values (newest -> oldest)."""
    row = pick_row(df, candidates)
    if row is None:
        return []
    s = sort_statement_cols_desc(row)
    vals: list[float] = []
    for v in s.values:
        fv = to_float(v)
        if fv is not None:
            vals.append(fv)
            if len(vals) >= n:
                break
    return vals


def is_reit_or_fund(ticker: str, info: dict[str, Any]) -> bool:
    """Heuristic check for Thai REITs / Property Funds / Infrastructure Funds."""
    sym = ticker.upper().replace(".BK", "")
    fund_suffixes = ("REIT", "IFF", "IF", "PF", "GIF", "HOP", "OTEL", "TIF1")
    if any(sym.endswith(sfx) for sfx in fund_suffixes) and sym not in ("KIF",):
        return True
    name = str(info.get("longName") or info.get("shortName") or "").upper()
    industry = str(info.get("industry") or "").upper()
    keywords = ("REIT", "REAL ESTATE INVESTMENT", "INFRASTRUCTURE FUND", "PROPERTY FUND")
    if any(kw in name for kw in keywords) or any(kw in industry for kw in keywords):
        return True
    return False


def is_financial_sector(info: dict[str, Any]) -> bool:
    """Check whether a stock belongs to Financial Services / Banking / Insurance."""
    sector = str(info.get("sector") or "").lower()
    return "financial" in sector


def compute_annual_avg_prices(hist: Optional[pd.DataFrame]) -> dict[int, float]:
    """Compute average Close price keyed by calendar year."""
    if hist is None or hist.empty or "Close" not in hist.columns:
        return {}
    close = hist["Close"].dropna()
    if close.empty:
        return {}
    years = pd.to_datetime(close.index).year
    grouped = close.groupby(years).mean()
    return {int(year): float(price) for year, price in grouped.items() if to_float(price) not in (None, 0.0)}


def compute_annual_dividends(dividends: Optional[pd.Series]) -> dict[int, float]:
    """Sum dividend payouts keyed by calendar year."""
    if dividends is None or dividends.empty:
        return {}
    divs = dividends.dropna()
    if divs.empty:
        return {}
    years = pd.to_datetime(divs.index).year
    grouped = divs.groupby(years).sum()
    return {int(year): float(amt) for year, amt in grouped.items() if to_float(amt) is not None}


def compute_trailing_12m_dividend(
    dividends: Optional[pd.Series],
    reference_date: Optional[pd.Timestamp] = None,
) -> Optional[float]:
    """Sum dividends paid during the trailing 365 days."""
    if dividends is None or dividends.empty:
        return 0.0
    divs = dividends.dropna()
    if divs.empty:
        return 0.0
    try:
        idx = pd.to_datetime(divs.index)
        tz = getattr(idx, "tz", None)
        ref = reference_date if reference_date is not None else pd.Timestamp.now(tz=tz)
        if tz is not None and ref.tzinfo is None:
            ref = ref.tz_localize(tz)
        elif tz is None and ref.tzinfo is not None:
            ref = ref.tz_localize(None)
        cutoff = ref - pd.Timedelta(days=365)
        recent = divs[idx >= cutoff]
        return float(recent.sum()) if not recent.empty else 0.0
    except Exception:
        return None


def compute_dividend_history_by_year(
    avg_prices: dict[int, float],
    annual_divs: dict[int, float],
    n_years: int = 3,
    current_year: Optional[int] = None,
) -> dict[str, Any]:
    """Join dividends and average close prices by EXACT calendar year.

    Uses the most recent `n_years` completed/active years present in `avg_prices`
    (capped at `current_year` if provided), so missing dividend years accurately
    produce 0.0 instead of shifting older dividends into newer price years.
    """
    if not avg_prices:
        return {
            "div_y1_year": None, "div_y1": None, "avg_price_y1": None, "div_yield_y1_pct": None,
            "div_y2_year": None, "div_y2": None, "avg_price_y2": None, "div_yield_y2_pct": None,
            "div_y3_year": None, "div_y3": None, "avg_price_y3": None, "div_yield_y3_pct": None,
            "avg_div_yield_3y_pct": None,
        }

    # Prefer up to 3 latest years available in price history (newest first)
    all_years = sorted(avg_prices.keys(), reverse=True)
    if current_year is not None:
        all_years = [y for y in all_years if y <= current_year]
    # If current year has very little price history, still include it if dividends exist,
    # otherwise start from the latest year in price data.
    target_years = all_years[:n_years]

    result: dict[str, Any] = {}
    yields: list[float] = []
    for i in range(1, n_years + 1):
        if i <= len(target_years):
            yr = target_years[i - 1]
            price = avg_prices.get(yr)
            # If the year appears in price history, no dividend payout in that year means 0.0
            div_amt = annual_divs.get(yr, 0.0) if annual_divs else 0.0
            dy_pct = None
            if price is not None and price > 0:
                dy_pct = (div_amt / price) * 100.0
                yields.append(dy_pct)
            result[f"div_y{i}_year"] = yr
            result[f"div_y{i}"] = round_opt(div_amt, 4)
            result[f"avg_price_y{i}"] = round_opt(price, 2)
            result[f"div_yield_y{i}_pct"] = round_opt(dy_pct, 2)
        else:
            result[f"div_y{i}_year"] = None
            result[f"div_y{i}"] = None
            result[f"avg_price_y{i}"] = None
            result[f"div_yield_y{i}_pct"] = None

    result["avg_div_yield_3y_pct"] = round_opt(sum(yields) / len(yields), 2) if yields else None
    return result


def compute_eps_cagr(
    income_stmt: Optional[pd.DataFrame],
    years: int = 3,
) -> tuple[Optional[float], Optional[str]]:
    """Compute EPS CAGR (%) using strictly positive start and end EPS.

    Returns (cagr_pct, note).
    """
    row = pick_row(
        income_stmt,
        ["Diluted EPS", "Basic EPS", "Diluted EPS (GAAP)", "Basic EPS (GAAP)", "EPS (Diluted)"],
    )
    if row is None:
        return None, "missing_eps"
    s = sort_statement_cols_desc(row)
    vals = [to_float(v) for v in s.values]
    vals = [v for v in vals if v is not None]
    needed = years + 1
    if len(vals) < needed:
        return None, f"insufficient_years({len(vals)}/{needed})"
    eps_end = vals[0]
    eps_start = vals[years]
    if eps_start is None or eps_end is None or eps_start == 0:
        return None, "zero_or_none"
    if eps_start < 0 or eps_end < 0:
        return None, "negative_eps"
    try:
        cagr_pct = ((eps_end / eps_start) ** (1.0 / years) - 1.0) * 100.0
        return round_opt(cagr_pct, 2), None
    except Exception:
        return None, "calc_error"


def compute_fcf_3y(
    cashflow_stmt: Optional[pd.DataFrame],
    years_required: int = 3,
) -> tuple[Optional[bool], Optional[float], Optional[float], Optional[float]]:
    """Align OCF and CapEx by statement date and compute annual FCF.

    Returns (fcf_positive_all_3y, fcf_y1, fcf_y2, fcf_y3) where y1 is newest.
    """
    ocf_row = pick_row(
        cashflow_stmt,
        ["Operating Cash Flow", "Total Cash From Operating Activities"],
    )
    capex_row = pick_row(
        cashflow_stmt,
        ["Capital Expenditure", "Capital Expenditures", "Purchase Of Property Plant Equipment"],
    )
    if ocf_row is None or capex_row is None:
        return None, None, None, None

    ocf_s = sort_statement_cols_desc(ocf_row)
    capex_s = sort_statement_cols_desc(capex_row)
    if ocf_s.empty or capex_s.empty:
        return None, None, None, None

    # Align by exact column timestamp (or year if date differs slightly)
    aligned = pd.DataFrame({"ocf": ocf_s, "capex": capex_s}).dropna()
    if aligned.empty:
        # Fallback: align by calendar year
        ocf_y = ocf_s.copy()
        capex_y = capex_s.copy()
        ocf_y.index = pd.to_datetime(ocf_y.index).year
        capex_y.index = pd.to_datetime(capex_y.index).year
        ocf_y = ocf_y[~ocf_y.index.duplicated(keep="first")]
        capex_y = capex_y[~capex_y.index.duplicated(keep="first")]
        aligned = pd.DataFrame({"ocf": ocf_y, "capex": capex_y}).dropna()

    if aligned.empty:
        return None, None, None, None

    aligned = aligned.sort_index(ascending=False)
    # In yfinance CapEx is typically negative; if positive, subtract it? Keep standard OCF + CapEx
    # only when CapEx <= 0, else OCF - |CapEx| to guard against rare positive sign conventions.
    fcf_vals: list[float] = []
    for _, row in aligned.head(years_required).iterrows():
        ocf = to_float(row["ocf"])
        capex = to_float(row["capex"])
        if ocf is None or capex is None:
            continue
        fcf = ocf - abs(capex)
        fcf_vals.append(fcf)

    fcf_y1 = fcf_vals[0] if len(fcf_vals) >= 1 else None
    fcf_y2 = fcf_vals[1] if len(fcf_vals) >= 2 else None
    fcf_y3 = fcf_vals[2] if len(fcf_vals) >= 3 else None

    if len(fcf_vals) < years_required:
        return False, fcf_y1, fcf_y2, fcf_y3
    return all(v > 0 for v in fcf_vals[:years_required]), fcf_y1, fcf_y2, fcf_y3


def compute_roe_pct(
    net_income: Optional[float],
    equity_vals: list[float],
    use_avg_equity: bool = True,
) -> Optional[float]:
    """Compute ROE in percent (%)."""
    if net_income is None or not equity_vals:
        return None
    if use_avg_equity and len(equity_vals) >= 2:
        denom = (equity_vals[0] + equity_vals[1]) / 2.0
    else:
        denom = equity_vals[0]
    if denom is None or denom <= 0:
        return None
    return round_opt((net_income / denom) * 100.0, 2)


def compute_payout_ratio_pct(
    info: dict[str, Any],
    cashflow_stmt: Optional[pd.DataFrame],
    net_income: Optional[float],
) -> Optional[float]:
    """Return Dividend Payout Ratio ALWAYS in percent (e.g., 55.0 = 55%).

    Uses info['payoutRatio'] first (which yfinance returns as a decimal fraction,
    e.g. 0.55), then falls back to |Cash Dividends Paid| / Net Income.
    """
    raw = to_float(info.get("payoutRatio")) if info else None
    if raw is not None and raw >= 0:
        return round_opt(raw * 100.0, 2)

    div_paid = latest_value(
        cashflow_stmt,
        ["Cash Dividends Paid", "Dividends Paid", "Common Stock Dividend Paid"],
    )
    if div_paid is not None and net_income is not None and net_income > 0:
        return round_opt((abs(div_paid) / net_income) * 100.0, 2)
    return None


def extract_fundamental_metrics(
    ticker: str,
    info: dict[str, Any],
    balance_sheet: Optional[pd.DataFrame],
    income_stmt: Optional[pd.DataFrame],
    cashflow_stmt: Optional[pd.DataFrame],
    hist_long: Optional[pd.DataFrame],
    dividends: Optional[pd.Series],
    market_price_fallback: Optional[float] = None,
) -> dict[str, Any]:
    """Extract all flat Fundamental metrics for a single ticker."""
    info = info or {}
    now_year = datetime.now().year

    # Price & valuation
    market_price = to_float(info.get("currentPrice")) or to_float(info.get("regularMarketPrice")) or market_price_fallback
    book_value = to_float(info.get("bookValue"))
    shares_out = to_float(info.get("sharesOutstanding"))
    if shares_out is None:
        shares_out = latest_value(
            balance_sheet,
            ["Ordinary Shares Number", "Share Issued"],
        )

    # Balance Sheet
    total_assets = latest_value(balance_sheet, ["Total Assets"])
    total_liabilities = latest_value(
        balance_sheet,
        ["Total Liabilities Net Minority Interest", "Total Liabilities"],
    )
    equity_vals = values_recent(
        balance_sheet,
        ["Common Stock Equity", "Stockholders Equity", "Total Stockholder Equity"],
        n=2,
    )
    total_equity = equity_vals[0] if equity_vals else None
    total_debt = latest_value(balance_sheet, ["Total Debt"])
    if total_debt is None:
        total_debt = to_float(info.get("totalDebt"))

    if book_value is None and total_equity is not None and shares_out and shares_out > 0:
        book_value = total_equity / shares_out

    cash_and_sti = latest_value(
        balance_sheet,
        ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"],
    )
    cash_only = latest_value(balance_sheet, ["Cash And Cash Equivalents"])
    cash_value = cash_and_sti if cash_and_sti is not None else cash_only

    # Income Statement
    ni_vals_3 = values_recent(income_stmt, ["Net Income", "Net Income Common Stockholders"], n=3)
    net_income_y1 = ni_vals_3[0] if len(ni_vals_3) >= 1 else None
    net_income_y2 = ni_vals_3[1] if len(ni_vals_3) >= 2 else None
    net_income_y3 = ni_vals_3[2] if len(ni_vals_3) >= 3 else None
    net_income_sum_3y = sum(ni_vals_3) if len(ni_vals_3) >= 1 else None
    profitable_3y = (len(ni_vals_3) >= 3 and all(v > 0 for v in ni_vals_3)) if ni_vals_3 else False

    operating_cost = latest_value(
        income_stmt,
        ["Operating Expense", "Operating Expenses", "Total Operating Expenses", "Selling General And Administration", "Selling General and Administrative"],
    )

    total_revenue = latest_value(income_stmt, ["Total Revenue", "Operating Revenue"])
    if total_revenue is None:
        total_revenue = to_float(info.get("totalRevenue"))

    pe_ratio = to_float(info.get("trailingPE"))
    eps_ttm = to_float(info.get("trailingEps"))
    market_cap = to_float(info.get("marketCap"))

    # Valuation & Financial Ratios
    pb_ratio = None
    if market_price is not None and book_value is not None and book_value > 0:
        pb_ratio = market_price / book_value

    # BOTH D/E definitions stored separately so user can switch in UI
    de_liabilities = None
    if total_liabilities is not None and total_equity is not None and total_equity > 0:
        de_liabilities = total_liabilities / total_equity

    de_debt = None
    if total_debt is not None and total_equity is not None and total_equity > 0:
        de_debt = total_debt / total_equity

    roe_pct = compute_roe_pct(net_income_y1, equity_vals, use_avg_equity=True)
    roa_pct = None
    if net_income_y1 is not None and total_assets is not None and total_assets > 0:
        roa_pct = (net_income_y1 / total_assets) * 100.0

    cash_cover_months = None
    if cash_value is not None and operating_cost is not None and operating_cost > 0:
        cash_cover_months = cash_value / (operating_cost / 12.0)

    eps_cagr_pct, eps_cagr_note = compute_eps_cagr(income_stmt, years=3)
    fcf_pos_3y, fcf_y1, fcf_y2, fcf_y3 = compute_fcf_3y(cashflow_stmt, years_required=3)
    payout_ratio_pct = compute_payout_ratio_pct(info, cashflow_stmt, net_income_y1)

    # Dividends joined by exact calendar Year
    avg_prices = compute_annual_avg_prices(hist_long)
    annual_divs = compute_annual_dividends(dividends)
    div_hist = compute_dividend_history_by_year(avg_prices, annual_divs, n_years=3, current_year=now_year)

    trailing_12m_div = compute_trailing_12m_dividend(dividends)
    div_yield_ttm_pct = None
    if trailing_12m_div is not None and market_price is not None and market_price > 0:
        div_yield_ttm_pct = (trailing_12m_div / market_price) * 100.0

    # Net Income 3Y vs Total Liabilities ratio
    ni3y_vs_liab = None
    if net_income_sum_3y is not None and total_liabilities is not None:
        ni3y_vs_liab = net_income_sum_3y - total_liabilities

    return {
        "ticker": ticker,
        "name": info.get("shortName") or info.get("longName") or ticker,
        "sector": info.get("sector") or "Unknown",
        "industry": info.get("industry") or "Unknown",
        "is_reit_or_fund": is_reit_or_fund(ticker, info),
        "is_financial": is_financial_sector(info),
        "market_price": round_opt(market_price, 2),
        "market_cap": market_cap,
        "book_value": round_opt(book_value, 3),
        "pe_ratio": round_opt(pe_ratio, 2),
        "pb_ratio": round_opt(pb_ratio, 2),
        "eps_ttm": round_opt(eps_ttm, 3),
        "total_revenue": total_revenue,
        "total_assets": total_assets,
        "total_liabilities": total_liabilities,
        "total_debt": total_debt,
        "total_equity": total_equity,
        "cash_and_sti": cash_value,
        "operating_cost": operating_cost,
        "net_income_y1": net_income_y1,
        "net_income_y2": net_income_y2,
        "net_income_y3": net_income_y3,
        "net_income_sum_3y": net_income_sum_3y,
        "ni3y_minus_liab": ni3y_vs_liab,
        "profitable_3y": bool(profitable_3y),
        "de_liabilities": round_opt(de_liabilities, 2),
        "de_debt": round_opt(de_debt, 2),
        "roe_pct": round_opt(roe_pct, 2),
        "roa_pct": round_opt(roa_pct, 2),
        "cash_cover_months": round_opt(cash_cover_months, 2),
        "eps_cagr_pct": eps_cagr_pct,
        "eps_cagr_note": eps_cagr_note or "",
        "fcf_pos_3y": bool(fcf_pos_3y) if fcf_pos_3y is not None else False,
        "fcf_y1": fcf_y1,
        "fcf_y2": fcf_y2,
        "fcf_y3": fcf_y3,
        "payout_ratio_pct": payout_ratio_pct,
        "div_ttm": round_opt(trailing_12m_div, 4),
        "div_yield_ttm_pct": round_opt(div_yield_ttm_pct, 2),
        **div_hist,
    }


def calculate_rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    """Calculate RSI using Wilder's smoothing (matches TradingView / Streaming)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # When avg_loss is 0 and avg_gain > 0 -> RSI is 100; both 0 -> 50
    rsi = rsi.where(~((avg_loss == 0) & (avg_gain > 0)), 100.0)
    rsi = rsi.where(~((avg_loss == 0) & (avg_gain == 0)), 50.0)
    return rsi


def compute_technical_series(
    df: pd.DataFrame,
    ma_short: int = 50,
    ma_long: int = 200,
    rsi_period: int = 14,
    macd_fast: int = 12,
    macd_slow: int = 26,
    macd_signal: int = 9,
    vol_ma_period: int = 20,
) -> pd.DataFrame:
    """Add Technical indicators to an OHLCV DataFrame."""
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    out = out.dropna(subset=["Close"])
    out["MA_SHORT"] = out["Close"].rolling(ma_short).mean()
    out["MA_LONG"] = out["Close"].rolling(ma_long).mean()
    out["RSI"] = calculate_rsi_wilder(out["Close"], period=rsi_period)

    ema_fast = out["Close"].ewm(span=macd_fast, adjust=False).mean()
    ema_slow = out["Close"].ewm(span=macd_slow, adjust=False).mean()
    out["MACD"] = ema_fast - ema_slow
    out["MACD_Signal"] = out["MACD"].ewm(span=macd_signal, adjust=False).mean()
    out["MACD_Hist"] = out["MACD"] - out["MACD_Signal"]

    if "Volume" in out.columns:
        out["VOL_MA"] = out["Volume"].rolling(vol_ma_period).mean()
    else:
        out["VOL_MA"] = np.nan

    # Average True Range (Wilder's 14-period ATR)
    if {"High", "Low", "Close"}.issubset(out.columns):
        prev_close = out["Close"].shift(1)
        tr = pd.concat(
            [
                (out["High"] - out["Low"]).abs(),
                (out["High"] - prev_close).abs(),
                (out["Low"] - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        out["ATR14"] = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    else:
        out["ATR14"] = np.nan
    return out


def extract_technical_metrics(
    ticker: str,
    df: Optional[pd.DataFrame],
    ma_short: int = 50,
    ma_long: int = 200,
    rsi_period: int = 14,
    macd_fast: int = 12,
    macd_slow: int = 26,
    macd_signal: int = 9,
    vol_ma_period: int = 20,
) -> dict[str, Any]:
    """Compute flat latest Technical indicator snapshot for a single ticker."""
    empty = {
        "ticker": ticker,
        "tech_close": None,
        "tech_date": None,
        "tech_bars": 0,
        "chg_1d_pct": None,
        "chg_1m_pct": None,
        "chg_3m_pct": None,
        "ma20": None,
        "ma50": None,
        "ma200": None,
        "ma200_rising": False,
        "price_vs_ma50_pct": None,
        "price_vs_ma200_pct": None,
        "rsi": None,
        "macd": None,
        "macd_signal": None,
        "macd_hist": None,
        "macd_hist_rising": False,
        "macd_cross_up_3d": False,
        "volume": None,
        "vol_ma20": None,
        "vol_ratio": None,
        "avg_daily_value_20d": None,
        "atr14": None,
        "atr_pct": None,
        "high_52w": None,
        "low_52w": None,
        "from_52w_high_pct": None,
    }
    if df is None or df.empty:
        return empty

    work = df.copy()
    if isinstance(work.columns, pd.MultiIndex):
        work.columns = work.columns.get_level_values(0)
    if "Close" not in work.columns:
        return empty
    work = work.dropna(subset=["Close"])
    if work.empty:
        return empty

    work = compute_technical_series(
        work,
        ma_short=ma_short,
        ma_long=ma_long,
        rsi_period=rsi_period,
        macd_fast=macd_fast,
        macd_slow=macd_slow,
        macd_signal=macd_signal,
        vol_ma_period=vol_ma_period,
    )
    ma20_series = work["Close"].rolling(20).mean()
    last = work.iloc[-1]
    close_val = to_float(last["Close"])
    ma50_val = to_float(last["MA_SHORT"])
    ma200_val = to_float(last["MA_LONG"])
    ma20_val = to_float(ma20_series.iloc[-1])
    rsi_val = to_float(last["RSI"])
    macd_val = to_float(last["MACD"])
    macd_sig_val = to_float(last["MACD_Signal"])
    macd_hist_val = to_float(last["MACD_Hist"])
    vol_val = to_float(last["Volume"]) if "Volume" in last else None
    vol_ma_val = to_float(last["VOL_MA"]) if "VOL_MA" in last else None
    atr14_val = to_float(last["ATR14"]) if "ATR14" in last else None

    vol_ratio = None
    if vol_val is not None and vol_ma_val is not None and vol_ma_val > 0:
        vol_ratio = vol_val / vol_ma_val

    avg_daily_value_20d = None
    if close_val is not None and vol_ma_val is not None and vol_ma_val > 0:
        avg_daily_value_20d = close_val * vol_ma_val

    atr_pct = None
    if atr14_val is not None and close_val is not None and close_val > 0:
        atr_pct = (atr14_val / close_val) * 100.0

    # MA200 rising compared to 20 trading days ago
    ma200_rising = False
    if len(work) >= 21 and ma200_val is not None:
        ma200_prev = to_float(work["MA_LONG"].iloc[-21])
        if ma200_prev is not None:
            ma200_rising = ma200_val > ma200_prev

    # MACD Histogram rising vs previous bar
    macd_hist_rising = False
    if len(work) >= 2 and macd_hist_val is not None:
        prev_hist = to_float(work["MACD_Hist"].iloc[-2])
        if prev_hist is not None:
            macd_hist_rising = macd_hist_val > prev_hist

    # Fresh MACD bullish crossover within last 3 bars (and still above signal today)
    macd_cross_up_3d = False
    if len(work) >= 4 and macd_val is not None and macd_sig_val is not None and macd_val > macd_sig_val:
        recent_hist = work["MACD_Hist"].iloc[-4:]
        if not recent_hist.isna().any():
            vals = recent_hist.values
            for j in range(1, len(vals)):
                if vals[j - 1] <= 0.0 and vals[j] > 0.0:
                    macd_cross_up_3d = True
                    break

    def _pct_change_back(bars: int) -> Optional[float]:
        if len(work) > bars and close_val is not None:
            prev = to_float(work["Close"].iloc[-(bars + 1)])
            if prev is not None and prev > 0:
                return round_opt(((close_val / prev) - 1.0) * 100.0, 2)
        return None

    tail_252 = work.tail(252)
    high_52w = to_float(tail_252["High"].max()) if "High" in tail_252.columns else to_float(tail_252["Close"].max())
    low_52w = to_float(tail_252["Low"].min()) if "Low" in tail_252.columns else to_float(tail_252["Close"].min())
    from_52w_high = None
    if close_val is not None and high_52w is not None and high_52w > 0:
        from_52w_high = round_opt(((close_val / high_52w) - 1.0) * 100.0, 2)

    price_vs_ma50 = None
    if close_val is not None and ma50_val is not None and ma50_val > 0:
        price_vs_ma50 = round_opt(((close_val / ma50_val) - 1.0) * 100.0, 2)

    price_vs_ma200 = None
    if close_val is not None and ma200_val is not None and ma200_val > 0:
        price_vs_ma200 = round_opt(((close_val / ma200_val) - 1.0) * 100.0, 2)

    tech_date = None
    try:
        tech_date = pd.to_datetime(work.index[-1]).strftime("%Y-%m-%d")
    except Exception:
        pass

    return {
        "ticker": ticker,
        "tech_close": round_opt(close_val, 2),
        "tech_date": tech_date,
        "tech_bars": int(len(work)),
        "chg_1d_pct": _pct_change_back(1),
        "chg_1m_pct": _pct_change_back(21),
        "chg_3m_pct": _pct_change_back(63),
        "ma20": round_opt(ma20_val, 2),
        "ma50": round_opt(ma50_val, 2),
        "ma200": round_opt(ma200_val, 2),
        "ma200_rising": bool(ma200_rising),
        "price_vs_ma50_pct": price_vs_ma50,
        "price_vs_ma200_pct": price_vs_ma200,
        "rsi": round_opt(rsi_val, 2),
        "macd": round_opt(macd_val, 3),
        "macd_signal": round_opt(macd_sig_val, 3),
        "macd_hist": round_opt(macd_hist_val, 3),
        "macd_hist_rising": bool(macd_hist_rising),
        "macd_cross_up_3d": bool(macd_cross_up_3d),
        "volume": int(vol_val) if vol_val is not None else None,
        "vol_ma20": int(vol_ma_val) if vol_ma_val is not None else None,
        "vol_ratio": round_opt(vol_ratio, 2),
        "avg_daily_value_20d": round_opt(avg_daily_value_20d, 0),
        "atr14": round_opt(atr14_val, 3),
        "atr_pct": round_opt(atr_pct, 2),
        "high_52w": round_opt(high_52w, 2),
        "low_52w": round_opt(low_52w, 2),
        "from_52w_high_pct": from_52w_high,
    }
