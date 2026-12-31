"""Configurable Fundamental + Technical filtering, scoring, and Excel export."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


DE_MODE_OPTIONS = {
    "Total Liabilities / Equity (แบบ Cell 22)": "de_liabilities",
    "Total Debt / Equity (แบบ Cell 4/6)": "de_debt",
}

DIV_YIELD_MODE_OPTIONS = {
    "Avg 3Y Dividend Yield (%)": "avg_div_yield_3y_pct",
    "Trailing 12M Dividend Yield (%)": "div_yield_ttm_pct",
}


@dataclass
class FundamentalConfig:
    de_mode: str = "de_liabilities"  # "de_liabilities" or "de_debt"
    div_yield_mode: str = "avg_div_yield_3y_pct"  # "avg_div_yield_3y_pct" or "div_yield_ttm_pct"

    # Toggle each condition on/off
    use_de: bool = True
    use_cash_cover: bool = True
    use_pb: bool = True
    use_profit_3y: bool = True
    use_div_yield: bool = True
    use_roe: bool = True
    use_eps_cagr: bool = True
    use_fcf_3y: bool = True
    use_payout: bool = True
    use_ni3y_vs_liab: bool = True
    use_eps_pos: bool = True
    use_pe_range: bool = False

    # Thresholds (all % values stored in human 0-100 scale!)
    de_max: float = 0.5
    cash_cover_min: float = 3.0
    pb_max: float = 0.7
    div_yield_min: float = 4.0
    roe_min: float = 8.0
    eps_cagr_min: float = 0.0
    payout_max: float = 80.0
    pe_min: float = 0.0
    pe_max: float = 20.0

    # Score weights for each condition
    w_de: float = 1.0
    w_cash_cover: float = 1.0
    w_pb: float = 1.0
    w_profit_3y: float = 1.0
    w_div_yield: float = 1.0
    w_roe: float = 1.0
    w_eps_cagr: float = 1.0
    w_fcf_3y: float = 1.0
    w_payout: float = 1.0
    w_ni3y_vs_liab: float = 1.0
    w_eps_pos: float = 1.0
    w_pe_range: float = 1.0

    def active_de_col(self) -> str:
        return self.de_mode if self.de_mode in ("de_liabilities", "de_debt") else "de_liabilities"

    def active_div_col(self) -> str:
        return (
            self.div_yield_mode
            if self.div_yield_mode in ("avg_div_yield_3y_pct", "div_yield_ttm_pct")
            else "avg_div_yield_3y_pct"
        )


@dataclass
class TechnicalConfig:
    use_trend: bool = True         # MA50 > MA200
    use_price_above_ma50: bool = False
    use_price_above_ma200: bool = False
    use_rsi: bool = True           # rsi_min <= RSI <= rsi_max
    use_macd: bool = True          # MACD > MACD_Signal
    use_volume: bool = True        # Volume >= vol_ratio_min * VOL_MA20

    rsi_min: float = 50.0
    rsi_max: float = 70.0
    vol_ratio_min: float = 1.0

    w_trend: float = 1.0
    w_price_above_ma50: float = 1.0
    w_price_above_ma200: float = 1.0
    w_rsi: float = 1.0
    w_macd: float = 1.0
    w_volume: float = 1.0


@dataclass
class GlobalFilterConfig:
    market_filter: str = "ALL"  # "ALL", "TH", "US"
    search_text: str = ""
    exclude_reits: bool = False
    exclude_financials: bool = False
    selected_sectors: list[str] = field(default_factory=list)
    min_market_price: float = 0.0


def _ensure_numeric(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce")


def _ensure_bool(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(False, index=df.index, dtype="bool")
    return df[col].fillna(False).astype(bool)


def apply_global_filters(df: pd.DataFrame, gcfg: GlobalFilterConfig) -> pd.DataFrame:
    """Filter universe by market, ticker search, sector, REIT/financial flags, and min price."""
    if df.empty:
        return df.copy()
    mask = pd.Series(True, index=df.index)

    if gcfg.market_filter == "TH":
        mask &= df["ticker"].astype(str).str.upper().str.endswith(".BK")
    elif gcfg.market_filter == "US":
        mask &= ~df["ticker"].astype(str).str.upper().str.endswith(".BK")

    if gcfg.search_text.strip():
        tokens = [t.strip().upper() for t in gcfg.search_text.replace(";", ",").split(",") if t.strip()]
        if tokens:
            sym_upper = df["ticker"].astype(str).str.upper()
            name_upper = df.get("name", pd.Series("", index=df.index)).astype(str).str.upper()
            sub_mask = pd.Series(False, index=df.index)
            for tok in tokens:
                sub_mask |= sym_upper.str.contains(tok, regex=False) | name_upper.str.contains(tok, regex=False)
            mask &= sub_mask

    if gcfg.exclude_reits and "is_reit_or_fund" in df.columns:
        mask &= ~_ensure_bool(df, "is_reit_or_fund")

    if gcfg.exclude_financials and "is_financial" in df.columns:
        mask &= ~_ensure_bool(df, "is_financial")

    if gcfg.selected_sectors and "sector" in df.columns:
        mask &= df["sector"].isin(gcfg.selected_sectors)

    if gcfg.min_market_price > 0:
        price = _ensure_numeric(df, "market_price").fillna(_ensure_numeric(df, "tech_close"))
        mask &= price >= gcfg.min_market_price

    return df.loc[mask].copy()


def evaluate_fundamental(df: pd.DataFrame, cfg: FundamentalConfig) -> tuple[pd.DataFrame, list[str], float]:
    """Compute per-condition pass/fail flags, weighted score, % score, and Rank.

    Note: P/B Ratio is evaluated ONCE (fixing the duplicate scoring bug in Cell 22),
    and Payout Ratio is compared in percent (%) scale consistently.
    """
    out = df.copy()
    if out.empty:
        out["fund_score"] = pd.Series(dtype="float64")
        out["fund_score_pct"] = pd.Series(dtype="float64")
        out["fund_rank"] = pd.Series(dtype="int64")
        out["fund_passed_count"] = pd.Series(dtype="int64")
        out["fund_active_count"] = pd.Series(dtype="int64")
        out["fund_pass_all"] = pd.Series(dtype="bool")
        out["fund_failed_list"] = pd.Series(dtype="str")
        out["de_selected"] = pd.Series(dtype="float64")
        out["div_yield_selected_pct"] = pd.Series(dtype="float64")
        return out, [], 0.0

    de_col = cfg.active_de_col()
    div_col = cfg.active_div_col()

    out["de_selected"] = _ensure_numeric(out, de_col)
    out["div_yield_selected_pct"] = _ensure_numeric(out, div_col)

    cash_cover = _ensure_numeric(out, "cash_cover_months")
    pb = _ensure_numeric(out, "pb_ratio")
    profit_3y = _ensure_bool(out, "profitable_3y")
    roe = _ensure_numeric(out, "roe_pct")
    eps_cagr = _ensure_numeric(out, "eps_cagr_pct")
    fcf_3y = _ensure_bool(out, "fcf_pos_3y")
    payout = _ensure_numeric(out, "payout_ratio_pct")
    ni_sum_3y = _ensure_numeric(out, "net_income_sum_3y")
    tot_liab = _ensure_numeric(out, "total_liabilities")
    eps_ttm = _ensure_numeric(out, "eps_ttm")
    pe = _ensure_numeric(out, "pe_ratio")

    conditions: list[tuple[str, str, bool, float, pd.Series]] = [
        (
            "F_DE",
            f"D/E <= {cfg.de_max}",
            cfg.use_de,
            cfg.w_de,
            (out["de_selected"].notna()) & (out["de_selected"] <= cfg.de_max) & (out["de_selected"] >= 0),
        ),
        (
            "F_CashCover",
            f"Cash >= {cfg.cash_cover_min} mo",
            cfg.use_cash_cover,
            cfg.w_cash_cover,
            (cash_cover.notna()) & (cash_cover >= cfg.cash_cover_min),
        ),
        (
            "F_PB",
            f"P/B <= {cfg.pb_max}",
            cfg.use_pb,
            cfg.w_pb,
            (pb.notna()) & (pb > 0) & (pb <= cfg.pb_max),
        ),
        (
            "F_Profit3Y",
            "Profit 3Y",
            cfg.use_profit_3y,
            cfg.w_profit_3y,
            profit_3y,
        ),
        (
            "F_DivYield",
            f"Div >= {cfg.div_yield_min}%",
            cfg.use_div_yield,
            cfg.w_div_yield,
            (out["div_yield_selected_pct"].notna()) & (out["div_yield_selected_pct"] >= cfg.div_yield_min),
        ),
        (
            "F_ROE",
            f"ROE >= {cfg.roe_min}%",
            cfg.use_roe,
            cfg.w_roe,
            (roe.notna()) & (roe >= cfg.roe_min),
        ),
        (
            "F_EPSCAGR",
            f"EPS CAGR > {cfg.eps_cagr_min}%",
            cfg.use_eps_cagr,
            cfg.w_eps_cagr,
            (eps_cagr.notna()) & (eps_cagr > cfg.eps_cagr_min),
        ),
        (
            "F_FCF3Y",
            "FCF+ 3Y",
            cfg.use_fcf_3y,
            cfg.w_fcf_3y,
            fcf_3y,
        ),
        (
            "F_Payout",
            f"Payout <= {cfg.payout_max}%",
            cfg.use_payout,
            cfg.w_payout,
            (payout.notna()) & (payout <= cfg.payout_max),
        ),
        (
            "F_NI3Y_vs_Liab",
            "NI(3Y) > Liab",
            cfg.use_ni3y_vs_liab,
            cfg.w_ni3y_vs_liab,
            (ni_sum_3y.notna()) & (tot_liab.notna()) & (ni_sum_3y > tot_liab),
        ),
        (
            "F_EPS_Pos",
            "EPS > 0",
            cfg.use_eps_pos,
            cfg.w_eps_pos,
            (eps_ttm.notna()) & (eps_ttm > 0),
        ),
        (
            "F_PE",
            f"P/E {cfg.pe_min}-{cfg.pe_max}",
            cfg.use_pe_range,
            cfg.w_pe_range,
            (pe.notna()) & (pe >= cfg.pe_min) & (pe <= cfg.pe_max),
        ),
    ]

    total_score = pd.Series(0.0, index=out.index)
    passed_count = pd.Series(0, index=out.index)
    pass_all = pd.Series(True, index=out.index)
    max_possible = 0.0
    active_count = 0
    active_cols: list[str] = []
    active_labels: list[tuple[str, str]] = []

    for col_name, label, enabled, weight, cond_series in conditions:
        cond_bool = cond_series.fillna(False).astype(bool)
        out[col_name] = cond_bool
        if enabled:
            active_cols.append(col_name)
            active_labels.append((col_name, label))
            active_count += 1
            w = max(0.0, float(weight))
            max_possible += w
            total_score += np.where(cond_bool, w, 0.0)
            passed_count += cond_bool.astype(int)
            pass_all &= cond_bool

    if active_count == 0:
        pass_all = pd.Series(True, index=out.index)

    out["fund_score"] = total_score.round(2)
    out["fund_max_score"] = round(max_possible, 2)
    out["fund_score_pct"] = (
        (total_score / max_possible * 100.0).round(1) if max_possible > 0 else 0.0
    )
    out["fund_passed_count"] = passed_count
    out["fund_active_count"] = active_count
    out["fund_pass_all"] = pass_all
    out["fund_rank"] = out["fund_score"].rank(method="dense", ascending=False).astype(int)

    # Build readable failed-conditions summary
    if active_labels:
        failed_lists = []
        for idx in out.index:
            missed = [label for col_name, label in active_labels if not bool(out.at[idx, col_name])]
            failed_lists.append(", ".join(missed) if missed else "-")
        out["fund_failed_list"] = failed_lists
    else:
        out["fund_failed_list"] = "-"

    return out, active_cols, max_possible


def evaluate_technical(df: pd.DataFrame, cfg: TechnicalConfig) -> tuple[pd.DataFrame, list[str], float]:
    """Compute Technical pass/fail flags and weighted score."""
    out = df.copy()
    if out.empty:
        out["tech_score"] = pd.Series(dtype="float64")
        out["tech_score_pct"] = pd.Series(dtype="float64")
        out["tech_passed_count"] = pd.Series(dtype="int64")
        out["tech_active_count"] = pd.Series(dtype="int64")
        out["tech_pass_all"] = pd.Series(dtype="bool")
        out["tech_failed_list"] = pd.Series(dtype="str")
        return out, [], 0.0

    close = _ensure_numeric(out, "tech_close")
    ma50 = _ensure_numeric(out, "ma50")
    ma200 = _ensure_numeric(out, "ma200")
    rsi = _ensure_numeric(out, "rsi")
    macd = _ensure_numeric(out, "macd")
    macd_sig = _ensure_numeric(out, "macd_signal")
    vol_ratio = _ensure_numeric(out, "vol_ratio")

    conditions: list[tuple[str, str, bool, float, pd.Series]] = [
        (
            "T_Trend",
            "MA50 > MA200",
            cfg.use_trend,
            cfg.w_trend,
            ma50.notna() & ma200.notna() & (ma50 > ma200),
        ),
        (
            "T_Price_MA50",
            "Close > MA50",
            cfg.use_price_above_ma50,
            cfg.w_price_above_ma50,
            close.notna() & ma50.notna() & (close > ma50),
        ),
        (
            "T_Price_MA200",
            "Close > MA200",
            cfg.use_price_above_ma200,
            cfg.w_price_above_ma200,
            close.notna() & ma200.notna() & (close > ma200),
        ),
        (
            "T_RSI",
            f"RSI {cfg.rsi_min:.0f}-{cfg.rsi_max:.0f}",
            cfg.use_rsi,
            cfg.w_rsi,
            rsi.notna() & (rsi >= cfg.rsi_min) & (rsi <= cfg.rsi_max),
        ),
        (
            "T_MACD",
            "MACD > Signal",
            cfg.use_macd,
            cfg.w_macd,
            macd.notna() & macd_sig.notna() & (macd > macd_sig),
        ),
        (
            "T_Volume",
            f"Vol >= {cfg.vol_ratio_min:.1f}x MA20",
            cfg.use_volume,
            cfg.w_volume,
            vol_ratio.notna() & (vol_ratio >= cfg.vol_ratio_min),
        ),
    ]

    total_score = pd.Series(0.0, index=out.index)
    passed_count = pd.Series(0, index=out.index)
    pass_all = pd.Series(True, index=out.index)
    max_possible = 0.0
    active_count = 0
    active_cols: list[str] = []
    active_labels: list[tuple[str, str]] = []

    for col_name, label, enabled, weight, cond_series in conditions:
        cond_bool = cond_series.fillna(False).astype(bool)
        out[col_name] = cond_bool
        if enabled:
            active_cols.append(col_name)
            active_labels.append((col_name, label))
            active_count += 1
            w = max(0.0, float(weight))
            max_possible += w
            total_score += np.where(cond_bool, w, 0.0)
            passed_count += cond_bool.astype(int)
            pass_all &= cond_bool

    if active_count == 0:
        pass_all = pd.Series(True, index=out.index)

    out["tech_score"] = total_score.round(2)
    out["tech_max_score"] = round(max_possible, 2)
    out["tech_score_pct"] = (
        (total_score / max_possible * 100.0).round(1) if max_possible > 0 else 0.0
    )
    out["tech_passed_count"] = passed_count
    out["tech_active_count"] = active_count
    out["tech_pass_all"] = pass_all

    if active_labels:
        failed_lists = []
        for idx in out.index:
            missed = [label for col_name, label in active_labels if not bool(out.at[idx, col_name])]
            failed_lists.append(", ".join(missed) if missed else "-")
        out["tech_failed_list"] = failed_lists
    else:
        out["tech_failed_list"] = "-"

    return out, active_cols, max_possible


def evaluate_all(
    df: pd.DataFrame,
    gcfg: GlobalFilterConfig,
    fcfg: FundamentalConfig,
    tcfg: TechnicalConfig,
) -> dict[str, Any]:
    """Run Global -> Fundamental -> Technical evaluation pipeline."""
    filtered_universe = apply_global_filters(df, gcfg)
    ev, f_cols, f_max = evaluate_fundamental(filtered_universe, fcfg)
    ev, t_cols, t_max = evaluate_technical(ev, tcfg)

    if not ev.empty:
        ev["combined_pass"] = ev["fund_pass_all"] & ev["tech_pass_all"]
        ev["combined_score_pct"] = ((ev["fund_score_pct"] + ev["tech_score_pct"]) / 2.0).round(1)
        ev = ev.sort_values(
            by=["fund_score", "tech_score", "pb_ratio", "de_selected"],
            ascending=[False, False, True, True],
            na_position="last",
        ).reset_index(drop=True)
        ev["fund_rank"] = ev["fund_score"].rank(method="dense", ascending=False).astype(int)
    else:
        ev["combined_pass"] = pd.Series(dtype="bool")
        ev["combined_score_pct"] = pd.Series(dtype="float64")

    return {
        "df": ev,
        "fund_cond_cols": f_cols,
        "fund_max_score": f_max,
        "tech_cond_cols": t_cols,
        "tech_max_score": t_max,
    }


def export_excel_bytes(
    df_all: pd.DataFrame,
    df_fund: pd.DataFrame,
    df_tech: pd.DataFrame,
    df_combined: pd.DataFrame,
    fcfg: FundamentalConfig,
    tcfg: TechnicalConfig,
) -> bytes:
    """Build a multi-sheet .xlsx workbook in memory for instant browser download."""
    buf = io.BytesIO()
    config_rows = [
        {"Section": "Fundamental", "Parameter": "de_mode", "Value": fcfg.de_mode},
        {"Section": "Fundamental", "Parameter": "div_yield_mode", "Value": fcfg.div_yield_mode},
        {"Section": "Fundamental", "Parameter": "de_max", "Value": fcfg.de_max if fcfg.use_de else "OFF"},
        {"Section": "Fundamental", "Parameter": "cash_cover_min_months", "Value": fcfg.cash_cover_min if fcfg.use_cash_cover else "OFF"},
        {"Section": "Fundamental", "Parameter": "pb_max", "Value": fcfg.pb_max if fcfg.use_pb else "OFF"},
        {"Section": "Fundamental", "Parameter": "profit_3y", "Value": "ON" if fcfg.use_profit_3y else "OFF"},
        {"Section": "Fundamental", "Parameter": "div_yield_min_pct", "Value": fcfg.div_yield_min if fcfg.use_div_yield else "OFF"},
        {"Section": "Fundamental", "Parameter": "roe_min_pct", "Value": fcfg.roe_min if fcfg.use_roe else "OFF"},
        {"Section": "Fundamental", "Parameter": "eps_cagr_min_pct", "Value": fcfg.eps_cagr_min if fcfg.use_eps_cagr else "OFF"},
        {"Section": "Fundamental", "Parameter": "fcf_3y_positive", "Value": "ON" if fcfg.use_fcf_3y else "OFF"},
        {"Section": "Fundamental", "Parameter": "payout_max_pct", "Value": fcfg.payout_max if fcfg.use_payout else "OFF"},
        {"Section": "Fundamental", "Parameter": "ni3y_gt_liabilities", "Value": "ON" if fcfg.use_ni3y_vs_liab else "OFF"},
        {"Section": "Fundamental", "Parameter": "eps_gt_0", "Value": "ON" if fcfg.use_eps_pos else "OFF"},
        {"Section": "Fundamental", "Parameter": "pe_range", "Value": f"{fcfg.pe_min}-{fcfg.pe_max}" if fcfg.use_pe_range else "OFF"},
        {"Section": "Technical", "Parameter": "trend_ma50_gt_ma200", "Value": "ON" if tcfg.use_trend else "OFF"},
        {"Section": "Technical", "Parameter": "close_gt_ma50", "Value": "ON" if tcfg.use_price_above_ma50 else "OFF"},
        {"Section": "Technical", "Parameter": "close_gt_ma200", "Value": "ON" if tcfg.use_price_above_ma200 else "OFF"},
        {"Section": "Technical", "Parameter": "rsi_range", "Value": f"{tcfg.rsi_min}-{tcfg.rsi_max}" if tcfg.use_rsi else "OFF"},
        {"Section": "Technical", "Parameter": "macd_gt_signal", "Value": "ON" if tcfg.use_macd else "OFF"},
        {"Section": "Technical", "Parameter": "vol_ratio_min", "Value": tcfg.vol_ratio_min if tcfg.use_volume else "OFF"},
    ]
    df_config = pd.DataFrame(config_rows)

    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df_combined.to_excel(writer, sheet_name="Combined_Pass", index=False)
        df_fund.to_excel(writer, sheet_name="Fundamental", index=False)
        df_tech.to_excel(writer, sheet_name="Technical", index=False)
        df_all.to_excel(writer, sheet_name="All_Data", index=False)
        df_config.to_excel(writer, sheet_name="Config_Used", index=False)
    buf.seek(0)
    return buf.getvalue()
