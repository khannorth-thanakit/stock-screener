"""Interactive Fundamental + Technical Stock Screener (Streamlit App).

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf

import importlib
import metrics as _metrics_mod
import screener as _screener_mod

if "use_liquidity" not in getattr(_screener_mod.TechnicalConfig, "__dataclass_fields__", {}):
    importlib.reload(_metrics_mod)
    importlib.reload(_screener_mod)

from fetch_data import DATA_DIR, OUTPUT_CSV, OUTPUT_META, OUTPUT_PARQUET, run_fetch
from metrics import compute_technical_series, extract_technical_metrics
from screener import (
    DE_MODE_OPTIONS,
    DIV_YIELD_MODE_OPTIONS,
    FundamentalConfig,
    GlobalFilterConfig,
    TechnicalConfig,
    evaluate_all,
    export_excel_bytes,
)

# ---------------------------------------------------------------------
# Page Setup
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Stock Screener (Fundamental + Technical)",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

ICT_TZ = timezone(timedelta(hours=7))

# Preset configurations (applied via on_click callbacks before widget render)
PRESETS: dict[str, dict[str, Any]] = {
    "ค่าเริ่มต้น (จากโค้ดเดิม)": {
        "de_mode_label": list(DE_MODE_OPTIONS.keys())[0],
        "div_mode_label": list(DIV_YIELD_MODE_OPTIONS.keys())[0],
        "use_de": True, "de_max": 0.5, "w_de": 1.0,
        "use_cash": True, "cash_min": 3.0, "w_cash": 1.0,
        "use_pb": True, "pb_max": 0.7, "w_pb": 1.0,
        "use_profit3y": True, "w_profit3y": 1.0,
        "use_div": True, "div_min": 4.0, "w_div": 1.0,
        "use_roe": True, "roe_min": 8.0, "w_roe": 1.0,
        "use_eps_cagr": True, "eps_cagr_min": 0.0, "w_eps_cagr": 1.0,
        "use_fcf": True, "w_fcf": 1.0,
        "use_payout": True, "payout_max": 80.0, "w_payout": 1.0,
        "use_ni3y_liab": True, "w_ni3y_liab": 1.0,
        "use_eps_pos": True, "w_eps_pos": 1.0,
        "use_pe": False, "pe_min": 0.0, "pe_max": 20.0, "w_pe": 1.0,
        "t_use_trend": True, "t_use_c_ma20": False, "t_use_c_ma50": False, "t_use_c_ma200": False,
        "t_use_align": False, "t_use_ma200_up": False,
        "t_use_rsi": True, "t_rsi_min": 50.0, "t_rsi_max": 70.0,
        "t_use_macd": True, "t_use_macd_cross": False, "t_use_hist_up": False,
        "t_use_vol": True, "t_vol_min": 1.0,
        "t_use_liq": False, "t_liq_min": 5.0,
        "t_use_near52w": False, "t_near52w_max": 15.0,
        "t_use_atr": False, "t_atr_min": 1.0, "t_atr_max": 8.0,
    },
    "เน้นปันผลมั่นคง (Dividend)": {
        "de_mode_label": list(DE_MODE_OPTIONS.keys())[1],
        "div_mode_label": list(DIV_YIELD_MODE_OPTIONS.keys())[1],
        "use_de": True, "de_max": 1.0, "w_de": 1.0,
        "use_cash": True, "cash_min": 3.0, "w_cash": 1.0,
        "use_pb": True, "pb_max": 1.2, "w_pb": 1.0,
        "use_profit3y": True, "w_profit3y": 2.0,
        "use_div": True, "div_min": 5.0, "w_div": 2.0,
        "use_roe": True, "roe_min": 8.0, "w_roe": 1.0,
        "use_eps_cagr": False, "eps_cagr_min": 0.0, "w_eps_cagr": 1.0,
        "use_fcf": True, "w_fcf": 2.0,
        "use_payout": True, "payout_max": 90.0, "w_payout": 1.5,
        "use_ni3y_liab": False, "w_ni3y_liab": 1.0,
        "use_eps_pos": True, "w_eps_pos": 1.0,
        "use_pe": True, "pe_min": 0.0, "pe_max": 15.0, "w_pe": 1.0,
        "t_use_trend": False, "t_use_c_ma20": False, "t_use_c_ma50": False, "t_use_c_ma200": False,
        "t_use_align": False, "t_use_ma200_up": False,
        "t_use_rsi": True, "t_rsi_min": 30.0, "t_rsi_max": 60.0,
        "t_use_macd": False, "t_use_macd_cross": False, "t_use_hist_up": False,
        "t_use_vol": False, "t_vol_min": 1.0,
        "t_use_liq": True, "t_liq_min": 2.0,
        "t_use_near52w": False, "t_near52w_max": 25.0,
        "t_use_atr": False, "t_atr_min": 0.5, "t_atr_max": 6.0,
    },
    "VI ยืดหยุ่น (Value + Quality)": {
        "de_mode_label": list(DE_MODE_OPTIONS.keys())[1],
        "div_mode_label": list(DIV_YIELD_MODE_OPTIONS.keys())[0],
        "use_de": True, "de_max": 1.0, "w_de": 1.5,
        "use_cash": True, "cash_min": 3.0, "w_cash": 1.0,
        "use_pb": True, "pb_max": 1.0, "w_pb": 1.5,
        "use_profit3y": True, "w_profit3y": 1.5,
        "use_div": True, "div_min": 3.5, "w_div": 1.0,
        "use_roe": True, "roe_min": 10.0, "w_roe": 2.0,
        "use_eps_cagr": True, "eps_cagr_min": 0.0, "w_eps_cagr": 1.5,
        "use_fcf": True, "w_fcf": 1.5,
        "use_payout": True, "payout_max": 85.0, "w_payout": 1.0,
        "use_ni3y_liab": False, "w_ni3y_liab": 1.0,
        "use_eps_pos": True, "w_eps_pos": 1.0,
        "use_pe": True, "pe_min": 0.0, "pe_max": 18.0, "w_pe": 1.0,
        "t_use_trend": True, "t_use_c_ma20": True, "t_use_c_ma50": False, "t_use_c_ma200": True,
        "t_use_align": False, "t_use_ma200_up": True,
        "t_use_rsi": True, "t_rsi_min": 40.0, "t_rsi_max": 70.0,
        "t_use_macd": True, "t_use_macd_cross": False, "t_use_hist_up": True,
        "t_use_vol": False, "t_vol_min": 1.0,
        "t_use_liq": True, "t_liq_min": 5.0,
        "t_use_near52w": True, "t_near52w_max": 20.0,
        "t_use_atr": False, "t_atr_min": 1.0, "t_atr_max": 8.0,
    },
}


def init_state() -> None:
    defaults = PRESETS["ค่าเริ่มต้น (จากโค้ดเดิม)"]
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def apply_preset(name: str) -> None:
    for k, v in PRESETS[name].items():
        st.session_state[k] = v


# ---------------------------------------------------------------------
# Data Loaders (cached)
# ---------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def load_cached_dataset(parquet_mtime: float, csv_mtime: float) -> tuple[pd.DataFrame, dict[str, Any]]:
    df = pd.DataFrame()
    if OUTPUT_PARQUET.exists():
        try:
            df = pd.read_parquet(OUTPUT_PARQUET)
        except Exception:
            df = pd.DataFrame()
    if df.empty and OUTPUT_CSV.exists():
        df = pd.read_csv(OUTPUT_CSV)

    meta: dict[str, Any] = {}
    if OUTPUT_META.exists():
        try:
            meta = json.loads(OUTPUT_META.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    return df, meta


@st.cache_data(ttl=900, show_spinner=False)
def fetch_price_history(ticker: str, period: str = "2y") -> pd.DataFrame:
    df = yf.download(ticker, period=period, auto_adjust=False, progress=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna(subset=["Close"])


def format_updated_time(meta: dict[str, Any]) -> str:
    raw = meta.get("updated_at_utc")
    if not raw:
        return "ยังไม่มีข้อมูล"
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00")).astimezone(ICT_TZ)
        return dt.strftime("%Y-%m-%d %H:%M น. (ICT)")
    except Exception:
        return str(raw)


def format_large_num(val: Any) -> str:
    if val is None or pd.isna(val):
        return "-"
    v = float(val)
    if abs(v) >= 1e9:
        return f"{v / 1e9:,.2f}B"
    if abs(v) >= 1e6:
        return f"{v / 1e6:,.2f}M"
    return f"{v:,.2f}"


def plot_technical_chart(
    ticker: str,
    df_ind: pd.DataFrame,
    ma_short: int = 50,
    ma_long: int = 200,
    rsi_min: float = 50.0,
    rsi_max: float = 70.0,
) -> go.Figure:
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.55, 0.22, 0.23],
        subplot_titles=(f"{ticker} Price & MA", "RSI (Wilder's)", "MACD"),
    )

    if {"Open", "High", "Low", "Close"}.issubset(df_ind.columns):
        fig.add_trace(
            go.Candlestick(
                x=df_ind.index,
                open=df_ind["Open"],
                high=df_ind["High"],
                low=df_ind["Low"],
                close=df_ind["Close"],
                name="Price",
            ),
            row=1,
            col=1,
        )
    else:
        fig.add_trace(
            go.Scatter(x=df_ind.index, y=df_ind["Close"], name="Close", line=dict(width=1.8)),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=df_ind.index,
            y=df_ind["MA_SHORT"],
            name=f"MA{ma_short}",
            line=dict(color="#f59e0b", width=1.6),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df_ind.index,
            y=df_ind["MA_LONG"],
            name=f"MA{ma_long}",
            line=dict(color="#3b82f6", width=1.8),
        ),
        row=1,
        col=1,
    )

    # RSI
    fig.add_trace(
        go.Scatter(x=df_ind.index, y=df_ind["RSI"], name="RSI", line=dict(color="#8b5cf6", width=1.5)),
        row=2,
        col=1,
    )
    fig.add_hrect(y0=rsi_min, y1=rsi_max, fillcolor="#22c55e", opacity=0.10, line_width=0, row=2, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="#ef4444", row=2, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#22c55e", row=2, col=1)

    # MACD
    hist_colors = ["#22c55e" if v >= 0 else "#ef4444" for v in df_ind["MACD_Hist"].fillna(0)]
    fig.add_trace(
        go.Bar(x=df_ind.index, y=df_ind["MACD_Hist"], name="Hist", marker_color=hist_colors, opacity=0.55),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=df_ind.index, y=df_ind["MACD"], name="MACD", line=dict(color="#0ea5e9", width=1.4)),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df_ind.index,
            y=df_ind["MACD_Signal"],
            name="Signal",
            line=dict(color="#f97316", width=1.4),
        ),
        row=3,
        col=1,
    )

    fig.update_layout(
        height=680,
        xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(range=[0, 100], row=2, col=1)
    return fig


def style_bool_cols(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = out[c].map(lambda x: "✅" if x is True else ("❌" if x is False else "-"))
    return out


# ---------------------------------------------------------------------
# Initialize & Load Data
# ---------------------------------------------------------------------
init_state()

pq_mtime = OUTPUT_PARQUET.stat().st_mtime if OUTPUT_PARQUET.exists() else 0.0
csv_mtime = OUTPUT_CSV.stat().st_mtime if OUTPUT_CSV.exists() else 0.0
raw_df, meta = load_cached_dataset(pq_mtime, csv_mtime)

# ---------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------
st.title("📊 Stock Screener — Fundamental + Technical")
col_info, col_btn = st.columns([4, 1.3])
with col_info:
    if not raw_df.empty:
        st.caption(
            f"อัปเดตล่าสุด: **{format_updated_time(meta)}** | "
            f"ข้อมูลหุ้น: **{len(raw_df):,}** ตัว "
            f"(ดึงไม่สำเร็จ {meta.get('total_failed', 0)} ตัว) | "
            f"แก้รายชื่อหุ้นได้ที่ `data/tickers.csv`"
        )
    else:
        st.warning(
            "ยังไม่พบไฟล์ข้อมูล `data/stocks_latest.parquet` — "
            "กดปุ่มด้านขวาเพื่อทดสอบดึงตัวอย่าง 30 หุ้น หรือรัน `python fetch_data.py` ในเครื่อง / GitHub Actions"
        )
with col_btn:
    if st.button("🔄 ทดสอบดึง 30 หุ้นแรก", width="stretch", help="ดึงข้อมูลตัวอย่าง 30 หุ้นจาก data/tickers.csv แบบเร็ว"):
        from fetch_data import load_tickers

        sample_syms = load_tickers()[:30]
        if sample_syms:
            with st.spinner(f"กำลังดึงข้อมูล {len(sample_syms)} หุ้นจาก Yahoo Finance..."):
                run_fetch(sample_syms, workers=6, sleep_sec=0.1, chunk_size=30, output_dir=DATA_DIR)
            st.cache_data.clear()
            st.rerun()

st.warning(
    "⚠️ **ข้อจำกัดความรับผิดชอบ (Disclaimer):** เนื้อหา ข้อมูล ตัวเลข และผลการคัดกรองในแอปนี้จัดทำขึ้นเพื่อเป็นเครื่องมือให้ความรู้ มุมมอง "
    "และนำเสนอข้อเท็จจริงทางสถิติเท่านั้น **ไม่ใช่คำแนะนำในการลงทุน หรือคำชี้ชวนให้ซื้อ ขาย หรือถือหลักทรัพย์ใดๆ** "
    "ข้อมูลจากแหล่งภายนอกอาจมีความคลาดเคลื่อนหรือล่าช้า ผู้ลงทุนควรศึกษาข้อมูลเพิ่มเติมและรับผิดชอบความเสี่ยงในการตัดสินใจลงทุนด้วยตนเอง",
)

# ---------------------------------------------------------------------
# Sidebar: Presets & Configurable Filters
# ---------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ ตั้งค่าเงื่อนไข")

    # Presets
    st.subheader("Preset สำเร็จรูป")
    preset_cols = st.columns(3)
    preset_labels = list(PRESETS.keys())
    short_names = ["Default", "Dividend", "VI+Tech"]
    for col, pname, sname in zip(preset_cols, preset_labels, short_names):
        with col:
            st.button(sname, width="stretch", on_click=apply_preset, args=(pname,))

    st.divider()

    # Global filters
    with st.expander("🌐 ตัวกรองทั่วไป (Universe)", expanded=True):
        market_map = {
            "ทั้งหมด (ไทย + US)": "ALL",
            "หุ้นไทย (SET .BK)": "TH",
            "หุ้น US (NASDAQ / NYSE)": "US",
        }
        market_label = st.selectbox("ตลาด (Market)", options=list(market_map.keys()), index=0)
        search_text = st.text_input("ค้นหาชื่อหุ้น / Ticker (คั่นด้วย ,)", placeholder="เช่น PTT, AAPL, NVDA")
        exclude_reits = st.checkbox("ตัดกองทุน REIT / Property / IFF", value=False)
        exclude_financials = st.checkbox("ตัดกลุ่มธนาคาร/การเงิน (Financials)", value=False)
        sector_choices = sorted(raw_df["sector"].dropna().unique().tolist()) if (not raw_df.empty and "sector" in raw_df.columns) else []
        selected_sectors = st.multiselect("เลือกกลุ่มอุตสาหกรรม (Sector)", options=sector_choices)
        min_price = st.number_input("ราคาขั้นต่ำ (ตามสกุลเงินของตลาด)", min_value=0.0, value=0.0, step=0.5)

    # Fundamental config
    with st.expander("🏦 Fundamental Config", expanded=True):
        de_mode_label = st.selectbox(
            "นิยาม D/E Ratio",
            options=list(DE_MODE_OPTIONS.keys()),
            key="de_mode_label",
        )
        div_mode_label = st.selectbox(
            "แหล่งข้อมูล Dividend Yield",
            options=list(DIV_YIELD_MODE_OPTIONS.keys()),
            key="div_mode_label",
        )

        show_weights = st.checkbox("ปรับน้ำหนักคะแนน (Weights) เอง", value=False)

        def _cond_num(
            label: str,
            use_key: str,
            val_key: str,
            w_key: str,
            min_v: float,
            max_v: float,
            step: float,
        ) -> None:
            c1, c2 = st.columns([1.25, 1])
            with c1:
                st.checkbox(label, key=use_key)
            with c2:
                st.number_input(label, min_value=min_v, max_value=max_v, step=step, key=val_key, label_visibility="collapsed")
            if show_weights and st.session_state[use_key]:
                st.slider(f"น้ำหนัก: {label}", 0.0, 5.0, step=0.5, key=w_key)

        def _cond_bool(label: str, use_key: str, w_key: str) -> None:
            st.checkbox(label, key=use_key)
            if show_weights and st.session_state[use_key]:
                st.slider(f"น้ำหนัก: {label}", 0.0, 5.0, step=0.5, key=w_key)

        _cond_num("D/E ≤", "use_de", "de_max", "w_de", 0.0, 20.0, 0.1)
        _cond_num("Cash Cover (เดือน) ≥", "use_cash", "cash_min", "w_cash", 0.0, 120.0, 1.0)
        _cond_num("P/B ≤", "use_pb", "pb_max", "w_pb", 0.1, 20.0, 0.1)
        _cond_bool("กำไรเป็นบวกครบ 3 ปีล่าสุด", "use_profit3y", "w_profit3y")
        _cond_num("Div Yield (%) ≥", "use_div", "div_min", "w_div", 0.0, 30.0, 0.5)
        _cond_num("ROE (%) ≥", "use_roe", "roe_min", "w_roe", -50.0, 100.0, 1.0)
        _cond_num("EPS CAGR 3Y (%) >", "use_eps_cagr", "eps_cagr_min", "w_eps_cagr", -50.0, 100.0, 1.0)
        _cond_bool("FCF เป็นบวกต่อเนื่อง 3 ปี", "use_fcf", "w_fcf")
        _cond_num("Payout Ratio (%) ≤", "use_payout", "payout_max", "w_payout", 0.0, 200.0, 5.0)
        _cond_bool("กำไรรวม 3Y > หนี้สินรวม", "use_ni3y_liab", "w_ni3y_liab")
        _cond_bool("EPS (TTM) > 0", "use_eps_pos", "w_eps_pos")

        st.checkbox("P/E อยู่ในช่วง", key="use_pe")
        if st.session_state["use_pe"]:
            pe_c1, pe_c2 = st.columns(2)
            with pe_c1:
                st.number_input("P/E ต่ำสุด", min_value=0.0, max_value=200.0, step=1.0, key="pe_min")
            with pe_c2:
                st.number_input("P/E สูงสุด", min_value=0.0, max_value=500.0, step=1.0, key="pe_max")
            if show_weights:
                st.slider("น้ำหนัก: P/E", 0.0, 5.0, step=0.5, key="w_pe")

    # Technical config
    with st.expander("📈 Technical Config", expanded=True):
        st.caption("แนวโน้ม (Trend)")
        st.checkbox("Trend: MA50 > MA200", key="t_use_trend")
        st.checkbox("ราคา Close > MA20", key="t_use_c_ma20")
        st.checkbox("ราคา Close > MA50", key="t_use_c_ma50")
        st.checkbox("ราคา Close > MA200", key="t_use_c_ma200")
        st.checkbox("เรียงตัวสมบูรณ์ (Close > MA20 > MA50 > MA200)", key="t_use_align")
        st.checkbox("MA200 กำลังชี้ขึ้น (สูงกว่า 20 วันก่อน)", key="t_use_ma200_up")

        st.caption("โมเมนตัม (Momentum)")
        st.checkbox("RSI (Wilder's) อยู่ในช่วง", key="t_use_rsi")
        if st.session_state["t_use_rsi"]:
            rc1, rc2 = st.columns(2)
            with rc1:
                st.number_input("RSI Min", min_value=0.0, max_value=100.0, step=1.0, key="t_rsi_min")
            with rc2:
                st.number_input("RSI Max", min_value=0.0, max_value=100.0, step=1.0, key="t_rsi_max")
        st.checkbox("MACD > MACD Signal", key="t_use_macd")
        st.checkbox("MACD เพิ่งตัด Signal ขึ้น (ภายใน 3 วัน)", key="t_use_macd_cross")
        st.checkbox("MACD Histogram กำลังเพิ่มขึ้น", key="t_use_hist_up")

        st.caption("สภาพคล่อง & ความผันผวน (Liquidity & Risk)")
        st.checkbox("Volume ≥ เท่าของ VOL_MA20", key="t_use_vol")
        if st.session_state["t_use_vol"]:
            st.number_input("Volume Ratio ขั้นต่ำ", min_value=0.1, max_value=10.0, step=0.1, key="t_vol_min")
        st.checkbox("มูลค่าซื้อขายเฉลี่ย 20 วัน ≥ (ล้าน/วัน)", key="t_use_liq")
        if st.session_state["t_use_liq"]:
            st.number_input("มูลค่าขั้นต่ำ (ล้าน/วัน)", min_value=0.1, max_value=5000.0, step=1.0, key="t_liq_min")
        st.checkbox("ราคาอยู่ห่าง 52W High ไม่เกิน (%)", key="t_use_near52w")
        if st.session_state["t_use_near52w"]:
            st.number_input("ห่าง High 52W ไม่เกิน (%)", min_value=1.0, max_value=80.0, step=1.0, key="t_near52w_max")
        st.checkbox("ความผันผวน ATR% อยู่ในช่วง", key="t_use_atr")
        if st.session_state["t_use_atr"]:
            ac1, ac2 = st.columns(2)
            with ac1:
                st.number_input("ATR% Min", min_value=0.0, max_value=30.0, step=0.5, key="t_atr_min")
            with ac2:
                st.number_input("ATR% Max", min_value=0.5, max_value=50.0, step=0.5, key="t_atr_max")


# Build Config dataclasses
gcfg = GlobalFilterConfig(
    market_filter=market_map[market_label],
    search_text=search_text,
    exclude_reits=exclude_reits,
    exclude_financials=exclude_financials,
    selected_sectors=selected_sectors,
    min_market_price=min_price,
)
fcfg = FundamentalConfig(
    de_mode=DE_MODE_OPTIONS[st.session_state["de_mode_label"]],
    div_yield_mode=DIV_YIELD_MODE_OPTIONS[st.session_state["div_mode_label"]],
    use_de=st.session_state["use_de"],
    use_cash_cover=st.session_state["use_cash"],
    use_pb=st.session_state["use_pb"],
    use_profit_3y=st.session_state["use_profit3y"],
    use_div_yield=st.session_state["use_div"],
    use_roe=st.session_state["use_roe"],
    use_eps_cagr=st.session_state["use_eps_cagr"],
    use_fcf_3y=st.session_state["use_fcf"],
    use_payout=st.session_state["use_payout"],
    use_ni3y_vs_liab=st.session_state["use_ni3y_liab"],
    use_eps_pos=st.session_state["use_eps_pos"],
    use_pe_range=st.session_state["use_pe"],
    de_max=float(st.session_state["de_max"]),
    cash_cover_min=float(st.session_state["cash_min"]),
    pb_max=float(st.session_state["pb_max"]),
    div_yield_min=float(st.session_state["div_min"]),
    roe_min=float(st.session_state["roe_min"]),
    eps_cagr_min=float(st.session_state["eps_cagr_min"]),
    payout_max=float(st.session_state["payout_max"]),
    pe_min=float(st.session_state["pe_min"]),
    pe_max=float(st.session_state["pe_max"]),
    w_de=float(st.session_state["w_de"]),
    w_cash_cover=float(st.session_state["w_cash"]),
    w_pb=float(st.session_state["w_pb"]),
    w_profit_3y=float(st.session_state["w_profit3y"]),
    w_div_yield=float(st.session_state["w_div"]),
    w_roe=float(st.session_state["w_roe"]),
    w_eps_cagr=float(st.session_state["w_eps_cagr"]),
    w_fcf_3y=float(st.session_state["w_fcf"]),
    w_payout=float(st.session_state["w_payout"]),
    w_ni3y_vs_liab=float(st.session_state["w_ni3y_liab"]),
    w_eps_pos=float(st.session_state["w_eps_pos"]),
    w_pe_range=float(st.session_state["w_pe"]),
)
tcfg = TechnicalConfig(
    use_trend=st.session_state["t_use_trend"],
    use_price_above_ma20=st.session_state["t_use_c_ma20"],
    use_price_above_ma50=st.session_state["t_use_c_ma50"],
    use_price_above_ma200=st.session_state["t_use_c_ma200"],
    use_ma_alignment=st.session_state["t_use_align"],
    use_ma200_rising=st.session_state["t_use_ma200_up"],
    use_rsi=st.session_state["t_use_rsi"],
    use_macd=st.session_state["t_use_macd"],
    use_macd_cross_up=st.session_state["t_use_macd_cross"],
    use_macd_hist_rising=st.session_state["t_use_hist_up"],
    use_volume=st.session_state["t_use_vol"],
    use_liquidity=st.session_state["t_use_liq"],
    use_near_52w_high=st.session_state["t_use_near52w"],
    use_atr_range=st.session_state["t_use_atr"],
    rsi_min=float(st.session_state["t_rsi_min"]),
    rsi_max=float(st.session_state["t_rsi_max"]),
    vol_ratio_min=float(st.session_state["t_vol_min"]),
    min_daily_value_m=float(st.session_state["t_liq_min"]),
    max_from_52w_high_pct=float(st.session_state["t_near52w_max"]),
    atr_pct_min=float(st.session_state["t_atr_min"]),
    atr_pct_max=float(st.session_state["t_atr_max"]),
)

ev_res = evaluate_all(raw_df, gcfg, fcfg, tcfg)
df_all = ev_res["df"]
f_cond_cols = ev_res["fund_cond_cols"]
t_cond_cols = ev_res["tech_cond_cols"]
f_max = ev_res["fund_max_score"]
t_max = ev_res["tech_max_score"]

df_fund_pass = df_all[df_all["fund_pass_all"]] if not df_all.empty else df_all
df_tech_pass = df_all[df_all["tech_pass_all"]] if not df_all.empty else df_all
df_combined_pass = df_all[df_all["combined_pass"]] if not df_all.empty else df_all

# ---------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------
tab_overview, tab_fund, tab_tech, tab_detail = st.tabs([
    "📊 ภาพรวม & Combined",
    "🏦 Fundamental",
    "📈 Technical",
    "🔍 รายตัว (Stock Detail)",
])

# === TAB 1: Overview & Combined ===
with tab_overview:
    if df_all.empty:
        st.info("ยังไม่มีข้อมูลสำหรับแสดงผล — ลองกดปุ่ม 'ทดสอบดึง 30 หุ้นแรก' ด้านบน หรือไปที่แท็บ Technical เพื่อสแกนหุ้นแบบ Live ได้ทันทีครับ")
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("หุ้นใน Universe (หลังกรองทั่วไป)", f"{len(df_all):,}")
        k2.metric("ผ่าน Fundamental ครบ", f"{len(df_fund_pass):,}")
        k3.metric("ผ่าน Technical ครบ", f"{len(df_tech_pass):,}")
        k4.metric("ผ่านทั้ง Fundamental + Technical", f"{len(df_combined_pass):,}")

        dl_col, mode_col = st.columns([1.4, 3.6])
        with dl_col:
            excel_bytes = export_excel_bytes(
                df_all=df_all,
                df_fund=df_fund_pass if not df_fund_pass.empty else df_all,
                df_tech=df_tech_pass if not df_tech_pass.empty else df_all,
                df_combined=df_combined_pass,
                fcfg=fcfg,
                tcfg=tcfg,
            )
            st.download_button(
                "📥 ดาวน์โหลด Excel (ทุกแท็บ)",
                data=excel_bytes,
                file_name=f"stock_screener_{datetime.now(ICT_TZ).strftime('%Y%m%d_%H%M')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch",
            )
        with mode_col:
            show_mode = st.radio(
                "แสดงรายการ",
                ["ผ่านทั้ง Fundamental + Technical", "ผ่าน Fundamental หรือคะแนนสูงสุด Top 50"],
                horizontal=True,
                label_visibility="collapsed",
            )

        target_df = df_combined_pass if show_mode == "ผ่านทั้ง Fundamental + Technical" else df_all.head(50)
        summary_cols = [
            "ticker", "name", "sector", "market_price",
            "fund_rank", "fund_score", "fund_score_pct",
            "tech_score_pct", "combined_score_pct",
            "pb_ratio", "de_selected", "roe_pct", "div_yield_selected_pct",
            "payout_ratio_pct", "rsi", "vol_ratio",
            "fund_pass_all", "tech_pass_all",
        ]
        summary_cols = [c for c in summary_cols if c in target_df.columns]
        st.dataframe(
            style_bool_cols(target_df[summary_cols], ["fund_pass_all", "tech_pass_all"]),
            width="stretch",
            hide_index=True,
            height=380,
        )

        # Interactive scatter plot
        st.subheader("กราฟเปรียบเทียบหุ้น (Scatter Plot)")
        sc1, sc2, sc3 = st.columns(3)
        axis_map = {
            "P/B Ratio": "pb_ratio",
            "D/E Ratio (ที่เลือก)": "de_selected",
            "ROE (%)": "roe_pct",
            "Dividend Yield (%)": "div_yield_selected_pct",
            "EPS CAGR 3Y (%)": "eps_cagr_pct",
            "Payout Ratio (%)": "payout_ratio_pct",
            "Cash Cover (เดือน)": "cash_cover_months",
            "RSI": "rsi",
            "Fundamental Score (%)": "fund_score_pct",
        }
        with sc1:
            x_label = st.selectbox("แกน X", list(axis_map.keys()), index=0)
        with sc2:
            y_label = st.selectbox("แกน Y", list(axis_map.keys()), index=2)
        with sc3:
            color_opt = st.selectbox(
                "แยกสีตาม",
                ["combined_pass", "fund_pass_all", "tech_pass_all", "sector"],
                index=1,
            )

        plot_df = df_all.copy()
        x_col, y_col = axis_map[x_label], axis_map[y_label]
        plot_df = plot_df.dropna(subset=[x_col, y_col])
        # Clip extreme outliers visually only for readability if P/B or D/E
        if not plot_df.empty:
            fig_sc = px.scatter(
                plot_df,
                x=x_col,
                y=y_col,
                color=color_opt,
                hover_name="ticker",
                hover_data=["name", "market_price", "fund_score", "tech_score_pct", "pb_ratio", "de_selected", "roe_pct", "div_yield_selected_pct"],
                labels={x_col: x_label, y_col: y_label},
                height=440,
            )
            st.plotly_chart(fig_sc, width="stretch")

# === TAB 2: Fundamental ===
with tab_fund:
    st.subheader(f"🏦 Fundamental Screener (นิยาม D/E: `{fcfg.active_de_col()}` | คะแนนเต็ม: **{f_max:g}**)")
    if df_all.empty:
        st.info("ยังไม่มีข้อมูล Fundamental ในไฟล์ cache")
    else:
        fc1, fc2, fc3 = st.columns([1.6, 1.4, 2])
        with fc1:
            f_view = st.radio(
                "โหมดการแสดงผล",
                ["แสดงทั้งหมด (เรียงตามคะแนน)", "เฉพาะที่ผ่านทุกเงื่อนไขที่เปิดใช้"],
                horizontal=False,
            )
        with fc2:
            min_f_score = st.slider(
                "คะแนน Fundamental ขั้นต่ำ",
                min_value=0.0,
                max_value=float(max(1.0, f_max)),
                value=0.0,
                step=0.5,
            )
        with fc3:
            st.caption(
                "แก้ไขจากโค้ดเดิมแล้ว:\n"
                "- `Payout Ratio` เทียบเป็นหน่วย `%` ตรงกันทั้งคะแนนและ filter (ไม่มีบั๊ก `<= 0.80`)\n"
                "- ไม่นับคะแนน `P/B <= 0.7` ซ้ำ 2 รอบ\n"
                "- จับคู่ปันผลกับราคาเฉลี่ยตาม **ปีปฏิทิน** จริง"
            )

        f_df = df_fund_pass if f_view == "เฉพาะที่ผ่านทุกเงื่อนไขที่เปิดใช้" else df_all
        f_df = f_df[f_df["fund_score"] >= min_f_score].copy()

        f_cols_show = [
            "ticker", "name", "fund_rank", "fund_score", "fund_score_pct",
            "fund_pass_all", "market_price", "book_value", "pb_ratio",
            "de_liabilities", "de_debt", "cash_cover_months",
            "roe_pct", "div_yield_selected_pct", "payout_ratio_pct",
            "eps_cagr_pct", "profitable_3y", "fcf_pos_3y",
            "pe_ratio", "eps_ttm", "fund_failed_list",
        ] + f_cond_cols
        f_cols_show = [c for c in f_cols_show if c in f_df.columns]
        # Remove duplicates while preserving order
        f_cols_show = list(dict.fromkeys(f_cols_show))

        st.write(f"พบ **{len(f_df):,}** หุ้น")
        st.dataframe(
            style_bool_cols(f_df[f_cols_show], ["fund_pass_all", "profitable_3y", "fcf_pos_3y"] + f_cond_cols),
            width="stretch",
            hide_index=True,
            height=440,
        )

        # Distribution chart
        dist = df_all.groupby("fund_score", as_index=False)["ticker"].count().rename(columns={"ticker": "จำนวนหุ้น"})
        fig_dist = px.bar(
            dist,
            x="fund_score",
            y="จำนวนหุ้น",
            title="การกระจายตัวของคะแนน Fundamental",
            height=300,
        )
        st.plotly_chart(fig_dist, width="stretch")

        csv_bytes = f_df[f_cols_show].to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        st.download_button(
            "📄 ดาวน์โหลดตารางนี้ (CSV)",
            data=csv_bytes,
            file_name="fundamental_screen.csv",
            mime="text/csv",
        )

# === TAB 3: Technical ===
with tab_tech:
    st.subheader(f"📈 Technical Screener (Wilder's RSI & EMA MACD adjust=False | คะแนนเต็ม: **{t_max:g}**)")

    t_sub1, t_sub2 = st.tabs(["📂 จากข้อมูลที่ Cache ไว้", "⚡ สแกนหุ้น Live / ปรับ Period เอง"])

    with t_sub1:
        if df_all.empty:
            st.info("ยังไม่มีข้อมูล cache — ใช้แท็บ 'สแกนหุ้น Live' ด้านข้างได้เลยครับ")
        else:
            t_view = st.radio(
                "กรอง Technical",
                ["เฉพาะที่ผ่านทุกเงื่อนไข (Ready To Rise)", "แสดงทั้งหมด (เรียงตาม Technical Score)"],
                horizontal=True,
            )
            t_df = df_tech_pass if t_view.startswith("เฉพาะ") else df_all
            t_df = t_df.sort_values(
                by=["tech_score", "vol_ratio", "rsi"],
                ascending=[False, False, False],
                na_position="last",
            )
            t_cols_show = [
                "ticker", "name", "tech_close", "tech_date",
                "chg_1d_pct", "chg_1m_pct", "chg_3m_pct",
                "ma20", "ma50", "ma200", "price_vs_ma50_pct", "price_vs_ma200_pct",
                "rsi", "macd", "macd_signal", "macd_hist",
                "volume", "vol_ma20", "vol_ratio", "avg_daily_value_m",
                "atr_pct", "from_52w_high_pct",
                "tech_score", "tech_score_pct", "tech_pass_all", "tech_failed_list",
            ] + t_cond_cols
            t_cols_show = list(dict.fromkeys([c for c in t_cols_show if c in t_df.columns]))

            st.write(f"พบ **{len(t_df):,}** หุ้น")
            st.dataframe(
                style_bool_cols(t_df[t_cols_show], ["tech_pass_all"] + t_cond_cols),
                width="stretch",
                hide_index=True,
                height=440,
            )

    with t_sub2:
        st.caption("ใส่หุ้นไทย (เช่น `OR.BK`, `COM7.BK`, `PTT.BK`) หรือหุ้นต่างประเทศ (เช่น `NVDA`, `AAPL`, `DSWL`) เพื่อคำนวณ indicator แบบ Live และปรับ Period เองได้")
        live_input = st.text_input("รายชื่อหุ้น (คั่นด้วย ,)", value="OR.BK, COM7.BK, PTT.BK, NVDA, DSWL")
        p1, p2, p3, p4, p5 = st.columns(5)
        with p1:
            live_period = st.selectbox("ช่วงเวลาย้อนหลัง", ["1y", "2y", "5y"], index=1)
        with p2:
            live_ma_s = st.number_input("MA Short", min_value=5, max_value=150, value=50, step=5)
        with p3:
            live_ma_l = st.number_input("MA Long", min_value=20, max_value=300, value=200, step=10)
        with p4:
            live_rsi_p = st.number_input("RSI Period", min_value=5, max_value=50, value=14, step=1)
        with p5:
            live_vol_ma = st.number_input("Volume MA", min_value=5, max_value=60, value=20, step=5)

        if st.button("🚀 สแกน Live ตอนนี้", type="primary"):
            syms = [s.strip().upper() for s in live_input.replace(";", ",").split(",") if s.strip()]
            live_rows = []
            live_histories: dict[str, pd.DataFrame] = {}
            with st.spinner(f"กำลังดึงราคาล่าสุดของ {len(syms)} หุ้น..."):
                for sym in syms:
                    hist = fetch_price_history(sym, period=live_period)
                    if hist.empty:
                        continue
                    live_histories[sym] = hist
                    m = extract_technical_metrics(
                        sym,
                        hist,
                        ma_short=int(live_ma_s),
                        ma_long=int(live_ma_l),
                        rsi_period=int(live_rsi_p),
                        vol_ma_period=int(live_vol_ma),
                    )
                    live_rows.append(m)

            if live_rows:
                df_live = pd.DataFrame(live_rows)
                from screener import evaluate_technical

                df_live_ev, live_t_cols, _ = evaluate_technical(df_live, tcfg)
                st.session_state["live_tech_df"] = df_live_ev
                st.session_state["live_tech_cols"] = live_t_cols
                st.session_state["live_histories"] = live_histories
                st.session_state["live_params"] = (int(live_ma_s), int(live_ma_l), int(live_rsi_p), int(live_vol_ma))
            else:
                st.warning("ไม่พบข้อมูลราคาสำหรับรายชื่อหุ้นที่ระบุ")

        if "live_tech_df" in st.session_state:
            df_live_ev = st.session_state["live_tech_df"]
            live_t_cols = st.session_state["live_tech_cols"]
            show_l_cols = [
                "ticker", "tech_close", "tech_date", "ma20", "ma50", "ma200", "rsi",
                "macd", "macd_signal", "macd_hist", "volume", "vol_ma20", "vol_ratio",
                "avg_daily_value_m", "atr_pct", "from_52w_high_pct",
                "tech_score", "tech_pass_all", "tech_failed_list",
            ] + live_t_cols
            show_l_cols = list(dict.fromkeys([c for c in show_l_cols if c in df_live_ev.columns]))
            st.dataframe(
                style_bool_cols(df_live_ev[show_l_cols], ["tech_pass_all"] + live_t_cols),
                width="stretch",
                hide_index=True,
            )

            live_histories = st.session_state.get("live_histories", {})
            ma_s, ma_l, rsi_p, vol_m = st.session_state.get("live_params", (50, 200, 14, 20))
            if live_histories:
                pick_sym = st.selectbox("เลือกดูกราฟ", list(live_histories.keys()), key="live_chart_pick")
                ind_df = compute_technical_series(
                    live_histories[pick_sym],
                    ma_short=ma_s,
                    ma_long=ma_l,
                    rsi_period=rsi_p,
                    vol_ma_period=vol_m,
                )
                st.plotly_chart(
                    plot_technical_chart(pick_sym, ind_df, ma_s, ma_l, tcfg.rsi_min, tcfg.rsi_max),
                    width="stretch",
                )

# === TAB 4: Stock Detail ===
with tab_detail:
    st.subheader("🔍 เจาะลึกรายหุ้น")
    if df_all.empty:
        st.info("ยังไม่มีข้อมูลในไฟล์ cache สำหรับเปิดหน้ารายตัว")
    else:
        ticker_list = df_all["ticker"].tolist()
        sel_ticker = st.selectbox("เลือกหุ้น", ticker_list, index=0)
        row = df_all[df_all["ticker"] == sel_ticker].iloc[0]

        st.markdown(f"### {row['ticker']} — {row.get('name', '')}")
        st.caption(f"Sector: **{row.get('sector', '-')}** | Industry: **{row.get('industry', '-')}**")

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("ราคา", f"{row.get('market_price', '-')}")
        m2.metric("P/B", f"{row.get('pb_ratio', '-')}")
        m3.metric("D/E (Liab/Eq)", f"{row.get('de_liabilities', '-')}")
        m4.metric("D/E (Debt/Eq)", f"{row.get('de_debt', '-')}")
        m5.metric("ROE (%)", f"{row.get('roe_pct', '-')}")
        m6.metric("Div Yield 3Y (%)", f"{row.get('avg_div_yield_3y_pct', '-')}")

        d_left, d_right = st.columns(2)
        with d_left:
            st.markdown("#### สรุปผลเงื่อนไข Fundamental")
            f_check_rows = [
                ("D/E Ratio (ที่เลือก)", row.get("de_selected"), f"≤ {fcfg.de_max}", row.get("F_DE")),
                ("Cash Cover (เดือน)", row.get("cash_cover_months"), f"≥ {fcfg.cash_cover_min}", row.get("F_CashCover")),
                ("P/B Ratio", row.get("pb_ratio"), f"≤ {fcfg.pb_max}", row.get("F_PB")),
                ("กำไรครบ 3 ปี", row.get("profitable_3y"), "True", row.get("F_Profit3Y")),
                ("Dividend Yield (%)", row.get("div_yield_selected_pct"), f"≥ {fcfg.div_yield_min}%", row.get("F_DivYield")),
                ("ROE (%)", row.get("roe_pct"), f"≥ {fcfg.roe_min}%", row.get("F_ROE")),
                ("EPS CAGR 3Y (%)", row.get("eps_cagr_pct"), f"> {fcfg.eps_cagr_min}%", row.get("F_EPSCAGR")),
                ("FCF บวกต่อเนื่อง 3 ปี", row.get("fcf_pos_3y"), "True", row.get("F_FCF3Y")),
                ("Payout Ratio (%)", row.get("payout_ratio_pct"), f"≤ {fcfg.payout_max}%", row.get("F_Payout")),
                ("NI(3Y) - Liab", format_large_num(row.get("ni3y_minus_liab")), "> 0", row.get("F_NI3Y_vs_Liab")),
                ("EPS (TTM)", row.get("eps_ttm"), "> 0", row.get("F_EPS_Pos")),
                ("P/E Ratio", row.get("pe_ratio"), f"{fcfg.pe_min}-{fcfg.pe_max}", row.get("F_PE")),
            ]
            chk_df = pd.DataFrame(f_check_rows, columns=["เงื่อนไข", "ค่าจริง", "เกณฑ์", "ผ่าน"])
            chk_df["ค่าจริง"] = chk_df["ค่าจริง"].map(
                lambda x: "True" if x is True else ("False" if x is False else ("-" if x is None or (isinstance(x, float) and pd.isna(x)) else str(x)))
            )
            chk_df["ผ่าน"] = chk_df["ผ่าน"].map(lambda x: "✅" if x else "❌")
            st.dataframe(chk_df, width="stretch", hide_index=True)

        with d_right:
            st.markdown("#### ปันผลย้อนหลัง 3 ปี (จับคู่ตรงปีปฏิทิน)")
            div_rows = []
            for i in (1, 2, 3):
                yr = row.get(f"div_y{i}_year")
                if pd.notna(yr):
                    div_rows.append({
                        "ปี": int(yr),
                        "ปันผลรวม/หุ้น": row.get(f"div_y{i}"),
                        "ราคาเฉลี่ยปีนั้น": row.get(f"avg_price_y{i}"),
                        "Yield (%)": row.get(f"div_yield_y{i}_pct"),
                    })
            if div_rows:
                st.dataframe(pd.DataFrame(div_rows), width="stretch", hide_index=True)
            else:
                st.write("ไม่มีข้อมูลปันผลย้อนหลัง")

            st.markdown("#### งบกำไร & FCF ย้อนหลัง 3 ปี")
            hist_fin = pd.DataFrame({
                "งวด": ["ปีล่าสุด (Y1)", "Y2", "Y3"],
                "Net Income": [row.get("net_income_y1"), row.get("net_income_y2"), row.get("net_income_y3")],
                "FCF": [row.get("fcf_y1"), row.get("fcf_y2"), row.get("fcf_y3")],
            })
            fig_fin = px.bar(
                hist_fin.melt(id_vars="งวด", var_name="รายการ", value_name="บาท"),
                x="งวด",
                y="บาท",
                color="รายการ",
                barmode="group",
                height=260,
            )
            st.plotly_chart(fig_fin, width="stretch")

        st.markdown("#### กราฟ Technical (Live 2 ปีย้อนหลัง)")
        with st.spinner(f"กำลังโหลดกราฟ {sel_ticker}..."):
            d_hist = fetch_price_history(sel_ticker, period="2y")
        if not d_hist.empty:
            d_ind = compute_technical_series(d_hist)
            st.plotly_chart(
                plot_technical_chart(sel_ticker, d_ind, 50, 200, tcfg.rsi_min, tcfg.rsi_max),
                width="stretch",
            )
        else:
            st.warning("ไม่พบข้อมูลราคาย้อนหลังสำหรับหุ้นตัวนี้")
