"""Parallel data pipeline for Thai/global stocks using yfinance.

Usage:
  python fetch_data.py                         # fetch all tickers in data/tickers.csv
  python fetch_data.py --limit 30              # quick test on first 30 tickers
  python fetch_data.py --symbols PTT.BK,SCB.BK # fetch specific symbols only
  python fetch_data.py --workers 6 --sleep 0.2 # tune concurrency
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import yfinance as yf

from metrics import (
    extract_fundamental_metrics,
    extract_technical_metrics,
    to_float,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_TICKERS_CSV = DATA_DIR / "tickers.csv"
OUTPUT_PARQUET = DATA_DIR / "stocks_latest.parquet"
OUTPUT_CSV = DATA_DIR / "stocks_latest.csv"
OUTPUT_META = DATA_DIR / "meta.json"


def load_tickers(csv_path: Path = DEFAULT_TICKERS_CSV) -> list[str]:
    """Load unique uppercase ticker symbols from CSV."""
    if not csv_path.exists():
        return []
    tickers: list[str] = []
    seen: set[str] = set()
    with csv_path.open("r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames and "ticker" in [c.strip().lower() for c in reader.fieldnames]:
            col = next(c for c in reader.fieldnames if c.strip().lower() == "ticker")
            for row in reader:
                sym = (row.get(col) or "").strip().upper()
                if sym and sym not in seen:
                    seen.add(sym)
                    tickers.append(sym)
        else:
            f.seek(0)
            for line in f:
                sym = line.strip().split(",")[0].strip().upper()
                if sym and sym != "TICKER" and sym not in seen:
                    seen.add(sym)
                    tickers.append(sym)
    return tickers


def _extract_ticker_df(batch_df: pd.DataFrame, ticker: str, single_mode: bool) -> Optional[pd.DataFrame]:
    """Slice one ticker's OHLCV DataFrame out of a yf.download result."""
    if batch_df is None or batch_df.empty:
        return None
    try:
        if single_mode:
            sub = batch_df.copy()
            if isinstance(sub.columns, pd.MultiIndex):
                sub.columns = sub.columns.get_level_values(0)
        elif isinstance(batch_df.columns, pd.MultiIndex):
            if ticker in batch_df.columns.get_level_values(0):
                sub = batch_df[ticker].copy()
            elif ticker in batch_df.columns.get_level_values(-1):
                sub = batch_df.xs(ticker, axis=1, level=-1).copy()
            else:
                return None
        else:
            return None
        if "Close" not in sub.columns:
            return None
        sub = sub.dropna(subset=["Close"])
        return sub if not sub.empty else None
    except Exception:
        return None


def batch_download_history(
    tickers: list[str],
    start_date: str,
    end_date: str,
    chunk_size: int = 80,
    pause_sec: float = 0.5,
) -> dict[str, pd.DataFrame]:
    """Download multi-year daily OHLCV in chunks via yf.download."""
    history_map: dict[str, pd.DataFrame] = {}
    total_chunks = (len(tickers) + chunk_size - 1) // chunk_size
    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i : i + chunk_size]
        chunk_idx = i // chunk_size + 1
        print(f"[Batch OHLCV {chunk_idx}/{total_chunks}] Downloading {len(chunk)} symbols...", flush=True)
        try:
            raw = yf.download(
                tickers=chunk,
                start=start_date,
                end=end_date,
                group_by="ticker",
                auto_adjust=False,
                actions=True,
                progress=False,
                threads=True,
            )
            single_mode = len(chunk) == 1
            for sym in chunk:
                sub = _extract_ticker_df(raw, sym, single_mode=single_mode)
                if sub is not None:
                    history_map[sym] = sub
        except Exception as exc:
            print(f"  WARN: batch chunk {chunk_idx} failed: {exc}", flush=True)
        if chunk_idx < total_chunks and pause_sec > 0:
            time.sleep(pause_sec)
    return history_map


def fetch_single_ticker(
    ticker: str,
    hist_df: Optional[pd.DataFrame],
    sleep_sec: float = 0.15,
    retries: int = 1,
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Fetch Fundamental + Technical metrics for one ticker safely."""
    last_err: Optional[str] = None
    for attempt in range(retries + 1):
        try:
            if sleep_sec > 0:
                time.sleep(sleep_sec)

            tk = yf.Ticker(ticker)

            info: dict[str, Any] = {}
            for info_attempt in range(2):
                try:
                    info = tk.info or {}
                except Exception:
                    info = {}
                if info and (info.get("sector") or info.get("bookValue") or info.get("shortName")):
                    break
                if info_attempt == 0:
                    time.sleep(0.5)

            try:
                bs = tk.balance_sheet
            except Exception:
                bs = None

            try:
                fin = tk.financials
            except Exception:
                fin = None

            try:
                cf = tk.cashflow
            except Exception:
                cf = None

            # Fallback price history if batch download missed this ticker
            local_hist = hist_df
            if local_hist is None or local_hist.empty:
                try:
                    start_dt = (datetime.now() - timedelta(days=4 * 365 + 30)).strftime("%Y-%m-%d")
                    local_hist = tk.history(start=start_dt, auto_adjust=False, actions=True)
                except Exception:
                    local_hist = None

            # Reuse Dividends from batch yf.download(actions=True) to avoid slow extra API calls
            divs: Optional[pd.Series] = None
            if local_hist is not None and not local_hist.empty and "Dividends" in local_hist.columns:
                div_col = local_hist["Dividends"].dropna()
                divs = div_col[div_col > 0]
            else:
                try:
                    divs = tk.dividends
                except Exception:
                    divs = None

            has_price = local_hist is not None and not local_hist.empty
            has_stmt = (bs is not None and not bs.empty) or (fin is not None and not fin.empty)
            if not info and not has_price and not has_stmt:
                return None, "no_data"

            price_fallback = None
            if has_price and "Close" in local_hist.columns:
                closes = local_hist["Close"].dropna()
                if not closes.empty:
                    price_fallback = to_float(closes.iloc[-1])

            fund = extract_fundamental_metrics(
                ticker=ticker,
                info=info,
                balance_sheet=bs,
                income_stmt=fin,
                cashflow_stmt=cf,
                hist_long=local_hist,
                dividends=divs,
                market_price_fallback=price_fallback,
            )
            tech = extract_technical_metrics(ticker=ticker, df=local_hist)

            row = {**fund, **{k: v for k, v in tech.items() if k != "ticker"}}
            row["has_financials"] = bool(has_stmt)
            row["has_price_history"] = bool(has_price)
            return row, None
        except Exception as exc:
            last_err = str(exc)
            if attempt < retries:
                time.sleep(1.0 * (attempt + 1))

    return None, last_err or "unknown_error"


def save_outputs(
    rows: list[dict[str, Any]],
    failed: list[dict[str, str]],
    total_requested: int,
    elapsed_sec: float,
    output_dir: Path = DATA_DIR,
) -> tuple[Path, Path, Path]:
    """Save clean DataFrame outputs (Parquet + CSV) and metadata JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("ticker").reset_index(drop=True)

    parquet_path = output_dir / "stocks_latest.parquet"
    csv_path = output_dir / "stocks_latest.csv"
    meta_path = output_dir / "meta.json"

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    try:
        df.to_parquet(parquet_path, index=False)
    except Exception as exc:
        print(f"WARN: could not write parquet ({exc}); CSV saved.", flush=True)

    meta = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_requested": total_requested,
        "total_fetched": len(rows),
        "total_failed": len(failed),
        "elapsed_seconds": round(elapsed_sec, 1),
        "failed_symbols": failed[:200],
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return parquet_path, csv_path, meta_path


def run_fetch(
    tickers: list[str],
    workers: int = 6,
    sleep_sec: float = 0.15,
    chunk_size: int = 80,
    output_dir: Path = DATA_DIR,
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Run full batch OHLCV + parallel Fundamental fetch pipeline."""
    t0 = time.time()
    end_date = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=4 * 365 + 30)).strftime("%Y-%m-%d")

    print(f"Starting fetch for {len(tickers)} tickers (workers={workers}, sleep={sleep_sec}s)", flush=True)
    history_map = batch_download_history(tickers, start_date=start_date, end_date=end_date, chunk_size=chunk_size)
    print(f"Batch OHLCV complete: got price history for {len(history_map)}/{len(tickers)} tickers.", flush=True)

    rows: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    done = 0

    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        future_map = {
            executor.submit(fetch_single_ticker, sym, history_map.get(sym), sleep_sec): sym
            for sym in tickers
        }
        for future in as_completed(future_map):
            sym = future_map[future]
            done += 1
            try:
                row, err = future.result()
                if row is not None:
                    rows.append(row)
                else:
                    failed.append({"ticker": sym, "reason": err or "empty"})
            except Exception as exc:
                failed.append({"ticker": sym, "reason": str(exc)})

            if done % 50 == 0 or done == len(tickers):
                elapsed = time.time() - t0
                print(
                    f"Progress: {done}/{len(tickers)} | ok={len(rows)} | failed={len(failed)} | {elapsed:.1f}s",
                    flush=True,
                )

    elapsed = time.time() - t0
    pq_path, csv_path, meta_path = save_outputs(
        rows=rows,
        failed=failed,
        total_requested=len(tickers),
        elapsed_sec=elapsed,
        output_dir=output_dir,
    )
    print(f"Done in {elapsed:.1f}s -> {pq_path.name}, {csv_path.name}, {meta_path.name}", flush=True)
    return pd.DataFrame(rows), failed


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch stock Fundamental & Technical data via yfinance.")
    parser.add_argument("--tickers-file", type=Path, default=DEFAULT_TICKERS_CSV, help="Path to tickers CSV")
    parser.add_argument("--symbols", type=str, default="", help="Comma-separated symbols (overrides CSV)")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of tickers (0 = all)")
    parser.add_argument("--workers", type=int, default=6, help="ThreadPool worker count")
    parser.add_argument("--sleep", type=float, default=0.15, help="Per-ticker polite sleep (seconds)")
    parser.add_argument("--chunk-size", type=int, default=80, help="Batch yf.download chunk size")
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR, help="Output directory")
    args = parser.parse_args()

    if args.symbols.strip():
        tickers = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    else:
        tickers = load_tickers(args.tickers_file)

    if args.limit > 0:
        tickers = tickers[: args.limit]

    if not tickers:
        print("No tickers found to fetch.", file=sys.stderr)
        return 1

    run_fetch(
        tickers=tickers,
        workers=args.workers,
        sleep_sec=args.sleep,
        chunk_size=args.chunk_size,
        output_dir=args.out_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
