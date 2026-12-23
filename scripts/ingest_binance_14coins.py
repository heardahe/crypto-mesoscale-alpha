#!/usr/bin/env python3
"""Public Binance S3 Data Downloader for 14 Liquid USDT-M Perpetual Contracts.

Downloads unauthenticated public market history from `data.binance.vision` (no API keys required):
  - Perp 1h klines, Spot 1h klines, Perp 1h premiumIndexKlines, and 8h settled fundingRate.
  - Strictly aligns all rows to causal bar close `decision_ts = open_time + 1h`.

Usage:
  python scripts/ingest_binance_14coins.py --start 2020-10 --end 2026-11 --out-dir data/multi_asset
"""

from __future__ import annotations

import argparse
import io
import json
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

S3_BASE = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"

UNIVERSE_14: Tuple[str, ...] = (
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "SOLUSDT", "DOGEUSDT", "ADAUSDT",
    "LINKUSDT", "AVAXUSDT", "LTCUSDT", "DOTUSDT", "BCHUSDT", "ETCUSDT", "UNIUSDT",
)


def _parse_months(start_ym: str, end_ym: str) -> List[Tuple[int, int]]:
    sy, sm = map(int, start_ym.split("-"))
    ey, em = map(int, end_ym.split("-"))
    out: List[Tuple[int, int]] = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        out.append((y, m))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def _fetch_zip_csv(url: str, retries: int = 3) -> Optional[pd.DataFrame]:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "crypto-mesoscale-alpha/1.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw = resp.read()
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                with zf.open(zf.namelist()[0]) as f:
                    data = f.read()
            first = data.split(b"\n", 1)[0].decode("utf-8", errors="ignore").strip()
            has_hdr = any(ch.isalpha() for ch in first.split(",")[0])
            return pd.read_csv(io.BytesIO(data), header=0 if has_hdr else None)
        except urllib.error.HTTPError as e:
            if e.code in (404, 403):
                return None
            time.sleep(0.3 * (attempt + 1))
        except Exception:
            time.sleep(0.3 * (attempt + 1))
    return None


def _norm_ts_ms(arr: np.ndarray) -> np.ndarray:
    x = pd.to_numeric(pd.Series(arr), errors="coerce").to_numpy(dtype=np.float64)
    return np.nan_to_num(np.where(x > 1e14, x / 1000.0, x), nan=0.0).astype(np.int64)


def _download_klines(sym: str, kind: str, months: List[Tuple[int, int]]) -> pd.DataFrame:
    if kind == "perp":
        urls = [f"{S3_BASE}/data/futures/um/monthly/klines/{sym}/1h/{sym}-1h-{y}-{m:02d}.zip" for y, m in months]
    elif kind == "spot":
        urls = [f"{S3_BASE}/data/spot/monthly/klines/{sym}/1h/{sym}-1h-{y}-{m:02d}.zip" for y, m in months]
    elif kind == "premium":
        urls = [f"{S3_BASE}/data/futures/um/monthly/premiumIndexKlines/{sym}/1h/{sym}-1h-{y}-{m:02d}.zip" for y, m in months]
    else:
        raise ValueError(kind)

    dfs = []
    with ThreadPoolExecutor(max_workers=16) as ex:
        for df in ex.map(_fetch_zip_csv, urls):
            if df is not None and len(df) > 0:
                dfs.append(df.iloc[:, :11].set_axis(list(range(min(11, df.shape[1]))), axis=1))
    cat = pd.concat(dfs, axis=0, ignore_index=True)
    dec_ts = pd.to_datetime(_norm_ts_ms(cat.iloc[:, 0].to_numpy()) + 3_600_000, unit="ms", utc=True)

    if kind == "perp":
        out = pd.DataFrame(
            {
                "open": pd.to_numeric(cat.iloc[:, 1], errors="coerce").to_numpy(dtype=np.float64),
                "high": pd.to_numeric(cat.iloc[:, 2], errors="coerce").to_numpy(dtype=np.float64),
                "low": pd.to_numeric(cat.iloc[:, 3], errors="coerce").to_numpy(dtype=np.float64),
                "close": pd.to_numeric(cat.iloc[:, 4], errors="coerce").to_numpy(dtype=np.float64),
                "volume": pd.to_numeric(cat.iloc[:, 5], errors="coerce").to_numpy(dtype=np.float64),
                "quote_volume": pd.to_numeric(cat.iloc[:, 7], errors="coerce").to_numpy(dtype=np.float64),
                "trades": pd.to_numeric(cat.iloc[:, 8], errors="coerce").to_numpy(dtype=np.float64),
                "taker_buy_vol": pd.to_numeric(cat.iloc[:, 9], errors="coerce").to_numpy(dtype=np.float64),
                "taker_buy_quote_vol": pd.to_numeric(cat.iloc[:, 10], errors="coerce").to_numpy(dtype=np.float64),
            },
            index=dec_ts,
        )
    elif kind == "spot":
        out = pd.DataFrame(
            {
                "spot_close": pd.to_numeric(cat.iloc[:, 4], errors="coerce").to_numpy(dtype=np.float64),
                "spot_quote_vol": pd.to_numeric(cat.iloc[:, 7], errors="coerce").to_numpy(dtype=np.float64),
                "spot_taker_buy_quote_vol": pd.to_numeric(cat.iloc[:, 10], errors="coerce").to_numpy(dtype=np.float64),
            },
            index=dec_ts,
        )
    else:
        out = pd.DataFrame({"prem_close": pd.to_numeric(cat.iloc[:, 4], errors="coerce").to_numpy(dtype=np.float64)}, index=dec_ts)
    return out[~out.index.duplicated(keep="last")].sort_index()


def _download_funding(sym: str, months: List[Tuple[int, int]]) -> pd.Series:
    urls = [f"{S3_BASE}/data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{y}-{m:02d}.zip" for y, m in months]
    dfs = []
    with ThreadPoolExecutor(max_workers=16) as ex:
        for df in ex.map(_fetch_zip_csv, urls):
            if df is not None and len(df) > 0:
                dfs.append(df)
    cat = pd.concat(dfs, axis=0, ignore_index=True)
    ct = _norm_ts_ms(cat.iloc[:, 0].to_numpy())
    ts = pd.to_datetime(((ct + 1_800_000) // 3_600_000) * 3_600_000, unit="ms", utc=True)
    s = pd.Series(pd.to_numeric(cat[cat.columns[-1]], errors="coerce").to_numpy(dtype=np.float64), index=ts)
    return s[~s.index.duplicated(keep="last")].sort_index()


def main() -> int:
    ap = argparse.ArgumentParser(description="Download public Binance USDT-M 14-coin hourly panel.")
    ap.add_argument("--start", default="2020-10", help="Start month YYYY-MM")
    ap.add_argument("--end", default="2026-11", help="End month YYYY-MM")
    ap.add_argument("--out-dir", default="data/multi_asset", help="Output directory")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    months = _parse_months(args.start, args.end)
    start_ts = pd.Timestamp(f"{args.start}-01 01:00:00+00:00")
    end_ts = pd.Timestamp(f"{args.end}-01 00:00:00+00:00") + pd.offsets.MonthEnd(1) + pd.Timedelta(hours=24)
    full_idx = pd.date_range(start=start_ts, end=end_ts, freq="1h", tz="UTC")

    frames = []
    for sym in UNIVERSE_14:
        t0 = time.perf_counter()
        perp = _download_klines(sym, "perp", months)
        spot = _download_klines(sym, "spot", months)
        prem = _download_klines(sym, "premium", months)
        fund = _download_funding(sym, months)

        df = pd.DataFrame(index=full_idx)
        df.index.name = "decision_ts"
        for c in perp.columns:
            df[c] = perp[c].reindex(full_idx)
        for c in spot.columns:
            df[c] = spot[c].reindex(full_idx)
        df["prem_close"] = prem["prem_close"].reindex(full_idx).ffill().fillna(0.0)
        df["close"] = df["close"].ffill()
        for c in ("open", "high", "low"):
            df[c] = df[c].fillna(df["close"])
        for c in ("volume", "quote_volume", "trades", "taker_buy_vol", "taker_buy_quote_vol", "spot_quote_vol", "spot_taker_buy_quote_vol"):
            df[c] = df[c].fillna(0.0)
        df["spot_close"] = df["spot_close"].ffill().fillna(df["close"])

        p_twap = df["prem_close"].rolling(8, min_periods=1).mean().fillna(0.0)
        df["predicted_funding_8h"] = np.clip(p_twap + np.clip(0.0001 - p_twap, -0.0005, 0.0005), -0.0075, 0.0075)
        df["settled_funding_rate"] = fund.reindex(full_idx).fillna(0.0)
        df["symbol"] = sym
        frames.append(df.reset_index())
        print(f"  {sym:8s} | rows={len(df):,} ({time.perf_counter()-t0:.1f}s)")

    panel = pd.concat(frames, axis=0, ignore_index=True).sort_values(["decision_ts", "symbol"]).reset_index(drop=True)
    out_file = out_dir / "panel_1h_14coins.parquet"
    panel.to_parquet(out_file, index=False)
    print(f"[DONE] Saved {len(panel):,} rows -> {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
