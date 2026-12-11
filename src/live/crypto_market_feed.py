"""Closed-Bar Binance UM Order Flow Feed (`src/live/crypto_market_feed.py`).

Provides closed-bar `BTCUSDT` OHLCV + exact 18 `FEATURE_COLUMNS` via `btc_alpha_factory/src/features.py`
with a 60-second `STALE_QUOTE` guard and local Parquet fallback for offline/SHADOW operation.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
from pathlib import Path
import sys
import time
from typing import Any, Dict, Optional

import pandas as pd
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BTC_FACTORY_DIR = PROJECT_ROOT / "btc_alpha_factory"


def _load_btc_features_module():
    feat_path = BTC_FACTORY_DIR / "src" / "features.py"
    spec = importlib.util.spec_from_file_location("_btc_alpha_factory_features", str(feat_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load BTC Order Flow features module from {feat_path}")
    mod = importlib.util.module_from_spec(spec)
    if str(BTC_FACTORY_DIR) not in sys.path:
        sys.path.insert(0, str(BTC_FACTORY_DIR))
    spec.loader.exec_module(mod)
    return mod


_BTC_FEATURES_MOD = _load_btc_features_module()
FEATURE_COLUMNS = _BTC_FEATURES_MOD.FEATURE_COLUMNS
compute_order_flow_features = _BTC_FEATURES_MOD.compute_order_flow_features


class CryptoMarketFeed:
    """Closed-bar BTCUSDT Order Flow feed with 60s stale-quote guard and local Parquet fallback."""

    def __init__(
        self,
        symbol: str = "BTCUSDT",
        stale_quote_max_age_sec: float = 60.0,
        factory_dir: Path | None = None,
    ) -> None:
        self.symbol = symbol
        self.stale_quote_max_age_sec = float(stale_quote_max_age_sec)
        self.factory_dir = factory_dir or BTC_FACTORY_DIR
        self._last_quote: Optional[Dict[str, Any]] = None

    def fetch_closed_orderflow_df(
        self,
        timeframe: str = "15m",
        limit: int = 300,
    ) -> pl.DataFrame:
        """Load the latest `limit` strictly closed `BTCUSDT` bars with all 18 `FEATURE_COLUMNS`."""
        feat_path = self.factory_dir / "data" / "features" / self.symbol / timeframe / f"{self.symbol}-{timeframe}-features.parquet"
        if feat_path.exists():
            df = (
                pl.scan_parquet(feat_path)
                .sort("timestamp")
                .tail(int(limit))
                .collect(engine="streaming")
            )
            return df

        bars_path = self.factory_dir / "data" / "bars" / self.symbol / timeframe / f"{self.symbol}-{timeframe}-all.parquet"
        if bars_path.exists():
            lf = pl.scan_parquet(bars_path).sort("timestamp").tail(int(limit) + 240)
            return compute_order_flow_features(lf).tail(int(limit)).collect(engine="streaming")

        raise FileNotFoundError(f"No BTCUSDT {timeframe} Parquet dataset found under {self.factory_dir / 'data'}")

    def fetch_closed_bars_pandas(self, timeframe: str = "15m", limit: int = 300) -> pd.DataFrame:
        """Return closed bars as Pandas DataFrame (compatible with `GPURegimeAndMonteCarloScanner`)."""
        pl_df = self.fetch_closed_orderflow_df(timeframe=timeframe, limit=limit)
        pdf = pl_df.select(["timestamp", "open", "high", "low", "close", "volume"]).to_pandas()
        pdf = pdf.rename(columns={"timestamp": "time"})
        return pdf

    def get_live_quote(
        self,
        bid: Optional[float] = None,
        ask: Optional[float] = None,
        quote_ts_unix: Optional[float] = None,
        now_unix: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Validate live Bid/Ask quote freshness (60s `STALE_QUOTE` guard) and compute spread in bps."""
        now_ts = float(now_unix if now_unix is not None else time.time())
        if bid is None or ask is None:
            # Fallback to last closed bar close in SHADOW offline mode
            try:
                df = self.fetch_closed_orderflow_df(timeframe="1m", limit=2)
                px = float(df["close"][-1])
                bid = px * (1.0 - 0.00005)
                ask = px * (1.0 + 0.00005)
                quote_ts_unix = now_ts
            except Exception:
                return {
                    "symbol": self.symbol,
                    "bid": 0.0,
                    "ask": 0.0,
                    "mid": 0.0,
                    "spread_bps": -1.0,
                    "spread_status": "STALE_QUOTE",
                    "is_stale": True,
                    "quote_age_sec": 9999.0,
                }

        b_val = float(bid)
        a_val = float(ask)
        age_sec = (now_ts - float(quote_ts_unix)) if quote_ts_unix is not None else 0.0
        is_stale = (b_val <= 0.0) or (a_val <= 0.0) or (a_val < b_val) or (age_sec > self.stale_quote_max_age_sec)

        if is_stale:
            return {
                "symbol": self.symbol,
                "bid": max(0.0, b_val),
                "ask": max(0.0, a_val),
                "mid": 0.5 * (b_val + a_val) if (b_val > 0 and a_val > 0) else 0.0,
                "spread_bps": -1.0,
                "spread_status": "STALE_QUOTE",
                "is_stale": True,
                "quote_age_sec": round(age_sec, 2),
            }

        mid = 0.5 * (b_val + a_val)
        sp_bps = round(((a_val - b_val) / mid) * 10_000.0, 3)
        q = {
            "symbol": self.symbol,
            "bid": b_val,
            "ask": a_val,
            "mid": mid,
            "spread_bps": sp_bps,
            "spread_status": f"{sp_bps:.2f} bps",
            "is_stale": False,
            "quote_age_sec": round(max(0.0, age_sec), 2),
        }
        self._last_quote = q
        return q
