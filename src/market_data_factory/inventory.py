"""Phase 5: Historical Data Discovery & Inventory (M1 bars and Ticks)."""

from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path
from typing import Any

import MetaTrader5 as mt5

from .config import (
    METADATA_DIR,
    RAW_SOURCE_ID,
    REPORTS_DIR,
    ensure_directories,
)
from .mt5_client import connect_mt5_readonly, disconnect_mt5


def _probe_m1_history(symbol: str, now_utc: dt.datetime) -> dict[str, Any]:
    """Probe actual M1 bar availability on the MT5 server using copy_rates_range."""
    earliest_dt: dt.datetime | None = None
    latest_dt: dt.datetime | None = None
    total_bars = 0
    errors: list[str] = []
    missing_years: list[int] = []

    # Probe year by year from 2005 up to current year to avoid huge single-call memory spikes
    start_year = 2005
    end_year = now_utc.year

    for year in range(start_year, end_year + 1):
        y_start = dt.datetime(year, 1, 1, tzinfo=dt.timezone.utc)
        y_end = min(
            dt.datetime(year + 1, 1, 1, tzinfo=dt.timezone.utc),
            now_utc,
        )
        rates = mt5.copy_rates_range(symbol, mt5.TIMEFRAME_M1, y_start, y_end)
        if rates is None:
            err = mt5.last_error()
            # Only record as error if we already saw data in an earlier year
            if earliest_dt is not None:
                errors.append(f"M1 {year}: {err}")
                missing_years.append(year)
            continue

        n = len(rates)
        if n > 0:
            first_ts = dt.datetime.fromtimestamp(int(rates[0]["time"]), tz=dt.timezone.utc)
            last_ts = dt.datetime.fromtimestamp(int(rates[-1]["time"]), tz=dt.timezone.utc)
            if earliest_dt is None or first_ts < earliest_dt:
                earliest_dt = first_ts
            if latest_dt is None or last_ts > latest_dt:
                latest_dt = last_ts
            total_bars += n
        else:
            if earliest_dt is not None:
                missing_years.append(year)

    return {
        "m1_earliest_utc": earliest_dt.isoformat() if earliest_dt else None,
        "m1_latest_utc": latest_dt.isoformat() if latest_dt else None,
        "m1_total_bars": total_bars,
        "m1_missing_years": missing_years,
        "m1_errors": errors,
    }


def _probe_tick_history(symbol: str, now_utc: dt.datetime) -> dict[str, Any]:
    """Probe actual historical tick availability on the MT5 server using copy_ticks_range.

    Uses fast 1-day probes per month to discover earliest/latest tick availability
    without loading hundreds of millions of ticks into RAM during inventory.
    """
    earliest_dt: dt.datetime | None = None
    latest_dt: dt.datetime | None = None
    sampled_ticks = 0
    months_with_ticks = 0
    errors: list[str] = []
    missing_months: list[str] = []

    cur_year, cur_month = now_utc.year, now_utc.month
    consecutive_empty = 0
    max_months_back = 120

    # First get latest tick from last 3 days
    recent = mt5.copy_ticks_range(symbol, now_utc - dt.timedelta(days=3), now_utc, mt5.COPY_TICKS_ALL)
    if recent is not None and len(recent) > 0:
        latest_dt = dt.datetime.fromtimestamp(int(recent[-1]["time"]), tz=dt.timezone.utc)

    for _ in range(max_months_back):
        # Probe a 2-day window mid-month (15th-17th) to avoid weekends/holidays
        probe_day = min(15, now_utc.day) if (cur_year == now_utc.year and cur_month == now_utc.month) else 15
        p_start = dt.datetime(cur_year, cur_month, max(1, probe_day - 2), tzinfo=dt.timezone.utc)
        p_end = min(p_start + dt.timedelta(days=3), now_utc)

        ticks = mt5.copy_ticks_range(symbol, p_start, p_end, mt5.COPY_TICKS_ALL)
        if ticks is None:
            err = mt5.last_error()
            errors.append(f"TICKS {cur_year}-{cur_month:02d}: {err}")
            consecutive_empty += 1
        elif len(ticks) == 0:
            consecutive_empty += 1
            if latest_dt is not None:
                missing_months.append(f"{cur_year}-{cur_month:02d}")
        else:
            consecutive_empty = 0
            months_with_ticks += 1
            sampled_ticks += len(ticks)
            first_ts = dt.datetime.fromtimestamp(int(ticks[0]["time"]), tz=dt.timezone.utc)
            if earliest_dt is None or first_ts < earliest_dt:
                earliest_dt = first_ts

        if consecutive_empty >= 3:
            missing_months = [
                m for m in missing_months
                if earliest_dt is not None and m >= earliest_dt.strftime("%Y-%m")
            ]
            break

        if cur_month == 1:
            cur_year -= 1
            cur_month = 12
        else:
            cur_month -= 1

    # Estimate total ticks from sampled 3-day windows (~10x per month)
    est_total_ticks = int(sampled_ticks * 7.5) if months_with_ticks > 0 else 0

    return {
        "tick_earliest_utc": earliest_dt.isoformat() if earliest_dt else None,
        "tick_latest_utc": latest_dt.isoformat() if latest_dt else None,
        "tick_total_count": est_total_ticks,
        "tick_missing_months": sorted(missing_months),
        "tick_errors": errors,
    }


def run_history_inventory() -> list[dict[str, Any]]:
    """Run Phase 5 historical inventory for all confirmed instruments."""
    ensure_directories()
    reg_path = METADATA_DIR / "instrument_registry.json"
    registry = json.loads(reg_path.read_text(encoding="utf-8"))

    ctx = connect_mt5_readonly()
    rows: list[dict[str, Any]] = []
    now_utc = dt.datetime.now(dt.timezone.utc)

    try:
        for canonical, entry in registry["instruments"].items():
            symbol = entry.get("selected_symbol")
            if not symbol:
                raise RuntimeError(f"Instrument {canonical} has no selected_symbol in registry.")

            mt5.symbol_select(symbol, True)
            m1_info = _probe_m1_history(symbol, now_utc)
            tick_info = _probe_tick_history(symbol, now_utc)

            downloadable_m1 = (
                f"{m1_info['m1_earliest_utc']} -> {m1_info['m1_latest_utc']}"
                if m1_info["m1_earliest_utc"]
                else "NONE"
            )
            downloadable_ticks = (
                f"{tick_info['tick_earliest_utc']} -> {tick_info['tick_latest_utc']}"
                if tick_info["tick_earliest_utc"]
                else "NONE"
            )
            all_errors = m1_info["m1_errors"] + tick_info["tick_errors"]

            rows.append(
                {
                    "canonical_instrument": canonical,
                    "mt5_symbol": symbol,
                    "data_source": f"{RAW_SOURCE_ID} ({ctx.server})",
                    "m1_earliest_utc": m1_info["m1_earliest_utc"] or "",
                    "m1_latest_utc": m1_info["m1_latest_utc"] or "",
                    "m1_total_bars": m1_info["m1_total_bars"],
                    "m1_missing_periods": ",".join(map(str, m1_info["m1_missing_years"])) or "None",
                    "tick_earliest_utc": tick_info["tick_earliest_utc"] or "",
                    "tick_latest_utc": tick_info["tick_latest_utc"] or "",
                    "tick_total_count": tick_info["tick_total_count"],
                    "tick_missing_periods": ",".join(tick_info["tick_missing_months"]) or "None",
                    "downloadable_m1_range": downloadable_m1,
                    "downloadable_tick_range": downloadable_ticks,
                    "download_errors": "; ".join(all_errors) if all_errors else "None",
                }
            )
    finally:
        disconnect_mt5()

    # Write CSV
    csv_path = REPORTS_DIR / "history_inventory.csv"
    fieldnames = list(rows[0].keys()) if rows else []
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Write Markdown
    md_lines = [
        "# Historical Market Data Inventory Report",
        "",
        f"- **Generated (UTC):** {now_utc.strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"- **Data Source:** `{RAW_SOURCE_ID}` (`{ctx.server}`, DEMO)",
        "- **MT5 Terminal Setting:** `Max bars in chart = Unlimited` (confirmed by user)",
        "",
        "## Summary Table",
        "",
        "| Canonical | MT5 Symbol | M1 Earliest (UTC) | M1 Latest (UTC) | Total M1 Bars | Tick Earliest (UTC) | Tick Latest (UTC) | Total Ticks | Errors |",
        "|---|---|---|---|---:|---|---|---:|---|",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['canonical_instrument']}` | `{r['mt5_symbol']}` | "
            f"`{r['m1_earliest_utc'][:19]}` | `{r['m1_latest_utc'][:19]}` | {r['m1_total_bars']:,} | "
            f"`{r['tick_earliest_utc'][:19]}` | `{r['tick_latest_utc'][:19]}` | {r['tick_total_count']:,} | "
            f"{r['download_errors']} |"
        )
    md_lines.extend(
        [
            "",
            "## Notes on MT5 Historical Availability",
            "",
            "- Only data actually served by the Exness MT5 Demo server is reported; no multi-decade history is assumed.",
            "- Periods where tick history is unavailable while M1 bars exist will be tagged `BAR_ONLY` in the Data Audit Gate.",
            "",
        ]
    )
    md_path = REPORTS_DIR / "history_inventory.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    return rows
