"""Phase 13 & 14: Data Audit Gate & Final Audit Reporting Suite."""

from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path
from typing import Any

from .config import METADATA_DIR, RAW_SOURCE_ID, REPORTS_DIR, ensure_directories


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def generate_final_reports(
    quality_results: list[dict[str, Any]],
    cost_rows: list[dict[str, Any]],
    canonical_counts: dict[str, dict[str, int]],
) -> Path:
    """Evaluate Data Audit Gate and write all Phase 14 CSV and Markdown reports."""
    ensure_directories()
    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    reg = json.loads((METADATA_DIR / "instrument_registry.json").read_text(encoding="utf-8"))

    m1_q = {q["canonical_instrument"]: q for q in quality_results if q["data_type"] == "M1_BARS"}
    tk_q = {q["canonical_instrument"]: q for q in quality_results if q["data_type"] == "TICKS"}
    cost_map = {c["canonical_instrument"]: c for c in cost_rows}

    coverage_rows: list[dict[str, Any]] = []
    cost_ver_rows: list[dict[str, Any]] = []
    tick_cov_rows: list[dict[str, Any]] = []

    for canonical, entry in reg["instruments"].items():
        mt5_sym = entry["selected_symbol"]
        mq = m1_q.get(canonical, {})
        tq = tk_q.get(canonical, {})
        cr = cost_map.get(canonical, {})
        cc = canonical_counts.get(canonical, {})

        m1_status = mq.get("status", "FAIL")
        tk_status = tq.get("status", "WARNING")
        comm_status = cr.get("commission_verification_status", "MANUAL_VERIFICATION_REQUIRED")
        has_ticks = int(tq.get("clean_rows", 0)) > 0

        # Strict Data Audit Gate (Section 13):
        # - Never mark READY for full-cost backtest if commission is unverified.
        # - Never pass FAIL data.
        # - Mark BAR_ONLY if ticks are missing.
        if m1_status == "FAIL":
            readiness = "NOT_READY_FAIL"
        elif comm_status != "VERIFIED":
            readiness = (
                "PENDING_COMMISSION_VERIFICATION (BAR_ONLY)"
                if not has_ticks
                else "PENDING_COMMISSION_VERIFICATION"
            )
        elif not has_ticks:
            readiness = "BACKTEST_READY_BAR_ONLY"
        else:
            readiness = "BACKTEST_READY"

        coverage_rows.append(
            {
                "canonical_instrument": canonical,
                "mt5_symbol": mt5_sym,
                "m1_start_utc": mq.get("start_utc", ""),
                "m1_end_utc": mq.get("end_utc", ""),
                "m1_clean_bars": mq.get("clean_rows", 0),
                "m5_bars": cc.get("M5", 0),
                "m15_bars": cc.get("M15", 0),
                "m30_bars": cc.get("M30", 0),
                "h1_bars": cc.get("H1", 0),
                "h4_bars": cc.get("H4", 0),
                "d1_bars": cc.get("D1", 0),
                "clean_ticks": tq.get("clean_rows", 0),
                "missing_data_pct": mq.get("missing_data_pct", 0.0),
                "m1_quality_status": m1_status,
                "tick_quality_status": tk_status,
                "commission_verification": comm_status,
                "backtest_readiness": readiness,
            }
        )

        cost_ver_rows.append(
            {
                "canonical_instrument": canonical,
                "mt5_symbol": mt5_sym,
                "spread_source": cr.get("spread_source", ""),
                "spread_median_pts": cr.get("spread_median_pts"),
                "spread_avg_pts": cr.get("spread_avg_pts"),
                "spread_p90_pts": cr.get("spread_p90_pts"),
                "spread_p95_pts": cr.get("spread_p95_pts"),
                "spread_max_pts": cr.get("spread_max_pts"),
                "commission_per_lot_round_turn": cr.get("commission_per_lot_round_turn"),
                "commission_verification_status": comm_status,
                "slippage_status": cr.get("slippage_status", ""),
            }
        )

        tick_cov_rows.append(
            {
                "canonical_instrument": canonical,
                "mt5_symbol": mt5_sym,
                "tick_start_utc": tq.get("start_utc", ""),
                "tick_end_utc": tq.get("end_utc", ""),
                "raw_ticks": tq.get("raw_rows", 0),
                "clean_ticks": tq.get("clean_rows", 0),
                "quarantined_ticks": tq.get("quarantined_rows", 0),
                "coverage_classification": "TICK_AND_BAR" if has_ticks else "BAR_ONLY",
            }
        )

    _write_csv(REPORTS_DIR / "instrument_coverage.csv", coverage_rows)
    _write_csv(REPORTS_DIR / "data_quality_report.csv", quality_results)
    _write_csv(REPORTS_DIR / "cost_verification_report.csv", cost_ver_rows)
    _write_csv(REPORTS_DIR / "tick_coverage_report.csv", tick_cov_rows)

    md_lines = [
        "# Final Market Data Factory Audit Report",
        "",
        f"- **Generated (UTC):** {now_utc}",
        f"- **Source:** `{RAW_SOURCE_ID}` (`{reg.get('server')}`, `{reg.get('account_trade_mode')}`)",
        "- **Scope:** Data Discovery -> Extraction -> Cleaning -> Validation -> Storage -> Audit Gate",
        "- **Trading / Models:** None executed (strictly read-only data factory).",
        "",
        "## 1. Instrument Coverage & Backtest Readiness Gate",
        "",
        "| Instrument | MT5 Symbol | M1 Range (UTC) | M1 Clean Bars | Clean Ticks | Median Spread (pts) | Missing % | Quality | Commission | Readiness Gate |",
        "|---|---|---|---:|---:|---:|---:|---|---|---|",
    ]

    for row in coverage_rows:
        cr = cost_map.get(row["canonical_instrument"], {})
        sp_med = cr.get("spread_median_pts")
        sp_str = f"{sp_med}" if sp_med is not None else "N/A"
        m1_rng = f"{row['m1_start_utc'][:10]} -> {row['m1_end_utc'][:10]}" if row["m1_start_utc"] else "NONE"
        md_lines.append(
            f"| `{row['canonical_instrument']}` | `{row['mt5_symbol']}` | `{m1_rng}` | "
            f"{row['m1_clean_bars']:,} | {row['clean_ticks']:,} | {sp_str} | "
            f"{row['missing_data_pct']}% | `{row['m1_quality_status']}` | "
            f"`{row['commission_verification']}` | `{row['backtest_readiness']}` |"
        )

    md_lines.extend(
        [
            "",
            "## 2. Audit Gate Policy Notes",
            "",
            "- **Raw Immutability:** All raw Parquet chunks in `data/raw/exness_mt5_demo/` are untouched and SHA-256 hashed in `data/metadata/data_manifest.json`.",
            "- **Quarantine:** Invalid/duplicate/incomplete rows are isolated in `data/interim/quarantine/`.",
            "- **Commission Gate:** Because MetaTrader 5 `symbol_info()` does not expose Exness Raw Spread per-lot commission programmatically, commission fields are stored as `NULL` with `MANUAL_VERIFICATION_REQUIRED`. Per Section 13, instruments are held at `PENDING_COMMISSION_VERIFICATION` until commissions are manually verified against Exness official contract specifications.",
            "- **Tick Coverage:** Periods without tick history are explicitly classified as `BAR_ONLY`; no synthetic ticks were generated.",
            "",
        ]
    )

    report_path = REPORTS_DIR / "final_data_report.md"
    report_path.write_text("\n".join(md_lines), encoding="utf-8")
    return report_path
