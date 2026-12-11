"""One-command Typer CLI for `btc_alpha_factory` (Phase 1: Order Flow Data Factory)."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import sys
from typing import List, Optional

import typer
from rich.console import Console
from rich.table import Table

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import DEFAULT_CONFIG, FactoryConfig
from src.downloader import Granularity, download_aggtrades
from src.features import build_feature_parquet
from src.processor import build_consolidated_timeframe_parquet, process_aggtrades_zip_to_1m_parquet
from src.state_manager import ProjectStateManager
from src.validation.artifact_exporter import DEFAULT_LEADERBOARD_PATH, validate_artifact_contract
from src.validation.research_runner import run_purged_wfa_research

app = typer.Typer(
    name="btc-alpha-factory",
    help="Institutional BTCUSDT Perpetual Order Flow Data Factory (Polars Streaming + ZSTD Parquet + CUDA)",
    add_completion=False,
)
console = Console()


def _parse_date(s: str) -> dt.date:
    return dt.date.fromisoformat(s.strip())


def _parse_timeframes(tf_str: str) -> List[str]:
    tfs = [t.strip() for t in tf_str.split(",") if t.strip()]
    for tf in tfs:
        if tf not in DEFAULT_CONFIG.supported_timeframes:
            raise typer.BadParameter(f"Unsupported timeframe '{tf}'. Allowed: {DEFAULT_CONFIG.supported_timeframes}")
    return tfs


def _update_manifest(cfg: FactoryConfig, symbol: str, timeframes: List[str], results_count: int) -> None:
    payload = {
        "symbol": symbol,
        "market_type": cfg.market_type,
        "whale_threshold_usd": cfg.whale_threshold_usd,
        "timeframes": timeframes,
        "processed_archives": results_count,
        "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    cfg.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


@app.command()
def download(
    start: str = typer.Option(..., "--start", help="Start date YYYY-MM-DD (UTC)"),
    end: str = typer.Option(..., "--end", help="End date YYYY-MM-DD (UTC)"),
    symbol: str = typer.Option(DEFAULT_CONFIG.symbol, "--symbol", help="Binance UM symbol"),
    granularity: str = typer.Option("auto", "--granularity", help="auto | daily | monthly"),
    force: bool = typer.Option(False, "--force", help="Re-download existing ZIPs"),
) -> None:
    """Download raw `aggTrades` ZIP archives from `data.binance.vision`."""
    DEFAULT_CONFIG.ensure_dirs()
    s_dt = _parse_date(start)
    e_dt = _parse_date(end)
    results = download_aggtrades(
        s_dt,
        e_dt,
        cfg=DEFAULT_CONFIG,
        granularity=granularity,  # type: ignore[arg-type]
        symbol=symbol,
        force=force,
    )
    counts = {st: sum(1 for r in results if r.status == st) for st in ("downloaded", "skipped_exists", "not_found", "failed")}
    console.print(f"[bold green]Download complete:[/bold green] {counts}")


@app.command()
def process(
    symbol: str = typer.Option(DEFAULT_CONFIG.symbol, "--symbol", help="Binance UM symbol"),
    timeframes: str = typer.Option("1m,5m,15m,1h", "--timeframes", help="Comma-separated timeframes"),
    delete_raw: bool = typer.Option(False, "--delete-raw", help="Delete raw ZIP archives after Parquet conversion"),
    force: bool = typer.Option(False, "--force", help="Re-process existing 1m period Parquets"),
) -> None:
    """Stream raw `aggTrades` ZIPs into 1m Order Flow Parquets and resample timeframes."""
    DEFAULT_CONFIG.ensure_dirs()
    tf_list = _parse_timeframes(timeframes)
    raw_zips = sorted((DEFAULT_CONFIG.raw_dir / symbol).glob(f"{symbol}-aggTrades-*.zip"))
    if not raw_zips:
        console.print(f"[yellow]No raw ZIPs found in {DEFAULT_CONFIG.raw_dir / symbol} (using existing 1m shards).[/yellow]")
    for zp in raw_zips:
        res = process_aggtrades_zip_to_1m_parquet(
            zp, cfg=DEFAULT_CONFIG, symbol=symbol, delete_raw=delete_raw, force=force
        )
        console.print(f"  [cyan]{res.period_key}[/cyan] -> {res.bar_count:,} 1m bars (raw_deleted={res.raw_deleted})")

    for tf in tf_list:
        out_p = build_consolidated_timeframe_parquet(tf, cfg=DEFAULT_CONFIG, symbol=symbol)
        console.print(f"  [green]Consolidated {tf}:[/green] {out_p}")
    _update_manifest(DEFAULT_CONFIG, symbol, tf_list, len(raw_zips))


@app.command()
def features(
    symbol: str = typer.Option(DEFAULT_CONFIG.symbol, "--symbol", help="Binance UM symbol"),
    timeframes: str = typer.Option("1m,5m,15m,1h", "--timeframes", help="Comma-separated timeframes"),
) -> None:
    """Compute vectorized Order Flow & Microstructure features from consolidated bars."""
    tf_list = _parse_timeframes(timeframes)
    for tf in tf_list:
        out_p = build_feature_parquet(tf, cfg=DEFAULT_CONFIG, symbol=symbol)
        console.print(f"  [green]Features {tf}:[/green] {out_p}")


@app.command()
def build(
    start: str = typer.Option(..., "--start", help="Start date YYYY-MM-DD (UTC)"),
    end: str = typer.Option(..., "--end", help="End date YYYY-MM-DD (UTC)"),
    symbol: str = typer.Option(DEFAULT_CONFIG.symbol, "--symbol", help="Binance UM symbol"),
    timeframes: str = typer.Option("1m,5m,15m,1h", "--timeframes", help="Comma-separated timeframes"),
    granularity: str = typer.Option("auto", "--granularity", help="auto | daily | monthly"),
    delete_raw: bool = typer.Option(False, "--delete-raw", help="Delete raw ZIP archives after conversion"),
    force: bool = typer.Option(False, "--force", help="Force re-download & re-process"),
) -> None:
    """End-to-end pipeline: Download -> Polars Streaming Bars -> Resample -> Order Flow Features."""
    DEFAULT_CONFIG.ensure_dirs()
    s_dt = _parse_date(start)
    e_dt = _parse_date(end)
    tf_list = _parse_timeframes(timeframes)

    console.rule(f"[bold cyan]BTC Alpha Factory — {symbol} ({start} -> {end})[/bold cyan]")
    dl_results = download_aggtrades(
        s_dt, e_dt, cfg=DEFAULT_CONFIG, granularity=granularity, symbol=symbol, force=force  # type: ignore[arg-type]
    )

    processed_n = 0
    for r in dl_results:
        if r.status in ("downloaded", "skipped_exists") and r.target.local_zip_path.exists():
            res = process_aggtrades_zip_to_1m_parquet(
                r.target.local_zip_path,
                cfg=DEFAULT_CONFIG,
                symbol=symbol,
                delete_raw=delete_raw,
                force=force,
            )
            processed_n += 1
            console.print(
                f"  [cyan]Processed {res.period_key}:[/cyan] {res.bar_count:,} bars -> {res.parquet_path.name}"
            )

    table = Table(title=f"{symbol} Order Flow Dataset Built")
    table.add_column("Timeframe", style="cyan")
    table.add_column("Bars Path", style="green")
    table.add_column("Features Path", style="magenta")

    for tf in tf_list:
        b_path = build_consolidated_timeframe_parquet(tf, cfg=DEFAULT_CONFIG, symbol=symbol)
        f_path = build_feature_parquet(tf, cfg=DEFAULT_CONFIG, symbol=symbol)
        table.add_row(tf, str(b_path.relative_to(ROOT_DIR)), str(f_path.relative_to(ROOT_DIR)))

    console.print(table)
    _update_manifest(DEFAULT_CONFIG, symbol, tf_list, processed_n)


@app.command("resume-audit")
def resume_audit() -> None:
    """Execute mandatory `RESUME BTC ALPHA FACTORY` forensic repository vs checkpoint audit."""
    mgr = ProjectStateManager(ROOT_DIR)
    rep = mgr.audit_repository_for_resume()
    tbl = Table(title="BTC Alpha Factory — Forensic Resume Audit")
    tbl.add_column("Check", style="cyan")
    tbl.add_column("Result", style="green" if rep.is_consistent else "yellow")

    tbl.add_row("Repository Consistent", str(rep.is_consistent))
    tbl.add_row("Recorded Status", rep.recovered_status)
    tbl.add_row("Last Verified Checkpoint", str(rep.last_verified_checkpoint))
    tbl.add_row("Corrupted / Truncated Files", str(rep.corrupted_files))
    tbl.add_row("Missing Checkpointed Files", str(rep.missing_checkpointed_files))
    tbl.add_row("Uncheckpointed Modified Files", str(rep.uncheckpointed_modified_files))
    tbl.add_row("Verified Completed Models", str(rep.verified_completed_models))
    tbl.add_row("Unverified Model Claims", str(rep.unverified_model_claims))
    tbl.add_row("CUDA Device", f"{rep.cuda_device_name} (available={rep.cuda_available})")
    tbl.add_row("Exact Next Action", rep.exact_next_action)
    console.print(tbl)
    console.print(f"RESUME_POINT: [{rep.exact_next_action}]")
    if not rep.is_consistent:
        raise typer.Exit(code=1)


@app.command("research-run")
def research_run(
    timeframe: str = typer.Option("15m", "--timeframe", help="Comma-separated timeframes (e.g. 15m,1h,4h)"),
    device: str = typer.Option("auto", "--device", help="auto | cuda:0 | cpu"),
    export_artifacts: bool = typer.Option(False, "--export-artifacts", help="Atomically publish leaderboard.json"),
    merge_leaderboard: bool = typer.Option(False, "--merge-leaderboard", help="Merge promoted sleeves into existing leaderboard.json"),
) -> None:
    """Run real CUDA Purged Walk-Forward alpha discovery with all 8 OOS statistical gates."""
    tf_list = _parse_timeframes(timeframe)
    for idx, tf in enumerate(tf_list):
        console.rule(f"[bold cyan]BTC Alpha Factory — Phase 2.5 GPU Research Run ({tf} | {device})[/bold cyan]")
        summary = run_purged_wfa_research(
            timeframe=tf,
            device=device,
            export_artifacts=export_artifacts,
            merge_leaderboard=(merge_leaderboard or idx > 0),
        )
        tbl = Table(title=f"OOS Audit Summary — BTCUSDT {tf} (N_trials={summary['n_trials_effective']})")
        tbl.add_column("Candidate", style="cyan")
        tbl.add_column("Trades", justify="right")
        tbl.add_column("Sharpe", justify="right")
        tbl.add_column("PF 1x", justify="right")
        tbl.add_column("PF 2x", justify="right")
        tbl.add_column("MaxDD%", justify="right")
        tbl.add_column("DSR", justify="right")
        tbl.add_column("PBO", justify="right")
        tbl.add_column("WRC p", justify="right")
        tbl.add_column("Verdict", style="bold")

        for c in summary["candidates"]:
            v_str = "[green]PROMOTED[/green]" if c["verdict"] == "PROMOTED" else "[red]REJECTED[/red]"
            tbl.add_row(
                c["candidate_id"],
                str(c["oos_trades"]),
                f"{c['oos_sharpe']:.3f}",
                f"{c['oos_pf_base_cost']:.3f}",
                f"{c['oos_pf_2x_stress']:.3f}",
                f"{c['oos_max_dd_pct']:.2f}%",
                f"{c['dsr_prob']:.3f}",
                f"{c['pbo_cscv']:.3f}",
                f"{c['wrc_pvalue']:.3f}",
                v_str,
            )
        console.print(tbl)
        console.print(
            f"[bold]Device:[/bold] {summary['device']} | [bold]Elapsed:[/bold] {summary['elapsed_sec']}s | "
            f"[bold]Peak VRAM:[/bold] {summary['peak_vram_mb']} MB | "
            f"[bold]Promoted ({tf}):[/bold] {summary['promoted_count_this_tf']} | "
            f"[bold]Total Leaderboard:[/bold] {summary['total_promoted_in_leaderboard']}"
        )


@app.command("validate-contract")
def validate_contract(
    leaderboard: Optional[Path] = typer.Option(None, "--leaderboard", help="Path to leaderboard.json"),
) -> None:
    """Validate `leaderboard.json` schema v2.0.0 and SHA-256 digests of every promoted artifact."""
    lb_path = leaderboard or DEFAULT_LEADERBOARD_PATH
    ok, msg, n_sleeves = validate_artifact_contract(lb_path)
    if ok:
        console.print(f"[bold green]PASS:[/bold green] {msg}")
    else:
        console.print(f"[bold red]FAIL:[/bold red] {msg}")
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
