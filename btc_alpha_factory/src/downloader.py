"""Async streaming downloader for Binance UM Futures `aggTrades` from `data.binance.vision`."""

from __future__ import annotations

import asyncio
from calendar import monthrange
from dataclasses import dataclass
import datetime as dt
import hashlib
from pathlib import Path
from typing import Iterable, List, Literal, Optional

import httpx
from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

from config import DEFAULT_CONFIG, FactoryConfig

Granularity = Literal["auto", "daily", "monthly"]

console = Console()


@dataclass(frozen=True)
class DownloadTarget:
    """Represents a single monthly or daily aggTrades archive on data.binance.vision."""

    symbol: str
    period_key: str  # YYYY-MM or YYYY-MM-DD
    granularity: Literal["daily", "monthly"]
    url: str
    checksum_url: str
    local_zip_path: Path


@dataclass(frozen=True)
class DownloadResult:
    target: DownloadTarget
    status: Literal["downloaded", "skipped_exists", "not_found", "failed"]
    bytes_written: int = 0
    sha256: Optional[str] = None
    error: Optional[str] = None


def build_download_targets(
    start_date: dt.date,
    end_date: dt.date,
    cfg: FactoryConfig = DEFAULT_CONFIG,
    granularity: Granularity = "auto",
    symbol: Optional[str] = None,
) -> List[DownloadTarget]:
    """Generate ordered list of monthly/daily DownloadTarget objects covering [start_date, end_date].

    In `auto` mode, full calendar months strictly before the current month use `monthly` ZIPs
    (fewer HTTP requests), while partial boundary months and the active month use `daily` ZIPs.
    """
    sym = symbol or cfg.symbol
    if end_date < start_date:
        raise ValueError(f"end_date ({end_date}) must be >= start_date ({start_date})")

    today_utc = dt.datetime.now(dt.timezone.utc).date()
    targets: List[DownloadTarget] = []
    raw_sym_dir = cfg.raw_dir / sym
    raw_sym_dir.mkdir(parents=True, exist_ok=True)

    if granularity == "monthly":
        cur_y, cur_m = start_date.year, start_date.month
        while (cur_y, cur_m) <= (end_date.year, end_date.month):
            pkey = f"{cur_y:04d}-{cur_m:02d}"
            fname = f"{sym}-aggTrades-{pkey}.zip"
            url = f"{cfg.base_url}/monthly/aggTrades/{sym}/{fname}"
            targets.append(
                DownloadTarget(
                    symbol=sym,
                    period_key=pkey,
                    granularity="monthly",
                    url=url,
                    checksum_url=f"{url}.CHECKSUM",
                    local_zip_path=raw_sym_dir / fname,
                )
            )
            cur_m += 1
            if cur_m > 12:
                cur_m = 1
                cur_y += 1
        return targets

    if granularity == "daily":
        cur = start_date
        while cur <= end_date:
            pkey = cur.strftime("%Y-%m-%d")
            fname = f"{sym}-aggTrades-{pkey}.zip"
            url = f"{cfg.base_url}/daily/aggTrades/{sym}/{fname}"
            targets.append(
                DownloadTarget(
                    symbol=sym,
                    period_key=pkey,
                    granularity="daily",
                    url=url,
                    checksum_url=f"{url}.CHECKSUM",
                    local_zip_path=raw_sym_dir / fname,
                )
            )
            cur += dt.timedelta(days=1)
        return targets

    # Auto mode: use monthly where full month is in [start_date, end_date] AND month ended before today
    cur = start_date
    while cur <= end_date:
        _, last_dom = monthrange(cur.year, cur.month)
        month_start = dt.date(cur.year, cur.month, 1)
        month_end = dt.date(cur.year, cur.month, last_dom)

        is_full_past_month = (
            cur == month_start
            and month_end <= end_date
            and (cur.year, cur.month) < (today_utc.year, today_utc.month)
        )
        if is_full_past_month:
            pkey = f"{cur.year:04d}-{cur.month:02d}"
            fname = f"{sym}-aggTrades-{pkey}.zip"
            url = f"{cfg.base_url}/monthly/aggTrades/{sym}/{fname}"
            targets.append(
                DownloadTarget(
                    symbol=sym,
                    period_key=pkey,
                    granularity="monthly",
                    url=url,
                    checksum_url=f"{url}.CHECKSUM",
                    local_zip_path=raw_sym_dir / fname,
                )
            )
            cur = month_end + dt.timedelta(days=1)
        else:
            pkey = cur.strftime("%Y-%m-%d")
            fname = f"{sym}-aggTrades-{pkey}.zip"
            url = f"{cfg.base_url}/daily/aggTrades/{sym}/{fname}"
            targets.append(
                DownloadTarget(
                    symbol=sym,
                    period_key=pkey,
                    granularity="daily",
                    url=url,
                    checksum_url=f"{url}.CHECKSUM",
                    local_zip_path=raw_sym_dir / fname,
                )
            )
            cur += dt.timedelta(days=1)

    return targets


def _compute_file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


async def _fetch_expected_checksum(client: httpx.AsyncClient, checksum_url: str) -> Optional[str]:
    try:
        resp = await client.get(checksum_url, timeout=15.0)
        if resp.status_code == 200:
            parts = resp.text.strip().split()
            if parts:
                return parts[0].lower()
    except Exception:
        return None
    return None


async def _download_single_target(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    target: DownloadTarget,
    cfg: FactoryConfig,
    force: bool = False,
    progress: Optional[Progress] = None,
) -> DownloadResult:
    if target.local_zip_path.exists() and target.local_zip_path.stat().st_size > 0 and not force:
        return DownloadResult(target=target, status="skipped_exists", bytes_written=target.local_zip_path.stat().st_size)

    tmp_path = target.local_zip_path.with_suffix(".zip.part")
    async with sem:
        last_err: Optional[str] = None
        for attempt in range(1, cfg.max_retries + 1):
            try:
                async with client.stream("GET", target.url) as resp:
                    if resp.status_code == 404:
                        return DownloadResult(target=target, status="not_found")
                    resp.raise_for_status()

                    total_bytes = int(resp.headers.get("Content-Length", 0) or 0)
                    task_id = None
                    if progress is not None:
                        task_id = progress.add_task(
                            f"[cyan]{target.symbol} {target.period_key}",
                            total=total_bytes if total_bytes > 0 else None,
                        )

                    written = 0
                    hasher = hashlib.sha256()
                    with tmp_path.open("wb") as out_f:
                        async for chunk in resp.aiter_bytes(chunk_size=1024 * 512):
                            out_f.write(chunk)
                            hasher.update(chunk)
                            written += len(chunk)
                            if progress is not None and task_id is not None:
                                progress.update(task_id, advance=len(chunk))

                    if progress is not None and task_id is not None:
                        progress.remove_task(task_id)

                digest = hasher.hexdigest().lower()
                if cfg.verify_checksum:
                    expected = await _fetch_expected_checksum(client, target.checksum_url)
                    if expected is not None and expected != digest:
                        tmp_path.unlink(missing_ok=True)
                        raise ValueError(f"Checksum mismatch for {target.period_key}: {digest[:12]} != {expected[:12]}")

                tmp_path.replace(target.local_zip_path)
                return DownloadResult(target=target, status="downloaded", bytes_written=written, sha256=digest)

            except Exception as exc:
                last_err = str(exc)
                tmp_path.unlink(missing_ok=True)
                if attempt < cfg.max_retries:
                    await asyncio.sleep(min(2.0**attempt, 16.0))

        return DownloadResult(target=target, status="failed", error=last_err)


async def download_aggtrades_async(
    targets: Iterable[DownloadTarget],
    cfg: FactoryConfig = DEFAULT_CONFIG,
    force: bool = False,
    show_progress: bool = True,
) -> List[DownloadResult]:
    """Download all targets concurrently via streaming HTTPX client with retry & SHA-256 verification."""
    target_list = list(targets)
    if not target_list:
        return []

    sem = asyncio.Semaphore(cfg.max_concurrent_downloads)
    limits = httpx.Limits(max_connections=cfg.max_concurrent_downloads + 4, max_keepalive_connections=cfg.max_concurrent_downloads)
    timeout = httpx.Timeout(cfg.download_timeout_sec, connect=20.0)

    async with httpx.AsyncClient(limits=limits, timeout=timeout, follow_redirects=True) as client:
        if show_progress:
            with Progress(
                SpinnerColumn(),
                TextColumn("{task.description}"),
                BarColumn(),
                DownloadColumn(),
                TransferSpeedColumn(),
                TimeRemainingColumn(),
                console=console,
                transient=True,
            ) as progress:
                tasks = [
                    _download_single_target(client, sem, t, cfg=cfg, force=force, progress=progress)
                    for t in target_list
                ]
                return await asyncio.gather(*tasks)
        else:
            tasks = [
                _download_single_target(client, sem, t, cfg=cfg, force=force, progress=None)
                for t in target_list
            ]
            return await asyncio.gather(*tasks)


def download_aggtrades(
    start_date: dt.date,
    end_date: dt.date,
    cfg: FactoryConfig = DEFAULT_CONFIG,
    granularity: Granularity = "auto",
    symbol: Optional[str] = None,
    force: bool = False,
    show_progress: bool = True,
) -> List[DownloadResult]:
    """Synchronous wrapper for downloading Binance UM Futures `aggTrades` archives."""
    targets = build_download_targets(start_date, end_date, cfg=cfg, granularity=granularity, symbol=symbol)
    return asyncio.run(download_aggtrades_async(targets, cfg=cfg, force=force, show_progress=show_progress))
