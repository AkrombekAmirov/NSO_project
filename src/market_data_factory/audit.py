"""Phase 3: Infrastructure & System Audit."""

from __future__ import annotations

import datetime as dt
import platform
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Any

import psutil

from .config import PROJECT_ROOT, REPORTS_DIR, ensure_directories
from .mt5_client import connect_mt5_readonly, disconnect_mt5


def _detect_gpu() -> dict[str, Any]:
    """Detect NVIDIA GPU, VRAM, driver, and CUDA availability without installing GPU libs."""
    info: dict[str, Any] = {
        "nvidia_gpu_available": False,
        "gpu_name": "None",
        "vram_mib": 0,
        "driver_version": "N/A",
        "cuda_version": "N/A",
        "cuda_toolkit_installed": False,
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        ).strip()
        if out:
            first_line = out.splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if len(parts) >= 3:
                info["nvidia_gpu_available"] = True
                info["gpu_name"] = parts[0]
                info["vram_mib"] = int(float(parts[1]))
                info["driver_version"] = parts[2]
    except Exception:
        pass

    try:
        smi_full = subprocess.check_output(
            ["nvidia-smi"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
        for token in smi_full.split():
            if token.startswith("CUDA"):
                pass
        import re

        m = re.search(r"CUDA Version:\s*([0-9.]+)", smi_full)
        if m:
            info["cuda_version"] = m.group(1)
    except Exception:
        pass

    try:
        nvcc_out = subprocess.check_output(
            ["nvcc", "--version"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
        if "release" in nvcc_out.lower():
            info["cuda_toolkit_installed"] = True
    except Exception:
        pass

    return info


def run_system_audit() -> Path:
    """Execute Phase 3 system & MT5 infrastructure audit and write report."""
    ensure_directories()
    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    ctx = connect_mt5_readonly()
    try:
        pass
    finally:
        disconnect_mt5()

    gpu = _detect_gpu()
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(PROJECT_ROOT)

    py_bits = struct.calcsize("P") * 8
    cpu_phys = psutil.cpu_count(logical=False) or 0
    cpu_log = psutil.cpu_count(logical=True) or 0

    lines = [
        "# System & Infrastructure Audit Report",
        "",
        f"- **Audit Timestamp (UTC):** {now_utc}",
        f"- **Workspace Path:** `{PROJECT_ROOT}`",
        "",
        "## 1. Operating System & Python Environment",
        "",
        "| Parameter | Value |",
        "|---|---|",
        f"| Windows Version | `{platform.platform()}` |",
        f"| Python Version | `{platform.python_version()}` |",
        f"| Python Bitness | `{py_bits}-bit` |",
        f"| MT5 Python Package Version | `{ctx.mt5_package_version}` |",
        "",
        "## 2. MetaTrader 5 Terminal & Account Safety Status",
        "",
        "> Account number and credentials are intentionally omitted per security policy.",
        "",
        "| Parameter | Value |",
        "|---|---|",
        f"| Terminal Name | `{ctx.terminal_name}` |",
        f"| Terminal Build | `{ctx.terminal_build}` |",
        f"| Connection Status | `{'CONNECTED' if ctx.terminal_connected else 'DISCONNECTED'}` |",
        f"| Connected Server | `{ctx.server}` |",
        f"| Account Currency | `{ctx.currency}` |",
        f"| Account Trade Mode | `{ctx.trade_mode_str}` (VERIFIED DEMO) |",
        "| Execution Mode | `READ-ONLY` (No trading functions) |",
        "",
        "## 3. Compute, Memory & Storage Resources",
        "",
        "| Resource | Value |",
        "|---|---|",
        f"| CPU Cores (Physical / Logical) | `{cpu_phys} / {cpu_log}` |",
        f"| Total RAM | `{vm.total / (1024**3):.2f} GB` |",
        f"| Available RAM | `{vm.available / (1024**3):.2f} GB` |",
        f"| NVIDIA GPU Available | `{'Yes' if gpu['nvidia_gpu_available'] else 'No'}` |",
        f"| GPU Model | `{gpu['gpu_name']}` |",
        f"| GPU VRAM | `{gpu['vram_mib']} MiB` |",
        f"| NVIDIA Driver | `{gpu['driver_version']}` |",
        f"| Max Supported CUDA (Driver) | `{gpu['cuda_version']}` |",
        f"| Local CUDA Toolkit (`nvcc`) | `{'Installed' if gpu['cuda_toolkit_installed'] else 'Not Installed'}` |",
        f"| Disk Free Space (`{PROJECT_ROOT.drive or '/'}`) | `{disk.free / (1024**3):.2f} GB` / `{disk.total / (1024**3):.2f} GB` |",
        "",
        "## 4. Resource Utilization Policy",
        "",
        "- **Data Ingestion & Storage:** CPU-based chunked extraction with PyArrow Parquet compression (Snappy/Zstd) to keep RAM usage bounded.",
        "- **GPU Acceleration:** Reserved for future matrix-heavy analytics, parallel feature transforms, and model training (RTX 3050 Ti, 4 GiB VRAM). Data ingestion is intentionally kept on CPU.",
        "",
    ]

    report_path = REPORTS_DIR / "system_audit.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
