"""Hardware Policy & Resource Guardrails (CPU + Numba primary, 3.0 GB VRAM GPU cap + CPU fallback)."""

from __future__ import annotations

from dataclasses import dataclass
import subprocess
from typing import Any

import numpy as np

try:
    from numba import njit

    NUMBA_AVAILABLE = True
except Exception:  # pragma: no cover
    NUMBA_AVAILABLE = False

    def njit(*args: Any, **kwargs: Any):  # type: ignore[misc]
        def decorator(fn: Any) -> Any:
            return fn

        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return decorator


# Strict 3.0 GiB VRAM cap for NVIDIA GeForce RTX 3050 Ti Laptop GPU (4096 MiB physical)
MAX_VRAM_GB: float = 3.0
MAX_VRAM_BYTES: int = int(MAX_VRAM_GB * (1024**3))
MAX_SUPPORTED_CUDA: str = "11.6"


@dataclass(frozen=True)
class HardwareStatus:
    numba_available: bool
    gpu_detected: bool
    gpu_name: str
    total_vram_mib: int
    vram_cap_bytes: int
    cuda_runtime_available: bool
    active_backend: str


def detect_hardware_status() -> HardwareStatus:
    """Detect Numba JIT and optional CUDA runtime while enforcing the 3.0 GB VRAM limit."""
    gpu_detected = False
    gpu_name = "None"
    total_vram_mib = 0

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 2:
                gpu_detected = True
                gpu_name = parts[0]
                total_vram_mib = int(float(parts[1]))
    except Exception:
        pass

    cuda_runtime = False
    try:
        import cupy as cp  # type: ignore[import-not-found]

        if cp.cuda.is_available():
            mempool = cp.get_default_memory_pool()
            mempool.set_limit(size=MAX_VRAM_BYTES)
            cuda_runtime = True
    except Exception:
        cuda_runtime = False

    backend = "CPU_NUMBA_JIT" if NUMBA_AVAILABLE else "CPU_NUMPY"
    return HardwareStatus(
        numba_available=NUMBA_AVAILABLE,
        gpu_detected=gpu_detected,
        gpu_name=gpu_name,
        total_vram_mib=total_vram_mib,
        vram_cap_bytes=MAX_VRAM_BYTES,
        cuda_runtime_available=cuda_runtime,
        active_backend=backend,
    )


def can_allocate_on_gpu(nbytes: int) -> bool:
    """Check if a tensor/matrix byte footprint fits strictly within the 3.0 GB VRAM ceiling."""
    if nbytes <= 0 or nbytes > MAX_VRAM_BYTES:
        return False
    try:
        import cupy as cp  # type: ignore[import-not-found]

        if not cp.cuda.is_available():
            return False
        free_bytes, _ = cp.cuda.runtime.memGetInfo()
        effective_budget = min(free_bytes, MAX_VRAM_BYTES)
        return nbytes <= int(effective_budget * 0.85)
    except Exception:
        return False


def to_compute_array(arr: np.ndarray, prefer_gpu: bool = False) -> tuple[Any, str]:
    """Transfer array to GPU only if prefer_gpu=True, CUDA runtime exists, and size <= 3.0 GB; else CPU fallback."""
    arr_c = np.ascontiguousarray(arr)
    if prefer_gpu and can_allocate_on_gpu(arr_c.nbytes):
        try:
            import cupy as cp  # type: ignore[import-not-found]

            mempool = cp.get_default_memory_pool()
            mempool.set_limit(size=MAX_VRAM_BYTES)
            return cp.asarray(arr_c), "CUDA_GPU"
        except Exception:
            return arr_c, "CPU_FALLBACK"
    return arr_c, "CPU_PRIMARY"
