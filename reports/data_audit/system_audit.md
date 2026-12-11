# System & Infrastructure Audit Report

- **Audit Timestamp (UTC):** 2026-12-09 05:38:04 UTC
- **Workspace Path:** `D:\ASOSIYMALUMOTLAR\PyCharmProject\NSO_project`

## 1. Operating System & Python Environment

| Parameter | Value |
|---|---|
| Windows Version | `Windows-10-10.0.26300-SP0` |
| Python Version | `3.10.0` |
| Python Bitness | `64-bit` |
| MT5 Python Package Version | `5.0.6231` |

## 2. MetaTrader 5 Terminal & Account Safety Status

> Account number and credentials are intentionally omitted per security policy.

| Parameter | Value |
|---|---|
| Terminal Name | `MetaTrader 5` |
| Terminal Build | `6230` |
| Connection Status | `CONNECTED` |
| Connected Server | `Exness-MT5Trial15` |
| Account Currency | `USD` |
| Account Trade Mode | `DEMO` (VERIFIED DEMO) |
| Execution Mode | `READ-ONLY` (No trading functions) |

## 3. Compute, Memory & Storage Resources

| Resource | Value |
|---|---|
| CPU Cores (Physical / Logical) | `8 / 16` |
| Total RAM | `15.71 GB` |
| Available RAM | `3.96 GB` |
| NVIDIA GPU Available | `Yes` |
| GPU Model | `NVIDIA GeForce RTX 3050 Ti Laptop GPU` |
| GPU VRAM | `4096 MiB` |
| NVIDIA Driver | `511.65` |
| Max Supported CUDA (Driver) | `11.6` |
| Local CUDA Toolkit (`nvcc`) | `Not Installed` |
| Disk Free Space (`D:`) | `34.58 GB` / `276.75 GB` |

## 4. Resource Utilization Policy

- **Data Ingestion & Storage:** CPU-based chunked extraction with PyArrow Parquet compression (Snappy/Zstd) to keep RAM usage bounded.
- **GPU Acceleration:** Reserved for future matrix-heavy analytics, parallel feature transforms, and model training (RTX 3050 Ti, 4 GiB VRAM). Data ingestion is intentionally kept on CPU.
