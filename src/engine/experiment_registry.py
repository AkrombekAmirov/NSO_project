"""Deterministic Experiment Registry & Checkpoint Logger (JSONL + EXPERIMENT_LOG.md)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

from .metrics_engine import UnifiedMetrics23

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_DIR = PROJECT_ROOT / "data" / "metadata" / "experiments"
EXPERIMENT_LOG_MD = PROJECT_ROOT / "EXPERIMENT_LOG.md"


@dataclass(frozen=True)
class ExperimentRecord:
    experiment_id: str
    recorded_at_utc: str
    model_id: str
    model_role: str
    canonical_instrument: str
    mt5_symbol: str
    timeframe: str
    sample_regime: str
    cost_mode: str
    slippage_ticks: int
    params: dict[str, Any]
    dataset_sha256: str
    data_manifest_sha256: str
    anti_leakage_passed: bool
    metrics: dict[str, float | int]


class ExperimentRegistry:
    """Manages reproducible experiment checkpoints linked to data_manifest.json SHA-256 hashes."""

    def __init__(
        self,
        registry_jsonl: Path | None = None,
        markdown_log_path: Path | None = None,
    ) -> None:
        self.registry_jsonl = registry_jsonl or (EXPERIMENTS_DIR / "experiment_registry.jsonl")
        self.markdown_log_path = markdown_log_path or EXPERIMENT_LOG_MD
        self.registry_jsonl.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_experiment_id(
        model_id: str,
        canonical_instrument: str,
        timeframe: str,
        cost_mode: str,
        slippage_ticks: int,
        params: dict[str, Any],
        dataset_sha256: str,
    ) -> str:
        payload = json.dumps(
            {
                "model_id": model_id,
                "canonical_instrument": canonical_instrument,
                "timeframe": timeframe,
                "cost_mode": cost_mode,
                "slippage_ticks": int(slippage_ticks),
                "params": params,
                "dataset_sha256": dataset_sha256,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def has_checkpoint(self, experiment_id: str) -> bool:
        if not self.registry_jsonl.exists():
            return False
        with self.registry_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if row.get("experiment_id") == experiment_id:
                    return True
        return False

    def register(
        self,
        model_id: str,
        model_role: str,
        canonical_instrument: str,
        mt5_symbol: str,
        timeframe: str,
        sample_regime: str,
        cost_mode: str,
        slippage_ticks: int,
        params: dict[str, Any],
        dataset_sha256: str,
        data_manifest_sha256: str,
        anti_leakage_passed: bool,
        metrics: UnifiedMetrics23,
    ) -> ExperimentRecord:
        if not anti_leakage_passed:
            raise RuntimeError(
                "BLOCKED: Cannot register an experiment that has not passed AntiLeakageGate!"
            )

        exp_id = self.compute_experiment_id(
            model_id=model_id,
            canonical_instrument=canonical_instrument,
            timeframe=timeframe,
            cost_mode=cost_mode,
            slippage_ticks=slippage_ticks,
            params=params,
            dataset_sha256=dataset_sha256,
        )
        now_utc = dt.datetime.now(dt.timezone.utc).isoformat()
        rec = ExperimentRecord(
            experiment_id=exp_id,
            recorded_at_utc=now_utc,
            model_id=model_id,
            model_role=model_role,
            canonical_instrument=canonical_instrument,
            mt5_symbol=mt5_symbol,
            timeframe=timeframe,
            sample_regime=sample_regime,
            cost_mode=cost_mode,
            slippage_ticks=int(slippage_ticks),
            params=dict(params),
            dataset_sha256=dataset_sha256,
            data_manifest_sha256=data_manifest_sha256,
            anti_leakage_passed=True,
            metrics=metrics.to_dict(),
        )

        with self.registry_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(rec), sort_keys=True) + "\n")

        self._append_markdown_row(rec)
        return rec

    def _append_markdown_row(self, rec: ExperimentRecord) -> None:
        m = rec.metrics
        row = (
            f"| `{rec.experiment_id}` | `{rec.recorded_at_utc[:19]}` | `{rec.model_id}` | "
            f"`{rec.mt5_symbol}` (`{rec.sample_regime}`) | `{rec.timeframe}` | "
            f"`{rec.cost_mode}` ({rec.slippage_ticks}t) | "
            f"${m['net_profit_usd']:.2f} | {m['sharpe_ratio']:.2f} | {m['oos_sharpe_ratio']:.2f} | "
            f"{m['max_drawdown_pct']:.2f}% | {m['profit_factor']:.2f} | {m['trade_count']} | "
            f"{m['fold_stability']:.2f} | `{rec.dataset_sha256[:12]}` |\n"
        )
        if not self.markdown_log_path.exists():
            header = (
                "# Institutional Quant Alpha Experiment Log\n\n"
                "| Exp ID | UTC Timestamp | Model | Symbol (Regime) | TF | Cost Mode (Slip) | "
                "Net PnL ($) | Sharpe | OOS Sharpe | Max DD | PF | Trades | WFA Stab | Data SHA256 |\n"
                "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|\n"
            )
            self.markdown_log_path.write_text(header + row, encoding="utf-8")
        else:
            with self.markdown_log_path.open("a", encoding="utf-8") as f:
                f.write(row)
