"""Unified 23-Metric Institutional Performance Engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np
import pandas as pd

from .execution_engine import ExecutionResult, TradeRecord
from .portfolio_engine import PortfolioEngine

BARS_PER_YEAR_MAP = {
    "M1": 252.0 * 1440.0,
    "M5": 252.0 * 288.0,
    "M15": 252.0 * 96.0,
    "M30": 252.0 * 48.0,
    "H1": 252.0 * 24.0,
    "H4": 252.0 * 6.0,
    "D1": 252.0,
}

CANONICAL_23_METRIC_NAMES = (
    "gross_profit_usd",
    "net_profit_usd",
    "cagr_pct",
    "sharpe_ratio",
    "sortino_ratio",
    "profit_factor",
    "max_drawdown_pct",
    "calmar_ratio",
    "win_rate_pct",
    "expectancy_usd",
    "trade_count",
    "avg_trade_usd",
    "avg_duration_minutes",
    "turnover_lots",
    "exposure_pct",
    "commission_cost_usd",
    "spread_cost_usd",
    "slippage_cost_usd",
    "swap_cost_usd",
    "oos_sharpe_ratio",
    "oos_max_drawdown_pct",
    "oos_profit_factor",
    "fold_stability",
)


@dataclass(frozen=True)
class UnifiedMetrics23:
    """Exact 23 institutional metrics required across all 20 models."""

    gross_profit_usd: float
    net_profit_usd: float
    cagr_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    profit_factor: float
    max_drawdown_pct: float
    calmar_ratio: float
    win_rate_pct: float
    expectancy_usd: float
    trade_count: int
    avg_trade_usd: float
    avg_duration_minutes: float
    turnover_lots: float
    exposure_pct: float
    commission_cost_usd: float
    spread_cost_usd: float
    slippage_cost_usd: float
    swap_cost_usd: float
    oos_sharpe_ratio: float
    oos_max_drawdown_pct: float
    oos_profit_factor: float
    fold_stability: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def compute_max_drawdown_pct(equity_curve: np.ndarray) -> float:
    if len(equity_curve) == 0:
        return 0.0
    eq = np.asarray(equity_curve, dtype=np.float64)
    peaks = np.maximum.accumulate(eq)
    valid = peaks > 0.0
    if not np.any(valid):
        return 100.0
    dd = np.zeros_like(eq)
    dd[valid] = (peaks[valid] - eq[valid]) / peaks[valid]
    return float(np.max(dd) * 100.0)


def compute_sharpe_and_sortino(equity_curve: np.ndarray, bars_per_year: float) -> tuple[float, float]:
    if len(equity_curve) < 3:
        return 0.0, 0.0
    eq = np.asarray(equity_curve, dtype=np.float64)
    prev = np.maximum(eq[:-1], 1e-9)
    rets = np.diff(eq) / prev
    mean_r = float(np.mean(rets))
    std_r = float(np.std(rets, ddof=1))
    ann_factor = float(np.sqrt(bars_per_year))

    sharpe = (mean_r / std_r * ann_factor) if std_r > 1e-12 else 0.0

    downside = np.minimum(rets, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside**2)))
    sortino = (mean_r / downside_dev * ann_factor) if downside_dev > 1e-12 else 0.0
    return float(sharpe), float(sortino)


def compute_profit_factor(trades: list[TradeRecord]) -> float:
    pos_pnl = sum(t.net_pnl_usd for t in trades if t.net_pnl_usd > 0.0)
    neg_loss = abs(sum(t.net_pnl_usd for t in trades if t.net_pnl_usd < 0.0))
    if neg_loss < 1e-12:
        return 99.0 if pos_pnl > 0.0 else 0.0
    return float(min(pos_pnl / neg_loss, 99.0))


class MetricsEngine:
    """Computes the canonical 23 performance, cost-attribution, OOS, and WFA stability metrics."""

    @staticmethod
    def compute(
        full_result: ExecutionResult,
        bars_time_utc: pd.Series,
        timeframe: str = "H1",
        oos_result: ExecutionResult | None = None,
        wfa_fold_results: list[ExecutionResult] | None = None,
    ) -> UnifiedMetrics23:
        bars_per_year = BARS_PER_YEAR_MAP.get(timeframe, 252.0 * 24.0)
        port = PortfolioEngine.summarize_execution(full_result)
        trades = full_result.trades
        n_trades = len(trades)

        # Time span in years for CAGR
        if len(bars_time_utc) >= 2:
            t0 = pd.Timestamp(bars_time_utc.iloc[0])
            t1 = pd.Timestamp(bars_time_utc.iloc[-1])
            years = max((t1 - t0).total_seconds() / (365.25 * 86400.0), 1.0 / 365.25)
        else:
            years = 1.0

        init_cap = max(full_result.initial_capital_usd, 1e-9)
        final_eq = max(full_result.final_equity_usd, 0.0)
        if final_eq <= 0.0:
            cagr_pct = -100.0
        else:
            cagr_pct = float(((final_eq / init_cap) ** (1.0 / years) - 1.0) * 100.0)

        sharpe, sortino = compute_sharpe_and_sortino(full_result.equity_curve, bars_per_year)
        pf = compute_profit_factor(trades)
        max_dd_pct = compute_max_drawdown_pct(full_result.equity_curve)
        calmar = float(cagr_pct / max_dd_pct) if max_dd_pct > 1e-9 else 0.0

        if n_trades > 0:
            wins = [t.net_pnl_usd for t in trades if t.net_pnl_usd > 0.0]
            losses = [abs(t.net_pnl_usd) for t in trades if t.net_pnl_usd <= 0.0]
            win_rate = 100.0 * len(wins) / n_trades
            avg_win = float(np.mean(wins)) if wins else 0.0
            avg_loss = float(np.mean(losses)) if losses else 0.0
            p_win = len(wins) / n_trades
            expectancy = float(p_win * avg_win - (1.0 - p_win) * avg_loss)
            avg_trade = float(port.net_profit_usd / n_trades)
            durations_min = [
                max((t.exit_time_utc - t.entry_time_utc).total_seconds() / 60.0, 0.0)
                for t in trades
            ]
            avg_dur_min = float(np.mean(durations_min))
        else:
            win_rate = 0.0
            expectancy = 0.0
            avg_trade = 0.0
            avg_dur_min = 0.0

        # OOS specific metrics
        if oos_result is not None:
            oos_sharpe, _ = compute_sharpe_and_sortino(oos_result.equity_curve, bars_per_year)
            oos_dd = compute_max_drawdown_pct(oos_result.equity_curve)
            oos_pf = compute_profit_factor(oos_result.trades)
        else:
            oos_sharpe, oos_dd, oos_pf = 0.0, 0.0, 0.0

        # Fold stability: fraction of WFA OOS folds achieving positive net profit (in [0.0, 1.0])
        if wfa_fold_results and len(wfa_fold_results) > 0:
            profitable_folds = sum(
                1
                for fr in wfa_fold_results
                if (fr.final_equity_usd - fr.initial_capital_usd) > 0.0
            )
            fold_stability = float(profitable_folds / len(wfa_fold_results))
        else:
            fold_stability = 0.0

        return UnifiedMetrics23(
            gross_profit_usd=round(port.gross_profit_usd, 4),
            net_profit_usd=round(port.net_profit_usd, 4),
            cagr_pct=round(cagr_pct, 4),
            sharpe_ratio=round(sharpe, 4),
            sortino_ratio=round(sortino, 4),
            profit_factor=round(pf, 4),
            max_drawdown_pct=round(max_dd_pct, 4),
            calmar_ratio=round(calmar, 4),
            win_rate_pct=round(win_rate, 4),
            expectancy_usd=round(expectancy, 4),
            trade_count=int(n_trades),
            avg_trade_usd=round(avg_trade, 4),
            avg_duration_minutes=round(avg_dur_min, 4),
            turnover_lots=round(port.turnover_lots, 4),
            exposure_pct=round(port.exposure_pct, 4),
            commission_cost_usd=round(port.total_commission_cost_usd, 4),
            spread_cost_usd=round(port.total_spread_cost_usd, 4),
            slippage_cost_usd=round(port.total_slippage_cost_usd, 4),
            swap_cost_usd=round(port.total_swap_cost_usd, 4),
            oos_sharpe_ratio=round(oos_sharpe, 4),
            oos_max_drawdown_pct=round(oos_dd, 4),
            oos_profit_factor=round(oos_pf, 4),
            fold_stability=round(fold_stability, 4),
        )
