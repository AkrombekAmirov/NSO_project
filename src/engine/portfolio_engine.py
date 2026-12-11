"""Portfolio Accounting & Multi-Run Attribution Aggregator."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from .execution_engine import ExecutionResult, TradeRecord


@dataclass(frozen=True)
class PortfolioSummary:
    initial_capital_usd: float
    final_equity_usd: float
    net_profit_usd: float
    gross_profit_usd: float
    total_spread_cost_usd: float
    total_slippage_cost_usd: float
    total_commission_cost_usd: float
    total_swap_cost_usd: float
    turnover_lots: float
    exposure_pct: float
    accounting_identity_error_usd: float


class PortfolioEngine:
    """Validates accounting conservation laws and aggregates single/multi-instrument equity curves."""

    @staticmethod
    def summarize_execution(res: ExecutionResult) -> PortfolioSummary:
        gross_sum = sum(t.gross_pnl_usd for t in res.trades)
        sp_sum = sum(t.spread_cost_usd for t in res.trades)
        sl_sum = sum(t.slippage_cost_usd for t in res.trades)
        cm_sum = sum(t.commission_cost_usd for t in res.trades)
        sw_sum = sum(t.swap_cost_usd for t in res.trades)
        net_sum = sum(t.net_pnl_usd for t in res.trades)

        # Every round-turn trade buys + sells `lots` => 2 * lots round-turn volume, or 1.0 round-turn lot
        turnover_lots = sum(t.lots * 2.0 for t in res.trades)
        n = len(res.position_lots_series)
        exposed_bars = int(np.count_nonzero(np.abs(res.position_lots_series) > 1e-12))
        exposure_pct = (100.0 * exposed_bars / n) if n > 0 else 0.0

        # Conservation check: Net == Gross - Spread - Slippage - Commission - Swap
        reconstructed_net = gross_sum - sp_sum - sl_sum - cm_sum - sw_sum
        identity_err = abs(net_sum - reconstructed_net)

        return PortfolioSummary(
            initial_capital_usd=res.initial_capital_usd,
            final_equity_usd=res.final_equity_usd,
            net_profit_usd=float(net_sum),
            gross_profit_usd=float(gross_sum),
            total_spread_cost_usd=float(sp_sum),
            total_slippage_cost_usd=float(sl_sum),
            total_commission_cost_usd=float(cm_sum),
            total_swap_cost_usd=float(sw_sum),
            turnover_lots=float(turnover_lots),
            exposure_pct=float(exposure_pct),
            accounting_identity_error_usd=float(identity_err),
        )

    @staticmethod
    def trades_to_dataframe(trades: list[TradeRecord]) -> pd.DataFrame:
        if not trades:
            return pd.DataFrame(
                columns=[
                    "trade_id",
                    "direction",
                    "lots",
                    "entry_bar_idx",
                    "exit_bar_idx",
                    "entry_time_utc",
                    "exit_time_utc",
                    "entry_fill_price",
                    "exit_fill_price",
                    "exit_reason",
                    "gross_pnl_usd",
                    "spread_cost_usd",
                    "slippage_cost_usd",
                    "commission_cost_usd",
                    "swap_cost_usd",
                    "net_pnl_usd",
                ]
            )
        return pd.DataFrame([t.__dict__ for t in trades])
