"""Exact P&L attribution and conservation-law verification for multi-strike options MM."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PnLAttribution:
    """Cumulative per-path P&L decomposition satisfying the exact conservation law.

    Identity enforced on every path to < 1e-12:
        spread_edge + delta_pnl + gamma_pnl + theta_pnl + vega_pnl
        + vanna_pnl + volga_pnl + financing_pnl + hedge_tx_cost
        + higher_order_residual == exact_total_pnl
    """

    spread_edge: np.ndarray
    delta_pnl: np.ndarray
    gamma_pnl: np.ndarray
    theta_pnl: np.ndarray
    vega_pnl: np.ndarray
    vanna_pnl: np.ndarray
    volga_pnl: np.ndarray
    hedge_tx_cost: np.ndarray
    higher_order_residual: np.ndarray
    exact_total_pnl: np.ndarray
    financing_pnl: np.ndarray

    @classmethod
    def zeros(cls, n_paths: int) -> PnLAttribution:
        z = lambda: np.zeros(n_paths, dtype=np.float64)  # noqa: E731
        return cls(
            spread_edge=z(),
            delta_pnl=z(),
            gamma_pnl=z(),
            theta_pnl=z(),
            vega_pnl=z(),
            vanna_pnl=z(),
            volga_pnl=z(),
            hedge_tx_cost=z(),
            higher_order_residual=z(),
            exact_total_pnl=z(),
            financing_pnl=z(),
        )

    @property
    def decomposed_sum(self) -> np.ndarray:
        return (
            self.spread_edge
            + self.delta_pnl
            + self.gamma_pnl
            + self.theta_pnl
            + self.vega_pnl
            + self.vanna_pnl
            + self.volga_pnl
            + self.financing_pnl
            + self.hedge_tx_cost
            + self.higher_order_residual
        )

    @property
    def higher_order_combined(self) -> np.ndarray:
        """Combined higher-order vol/cross-Greek residual (Vanna + Volga + 3rd-order remainder)."""
        return self.vanna_pnl + self.volga_pnl + self.higher_order_residual

    @property
    def max_conservation_error(self) -> float:
        return float(np.max(np.abs(self.decomposed_sum - self.exact_total_pnl)))

    def assert_conservation(self, tol: float = 1e-12) -> None:
        """Assert that the P&L conservation law holds within ``tol`` on 100% of paths."""
        err = self.max_conservation_error
        if err > tol:
            raise AssertionError(
                f"P&L conservation law violated: max |sum(components) - exact_total| = {err:.3e} > {tol:.3e}"
            )

    def summary_means(self) -> dict[str, float]:
        """Return cross-path mean of every P&L attribution bucket."""
        return {
            "exact_total_pnl": float(np.mean(self.exact_total_pnl)),
            "spread_edge": float(np.mean(self.spread_edge)),
            "delta_pnl": float(np.mean(self.delta_pnl)),
            "gamma_pnl": float(np.mean(self.gamma_pnl)),
            "theta_pnl": float(np.mean(self.theta_pnl)),
            "vega_pnl": float(np.mean(self.vega_pnl)),
            "vanna_pnl": float(np.mean(self.vanna_pnl)),
            "volga_pnl": float(np.mean(self.volga_pnl)),
            "financing_pnl": float(np.mean(self.financing_pnl)),
            "hedge_tx_cost": float(np.mean(self.hedge_tx_cost)),
            "higher_order_residual": float(np.mean(self.higher_order_residual)),
            "max_conservation_error": self.max_conservation_error,
        }
