"""Strictly causal online Bayesian filters for vol-regime (HMM) and flow toxicity."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EstimatorConfig:
    """Hyperparameters for the dual-channel causal Bayesian estimator.

    Channel 1 (``p_regime``): 2-state Hamilton HMM over realized squared spot returns.
    Channel 2 (``p_toxic``): Online Bayesian adverse-selection filter over causal 1-step
    fill markouts and variance-standardized customer vega order imbalance.
    """

    sigma_calm: float = 0.45
    sigma_stress: float = 0.90
    p_01: float = 0.018  # Prior HMM transition calm -> stress per bar
    p_10: float = 0.040  # Prior HMM transition stress -> calm per bar
    init_p_regime: float = 0.20

    # Flow-toxicity HMM transition rates (slower persistence for market counterparty composition)
    tox_p_01: float = 0.015
    tox_p_10: float = 0.015
    init_p_toxic: float = 0.10

    # EWMA decay rates for causal diagnostic trackers
    ewma_rv_alpha: float = 0.18
    ewma_flow_alpha: float = 0.25

    # Exact standardized likelihood-ratio parameters for flow toxicity:
    # Under uninformed flow: z_flow ~ N(0, 1), delta_hedged_markout ~ N(0, markout_noise_std^2)
    # Under toxic flow: z_flow ~ N(0, toxic_flow_std^2), delta_hedged_markout ~ N(-toxic_markout_shift, markout_noise_std^2)
    toxic_flow_std: float = 1.90
    toxic_markout_shift: float = 0.70
    markout_noise_std: float = 1.60
    flow_weight: float = 0.50
    markout_weight: float = 1.00


class BayesianToxicityEstimator:
    """Vectorized dual-channel causal Bayesian estimator across N parallel paths.

    Maintains two strictly causal posteriors updated solely from $\\mathcal{F}_t$:
    - ``p_regime``: $P(\\text{High-Vol/Jump Regime}_t \\mid r_{1:t})$ from realized return variance.
    - ``p_toxic``: $P(\\text{Toxic/Informed Flow}_t \\mid \\text{fills}_{1:t}, \\text{markouts}_{1:t})$.
    - ``p_stress``: combined defense score ``max(p_regime, p_toxic)`` for desk risk controls.
    """

    def __init__(self, n_paths: int, dt_years: float, cfg: EstimatorConfig | None = None) -> None:
        self.n_paths = n_paths
        self.dt_years = dt_years
        self.cfg = cfg or EstimatorConfig()

        self.p_regime = np.full(n_paths, self.cfg.init_p_regime, dtype=np.float64)
        self.p_toxic = np.full(n_paths, self.cfg.init_p_toxic, dtype=np.float64)
        self.rv_ewma = np.full(n_paths, self.cfg.sigma_calm, dtype=np.float64)
        self.vega_imb_ewma = np.zeros(n_paths, dtype=np.float64)
        self.abs_vega_ewma = np.full(n_paths, 1e-6, dtype=np.float64)

        self._prev_dq: np.ndarray | None = None
        self._prev_mid: np.ndarray | None = None
        self._prev_delta: np.ndarray | None = None

    @property
    def p_stress(self) -> np.ndarray:
        """Combined causal defense posterior max(p_regime, p_toxic) in [0.01, 0.99]."""
        return np.maximum(self.p_regime, self.p_toxic)

    @property
    def normalized_vega_pressure(self) -> np.ndarray:
        """Signed customer vega demand pressure in [-1, 1] (+1 = customers buying vega)."""
        return np.clip(self.vega_imb_ewma / np.maximum(self.abs_vega_ewma, 1e-6), -1.0, 1.0)

    @staticmethod
    def _apply_bayes_llr(prior: np.ndarray, llr: np.ndarray) -> np.ndarray:
        clipped_llr = np.clip(llr, -5.0, 5.0)
        p = np.clip(prior, 0.01, 0.99)
        odds = (p / (1.0 - p)) * np.exp(clipped_llr)
        return np.clip(odds / (1.0 + odds), 0.01, 0.99)

    def update_market(
        self,
        log_ret: np.ndarray,
        current_mid: np.ndarray,
        ref_half_spreads: np.ndarray,
        df: np.ndarray | None = None,
    ) -> np.ndarray:
        """Causal market-step update: vol-regime HMM (returns) + toxicity filter (1-step delta-hedged markout)."""
        c = self.cfg

        # --- Channel 1: Volatility-Regime Hamilton HMM ---
        prior_reg = (1.0 - c.p_10) * self.p_regime + c.p_01 * (1.0 - self.p_regime)
        var_calm = (c.sigma_calm**2) * self.dt_years
        var_stress = (c.sigma_stress**2) * self.dt_years
        r2 = log_ret * log_ret
        llr_ret = 0.5 * (np.log(var_calm / var_stress) + r2 * (1.0 / var_calm - 1.0 / var_stress))
        self.p_regime = self._apply_bayes_llr(prior_reg, llr_ret)

        inst_rv2 = r2 / max(self.dt_years, 1e-12)
        self.rv_ewma = np.sqrt(
            (1.0 - c.ewma_rv_alpha) * (self.rv_ewma**2) + c.ewma_rv_alpha * inst_rv2
        )

        # --- Channel 2: Flow-Toxicity Bayesian Update from 1-step delta-hedged fill markout ---
        prior_tox = (1.0 - c.tox_p_10) * self.p_toxic + c.tox_p_01 * (1.0 - self.p_toxic)
        llr_markout = np.zeros(self.n_paths, dtype=np.float64)
        if self._prev_dq is not None and self._prev_mid is not None:
            dm = current_mid - self._prev_mid
            if self._prev_delta is not None and df is not None:
                # Subtract purely directional delta move so markout isolates vol/convexity toxicity
                dm = dm - self._prev_delta * df[:, np.newaxis]
            prev_abs = np.abs(self._prev_dq)
            denom = np.sum(prev_abs * ref_half_spreads[np.newaxis, :], axis=1)
            safe_denom = np.where(denom > 1e-8, denom, 1.0)
            raw_markout = np.sum(self._prev_dq * dm, axis=1)
            # Standardize realized markout by null noise scale sigma_m
            norm_markout = np.where(denom > 1e-8, np.clip(raw_markout / safe_denom, -8.0, 8.0), 0.0)
            mu = c.toxic_markout_shift
            sm2 = c.markout_noise_std**2
            # Exact LLR of N(-mu, sm^2) vs N(0, sm^2): (-mu * m - 0.5 * mu^2) / sm^2
            llr_markout = np.where(denom > 1e-8, (-mu * norm_markout - 0.5 * mu * mu) / sm2, 0.0)

        self.p_toxic = self._apply_bayes_llr(prior_tox, c.markout_weight * llr_markout)
        return self.p_stress

    def update_flow(
        self,
        dq_buy: np.ndarray,
        dq_sell: np.ndarray,
        vega: np.ndarray,
        current_mid: np.ndarray,
        delta: np.ndarray | None = None,
        lot_size: float = 1.0,
    ) -> np.ndarray:
        """Causal post-fill toxicity update from variance-standardized customer vega sweeps."""
        c = self.cfg

        cust_net_vega = np.sum((dq_sell - dq_buy) * vega, axis=1)
        cust_abs_vega = np.sum((dq_sell + dq_buy) * vega, axis=1)
        self.vega_imb_ewma = (
            (1.0 - c.ewma_flow_alpha) * self.vega_imb_ewma + c.ewma_flow_alpha * cust_net_vega
        )
        self.abs_vega_ewma = (
            (1.0 - c.ewma_flow_alpha) * self.abs_vega_ewma + c.ewma_flow_alpha * cust_abs_vega
        )

        # Conditional null variance under independent balanced fills of size lot_size:
        # Var(sum (+/- L * vega_j)) = sum_j n_j * (L * vega_j)^2 = L * sum_j (dq_buy + dq_sell)_j * vega_j^2
        eff_lot = max(float(lot_size), 1e-12)
        null_var = np.sum((dq_sell + dq_buy) * (vega * vega), axis=1) * eff_lot
        has_flow = null_var > 1e-12
        safe_var = np.where(has_flow, null_var, 1.0)
        z_sq = np.where(has_flow, np.minimum((cust_net_vega * cust_net_vega) / safe_var, 16.0), 0.0)

        s1_sq = c.toxic_flow_std**2
        llr_flow = np.where(
            has_flow,
            0.5 * (np.log(1.0 / s1_sq) + z_sq * (1.0 - 1.0 / s1_sq)),
            0.0,
        )

        # Update flow-toxicity channel only (vol-regime channel remains pure return-based HMM)
        self.p_toxic = self._apply_bayes_llr(self.p_toxic, c.flow_weight * llr_flow)

        self._prev_dq = dq_buy - dq_sell
        self._prev_mid = current_mid.copy()
        self._prev_delta = delta.copy() if delta is not None else None
        return self.p_stress
