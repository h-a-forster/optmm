"""Strictly causal online Bayesian filters for vol-regime (HMM) and flow toxicity."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from optmm.pricing import compute_quoted_smile_slope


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
        self.cfg = cfg or EstimatorConfig()
        c = self.cfg
        if not np.isfinite(dt_years) or dt_years <= 0.0:
            raise ValueError(f"dt_years must be finite and strictly positive, got {dt_years}")
        if not (np.isfinite(c.sigma_calm) and c.sigma_calm > 0.0):
            raise ValueError(f"sigma_calm must be finite and strictly positive, got {c.sigma_calm}")
        if not (np.isfinite(c.sigma_stress) and c.sigma_stress > 0.0):
            raise ValueError(f"sigma_stress must be finite and strictly positive, got {c.sigma_stress}")
        if not (np.isfinite(c.toxic_flow_std) and c.toxic_flow_std > 0.0):
            raise ValueError(f"toxic_flow_std must be finite and strictly positive, got {c.toxic_flow_std}")
        if not (np.isfinite(c.markout_noise_std) and c.markout_noise_std > 0.0):
            raise ValueError(f"markout_noise_std must be finite and strictly positive, got {c.markout_noise_std}")

        self.n_paths = n_paths
        self.dt_years = float(dt_years)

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
        safe_llr = np.where(np.isfinite(llr), np.clip(llr, -5.0, 5.0), 0.0)
        p = np.clip(prior, 0.01, 0.99)
        odds = (p / (1.0 - p)) * np.exp(safe_llr)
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
        safe_ret = np.where(np.isfinite(log_ret), np.clip(log_ret, -5.0, 5.0), 0.0)
        r2 = safe_ret * safe_ret
        inv_var_diff = 1.0 / var_calm - 1.0 / var_stress
        llr_ret = np.where(
            np.isfinite(log_ret),
            0.5 * (np.log(var_calm / var_stress) + r2 * inv_var_diff),
            0.0,
        )
        self.p_regime = self._apply_bayes_llr(prior_reg, llr_ret)

        inst_rv2 = r2 / self.dt_years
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
        # Scale-normalized form prevents float64 overflow (inf/inf = NaN) at extreme lot_size or vega.
        # Require >= 2 fills: a single fill has z^2 == 1 identically under BOTH uninformed and toxic flow
        # (zero cross-contract sweep dispersion information), so applying LLR would inject downward bias.
        eff_lot = max(float(lot_size), 1e-12)
        tot_dq = dq_sell + dq_buy
        net_dq = dq_sell - dq_buy
        fill_count = np.sum(tot_dq, axis=1) / eff_lot

        v_scale = np.maximum(np.max(np.abs(vega), axis=1, keepdims=True), 1e-300)
        q_scale = np.maximum(np.max(tot_dq, axis=1, keepdims=True), 1e-300)
        v_norm = vega / v_scale
        tot_q_norm = tot_dq / q_scale
        net_q_norm = net_dq / q_scale

        net_v_norm = np.sum(net_q_norm * v_norm, axis=1)
        null_var_norm = np.sum(tot_q_norm * (v_norm * v_norm), axis=1) * (eff_lot / q_scale[:, 0])
        has_flow = (
            np.isfinite(net_v_norm)
            & np.isfinite(null_var_norm)
            & (null_var_norm > 1e-18)
            & (fill_count > 1.0 + 1e-9)
        )
        safe_var = np.where(has_flow, null_var_norm, 1.0)
        z_sq = np.where(has_flow, np.minimum((net_v_norm * net_v_norm) / safe_var, 16.0), 0.0)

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


@dataclass(frozen=True)
class ShadowDeltaConfig:
    """Hyperparameters for the strictly causal Shadow Delta estimator.

    Estimates the total spot-implied-vol sensitivity per strike:
        d(sigma_imp(K)) / dF = (1 / F) * (beta_level_t - lambda_slide_t * d(sigma_quoted)/d(ln K))
    strictly from causal past spot/smile observations (F_s, sigma_quoted_s for s <= t)
    and the desk's own current quoted smile slope (zero lookahead).
    """

    forgetting: float = 0.985  # Causal RLS forgetting factor (~65-bar effective window)
    prior_var_bars: float = 5.0  # Bayesian shrinkage toward zero leverage in early steps
    sigma_ref: float = 0.50  # Reference annualized vol for shrinkage scale
    max_abs_beta: float = 3.0  # Safety bound on estimated spot-ATM-vol leverage beta
    slide_forgetting: float = 0.95  # Fast forgetting for cross-strike sticky-delta identification
    init_slide_weight: float = 0.0  # Neutral initial sticky-delta slide weight before step 1


class ShadowDeltaEstimator:
    """Strictly causal online estimator for skew-adjusted Shadow Delta across N parallel paths.

    Automatically identifies both:
    1. ``lambda_slide_t`` in [0, 1]: sticky-delta smile slide (1 = sticky-delta, 0 = sticky-strike)
       via cross-strike demeaned IV changes against the desk's own previous quoted smile slope.
    2. ``beta_level_t``: parallel spot-vol leverage d(sigma_ATM)/d(ln F) via causal
       ridge-regularized recursive least squares over past spot returns and level IV moves.
    """

    def __init__(
        self,
        n_paths: int,
        dt_years: float,
        cfg: ShadowDeltaConfig | None = None,
    ) -> None:
        self.n_paths = n_paths
        self.dt_years = dt_years
        self.cfg = cfg or ShadowDeltaConfig()

        self.cov_r_dvol = np.zeros(n_paths, dtype=np.float64)
        self.var_r = np.zeros(n_paths, dtype=np.float64)
        self.beta_level = np.zeros(n_paths, dtype=np.float64)

        self.slide_num = np.zeros(n_paths, dtype=np.float64)
        self.slide_den = np.zeros(n_paths, dtype=np.float64)
        self.lambda_slide = np.full(n_paths, self.cfg.init_slide_weight, dtype=np.float64)

        self._prev_res_vols: np.ndarray | None = None
        self._prev_slope: np.ndarray | None = None

    def seed_initial_smile(self, strikes: np.ndarray, res_vols: np.ndarray) -> None:
        """Store t=0 quoted smile and its causal log-strike slope (no returns observed yet)."""
        self._prev_res_vols = res_vols.copy()
        self._prev_slope = compute_quoted_smile_slope(strikes, res_vols)

    def update(
        self,
        log_ret: np.ndarray,
        strikes: np.ndarray,
        res_vols: np.ndarray,
    ) -> None:
        """Strictly causal update from step t -> t+1 spot return and desk's quoted smile."""
        c = self.cfg
        slope_now = compute_quoted_smile_slope(strikes, res_vols)

        if self._prev_res_vols is not None and self._prev_slope is not None:
            d_vols = res_vols - self._prev_res_vols  # (N, K)
            mean_d_vol = np.mean(d_vols, axis=1)  # (N,)
            # Trapezoidal midpoint slope cancels the O(b2 * r^2) quadratic smile-curvature bias
            # identically on large finite spot moves/jumps while remaining 100% strictly causal at t+1.
            mid_slope = 0.5 * (self._prev_slope + slope_now)
            mean_mid_slope = np.mean(mid_slope, axis=1)  # (N,)

            # Guard against non-finite or extreme log returns overflowing RLS moments
            valid_obs = np.isfinite(log_ret) & np.all(np.isfinite(res_vols), axis=1)
            lr_safe = np.where(valid_obs, np.clip(log_ret, -5.0, 5.0), 0.0)

            # 1. Cross-strike demeaned regression identifies sticky-delta (1) vs sticky-strike (0)
            y_demean = d_vols - mean_d_vol[:, np.newaxis]
            x_demean = -(mid_slope - mean_mid_slope[:, np.newaxis]) * lr_safe[:, np.newaxis]
            self.slide_num = np.where(
                valid_obs,
                c.slide_forgetting * self.slide_num + np.sum(x_demean * y_demean, axis=1),
                self.slide_num,
            )
            self.slide_den = np.where(
                valid_obs,
                c.slide_forgetting * self.slide_den + np.sum(x_demean * x_demean, axis=1),
                self.slide_den,
            )
            has_curv = np.isfinite(self.slide_den) & (self.slide_den > 1e-12)
            safe_den = np.where(has_curv, self.slide_den, 1.0)
            self.lambda_slide = np.where(
                has_curv,
                np.clip(self.slide_num / safe_den, 0.0, 1.0),
                self.lambda_slide,
            )

            # 2. Recover parallel spot-vol level move and update causal RLS leverage beta
            d_level = mean_d_vol + self.lambda_slide * mean_mid_slope * lr_safe
            self.cov_r_dvol = np.where(
                valid_obs,
                c.forgetting * self.cov_r_dvol + lr_safe * d_level,
                self.cov_r_dvol,
            )
            self.var_r = np.where(
                valid_obs,
                c.forgetting * self.var_r + lr_safe * lr_safe,
                self.var_r,
            )
            prior_var = max(c.prior_var_bars, 0.0) * (c.sigma_ref**2) * max(self.dt_years, 1e-12)
            denom = self.var_r + prior_var
            has_denom = np.isfinite(denom) & (denom > 1e-18)
            safe_rls_den = np.where(has_denom, denom, 1.0)
            self.beta_level = np.where(
                has_denom,
                np.clip(self.cov_r_dvol / safe_rls_den, -c.max_abs_beta, c.max_abs_beta),
                0.0,
            )

        self._prev_res_vols = res_vols.copy()
        self._prev_slope = slope_now

    def predict_d_sigma_df(
        self,
        forward: np.ndarray,
        strikes: np.ndarray,
        quoted_res_vols: np.ndarray,
    ) -> np.ndarray:
        """Compute causal per-strike d(sigma_imp)/dF using current quoted smile slope.

        Returns
        -------
        ndarray, shape (N, K)
            Estimated d(sigma_imp(K)) / dF per strike for Shadow Delta hedging:
            ``Delta_shadow = Delta_BS + Vega * d_sigma_df``.
        """
        slope = compute_quoted_smile_slope(strikes, quoted_res_vols)  # (N, K)
        d_sigma_dlnf = (
            self.beta_level[:, np.newaxis] - self.lambda_slide[:, np.newaxis] * slope
        )
        return d_sigma_dlnf / np.maximum(forward[:, np.newaxis], 1e-8)
