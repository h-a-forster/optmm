"""Market-making quoting and delta-hedging policies for multi-strike options books."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from optmm.estimator import ShadowDeltaConfig
from optmm.pricing import ChainValuation, price_full_chain

PolicyName = Literal[
    "unhedged",
    "fixed_interval",
    "whalley_wilmott",
    "full_desk",
    "full_desk_no_bayes",
]


@dataclass(frozen=True)
class PolicyConfig:
    """Configuration for quoting, inventory skew, risk limits, and delta hedging."""

    name: PolicyName = "full_desk"

    # Transaction cost on underlying delta hedges (proportional, e.g. 2e-4 = 2 bps)
    hedge_tx_cost_bps: float = 2.0

    # Fixed-interval hedging period (used by fixed_interval)
    hedge_interval: int = 1

    # Whalley-Wilmott (1997) / Zakamulin dimensionless CARA risk aversion (gamma_cara = risk_aversion / F0)
    risk_aversion: float = 0.08
    ww_min_band_delta: float = 0.02  # Floor band when gamma is near zero to avoid micro-churn
    ww_stress_aversion_mult: float = 1.8  # Tighter WW band under high posterior stress (full_desk)

    # Quoting & spread multipliers (vol-regime widening decoupled from toxicity defense)
    base_spread_mult: float = 1.0
    regime_spread_mult: float = 0.70  # Modest spread widening in high-vol regime (keeps active quoting)
    toxicity_spread_mult: float = 2.80  # Asymmetric spread widening driven by detected flow toxicity
    toxicity_passive_mult: float = 0.25  # Protective widening on passive side during toxic flow
    toxicity_iv_shift_mult: float = 0.70  # Directional IV shift in units of ATM half-spread vol
    toxicity_pull_threshold: float = 0.72  # Pull attacked side ONLY when p_toxic & sweep align
    stress_limit_cut: float = 0.55  # Cut vega/gamma risk limits by up to 55% under stress/toxicity

    # Inventory-aware vol skew (in units of ATM half-spread vol -> scale-invariant & never crosses fair)
    vega_skew_mult: float = 0.25  # Conservative reservation IV shift (avoids vol-crush whipsaw)
    gamma_skew_mult: float = 0.20  # Extra strike-weighted IV shift against short gamma
    inv_spread_widen: float = 0.75  # Widen risk-increasing side spread as utilization approaches 1
    max_skew_spread_frac: float = 0.75  # Hard no-cross-fair guard: |iv_shift| <= frac * eff_spread_vol

    # Hard portfolio risk limits (in multiples of initial ATM option vega / gamma)
    vega_limit_atm_mult: float = 20.0
    gamma_limit_atm_mult: float = 20.0

    # Enable/disable Bayesian filter (for ablation study in Exp 3)
    use_bayesian_filter: bool = True

    # Enable/disable strictly causal Shadow Delta hedging (Exp 5):
    # Delta_shadow = Delta_BS + Vega * (d_sigma_imp / dF)
    use_shadow_delta: bool = False
    shadow_delta_cfg: ShadowDeltaConfig | None = None

    @property
    def tx_cost_rate(self) -> float:
        return self.hedge_tx_cost_bps * 1e-4


@dataclass(frozen=True)
class QuoteDecision:
    """Desk's parity-consistent multi-strike quotes for all N paths at a single step."""

    bid: np.ndarray  # (N, 2K)
    ask: np.ndarray  # (N, 2K)
    bid_enabled: np.ndarray  # (N, 2K) bool
    ask_enabled: np.ndarray  # (N, 2K) bool
    res_vols: np.ndarray  # (N, K) parity-coupled reservation IV per strike
    spread_mult: np.ndarray  # (N,) effective spread widening multiplier (for diagnostics)


def compute_whalley_wilmott_band(
    forward: np.ndarray,
    f0: float,
    port_gamma: np.ndarray,
    tx_cost_rate: float,
    risk_aversion: float | np.ndarray,
    ttm: float,
    rate: float = 0.0,
    min_band: float = 0.02,
) -> np.ndarray:
    """Compute Whalley-Wilmott (1997) transaction-cost-optimal delta no-trade half-band H_WW.

    Formula:
        H_WW = ((3/2) * exp(-r*T) * c_tx * F * Gamma_port^2 / gamma_CARA)^(1/3)
    where gamma_CARA = risk_aversion / F0 preserves scale invariance across asset price levels.
    When tx_cost_rate == 0, returns 0 (recovering exact frictionless delta hedging).
    """
    if not np.isfinite(f0) or f0 <= 0.0:
        raise ValueError(f"f0 must be finite and strictly positive, got {f0}")
    if not np.isfinite(min_band) or min_band < 0.0:
        raise ValueError(f"min_band must be finite and non-negative, got {min_band}")
    ra_arr = np.asarray(risk_aversion, dtype=np.float64)
    if not np.all(np.isfinite(ra_arr)) or np.any(ra_arr <= 0.0):
        raise ValueError("risk_aversion must be finite and strictly positive")
    f_arr = np.asarray(forward, dtype=np.float64)
    g_arr = np.asarray(port_gamma, dtype=np.float64)
    if not (np.all(np.isfinite(f_arr)) and np.all(np.isfinite(g_arr))):
        raise ValueError("forward and port_gamma must be finite")

    if tx_cost_rate <= 0.0:
        return np.zeros_like(f_arr, dtype=np.float64)

    disc = float(np.exp(-rate * ttm))
    gamma_cara = ra_arr / f0
    # Factor (A * G^2)^(1/3) = A^(1/3) * (|G|^(1/3))^2 to eliminate float64 overflow for huge |G|
    coeff = np.cbrt(np.maximum(1.5 * disc * tx_cost_rate * f_arr / gamma_cara, 0.0))
    g_cbrt = np.cbrt(np.abs(g_arr))
    band = coeff * (g_cbrt * g_cbrt)

    # Smooth Zakamulin-style floor (no jump discontinuity at |G|*F == 1e-6)
    return np.maximum(band, min_band)


def _enforce_no_arb_reservation_vols(
    forward: np.ndarray,
    strikes: np.ndarray,
    ttm: float,
    base_vols: np.ndarray,
    iv_shift: np.ndarray,
    rate: float,
) -> tuple[np.ndarray, ChainValuation]:
    """Build smooth reservation vols that preserve static no-arbitrage (monotonicity & convexity).

    If strike-varying gamma skew ever causes a butterfly violation on a path, fall back smoothly
    to the strike-mean parallel vol shift on that path (which preserves arbitrage-free smile shape).
    """
    res_vols = np.clip(base_vols + iv_shift, 0.05, 3.00)
    chain = price_full_chain(forward, strikes, ttm, res_vols, rate=rate)

    n_k = len(strikes)
    if n_k >= 2:
        disc = float(np.exp(-rate * ttm))
        dk = np.diff(strikes)[np.newaxis, :]
        tol = (1e-10 * np.maximum(1.0, np.abs(forward) / 100.0))[:, np.newaxis]
        if n_k >= 3:
            w1_adj = ((strikes[2:] - strikes[1:-1]) / (strikes[2:] - strikes[:-2]))[np.newaxis, :]
            w3_adj = ((strikes[1:-1] - strikes[:-2]) / (strikes[2:] - strikes[:-2]))[np.newaxis, :]
        else:
            w1_adj = w3_adj = np.empty((1, 0), dtype=np.float64)

        def _find_bad(ch: ChainValuation) -> np.ndarray:
            c_mid = ch.price[:, :n_k]
            p_mid = ch.price[:, n_k:]
            bad_m = (
                ~np.all(np.isfinite(ch.price), axis=1)
                | np.any(np.diff(c_mid, axis=1) > tol, axis=1)
                | np.any(np.diff(p_mid, axis=1) < -tol, axis=1)
            )
            bad_m |= np.any(c_mid[:, :-1] - c_mid[:, 1:] > disc * dk + tol, axis=1)
            if n_k >= 3:
                bad_m |= np.any(w1_adj * c_mid[:, :-2] - c_mid[:, 1:-1] + w3_adj * c_mid[:, 2:] < -tol, axis=1)
            return bad_m

        bad = _find_bad(chain)
        if np.any(bad):
            parallel_shift = np.mean(iv_shift[bad], axis=1, keepdims=True)
            res_vols[bad] = np.clip(base_vols[bad] + parallel_shift, 0.05, 3.00)
            chain = price_full_chain(forward, strikes, ttm, res_vols, rate=rate)
            still_bad = _find_bad(chain)
            if np.any(still_bad):
                res_vols[still_bad] = base_vols[still_bad]
                chain = price_full_chain(forward, strikes, ttm, res_vols, rate=rate)

    return res_vols, chain


def compute_desk_quotes(
    policy: PolicyConfig,
    forward: np.ndarray,
    strikes: np.ndarray,
    ttm: float,
    base_vols: np.ndarray,
    market_chain: ChainValuation,
    ref_half_spreads: np.ndarray,
    option_pos: np.ndarray,
    vega_limit: float,
    gamma_limit: float,
    p_stress: np.ndarray,
    vega_pressure: np.ndarray,
    rate: float = 0.0,
    p_regime: np.ndarray | None = None,
    p_toxic: np.ndarray | None = None,
    net_port_vega: np.ndarray | None = None,
    net_port_gamma: np.ndarray | None = None,
) -> QuoteDecision:
    """Compute parity-consistent multi-strike bid/ask quotes for the given policy."""
    n_paths = forward.shape[0]
    n_k = len(strikes)
    ref_hs = ref_half_spreads[np.newaxis, :]  # (1, 2K)

    # Naive policies quote static reference half-spreads around market mid (exact parity)
    if policy.name in ("unhedged", "fixed_interval", "whalley_wilmott"):
        hs = policy.base_spread_mult * ref_hs
        bid = np.maximum(market_chain.price - hs, 0.0)
        ask = market_chain.price + hs
        ones = np.ones((n_paths, 2 * n_k), dtype=bool)
        return QuoteDecision(
            bid=bid,
            ask=ask,
            bid_enabled=ones,
            ask_enabled=ones.copy(),
            res_vols=base_vols.copy(),
            spread_mult=np.full(n_paths, policy.base_spread_mult, dtype=np.float64),
        )

    # --- Full Desk (and ablation full_desk_no_bayes) ---
    use_bayes = policy.use_bayesian_filter and (policy.name != "full_desk_no_bayes")

    # Portfolio Greeks for slice inventory skewing; optional combined-book Greeks for hard quote-pull limits
    port_vega = np.sum(option_pos * market_chain.vega, axis=1)  # (N,)
    port_gamma = np.sum(option_pos * market_chain.gamma, axis=1)  # (N,)
    limit_vega = port_vega if net_port_vega is None else net_port_vega
    limit_gamma = port_gamma if net_port_gamma is None else net_port_gamma

    # Separate vol-regime (p_regime) from adverse-selection toxicity (p_toxic):
    # High volatility alone widens spreads modestly & tightens limits/hedging so the desk stays
    # actively quoting; sharp asymmetric widening & attacked-side quote pulls require high p_toxic.
    p_reg = p_stress if p_regime is None else p_regime
    p_tox = p_stress if p_toxic is None else p_toxic

    if use_bayes:
        eff_reg = p_reg * p_reg
        eff_tox = p_tox * p_tox
        eff_p = np.maximum(eff_reg, eff_tox)
        limit_scale = np.maximum(1.0 - policy.stress_limit_cut * eff_p, 0.35)
    else:
        eff_reg = np.zeros(n_paths, dtype=np.float64)
        eff_tox = np.zeros(n_paths, dtype=np.float64)
        eff_p = np.zeros(n_paths, dtype=np.float64)
        limit_scale = np.ones(n_paths, dtype=np.float64)

    eff_vega_limit = np.maximum(vega_limit * limit_scale, 1e-8)
    eff_gamma_limit = np.maximum(gamma_limit * limit_scale, 1e-12)

    vega_util = np.clip(port_vega / eff_vega_limit, -2.0, 2.0)
    gamma_util = np.clip(port_gamma / eff_gamma_limit, -2.0, 2.0)

    # Convert reference half-spread into equivalent ATM implied-vol units so skew is
    # automatically scale-invariant across synthetic spreads and real Deribit books.
    strike_vega = market_chain.vega[:, :n_k]  # (N, K)
    atm_idx = np.argmax(strike_vega, axis=1)
    atm_vega = np.maximum(strike_vega[np.arange(n_paths), atm_idx], 1e-8)
    atm_ref_hs = 0.5 * (ref_half_spreads[atm_idx] + ref_half_spreads[n_k + atm_idx])
    atm_h_vol = np.clip(atm_ref_hs / atm_vega, 0.0, 0.05)  # (N,)

    # 1. Inventory-aware reservation IV shift (damped under detected toxicity to avoid vol-crush whipsaw)
    strike_gamma = market_chain.gamma[:, :n_k]  # (N, K), identical for calls and puts
    g_max = np.maximum(np.max(strike_gamma, axis=1, keepdims=True), 1e-12)
    g_weight = strike_gamma / g_max  # in [0, 1]
    inv_damp = (1.0 - 0.65 * eff_tox)[:, np.newaxis]

    iv_shift_inv = (
        inv_damp
        * (
            -policy.vega_skew_mult * vega_util[:, np.newaxis]
            - policy.gamma_skew_mult * gamma_util[:, np.newaxis] * g_weight
        )
        * atm_h_vol[:, np.newaxis]
    )

    # 2. Decoupled Vol-Regime + Flow-Toxicity Spread & Skew Defense:
    # - Vol-regime (eff_reg): symmetric modest widening to cover elevated gamma/hedging cost
    # - Flow-toxicity (eff_tox): sharp asymmetric widening & directional IV shift against sweeps
    if use_bayes:
        buy_pressure = np.maximum(vega_pressure, 0.0)  # customers lifting desk asks
        sell_pressure = np.maximum(-vega_pressure, 0.0)  # customers hitting desk bids
        reg_add = policy.regime_spread_mult * eff_reg
        ask_tox_mult = (
            policy.base_spread_mult
            + reg_add
            + eff_tox * (policy.toxicity_passive_mult + policy.toxicity_spread_mult * (0.45 + 0.55 * buy_pressure))
        )
        bid_tox_mult = (
            policy.base_spread_mult
            + reg_add
            + eff_tox * (policy.toxicity_passive_mult + policy.toxicity_spread_mult * (0.45 + 0.55 * sell_pressure))
        )
        spread_mult = 0.5 * (ask_tox_mult + bid_tox_mult)
        iv_shift_tox = (
            policy.toxicity_iv_shift_mult * eff_tox * vega_pressure * atm_h_vol
        )[:, np.newaxis]
    else:
        ask_tox_mult = np.full(n_paths, policy.base_spread_mult, dtype=np.float64)
        bid_tox_mult = np.full(n_paths, policy.base_spread_mult, dtype=np.float64)
        spread_mult = np.full(n_paths, policy.base_spread_mult, dtype=np.float64)
        iv_shift_tox = 0.0

    # Hard no-cross-fair guard: bound reservation IV shift to a fraction of clipped min(bid, ask) half-spread vol
    min_side_mult = np.clip(np.minimum(bid_tox_mult, ask_tox_mult), 0.75, 8.0)
    max_iv_shift = (policy.max_skew_spread_frac * min_side_mult * atm_h_vol)[:, np.newaxis]
    total_iv_shift = np.clip(iv_shift_inv + iv_shift_tox, -max_iv_shift, max_iv_shift)

    # Price parity-coupled reservation chain from smooth reservation IV surface
    res_vols, res_chain = _enforce_no_arb_reservation_vols(
        forward=forward,
        strikes=strikes,
        ttm=ttm,
        base_vols=base_vols,
        iv_shift=total_iv_shift,
        rate=rate,
    )

    # 3. Asymmetric inventory spread widening: widen risk-increasing side, keep risk-reducing side tight
    risk_pressure = np.clip(0.6 * vega_util + 0.4 * gamma_util, -1.5, 1.5)  # >0 = long vol/gamma
    bid_mult = np.clip(
        bid_tox_mult * (1.0 + policy.inv_spread_widen * np.maximum(risk_pressure, 0.0)),
        0.75,
        8.0,
    )
    ask_mult = np.clip(
        ask_tox_mult * (1.0 + policy.inv_spread_widen * np.maximum(-risk_pressure, 0.0)),
        0.75,
        8.0,
    )

    hs_bid = bid_mult[:, np.newaxis] * ref_hs
    hs_ask = ask_mult[:, np.newaxis] * ref_hs

    # Guarantees bid <= res_price <= ask everywhere -> zero conversion/reversal & vertical arbitrage!
    bid = np.maximum(res_chain.price - hs_bid, 0.0)
    ask = res_chain.price + hs_ask

    # 4. Hard Vega & Gamma Risk Limits + Bayesian Toxicity Quote-Pull on the attacked side
    short_breach = (limit_vega <= -eff_vega_limit) | (limit_gamma <= -eff_gamma_limit)
    long_breach = (limit_vega >= eff_vega_limit) | (limit_gamma >= eff_gamma_limit)
    if use_bayes:
        pull_ask = (p_tox >= policy.toxicity_pull_threshold) & (vega_pressure > 0.35)
        pull_bid = (p_tox >= policy.toxicity_pull_threshold) & (vega_pressure < -0.35)
    else:
        pull_ask = np.zeros(n_paths, dtype=bool)
        pull_bid = np.zeros(n_paths, dtype=bool)

    bid_enabled = np.broadcast_to((~(long_breach | pull_bid))[:, np.newaxis], (n_paths, 2 * n_k)).copy()
    ask_enabled = np.broadcast_to((~(short_breach | pull_ask))[:, np.newaxis], (n_paths, 2 * n_k)).copy()

    return QuoteDecision(
        bid=bid,
        ask=ask,
        bid_enabled=bid_enabled,
        ask_enabled=ask_enabled,
        res_vols=res_vols,
        spread_mult=spread_mult,
    )


def compute_delta_hedge(
    policy: PolicyConfig,
    step: int,
    forward: np.ndarray,
    f0: float,
    ttm: float,
    option_pos: np.ndarray,
    underlying_pos: np.ndarray,
    chain: ChainValuation,
    p_stress: np.ndarray,
    rate: float = 0.0,
    shadow_d_sigma_df: np.ndarray | None = None,
) -> np.ndarray:
    """Compute underlying delta-hedge trade du (positive = buy underlying, negative = sell)."""
    n_paths = forward.shape[0]
    if policy.name == "unhedged":
        return np.zeros(n_paths, dtype=np.float64)

    if policy.use_shadow_delta and shadow_d_sigma_df is not None:
        if shadow_d_sigma_df.shape[1] == chain.delta.shape[1]:
            d_sigma_both = shadow_d_sigma_df
        else:
            d_sigma_both = np.concatenate([shadow_d_sigma_df, shadow_d_sigma_df], axis=1)
        eff_delta = chain.delta + chain.vega * d_sigma_both
    else:
        eff_delta = chain.delta

    net_delta = np.sum(option_pos * eff_delta, axis=1) + underlying_pos

    if policy.name == "fixed_interval":
        interval = max(1, policy.hedge_interval)
        if (step + 1) % interval == 0:
            return -net_delta
        return np.zeros(n_paths, dtype=np.float64)

    # Whalley-Wilmott boundary hedging (used by whalley_wilmott, full_desk, full_desk_no_bayes)
    port_gamma = np.sum(option_pos * chain.gamma, axis=1)
    use_bayes = (policy.name == "full_desk") and policy.use_bayesian_filter
    if use_bayes:
        eff_aversion = policy.risk_aversion * (1.0 + (policy.ww_stress_aversion_mult - 1.0) * p_stress)
    else:
        eff_aversion = policy.risk_aversion

    band = compute_whalley_wilmott_band(
        forward=forward,
        f0=f0,
        port_gamma=port_gamma,
        tx_cost_rate=policy.tx_cost_rate,
        risk_aversion=eff_aversion,
        ttm=ttm,
        rate=rate,
        min_band=policy.ww_min_band_delta,
    )

    # Singular stochastic control: trade ONLY back to the nearest band boundary (+/- H_WW)
    du = np.where(
        net_delta > band,
        -(net_delta - band),
        np.where(net_delta < -band, -(net_delta + band), 0.0),
    )
    return du
