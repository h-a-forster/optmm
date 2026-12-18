"""Multi-strike options order flow model: uninformed liquidity takers + informed vol/jump flow."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from optmm.market import MarketPaths
from optmm.pricing import ChainValuation


@dataclass(frozen=True)
class FlowConfig:
    """Parameters governing uninformed and informed options order flow."""

    alpha_informed: float = 0.20  # Fraction of informed vol/jump order flow in [0, 1]
    base_arrival_rate: float = 0.32  # Expected fills per contract per step at reference spread (ATM)
    fill_decay_kappa: float = 1.65  # Exponential fill decay in (half_spread / ref_half_spread - 1)
    max_fill_prob: float = 0.70  # Cap per-side fill probability per contract per step
    lot_size: float = 1.0  # Contract multiplier per fill

    # Informed counterparty signal structure
    lookahead_steps: int = 2  # 30-min horizon over which informed traders forecast vol / jumps
    signal_scale: float = 0.28  # Realistic partial foresight (0.8-2.0 vol pt edge vs 0.45 half-spread)
    signal_noise_iv: float = 0.006  # Observation noise on future ATM IV shift (0.6 vol pts)
    informed_intensity_mult: float = 2.6  # Informed takers sweep selectively when edge > spread
    informed_gamma_weight: float = 0.65  # Informed convexity/jump anticipation weight
    uninformed_buy_bias: float = 0.05  # Slight structural customer demand to buy options (hedgers)


@dataclass(frozen=True)
class PrecomputedSignals:
    """Causal-for-counterparties forward vol/jump signals precomputed per path and step."""

    fwd_iv_change: np.ndarray  # (N, M) true delta ATM IV over next H steps + noise
    fwd_excess_var: np.ndarray  # (N, M) excess squared return over implied variance over next H steps


def precompute_informed_signals(
    paths: MarketPaths,
    cfg: FlowConfig,
    rng: np.random.Generator,
) -> PrecomputedSignals:
    """Precompute noisy forward-looking volatility & jump signals for informed counterparties.

    Note: Strictly hidden from the market maker; only informed counterparties observe these
    signals when deciding whether to lift the desk's ask or hit the desk's bid.
    """
    n_paths = paths.n_paths
    m = paths.n_steps
    h = max(1, cfg.lookahead_steps)

    fwd_iv_change = np.zeros((n_paths, m), dtype=np.float64)
    fwd_excess_var = np.zeros((n_paths, m), dtype=np.float64)

    log_f = np.log(paths.forwards)
    sq_ret = np.diff(log_f, axis=1) ** 2  # (N, M)

    for t in range(m):
        t_end = min(t + h, m)
        horizon = t_end - t
        if horizon <= 0:
            continue
        true_div = cfg.signal_scale * (paths.atm_ivs[:, t_end] - paths.atm_ivs[:, t])
        noise = cfg.signal_noise_iv * rng.standard_normal(n_paths)
        fwd_iv_change[:, t] = true_div + noise

        # Compare upcoming realized variance over [t, t_end] vs current ATM implied variance
        realized_var = np.sum(sq_ret[:, t:t_end], axis=1)
        implied_var = (paths.atm_ivs[:, t] ** 2) * (horizon * paths.dt_years)
        fwd_excess_var[:, t] = cfg.signal_scale * (realized_var - implied_var)

    return PrecomputedSignals(
        fwd_iv_change=fwd_iv_change,
        fwd_excess_var=fwd_excess_var,
    )


def sample_step_fills(
    step: int,
    chain: ChainValuation,
    forward: np.ndarray,
    desk_bid: np.ndarray,
    desk_ask: np.ndarray,
    bid_enabled: np.ndarray,
    ask_enabled: np.ndarray,
    ref_half_spreads: np.ndarray,
    signals: PrecomputedSignals,
    cfg: FlowConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample vectorized customer fills against the desk's multi-strike quotes.

    Returns
    -------
    dq_buy : ndarray, shape (N, 2K)
        Contracts bought by the desk (customer hits desk bid), >= 0.
    dq_sell : ndarray, shape (N, 2K)
        Contracts sold by the desk (customer lifts desk ask), >= 0.
    informed_buy : ndarray, shape (N, 2K)
        Subset of ``dq_buy`` originating from informed counterparties (for diagnostics).
    informed_sell : ndarray, shape (N, 2K)
        Subset of ``dq_sell`` originating from informed counterparties (for diagnostics).
    """
    n_paths, n_contracts = chain.price.shape
    ref_hs = ref_half_spreads[np.newaxis, :]  # (1, 2K)

    # Signed edge relative to market mid: positive means quoting conservatively
    edge_bid = chain.price - desk_bid  # > 0 when desk bids below mid
    edge_ask = desk_ask - chain.price  # > 0 when desk asks above mid

    # Liquidity weight across strikes: concentrated near ATM where vega is highest
    vega_max = np.maximum(np.max(chain.vega, axis=1, keepdims=True), 1e-8)
    liq_weight = 0.25 + 0.75 * (chain.vega / vega_max)

    # --- 1. Uninformed flow (fraction 1 - alpha) ---
    uninf_scale = (1.0 - cfg.alpha_informed) * cfg.base_arrival_rate * liq_weight
    # Smooth exponential fill decay in normalized spread
    ratio_bid = np.clip(edge_bid / np.maximum(ref_hs, 1e-8) - 1.0, -1.5, 10.0)
    ratio_ask = np.clip(edge_ask / np.maximum(ref_hs, 1e-8) - 1.0, -1.5, 10.0)

    p_uninf_sell_to_desk = np.clip(
        uninf_scale * (0.5 - cfg.uninformed_buy_bias) * np.exp(-cfg.fill_decay_kappa * ratio_bid),
        0.0,
        cfg.max_fill_prob,
    )
    p_uninf_buy_from_desk = np.clip(
        uninf_scale * (0.5 + cfg.uninformed_buy_bias) * np.exp(-cfg.fill_decay_kappa * ratio_ask),
        0.0,
        cfg.max_fill_prob,
    )

    p_uninf_sell_to_desk = np.where(bid_enabled, p_uninf_sell_to_desk, 0.0)
    p_uninf_buy_from_desk = np.where(ask_enabled, p_uninf_buy_from_desk, 0.0)

    uninf_desk_buy = (rng.random((n_paths, n_contracts)) < p_uninf_sell_to_desk).astype(np.float64) * cfg.lot_size
    uninf_desk_sell = (rng.random((n_paths, n_contracts)) < p_uninf_buy_from_desk).astype(np.float64) * cfg.lot_size

    # --- 2. Informed vol/jump flow (fraction alpha) ---
    inf_desk_buy = np.zeros((n_paths, n_contracts), dtype=np.float64)
    inf_desk_sell = np.zeros((n_paths, n_contracts), dtype=np.float64)

    if cfg.alpha_informed > 0.0:
        div_sig = signals.fwd_iv_change[:, step : step + 1]  # (N, 1)
        ex_var_sig = signals.fwd_excess_var[:, step : step + 1]  # (N, 1)
        f_col = forward[:, np.newaxis]

        # Expected forward value gain per contract for a buyer of options (long vega + long gamma)
        expected_val_gain = (
            chain.vega * div_sig
            + cfg.informed_gamma_weight * 0.5 * chain.gamma * (f_col * f_col) * ex_var_sig
        )

        # Informed buyer lifts desk ask when expected_val_gain > edge_ask
        net_ask_edge = expected_val_gain - edge_ask
        # Informed seller hits desk bid when -expected_val_gain > edge_bid
        net_bid_edge = -expected_val_gain - edge_bid

        inf_base = cfg.alpha_informed * cfg.base_arrival_rate * cfg.informed_intensity_mult * liq_weight

        # Probability ramps sharply once informed expected profit clears the quoted half-spread
        z_ask = np.clip(net_ask_edge / np.maximum(ref_hs, 1e-8), 0.0, 8.0)
        z_bid = np.clip(net_bid_edge / np.maximum(ref_hs, 1e-8), 0.0, 8.0)

        p_inf_lift_ask = np.where(
            ask_enabled & (net_ask_edge > 0.0),
            np.clip(inf_base * (1.0 - np.exp(-1.4 * z_ask)), 0.0, cfg.max_fill_prob),
            0.0,
        )
        p_inf_hit_bid = np.where(
            bid_enabled & (net_bid_edge > 0.0),
            np.clip(inf_base * (1.0 - np.exp(-1.4 * z_bid)), 0.0, cfg.max_fill_prob),
            0.0,
        )

        inf_desk_sell = (rng.random((n_paths, n_contracts)) < p_inf_lift_ask).astype(np.float64) * cfg.lot_size
        inf_desk_buy = (rng.random((n_paths, n_contracts)) < p_inf_hit_bid).astype(np.float64) * cfg.lot_size

    dq_buy = uninf_desk_buy + inf_desk_buy
    dq_sell = uninf_desk_sell + inf_desk_sell
    return dq_buy, dq_sell, inf_desk_buy, inf_desk_sell
