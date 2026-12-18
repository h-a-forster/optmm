"""Stochastic-volatility, jump, and regime-switching market path generators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from optmm.pricing import enforce_arbitrage_free_smile, price_full_chain, smile_iv

RegimeMode = Literal["calm", "vol_jump", "regime_switch"]
SmileDynamics = Literal["sticky_delta", "sticky_strike"]


@dataclass(frozen=True)
class MarketConfig:
    """Configuration for synthetic multi-strike option market simulation."""

    strikes: np.ndarray
    f0: float = 100.0
    ttm0: float = 14.0 / 365.0
    dt_years: float = (15.0 / 60.0) / (24.0 * 365.0)  # 15-minute bars
    n_steps: int = 192  # 48 hours of 15-minute bars
    rate: float = 0.0
    regime_mode: RegimeMode = "regime_switch"

    # Stochastic variance (Heston/CIR) parameters
    sigma_calm: float = 0.45
    sigma_stress: float = 0.90
    kappa_v: float = 4500.0  # Fast intraday regime-reversion (~1.5h half-life so calm/stress separate cleanly)
    xi_v: float = 2.00
    rho_sv: float = -0.55

    # Compound Poisson jumps (applied in vol_jump and stressed state of regime_switch)
    jump_intensity_calm: float = 0.0
    jump_intensity_stress: float = 65.0  # ~0.35 jumps per 48h stressed session
    jump_mean: float = -0.028
    jump_std: float = 0.032
    jump_var_spike: float = 5.0

    # 2-state Markov chain for regime_switch mode
    p_calm_to_stress: float = 0.014
    p_stress_to_calm: float = 0.035
    init_stress_prob: float = 0.25

    # Implied volatility surface & smile dynamics
    vrp_calm: float = 0.035  # Positive VRP in calm markets (IV > RV)
    vrp_stress: float = -0.045  # Inverted VRP during vol spikes (RV temporarily > IV)
    iv_adjust_speed: float = 0.25
    skew_b1: float = -0.50
    curv_b2: float = 2.00
    skew_stress_add: float = -0.30
    smile_dynamics: SmileDynamics = "sticky_delta"

    # Reference market half-spreads (USD); if None, derived from initial vega + tick floor
    ref_half_spreads: np.ndarray | None = None
    ref_spread_vol_pts: float = 0.0045  # 0.45 vol pts half-spread (~0.9 vol pts full competitive spread)
    ref_spread_floor_bps: float = 3.0  # minimum 3 bps of F0 half-spread


@dataclass(frozen=True)
class MarketPaths:
    """Pre-simulated or replayed multi-strike market paths for N trajectories and M steps."""

    forwards: np.ndarray  # (N, M + 1)
    atm_ivs: np.ndarray  # (N, M + 1)
    strike_vols: np.ndarray  # (N, M + 1, K)
    regimes: np.ndarray  # (N, M + 1) int8: 0=calm, 1=stressed
    inst_vols: np.ndarray  # (N, M + 1) true instantaneous volatility sqrt(v_t)
    jump_sizes: np.ndarray  # (N, M + 1) log-jump realized entering step t
    ttms: np.ndarray  # (M + 1,) time to expiry in years
    strikes: np.ndarray  # (K,)
    ref_half_spreads: np.ndarray  # (2K,) reference market half-spread in USD
    dt_years: float
    rate: float = 0.0

    @property
    def n_paths(self) -> int:
        return int(self.forwards.shape[0])

    @property
    def n_steps(self) -> int:
        return int(self.forwards.shape[1] - 1)

    @property
    def n_strikes(self) -> int:
        return int(self.strikes.shape[0])


def default_strikes(f0: float = 100.0, n_strikes: int = 9, span_pct: float = 0.12) -> np.ndarray:
    """Construct symmetric strike grid centered on f0."""
    return np.linspace(f0 * (1.0 - span_pct), f0 * (1.0 + span_pct), n_strikes, dtype=np.float64)


def compute_default_ref_half_spreads(
    f0: float,
    strikes: np.ndarray,
    ttm0: float,
    atm_iv0: float,
    skew_b1: float,
    curv_b2: float,
    spread_vol_pts: float = 0.008,
    floor_bps: float = 5.0,
    rate: float = 0.0,
) -> np.ndarray:
    """Derive realistic per-contract USD half-spreads proportional to vega with a min-tick floor."""
    vols0 = smile_iv(strikes, f0, atm_iv0, skew_b1=skew_b1, curv_b2=curv_b2)
    chain0 = price_full_chain(f0, strikes, ttm0, vols0, rate=rate)
    floor_usd = f0 * (floor_bps * 1e-4)
    return np.maximum(spread_vol_pts * chain0.vega, floor_usd)


def simulate_market_paths(
    cfg: MarketConfig,
    n_paths: int,
    seed: int = 42,
) -> MarketPaths:
    """Generate vectorized stochastic-vol + jump + regime-switching market paths."""
    rng = np.random.default_rng(seed)
    m = cfg.n_steps
    dt = cfg.dt_years
    sqrt_dt = np.sqrt(dt)
    strikes = np.asarray(cfg.strikes, dtype=np.float64)
    n_k = len(strikes)

    ttms = np.maximum(cfg.ttm0 - np.arange(m + 1, dtype=np.float64) * dt, 1e-6)
    forwards = np.empty((n_paths, m + 1), dtype=np.float64)
    atm_ivs = np.empty((n_paths, m + 1), dtype=np.float64)
    strike_vols = np.empty((n_paths, m + 1, n_k), dtype=np.float64)
    regimes = np.zeros((n_paths, m + 1), dtype=np.int8)
    inst_vols = np.empty((n_paths, m + 1), dtype=np.float64)
    jump_sizes = np.zeros((n_paths, m + 1), dtype=np.float64)

    # Initial regime
    if cfg.regime_mode == "calm":
        reg_t = np.zeros(n_paths, dtype=np.int8)
    elif cfg.regime_mode == "vol_jump":
        reg_t = np.ones(n_paths, dtype=np.int8)
    else:
        reg_t = (rng.random(n_paths) < cfg.init_stress_prob).astype(np.int8)

    v_calm = cfg.sigma_calm**2
    v_stress = cfg.sigma_stress**2
    var_t = np.where(reg_t == 1, v_stress, v_calm).astype(np.float64)
    f_t = np.full(n_paths, cfg.f0, dtype=np.float64)
    iv_t = np.where(
        reg_t == 1,
        cfg.sigma_stress + cfg.vrp_stress,
        cfg.sigma_calm + cfg.vrp_calm,
    ).astype(np.float64)
    iv_t = np.clip(iv_t, 0.10, 2.50)

    forwards[:, 0] = f_t
    atm_ivs[:, 0] = iv_t
    regimes[:, 0] = reg_t
    inst_vols[:, 0] = np.sqrt(var_t)
    b1_t = cfg.skew_b1 + np.where(reg_t == 1, cfg.skew_stress_add, 0.0)
    f_ref_fixed = np.full(n_paths, cfg.f0, dtype=np.float64)
    smile_ref0 = f_t if cfg.smile_dynamics == "sticky_delta" else f_ref_fixed
    strike_vols[:, 0, :] = enforce_arbitrage_free_smile(
        f_t,
        strikes,
        float(ttms[0]),
        smile_iv(strikes, smile_ref0, iv_t, skew_b1=b1_t, curv_b2=cfg.curv_b2),
        iv_t,
        rate=cfg.rate,
    )

    rho = cfg.rho_sv
    sqrt_one_minus_rho2 = np.sqrt(max(1.0 - rho * rho, 0.0))

    # Jump compensator for martingale forward under risk-neutral drift (approx)
    jump_comp = np.exp(cfg.jump_mean + 0.5 * cfg.jump_std**2) - 1.0

    for t in range(m):
        # 1. Markov regime transition
        if cfg.regime_mode == "regime_switch":
            u_reg = rng.random(n_paths)
            to_stress = (reg_t == 0) & (u_reg < cfg.p_calm_to_stress)
            to_calm = (reg_t == 1) & (u_reg < cfg.p_stress_to_calm)
            reg_t = np.where(to_stress, 1, np.where(to_calm, 0, reg_t)).astype(np.int8)

        theta_v = np.where(reg_t == 1, v_stress, v_calm)
        lam_j = np.where(reg_t == 1, cfg.jump_intensity_stress, cfg.jump_intensity_calm)

        # 2. Correlated Brownian increments
        z1 = rng.standard_normal(n_paths)
        z2 = rng.standard_normal(n_paths)
        dw_f = z1 * sqrt_dt
        dw_v = (rho * z1 + sqrt_one_minus_rho2 * z2) * sqrt_dt

        # 3. Compound Poisson jumps
        n_jumps = rng.poisson(lam_j * dt)
        has_jump = n_jumps > 0
        j_log = np.zeros(n_paths, dtype=np.float64)
        if np.any(has_jump):
            counts = n_jumps[has_jump]
            j_log[has_jump] = (
                counts * cfg.jump_mean + np.sqrt(counts) * cfg.jump_std * rng.standard_normal(counts.size)
            )
            j_log = np.clip(j_log, -0.35, 0.35)

        # 4. Evolve forward F_{t+1} and variance v_{t+1} (full-truncation Euler)
        v_pos = np.maximum(var_t, 1e-6)
        sqrt_v = np.sqrt(v_pos)
        drift_f = -0.5 * v_pos * dt - lam_j * jump_comp * dt
        f_t = f_t * np.exp(drift_f + sqrt_v * dw_f + j_log)

        var_next = (
            var_t
            + cfg.kappa_v * (theta_v - v_pos) * dt
            + cfg.xi_v * sqrt_v * dw_v
            + cfg.jump_var_spike * np.abs(j_log)
        )
        var_t = np.clip(var_next, 0.01**2, 2.50**2)
        inst_vol_next = np.sqrt(var_t)

        # 5. Market ATM IV responds smoothly to instantaneous vol + regime VRP + jump shock
        vrp_t = np.where(reg_t == 1, cfg.vrp_stress, cfg.vrp_calm)
        target_iv = np.clip(inst_vol_next + vrp_t, 0.10, 2.50)
        iv_t = iv_t + cfg.iv_adjust_speed * (target_iv - iv_t) + 0.65 * np.abs(j_log)
        iv_t = np.clip(iv_t, 0.10, 2.50)

        b1_t = cfg.skew_b1 + np.where(reg_t == 1, cfg.skew_stress_add, 0.0)
        forwards[:, t + 1] = f_t
        atm_ivs[:, t + 1] = iv_t
        regimes[:, t + 1] = reg_t
        inst_vols[:, t + 1] = inst_vol_next
        jump_sizes[:, t + 1] = j_log
        smile_ref_t = f_t if cfg.smile_dynamics == "sticky_delta" else f_ref_fixed
        strike_vols[:, t + 1, :] = enforce_arbitrage_free_smile(
            f_t,
            strikes,
            float(ttms[t + 1]),
            smile_iv(strikes, smile_ref_t, iv_t, skew_b1=b1_t, curv_b2=cfg.curv_b2),
            iv_t,
            rate=cfg.rate,
        )

    if cfg.ref_half_spreads is not None:
        ref_hs = np.asarray(cfg.ref_half_spreads, dtype=np.float64)
    else:
        atm0 = float(np.mean(atm_ivs[:, 0]))
        ref_hs = compute_default_ref_half_spreads(
            f0=cfg.f0,
            strikes=strikes,
            ttm0=cfg.ttm0,
            atm_iv0=atm0,
            skew_b1=cfg.skew_b1,
            curv_b2=cfg.curv_b2,
            spread_vol_pts=cfg.ref_spread_vol_pts,
            floor_bps=cfg.ref_spread_floor_bps,
            rate=cfg.rate,
        )

    return MarketPaths(
        forwards=forwards,
        atm_ivs=atm_ivs,
        strike_vols=strike_vols,
        regimes=regimes,
        inst_vols=inst_vols,
        jump_sizes=jump_sizes,
        ttms=ttms,
        strikes=strikes,
        ref_half_spreads=ref_hs,
        dt_years=dt,
        rate=cfg.rate,
    )
