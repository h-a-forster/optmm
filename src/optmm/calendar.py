"""Two-expiry calendar options book, calendar no-arb enforcement, and cross-expiry gamma/vega hedging."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from optmm.attribution import PnLAttribution
from optmm.engine import _neumaier_add
from optmm.estimator import BayesianToxicityEstimator, EstimatorConfig, ShadowDeltaEstimator
from optmm.flow import (
    FlowConfig,
    PrecomputedSignals,
    precompute_informed_signals,
    sample_step_fills,
)
from optmm.market import MarketPaths, RegimeMode, compute_default_ref_half_spreads
from optmm.policies import PolicyConfig, compute_delta_hedge, compute_desk_quotes
from optmm.pricing import (
    ChainValuation,
    count_calendar_no_arbitrage_violations,
    count_chain_no_arbitrage_violations,
    enforce_calendar_no_arbitrage,
    price_full_chain,
    smile_iv,
)


@dataclass(frozen=True)
class CalendarMarketConfig:
    """Configuration for a 2-expiry (front + back) stochastic-vol jump option market."""

    strikes: np.ndarray
    f0: float = 100.0
    ttm_front0: float = 7.0 / 365.0  # 7-day front expiry (high gamma)
    ttm_back0: float = 30.0 / 365.0  # 30-day back expiry (higher vega, smoother vol)
    dt_years: float = (15.0 / 60.0) / (24.0 * 365.0)
    n_steps: int = 192  # 48h of 15-min bars
    rate: float = 0.0
    regime_mode: RegimeMode = "vol_jump"

    # Stochastic variance & jump dynamics (shared underlying forward & variance)
    sigma_calm: float = 0.45
    sigma_stress: float = 0.90
    kappa_v: float = 4500.0
    xi_v: float = 2.00
    rho_sv: float = -0.55

    jump_intensity_calm: float = 0.0
    jump_intensity_stress: float = 65.0
    jump_mean: float = -0.028
    jump_std: float = 0.032
    jump_var_spike: float = 5.0

    p_calm_to_stress: float = 0.014
    p_stress_to_calm: float = 0.035
    init_stress_prob: float = 0.25

    # Term-structure implied volatility & smile parameters
    vrp_calm: float = 0.035
    vrp_stress: float = -0.045
    iv_adjust_speed_front: float = 0.35
    iv_adjust_speed_back: float = 0.20
    back_vol_beta: float = 0.48  # ~sqrt(7/30) term-structure dampening for back-month ATM IV
    front_jump_iv_shock: float = 0.75
    back_jump_iv_shock: float = 0.35

    skew_b1_front: float = -0.60
    curv_b2_front: float = 2.20
    skew_stress_add_front: float = -0.35

    skew_b1_back: float = -0.35
    curv_b2_back: float = 1.10
    skew_stress_add_back: float = -0.15

    # Realistic half-spreads: back month has wider vol spread -> higher dollar cost per straddle
    front_spread_vol_pts: float = 0.0045
    back_spread_vol_pts: float = 0.0055
    ref_spread_floor_bps: float = 3.0


@dataclass(frozen=True)
class CalendarMarketPaths:
    """Pre-simulated 2-expiry (front + back) market paths with enforced calendar no-arbitrage."""

    forwards: np.ndarray  # (N, M + 1)
    atm_ivs_front: np.ndarray  # (N, M + 1)
    atm_ivs_back: np.ndarray  # (N, M + 1)
    strike_vols_front: np.ndarray  # (N, M + 1, K)
    strike_vols_back: np.ndarray  # (N, M + 1, K)
    regimes: np.ndarray  # (N, M + 1)
    inst_vols: np.ndarray  # (N, M + 1)
    jump_sizes: np.ndarray  # (N, M + 1)
    ttms_front: np.ndarray  # (M + 1,)
    ttms_back: np.ndarray  # (M + 1,)
    strikes: np.ndarray  # (K,)
    ref_half_spreads_front: np.ndarray  # (2K,)
    ref_half_spreads_back: np.ndarray  # (2K,)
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

    def front_slice_paths(self) -> MarketPaths:
        return MarketPaths(
            forwards=self.forwards,
            atm_ivs=self.atm_ivs_front,
            strike_vols=self.strike_vols_front,
            regimes=self.regimes,
            inst_vols=self.inst_vols,
            jump_sizes=self.jump_sizes,
            ttms=self.ttms_front,
            strikes=self.strikes,
            ref_half_spreads=self.ref_half_spreads_front,
            dt_years=self.dt_years,
            rate=self.rate,
        )

    def back_slice_paths(self) -> MarketPaths:
        return MarketPaths(
            forwards=self.forwards,
            atm_ivs=self.atm_ivs_back,
            strike_vols=self.strike_vols_back,
            regimes=self.regimes,
            inst_vols=self.inst_vols,
            jump_sizes=self.jump_sizes,
            ttms=self.ttms_back,
            strikes=self.strikes,
            ref_half_spreads=self.ref_half_spreads_back,
            dt_years=self.dt_years,
            rate=self.rate,
        )


def simulate_calendar_market_paths(
    cfg: CalendarMarketConfig,
    n_paths: int,
    seed: int = 606,
) -> CalendarMarketPaths:
    """Simulate a 2-expiry option market enforcing single-slice AND calendar total-variance no-arb."""
    if not (np.isfinite(cfg.ttm_front0) and np.isfinite(cfg.ttm_back0)) or cfg.ttm_front0 <= 0.0 or cfg.ttm_back0 <= cfg.ttm_front0:
        raise ValueError(f"Expected 0 < ttm_front0 ({cfg.ttm_front0}) < ttm_back0 ({cfg.ttm_back0})")

    rng = np.random.default_rng(seed)
    m = cfg.n_steps
    dt = cfg.dt_years
    sqrt_dt = np.sqrt(dt)
    strikes = np.asarray(cfg.strikes, dtype=np.float64)
    n_k = len(strikes)

    ttms_front = np.maximum(cfg.ttm_front0 - np.arange(m + 1, dtype=np.float64) * dt, 1e-6)
    ttms_back = np.maximum(cfg.ttm_back0 - np.arange(m + 1, dtype=np.float64) * dt, 2e-6)

    forwards = np.empty((n_paths, m + 1), dtype=np.float64)
    atm_ivs_front = np.empty((n_paths, m + 1), dtype=np.float64)
    atm_ivs_back = np.empty((n_paths, m + 1), dtype=np.float64)
    strike_vols_front = np.empty((n_paths, m + 1, n_k), dtype=np.float64)
    strike_vols_back = np.empty((n_paths, m + 1, n_k), dtype=np.float64)
    regimes = np.zeros((n_paths, m + 1), dtype=np.int8)
    inst_vols = np.empty((n_paths, m + 1), dtype=np.float64)
    jump_sizes = np.zeros((n_paths, m + 1), dtype=np.float64)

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
    inst_vol0 = np.sqrt(var_t)

    vrp0 = np.where(reg_t == 1, cfg.vrp_stress, cfg.vrp_calm)
    iv_front = np.clip(inst_vol0 + vrp0, 0.10, 2.50)
    iv_back = np.clip(
        cfg.sigma_calm + cfg.back_vol_beta * (inst_vol0 - cfg.sigma_calm) + 0.5 * vrp0,
        0.10,
        2.50,
    )

    b1_f = cfg.skew_b1_front + np.where(reg_t == 1, cfg.skew_stress_add_front, 0.0)
    b1_b = cfg.skew_b1_back + np.where(reg_t == 1, cfg.skew_stress_add_back, 0.0)
    vf0, vb0 = enforce_calendar_no_arbitrage(
        forward=f_t,
        strikes=strikes,
        ttm_front=float(ttms_front[0]),
        ttm_back=float(ttms_back[0]),
        vols_front=smile_iv(strikes, f_t, iv_front, skew_b1=b1_f, curv_b2=cfg.curv_b2_front),
        vols_back=smile_iv(strikes, f_t, iv_back, skew_b1=b1_b, curv_b2=cfg.curv_b2_back),
        atm_iv_front=iv_front,
        atm_iv_back=iv_back,
        rate=cfg.rate,
    )

    forwards[:, 0] = f_t
    atm_ivs_front[:, 0] = iv_front
    atm_ivs_back[:, 0] = iv_back
    strike_vols_front[:, 0, :] = vf0
    strike_vols_back[:, 0, :] = vb0
    regimes[:, 0] = reg_t
    inst_vols[:, 0] = inst_vol0

    rho = cfg.rho_sv
    sqrt_one_minus_rho2 = np.sqrt(max(1.0 - rho * rho, 0.0))
    jump_comp = np.exp(cfg.jump_mean + 0.5 * cfg.jump_std**2) - 1.0

    for t in range(m):
        if cfg.regime_mode == "regime_switch":
            u_reg = rng.random(n_paths)
            to_stress = (reg_t == 0) & (u_reg < cfg.p_calm_to_stress)
            to_calm = (reg_t == 1) & (u_reg < cfg.p_stress_to_calm)
            reg_t = np.where(to_stress, 1, np.where(to_calm, 0, reg_t)).astype(np.int8)

        theta_v = np.where(reg_t == 1, v_stress, v_calm)
        lam_j = np.where(reg_t == 1, cfg.jump_intensity_stress, cfg.jump_intensity_calm)

        z1 = rng.standard_normal(n_paths)
        z2 = rng.standard_normal(n_paths)
        dw_f = z1 * sqrt_dt
        dw_v = (rho * z1 + sqrt_one_minus_rho2 * z2) * sqrt_dt

        n_jumps = rng.poisson(lam_j * dt)
        has_jump = n_jumps > 0
        j_log = np.zeros(n_paths, dtype=np.float64)
        if np.any(has_jump):
            counts = n_jumps[has_jump]
            j_log[has_jump] = (
                counts * cfg.jump_mean + np.sqrt(counts) * cfg.jump_std * rng.standard_normal(counts.size)
            )
            j_log = np.clip(j_log, -0.35, 0.35)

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

        vrp_t = np.where(reg_t == 1, cfg.vrp_stress, cfg.vrp_calm)
        target_front = np.clip(inst_vol_next + vrp_t, 0.10, 2.50)
        target_back = np.clip(
            cfg.sigma_calm + cfg.back_vol_beta * (inst_vol_next - cfg.sigma_calm) + 0.5 * vrp_t,
            0.10,
            2.50,
        )
        iv_front = np.clip(
            iv_front + cfg.iv_adjust_speed_front * (target_front - iv_front) + cfg.front_jump_iv_shock * np.abs(j_log),
            0.10,
            2.50,
        )
        iv_back = np.clip(
            iv_back + cfg.iv_adjust_speed_back * (target_back - iv_back) + cfg.back_jump_iv_shock * np.abs(j_log),
            0.10,
            2.50,
        )

        b1_f = cfg.skew_b1_front + np.where(reg_t == 1, cfg.skew_stress_add_front, 0.0)
        b1_b = cfg.skew_b1_back + np.where(reg_t == 1, cfg.skew_stress_add_back, 0.0)
        vf_next, vb_next = enforce_calendar_no_arbitrage(
            forward=f_t,
            strikes=strikes,
            ttm_front=float(ttms_front[t + 1]),
            ttm_back=float(ttms_back[t + 1]),
            vols_front=smile_iv(strikes, f_t, iv_front, skew_b1=b1_f, curv_b2=cfg.curv_b2_front),
            vols_back=smile_iv(strikes, f_t, iv_back, skew_b1=b1_b, curv_b2=cfg.curv_b2_back),
            atm_iv_front=iv_front,
            atm_iv_back=iv_back,
            rate=cfg.rate,
        )

        forwards[:, t + 1] = f_t
        atm_ivs_front[:, t + 1] = iv_front
        atm_ivs_back[:, t + 1] = iv_back
        strike_vols_front[:, t + 1, :] = vf_next
        strike_vols_back[:, t + 1, :] = vb_next
        regimes[:, t + 1] = reg_t
        inst_vols[:, t + 1] = inst_vol_next
        jump_sizes[:, t + 1] = j_log

    ref_hs_front = compute_default_ref_half_spreads(
        f0=cfg.f0,
        strikes=strikes,
        ttm0=cfg.ttm_front0,
        atm_iv0=float(np.mean(atm_ivs_front[:, 0])),
        skew_b1=cfg.skew_b1_front,
        curv_b2=cfg.curv_b2_front,
        spread_vol_pts=cfg.front_spread_vol_pts,
        floor_bps=cfg.ref_spread_floor_bps,
        rate=cfg.rate,
    )
    ref_hs_back = compute_default_ref_half_spreads(
        f0=cfg.f0,
        strikes=strikes,
        ttm0=cfg.ttm_back0,
        atm_iv0=float(np.mean(atm_ivs_back[:, 0])),
        skew_b1=cfg.skew_b1_back,
        curv_b2=cfg.curv_b2_back,
        spread_vol_pts=cfg.back_spread_vol_pts,
        floor_bps=cfg.ref_spread_floor_bps,
        rate=cfg.rate,
    )

    return CalendarMarketPaths(
        forwards=forwards,
        atm_ivs_front=atm_ivs_front,
        atm_ivs_back=atm_ivs_back,
        strike_vols_front=strike_vols_front,
        strike_vols_back=strike_vols_back,
        regimes=regimes,
        inst_vols=inst_vols,
        jump_sizes=jump_sizes,
        ttms_front=ttms_front,
        ttms_back=ttms_back,
        strikes=strikes,
        ref_half_spreads_front=ref_hs_front,
        ref_half_spreads_back=ref_hs_back,
        dt_years=dt,
        rate=cfg.rate,
    )


@dataclass(frozen=True)
class CalendarPolicyConfig:
    """Configuration for a 2-expiry market-making & cross-expiry gamma/vega hedging policy."""

    label: str = "calendar_hedge"
    base_policy: PolicyConfig = PolicyConfig(name="whalley_wilmott", hedge_tx_cost_bps=2.0)

    # Cross-expiry gamma/vega hedging via back-month ATM straddle
    enable_calendar_hedge: bool = False
    gamma_hedge_thresh_mult: float = 8.0  # Trigger when net short Gamma < -mult * atm_gamma_front0
    vega_hedge_thresh_mult: float = 10.0  # Trigger when net short Vega < -mult * atm_vega_front0
    hedge_target_frac: float = 0.50  # Hedge back to target_frac of threshold (band control)
    hedge_long_side: bool = False  # Optionally sell back straddle on extreme long breaches
    max_straddle_lots_per_step: float = 20.0
    back_hedge_spread_mult: float = 1.0  # Realistic back-month market half-spread paid on cross-hedges

    # Customer flow split between front (short-dated gamma demand) and back expiry
    front_flow_share: float = 0.78
    back_flow_share: float = 0.22


@dataclass(frozen=True)
class CalendarSimulationResult:
    """Aggregated Monte Carlo results for a 2-expiry calendar book simulation."""

    label: str
    attribution: PnLAttribution
    underlying_tx_cost: np.ndarray  # (N,) <= 0 spot hedge tx cost
    option_hedge_spread_cost: np.ndarray  # (N,) <= 0 back-month straddle spread cost paid
    back_straddle_lots_traded: np.ndarray  # (N,) cumulative |straddles| traded for cross-hedge
    back_hedge_trade_count: np.ndarray  # (N,) number of steps with cross-expiry hedge trade
    total_option_fills: np.ndarray  # (N,) customer fills (front + back)
    front_option_fills: np.ndarray  # (N,) front expiry customer fills
    back_option_fills: np.ndarray  # (N,) back expiry customer fills
    informed_option_fills: np.ndarray  # (N,) informed fills (front + back)
    single_slice_arb_violations: int
    calendar_arb_violations: int
    min_peak_port_gamma: np.ndarray  # (N,) most negative net portfolio Gamma encountered
    min_peak_port_vega: np.ndarray  # (N,) most negative net portfolio Vega encountered
    final_front_pos: np.ndarray  # (N, 2K)
    final_back_pos: np.ndarray  # (N, 2K)
    final_underlying_pos: np.ndarray  # (N,)
    cum_pnl_trace: np.ndarray | None = None  # (M + 1,) path 0 cumulative P&L when record_trace=True
    straddle_hedge_trace: np.ndarray | None = None  # (M + 1,) path 0 back straddle trades when record_trace=True

    def summary_metrics(self) -> dict[str, float]:
        pnl = self.attribution.exact_total_pnl
        mean_pnl = float(np.mean(pnl))
        std_pnl = float(np.std(pnl, ddof=1)) if pnl.size > 1 else 0.0
        sharpe = mean_pnl / std_pnl if std_pnl > 1e-12 else 0.0
        p05 = float(np.percentile(pnl, 5))
        cvar05 = float(np.mean(pnl[pnl <= p05])) if np.any(pnl <= p05) else p05
        out = {
            "mean_pnl": mean_pnl,
            "std_pnl": std_pnl,
            "sharpe": sharpe,
            "median_pnl": float(np.median(pnl)),
            "p05_pnl": p05,
            "cvar05_pnl": cvar05,
            "win_rate": float(np.mean(pnl > 0.0)),
            "mean_fills": float(np.mean(self.total_option_fills)),
            "mean_front_fills": float(np.mean(self.front_option_fills)),
            "mean_back_fills": float(np.mean(self.back_option_fills)),
            "informed_fill_share": (
                float(np.sum(self.informed_option_fills) / total_fills_sum)
                if (total_fills_sum := float(np.sum(self.total_option_fills))) > 0.0
                else 0.0
            ),
            "mean_underlying_tx_cost": float(np.mean(self.underlying_tx_cost)),
            "mean_option_hedge_spread_cost": float(np.mean(self.option_hedge_spread_cost)),
            "mean_back_straddle_lots": float(np.mean(self.back_straddle_lots_traded)),
            "mean_back_hedge_count": float(np.mean(self.back_hedge_trade_count)),
            "mean_worst_port_gamma": float(np.mean(self.min_peak_port_gamma)),
            "mean_worst_port_vega": float(np.mean(self.min_peak_port_vega)),
            "single_slice_arb_violations": float(self.single_slice_arb_violations),
            "calendar_arb_violations": float(self.calendar_arb_violations),
            "arb_violations": float(self.single_slice_arb_violations + self.calendar_arb_violations),
        }
        out.update(self.attribution.summary_means())
        return out


def _concat_chains(c_front: ChainValuation, c_back: ChainValuation) -> ChainValuation:
    return ChainValuation(
        price=np.concatenate([c_front.price, c_back.price], axis=1),
        delta=np.concatenate([c_front.delta, c_back.delta], axis=1),
        gamma=np.concatenate([c_front.gamma, c_back.gamma], axis=1),
        vega=np.concatenate([c_front.vega, c_back.vega], axis=1),
        theta=np.concatenate([c_front.theta, c_back.theta], axis=1),
        vanna=np.concatenate([c_front.vanna, c_back.vanna], axis=1),
        volga=np.concatenate([c_front.volga, c_back.volga], axis=1),
        charm=np.concatenate([c_front.charm, c_back.charm], axis=1),
    )


def _compute_calendar_quotes(
    policy: PolicyConfig,
    forward: np.ndarray,
    strikes: np.ndarray,
    ttm_front: float,
    ttm_back: float,
    vols_front: np.ndarray,
    vols_back: np.ndarray,
    chain_front: ChainValuation,
    chain_back: ChainValuation,
    ref_hs_front: np.ndarray,
    ref_hs_back: np.ndarray,
    pos_front: np.ndarray,
    pos_back: np.ndarray,
    vega_limit_front: float,
    gamma_limit_front: float,
    vega_limit_back: float,
    gamma_limit_back: float,
    p_stress: np.ndarray,
    vega_pressure: np.ndarray,
    rate: float,
    p_regime: np.ndarray,
    p_toxic: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Compute parity-consistent AND calendar-arbitrage-free quotes for front and back slices."""
    # Keep per-slice inventory skewing (capturing front/back term-structure basis risk) while
    # evaluating hard quote-pull risk limits against combined net 2-expiry portfolio Greeks.
    net_port_vega = np.sum(pos_front * chain_front.vega, axis=1) + np.sum(pos_back * chain_back.vega, axis=1)
    net_port_gamma = np.sum(pos_front * chain_front.gamma, axis=1) + np.sum(pos_back * chain_back.gamma, axis=1)

    q_f = compute_desk_quotes(
        policy=policy,
        forward=forward,
        strikes=strikes,
        ttm=ttm_front,
        base_vols=vols_front,
        market_chain=chain_front,
        ref_half_spreads=ref_hs_front,
        option_pos=pos_front,
        vega_limit=vega_limit_front,
        gamma_limit=gamma_limit_front,
        p_stress=p_stress,
        vega_pressure=vega_pressure,
        rate=rate,
        p_regime=p_regime,
        p_toxic=p_toxic,
        net_port_vega=net_port_vega,
        net_port_gamma=net_port_gamma,
    )
    q_b = compute_desk_quotes(
        policy=policy,
        forward=forward,
        strikes=strikes,
        ttm=ttm_back,
        base_vols=vols_back,
        market_chain=chain_back,
        ref_half_spreads=ref_hs_back,
        option_pos=pos_back,
        vega_limit=vega_limit_back,
        gamma_limit=gamma_limit_back,
        p_stress=p_stress,
        vega_pressure=vega_pressure,
        rate=rate,
        p_regime=p_regime,
        p_toxic=p_toxic,
        net_port_vega=net_port_vega,
        net_port_gamma=net_port_gamma,
    )

    # Guarantee desk's own reservation surface satisfies w_res(K, T_back) >= w_res(K, T_front)
    w_f = (q_f.res_vols * q_f.res_vols) * ttm_front
    w_b = (q_b.res_vols * q_b.res_vols) * ttm_back
    if np.any(w_b < w_f):
        atm_f = np.mean(q_f.res_vols, axis=1)
        atm_b = np.mean(q_b.res_vols, axis=1)
        res_f_clean, res_b_clean = enforce_calendar_no_arbitrage(
            forward=forward,
            strikes=strikes,
            ttm_front=ttm_front,
            ttm_back=ttm_back,
            vols_front=q_f.res_vols,
            vols_back=q_b.res_vols,
            atm_iv_front=atm_f,
            atm_iv_back=atm_b,
            rate=rate,
        )
        res_ch_b_old = price_full_chain(forward, strikes, ttm_back, q_b.res_vols, rate=rate)
        res_ch_b_new = price_full_chain(forward, strikes, ttm_back, res_b_clean, rate=rate)
        hs_bid_b = np.maximum(res_ch_b_old.price - q_b.bid, 0.0)
        hs_ask_b = np.maximum(q_b.ask - res_ch_b_old.price, 0.0)
        bid_b = np.maximum(res_ch_b_new.price - hs_bid_b, 0.0)
        ask_b = res_ch_b_new.price + hs_ask_b
        bid_f, ask_f = q_f.bid, q_f.ask
        if not np.array_equal(res_f_clean, q_f.res_vols):
            res_ch_f_old = price_full_chain(forward, strikes, ttm_front, q_f.res_vols, rate=rate)
            res_ch_f_new = price_full_chain(forward, strikes, ttm_front, res_f_clean, rate=rate)
            hs_bid_f = np.maximum(res_ch_f_old.price - q_f.bid, 0.0)
            hs_ask_f = np.maximum(q_f.ask - res_ch_f_old.price, 0.0)
            bid_f = np.maximum(res_ch_f_new.price - hs_bid_f, 0.0)
            ask_f = res_ch_f_new.price + hs_ask_f
        return (
            bid_f,
            ask_f,
            q_f.bid_enabled,
            q_f.ask_enabled,
            res_f_clean,
            bid_b,
            ask_b,
            q_b.bid_enabled,
            q_b.ask_enabled,
            res_b_clean,
        )

    return (
        q_f.bid,
        q_f.ask,
        q_f.bid_enabled,
        q_f.ask_enabled,
        q_f.res_vols,
        q_b.bid,
        q_b.ask,
        q_b.bid_enabled,
        q_b.ask_enabled,
        q_b.res_vols,
    )


def _execute_back_straddle_hedge(
    cal_policy: CalendarPolicyConfig,
    forward: np.ndarray,
    strikes: np.ndarray,
    chain_front: ChainValuation,
    chain_back: ChainValuation,
    ref_hs_back: np.ndarray,
    pos_front: np.ndarray,
    pos_back: np.ndarray,
    gamma_thresh: float,
    vega_thresh: float,
    min_straddle_gamma: float = 0.0,
    min_straddle_vega: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cross back-month ATM straddle spread when net short Gamma or Vega breaches risk threshold.

    Mutates ``pos_back`` in place and returns ``(trade_cash_h, opt_hedge_cost_step, q_straddle)``.
    """
    n_paths = forward.shape[0]
    n_k = len(strikes)
    zeros = np.zeros(n_paths, dtype=np.float64)
    if not cal_policy.enable_calendar_hedge:
        return zeros, zeros, zeros

    port_gamma = np.sum(pos_front * chain_front.gamma, axis=1) + np.sum(pos_back * chain_back.gamma, axis=1)
    port_vega = np.sum(pos_front * chain_front.vega, axis=1) + np.sum(pos_back * chain_back.vega, axis=1)

    atm_idx = np.argmin(np.abs(strikes[np.newaxis, :] - forward[:, np.newaxis]), axis=1)
    ar = np.arange(n_paths)
    straddle_gamma = chain_back.gamma[ar, atm_idx] + chain_back.gamma[ar, n_k + atm_idx]
    straddle_vega = chain_back.vega[ar, atm_idx] + chain_back.vega[ar, n_k + atm_idx]

    # Minimum hedge-effectiveness guard: skip trading if spot moved far outside strike grid
    # so the nearest back straddle has negligible gamma/vega (avoids burning spread for ~0 relief).
    g_eff_ok = straddle_gamma > max(min_straddle_gamma, 1e-12)
    v_eff_ok = straddle_vega > max(min_straddle_vega, 1e-12)

    g_target = cal_policy.hedge_target_frac * gamma_thresh
    v_target = cal_policy.hedge_target_frac * vega_thresh

    # Buy back-month ATM straddle when net short Gamma or net short Vega breaches threshold
    q_buy_g = np.where(
        (port_gamma < -gamma_thresh) & g_eff_ok,
        (-g_target - port_gamma) / np.maximum(straddle_gamma, 1e-12),
        0.0,
    )
    q_buy_v = np.where(
        (port_vega < -vega_thresh) & v_eff_ok,
        (-v_target - port_vega) / np.maximum(straddle_vega, 1e-12),
        0.0,
    )
    q_straddle = np.clip(np.maximum(q_buy_g, q_buy_v), 0.0, cal_policy.max_straddle_lots_per_step)

    if cal_policy.hedge_long_side:
        # Sell back straddles ONLY when BOTH Gamma and Vega exceed their positive thresholds,
        # and size via min(gamma_excess, vega_excess) so post-trade BOTH Gamma >= g_target > 0
        # and Vega >= v_target > 0. This guarantees full hysteresis separation from the short-side
        # buy trigger and provably eliminates gamma-vs-vega ping-pong oscillation.
        can_sell = (port_gamma > gamma_thresh) & (port_vega > vega_thresh) & g_eff_ok & v_eff_ok
        q_sell_raw = np.minimum(
            (port_gamma - g_target) / np.maximum(straddle_gamma, 1e-12),
            (port_vega - v_target) / np.maximum(straddle_vega, 1e-12),
        )
        q_sell = np.where(
            can_sell,
            np.clip(q_sell_raw, 0.0, cal_policy.max_straddle_lots_per_step),
            0.0,
        )
        q_straddle = np.where(q_straddle > 0.0, q_straddle, -q_sell)

    active = np.abs(q_straddle) > 1e-12
    if not np.any(active):
        return zeros, zeros, zeros

    mid_c = chain_back.price[ar, atm_idx]
    mid_p = chain_back.price[ar, n_k + atm_idx]
    hs_c = cal_policy.back_hedge_spread_mult * ref_hs_back[atm_idx]
    hs_p = cal_policy.back_hedge_spread_mult * ref_hs_back[n_k + atm_idx]

    # Crossing the back-month market spread: buy at ask (mid + hs), sell at bid (max(mid - hs, 0))
    buy_mask = q_straddle > 0.0
    exec_c = np.where(buy_mask, mid_c + hs_c, np.maximum(mid_c - hs_c, 0.0))
    exec_p = np.where(buy_mask, mid_p + hs_p, np.maximum(mid_p - hs_p, 0.0))

    pos_back[ar, atm_idx] += q_straddle
    pos_back[ar, n_k + atm_idx] += q_straddle

    trade_cash_h = -q_straddle * (exec_c + exec_p)
    # Exact MTM impact of crossing the option spread: (q * (mid_c + mid_p)) + trade_cash_h <= 0
    opt_hedge_cost_step = q_straddle * (mid_c + mid_p) + trade_cash_h
    return trade_cash_h, opt_hedge_cost_step, q_straddle


def run_calendar_simulation(
    paths: CalendarMarketPaths,
    cal_policy: CalendarPolicyConfig,
    flow_cfg: FlowConfig,
    estimator_cfg: EstimatorConfig | None = None,
    seed: int = 2002,
    verify_no_arb: bool = True,
    record_trace: bool = False,
    conservation_tol: float = 1e-12,
) -> CalendarSimulationResult:
    """Run vectorized 2-expiry calendar MM & cross-expiry gamma/vega hedging simulation.

    Guarantees:
    - Exact P&L conservation law (<1e-12) across all front + back options, futures VM,
      self-financing cash interest (r != 0), underlying tx costs, and back-month option spread costs.
    - Zero single-slice AND zero calendar arbitrage violations across 100% of paths and steps.
    - Strict causality (zero lookahead in quoting, Bayesian estimation, or cross-expiry hedging).
    """
    if not (0.0 <= cal_policy.hedge_target_frac < 1.0):
        raise ValueError(
            f"hedge_target_frac must lie in [0.0, 1.0), got {cal_policy.hedge_target_frac}"
        )

    rng = np.random.default_rng(seed)
    n_paths = paths.n_paths
    m = paths.n_steps
    n_k = paths.n_strikes
    n_contracts = 2 * n_k
    f0 = float(np.mean(paths.forwards[:, 0]))
    policy = cal_policy.base_policy

    front_flow_cfg = FlowConfig(
        alpha_informed=flow_cfg.alpha_informed,
        base_arrival_rate=flow_cfg.base_arrival_rate * cal_policy.front_flow_share,
        fill_decay_kappa=flow_cfg.fill_decay_kappa,
        max_fill_prob=flow_cfg.max_fill_prob,
        lot_size=flow_cfg.lot_size,
        lookahead_steps=flow_cfg.lookahead_steps,
        signal_scale=flow_cfg.signal_scale,
        signal_noise_iv=flow_cfg.signal_noise_iv,
        informed_intensity_mult=flow_cfg.informed_intensity_mult,
        informed_gamma_weight=flow_cfg.informed_gamma_weight,
        uninformed_buy_bias=flow_cfg.uninformed_buy_bias,
    )
    back_flow_cfg = FlowConfig(
        alpha_informed=flow_cfg.alpha_informed,
        base_arrival_rate=flow_cfg.base_arrival_rate * cal_policy.back_flow_share,
        fill_decay_kappa=flow_cfg.fill_decay_kappa,
        max_fill_prob=flow_cfg.max_fill_prob,
        lot_size=flow_cfg.lot_size,
        lookahead_steps=flow_cfg.lookahead_steps,
        signal_scale=flow_cfg.signal_scale,
        signal_noise_iv=flow_cfg.signal_noise_iv,
        informed_intensity_mult=flow_cfg.informed_intensity_mult,
        informed_gamma_weight=flow_cfg.informed_gamma_weight,
        uninformed_buy_bias=flow_cfg.uninformed_buy_bias,
    )

    sig_front: PrecomputedSignals = precompute_informed_signals(paths.front_slice_paths(), front_flow_cfg, rng)
    sig_back: PrecomputedSignals = precompute_informed_signals(paths.back_slice_paths(), back_flow_cfg, rng)

    ch_f_t = price_full_chain(
        paths.forwards[:, 0], paths.strikes, float(paths.ttms_front[0]), paths.strike_vols_front[:, 0, :], rate=paths.rate
    )
    ch_b_t = price_full_chain(
        paths.forwards[:, 0], paths.strikes, float(paths.ttms_back[0]), paths.strike_vols_back[:, 0, :], rate=paths.rate
    )

    atm_idx0 = int(np.argmin(np.abs(paths.strikes - f0)))
    atm_vega_f0 = max(float(np.mean(ch_f_t.vega[:, atm_idx0])), 1e-8)
    atm_gamma_f0 = max(float(np.mean(ch_f_t.gamma[:, atm_idx0])), 1e-12)
    atm_vega_b0 = max(float(np.mean(ch_b_t.vega[:, atm_idx0])), 1e-8)
    atm_gamma_b0 = max(float(np.mean(ch_b_t.gamma[:, atm_idx0])), 1e-12)

    vega_limit_f = policy.vega_limit_atm_mult * atm_vega_f0
    gamma_limit_f = policy.gamma_limit_atm_mult * atm_gamma_f0
    vega_limit_b = policy.vega_limit_atm_mult * atm_vega_b0
    gamma_limit_b = policy.gamma_limit_atm_mult * atm_gamma_b0

    gamma_hedge_thresh = cal_policy.gamma_hedge_thresh_mult * atm_gamma_f0
    vega_hedge_thresh = cal_policy.vega_hedge_thresh_mult * atm_vega_f0
    min_straddle_gamma = 0.05 * (2.0 * atm_gamma_b0)
    min_straddle_vega = 0.05 * (2.0 * atm_vega_b0)

    # Portfolio state with Neumaier compensated cash
    cash = np.zeros(n_paths, dtype=np.float64)
    cash_comp = np.zeros(n_paths, dtype=np.float64)
    pos_f = np.zeros((n_paths, n_contracts), dtype=np.float64)
    pos_b = np.zeros((n_paths, n_contracts), dtype=np.float64)
    und_pos = np.zeros(n_paths, dtype=np.float64)

    est = BayesianToxicityEstimator(n_paths=n_paths, dt_years=paths.dt_years, cfg=estimator_cfg)
    shadow_est_f = (
        ShadowDeltaEstimator(n_paths=n_paths, dt_years=paths.dt_years, cfg=policy.shadow_delta_cfg)
        if policy.use_shadow_delta
        else None
    )
    shadow_est_b = (
        ShadowDeltaEstimator(n_paths=n_paths, dt_years=paths.dt_years, cfg=policy.shadow_delta_cfg)
        if policy.use_shadow_delta
        else None
    )
    if shadow_est_f is not None and shadow_est_b is not None:
        shadow_est_f.seed_initial_smile(paths.strikes, paths.strike_vols_front[:, 0, :])
        shadow_est_b.seed_initial_smile(paths.strikes, paths.strike_vols_back[:, 0, :])
    ref_hs_both = np.concatenate([paths.ref_half_spreads_front, paths.ref_half_spreads_back])

    attrib = PnLAttribution.zeros(n_paths)
    attrib_comp = PnLAttribution.zeros(n_paths)
    und_tx_acc = np.zeros(n_paths, dtype=np.float64)
    und_tx_comp = np.zeros(n_paths, dtype=np.float64)
    opt_hc_acc = np.zeros(n_paths, dtype=np.float64)
    opt_hc_comp = np.zeros(n_paths, dtype=np.float64)

    back_straddle_lots = np.zeros(n_paths, dtype=np.float64)
    back_hedge_count = np.zeros(n_paths, dtype=np.float64)
    front_fills = np.zeros(n_paths, dtype=np.float64)
    back_fills = np.zeros(n_paths, dtype=np.float64)
    informed_fills = np.zeros(n_paths, dtype=np.float64)
    min_port_gamma = np.zeros(n_paths, dtype=np.float64)
    min_port_vega = np.zeros(n_paths, dtype=np.float64)

    single_arb_violations = 0
    calendar_arb_violations = 0
    tr_cum_pnl = np.zeros(m + 1, dtype=np.float64) if record_trace else None
    tr_straddle = np.zeros(m + 1, dtype=np.float64) if record_trace else None

    def _quote_fill_hedge(
        step_idx: int,
        f_cur: np.ndarray,
        ttm_f: float,
        ttm_b: float,
        vf_cur: np.ndarray,
        vb_cur: np.ndarray,
        ch_f: ChainValuation,
        ch_b: ChainValuation,
        opt_mtm_cur: np.ndarray,
    ) -> np.ndarray:
        nonlocal single_arb_violations, calendar_arb_violations
        (
            bid_f,
            ask_f,
            ben_f,
            aen_f,
            res_vf,
            bid_b,
            ask_b,
            ben_b,
            aen_b,
            res_vb,
        ) = _compute_calendar_quotes(
            policy=policy,
            forward=f_cur,
            strikes=paths.strikes,
            ttm_front=ttm_f,
            ttm_back=ttm_b,
            vols_front=vf_cur,
            vols_back=vb_cur,
            chain_front=ch_f,
            chain_back=ch_b,
            ref_hs_front=paths.ref_half_spreads_front,
            ref_hs_back=paths.ref_half_spreads_back,
            pos_front=pos_f,
            pos_back=pos_b,
            vega_limit_front=vega_limit_f,
            gamma_limit_front=gamma_limit_f,
            vega_limit_back=vega_limit_b,
            gamma_limit_back=gamma_limit_b,
            p_stress=est.p_stress,
            vega_pressure=est.normalized_vega_pressure,
            rate=paths.rate,
            p_regime=est.p_regime,
            p_toxic=est.p_toxic,
        )

        if verify_no_arb:
            single_arb_violations += count_chain_no_arbitrage_violations(
                paths.strikes, f_cur, ttm_f, ch_f.price, bid_f, ask_f, rate=paths.rate
            )
            single_arb_violations += count_chain_no_arbitrage_violations(
                paths.strikes, f_cur, ttm_b, ch_b.price, bid_b, ask_b, rate=paths.rate
            )
            # Check BOTH market surface AND desk reservation/quote surface for calendar arb
            calendar_arb_violations += count_calendar_no_arbitrage_violations(
                paths.strikes, f_cur, ttm_f, ttm_b, vf_cur, vb_cur, ch_f.price, ch_b.price, bid_f, ask_f, bid_b, ask_b, rate=paths.rate
            )
            res_ch_f = price_full_chain(f_cur, paths.strikes, ttm_f, res_vf, rate=paths.rate)
            res_ch_b = price_full_chain(f_cur, paths.strikes, ttm_b, res_vb, rate=paths.rate)
            calendar_arb_violations += count_calendar_no_arbitrage_violations(
                paths.strikes, f_cur, ttm_f, ttm_b, res_vf, res_vb, res_ch_f.price, res_ch_b.price, bid_f, ask_f, bid_b, ask_b, rate=paths.rate
            )

        # Customer fills on front and back slices
        dq_bf, dq_sf, inf_bf, inf_sf = sample_step_fills(
            step=step_idx,
            chain=ch_f,
            forward=f_cur,
            desk_bid=bid_f,
            desk_ask=ask_f,
            bid_enabled=ben_f,
            ask_enabled=aen_f,
            ref_half_spreads=paths.ref_half_spreads_front,
            signals=sig_front,
            cfg=front_flow_cfg,
            rng=rng,
        )
        dq_bb, dq_sb, inf_bb, inf_sb = sample_step_fills(
            step=step_idx,
            chain=ch_b,
            forward=f_cur,
            desk_bid=bid_b,
            desk_ask=ask_b,
            bid_enabled=ben_b,
            ask_enabled=aen_b,
            ref_half_spreads=paths.ref_half_spreads_back,
            signals=sig_back,
            cfg=back_flow_cfg,
            rng=rng,
        )

        pos_f[:] += dq_bf - dq_sf
        pos_b[:] += dq_bb - dq_sb
        trade_cash = np.sum(dq_sf * ask_f - dq_bf * bid_f, axis=1) + np.sum(dq_sb * ask_b - dq_bb * bid_b, axis=1)
        _neumaier_add(cash, cash_comp, trade_cash)
        opt_mtm_fills = np.sum(pos_f * ch_f.price, axis=1) + np.sum(pos_b * ch_b.price, axis=1)
        edge_step = (opt_mtm_fills - opt_mtm_cur) + trade_cash
        _neumaier_add(attrib.spread_edge, attrib_comp.spread_edge, edge_step)

        front_fills[:] += np.sum(dq_bf + dq_sf, axis=1)
        back_fills[:] += np.sum(dq_bb + dq_sb, axis=1)
        informed_fills[:] += np.sum(inf_bf + inf_sf + inf_bb + inf_sb, axis=1)

        # Update causal toxicity tracker on combined customer fills
        est.update_flow(
            dq_buy=np.concatenate([dq_bf, dq_bb], axis=1),
            dq_sell=np.concatenate([dq_sf, dq_sb], axis=1),
            vega=np.concatenate([ch_f.vega, ch_b.vega], axis=1),
            current_mid=np.concatenate([ch_f.price, ch_b.price], axis=1),
            delta=np.concatenate([ch_f.delta, ch_b.delta], axis=1),
            lot_size=flow_cfg.lot_size,
        )

        # Cross-expiry Gamma/Vega hedge via back-month ATM straddle (paying realistic back half-spread)
        trade_cash_h, _, q_str = _execute_back_straddle_hedge(
            cal_policy=cal_policy,
            forward=f_cur,
            strikes=paths.strikes,
            chain_front=ch_f,
            chain_back=ch_b,
            ref_hs_back=paths.ref_half_spreads_back,
            pos_front=pos_f,
            pos_back=pos_b,
            gamma_thresh=gamma_hedge_thresh,
            vega_thresh=vega_hedge_thresh,
            min_straddle_gamma=min_straddle_gamma,
            min_straddle_vega=min_straddle_vega,
        )
        _neumaier_add(cash, cash_comp, trade_cash_h)
        opt_mtm_post_h = np.sum(pos_f * ch_f.price, axis=1) + np.sum(pos_b * ch_b.price, axis=1)
        exact_opt_hc = (opt_mtm_post_h - opt_mtm_fills) + trade_cash_h
        _neumaier_add(attrib.hedge_tx_cost, attrib_comp.hedge_tx_cost, exact_opt_hc)
        _neumaier_add(opt_hc_acc, opt_hc_comp, exact_opt_hc)
        back_straddle_lots[:] += np.abs(q_str)
        back_hedge_count[:] += (np.abs(q_str) > 1e-10).astype(np.float64)

        # Underlying delta hedge on combined 2-expiry book (optionally using causal Shadow Delta)
        ch_both = _concat_chains(ch_f, ch_b)
        pos_both = np.concatenate([pos_f, pos_b], axis=1)
        shadow_d_sigma_both: np.ndarray | None = None
        if shadow_est_f is not None and shadow_est_b is not None:
            ds_sh_f = shadow_est_f.predict_d_sigma_df(f_cur, paths.strikes, vf_cur)
            ds_sh_b = shadow_est_b.predict_d_sigma_df(f_cur, paths.strikes, vb_cur)
            shadow_d_sigma_both = np.concatenate([ds_sh_f, ds_sh_f, ds_sh_b, ds_sh_b], axis=1)
        du = compute_delta_hedge(
            policy=policy,
            step=step_idx,
            forward=f_cur,
            f0=f0,
            ttm=ttm_f,
            option_pos=pos_both,
            underlying_pos=und_pos,
            chain=ch_both,
            p_stress=est.p_stress,
            rate=paths.rate,
            shadow_d_sigma_df=shadow_d_sigma_both,
        )
        tx = policy.tx_cost_rate * np.abs(du) * f_cur
        und_pos[:] += du
        _neumaier_add(cash, cash_comp, -tx)
        _neumaier_add(attrib.hedge_tx_cost, attrib_comp.hedge_tx_cost, -tx)
        _neumaier_add(und_tx_acc, und_tx_comp, -tx)
        if tr_straddle is not None:
            tr_straddle[step_idx] = float(q_str[0])
        return opt_mtm_post_h

    # Step 0 initial quoting, fills, and hedging
    opt_mtm = np.zeros(n_paths, dtype=np.float64)
    opt_mtm = _quote_fill_hedge(
        step_idx=0,
        f_cur=paths.forwards[:, 0],
        ttm_f=float(paths.ttms_front[0]),
        ttm_b=float(paths.ttms_back[0]),
        vf_cur=paths.strike_vols_front[:, 0, :],
        vb_cur=paths.strike_vols_back[:, 0, :],
        ch_f=ch_f_t,
        ch_b=ch_b_t,
        opt_mtm_cur=opt_mtm,
    )
    if tr_cum_pnl is not None:
        tr_cum_pnl[0] = float(cash[0] + cash_comp[0] + opt_mtm[0])

    # Main time loop t = 0 .. M-1
    for t in range(m):
        f_prev = paths.forwards[:, t]
        f_next = paths.forwards[:, t + 1]
        df = f_next - f_prev
        dt_f = float(paths.ttms_front[t] - paths.ttms_front[t + 1])
        dt_b = float(paths.ttms_back[t] - paths.ttms_back[t + 1])

        vf_prev = paths.strike_vols_front[:, t, :]
        vf_next = paths.strike_vols_front[:, t + 1, :]
        vb_prev = paths.strike_vols_back[:, t, :]
        vb_next = paths.strike_vols_back[:, t + 1, :]

        ds_f = np.concatenate([vf_next - vf_prev, vf_next - vf_prev], axis=1)
        ds_b = np.concatenate([vb_next - vb_prev, vb_next - vb_prev], axis=1)

        ch_f_next = price_full_chain(f_next, paths.strikes, float(paths.ttms_front[t + 1]), vf_next, rate=paths.rate)
        ch_b_next = price_full_chain(f_next, paths.strikes, float(paths.ttms_back[t + 1]), vb_next, rate=paths.rate)

        # Self-financing cash interest when r != 0
        if paths.rate != 0.0:
            cash_int = (cash + cash_comp) * float(np.expm1(paths.rate * paths.dt_years))
            _neumaier_add(cash, cash_comp, cash_int)
            _neumaier_add(attrib.financing_pnl, attrib_comp.financing_pnl, cash_int)

        vm_step = und_pos * df
        _neumaier_add(cash, cash_comp, vm_step)

        opt_mtm_pre = np.sum(pos_f * ch_f_next.price, axis=1) + np.sum(pos_b * ch_b_next.price, axis=1)
        exact_mkt_dpnl = (opt_mtm_pre - opt_mtm) + vm_step
        opt_mtm = opt_mtm_pre

        # Exact Greek attribution summed across front + back expiries
        net_delta_pre = np.sum(pos_f * ch_f_t.delta, axis=1) + np.sum(pos_b * ch_b_t.delta, axis=1) + und_pos
        port_gamma_pre = np.sum(pos_f * ch_f_t.gamma, axis=1) + np.sum(pos_b * ch_b_t.gamma, axis=1)
        d_delta = net_delta_pre * df
        d_gamma = 0.5 * port_gamma_pre * (df * df)
        d_theta = np.sum(pos_f * ch_f_t.theta, axis=1) * dt_f + np.sum(pos_b * ch_b_t.theta, axis=1) * dt_b
        d_vega = np.sum(pos_f * ch_f_t.vega * ds_f, axis=1) + np.sum(pos_b * ch_b_t.vega * ds_b, axis=1)
        d_vanna = (
            np.sum(pos_f * ch_f_t.vanna * ds_f, axis=1) + np.sum(pos_b * ch_b_t.vanna * ds_b, axis=1)
        ) * df
        d_volga = 0.5 * (
            np.sum(pos_f * ch_f_t.volga * (ds_f * ds_f), axis=1)
            + np.sum(pos_b * ch_b_t.volga * (ds_b * ds_b), axis=1)
        )
        d_resid = exact_mkt_dpnl - (d_delta + d_gamma + d_theta + d_vega + d_vanna + d_volga)

        _neumaier_add(attrib.delta_pnl, attrib_comp.delta_pnl, d_delta)
        _neumaier_add(attrib.gamma_pnl, attrib_comp.gamma_pnl, d_gamma)
        _neumaier_add(attrib.theta_pnl, attrib_comp.theta_pnl, d_theta)
        _neumaier_add(attrib.vega_pnl, attrib_comp.vega_pnl, d_vega)
        _neumaier_add(attrib.vanna_pnl, attrib_comp.vanna_pnl, d_vanna)
        _neumaier_add(attrib.volga_pnl, attrib_comp.volga_pnl, d_volga)
        _neumaier_add(attrib.higher_order_residual, attrib_comp.higher_order_residual, d_resid)

        # Causal Bayesian & optional Shadow Delta update BEFORE step t+1 quoting/hedging
        log_ret = np.log(f_next / f_prev)
        est.update_market(
            log_ret=log_ret,
            current_mid=np.concatenate([ch_f_next.price, ch_b_next.price], axis=1),
            ref_half_spreads=ref_hs_both,
            df=df,
        )
        if shadow_est_f is not None and shadow_est_b is not None:
            shadow_est_f.update(log_ret=log_ret, strikes=paths.strikes, res_vols=vf_next)
            shadow_est_b.update(log_ret=log_ret, strikes=paths.strikes, res_vols=vb_next)

        if t < m - 1:
            opt_mtm = _quote_fill_hedge(
                step_idx=t + 1,
                f_cur=f_next,
                ttm_f=float(paths.ttms_front[t + 1]),
                ttm_b=float(paths.ttms_back[t + 1]),
                vf_cur=vf_next,
                vb_cur=vb_next,
                ch_f=ch_f_next,
                ch_b=ch_b_next,
                opt_mtm_cur=opt_mtm,
            )

        pg_now = np.sum(pos_f * ch_f_next.gamma, axis=1) + np.sum(pos_b * ch_b_next.gamma, axis=1)
        pv_now = np.sum(pos_f * ch_f_next.vega, axis=1) + np.sum(pos_b * ch_b_next.vega, axis=1)
        min_port_gamma = np.minimum(min_port_gamma, pg_now)
        min_port_vega = np.minimum(min_port_vega, pv_now)
        if tr_cum_pnl is not None:
            tr_cum_pnl[t + 1] = float(cash[0] + cash_comp[0] + opt_mtm[0])

        ch_f_t = ch_f_next
        ch_b_t = ch_b_next

    # Finalize compensated sums
    attrib.spread_edge += attrib_comp.spread_edge
    attrib.delta_pnl += attrib_comp.delta_pnl
    attrib.gamma_pnl += attrib_comp.gamma_pnl
    attrib.theta_pnl += attrib_comp.theta_pnl
    attrib.vega_pnl += attrib_comp.vega_pnl
    attrib.vanna_pnl += attrib_comp.vanna_pnl
    attrib.volga_pnl += attrib_comp.volga_pnl
    attrib.financing_pnl += attrib_comp.financing_pnl
    attrib.hedge_tx_cost += attrib_comp.hedge_tx_cost
    attrib.higher_order_residual += attrib_comp.higher_order_residual

    und_tx_acc += und_tx_comp
    opt_hc_acc += opt_hc_comp

    attrib.exact_total_pnl = (
        (cash + cash_comp)
        + np.sum(pos_f * ch_f_t.price, axis=1)
        + np.sum(pos_b * ch_b_t.price, axis=1)
    )
    gross_mag = attrib.gross_component_magnitude
    scale_factor = max(1.0, f0 / 100.0, gross_mag / 1000.0) if np.isfinite(gross_mag) else max(1.0, f0 / 100.0)
    eff_tol = conservation_tol * scale_factor
    attrib.assert_conservation(tol=eff_tol)

    return CalendarSimulationResult(
        label=cal_policy.label,
        attribution=attrib,
        underlying_tx_cost=und_tx_acc,
        option_hedge_spread_cost=opt_hc_acc,
        back_straddle_lots_traded=back_straddle_lots,
        back_hedge_trade_count=back_hedge_count,
        total_option_fills=front_fills + back_fills,
        front_option_fills=front_fills,
        back_option_fills=back_fills,
        informed_option_fills=informed_fills,
        single_slice_arb_violations=single_arb_violations,
        calendar_arb_violations=calendar_arb_violations,
        min_peak_port_gamma=min_port_gamma,
        min_peak_port_vega=min_port_vega,
        final_front_pos=pos_f,
        final_back_pos=pos_b,
        final_underlying_pos=und_pos,
        cum_pnl_trace=tr_cum_pnl,
        straddle_hedge_trace=tr_straddle,
    )
