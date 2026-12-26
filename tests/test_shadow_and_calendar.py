"""Regression & invariant tests for Shadow Delta hedging (Exp 5) and Two-Expiry Calendar hedging (Exp 6)."""

from __future__ import annotations

import numpy as np
import pytest

from optmm.calendar import (
    CalendarMarketConfig,
    CalendarPolicyConfig,
    run_calendar_simulation,
    simulate_calendar_market_paths,
)
from optmm.engine import run_simulation
from optmm.estimator import EstimatorConfig, ShadowDeltaEstimator
from optmm.flow import FlowConfig
from optmm.market import MarketConfig, default_strikes, simulate_market_paths
from optmm.policies import PolicyConfig
from optmm.pricing import (
    compute_quoted_smile_slope,
    count_calendar_no_arbitrage_violations,
    count_chain_no_arbitrage_violations,
    enforce_calendar_no_arbitrage,
    price_full_chain,
    smile_iv,
)


def test_quoted_smile_slope_exact_on_quadratic_log_moneyness() -> None:
    """3-point non-uniform Lagrange slope matches analytical d(sigma)/d(ln K) to <1e-13."""
    strikes = default_strikes(100.0, n_strikes=9, span_pct=0.14)
    forwards = np.array([96.5, 100.0, 104.2])
    b1 = -0.62
    b2 = 2.15
    vols = smile_iv(strikes, forwards, atm_iv=0.52, skew_b1=b1, curv_b2=b2, min_iv=0.01, max_iv=5.0)
    num_slope = compute_quoted_smile_slope(strikes, vols)
    ana_slope = b1 + 2.0 * b2 * np.log(strikes[np.newaxis, :] / forwards[:, np.newaxis])
    assert np.max(np.abs(num_slope - ana_slope)) < 1e-13


def test_calendar_no_arbitrage_enforcement_and_detection() -> None:
    """Verify calendar total-variance inversion is caught and repaired with zero single-slice & calendar arb."""
    strikes = default_strikes(100.0, n_strikes=7, span_pct=0.12)
    f = np.array([100.0, 88.0, 114.0])
    t_front = 7.0 / 365.0
    t_back = 30.0 / 365.0

    # Inject severe front vol spike (1.60) vs calm back vol (0.55) -> w_front > w_back!
    atm_f = np.array([1.60, 1.50, 1.45])
    atm_b = np.array([0.55, 0.52, 0.50])
    vf_raw = smile_iv(strikes, f, atm_f, skew_b1=-0.7, curv_b2=2.5)
    vb_raw = smile_iv(strikes, f, atm_b, skew_b1=-0.3, curv_b2=1.0)

    for rate in (0.0, 0.05):
        ch_f_raw = price_full_chain(f, strikes, t_front, vf_raw, rate=rate)
        ch_b_raw = price_full_chain(f, strikes, t_back, vb_raw, rate=rate)
        assert (
            count_calendar_no_arbitrage_violations(
                strikes, f, t_front, t_back, vf_raw, vb_raw, ch_f_raw.price, ch_b_raw.price, rate=rate
            )
            == 3
        )

        vf, vb = enforce_calendar_no_arbitrage(f, strikes, t_front, t_back, vf_raw, vb_raw, atm_f, atm_b, rate=rate)
        ch_f = price_full_chain(f, strikes, t_front, vf, rate=rate)
        ch_b = price_full_chain(f, strikes, t_back, vb, rate=rate)
        hs_f = np.full_like(ch_f.price, 0.10)
        hs_b = np.full_like(ch_b.price, 0.20)
        bid_f, ask_f = np.maximum(ch_f.price - hs_f, 0.0), ch_f.price + hs_f
        bid_b, ask_b = np.maximum(ch_b.price - hs_b, 0.0), ch_b.price + hs_b

        assert count_chain_no_arbitrage_violations(strikes, f, t_front, ch_f.price, bid_f, ask_f, rate=rate) == 0
        assert count_chain_no_arbitrage_violations(strikes, f, t_back, ch_b.price, bid_b, ask_b, rate=rate) == 0
        assert (
            count_calendar_no_arbitrage_violations(
                strikes, f, t_front, t_back, vf, vb, ch_f.price, ch_b.price, bid_f, ask_f, bid_b, ask_b, rate=rate
            )
            == 0
        )


def test_shadow_delta_identifies_sticky_delta_vs_sticky_strike_causally() -> None:
    """ShadowDeltaEstimator identifies lambda_slide (->1 vs ->0) and negative leverage beta causally."""
    strikes = default_strikes(100.0, n_strikes=9, span_pct=0.12)
    for dyn, expect_slide_hi in (("sticky_delta", True), ("sticky_strike", False)):
        cfg = MarketConfig(
            strikes=strikes,
            f0=100.0,
            ttm0=14.0 / 365.0,
            n_steps=120,
            regime_mode="calm",
            sigma_calm=0.50,
            kappa_v=5.0,
            xi_v=1.80,
            rho_sv=-0.7,
            iv_adjust_speed=0.95,
            skew_b1=-0.60,
            curv_b2=2.0,
            smile_dynamics=dyn,  # type: ignore[arg-type]
        )
        paths = simulate_market_paths(cfg, n_paths=32, seed=42)
        est = ShadowDeltaEstimator(n_paths=32, dt_years=paths.dt_years)
        est.seed_initial_smile(strikes, paths.strike_vols[:, 0, :])
        for t in range(paths.n_steps):
            lr = np.log(paths.forwards[:, t + 1] / paths.forwards[:, t])
            est.update(lr, strikes, paths.strike_vols[:, t + 1, :])

        mean_slide = float(np.mean(est.lambda_slide))
        mean_beta = float(np.mean(est.beta_level))
        if expect_slide_hi:
            assert mean_slide > 0.90
        else:
            assert mean_slide < 0.10
        assert mean_beta < -0.80


@pytest.mark.parametrize("smile_dynamics", ["sticky_delta", "sticky_strike"])
def test_shadow_delta_strict_causality_no_future_leakage(smile_dynamics: str) -> None:
    """Mutating market states strictly after t=20 must leave Shadow Delta history bit-identical through t=20."""
    cfg = MarketConfig(
        strikes=default_strikes(100.0, 7, 0.12),
        n_steps=40,
        regime_mode="calm",
        kappa_v=5.0,
        xi_v=1.8,
        rho_sv=-0.7,
        iv_adjust_speed=0.95,
        skew_b1=-0.6,
        curv_b2=2.0,
        smile_dynamics=smile_dynamics,  # type: ignore[arg-type]
    )
    p1 = simulate_market_paths(cfg, n_paths=4, seed=71)
    f2 = p1.forwards.copy()
    iv2 = p1.atm_ivs.copy()
    sv2 = p1.strike_vols.copy()
    f2[:, 21:] *= 1.30
    iv2[:, 21:] *= 1.75
    sv2[:, 21:, :] *= 1.75

    p2 = type(p1)(
        forwards=f2,
        atm_ivs=iv2,
        strike_vols=sv2,
        regimes=p1.regimes.copy(),
        inst_vols=p1.inst_vols.copy(),
        jump_sizes=p1.jump_sizes.copy(),
        ttms=p1.ttms.copy(),
        strikes=p1.strikes.copy(),
        ref_half_spreads=p1.ref_half_spreads.copy(),
        dt_years=p1.dt_years,
        rate=p1.rate,
    )

    pol = PolicyConfig(name="whalley_wilmott", hedge_tx_cost_bps=2.0, use_shadow_delta=True)
    flow = FlowConfig(alpha_informed=0.0, uninformed_buy_bias=0.08)
    r1 = run_simulation(p1, pol, flow, seed=88, record_trace=True)
    r2 = run_simulation(p2, pol, flow, seed=88, record_trace=True)

    assert r1.trace is not None and r2.trace is not None
    assert r1.trace.shadow_beta_level is not None and r2.trace.shadow_beta_level is not None
    assert r1.trace.shadow_lambda_slide is not None and r2.trace.shadow_lambda_slide is not None
    assert r1.trace.net_shadow_delta is not None and r2.trace.net_shadow_delta is not None
    assert np.array_equal(r1.trace.cum_pnl[:21], r2.trace.cum_pnl[:21])
    assert np.array_equal(r1.trace.hedge_trades[:21], r2.trace.hedge_trades[:21])
    assert np.array_equal(r1.trace.shadow_beta_level[:21], r2.trace.shadow_beta_level[:21])
    assert np.array_equal(r1.trace.shadow_lambda_slide[:21], r2.trace.shadow_lambda_slide[:21])
    assert np.array_equal(r1.trace.net_shadow_delta[:21], r2.trace.net_shadow_delta[:21])


@pytest.mark.parametrize("smile_dynamics", ["sticky_delta", "sticky_strike"])
@pytest.mark.parametrize("pol_name", ["fixed_interval", "whalley_wilmott"])
def test_shadow_delta_conservation_no_arb_and_tracking_error_reduction(
    smile_dynamics: str,
    pol_name: str,
) -> None:
    """Under rho=-0.7 leverage, Shadow Delta preserves <1e-12 conservation, 0 arb, and cuts tracking error."""
    cfg = MarketConfig(
        strikes=default_strikes(100.0, 9, 0.12),
        f0=100.0,
        ttm0=14.0 / 365.0,
        n_steps=140,
        rate=0.04,
        regime_mode="calm",
        sigma_calm=0.50,
        kappa_v=5.0,
        xi_v=1.80,
        rho_sv=-0.7,
        iv_adjust_speed=0.95,
        skew_b1=-0.63,
        curv_b2=2.0,
        smile_dynamics=smile_dynamics,  # type: ignore[arg-type]
    )
    paths = simulate_market_paths(cfg, n_paths=96, seed=515)
    flow = FlowConfig(alpha_informed=0.05, uninformed_buy_bias=0.08)

    r_bs = run_simulation(
        paths,
        PolicyConfig(name=pol_name, hedge_tx_cost_bps=2.0, use_shadow_delta=False),  # type: ignore[arg-type]
        flow,
        seed=616,
        verify_quotes_no_arb=True,
    )
    r_sh = run_simulation(
        paths,
        PolicyConfig(name=pol_name, hedge_tx_cost_bps=2.0, use_shadow_delta=True),  # type: ignore[arg-type]
        flow,
        seed=616,
        verify_quotes_no_arb=True,
    )

    assert r_bs.attribution.max_conservation_error < 1e-12
    assert r_sh.attribution.max_conservation_error < 1e-12
    assert r_bs.arb_violations == 0
    assert r_sh.arb_violations == 0
    assert float(np.max(np.abs(r_sh.attribution.financing_pnl))) > 0.0
    assert r_sh.summary_metrics()["std_delta_vega_tx"] < r_bs.summary_metrics()["std_delta_vega_tx"]


@pytest.mark.parametrize("rate", [0.0, 0.05])
@pytest.mark.parametrize("base_name", ["fixed_interval", "whalley_wilmott", "full_desk"])
@pytest.mark.parametrize("enable_cal_hedge", [False, True])
def test_calendar_book_conservation_zero_arb_and_cost_accounting(
    rate: float,
    base_name: str,
    enable_cal_hedge: bool,
) -> None:
    """2-expiry calendar engine satisfies <1e-12 conservation, 0 single-slice & calendar arb, and exact cost split."""
    cal_cfg = CalendarMarketConfig(
        strikes=default_strikes(100.0, 7, 0.12),
        f0=100.0,
        ttm_front0=7.0 / 365.0,
        ttm_back0=30.0 / 365.0,
        n_steps=80,
        rate=rate,
        regime_mode="vol_jump",
        back_spread_vol_pts=0.0090,
    )
    paths = simulate_calendar_market_paths(cal_cfg, n_paths=24, seed=626)
    cal_pol = CalendarPolicyConfig(
        label=f"{base_name}_cal_{enable_cal_hedge}",
        base_policy=PolicyConfig(name=base_name, hedge_tx_cost_bps=2.0),  # type: ignore[arg-type]
        enable_calendar_hedge=enable_cal_hedge,
        gamma_hedge_thresh_mult=6.0,
        vega_hedge_thresh_mult=7.5,
        hedge_target_frac=0.50,
    )
    res = run_calendar_simulation(
        paths=paths,
        cal_policy=cal_pol,
        flow_cfg=FlowConfig(alpha_informed=0.20, uninformed_buy_bias=0.08),
        estimator_cfg=EstimatorConfig(sigma_calm=cal_cfg.sigma_calm, sigma_stress=cal_cfg.sigma_stress),
        seed=727,
        verify_no_arb=True,
    )

    assert res.attribution.max_conservation_error < 1e-12
    assert res.single_slice_arb_violations == 0
    assert res.calendar_arb_violations == 0
    # Underlying tx cost + back option hedge spread cost must sum identically to attrib.hedge_tx_cost
    assert np.max(np.abs((res.underlying_tx_cost + res.option_hedge_spread_cost) - res.attribution.hedge_tx_cost)) < 1e-12
    if rate != 0.0:
        assert float(np.max(np.abs(res.attribution.financing_pnl))) > 0.0
    if enable_cal_hedge:
        assert float(np.mean(res.option_hedge_spread_cost)) < 0.0
    else:
        assert float(np.max(np.abs(res.option_hedge_spread_cost))) == 0.0


def test_calendar_cross_hedge_reduces_tail_risk_and_long_side_no_oscillation() -> None:
    """Cross-expiry back-straddle hedging improves 5% CVaR vs spot-only and hedge_long_side=True does not churn."""
    cal_cfg = CalendarMarketConfig(
        strikes=default_strikes(100.0, 7, 0.12),
        f0=100.0,
        ttm_front0=7.0 / 365.0,
        ttm_back0=30.0 / 365.0,
        n_steps=120,
        regime_mode="vol_jump",
        back_spread_vol_pts=0.0090,
    )
    paths = simulate_calendar_market_paths(cal_cfg, n_paths=64, seed=636)
    flow = FlowConfig(alpha_informed=0.20, uninformed_buy_bias=0.08)

    r_spot = run_calendar_simulation(
        paths,
        CalendarPolicyConfig(label="spot", base_policy=PolicyConfig(name="whalley_wilmott"), enable_calendar_hedge=False),
        flow,
        seed=737,
        verify_no_arb=True,
    )
    r_cal = run_calendar_simulation(
        paths,
        CalendarPolicyConfig(
            label="cal",
            base_policy=PolicyConfig(name="whalley_wilmott"),
            enable_calendar_hedge=True,
            gamma_hedge_thresh_mult=6.0,
            vega_hedge_thresh_mult=7.5,
        ),
        flow,
        seed=737,
        verify_no_arb=True,
    )
    r_both = run_calendar_simulation(
        paths,
        CalendarPolicyConfig(
            label="cal_both",
            base_policy=PolicyConfig(name="whalley_wilmott"),
            enable_calendar_hedge=True,
            gamma_hedge_thresh_mult=6.0,
            vega_hedge_thresh_mult=7.5,
            hedge_long_side=True,
        ),
        flow,
        seed=737,
        verify_no_arb=True,
    )

    assert r_cal.calendar_arb_violations == 0
    assert r_both.calendar_arb_violations == 0
    assert r_cal.summary_metrics()["cvar05_pnl"] > r_spot.summary_metrics()["cvar05_pnl"]
    assert abs(r_cal.summary_metrics()["mean_worst_port_gamma"]) < abs(r_spot.summary_metrics()["mean_worst_port_gamma"])
    # Guard against gamma-vs-vega oscillation churn when hedge_long_side=True
    assert r_both.summary_metrics()["mean_back_straddle_lots"] < 150.0


def test_calendar_book_strict_causality_no_future_leakage() -> None:
    """Mutating full 2-expiry market paths strictly past cutoff leaves history bit-identical through cutoff."""
    h = 2
    t_cut = 15
    cal_cfg = CalendarMarketConfig(
        strikes=default_strikes(100.0, 5, 0.10),
        ttm_front0=7.0 / 365.0,
        ttm_back0=30.0 / 365.0,
        n_steps=32,
        regime_mode="vol_jump",
    )
    p1 = simulate_calendar_market_paths(cal_cfg, n_paths=4, seed=646)

    f2 = p1.forwards.copy()
    iv_f2 = p1.atm_ivs_front.copy()
    iv_b2 = p1.atm_ivs_back.copy()
    sv_f2 = p1.strike_vols_front.copy()
    sv_b2 = p1.strike_vols_back.copy()
    mut_start = t_cut + 1 + h
    f2[:, mut_start:] *= 1.40
    iv_f2[:, mut_start:] *= 1.70
    iv_b2[:, mut_start:] *= 1.50
    sv_f2[:, mut_start:, :] *= 1.70
    sv_b2[:, mut_start:, :] *= 1.50

    p2 = type(p1)(
        forwards=f2,
        atm_ivs_front=iv_f2,
        atm_ivs_back=iv_b2,
        strike_vols_front=sv_f2,
        strike_vols_back=sv_b2,
        regimes=p1.regimes.copy(),
        inst_vols=p1.inst_vols.copy(),
        jump_sizes=p1.jump_sizes.copy(),
        ttms_front=p1.ttms_front.copy(),
        ttms_back=p1.ttms_back.copy(),
        strikes=p1.strikes.copy(),
        ref_half_spreads_front=p1.ref_half_spreads_front.copy(),
        ref_half_spreads_back=p1.ref_half_spreads_back.copy(),
        dt_years=p1.dt_years,
        rate=p1.rate,
    )
    cal_pol = CalendarPolicyConfig(
        label="cal_fd",
        base_policy=PolicyConfig(name="full_desk", use_bayesian_filter=True),
        enable_calendar_hedge=True,
        gamma_hedge_thresh_mult=4.0,
        vega_hedge_thresh_mult=5.0,
    )
    for alpha in (0.0, 0.25):
        flow = FlowConfig(alpha_informed=alpha, lookahead_steps=h, uninformed_buy_bias=0.08)
        r1 = run_calendar_simulation(p1, cal_pol, flow, seed=909, verify_no_arb=True, record_trace=True)
        r2 = run_calendar_simulation(p2, cal_pol, flow, seed=909, verify_no_arb=True, record_trace=True)
        assert r1.cum_pnl_trace is not None and r2.cum_pnl_trace is not None
        assert r1.straddle_hedge_trace is not None and r2.straddle_hedge_trace is not None
        assert np.array_equal(r1.cum_pnl_trace[: t_cut + 1], r2.cum_pnl_trace[: t_cut + 1])
        assert np.array_equal(r1.straddle_hedge_trace[: t_cut + 1], r2.straddle_hedge_trace[: t_cut + 1])


def test_shadow_delta_midpoint_slope_exact_on_large_sticky_delta_jump() -> None:
    """Midpoint slope cancels quadratic b2*r^2 curvature bias identically on large sticky-delta jumps."""
    strikes = default_strikes(100.0, n_strikes=9, span_pct=0.12)
    f0 = np.array([100.0])
    f1 = np.array([85.0])  # -15% crash jump with ZERO ATM IV shift
    v0 = smile_iv(strikes, f0, atm_iv=0.50, skew_b1=-0.60, curv_b2=2.50, min_iv=0.01, max_iv=5.0)
    v1 = smile_iv(strikes, f1, atm_iv=0.50, skew_b1=-0.60, curv_b2=2.50, min_iv=0.01, max_iv=5.0)

    est = ShadowDeltaEstimator(n_paths=1, dt_years=(15.0 / 60.0) / (24.0 * 365.0))
    est.seed_initial_smile(strikes, v0)
    est.update(np.log(f1 / f0), strikes, v1)

    assert abs(float(est.lambda_slide[0]) - 1.0) < 1e-12
    assert abs(float(est.beta_level[0])) < 1e-12


def test_shadow_delta_positive_rho_and_full_desk_no_inventory_contamination() -> None:
    """Shadow Delta handles positive rho=+0.7 cleanly and is immune to full_desk inventory skewing."""
    strikes = default_strikes(100.0, n_strikes=9, span_pct=0.12)
    cfg_pos = MarketConfig(
        strikes=strikes,
        f0=100.0,
        ttm0=14.0 / 365.0,
        n_steps=140,
        regime_mode="calm",
        sigma_calm=0.50,
        kappa_v=5.0,
        xi_v=1.80,
        rho_sv=0.7,
        iv_adjust_speed=0.95,
        skew_b1=0.63,
        curv_b2=2.0,
        smile_dynamics="sticky_strike",
    )
    paths_pos = simulate_market_paths(cfg_pos, n_paths=64, seed=818)
    flow = FlowConfig(alpha_informed=0.05, uninformed_buy_bias=0.08)
    r_bs = run_simulation(paths_pos, PolicyConfig(name="fixed_interval", use_shadow_delta=False), flow, seed=819)
    r_sh = run_simulation(paths_pos, PolicyConfig(name="fixed_interval", use_shadow_delta=True), flow, seed=819, record_trace=True)
    assert r_sh.trace is not None and r_sh.trace.shadow_beta_level is not None
    assert float(r_sh.trace.shadow_beta_level[-1]) > 0.70
    assert r_sh.summary_metrics()["std_delta_vega_tx"] < r_bs.summary_metrics()["std_delta_vega_tx"]

    # full_desk inventory skew must NOT contaminate ShadowDeltaEstimator parameters
    r_fd_active = run_simulation(
        paths_pos, PolicyConfig(name="full_desk", use_shadow_delta=True), FlowConfig(alpha_informed=0.20), seed=820, record_trace=True
    )
    r_fd_zero = run_simulation(
        paths_pos, PolicyConfig(name="full_desk", use_shadow_delta=True), FlowConfig(base_arrival_rate=0.0, alpha_informed=0.0), seed=820, record_trace=True
    )
    assert r_fd_active.trace is not None and r_fd_zero.trace is not None
    assert r_fd_active.trace.shadow_beta_level is not None and r_fd_zero.trace.shadow_beta_level is not None
    assert r_fd_active.trace.shadow_lambda_slide is not None and r_fd_zero.trace.shadow_lambda_slide is not None
    assert np.array_equal(r_fd_active.trace.shadow_beta_level, r_fd_zero.trace.shadow_beta_level)
    assert np.array_equal(r_fd_active.trace.shadow_lambda_slide, r_fd_zero.trace.shadow_lambda_slide)


def test_calendar_hedge_long_side_zero_oscillation_under_customer_selling() -> None:
    """hedge_long_side=True must not ping-pong churn under customer buying OR customer selling."""
    strikes = default_strikes(100.0, 7, 0.12)
    cfg = CalendarMarketConfig(
        strikes=strikes,
        ttm_front0=7.0 / 365.0,
        ttm_back0=30.0 / 365.0,
        n_steps=192,
        regime_mode="vol_jump",
        back_spread_vol_pts=0.0090,
    )
    paths = simulate_calendar_market_paths(cfg, n_paths=48, seed=606)
    cp_long = CalendarPolicyConfig(
        label="cal_both",
        base_policy=PolicyConfig(name="whalley_wilmott", hedge_tx_cost_bps=2.0),
        enable_calendar_hedge=True,
        gamma_hedge_thresh_mult=6.0,
        vega_hedge_thresh_mult=7.5,
        hedge_long_side=True,
    )

    r_buy = run_calendar_simulation(paths, cp_long, FlowConfig(alpha_informed=0.20, uninformed_buy_bias=0.08), seed=700)
    r_sell = run_calendar_simulation(paths, cp_long, FlowConfig(alpha_informed=0.20, uninformed_buy_bias=-0.10), seed=700)

    assert r_buy.summary_metrics()["mean_back_straddle_lots"] < 80.0
    assert r_buy.summary_metrics()["mean_pnl"] > 15.0
    assert r_sell.summary_metrics()["mean_back_straddle_lots"] < 50.0
    assert r_sell.summary_metrics()["mean_pnl"] > 10.0

    # Under regime_switch with customer selling, hedge_long_side=True genuinely cuts long-vol tail CVaR
    cfg_rs = CalendarMarketConfig(
        strikes=strikes,
        ttm_front0=7.0 / 365.0,
        ttm_back0=30.0 / 365.0,
        n_steps=192,
        regime_mode="regime_switch",
        back_spread_vol_pts=0.0090,
    )
    paths_rs = simulate_calendar_market_paths(cfg_rs, n_paths=64, seed=606)
    fl_sell = FlowConfig(alpha_informed=0.20, uninformed_buy_bias=-0.10)
    r_rs_short = run_calendar_simulation(
        paths_rs,
        CalendarPolicyConfig(
            label="short_only",
            base_policy=PolicyConfig(name="whalley_wilmott", hedge_tx_cost_bps=2.0),
            enable_calendar_hedge=True,
            gamma_hedge_thresh_mult=6.0,
            vega_hedge_thresh_mult=7.5,
            hedge_long_side=False,
        ),
        fl_sell,
        seed=700,
    )
    r_rs_both = run_calendar_simulation(paths_rs, cp_long, fl_sell, seed=700)
    assert r_rs_both.summary_metrics()["cvar05_pnl"] > r_rs_short.summary_metrics()["cvar05_pnl"]


def test_calendar_near_expiry_and_crossed_quote_validation() -> None:
    """Near-expiry front slice (T1->0) preserves <1e-12 conservation & 0 arb; validator catches partial crossed quotes."""
    strikes = default_strikes(100.0, 7, 0.12)
    cfg = CalendarMarketConfig(
        strikes=strikes,
        ttm_front0=1.0 / 365.0,  # Clamps near expiry mid-session
        ttm_back0=30.0 / 365.0,
        n_steps=120,
        rate=0.05,
        regime_mode="vol_jump",
    )
    paths = simulate_calendar_market_paths(cfg, n_paths=16, seed=656)
    cp = CalendarPolicyConfig(
        label="near_exp",
        base_policy=PolicyConfig(name="full_desk", hedge_tx_cost_bps=2.0),
        enable_calendar_hedge=True,
        gamma_hedge_thresh_mult=6.0,
        vega_hedge_thresh_mult=7.5,
    )
    res = run_calendar_simulation(paths, cp, FlowConfig(alpha_informed=0.20), seed=757, verify_no_arb=True)
    assert res.attribution.max_conservation_error < 1e-12
    assert res.single_slice_arb_violations == 0
    assert res.calendar_arb_violations == 0

    # Validator catches crossed front quotes even when bid_back is None, and rejects ttm_back <= ttm_front
    f = np.array([100.0])
    vf = np.full((1, 7), 0.50)
    vb = np.full((1, 7), 0.50)
    ch_f = price_full_chain(f, strikes, 7.0 / 365.0, vf, rate=0.05)
    ch_b = price_full_chain(f, strikes, 30.0 / 365.0, vb, rate=0.05)
    crossed_bid_f = ch_f.price + 0.50
    ask_f = ch_f.price + 0.10
    assert (
        count_calendar_no_arbitrage_violations(
            strikes, f, 7.0 / 365.0, 30.0 / 365.0, vf, vb, ch_f.price, ch_b.price,
            bid_front=crossed_bid_f, ask_front=ask_f, bid_back=None, ask_back=ch_b.price + 1.0, rate=0.05,
        )
        == 1
    )
    with pytest.raises(ValueError):
        count_calendar_no_arbitrage_violations(
            strikes, f, 30.0 / 365.0, 7.0 / 365.0, vf, vb, ch_f.price, ch_b.price, rate=0.05
        )


def test_shadow_delta_rls_zero_prior_and_extreme_return_safety() -> None:
    """ShadowDeltaEstimator avoids 0/0 NaN with prior_var_bars=0 and does not freeze on huge returns."""
    from optmm.estimator import ShadowDeltaConfig

    strikes = default_strikes(100.0, 5, 0.10)
    v0 = np.full((1, 5), 0.50)
    est = ShadowDeltaEstimator(n_paths=1, dt_years=1e-4, cfg=ShadowDeltaConfig(prior_var_bars=0.0))
    est.seed_initial_smile(strikes, v0)
    est.update(np.array([0.0]), strikes, v0)
    assert np.isfinite(est.beta_level[0]) and float(est.beta_level[0]) == 0.0

    # Extreme/infinite return must not permanently overflow var_r to inf
    est.update(np.array([1e200]), strikes, v0 + 0.02)
    assert np.isfinite(est.var_r[0]) and np.isfinite(est.beta_level[0])
    est.update(np.array([-0.02]), strikes, v0 + 0.04)
    assert np.isfinite(est.beta_level[0]) and abs(float(est.beta_level[0])) > 0.0


def test_calendar_shadow_delta_deep_otm_guard_nan_and_book_limits() -> None:
    """Calendar engine honors use_shadow_delta, skips ineffective deep-OTM back straddles, and flags NaN."""
    from optmm.calendar import _compute_calendar_quotes, _execute_back_straddle_hedge

    strikes = default_strikes(100.0, 7, 0.12)
    f = np.array([100.0])
    vf = np.full((1, 7), 0.50)
    vb = np.full((1, 7), 0.50)
    ch_f = price_full_chain(f, strikes, 7.0 / 365.0, vf, rate=0.0)
    ch_b = price_full_chain(f, strikes, 30.0 / 365.0, vb, rate=0.0)

    # 1. Calendar validator flags NaN and rejects negative ttm_front
    bad_mid = ch_f.price.copy()
    bad_mid[0, 0] = np.nan
    assert count_calendar_no_arbitrage_violations(strikes, f, 7.0 / 365.0, 30.0 / 365.0, vf, vb, bad_mid, ch_b.price) == 1
    with pytest.raises(ValueError):
        count_calendar_no_arbitrage_violations(strikes, f, -0.01, 0.05, vf, vb, ch_f.price, ch_b.price)

    # 2. Invalid hedge_target_frac >= 1.0 raises ValueError
    cfg = CalendarMarketConfig(strikes=strikes, n_steps=30, regime_mode="vol_jump")
    paths = simulate_calendar_market_paths(cfg, n_paths=8, seed=701)
    with pytest.raises(ValueError):
        run_calendar_simulation(
            paths,
            CalendarPolicyConfig(enable_calendar_hedge=True, hedge_target_frac=1.2),
            FlowConfig(alpha_informed=0.0),
        )

    # 3. use_shadow_delta=True actively changes underlying hedge trajectory while conserving P&L
    r_bs = run_calendar_simulation(
        paths,
        CalendarPolicyConfig(
            label="bs",
            base_policy=PolicyConfig(name="fixed_interval", hedge_tx_cost_bps=2.0, use_shadow_delta=False),
            enable_calendar_hedge=True,
        ),
        FlowConfig(alpha_informed=0.10, uninformed_buy_bias=0.08),
        seed=702,
        verify_no_arb=True,
    )
    r_sh = run_calendar_simulation(
        paths,
        CalendarPolicyConfig(
            label="sh",
            base_policy=PolicyConfig(name="fixed_interval", hedge_tx_cost_bps=2.0, use_shadow_delta=True),
            enable_calendar_hedge=True,
        ),
        FlowConfig(alpha_informed=0.10, uninformed_buy_bias=0.08),
        seed=702,
        verify_no_arb=True,
    )
    assert r_sh.attribution.max_conservation_error < 1e-12
    assert r_sh.single_slice_arb_violations == 0 and r_sh.calendar_arb_violations == 0
    assert not np.allclose(r_sh.final_underlying_pos, r_bs.final_underlying_pos)

    # 4. Deep-OTM back straddle guard skips trading instead of paying max spread for ~0 gamma/vega
    f_far = np.array([170.0])
    ch_f_far = price_full_chain(f_far, strikes, 7.0 / 365.0, np.full((1, 7), 0.15))
    ch_b_far = price_full_chain(f_far, strikes, 30.0 / 365.0, np.full((1, 7), 0.15))
    pos_f_short = np.zeros((1, 14))
    pos_f_short[0, 6] = -50.0
    pos_b_zero = np.zeros((1, 14))
    atm_g_b0 = float(ch_b.gamma[0, 3])
    atm_v_b0 = float(ch_b.vega[0, 3])
    # Force a gamma breach via synthetic front position gamma check by using tiny gamma_thresh
    _, _, q_str = _execute_back_straddle_hedge(
        cal_policy=CalendarPolicyConfig(enable_calendar_hedge=True),
        forward=f_far,
        strikes=strikes,
        chain_front=ch_f_far,
        chain_back=ch_b_far,
        ref_hs_back=np.ones(14),
        pos_front=pos_f_short,
        pos_back=pos_b_zero,
        gamma_thresh=1e-30,
        vega_thresh=1e-30,
        min_straddle_gamma=0.05 * 2.0 * atm_g_b0,
        min_straddle_vega=0.05 * 2.0 * atm_v_b0,
    )
    assert float(q_str[0]) == 0.0

    # 5. Combined 2-expiry book limits do not pull front asks when hedged by long back options
    pos_f_s = np.zeros((1, 14))
    pos_b_l = np.zeros((1, 14))
    pos_f_s[0, 3] = -25.0  # short front ATM calls
    ratio_v = float(ch_f.vega[0, 3] / ch_b.vega[0, 3])
    pos_b_l[0, 3] = 25.0 * ratio_v  # fully vega-hedged with back ATM calls
    _, _, _, aen_f, _, _, _, _, _, _ = _compute_calendar_quotes(
        policy=PolicyConfig(name="full_desk", use_bayesian_filter=False),
        forward=f,
        strikes=strikes,
        ttm_front=7.0 / 365.0,
        ttm_back=30.0 / 365.0,
        vols_front=vf,
        vols_back=vb,
        chain_front=ch_f,
        chain_back=ch_b,
        ref_hs_front=np.full(14, 0.15),
        ref_hs_back=np.full(14, 0.25),
        pos_front=pos_f_s,
        pos_back=pos_b_l,
        vega_limit_front=20.0 * float(ch_f.vega[0, 3]),
        gamma_limit_front=20.0 * float(ch_f.gamma[0, 3]),
        vega_limit_back=20.0 * float(ch_b.vega[0, 3]),
        gamma_limit_back=20.0 * float(ch_b.gamma[0, 3]),
        p_stress=np.array([0.1]),
        vega_pressure=np.array([0.0]),
        rate=0.0,
        p_regime=np.array([0.1]),
        p_toxic=np.array([0.1]),
    )
    assert bool(np.all(aen_f))
