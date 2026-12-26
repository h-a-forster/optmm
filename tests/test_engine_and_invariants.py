"""Unit and invariant tests for engine P&L conservation, zero-arb quotes, WW bands, and Bayesian filter."""

from __future__ import annotations

import numpy as np
import pytest

from optmm.deribit import build_deribit_replay_paths, load_deribit_calibration
from optmm.engine import run_simulation
from optmm.estimator import BayesianToxicityEstimator, EstimatorConfig
from optmm.flow import FlowConfig
from optmm.market import MarketConfig, default_strikes, simulate_market_paths
from optmm.policies import PolicyConfig, compute_whalley_wilmott_band


@pytest.mark.parametrize("regime_mode", ["calm", "vol_jump", "regime_switch"])
@pytest.mark.parametrize("policy_name", ["unhedged", "fixed_interval", "whalley_wilmott", "full_desk"])
def test_exact_pnl_conservation_and_zero_arb_quotes(
    regime_mode: str,
    policy_name: str,
) -> None:
    """Assert exact P&L conservation (<1e-12) across 100% of paths and zero quote arbitrage."""
    cfg = MarketConfig(
        strikes=default_strikes(100.0, n_strikes=9, span_pct=0.12),
        f0=100.0,
        ttm0=14.0 / 365.0,
        n_steps=80,
        regime_mode=regime_mode,  # type: ignore[arg-type]
    )
    paths = simulate_market_paths(cfg, n_paths=32, seed=123)
    policy = PolicyConfig(name=policy_name, hedge_tx_cost_bps=3.0)  # type: ignore[arg-type]
    flow_cfg = FlowConfig(alpha_informed=0.25)

    res = run_simulation(
        paths=paths,
        policy=policy,
        flow_cfg=flow_cfg,
        seed=456,
        verify_quotes_no_arb=True,
        record_trace=True,
        conservation_tol=1e-12,
    )

    assert res.attribution.max_conservation_error < 1e-12
    assert res.arb_violations == 0
    assert res.trace is not None
    assert len(res.trace.cum_pnl) == paths.n_steps + 1
    # Skewing must never cross market fair enough to make aggregate spread capture negative
    assert float(np.mean(res.attribution.spread_edge)) > 0.0


def test_higher_order_residual_small_on_smooth_diffusion() -> None:
    """On smooth small-step paths, analytical Greeks explain >98% of MTM P&L variance."""
    cfg = MarketConfig(
        strikes=default_strikes(100.0, n_strikes=7, span_pct=0.10),
        f0=100.0,
        ttm0=30.0 / 365.0,
        dt_years=(5.0 / 60.0) / (24.0 * 365.0),  # 5-minute smooth bars
        n_steps=120,
        regime_mode="calm",
    )
    paths = simulate_market_paths(cfg, n_paths=64, seed=77)
    res = run_simulation(
        paths=paths,
        policy=PolicyConfig(name="fixed_interval", hedge_tx_cost_bps=1.0),
        flow_cfg=FlowConfig(alpha_informed=0.0),
        seed=88,
    )
    a = res.attribution
    assert a.max_conservation_error < 1e-12
    # Pure MTM move (excluding trading spread & tx costs)
    mkt_pnl = a.delta_pnl + a.gamma_pnl + a.theta_pnl + a.vega_pnl + a.vanna_pnl + a.volga_pnl + a.higher_order_residual
    explained = mkt_pnl - a.higher_order_residual
    rel_resid = np.std(a.higher_order_residual) / max(np.std(explained), 1e-8)
    assert rel_resid < 0.02


def test_whalley_wilmott_band_properties() -> None:
    """Verify cube-root scaling in tx cost, frictionless limit, and price-scale invariance."""
    f1 = np.array([100.0])
    g1 = np.array([0.50])  # Gamma of portfolio at F0=100
    ttm = 14.0 / 365.0

    # Zero transaction cost -> zero band (frictionless limit)
    b0 = compute_whalley_wilmott_band(f1, 100.0, g1, tx_cost_rate=0.0, risk_aversion=0.1, ttm=ttm, min_band=0.0)
    assert b0[0] == 0.0

    # Cube-root scaling: 8x tx cost -> exactly 2x band width
    b_low = compute_whalley_wilmott_band(f1, 100.0, g1, tx_cost_rate=1e-4, risk_aversion=0.1, ttm=ttm, min_band=0.0)
    b_high = compute_whalley_wilmott_band(f1, 100.0, g1, tx_cost_rate=8e-4, risk_aversion=0.1, ttm=ttm, min_band=0.0)
    assert np.isclose(b_high[0] / b_low[0], 2.0, rtol=1e-12)

    # Scale invariance: multiplying asset price by 592x (F0=59200) divides Gamma by 592x -> identical band!
    scale = 592.0
    b_btc = compute_whalley_wilmott_band(
        f1 * scale,
        100.0 * scale,
        g1 / scale,
        tx_cost_rate=1e-4,
        risk_aversion=0.1,
        ttm=ttm,
        min_band=0.0,
    )
    assert np.isclose(b_btc[0], b_low[0], rtol=1e-12)


def test_bayesian_estimator_causality_and_detection() -> None:
    """Verify estimator reacts to high vol + one-sided vega flow and is strictly causal."""
    dt = (15.0 / 60.0) / (24.0 * 365.0)
    est_calm = BayesianToxicityEstimator(n_paths=1, dt_years=dt, cfg=EstimatorConfig())
    est_stress = BayesianToxicityEstimator(n_paths=1, dt_years=dt, cfg=EstimatorConfig())

    rng = np.random.default_rng(9)
    n_k = 6
    vega = np.ones((1, 2 * n_k)) * 10.0
    mid = np.ones((1, 2 * n_k)) * 5.0
    ref_hs = np.ones(2 * n_k) * 0.1

    for _ in range(25):
        # Calm path: small returns, balanced flow, non-negative markout
        r_c = rng.normal(0.0, 0.40 * np.sqrt(dt), size=1)
        est_calm.update_market(r_c, mid, ref_hs)
        est_calm.update_flow(np.ones((1, 2 * n_k)), np.ones((1, 2 * n_k)), vega, mid)

        # Stressed toxic path: large returns, persistent customer buying (desk short), adverse markout
        r_s = rng.normal(0.0, 1.15 * np.sqrt(dt), size=1)
        mid_up = mid + 0.20  # Mid moves up right after desk sold options -> negative markout
        est_stress.update_market(r_s, mid_up, ref_hs)
        est_stress.update_flow(np.zeros((1, 2 * n_k)), np.ones((1, 2 * n_k)) * 2.0, vega, mid)

    assert est_stress.p_stress[0] > 0.80
    assert est_calm.p_stress[0] < 0.35
    assert est_stress.normalized_vega_pressure[0] > 0.80


def test_hmm_regime_channel_separates_calm_and_stressed() -> None:
    """Verify the return-based HMM channel clearly separates calm vs stressed vol regimes."""
    cfg = MarketConfig(strikes=default_strikes(100.0, 7), n_steps=192, regime_mode="regime_switch")
    paths = simulate_market_paths(cfg, n_paths=64, seed=314)
    est = BayesianToxicityEstimator(64, paths.dt_years, EstimatorConfig(sigma_calm=0.45, sigma_stress=0.90))
    dummy_mid = np.ones((64, 14), dtype=np.float64)
    dummy_hs = np.ones(14, dtype=np.float64)
    p_reg = np.empty((64, paths.n_steps), dtype=np.float64)
    log_rets = np.diff(np.log(paths.forwards), axis=1)
    for t in range(paths.n_steps):
        est.update_market(log_rets[:, t], dummy_mid, dummy_hs)
        p_reg[:, t] = est.p_regime

    calm_mean = float(np.mean(p_reg[paths.regimes[:, 1:] == 0]))
    stress_mean = float(np.mean(p_reg[paths.regimes[:, 1:] == 1]))
    assert stress_mean > calm_mean + 0.30
    assert calm_mean < 0.30
    assert stress_mean > 0.55


def test_bayesian_causality_no_future_leakage() -> None:
    """Mutating future market states after t=20 must leave path trace identical through t=20."""
    cfg = MarketConfig(strikes=default_strikes(100.0, 5), n_steps=40, regime_mode="regime_switch")
    p1 = simulate_market_paths(cfg, n_paths=4, seed=11)

    # Create perturbed copy where forwards & vols change drastically only for t > 20
    f2 = p1.forwards.copy()
    iv2 = p1.atm_ivs.copy()
    sv2 = p1.strike_vols.copy()
    f2[:, 21:] *= 1.25
    iv2[:, 21:] *= 1.80
    sv2[:, 21:, :] *= 1.80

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

    pol = PolicyConfig(name="full_desk", use_bayesian_filter=True)
    # Use alpha=0 so counterparty lookahead signals don't differ at t<=20
    flow = FlowConfig(alpha_informed=0.0)
    r1 = run_simulation(p1, pol, flow, seed=99, record_trace=True)
    r2 = run_simulation(p2, pol, flow, seed=99, record_trace=True)

    assert r1.trace is not None and r2.trace is not None
    assert np.array_equal(r1.trace.p_stress[:21], r2.trace.p_stress[:21])
    assert np.array_equal(r1.trace.spread_mult[:21], r2.trace.spread_mult[:21])


def test_deribit_calibration_replay_invariants() -> None:
    """Verify bundled 2026-11-25 BTC & ETH Deribit replay runs cleanly with zero arb and exact P&L."""
    datasets = load_deribit_calibration()
    assert {"BTC_4DEC26", "BTC_25DEC26", "ETH_4DEC26", "ETH_25DEC26"} <= set(datasets.keys())

    for key in ("BTC_4DEC26", "ETH_4DEC26"):
        ds = datasets[key]
        paths = build_deribit_replay_paths(ds, n_paths=16)
        res = run_simulation(
            paths=paths,
            policy=PolicyConfig(name="full_desk", hedge_tx_cost_bps=2.0),
            flow_cfg=FlowConfig(alpha_informed=0.15, base_arrival_rate=0.18),
            seed=2026,
            verify_quotes_no_arb=True,
        )
        assert res.arb_violations == 0
        # Relative conservation error < 1e-12 of initial forward
        assert res.attribution.max_conservation_error / ds.initial_forward < 1e-12


def test_estimator_lot_size_invariance_and_delta_hedged_markout() -> None:
    """Verify flow z-score is invariant to lot_size and delta-hedged markout ignores pure delta moves."""
    dt = (15.0 / 60.0) / (24.0 * 365.0)
    est1 = BayesianToxicityEstimator(n_paths=1, dt_years=dt)
    est10 = BayesianToxicityEstimator(n_paths=1, dt_years=dt)
    vega = np.full((1, 10), 10.0)
    mid = np.full((1, 10), 5.0)
    delta = np.full((1, 10), 0.5)
    dq_b = np.zeros((1, 10))
    dq_s = np.zeros((1, 10))
    dq_s[0, 0] = 2.0
    dq_s[0, 1] = 1.0

    est1.update_flow(dq_b, dq_s, vega, mid, delta=delta, lot_size=1.0)
    est10.update_flow(dq_b * 10.0, dq_s * 10.0, vega, mid, delta=delta, lot_size=10.0)
    assert est1.p_toxic[0] > 0.10
    assert np.isclose(est1.p_toxic[0], est10.p_toxic[0], rtol=1e-12, atol=1e-12)

    # Pure directional spot move (+2.0 USD -> +1.0 option delta move, zero IV move) must not spike toxicity
    est_dh = BayesianToxicityEstimator(n_paths=1, dt_years=dt)
    est_dh.update_flow(
        np.array([[0.0]]), np.array([[1.0]]), np.array([[10.0]]), np.array([[5.0]]), delta=np.array([[0.5]])
    )
    p_before = float(est_dh.p_toxic[0])
    est_dh.update_market(np.array([0.02]), np.array([[6.0]]), np.array([0.05]), df=np.array([2.0]))
    assert abs(float(est_dh.p_toxic[0]) - p_before) < 0.015


def test_causality_with_informed_flow_no_future_leakage() -> None:
    """With alpha > 0, mutating future states strictly past t + lookahead_steps keeps history identical."""
    h = 2
    cfg = MarketConfig(strikes=default_strikes(100.0, 5), n_steps=40, regime_mode="regime_switch")
    p1 = simulate_market_paths(cfg, n_paths=4, seed=11)

    f2 = p1.forwards.copy()
    iv2 = p1.atm_ivs.copy()
    sv2 = p1.strike_vols.copy()
    f2[:, 21 + h :] *= 1.35
    iv2[:, 21 + h :] *= 1.90
    sv2[:, 21 + h :, :] *= 1.90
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

    pol = PolicyConfig(name="full_desk", use_bayesian_filter=True)
    flow = FlowConfig(alpha_informed=0.30, lookahead_steps=h)
    r1 = run_simulation(p1, pol, flow, seed=99, record_trace=True)
    r2 = run_simulation(p2, pol, flow, seed=99, record_trace=True)
    assert r1.trace is not None and r2.trace is not None
    assert np.array_equal(r1.trace.p_stress[:21], r2.trace.p_stress[:21])
    assert np.array_equal(r1.trace.p_toxic[:21], r2.trace.p_toxic[:21])
    assert np.array_equal(r1.trace.cum_pnl[:21], r2.trace.cum_pnl[:21])


def test_pnl_conservation_adversarial_edge_cases_and_nonzero_rate() -> None:
    """Verify exact P&L conservation and zero arb on zero-trades, expiry T->0, big jumps, and r!=0."""
    strikes = default_strikes(100.0, 5, 0.10)

    # 1. Zero trades -> exact zero P&L and conservation
    p_zero = simulate_market_paths(MarketConfig(strikes=strikes, n_steps=20), n_paths=8, seed=1)
    r_zero = run_simulation(
        p_zero, PolicyConfig(name="full_desk"), FlowConfig(base_arrival_rate=0.0, alpha_informed=0.0), seed=2
    )
    assert np.max(np.abs(r_zero.attribution.exact_total_pnl)) == 0.0
    assert r_zero.attribution.max_conservation_error == 0.0

    # 2. Running right into expiry T -> 0 with vol jumps
    mcfg_exp = MarketConfig(
        strikes=strikes,
        ttm0=20 * (15.0 / 60.0) / (24.0 * 365.0),
        n_steps=20,
        regime_mode="vol_jump",
    )
    p_exp = simulate_market_paths(mcfg_exp, n_paths=16, seed=3)
    r_exp = run_simulation(
        p_exp, PolicyConfig(name="full_desk"), FlowConfig(alpha_informed=0.25), seed=4, verify_quotes_no_arb=True
    )
    assert r_exp.attribution.max_conservation_error < 1e-12
    assert r_exp.arb_violations == 0

    # 3. Extreme +/-45% jumps + near-zero & huge vol
    p_jmp = simulate_market_paths(MarketConfig(strikes=strikes, n_steps=10), n_paths=4, seed=5)
    f_ext = p_jmp.forwards.copy()
    f_ext[0, 5:] *= 1.50
    f_ext[1, 5:] *= 0.55
    sv_ext = p_jmp.strike_vols.copy()
    sv_ext[2, 5:, :] = 1e-6
    sv_ext[3, 5:, :] = 2.50
    p_ext = type(p_jmp)(
        f_ext,
        p_jmp.atm_ivs.copy(),
        sv_ext,
        p_jmp.regimes.copy(),
        p_jmp.inst_vols.copy(),
        p_jmp.jump_sizes.copy(),
        p_jmp.ttms.copy(),
        p_jmp.strikes.copy(),
        p_jmp.ref_half_spreads.copy(),
        p_jmp.dt_years,
        0.0,
    )
    r_ext = run_simulation(
        p_ext, PolicyConfig(name="full_desk"), FlowConfig(alpha_informed=0.20), seed=6, verify_quotes_no_arb=True
    )
    assert r_ext.attribution.max_conservation_error < 1e-12
    assert r_ext.arb_violations == 0

    # 4. Non-zero interest rate r=0.05 accrues cash financing and preserves exact conservation
    mcfg_r = MarketConfig(strikes=strikes, ttm0=90.0 / 365.0, n_steps=40, rate=0.05, regime_mode="calm")
    p_r = simulate_market_paths(mcfg_r, n_paths=16, seed=7)
    r_r = run_simulation(
        p_r, PolicyConfig(name="full_desk", hedge_tx_cost_bps=2.0), FlowConfig(alpha_informed=0.10), seed=8, verify_quotes_no_arb=True
    )
    assert r_r.attribution.max_conservation_error < 1e-12
    assert r_r.arb_violations == 0
    assert float(np.max(np.abs(r_r.attribution.financing_pnl))) > 0.0

    # 5. Riskless conversion (+1 Call, -1 Put, -D Futures) with zero spread has exact 0 P&L at r=0.05
    from optmm.pricing import price_full_chain

    k_conv = np.array([80.0])
    ttms_conv = np.linspace(1.0, 0.5, 11)
    ch0 = price_full_chain(100.0, k_conv, float(ttms_conv[0]), np.array([0.30]), rate=0.05)
    cash_conv = -(float(ch0.price[0]) - float(ch0.price[1]))  # Buy C, sell P at mid
    for i in range(10):
        dt_i = float(ttms_conv[i] - ttms_conv[i + 1])
        cash_conv += cash_conv * float(np.expm1(0.05 * dt_i))
    ch_end = price_full_chain(100.0, k_conv, float(ttms_conv[-1]), np.array([0.30]), rate=0.05)
    mtm_end = cash_conv + (float(ch_end.price[0]) - float(ch_end.price[1]))
    assert abs(mtm_end) < 1e-12


def test_full_desk_active_fill_participation_in_vol_jump() -> None:
    """Guard against Sharpe gaming via quoting shutdown: full_desk must retain >=30% fills in vol_jump."""
    cfg = MarketConfig(strikes=default_strikes(100.0, 9, 0.12), n_steps=120, regime_mode="vol_jump")
    paths = simulate_market_paths(cfg, n_paths=64, seed=101)
    est_cfg = EstimatorConfig(sigma_calm=cfg.sigma_calm, sigma_stress=cfg.sigma_stress)
    flow = FlowConfig(alpha_informed=0.20, uninformed_buy_bias=0.06)

    base = run_simulation(paths, PolicyConfig(name="fixed_interval", hedge_tx_cost_bps=2.0), flow, est_cfg, seed=501)
    desk = run_simulation(paths, PolicyConfig(name="full_desk", hedge_tx_cost_bps=2.0), flow, est_cfg, seed=501, verify_quotes_no_arb=True)
    fill_retention = float(np.mean(desk.total_option_fills) / np.mean(base.total_option_fills))
    assert fill_retention >= 0.30
    assert desk.arb_violations == 0


def test_conservation_nan_rejection_large_scale_and_fractional_lot_share() -> None:
    """Conservation asserts fail on NaN/Inf, scale cleanly at huge lot_size/rate, and keep exact fill share."""
    from optmm.attribution import PnLAttribution

    bad_attr = PnLAttribution.zeros(2)
    bad_attr.exact_total_pnl[1] = np.nan
    with pytest.raises(AssertionError):
        bad_attr.assert_conservation(tol=1e-12)

    strikes = default_strikes(100.0, 5, 0.10)
    p = simulate_market_paths(MarketConfig(strikes=strikes, n_steps=10), n_paths=3, seed=17)

    # Injecting NaN forward fails fast instead of silently passing conservation/no-arb
    f_nan = p.forwards.copy()
    f_nan[1, 5] = np.nan
    p_nan = type(p)(
        f_nan, p.atm_ivs, p.strike_vols, p.regimes, p.inst_vols, p.jump_sizes,
        p.ttms, p.strikes, p.ref_half_spreads, p.dt_years, p.rate,
    )
    with pytest.raises(ValueError):
        run_simulation(p_nan, PolicyConfig(name="full_desk"), FlowConfig(alpha_informed=0.0), seed=1, verify_quotes_no_arb=True)

    # Huge lot_size=1e5 and extreme rate=15.0 conserve P&L without false ULP failures
    r_big = run_simulation(p, PolicyConfig(name="fixed_interval"), FlowConfig(lot_size=1e5, alpha_informed=0.0), seed=2)
    assert np.all(np.isfinite(r_big.attribution.exact_total_pnl))

    p_hi_r = simulate_market_paths(
        MarketConfig(strikes=strikes, ttm0=1.0, dt_years=1.0 / 50.0, n_steps=30, rate=15.0, regime_mode="calm"),
        n_paths=4,
        seed=19,
    )
    r_hi_r = run_simulation(p_hi_r, PolicyConfig(name="fixed_interval"), FlowConfig(alpha_informed=0.0), seed=3)
    assert np.all(np.isfinite(r_hi_r.attribution.exact_total_pnl))

    # Fractional lot_size where total fills < 1.0 computes exact informed_fill_share
    r_frac = run_simulation(
        p, PolicyConfig(name="fixed_interval"), FlowConfig(lot_size=0.001, alpha_informed=0.5, base_arrival_rate=0.5), seed=4
    )
    tot = float(np.sum(r_frac.total_option_fills))
    inf = float(np.sum(r_frac.informed_option_fills))
    assert 0.0 < tot < 1.0
    assert np.isclose(r_frac.summary_metrics()["informed_fill_share"], inf / tot, rtol=1e-12)


def test_bayesian_single_fill_neutrality_overflow_and_config_guards() -> None:
    """Single-fill steps carry zero dispersion bias, huge lots stay finite, and invalid configs raise."""
    dt = (15.0 / 60.0) / (24.0 * 365.0)
    est = BayesianToxicityEstimator(n_paths=1, dt_years=dt)
    vega = np.full((1, 6), 10.0)
    mid = np.full((1, 6), 5.0)
    dq_b = np.zeros((1, 6))
    dq_s = np.zeros((1, 6))
    dq_s[0, 0] = 1.0

    for _ in range(20):
        est.update_flow(dq_b, dq_s, vega, mid, lot_size=1.0)
    assert np.isclose(est.p_toxic[0], est.cfg.init_p_toxic, rtol=1e-12, atol=1e-12)

    # Overflow guard: lot_size=1e160 must never produce NaN
    est_big = BayesianToxicityEstimator(n_paths=1, dt_years=dt)
    est_big.update_flow(dq_b, dq_s * 3e160, vega, mid, lot_size=1e160)
    assert np.isfinite(est_big.p_toxic[0])

    # Equal sigma_calm == sigma_stress with infinite log_ret must remain finite
    est_eq = BayesianToxicityEstimator(n_paths=1, dt_years=dt, cfg=EstimatorConfig(sigma_calm=0.5, sigma_stress=0.5))
    est_eq.update_market(np.array([np.inf]), mid, np.ones(6))
    assert np.isfinite(est_eq.p_regime[0])

    for bad_dt in (0.0, -1e-4, float("nan")):
        with pytest.raises(ValueError):
            BayesianToxicityEstimator(n_paths=1, dt_years=bad_dt)
    for bad_cfg in (
        EstimatorConfig(sigma_calm=0.0),
        EstimatorConfig(sigma_stress=-0.5),
        EstimatorConfig(toxic_flow_std=0.0),
        EstimatorConfig(markout_noise_std=0.0),
    ):
        with pytest.raises(ValueError):
            BayesianToxicityEstimator(n_paths=1, dt_years=dt, cfg=bad_cfg)


def test_whalley_wilmott_overflow_and_desk_quote_no_cross_fair_guards() -> None:
    """WW band avoids gamma^2 overflow and validates inputs; desk quotes never cross fair under tiny/wide spreads."""
    from optmm.policies import compute_desk_quotes
    from optmm.pricing import price_full_chain

    b_huge = compute_whalley_wilmott_band(
        np.array([100.0]), 100.0, np.array([1e160]), tx_cost_rate=2e-4, risk_aversion=0.08, ttm=0.1
    )
    assert np.isfinite(b_huge[0]) and b_huge[0] > 0.0

    for bad in (
        {"f0": 0.0, "min_band": 0.02, "risk_aversion": 0.1},
        {"f0": -100.0, "min_band": 0.02, "risk_aversion": 0.1},
        {"f0": 100.0, "min_band": -0.1, "risk_aversion": 0.1},
        {"f0": 100.0, "min_band": 0.02, "risk_aversion": 0.0},
    ):
        with pytest.raises(ValueError):
            compute_whalley_wilmott_band(np.array([100.0]), port_gamma=np.array([0.5]), tx_cost_rate=2e-4, ttm=0.1, **bad)

    # Tight real half-spread (atm_h_vol < 1e-4) and large base_spread_mult (> 8.0) must never cross fair
    strikes = np.array([90.0, 100.0, 110.0])
    f = np.array([100.0])
    vols = np.array([[0.50, 0.50, 0.50]])
    ch = price_full_chain(f, strikes, 1.0, vols, rate=0.0)
    pos = np.full((1, 6), -50.0)
    for ref_hs, base_mult in ((np.full(6, 1e-3), 1.0), (np.full(6, 0.20), 15.0)):
        qd = compute_desk_quotes(
            policy=PolicyConfig(name="full_desk", base_spread_mult=base_mult),
            forward=f,
            strikes=strikes,
            ttm=1.0,
            base_vols=vols,
            market_chain=ch,
            ref_half_spreads=ref_hs,
            option_pos=pos,
            vega_limit=100.0,
            gamma_limit=1.0,
            p_stress=np.array([0.9]),
            vega_pressure=np.array([1.0]),
            rate=0.0,
            p_regime=np.array([0.2]),
            p_toxic=np.array([0.9]),
        )
        assert np.all(qd.bid <= ch.price + 1e-10)
        assert np.all(qd.ask >= ch.price - 1e-10)
