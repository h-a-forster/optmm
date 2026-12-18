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
