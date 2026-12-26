"""Reproducible Monte Carlo experiment suite (Experiments 1-6) for optmm."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from optmm.calendar import (
    CalendarMarketConfig,
    CalendarPolicyConfig,
    run_calendar_simulation,
    simulate_calendar_market_paths,
)
from optmm.deribit import (
    build_deribit_replay_paths,
    load_deribit_calibration,
    simulate_deribit_calibrated_mc,
)
from optmm.engine import SimulationResult, run_simulation
from optmm.estimator import EstimatorConfig
from optmm.flow import FlowConfig
from optmm.market import MarketConfig, SmileDynamics, default_strikes, simulate_market_paths
from optmm.policies import PolicyConfig


@dataclass(frozen=True)
class ExperimentScale:
    """Path counts for reproducible fast vs full Monte Carlo runs."""

    n_exp1: int = 1000
    n_exp2: int = 1000
    n_exp3: int = 1000
    n_exp4_replay: int = 500
    n_exp4_mc: int = 1000
    n_exp5: int = 1000
    n_exp6: int = 1000


def _base_policies(tx_bps: float = 2.0) -> dict[str, PolicyConfig]:
    return {
        "unhedged": PolicyConfig(name="unhedged", hedge_tx_cost_bps=tx_bps),
        "fixed_interval": PolicyConfig(name="fixed_interval", hedge_tx_cost_bps=tx_bps, hedge_interval=1),
        "whalley_wilmott": PolicyConfig(name="whalley_wilmott", hedge_tx_cost_bps=tx_bps, risk_aversion=0.08),
        "full_desk": PolicyConfig(name="full_desk", hedge_tx_cost_bps=tx_bps, risk_aversion=0.08),
    }


def run_experiment_1(n_paths: int = 1000, seed: int = 101) -> dict[str, Any]:
    """Experiment 1: The Hidden Gamma Trap (Calm vs. Vol-Jump Regimes)."""
    strikes = default_strikes(100.0, n_strikes=9, span_pct=0.12)
    flow_cfg = FlowConfig(alpha_informed=0.20, uninformed_buy_bias=0.06)
    policies = _base_policies(tx_bps=2.0)

    results: dict[str, Any] = {
        "n_paths": n_paths,
        "seed": seed,
        "regimes": {},
        "pnl_samples": {},
    }

    for reg_idx, regime in enumerate(("calm", "vol_jump")):
        mcfg = MarketConfig(
            strikes=strikes,
            f0=100.0,
            ttm0=14.0 / 365.0,
            n_steps=192,
            regime_mode=regime,  # type: ignore[arg-type]
        )
        paths = simulate_market_paths(mcfg, n_paths=n_paths, seed=seed + reg_idx * 100)
        est_cfg = EstimatorConfig(sigma_calm=mcfg.sigma_calm, sigma_stress=mcfg.sigma_stress)

        reg_summary: dict[str, dict[str, float]] = {}
        reg_samples: dict[str, list[float]] = {}
        for pol_name, pol_cfg in policies.items():
            sim: SimulationResult = run_simulation(
                paths=paths,
                policy=pol_cfg,
                flow_cfg=flow_cfg,
                estimator_cfg=est_cfg,
                seed=seed + 500 + reg_idx * 10,
                verify_quotes_no_arb=True,
            )
            reg_summary[pol_name] = sim.summary_metrics()
            reg_samples[pol_name] = sim.attribution.exact_total_pnl.tolist()

        results["regimes"][regime] = reg_summary
        results["pnl_samples"][regime] = reg_samples

    return results


def run_experiment_2(n_paths: int = 1000, seed: int = 202) -> dict[str, Any]:
    """Experiment 2: Hedging-Band vs. Transaction-Cost Pareto Frontier (0-10 bps)."""
    strikes = default_strikes(100.0, n_strikes=9, span_pct=0.12)
    mcfg = MarketConfig(
        strikes=strikes,
        f0=100.0,
        ttm0=14.0 / 365.0,
        n_steps=192,
        regime_mode="regime_switch",
    )
    paths = simulate_market_paths(mcfg, n_paths=n_paths, seed=seed)
    flow_cfg = FlowConfig(alpha_informed=0.15, uninformed_buy_bias=0.05)
    est_cfg = EstimatorConfig(sigma_calm=mcfg.sigma_calm, sigma_stress=mcfg.sigma_stress)

    tx_grid = [0.0, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    sweep_policies = [
        ("fixed_1", lambda tx: PolicyConfig(name="fixed_interval", hedge_tx_cost_bps=tx, hedge_interval=1)),
        ("fixed_4", lambda tx: PolicyConfig(name="fixed_interval", hedge_tx_cost_bps=tx, hedge_interval=4)),
        ("fixed_12", lambda tx: PolicyConfig(name="fixed_interval", hedge_tx_cost_bps=tx, hedge_interval=12)),
        ("whalley_wilmott", lambda tx: PolicyConfig(name="whalley_wilmott", hedge_tx_cost_bps=tx, risk_aversion=0.08)),
        ("full_desk", lambda tx: PolicyConfig(name="full_desk", hedge_tx_cost_bps=tx, risk_aversion=0.08)),
    ]

    tx_sweep: dict[str, list[dict[str, float]]] = {name: [] for name, _ in sweep_policies}
    for tx in tx_grid:
        for name, factory in sweep_policies:
            sim = run_simulation(
                paths=paths,
                policy=factory(tx),
                flow_cfg=flow_cfg,
                estimator_cfg=est_cfg,
                seed=seed + 77,
                verify_quotes_no_arb=True,
            )
            row = sim.summary_metrics()
            row["tx_bps"] = tx
            tx_sweep[name].append(row)

    # Risk-return Pareto frontier at tx = 4.0 bps
    pareto_tx = 4.0
    fixed_intervals = [1, 2, 4, 8, 16, 32]
    ww_aversions = [0.008, 0.025, 0.08, 0.25, 0.80, 2.50]

    pareto_fixed: list[dict[str, float]] = []
    for k in fixed_intervals:
        sim = run_simulation(
            paths=paths,
            policy=PolicyConfig(name="fixed_interval", hedge_tx_cost_bps=pareto_tx, hedge_interval=k),
            flow_cfg=flow_cfg,
            estimator_cfg=est_cfg,
            seed=seed + 77,
            verify_quotes_no_arb=True,
        )
        m = sim.summary_metrics()
        m["param"] = float(k)
        pareto_fixed.append(m)

    pareto_ww: list[dict[str, float]] = []
    for g in ww_aversions:
        sim = run_simulation(
            paths=paths,
            policy=PolicyConfig(name="whalley_wilmott", hedge_tx_cost_bps=pareto_tx, risk_aversion=g),
            flow_cfg=flow_cfg,
            estimator_cfg=est_cfg,
            seed=seed + 77,
            verify_quotes_no_arb=True,
        )
        m = sim.summary_metrics()
        m["param"] = float(g)
        pareto_ww.append(m)

    full_at_pareto = run_simulation(
        paths=paths,
        policy=PolicyConfig(name="full_desk", hedge_tx_cost_bps=pareto_tx, risk_aversion=0.08),
        flow_cfg=flow_cfg,
        estimator_cfg=est_cfg,
        seed=seed + 77,
        verify_quotes_no_arb=True,
    ).summary_metrics()

    return {
        "n_paths": n_paths,
        "seed": seed,
        "tx_grid_bps": tx_grid,
        "tx_sweep": tx_sweep,
        "pareto_tx_bps": pareto_tx,
        "pareto_fixed": pareto_fixed,
        "pareto_ww": pareto_ww,
        "pareto_full_desk": full_at_pareto,
    }


def run_experiment_3(n_paths: int = 1000, seed: int = 303) -> dict[str, Any]:
    """Experiment 3: Informed Vol-Flow Adverse Selection & Online Bayesian Defense (alpha=0..0.5)."""
    strikes = default_strikes(100.0, n_strikes=9, span_pct=0.12)
    mcfg = MarketConfig(
        strikes=strikes,
        f0=100.0,
        ttm0=14.0 / 365.0,
        n_steps=192,
        regime_mode="regime_switch",
    )
    paths = simulate_market_paths(mcfg, n_paths=n_paths, seed=seed)
    est_cfg = EstimatorConfig(sigma_calm=mcfg.sigma_calm, sigma_stress=mcfg.sigma_stress)

    alphas = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50]
    policies = {
        "fixed_interval": PolicyConfig(name="fixed_interval", hedge_tx_cost_bps=2.0, hedge_interval=1),
        "whalley_wilmott": PolicyConfig(name="whalley_wilmott", hedge_tx_cost_bps=2.0, risk_aversion=0.08),
        "full_desk_no_bayes": PolicyConfig(
            name="full_desk_no_bayes",
            hedge_tx_cost_bps=2.0,
            risk_aversion=0.08,
            use_bayesian_filter=False,
        ),
        "full_desk": PolicyConfig(
            name="full_desk",
            hedge_tx_cost_bps=2.0,
            risk_aversion=0.08,
            use_bayesian_filter=True,
        ),
    }

    alpha_sweep: dict[str, list[dict[str, float]]] = {name: [] for name in policies}
    for a in alphas:
        fcfg = FlowConfig(alpha_informed=a, uninformed_buy_bias=0.05)
        for name, pcfg in policies.items():
            sim = run_simulation(
                paths=paths,
                policy=pcfg,
                flow_cfg=fcfg,
                estimator_cfg=est_cfg,
                seed=seed + 99,
                verify_quotes_no_arb=True,
            )
            row = sim.summary_metrics()
            row["alpha"] = a
            alpha_sweep[name].append(row)

    # Pick a clean diagnostic path that transitions between calm and stressed regimes
    regime_switches = np.sum(np.abs(np.diff(paths.regimes, axis=1)), axis=1)
    stress_frac = np.mean(paths.regimes, axis=1)
    candidates = np.where((regime_switches >= 2) & (stress_frac >= 0.25) & (stress_frac <= 0.65))[0]
    diag_idx = int(candidates[0]) if candidates.size > 0 else 0

    single_paths = type(paths)(
        forwards=paths.forwards[diag_idx : diag_idx + 1].copy(),
        atm_ivs=paths.atm_ivs[diag_idx : diag_idx + 1].copy(),
        strike_vols=paths.strike_vols[diag_idx : diag_idx + 1].copy(),
        regimes=paths.regimes[diag_idx : diag_idx + 1].copy(),
        inst_vols=paths.inst_vols[diag_idx : diag_idx + 1].copy(),
        jump_sizes=paths.jump_sizes[diag_idx : diag_idx + 1].copy(),
        ttms=paths.ttms.copy(),
        strikes=paths.strikes.copy(),
        ref_half_spreads=paths.ref_half_spreads.copy(),
        dt_years=paths.dt_years,
        rate=paths.rate,
    )
    diag_sim = run_simulation(
        paths=single_paths,
        policy=policies["full_desk"],
        flow_cfg=FlowConfig(alpha_informed=0.30, uninformed_buy_bias=0.05),
        estimator_cfg=est_cfg,
        seed=seed + 555,
        verify_quotes_no_arb=True,
        record_trace=True,
    )
    assert diag_sim.trace is not None
    diag_trace = {
        "path_index": diag_idx,
        "forwards": diag_sim.trace.forwards.tolist(),
        "atm_ivs": diag_sim.trace.atm_ivs.tolist(),
        "true_regime": diag_sim.trace.true_regime.tolist(),
        "p_stress": diag_sim.trace.p_stress.tolist(),
        "p_regime": diag_sim.trace.p_regime.tolist(),
        "p_toxic": diag_sim.trace.p_toxic.tolist(),
        "spread_mult": diag_sim.trace.spread_mult.tolist(),
        "cum_pnl": diag_sim.trace.cum_pnl.tolist(),
    }

    return {
        "n_paths": n_paths,
        "seed": seed,
        "alphas": alphas,
        "alpha_sweep": alpha_sweep,
        "diagnostic_trace": diag_trace,
    }


def run_experiment_4(
    n_replay_paths: int = 500,
    n_mc_paths: int = 1000,
    seed: int = 404,
) -> dict[str, Any]:
    """Experiment 4: Real Deribit 2026-11-25 BTC & ETH Smile Replay & Calibrated Stress MC."""
    datasets = load_deribit_calibration()
    policies = _base_policies(tx_bps=2.0)

    out: dict[str, Any] = {
        "n_replay_paths": n_replay_paths,
        "n_mc_paths": n_mc_paths,
        "seed": seed,
        "assets": {},
    }

    for idx, key in enumerate(("BTC_4DEC26", "ETH_4DEC26")):
        ds = datasets[key]

        # Part 4A: 70-minute live historical smile replay (10s bars, 419 steps)
        replay_paths = build_deribit_replay_paths(ds, n_paths=n_replay_paths)
        replay_flow = FlowConfig(
            alpha_informed=0.25,
            base_arrival_rate=0.04,
            uninformed_buy_bias=0.08,
            lookahead_steps=6,  # 60s forward lookahead on 10s bars
            signal_noise_iv=0.003,
        )
        # Strictly causal estimator initialization using ONLY t=0 market observables
        # (never future realized_vol_annualized of the replay window!)
        est_replay = EstimatorConfig(
            sigma_calm=ds.initial_atm_iv * 0.90,
            sigma_stress=ds.initial_atm_iv * 1.65,
        )

        replay_metrics: dict[str, dict[str, float]] = {}
        for pol_name, pol_cfg in policies.items():
            sim = run_simulation(
                paths=replay_paths,
                policy=pol_cfg,
                flow_cfg=replay_flow,
                estimator_cfg=est_replay,
                seed=seed + idx * 50,
                verify_quotes_no_arb=True,
            )
            replay_metrics[pol_name] = sim.summary_metrics()

        # Part 4B: Full-session (48h) stochastic-vol/jump MC anchored to Deribit strike/smile/spread geometry
        mc_paths = simulate_deribit_calibrated_mc(
            ds=ds,
            n_paths=n_mc_paths,
            n_steps=192,
            dt_minutes=15.0,
            seed=seed + 1000 + idx * 50,
        )
        mc_flow = FlowConfig(alpha_informed=0.25, uninformed_buy_bias=0.06)
        est_mc = EstimatorConfig(
            sigma_calm=ds.initial_atm_iv * 0.92,
            sigma_stress=max(ds.realized_vol_annualized * 1.35, ds.initial_atm_iv * 1.65),
        )

        mc_metrics: dict[str, dict[str, float]] = {}
        for pol_name, pol_cfg in policies.items():
            sim = run_simulation(
                paths=mc_paths,
                policy=pol_cfg,
                flow_cfg=mc_flow,
                estimator_cfg=est_mc,
                seed=seed + 2000 + idx * 50,
                verify_quotes_no_arb=True,
            )
            mc_metrics[pol_name] = sim.summary_metrics()

        out["assets"][key] = {
            "currency": ds.currency,
            "expiry": ds.expiry,
            "start_utc": ds.start_utc,
            "end_utc": ds.end_utc,
            "initial_forward": ds.initial_forward,
            "initial_ttm_days": ds.initial_ttm_years * 365.0,
            "initial_atm_iv": ds.initial_atm_iv,
            "realized_vol_annualized": ds.realized_vol_annualized,
            "mean_skew_b1": ds.mean_skew_b1,
            "mean_curvature_b2": ds.mean_curvature_b2,
            "deribit_parity_median_err_usd": ds.deribit_parity_median_err_usd,
            "strikes": ds.strikes.tolist(),
            "init_strike_ivs": ds.mark_iv_matrix[0].tolist(),
            "call_half_spread_usd": ds.call_half_spread_usd.tolist(),
            "put_half_spread_usd": ds.put_half_spread_usd.tolist(),
            "forward_path": ds.forward_path.tolist(),
            "dvol_path": ds.dvol_path.tolist(),
            "atm_iv_path": ds.atm_iv_path.tolist(),
            "replay_metrics": replay_metrics,
            "mc_metrics": mc_metrics,
        }

    return out


def run_experiment_5(n_paths: int = 1000, seed: int = 505) -> dict[str, Any]:
    """Experiment 5: Sticky-Delta vs. Sticky-Strike Shadow Delta Hedging under Spot-Vol Leverage."""
    strikes = default_strikes(100.0, n_strikes=9, span_pct=0.12)
    flow_cfg = FlowConfig(alpha_informed=0.05, uninformed_buy_bias=0.08)
    rhos = [0.0, -0.4, -0.7]
    sigma0 = 0.50
    xi_v = 1.80
    iv_speed = 0.95

    policies = {
        "fixed_bs": PolicyConfig(name="fixed_interval", hedge_tx_cost_bps=2.0, hedge_interval=1, use_shadow_delta=False),
        "fixed_shadow": PolicyConfig(name="fixed_interval", hedge_tx_cost_bps=2.0, hedge_interval=1, use_shadow_delta=True),
        "ww_bs": PolicyConfig(name="whalley_wilmott", hedge_tx_cost_bps=2.0, risk_aversion=0.08, use_shadow_delta=False),
        "ww_shadow": PolicyConfig(name="whalley_wilmott", hedge_tx_cost_bps=2.0, risk_aversion=0.08, use_shadow_delta=True),
    }

    regimes_out: dict[str, list[dict[str, Any]]] = {}
    diag_traces: dict[str, dict[str, Any]] = {}

    for dyn_idx, dyn in enumerate(("sticky_delta", "sticky_strike")):
        dyn_typed: SmileDynamics = dyn  # type: ignore[assignment]
        rows: list[dict[str, Any]] = []
        for rho_idx, rho in enumerate(rhos):
            # Heston/SABR short-maturity skew b1 ~ 0.5 * (rho * xi_v / (2 * sigma0)) (Bergomi SSR ~ 2)
            skew_b1 = 0.5 * (rho * xi_v / (2.0 * sigma0))
            true_beta_atm = iv_speed * (rho * xi_v / (2.0 * sigma0))
            mcfg = MarketConfig(
                strikes=strikes,
                f0=100.0,
                ttm0=14.0 / 365.0,
                n_steps=192,
                regime_mode="calm",
                sigma_calm=sigma0,
                kappa_v=5.0,
                xi_v=xi_v,
                rho_sv=rho,
                iv_adjust_speed=iv_speed,
                skew_b1=skew_b1,
                curv_b2=2.0,
                smile_dynamics=dyn_typed,
            )
            paths = simulate_market_paths(mcfg, n_paths=n_paths, seed=seed + dyn_idx * 100 + rho_idx * 10)
            est_cfg = EstimatorConfig(sigma_calm=sigma0, sigma_stress=0.90)

            pol_metrics: dict[str, dict[str, float]] = {}
            for pname, pcfg in policies.items():
                sim = run_simulation(
                    paths=paths,
                    policy=pcfg,
                    flow_cfg=flow_cfg,
                    estimator_cfg=est_cfg,
                    seed=seed + 500 + rho_idx,
                    verify_quotes_no_arb=True,
                )
                pol_metrics[pname] = sim.summary_metrics()

            fx_bs = pol_metrics["fixed_bs"]
            fx_sh = pol_metrics["fixed_shadow"]
            ww_bs = pol_metrics["ww_bs"]
            ww_sh = pol_metrics["ww_shadow"]

            rows.append(
                {
                    "rho": rho,
                    "skew_b1": round(skew_b1, 4),
                    "true_beta_atm": round(true_beta_atm, 4),
                    "policies": pol_metrics,
                    "fixed_dvtx_red_pct": float(
                        (1.0 - fx_sh["std_delta_vega_tx"] / max(fx_bs["std_delta_vega_tx"], 1e-12)) * 100.0
                    ),
                    "fixed_std_red_pct": float(
                        (1.0 - fx_sh["std_pnl"] / max(fx_bs["std_pnl"], 1e-12)) * 100.0
                    ),
                    "fixed_cvar_gain": float(fx_sh["cvar05_pnl"] - fx_bs["cvar05_pnl"]),
                    "ww_dvtx_red_pct": float(
                        (1.0 - ww_sh["std_delta_vega_tx"] / max(ww_bs["std_delta_vega_tx"], 1e-12)) * 100.0
                    ),
                    "ww_std_red_pct": float(
                        (1.0 - ww_sh["std_pnl"] / max(ww_bs["std_pnl"], 1e-12)) * 100.0
                    ),
                    "ww_cvar_gain": float(ww_sh["cvar05_pnl"] - ww_bs["cvar05_pnl"]),
                }
            )

            # Capture a clean single-path diagnostic trace at rho = -0.7 for Panel C
            if rho == -0.7:
                # Pick a path with a clear spot drawdown so spot-vol leverage protection is visible
                min_ret = np.min(paths.forwards / 100.0 - 1.0, axis=1)
                diag_idx = int(np.argsort(min_ret)[max(0, n_paths // 10)])
                single_p = type(paths)(
                    forwards=paths.forwards[diag_idx : diag_idx + 1].copy(),
                    atm_ivs=paths.atm_ivs[diag_idx : diag_idx + 1].copy(),
                    strike_vols=paths.strike_vols[diag_idx : diag_idx + 1].copy(),
                    regimes=paths.regimes[diag_idx : diag_idx + 1].copy(),
                    inst_vols=paths.inst_vols[diag_idx : diag_idx + 1].copy(),
                    jump_sizes=paths.jump_sizes[diag_idx : diag_idx + 1].copy(),
                    ttms=paths.ttms.copy(),
                    strikes=paths.strikes.copy(),
                    ref_half_spreads=paths.ref_half_spreads.copy(),
                    dt_years=paths.dt_years,
                    rate=paths.rate,
                )
                tr_bs = run_simulation(
                    single_p,
                    policies["fixed_bs"],
                    flow_cfg,
                    est_cfg,
                    seed=seed + 777,
                    verify_quotes_no_arb=True,
                    record_trace=True,
                )
                tr_sh = run_simulation(
                    single_p,
                    policies["fixed_shadow"],
                    flow_cfg,
                    est_cfg,
                    seed=seed + 777,
                    verify_quotes_no_arb=True,
                    record_trace=True,
                )
                assert tr_bs.trace is not None and tr_sh.trace is not None
                assert tr_sh.trace.shadow_beta_level is not None and tr_sh.trace.shadow_lambda_slide is not None
                diag_traces[dyn] = {
                    "path_index": diag_idx,
                    "true_beta_atm": true_beta_atm,
                    "forwards": tr_sh.trace.forwards.tolist(),
                    "atm_ivs": tr_sh.trace.atm_ivs.tolist(),
                    "shadow_beta_level": tr_sh.trace.shadow_beta_level.tolist(),
                    "shadow_lambda_slide": tr_sh.trace.shadow_lambda_slide.tolist(),
                    "cum_pnl_bs": tr_bs.trace.cum_pnl.tolist(),
                    "cum_pnl_shadow": tr_sh.trace.cum_pnl.tolist(),
                }

        regimes_out[dyn] = rows

    # Pure sticky-delta smile-slide ablation at rho = 0 with fixed steep put skew b1 = -0.65
    pure_sd_cfg = MarketConfig(
        strikes=strikes,
        f0=100.0,
        ttm0=14.0 / 365.0,
        n_steps=192,
        regime_mode="calm",
        sigma_calm=sigma0,
        kappa_v=5.0,
        xi_v=0.60,
        rho_sv=0.0,
        iv_adjust_speed=iv_speed,
        skew_b1=-0.65,
        curv_b2=2.0,
        smile_dynamics="sticky_delta",
    )
    pure_sd_paths = simulate_market_paths(pure_sd_cfg, n_paths=n_paths, seed=seed + 900)
    pure_sd_metrics: dict[str, dict[str, float]] = {}
    for pname, pcfg in policies.items():
        sim = run_simulation(
            paths=pure_sd_paths,
            policy=pcfg,
            flow_cfg=flow_cfg,
            estimator_cfg=EstimatorConfig(sigma_calm=sigma0, sigma_stress=0.90),
            seed=seed + 901,
            verify_quotes_no_arb=True,
        )
        pure_sd_metrics[pname] = sim.summary_metrics()
    pure_sd_out = {
        "rho": 0.0,
        "skew_b1": -0.65,
        "policies": pure_sd_metrics,
        "fixed_dvtx_red_pct": float(
            (1.0 - pure_sd_metrics["fixed_shadow"]["std_delta_vega_tx"] / max(pure_sd_metrics["fixed_bs"]["std_delta_vega_tx"], 1e-12)) * 100.0
        ),
        "ww_dvtx_red_pct": float(
            (1.0 - pure_sd_metrics["ww_shadow"]["std_delta_vega_tx"] / max(pure_sd_metrics["ww_bs"]["std_delta_vega_tx"], 1e-12)) * 100.0
        ),
    }

    return {
        "n_paths": n_paths,
        "seed": seed,
        "rhos": rhos,
        "regimes": regimes_out,
        "pure_sticky_delta_rho0": pure_sd_out,
        "diagnostic_traces": diag_traces,
    }


def run_experiment_6(n_paths: int = 1000, seed: int = 606) -> dict[str, Any]:
    """Experiment 6: Two-Expiry Calendar Book (7d + 30d) & Cross-Expiry Gamma/Vega Hedging."""
    strikes = default_strikes(100.0, n_strikes=7, span_pct=0.12)
    cal_cfg = CalendarMarketConfig(
        strikes=strikes,
        f0=100.0,
        ttm_front0=7.0 / 365.0,
        ttm_back0=30.0 / 365.0,
        n_steps=192,
        regime_mode="vol_jump",
        back_spread_vol_pts=0.0090,
    )
    paths = simulate_calendar_market_paths(cal_cfg, n_paths=n_paths, seed=seed)
    flow_cfg = FlowConfig(alpha_informed=0.20, uninformed_buy_bias=0.08)
    est_cfg = EstimatorConfig(sigma_calm=cal_cfg.sigma_calm, sigma_stress=cal_cfg.sigma_stress)

    # Verify global total-variance monotonicity w(k, T_back) >= w(k, T_front) across 100% of paths/steps/strikes
    w_front_all = (paths.strike_vols_front**2) * paths.ttms_front[np.newaxis, :, np.newaxis]
    w_back_all = (paths.strike_vols_back**2) * paths.ttms_back[np.newaxis, :, np.newaxis]
    min_calendar_var_gap = float(np.min(w_back_all - w_front_all))

    named_policies = [
        CalendarPolicyConfig(
            label="spot_delta_fixed",
            base_policy=PolicyConfig(name="fixed_interval", hedge_tx_cost_bps=2.0, hedge_interval=1),
            enable_calendar_hedge=False,
        ),
        CalendarPolicyConfig(
            label="spot_delta_ww",
            base_policy=PolicyConfig(name="whalley_wilmott", hedge_tx_cost_bps=2.0, risk_aversion=0.08),
            enable_calendar_hedge=False,
        ),
        CalendarPolicyConfig(
            label="cal_hedge_loose",
            base_policy=PolicyConfig(name="whalley_wilmott", hedge_tx_cost_bps=2.0, risk_aversion=0.08),
            enable_calendar_hedge=True,
            gamma_hedge_thresh_mult=20.0,
            vega_hedge_thresh_mult=25.0,
            hedge_target_frac=0.50,
        ),
        CalendarPolicyConfig(
            label="cal_hedge_balanced",
            base_policy=PolicyConfig(name="whalley_wilmott", hedge_tx_cost_bps=2.0, risk_aversion=0.08),
            enable_calendar_hedge=True,
            gamma_hedge_thresh_mult=6.0,
            vega_hedge_thresh_mult=7.5,
            hedge_target_frac=0.50,
        ),
        CalendarPolicyConfig(
            label="cal_hedge_tight",
            base_policy=PolicyConfig(name="whalley_wilmott", hedge_tx_cost_bps=2.0, risk_aversion=0.08),
            enable_calendar_hedge=True,
            gamma_hedge_thresh_mult=2.0,
            vega_hedge_thresh_mult=2.5,
            hedge_target_frac=0.40,
        ),
        CalendarPolicyConfig(
            label="cal_full_desk",
            base_policy=PolicyConfig(name="full_desk", hedge_tx_cost_bps=2.0, risk_aversion=0.08),
            enable_calendar_hedge=True,
            gamma_hedge_thresh_mult=6.0,
            vega_hedge_thresh_mult=7.5,
            hedge_target_frac=0.50,
        ),
    ]

    policy_summary: dict[str, dict[str, float]] = {}
    pnl_samples: dict[str, list[float]] = {}
    for cp in named_policies:
        res = run_calendar_simulation(
            paths=paths,
            cal_policy=cp,
            flow_cfg=flow_cfg,
            estimator_cfg=est_cfg,
            seed=seed + 700,
            verify_no_arb=True,
        )
        policy_summary[cp.label] = res.summary_metrics()
        pnl_samples[cp.label] = res.attribution.exact_total_pnl.tolist()

    # Spread-cost vs. Tail-CVaR Pareto frontier sweep over cross-expiry Gamma/Vega trigger thresholds
    thresh_grid: list[float | None] = [None, 45.0, 30.0, 20.0, 12.0, 6.0, 3.0, 1.5]
    frontier_rows: list[dict[str, float]] = []
    for mult in thresh_grid:
        if mult is None:
            cp = CalendarPolicyConfig(
                label="spot_only",
                base_policy=PolicyConfig(name="whalley_wilmott", hedge_tx_cost_bps=2.0, risk_aversion=0.08),
                enable_calendar_hedge=False,
            )
            thresh_val = -1.0  # sentinel for infinity / disabled
        else:
            cp = CalendarPolicyConfig(
                label=f"mult_{mult:g}",
                base_policy=PolicyConfig(name="whalley_wilmott", hedge_tx_cost_bps=2.0, risk_aversion=0.08),
                enable_calendar_hedge=True,
                gamma_hedge_thresh_mult=mult,
                vega_hedge_thresh_mult=mult * 1.25,
                hedge_target_frac=0.50,
            )
            thresh_val = mult
        res = run_calendar_simulation(
            paths=paths,
            cal_policy=cp,
            flow_cfg=flow_cfg,
            estimator_cfg=est_cfg,
            seed=seed + 700,
            verify_no_arb=True,
        )
        row = res.summary_metrics()
        row["thresh_mult"] = thresh_val
        frontier_rows.append(row)

    # Snapshot mean initial and peak-stress front vs back smiles & total variance for Panel A
    peak_idx = int(np.argmax(np.max(paths.atm_ivs_front, axis=1)))
    peak_step = int(np.argmax(paths.atm_ivs_front[peak_idx]))
    surface_snapshot = {
        "strikes": strikes.tolist(),
        "ttm_front_days": float(cal_cfg.ttm_front0 * 365.0),
        "ttm_back_days": float(cal_cfg.ttm_back0 * 365.0),
        "init_iv_front": np.mean(paths.strike_vols_front[:, 0, :], axis=0).tolist(),
        "init_iv_back": np.mean(paths.strike_vols_back[:, 0, :], axis=0).tolist(),
        "init_w_front": (np.mean(w_front_all[:, 0, :], axis=0)).tolist(),
        "init_w_back": (np.mean(w_back_all[:, 0, :], axis=0)).tolist(),
        "peak_iv_front": paths.strike_vols_front[peak_idx, peak_step, :].tolist(),
        "peak_iv_back": paths.strike_vols_back[peak_idx, peak_step, :].tolist(),
        "peak_w_front": w_front_all[peak_idx, peak_step, :].tolist(),
        "peak_w_back": w_back_all[peak_idx, peak_step, :].tolist(),
        "min_calendar_var_gap": min_calendar_var_gap,
    }

    return {
        "n_paths": n_paths,
        "seed": seed,
        "ttm_front_days": float(cal_cfg.ttm_front0 * 365.0),
        "ttm_back_days": float(cal_cfg.ttm_back0 * 365.0),
        "min_calendar_var_gap": min_calendar_var_gap,
        "policies": policy_summary,
        "threshold_frontier": frontier_rows,
        "surface_snapshot": surface_snapshot,
        "pnl_samples": pnl_samples,
    }


def run_all_experiments(
    output_dir: Path,
    scale: ExperimentScale | None = None,
) -> dict[str, Any]:
    """Run all 6 experiments, save structured JSON metrics, and return combined payload."""
    sc = scale or ExperimentScale()
    output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"[1/6] Running Experiment 1: Hidden Gamma Trap (N={sc.n_exp1} paths/regime)...")
    exp1 = run_experiment_1(n_paths=sc.n_exp1)

    print(f"[2/6] Running Experiment 2: Hedging-Band vs Tx-Cost Pareto Frontier (N={sc.n_exp2})...")
    exp2 = run_experiment_2(n_paths=sc.n_exp2)

    print(f"[3/6] Running Experiment 3: Informed Vol-Flow Adverse Selection & Bayesian Defense (N={sc.n_exp3})...")
    exp3 = run_experiment_3(n_paths=sc.n_exp3)

    print(f"[4/6] Running Experiment 4: Real Deribit 2026-11-25 BTC/ETH Replay & Stress MC (N={sc.n_exp4_replay}/{sc.n_exp4_mc})...")
    exp4 = run_experiment_4(n_replay_paths=sc.n_exp4_replay, n_mc_paths=sc.n_exp4_mc)

    print(f"[5/6] Running Experiment 5: Sticky-Delta vs Sticky-Strike Shadow Delta Hedging (N={sc.n_exp5})...")
    exp5 = run_experiment_5(n_paths=sc.n_exp5)

    print(f"[6/6] Running Experiment 6: Two-Expiry Calendar Book & Cross-Expiry Hedging (N={sc.n_exp6})...")
    exp6 = run_experiment_6(n_paths=sc.n_exp6)

    elapsed = time.perf_counter() - t0
    print(f"All 6 experiments finished in {elapsed:.1f}s.")

    # Save compact summary JSON (excluding large raw sample arrays for clean git diff)
    compact = {
        "scale": asdict(sc),
        "elapsed_seconds": round(elapsed, 2),
        "exp1": {k: v for k, v in exp1.items() if k != "pnl_samples"},
        "exp2": exp2,
        "exp3": {k: v for k, v in exp3.items() if k != "diagnostic_trace"},
        "exp4": {
            "n_replay_paths": exp4["n_replay_paths"],
            "n_mc_paths": exp4["n_mc_paths"],
            "seed": exp4["seed"],
            "assets": {
                ak: {
                    k: v
                    for k, v in av.items()
                    if k not in ("forward_path", "dvol_path", "atm_iv_path")
                }
                for ak, av in exp4["assets"].items()
            },
        },
        "exp5": {k: v for k, v in exp5.items() if k != "diagnostic_traces"},
        "exp6": {k: v for k, v in exp6.items() if k != "pnl_samples"},
    }
    (output_dir / "experiment_summary.json").write_text(
        json.dumps(compact, indent=2), encoding="utf-8"
    )

    return {
        "exp1": exp1,
        "exp2": exp2,
        "exp3": exp3,
        "exp4": exp4,
        "exp5": exp5,
        "exp6": exp6,
        "elapsed_seconds": elapsed,
    }


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for running Experiments 1-6 and rendering publication figures."""
    from optmm.plotting import render_all_figures

    parser = argparse.ArgumentParser(description="Run optmm Monte Carlo experiments and generate figures.")
    parser.add_argument("--output-dir", type=Path, default=Path("results"), help="Output directory for JSON and figures")
    parser.add_argument("--n-paths", type=int, default=1000, help="Number of Monte Carlo paths for Exps 1-3, 4B, 5, 6")
    parser.add_argument("--n-replay", type=int, default=500, help="Number of flow paths for Exp 4A live replay")
    args = parser.parse_args(argv)

    if args.n_paths <= 0:
        parser.error(f"--n-paths must be strictly positive, got {args.n_paths}")
    if args.n_replay <= 0:
        parser.error(f"--n-replay must be strictly positive, got {args.n_replay}")

    scale = ExperimentScale(
        n_exp1=args.n_paths,
        n_exp2=args.n_paths,
        n_exp3=args.n_paths,
        n_exp4_replay=args.n_replay,
        n_exp4_mc=args.n_paths,
        n_exp5=args.n_paths,
        n_exp6=args.n_paths,
    )

    results = run_all_experiments(output_dir=args.output_dir, scale=scale)
    figs = render_all_figures(results, fig_dir=args.output_dir / "figures")
    print("Generated figures:")
    for p in figs:
        print(f"  - {p} ({p.stat().st_size / 1024:.1f} KB)")
