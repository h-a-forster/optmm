"""Vectorized multi-strike options market-making simulation engine with exact P&L conservation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from optmm.attribution import PnLAttribution
from optmm.estimator import BayesianToxicityEstimator, EstimatorConfig, ShadowDeltaEstimator
from optmm.flow import FlowConfig, precompute_informed_signals, sample_step_fills
from optmm.market import MarketPaths
from optmm.policies import PolicyConfig, compute_delta_hedge, compute_desk_quotes
from optmm.pricing import count_chain_no_arbitrage_violations, price_full_chain


@dataclass(frozen=True)
class PathTrace:
    """Step-by-step diagnostic trace of path 0 for plotting and inspection."""

    forwards: np.ndarray
    atm_ivs: np.ndarray
    true_regime: np.ndarray
    p_stress: np.ndarray
    p_regime: np.ndarray
    p_toxic: np.ndarray
    spread_mult: np.ndarray
    net_delta: np.ndarray
    port_gamma: np.ndarray
    port_vega: np.ndarray
    cum_pnl: np.ndarray
    hedge_trades: np.ndarray
    shadow_beta_level: np.ndarray | None = None
    shadow_lambda_slide: np.ndarray | None = None
    net_shadow_delta: np.ndarray | None = None


@dataclass(frozen=True)
class SimulationResult:
    """Aggregated Monte Carlo results for one policy on a set of market paths."""

    policy_name: str
    attribution: PnLAttribution
    total_option_fills: np.ndarray  # (N,) total option contracts traded
    informed_option_fills: np.ndarray  # (N,) informed contracts traded
    hedge_turnover_notional: np.ndarray  # (N,) sum |du| * F
    hedge_trade_count: np.ndarray  # (N,) number of non-zero hedge trades
    rms_net_delta: np.ndarray  # (N,) RMS unhedged net delta across steps
    max_abs_vega_util: np.ndarray  # (N,) peak |V_port| / V_limit
    max_abs_gamma_util: np.ndarray  # (N,) peak |G_port| / G_limit
    final_option_pos: np.ndarray  # (N, 2K)
    final_underlying_pos: np.ndarray  # (N,)
    arb_violations: int
    trace: PathTrace | None = None

    def summary_metrics(self) -> dict[str, float]:
        """Compute standard desk performance & risk metrics across all simulated paths."""
        pnl = self.attribution.exact_total_pnl
        mean_pnl = float(np.mean(pnl))
        std_pnl = float(np.std(pnl, ddof=1)) if pnl.size > 1 else 0.0
        sharpe = mean_pnl / std_pnl if std_pnl > 1e-12 else 0.0
        p05 = float(np.percentile(pnl, 5))
        cvar05 = float(np.mean(pnl[pnl <= p05])) if np.any(pnl <= p05) else p05
        hedge_pnl = self.attribution.delta_pnl + self.attribution.hedge_tx_cost
        spot_vol_hedge_pnl = self.attribution.delta_pnl + self.attribution.vega_pnl + self.attribution.hedge_tx_cost
        out = {
            "mean_pnl": mean_pnl,
            "std_pnl": std_pnl,
            "sharpe": sharpe,
            "median_pnl": float(np.median(pnl)),
            "p05_pnl": p05,
            "cvar05_pnl": cvar05,
            "win_rate": float(np.mean(pnl > 0.0)),
            "mean_fills": float(np.mean(self.total_option_fills)),
            "informed_fill_share": (
                float(np.sum(self.informed_option_fills) / total_fills_sum)
                if (total_fills_sum := float(np.sum(self.total_option_fills))) > 0.0
                else 0.0
            ),
            "mean_hedge_turnover": float(np.mean(self.hedge_turnover_notional)),
            "mean_hedge_count": float(np.mean(self.hedge_trade_count)),
            "mean_rms_delta": float(np.mean(self.rms_net_delta)),
            "mean_hedge_pnl": float(np.mean(hedge_pnl)),
            "std_hedge_pnl": float(np.std(hedge_pnl, ddof=1)) if hedge_pnl.size > 1 else 0.0,
            "mean_delta_vega_tx": float(np.mean(spot_vol_hedge_pnl)),
            "std_delta_vega_tx": float(np.std(spot_vol_hedge_pnl, ddof=1)) if spot_vol_hedge_pnl.size > 1 else 0.0,
            "arb_violations": float(self.arb_violations),
        }
        out.update(self.attribution.summary_means())
        return out


def _neumaier_add(acc: np.ndarray, comp: np.ndarray, x: np.ndarray) -> None:
    """In-place Neumaier compensated summation (eliminates float64 drift over hundreds of steps)."""
    t = acc + x
    mask = np.abs(acc) >= np.abs(x)
    comp += np.where(mask, (acc - t) + x, (x - t) + acc)
    acc[:] = t


def run_simulation(
    paths: MarketPaths,
    policy: PolicyConfig,
    flow_cfg: FlowConfig,
    estimator_cfg: EstimatorConfig | None = None,
    seed: int = 1001,
    verify_quotes_no_arb: bool = False,
    record_trace: bool = False,
    conservation_tol: float = 1e-12,
) -> SimulationResult:
    """Run vectorized multi-strike options MM simulation across all N paths.

    Chronology within each step t = 0 .. M-1:
    1. Desk holds pre-step inventory (q_t, u_t) valued at market state t.
    2. Market evolves (F_t, sigma_t, T_t) -> (F_{t+1}, sigma_{t+1}, T_{t+1}).
       Exact MTM change is decomposed via step-t Black-76 Greeks into Delta, Gamma,
       Theta, Vega, Vanna, Volga, and Higher-Order Residual.
    3. Bayesian estimator updates strictly causally from realized return ln(F_{t+1}/F_t)
       and previous step's fill markout + vega imbalance.
    4. Desk computes parity-consistent multi-strike quotes at state t+1.
    5. Uninformed + informed counterparties trade against desk quotes -> Spread/Edge P&L.
    6. Desk executes underlying delta hedge according to policy -> Hedge TxCost P&L.
    """
    rng = np.random.default_rng(seed)
    n_paths = paths.n_paths
    m = paths.n_steps
    n_k = paths.n_strikes
    n_contracts = 2 * n_k
    f0 = float(np.mean(paths.forwards[:, 0]))

    # Precompute noisy forward signals for informed counterparties (strictly hidden from desk)
    signals = precompute_informed_signals(paths, flow_cfg, rng)

    # Initial chain valuation at t = 0
    chain_t = price_full_chain(
        forward=paths.forwards[:, 0],
        strikes=paths.strikes,
        ttm=float(paths.ttms[0]),
        strike_vols=paths.strike_vols[:, 0, :],
        rate=paths.rate,
    )

    # Scale-invariant portfolio risk limits anchored to initial ATM contract Greeks
    atm_idx = int(np.argmin(np.abs(paths.strikes - f0)))
    atm_vega0 = float(np.mean(chain_t.vega[:, atm_idx]))
    atm_gamma0 = float(np.mean(chain_t.gamma[:, atm_idx]))
    vega_limit = policy.vega_limit_atm_mult * max(atm_vega0, 1e-8)
    gamma_limit = policy.gamma_limit_atm_mult * max(atm_gamma0, 1e-12)

    # Portfolio state (with Neumaier compensation on cash to preserve full float64 precision)
    cash = np.zeros(n_paths, dtype=np.float64)
    cash_comp = np.zeros(n_paths, dtype=np.float64)
    opt_pos = np.zeros((n_paths, n_contracts), dtype=np.float64)
    und_pos = np.zeros(n_paths, dtype=np.float64)

    # Causal Bayesian estimator & optional causal Shadow Delta estimator
    est = BayesianToxicityEstimator(n_paths=n_paths, dt_years=paths.dt_years, cfg=estimator_cfg)
    shadow_est = (
        ShadowDeltaEstimator(n_paths=n_paths, dt_years=paths.dt_years, cfg=policy.shadow_delta_cfg)
        if policy.use_shadow_delta
        else None
    )

    # Accumulators + Neumaier compensation buffers for exact P&L conservation
    attrib = PnLAttribution.zeros(n_paths)
    attrib_comp = PnLAttribution.zeros(n_paths)
    total_fills = np.zeros(n_paths, dtype=np.float64)
    informed_fills = np.zeros(n_paths, dtype=np.float64)
    hedge_turnover = np.zeros(n_paths, dtype=np.float64)
    hedge_count = np.zeros(n_paths, dtype=np.float64)
    sum_sq_delta = np.zeros(n_paths, dtype=np.float64)
    max_vega_util = np.zeros(n_paths, dtype=np.float64)
    max_gamma_util = np.zeros(n_paths, dtype=np.float64)
    arb_violations = 0

    # Optional trace of path 0
    if record_trace:
        tr_p_stress = np.zeros(m + 1, dtype=np.float64)
        tr_p_regime = np.zeros(m + 1, dtype=np.float64)
        tr_p_toxic = np.zeros(m + 1, dtype=np.float64)
        tr_spread_mult = np.ones(m + 1, dtype=np.float64)
        tr_net_delta = np.zeros(m + 1, dtype=np.float64)
        tr_gamma = np.zeros(m + 1, dtype=np.float64)
        tr_vega = np.zeros(m + 1, dtype=np.float64)
        tr_pnl = np.zeros(m + 1, dtype=np.float64)
        tr_hedge = np.zeros(m + 1, dtype=np.float64)
        tr_shadow_beta = np.zeros(m + 1, dtype=np.float64) if shadow_est is not None else None
        tr_shadow_slide = np.zeros(m + 1, dtype=np.float64) if shadow_est is not None else None
        tr_net_shadow_delta = np.zeros(m + 1, dtype=np.float64) if shadow_est is not None else None
        tr_p_stress[0] = est.p_stress[0]
        tr_p_regime[0] = est.p_regime[0]
        tr_p_toxic[0] = est.p_toxic[0]

    # Step 0 initial quoting & fills so the book starts accumulating inventory immediately
    q0 = compute_desk_quotes(
        policy=policy,
        forward=paths.forwards[:, 0],
        strikes=paths.strikes,
        ttm=float(paths.ttms[0]),
        base_vols=paths.strike_vols[:, 0, :],
        market_chain=chain_t,
        ref_half_spreads=paths.ref_half_spreads,
        option_pos=opt_pos,
        vega_limit=vega_limit,
        gamma_limit=gamma_limit,
        p_stress=est.p_stress,
        vega_pressure=est.normalized_vega_pressure,
        rate=paths.rate,
        p_regime=est.p_regime,
        p_toxic=est.p_toxic,
    )
    if verify_quotes_no_arb:
        arb_violations += count_chain_no_arbitrage_violations(
            strikes=paths.strikes,
            forwards=paths.forwards[:, 0],
            ttm=float(paths.ttms[0]),
            mid_prices=chain_t.price,
            bid_prices=q0.bid,
            ask_prices=q0.ask,
            rate=paths.rate,
        )
    dq_b0, dq_s0, inf_b0, inf_s0 = sample_step_fills(
        step=0,
        chain=chain_t,
        forward=paths.forwards[:, 0],
        desk_bid=q0.bid,
        desk_ask=q0.ask,
        bid_enabled=q0.bid_enabled,
        ask_enabled=q0.ask_enabled,
        ref_half_spreads=paths.ref_half_spreads,
        signals=signals,
        cfg=flow_cfg,
        rng=rng,
    )
    opt_pos += dq_b0 - dq_s0
    trade_cash0 = np.sum(dq_s0 * q0.ask - dq_b0 * q0.bid, axis=1)
    _neumaier_add(cash, cash_comp, trade_cash0)
    opt_mtm = np.sum(opt_pos * chain_t.price, axis=1)
    edge0 = opt_mtm + trade_cash0
    _neumaier_add(attrib.spread_edge, attrib_comp.spread_edge, edge0)
    total_fills += np.sum(dq_b0 + dq_s0, axis=1)
    informed_fills += np.sum(inf_b0 + inf_s0, axis=1)

    # Seed estimator causal memory with t=0 fills (consistent with t >= 1 ordering before hedging)
    est.update_flow(
        dq_buy=dq_b0,
        dq_sell=dq_s0,
        vega=chain_t.vega,
        current_mid=chain_t.price,
        delta=chain_t.delta,
        lot_size=flow_cfg.lot_size,
    )

    shadow_d_sigma_df0: np.ndarray | None = None
    if shadow_est is not None:
        # Feed strictly causal fair mid smile (never inventory-skewed reservation vols)
        shadow_est.seed_initial_smile(paths.strikes, paths.strike_vols[:, 0, :])
        shadow_d_sigma_df0 = shadow_est.predict_d_sigma_df(
            paths.forwards[:, 0], paths.strikes, paths.strike_vols[:, 0, :]
        )

    du0 = compute_delta_hedge(
        policy=policy,
        step=0,
        forward=paths.forwards[:, 0],
        f0=f0,
        ttm=float(paths.ttms[0]),
        option_pos=opt_pos,
        underlying_pos=und_pos,
        chain=chain_t,
        p_stress=est.p_stress,
        rate=paths.rate,
        shadow_d_sigma_df=shadow_d_sigma_df0,
    )
    tx0 = policy.tx_cost_rate * np.abs(du0) * paths.forwards[:, 0]
    und_pos += du0
    # Futures variation-margin accounting: entering a forward hedge has zero initial cash outlay
    # beyond transaction cost; subsequent mark-to-market u_t * dF flows into cash each step.
    _neumaier_add(cash, cash_comp, -tx0)
    _neumaier_add(attrib.hedge_tx_cost, attrib_comp.hedge_tx_cost, -tx0)
    hedge_turnover += np.abs(du0) * paths.forwards[:, 0]
    hedge_count += (np.abs(du0) > 1e-10).astype(np.float64)

    if record_trace:
        tr_p_stress[0] = est.p_stress[0]
        tr_p_regime[0] = est.p_regime[0]
        tr_p_toxic[0] = est.p_toxic[0]
        tr_spread_mult[0] = q0.spread_mult[0]
        tr_net_delta[0] = float(np.sum(opt_pos[0] * chain_t.delta[0]) + und_pos[0])
        tr_gamma[0] = float(np.sum(opt_pos[0] * chain_t.gamma[0]))
        tr_vega[0] = float(np.sum(opt_pos[0] * chain_t.vega[0]))
        tr_pnl[0] = float(cash[0] + cash_comp[0] + np.sum(opt_pos[0] * chain_t.price[0]))
        tr_hedge[0] = float(du0[0])
        if shadow_est is not None and shadow_d_sigma_df0 is not None:
            assert tr_shadow_beta is not None and tr_shadow_slide is not None and tr_net_shadow_delta is not None
            tr_shadow_beta[0] = float(shadow_est.beta_level[0])
            tr_shadow_slide[0] = float(shadow_est.lambda_slide[0])
            ds0_both = np.concatenate([shadow_d_sigma_df0[0], shadow_d_sigma_df0[0]])
            tr_net_shadow_delta[0] = float(
                np.sum(opt_pos[0] * (chain_t.delta[0] + chain_t.vega[0] * ds0_both)) + und_pos[0]
            )

    # Main time loop: evolve t -> t+1
    for t in range(m):
        f_prev = paths.forwards[:, t]
        f_next = paths.forwards[:, t + 1]
        df = f_next - f_prev
        vols_prev = paths.strike_vols[:, t, :]
        vols_next = paths.strike_vols[:, t + 1, :]
        dsigma_both = np.concatenate([vols_next - vols_prev, vols_next - vols_prev], axis=1)
        dt = float(paths.ttms[t] - paths.ttms[t + 1])

        chain_next = price_full_chain(
            forward=f_next,
            strikes=paths.strikes,
            ttm=float(paths.ttms[t + 1]),
            strike_vols=vols_next,
            rate=paths.rate,
        )

        # Self-financing cash interest when r != 0 (eliminates riskless conversion/box carry)
        if paths.rate != 0.0:
            cash_int = (cash + cash_comp) * float(np.expm1(paths.rate * dt))
            _neumaier_add(cash, cash_comp, cash_int)
            _neumaier_add(attrib.financing_pnl, attrib_comp.financing_pnl, cash_int)

        # Credit futures variation margin directly to cash
        vm_step = und_pos * df
        _neumaier_add(cash, cash_comp, vm_step)

        # --- Exact MTM P&L Attribution on pre-step inventory (telescopes identically with opt_mtm) ---
        opt_mtm_pre = np.sum(opt_pos * chain_next.price, axis=1)
        exact_mkt_dpnl = (opt_mtm_pre - opt_mtm) + vm_step
        opt_mtm = opt_mtm_pre

        net_delta_pre = np.sum(opt_pos * chain_t.delta, axis=1) + und_pos
        port_gamma_pre = np.sum(opt_pos * chain_t.gamma, axis=1)
        port_theta_pre = np.sum(opt_pos * chain_t.theta, axis=1)

        d_delta = net_delta_pre * df
        d_gamma = 0.5 * port_gamma_pre * (df * df)
        d_theta = port_theta_pre * dt
        d_vega = np.sum(opt_pos * chain_t.vega * dsigma_both, axis=1)
        d_vanna = np.sum(opt_pos * chain_t.vanna * dsigma_both, axis=1) * df
        d_volga = 0.5 * np.sum(opt_pos * chain_t.volga * (dsigma_both * dsigma_both), axis=1)
        d_resid = exact_mkt_dpnl - (d_delta + d_gamma + d_theta + d_vega + d_vanna + d_volga)

        _neumaier_add(attrib.delta_pnl, attrib_comp.delta_pnl, d_delta)
        _neumaier_add(attrib.gamma_pnl, attrib_comp.gamma_pnl, d_gamma)
        _neumaier_add(attrib.theta_pnl, attrib_comp.theta_pnl, d_theta)
        _neumaier_add(attrib.vega_pnl, attrib_comp.vega_pnl, d_vega)
        _neumaier_add(attrib.vanna_pnl, attrib_comp.vanna_pnl, d_vanna)
        _neumaier_add(attrib.volga_pnl, attrib_comp.volga_pnl, d_volga)
        _neumaier_add(attrib.higher_order_residual, attrib_comp.higher_order_residual, d_resid)

        sum_sq_delta += net_delta_pre * net_delta_pre

        # --- Causal Bayesian market update (return + 1-step delta-hedged markout) BEFORE quoting ---
        log_ret = np.log(f_next / f_prev)
        est.update_market(
            log_ret=log_ret,
            current_mid=chain_next.price,
            ref_half_spreads=paths.ref_half_spreads,
            df=df,
        )

        # --- Step t+1 quoting, fills, and hedging (skip new fills on terminal step m-1) ---
        if t < m - 1:
            q_dec = compute_desk_quotes(
                policy=policy,
                forward=f_next,
                strikes=paths.strikes,
                ttm=float(paths.ttms[t + 1]),
                base_vols=vols_next,
                market_chain=chain_next,
                ref_half_spreads=paths.ref_half_spreads,
                option_pos=opt_pos,
                vega_limit=vega_limit,
                gamma_limit=gamma_limit,
                p_stress=est.p_stress,
                vega_pressure=est.normalized_vega_pressure,
                rate=paths.rate,
                p_regime=est.p_regime,
                p_toxic=est.p_toxic,
            )

            if verify_quotes_no_arb:
                # Vectorized verification of zero conversion/reversal, vertical & butterfly arb on ALL paths
                arb_violations += count_chain_no_arbitrage_violations(
                    strikes=paths.strikes,
                    forwards=f_next,
                    ttm=float(paths.ttms[t + 1]),
                    mid_prices=chain_next.price,
                    bid_prices=q_dec.bid,
                    ask_prices=q_dec.ask,
                    rate=paths.rate,
                )

            dq_b, dq_s, inf_b, inf_s = sample_step_fills(
                step=t + 1,
                chain=chain_next,
                forward=f_next,
                desk_bid=q_dec.bid,
                desk_ask=q_dec.ask,
                bid_enabled=q_dec.bid_enabled,
                ask_enabled=q_dec.ask_enabled,
                ref_half_spreads=paths.ref_half_spreads,
                signals=signals,
                cfg=flow_cfg,
                rng=rng,
            )

            opt_pos += dq_b - dq_s
            trade_cash = np.sum(dq_s * q_dec.ask - dq_b * q_dec.bid, axis=1)
            _neumaier_add(cash, cash_comp, trade_cash)
            opt_mtm_post = np.sum(opt_pos * chain_next.price, axis=1)
            edge_step = (opt_mtm_post - opt_mtm) + trade_cash
            opt_mtm = opt_mtm_post
            _neumaier_add(attrib.spread_edge, attrib_comp.spread_edge, edge_step)
            total_fills += np.sum(dq_b + dq_s, axis=1)
            informed_fills += np.sum(inf_b + inf_s, axis=1)

            # Feed observed step-(t+1) fills into causal vega imbalance & delta-hedged markout tracker
            est.update_flow(
                dq_buy=dq_b,
                dq_sell=dq_s,
                vega=chain_next.vega,
                current_mid=chain_next.price,
                delta=chain_next.delta,
                lot_size=flow_cfg.lot_size,
            )

            shadow_d_sigma_df: np.ndarray | None = None
            if shadow_est is not None:
                shadow_est.update(
                    log_ret=log_ret,
                    strikes=paths.strikes,
                    res_vols=vols_next,
                )
                shadow_d_sigma_df = shadow_est.predict_d_sigma_df(
                    f_next, paths.strikes, vols_next
                )

            du = compute_delta_hedge(
                policy=policy,
                step=t + 1,
                forward=f_next,
                f0=f0,
                ttm=float(paths.ttms[t + 1]),
                option_pos=opt_pos,
                underlying_pos=und_pos,
                chain=chain_next,
                p_stress=est.p_stress,
                rate=paths.rate,
                shadow_d_sigma_df=shadow_d_sigma_df,
            )
            tx = policy.tx_cost_rate * np.abs(du) * f_next
            und_pos += du
            _neumaier_add(cash, cash_comp, -tx)
            _neumaier_add(attrib.hedge_tx_cost, attrib_comp.hedge_tx_cost, -tx)
            hedge_turnover += np.abs(du) * f_next
            hedge_count += (np.abs(du) > 1e-10).astype(np.float64)

            cur_spread_mult = q_dec.spread_mult[0]
            cur_du0 = float(du[0])
        else:
            cur_spread_mult = tr_spread_mult[t] if record_trace else 1.0
            cur_du0 = 0.0
            shadow_d_sigma_df = None
            if shadow_est is not None:
                shadow_est.update(
                    log_ret=log_ret,
                    strikes=paths.strikes,
                    res_vols=vols_next,
                )
                shadow_d_sigma_df = shadow_est.predict_d_sigma_df(f_next, paths.strikes, vols_next)

        # Track peak risk utilization
        port_vega_now = np.sum(opt_pos * chain_next.vega, axis=1)
        port_gamma_now = np.sum(opt_pos * chain_next.gamma, axis=1)
        max_vega_util = np.maximum(max_vega_util, np.abs(port_vega_now) / max(vega_limit, 1e-8))
        max_gamma_util = np.maximum(max_gamma_util, np.abs(port_gamma_now) / max(gamma_limit, 1e-12))

        if record_trace:
            tr_p_stress[t + 1] = est.p_stress[0]
            tr_p_regime[t + 1] = est.p_regime[0]
            tr_p_toxic[t + 1] = est.p_toxic[0]
            tr_spread_mult[t + 1] = cur_spread_mult
            tr_net_delta[t + 1] = float(np.sum(opt_pos[0] * chain_next.delta[0]) + und_pos[0])
            tr_gamma[t + 1] = float(port_gamma_now[0])
            tr_vega[t + 1] = float(port_vega_now[0])
            tr_pnl[t + 1] = float(cash[0] + cash_comp[0] + np.sum(opt_pos[0] * chain_next.price[0]))
            tr_hedge[t + 1] = cur_du0
            if shadow_est is not None and shadow_d_sigma_df is not None:
                assert tr_shadow_beta is not None and tr_shadow_slide is not None and tr_net_shadow_delta is not None
                tr_shadow_beta[t + 1] = float(shadow_est.beta_level[0])
                tr_shadow_slide[t + 1] = float(shadow_est.lambda_slide[0])
                ds_both = np.concatenate([shadow_d_sigma_df[0], shadow_d_sigma_df[0]])
                tr_net_shadow_delta[t + 1] = float(
                    np.sum(opt_pos[0] * (chain_next.delta[0] + chain_next.vega[0] * ds_both)) + und_pos[0]
                )

        chain_t = chain_next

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

    # Compute independent exact terminal MTM wealth and assert P&L conservation law
    attrib.exact_total_pnl = (cash + cash_comp) + np.sum(opt_pos * chain_t.price, axis=1)
    # Strictly < 1e-12 at unit/100 scale, < 1e-14 * f0 on ETH/BTC, and ULP-safe at huge lot_size/rate
    gross_mag = attrib.gross_component_magnitude
    scale_factor = max(1.0, f0 / 100.0, gross_mag / 1000.0) if np.isfinite(gross_mag) else max(1.0, f0 / 100.0)
    eff_tol = conservation_tol * scale_factor
    attrib.assert_conservation(tol=eff_tol)

    trace_obj = (
        PathTrace(
            forwards=paths.forwards[0].copy(),
            atm_ivs=paths.atm_ivs[0].copy(),
            true_regime=paths.regimes[0].copy(),
            p_stress=tr_p_stress,
            p_regime=tr_p_regime,
            p_toxic=tr_p_toxic,
            spread_mult=tr_spread_mult,
            net_delta=tr_net_delta,
            port_gamma=tr_gamma,
            port_vega=tr_vega,
            cum_pnl=tr_pnl,
            hedge_trades=tr_hedge,
            shadow_beta_level=tr_shadow_beta,
            shadow_lambda_slide=tr_shadow_slide,
            net_shadow_delta=tr_net_shadow_delta,
        )
        if record_trace
        else None
    )

    return SimulationResult(
        policy_name=policy.name,
        attribution=attrib,
        total_option_fills=total_fills,
        informed_option_fills=informed_fills,
        hedge_turnover_notional=hedge_turnover,
        hedge_trade_count=hedge_count,
        rms_net_delta=np.sqrt(sum_sq_delta / max(m, 1)),
        max_abs_vega_util=max_vega_util,
        max_abs_gamma_util=max_gamma_util,
        final_option_pos=opt_pos,
        final_underlying_pos=und_pos,
        arb_violations=arb_violations,
        trace=trace_obj,
    )
