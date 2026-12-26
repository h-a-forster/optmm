# AGENTS.md

Repository guide for `optmm` (multi-strike options market making research engine).

## How to verify

```powershell
uv sync --python 3.12
uv run pytest
uv run ruff check src tests scripts
uv run python scripts/run_experiments.py --output-dir results
```

All tests and lint checks must pass cleanly before committing.

## Core invariants

1. **Analytical Greeks accuracy**: Black-76 analytical Delta, Gamma, Vega, Theta, Vanna, Volga, and Charm match central finite differences to `< 1e-8` across 108 core strike/maturity/volatility/rate states (`< 1e-6` across extreme deep-ITM/OTM, BTC-scale, and near-expiry states), and satisfy the Black-76 PDE identity to `< 1e-12` (`< 1e-11` relative on extreme states).
2. **Put-call parity & static/calendar no-arbitrage**:
   - At every strike $K$, pricing satisfies $|C(K) - P(K) - e^{-rT}(F - K)| < 10^{-12}$ at normalized scale (and $< 10^{-15} \cdot F$, i.e. $< 10^{-11}$ on BTC-scale forwards with $r \neq 0$).
   - Desk quotes satisfy price bounds, zero conversion/reversal arbitrage (`C_bid - P_ask <= D*(F - K) <= C_ask - P_bid`), all-pairs cross-strike vertical monotonicity/spread-cap bounds, and all-triples synthetic Call/Put butterfly convexity at every step (with strict non-finite rejection).
   - Two-expiry calendar books additionally enforce total implied variance monotonicity `w(k, T_back) >= w(k, T_front)` and quote-level calendar no-arbitrage across 100% of paths and steps (`calendar_arb_violations == 0`).
3. **Exact P&L conservation law**:
   - On every step and every simulated path (single- and two-expiry), `Spread/Edge + Delta + Gamma + Theta + Vega + Vanna + Volga + Financing + Hedge TxCost + Higher-Order Residual == Exact Total MTM P&L` within `< 1e-12` at normalized scale (`F_0 = 100`, and `< 1e-14 * F_0` / float64 ULP-scaled on BTC/ETH and large-notional runs, with self-financing cash interest `cash * (exp(r * dt) - 1)` when `r != 0` and strict non-finite rejection).
4. **Causal online estimation**:
   - Both the dual-channel Bayesian flow-toxicity / vol-regime filter and the Shadow Delta estimator (`d_sigma_imp / dF` from causal past observations and the desk's own current quoted smile slope) use strictly causal $\mathcal{F}_t$ data; never future prices or regimes.
5. **Reproducibility**:
   - Every Monte Carlo experiment accepts an explicit integer seed and produces deterministic outputs.
   - `data/deribit_2026_11_25_calibration.json` stores compact extracted market geometry so experiments run offline without external file dependencies.

## Layout

- `src/optmm/pricing.py` — Vectorized Black-76 pricer, analytical Greeks, IV solver, quoted smile slope, single-slice & calendar no-arbitrage validators.
- `src/optmm/market.py` — Stochastic volatility + jump + regime-switching + sticky-delta/sticky-strike market path generator and replay container.
- `src/optmm/flow.py` — Multi-strike order-flow model (uninformed liquidity takers + informed vol/jump flow).
- `src/optmm/estimator.py` — Online Bayesian HMM vol-regime & toxic-flow estimator + strictly causal Shadow Delta estimator.
- `src/optmm/policies.py` — Market-making & delta/shadow-delta hedging policies (`unhedged`, `fixed_interval`, `whalley_wilmott`, `full_desk`).
- `src/optmm/attribution.py` — Exact P&L attribution accumulator and conservation-law checker.
- `src/optmm/engine.py` — Multi-strike simulation runner (single-path and vectorized Monte Carlo).
- `src/optmm/calendar.py` — Two-expiry calendar book simulator and cross-expiry back-straddle gamma/vega hedging engine.
- `src/optmm/deribit.py` — Loader for calibrated Deribit option smile/replay data.
- `src/optmm/experiments.py` — Reproducible definitions for Experiments 1–6.
- `src/optmm/plotting.py` — 300 DPI publication-grade figure generation.
- `scripts/calibrate_deribit.py` — Read-only extractor from raw Deribit NDJSON snapshots to `data/deribit_2026_11_25_calibration.json`.
- `scripts/run_experiments.py` — CLI entry point to run all experiments and render figures.
