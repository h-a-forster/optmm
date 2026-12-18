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

1. **Analytical Greeks accuracy**: Black-76 analytical Delta, Gamma, Vega, Theta, Vanna, and Volga match central finite differences to `< 1e-8` relative/absolute tolerance across strikes, maturities, volatilities, and rates.
2. **Put-call parity & static no-arbitrage**:
   - At every strike $K$, pricing satisfies $|C(K) - P(K) - e^{-rT}(F - K)| < 10^{-12}$.
   - Desk quotes satisfy zero conversion/reversal arbitrage (`C_bid - P_ask <= D*(F - K) <= C_ask - P_bid`) and cross-strike monotonicity (`C_bid(K_{i+1}) <= C_ask(K_i)`, `P_bid(K_i) <= P_ask(K_{i+1})`) at every step.
3. **Exact P&L conservation law**:
   - On every step and every simulated path, `Spread/Edge + Delta + Gamma + Theta + Vega + Vanna + Volga + Financing + Hedge TxCost + Higher-Order Residual == Exact Total MTM P&L` within `< 1e-12` (with self-financing cash interest `cash * (exp(r * dt) - 1)` when `r != 0`).
4. **Causal online estimation**:
   - The Bayesian flow-toxicity / vol-regime filter uses strictly causal past observations ($\mathcal{F}_t$); never future prices or regimes.
5. **Reproducibility**:
   - Every Monte Carlo experiment accepts an explicit integer seed and produces deterministic outputs.
   - `data/deribit_2026_11_25_calibration.json` stores compact extracted market geometry so experiments run offline without external file dependencies.

## Layout

- `src/optmm/pricing.py` — Vectorized Black-76 pricer, analytical Greeks, IV solver, smile & no-arbitrage validators.
- `src/optmm/market.py` — Stochastic volatility + jump + regime-switching market path generator and replay container.
- `src/optmm/flow.py` — Multi-strike order-flow model (uninformed liquidity takers + informed vol/jump flow).
- `src/optmm/estimator.py` — Online Bayesian HMM vol-regime & toxic-flow estimator + EWMA realized vol.
- `src/optmm/policies.py` — Market-making & delta-hedging policies (`unhedged`, `fixed_interval`, `whalley_wilmott`, `full_desk`).
- `src/optmm/attribution.py` — Exact P&L attribution accumulator and conservation-law checker.
- `src/optmm/engine.py` — Multi-strike simulation runner (single-path and vectorized Monte Carlo).
- `src/optmm/deribit.py` — Loader for calibrated Deribit option smile/replay data.
- `src/optmm/experiments.py` — Reproducible definitions for Experiments 1–4.
- `src/optmm/plotting.py` — 300 DPI publication-grade figure generation.
- `scripts/calibrate_deribit.py` — Read-only extractor from raw Deribit NDJSON snapshots to `data/deribit_2026_11_25_calibration.json`.
- `scripts/run_experiments.py` — CLI entry point to run all experiments and render figures.
