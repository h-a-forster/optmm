# optmm

**Multi-strike options market making simulator & research suite** featuring vectorized Black-76 pricing, analytical first- and second-order Greeks, strict put-call parity & cross-strike no-arbitrage enforcement, stochastic-volatility jump regimes, informed volatility/jump order flow, a strictly causal dual-channel Bayesian regime/toxicity filter, Whalley-Wilmott (1997) transaction-cost-optimal delta hedging bands, exact P&L conservation attribution, and calibration to live Deribit BTC & ETH option books.

See [REPORT.md](REPORT.md) for the complete quantitative findings, attribution tables, and 300 DPI figures.

## Key Capabilities & Verified Invariants

| Component | Guarantee / Verification |
| :--- | :--- |
| **Black-76 Analytical Greeks** (`src/optmm/pricing.py`) | Delta, Gamma, Vega, Theta, Vanna, Volga, Charm match central finite differences to `< 1e-8` across 108 strike/maturity/vol/rate states; Black-76 PDE identity holds to `< 1e-12`. |
| **Put-Call Parity & Static No-Arb** | OTM-anchored pricing enforces $\|C(K) - P(K) - e^{-rT}(F - K)\| < 10^{-12}$. Parity-coupled reservation vols + hard no-cross-fair guard enforce zero conversion/reversal and zero vertical arbitrage at every step (`arb_violations == 0`). |
| **Exact P&L Conservation Law** (`src/optmm/attribution.py`) | Every path satisfies `Spread/Edge + Delta + Gamma + Theta + Vega + Vanna + Volga + Hedge TxCost + Higher-Order Residual == Exact Total MTM P&L` within `< 1e-12` (`~1e-14–1e-13` achieved via telescoping variation-margin accounting + Neumaier summation). |
| **Causal Online Bayesian Defense** (`src/optmm/estimator.py`) | Dual-channel Hamilton HMM (realized variance regime `p_regime` + 1-step fill markout & standardized vega-sweep toxicity `p_toxic`) verified strictly causal via future-mutation tests. |
| **Hedging & Desk Policies** (`src/optmm/policies.py`) | Compares `unhedged`, `fixed_interval`, scale-invariant `whalley_wilmott` boundary hedging, and `full_desk` (Bayesian toxicity + spread-relative inventory skew + regime-adaptive WW band + hard vega/gamma limits). |
| **Real Deribit Calibration** (`src/optmm/deribit.py`) | Calibrated to live 2026-11-25 06:55–08:05 UTC Deribit `BTC-4DEC26` and `ETH-4DEC26` 9-strike books (`data/deribit_2026_11_25_calibration.json`). |

## Quickstart

```powershell
# 1. Install dependencies (Python 3.12+)
uv sync --python 3.12

# 2. Run unit, Greek, no-arbitrage, causality, and P&L conservation tests
uv run pytest

# 3. Lint check
uv run ruff check src tests scripts

# 4. Run all 4 reproducible Monte Carlo experiments and render 300 DPI figures
uv run python scripts/run_experiments.py --output-dir results --n-paths 1000 --n-replay 500
```

To re-extract the Deribit calibration JSON from raw public Deribit NDJSON snapshots:

```powershell
uv run python scripts/calibrate_deribit.py --input-dir <path-to-deribit-ndjson-dir> --output data/deribit_2026_11_25_calibration.json
```

## Headline Results Summary

- **Exp 1 — Hidden Gamma Trap (`N = 1000`):** In vol-jump stress, `full_desk` raises Sharpe from `+0.19` (unhedged) / `+0.82` (fixed-interval) to **`+1.34`** and cuts 5% CVaR by **12.7×** (`-$3.38` vs. `-$42.83`) while reaching **`+7.82`** Sharpe (`100%` win rate) in calm regimes.
- **Exp 2 — Hedging-Band Pareto Frontier (`N = 1000`):** At `10 bps` underlying hedge cost, `whalley_wilmott` cuts hedge drag by **84.6%** vs. 1-step fixed hedging (`$2.83` vs. `$18.36`), turning `-$10.13` into `+$4.45`; `full_desk` cuts P&L volatility by **6.2×**.
- **Exp 3 — Informed Vol-Flow & Vol-Crush Whipsaw (`N = 1000`):** Isolating the Bayesian filter reveals that static inventory skewing alone suffers a vol-crush whipsaw (`-$61.52` at $\alpha = 50\%$); adding the causal Bayesian estimator recovers **`+$44.67`**, delivers the highest mean P&L among all policies at $\alpha \ge 40\%$, and cuts 5% CVaR by **3.6×**.
- **Exp 4 — Real Deribit 2026-11-25 BTC & ETH Replay & Stress MC (`N = 500 / 1000`):** On calibrated 48h stress sessions, `full_desk` delivers **`+2.68` Sharpe on BTC** (`5% CVaR = +$3,683` vs. `-$72,337` fixed-interval) and **`+2.15` Sharpe on ETH** (`5% CVaR = -$33` vs. `-$2,511`).

## Repository Structure

```text
optmm/
├── data/
│   └── deribit_2026_11_25_calibration.json   # Compact calibrated BTC/ETH smile & replay geometry
├── results/
│   ├── experiment_summary.json               # Full structured metrics for Experiments 1–4
│   └── figures/                              # 300 DPI publication-grade PNG figures (figs 1–4)
├── scripts/
│   ├── calibrate_deribit.py                  # Read-only Deribit NDJSON -> calibration JSON extractor
│   └── run_experiments.py                    # CLI runner for Experiments 1–4 and plotting
├── src/optmm/
│   ├── pricing.py                            # Vectorized Black-76 pricer, Greeks, IV solver, no-arb checks
│   ├── market.py                             # Stochastic-vol + jump + regime-switching path generator
│   ├── flow.py                               # Multi-strike uninformed + informed vol/jump flow model
│   ├── estimator.py                          # Strictly causal dual-channel Bayesian HMM/toxicity filter
│   ├── policies.py                           # Quoting, parity enforcement, WW bands, risk limits
│   ├── attribution.py                        # Exact P&L attribution & conservation-law verifier
│   ├── engine.py                             # Vectorized simulation runner with Neumaier summation
│   ├── deribit.py                            # Deribit replay & calibrated stress MC loader
│   ├── experiments.py                        # Reproducible definitions for Experiments 1–4
│   └── plotting.py                           # 300 DPI matplotlib figure generation
├── tests/
│   ├── test_pricing.py                       # 110 tests: Greeks (<1e-8 vs FD), PDE, parity, IV solver
│   ├── test_engine_and_invariants.py         # 18 tests: P&L conservation, zero-arb, WW, Bayesian causality
│   └── test_experiments_smoke.py             # End-to-end smoke test of all 4 experiments & figures
├── REPORT.md                                 # Complete empirical report with tables & figures
├── AGENTS.md                                 # Verification commands & core invariants
├── backlog.md                                # Project backlog & decision log
└── pyproject.toml
```
