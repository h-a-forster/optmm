# optmm

**Multi-strike options market making simulator & research suite** featuring vectorized Black-76 pricing, analytical first- and second-order Greeks, strict put-call parity & cross-strike no-arbitrage enforcement, stochastic-volatility jump regimes, informed volatility/jump order flow, a strictly causal dual-channel Bayesian regime/toxicity filter, Whalley-Wilmott (1997) transaction-cost-optimal delta hedging bands, exact P&L conservation attribution, and calibration to live Deribit BTC & ETH option books.

See [REPORT.md](REPORT.md) for the complete quantitative findings, attribution tables, and 300 DPI figures.

## Key Capabilities & Verified Invariants

| Component | Guarantee / Verification |
| :--- | :--- |
| **Black-76 Analytical Greeks** (`src/optmm/pricing.py`) | Delta, Gamma, Vega, Theta, Vanna, Volga, Charm match central finite differences to `< 1e-8` across 108 core plus extreme deep-ITM/OTM, BTC-scale, and near-expiry states; Black-76 PDE identity holds to `< 1e-12`. |
| **Put-Call Parity & Static No-Arb** | OTM-anchored pricing enforces $\|C(K) - P(K) - e^{-rT}(F - K)\| < 10^{-12}$. Arbitrage-free smile damping + parity-coupled reservation vols + hard no-cross-fair guard enforce zero conversion/reversal, vertical, and butterfly arbitrage across **100% of paths and steps** (`arb_violations == 0`). |
| **Exact P&L Conservation Law** (`src/optmm/attribution.py`) | Every path satisfies `Spread/Edge + Delta + Gamma + Theta + Vega + Vanna + Volga + Financing + Hedge TxCost + Higher-Order Residual == Exact Total MTM P&L` within `< 1e-12` (`~2.8e-14–1.7e-13` achieved via self-financing cash interest, telescoping variation-margin accounting, and Neumaier summation). |
| **Causal Online Bayesian Defense** (`src/optmm/estimator.py`) | Decoupled dual-channel Hamilton HMM (realized variance regime `p_regime` + 1-step delta-hedged fill markout & lot-size-invariant standardized vega-sweep toxicity `p_toxic`) verified strictly causal via future-mutation tests at both $\alpha = 0$ and $\alpha > 0$. |
| **Hedging & Desk Policies** (`src/optmm/policies.py`) | Compares `unhedged`, `fixed_interval`, scale-invariant `whalley_wilmott` boundary hedging, and `full_desk` (decoupled regime/toxicity spread defense + spread-relative inventory skew + regime-adaptive WW band + hard vega/gamma limits). |
| **Real Deribit Calibration** (`src/optmm/deribit.py`) | Calibrated to live 2026-11-25 06:55–08:05 UTC Deribit `BTC-4DEC26` and `ETH-4DEC26` 9-strike books using liquid OTM-anchored parity half-spreads (`data/deribit_2026_11_25_calibration.json`). |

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

- **Exp 1 — Hidden Gamma Trap (`N = 1000`):** In vol-jump stress, `full_desk` stays actively quoting (`43.9%` fill retention, `+$16.48` mean P&L), raises Sharpe **4.6×** from `+0.82` (fixed-interval) / `+0.19` (unhedged) to **`+3.77`**, and flips 5% CVaR positive (**`+$4.93`** vs. `-$42.83`), while reaching **`+8.45`** Sharpe (`100.0%` win rate, `89.6%` fill retention) in calm regimes.
- **Exp 2 — Hedging-Band Pareto Frontier (`N = 1000`):** At `10 bps` underlying hedge cost, `whalley_wilmott` cuts hedge drag by **84.6%** vs. 1-step fixed hedging (`$2.83` vs. `$18.36`), turning `-$10.13` into `+$4.45` and dominating `k = 1..8` on hedging tracking error `Std(Δ + Tx)`; `full_desk` cuts total P&L volatility by **5.6×**.
- **Exp 3 — Informed Vol-Flow & Vol-Crush Whipsaw (`N = 1000`):** Isolating the Bayesian filter reveals that static inventory skewing alone suffers a vol-crush whipsaw (`-$61.52` at $\alpha = 50\%$); adding the causal Bayesian estimator recovers **`+$30.08`** (`48.9%` of the loss, `-$31.44` with the lowest toxic fill share `38.9%`) and cuts 5% CVaR by **2.5×** vs. fixed-interval (`-$92.0` vs. `-$228.0`).
- **Exp 4 — Real Deribit 2026-11-25 BTC & ETH Replay & Stress MC (`N = 500 / 1000`):** Using liquid OTM-anchored spreads and strictly causal $t=0$ estimator parameters, `full_desk` achieves **`+8.06` Sharpe** on BTC live replay (`68.5%` fill retention) and on calibrated 48h stress MC delivers **`+1.24` Sharpe on BTC** (`5.2×` fixed-interval; `5% CVaR = -$6,428.3` vs. `-$92,143.9`) and **`+0.35` Sharpe on ETH** (`3.6×` fixed-interval; `5% CVaR = -$542.1` vs. `-$3,349.6`).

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
│   ├── test_pricing.py                       # 117 tests: Greeks (<1e-8 vs FD), PDE, parity, IV, smile no-arb
│   ├── test_engine_and_invariants.py         # 22 tests: P&L conservation, r!=0 financing, zero-arb, causality
│   └── test_experiments_smoke.py             # End-to-end smoke test of all 4 experiments & figures
├── REPORT.md                                 # Complete empirical report with tables & figures
├── AGENTS.md                                 # Verification commands & core invariants
├── backlog.md                                # Project backlog & decision log
└── pyproject.toml
```
