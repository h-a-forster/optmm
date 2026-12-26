# optmm

**In plain English:** An options market maker posts live buy and sell prices on dozens of options at once, earning a small fee (the bid-ask spread) on each trade while trying not to get wiped out when prices or volatility suddenly jump. That's harder than it sounds: selling options feels like picking up steady pennies until a sudden move triggers a sharp loss ("short gamma"), hedging too often burns your profit in trading fees, and if counterparties know volatility is about to jump, naive quotes get picked off.

`optmm` is a realistic multi-strike, two-expiry options market-making simulator anchored to real Deribit Bitcoin and Ethereum option books, with exact accounting that traces every cent of profit and loss. Six reproducible experiments show:
- **Optimal hedging bands:** Waiting until risk crosses a transaction-cost-adjusted threshold cuts hedging fees by **85%** without adding risk.
- **Hidden vol-crush whipsaw:** Naive inventory skewing actually loses *more* money when volatility jumps and mean-reverts unless paired with a live toxic-flow filter.
- **Shadow Delta:** Adjusting hedges for how the volatility curve moves with spot price cuts hedging error by up to **36.5%**.
- **Calendar hedging:** Hedging risky 7-day short options with calmer 30-day options cuts crash gamma losses by **94.5%**.

<details>
<summary>Key terms (plain English)</summary>

- **Bid-ask spread:** The gap between the price a market maker buys at (bid) and sells at (ask) — the small fee earned for providing liquidity.
- **Delta (Δ) & Delta hedging:** How much an option's price moves when the underlying asset moves by $1. Delta hedging trades the underlying asset to cancel that directional exposure.
- **Gamma (Γ) / Short gamma:** How fast your Delta changes when the market moves. Being "short gamma" means big sudden price jumps accelerate your losses faster than you can hedge.
- **Vega (𝒱):** Sensitivity to changes in implied volatility (how much the market expects prices to swing).
- **Put-call parity:** An exact no-arbitrage pricing link between a call option, a put option at the same strike, and the underlying asset.
- **Shadow Delta:** Adjusting standard Black-Scholes delta for how the volatility smile itself shifts when the underlying price moves.
- **5% CVaR (Expected Shortfall):** The average loss on the worst 5% of simulated days — a measure of crash/tail risk.

</details>

---

## Technical Overview

Multi-strike, multi-expiry options market making simulator & research suite featuring vectorized Black-76 pricing, analytical first- and second-order Greeks, strict put-call parity, cross-strike & two-expiry calendar no-arbitrage enforcement, stochastic-volatility jump regimes with sticky-delta/sticky-strike dynamics, informed volatility/jump order flow, a strictly causal dual-channel Bayesian regime/toxicity filter, strictly causal Shadow Delta hedging, Whalley-Wilmott (1997) transaction-cost-optimal delta hedging bands, cross-expiry back-straddle gamma/vega hedging, exact P&L conservation attribution, and calibration to live Deribit BTC & ETH option books.

See [REPORT.md](REPORT.md) for the complete quantitative findings, attribution tables, and 300 DPI figures.

## Key Capabilities & Verified Invariants

| Component | Guarantee / Verification |
| :--- | :--- |
| **Black-76 Analytical Greeks** (`src/optmm/pricing.py`) | Delta, Gamma, Vega, Theta, Vanna, Volga, Charm match central finite differences to `< 1e-8` across 108 core states (`< 1e-6` across extreme deep-ITM/OTM, BTC-scale, and near-expiry states); Black-76 PDE identity holds to `< 1e-12` (`< 1e-11` relative on extreme states). |
| **Put-Call Parity & Static/Calendar No-Arb** | OTM-anchored pricing enforces $\|C(K) - P(K) - e^{-rT}(F - K)\| < 10^{-12}$ at normalized scale ($< 10^{-15} \cdot F$, i.e. $< 10^{-11}$ on BTC-scale forwards with $r \neq 0$). Arbitrage-free smile damping, parity-coupled reservation vols, hard no-cross-fair guard, price-bound checks, all-pairs vertical & all-triples synthetic butterfly checks, and calendar total-variance monotonicity $w(k, T_{\text{back}}) \ge w(k, T_{\text{front}})$ enforce zero arbitrage across **100% of paths and steps** (`arb_violations == 0`, `calendar_arb_violations == 0`). |
| **Exact P&L Conservation Law** (`src/optmm/attribution.py`) | Every path (single- and two-expiry) satisfies `Spread/Edge + Delta + Gamma + Theta + Vega + Vanna + Volga + Financing + Hedge TxCost + Higher-Order Residual == Exact Total MTM P&L` within `< 1e-12` at normalized scale (`2.84e-14–2.17e-13` across Exps 1–3, 5, 6) and `< 1e-14 × F₀` on BTC/ETH (with self-financing cash interest, telescoping variation-margin accounting, Neumaier summation, and strict non-finite rejection). |
| **Causal Online Bayesian & Shadow Delta** (`src/optmm/estimator.py`) | Decoupled dual-channel Hamilton HMM (`p_regime` + `p_toxic`) plus strictly causal Shadow Delta ($\Delta_{\text{shadow}} = \Delta_{\text{BS}} + \mathcal{V} \cdot d\sigma_{\text{imp}}/dF$) identifying sticky-delta vs. sticky-strike slide and spot-vol leverage from the desk's own quoted smile slope; verified bit-identical under future-mutation tests. |
| **Hedging & Calendar Desk Policies** (`src/optmm/policies.py`, `src/optmm/calendar.py`) | Compares `unhedged`, `fixed_interval`, scale-invariant `whalley_wilmott` boundary hedging, causal Shadow Delta hedging, `full_desk` Bayesian defense, and 2-expiry cross-expiry back-month ATM straddle gamma/vega hedging. |
| **Real Deribit Calibration** (`src/optmm/deribit.py`) | Calibrated to live 2026-11-25 06:55–08:05 UTC Deribit `BTC-4DEC26` and `ETH-4DEC26` 9-strike books using liquid OTM-anchored parity half-spreads (`data/deribit_2026_11_25_calibration.json`). |

## Quickstart

```powershell
# 1. Install dependencies (Python 3.12+)
uv sync --python 3.12

# 2. Run unit, Greek, no-arbitrage, causality, and P&L conservation tests
uv run pytest

# 3. Lint check
uv run ruff check src tests scripts

# 4. Run all 6 reproducible Monte Carlo experiments and render 300 DPI figures
uv run python scripts/run_experiments.py --output-dir results --n-paths 1000 --n-replay 500
```

To re-extract the Deribit calibration JSON from raw public Deribit NDJSON snapshots:

```powershell
uv run python scripts/calibrate_deribit.py --input-dir <path-to-deribit-ndjson-dir> --output data/deribit_2026_11_25_calibration.json
```

## Headline Results Summary

- **Exp 1 — Hidden Gamma Trap (`N = 1000`):** In vol-jump stress, `full_desk` stays actively quoting (`42.9%` fill retention, `+$16.22` mean P&L), raises Sharpe **4.5×** from `+0.82` (fixed-interval) / `+0.19` (unhedged) to **`+3.72`**, and flips 5% CVaR positive (**`+$4.74`** vs. `-$42.83`), while reaching **`+8.51`** Sharpe (`100.0%` win rate, `89.3%` fill retention) in calm regimes.
- **Exp 2 — Hedging-Band Pareto Frontier (`N = 1000`):** At `10 bps` underlying hedge cost, `whalley_wilmott` cuts hedge drag by **84.6%** vs. 1-step fixed hedging (`$2.83` vs. `$18.36`), turning `-$10.13` into `+$4.45` and dominating `k = 1..8` on hedging tracking error `Std(Δ + Tx)`; `full_desk` cuts total P&L volatility by **5.7×** (`$14.46` vs. `$81.87` at `4 bps`).
- **Exp 3 — Informed Vol-Flow & Vol-Crush Whipsaw (`N = 1000`):** Isolating the Bayesian filter reveals that static inventory skewing alone suffers a vol-crush whipsaw (`-$61.52` at $\alpha = 50\%$); adding the causal Bayesian estimator recovers **`+$33.57`** (`54.6%` of the loss, `-$27.95` with the lowest toxic fill share `39.0%`) and cuts 5% CVaR by **2.6×** vs. fixed-interval (`-$86.1` vs. `-$228.0`).
- **Exp 4 — Real Deribit 2026-11-25 BTC & ETH Replay & Stress MC (`N = 500 / 1000`):** Using liquid OTM-anchored spreads and strictly causal $t=0$ estimator parameters, `full_desk` achieves **`+7.16` Sharpe** on BTC live replay (`58.7%` fill retention) and on calibrated 48h stress MC delivers **`+1.25` Sharpe on BTC** (`5.2×` fixed-interval; `5% CVaR = -$6,191.0` vs. `-$92,143.9`, `14.9×` cut) and **`+0.38` Sharpe on ETH** (`3.9×` fixed-interval; `5% CVaR = -$526.0` vs. `-$3,349.6`, `6.4×` cut).
- **Exp 5 — Sticky-Delta vs. Sticky-Strike Causal Shadow Delta (`N = 1000`):** Under $\rho = -0.7$ spot-vol leverage ($\xi_v = 1.80$), strictly causal Shadow Delta ($\Delta_{\text{shadow}} = \Delta_{\text{BS}} + \mathcal{V} \, d\sigma_{\text{imp}}/dF$) cuts spot-vol tracking error `Std(Δ + Vega + Tx)` by **`26.5%`** (fixed) / **`20.0%`** (WW) under sticky-strike (improving 5% CVaR by **`+$13.09`** / **`+$18.86`**) and **`8.4%`** / **`7.5%`** under SABR-calibrated sticky-delta (driving both regimes to the identical `~$22.7` orthogonal vol floor), plus **`36.5%`** / **`22.2%`** under a low-vol-of-vol pure sticky-delta smile-slide ablation ($\rho = 0, b_1 = -0.65, \xi_v = 0.60$), with exact conservation (`<= 1.28e-13`) and `0` arb violations.
- **Exp 6 — Two-Expiry Calendar Book (7d + 30d) & Cross-Expiry Gamma/Vega Hedging (`N = 1000`):** Enforcing `single_slice_arb_violations == 0` and `calendar_arb_violations == 0` across 100% of paths/steps ($\min(w_2 - w_1) = 1.76 \times 10^{-2}$), hedging short front-month gamma/vega via 30d ATM straddles (`6×` threshold, `$11.10` total back-month half-spread cost across `55.7` straddles) cuts Gamma bleed **94.5%** (`-$1.73` vs. `-$31.66`), raises Sharpe **3.2×** (`+2.19` vs. `+0.69`), and flips 5% CVaR from `-$53.91` to **`+$4.62`**; `cal_full_desk` reaches **`+3.81` Sharpe**, **`+$5.92` 5% CVaR**, and **`99.9%` win rate** at `$1.17` back-option spread cost.

## Repository Structure

```text
optmm/
├── data/
│   └── deribit_2026_11_25_calibration.json   # Compact calibrated BTC/ETH smile & replay geometry
├── results/
│   ├── experiment_summary.json               # Full structured metrics for Experiments 1–6
│   └── figures/                              # 300 DPI publication-grade PNG figures (figs 1–6)
├── scripts/
│   ├── calibrate_deribit.py                  # Read-only Deribit NDJSON -> calibration JSON extractor
│   └── run_experiments.py                    # CLI runner for Experiments 1–6 and plotting
├── src/optmm/
│   ├── pricing.py                            # Vectorized Black-76 pricer, Greeks, smile slope, single & calendar no-arb
│   ├── market.py                             # Stochastic-vol + jump + sticky-delta/sticky-strike path generator
│   ├── flow.py                               # Multi-strike uninformed + informed vol/jump flow model
│   ├── estimator.py                          # Strictly causal dual-channel Bayesian HMM & Shadow Delta estimators
│   ├── policies.py                           # Quoting, parity enforcement, WW bands, Shadow Delta, risk limits
│   ├── attribution.py                        # Exact P&L attribution & conservation-law verifier
│   ├── engine.py                             # Vectorized simulation runner with Neumaier summation
│   ├── calendar.py                           # Two-expiry calendar book & cross-expiry gamma/vega hedging engine
│   ├── deribit.py                            # Deribit replay & calibrated stress MC loader
│   ├── experiments.py                        # Reproducible definitions for Experiments 1–6
│   └── plotting.py                           # 300 DPI matplotlib figure generation
├── tests/
│   ├── test_pricing.py                       # 121 tests: Greeks (<1e-8 core / <1e-6 extreme), PDE, parity, IV, smile & quote no-arb
│   ├── test_engine_and_invariants.py         # 25 tests: P&L conservation, r!=0 financing, zero-arb, causality, estimator/WW guards
│   ├── test_shadow_and_calendar.py           # 29 tests: Shadow Delta & 2-expiry calendar invariants, causality, edge guards
│   └── test_experiments_smoke.py             # 2 tests: End-to-end smoke test of all 6 experiments, figures & CLI validation
├── REPORT.md                                 # Complete empirical report with tables & figures
├── AGENTS.md                                 # Verification commands & core invariants
├── backlog.md                                # Project backlog & decision log
└── pyproject.toml
```
