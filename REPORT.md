# Multi-Strike Options Market Making Under Stochastic Volatility, Informed Vol-Flow, and Hedging Frictions

**Empirical & Monte Carlo Research Report (`optmm`)**

---

## Executive Summary

Options market making differs fundamentally from linear spot/futures market making: a desk quoting Calls and Puts across 5–9 strikes simultaneously must enforce cross-strike and put-call parity no-arbitrage, manage nonlinear second-order convexity (**Gamma**, **Vega**, **Vanna**, **Volga**), hedge discrete underlying delta under proportional transaction costs, and defend against informed volatility and jump counterparties.

Using a vectorized Black-76 multi-strike simulation engine (`optmm`) verified against analytical finite-difference Greeks (`< 1e-8`), zero quote-level conversion/reversal or vertical arbitrage, and an **exact P&L conservation law** (`< 1e-12` at normalized scale and `< 1e-14 × F₀` on BTC/ETH across 100% of simulated paths), we evaluate four policies across four reproducible experiments ($N = 1000$ Monte Carlo paths per configuration; $N = 500$ live replay paths) anchored to real 2026-11-25 Deribit BTC and ETH option books:

1. **Hidden Gamma Trap (Exp 1):** In calm volatility regimes, naive static-spread quoting appears profitable (`+$23.14` fixed-interval mean P&L), masking structural short-gamma exposure. Under stochastic vol-jump stress, naive **Unhedged** 5% CVaR collapses to **`-$276.70`** (Sharpe `+0.19`) and **Fixed-Interval** hedging suffers **`-$26.34`** mean Gamma bleed (`5% CVaR = -$42.83`, Sharpe `+0.82`). The **Full Desk** policy (dual-channel Bayesian filter + spread-relative inventory skew + regime-adaptive Whalley-Wilmott band + hard vega/gamma limits) raises Sharpe to **`+7.82`** in calm regimes (`100%` win rate) and **`+1.34`** in vol-jump stress while cutting 5% CVaR by **12.7×** vs. fixed-interval (`-$3.38` vs. `-$42.83`).
2. **Hedging-Band vs. Transaction-Cost Pareto Frontier (Exp 2):** Sweeping underlying hedge costs from `0` to `10 bps`, continuous 1-step delta hedging turns deeply unprofitable (`-$10.13` mean P&L at `10 bps`, paying `$18.36` in hedge drag). **Whalley-Wilmott (1997)** boundary hedging cuts hedge transaction costs by **84.6%** (`$2.83` at `10 bps`, preserving `+$4.45` mean P&L), strictly dominating fixed-interval schedules at low variance, while **Full Desk** cuts total P&L standard deviation by **6.2×** (`$13.23` vs. `$81.87`).
3. **Informed Vol-Flow Adverse Selection & the Vol-Crush Whipsaw (Exp 3):** Sweeping informed vol/jump counterparty share $\alpha \in [0, 0.50]$ uncovers a non-obvious microstructure failure mode: static inventory-skewing without a toxicity filter (**Full Desk No-Bayes**) suffers a **vol-crush whipsaw** under mean-reverting volatility—buying back short vega near volatility peaks right before informed sellers crush IV—driving mean P&L to **`-$61.52`** at $\alpha = 50\%$. Adding the strictly causal **dual-channel Bayesian estimator** (`p_regime` return-HMM + `p_toxic` markout/vega-imbalance filter) eliminates **73%** of that excess loss (`-$16.85`, beating every baseline at $\alpha \ge 40\%$) and cuts 5% CVaR by **3.6×** vs. fixed-interval (`-$63.9` vs. `-$228.0`).
4. **Real Deribit 2026-11-25 BTC & ETH Smile Replay & Stress Calibration (Exp 4):** Calibrated read-only to live 1-second BTC and ETH option books (`06:55–08:05 UTC`, containing a genuine minute-42 flash drop where 70-minute realized volatility reached `66.8%` vs. `52.7%` ATM IV on BTC and `87.8%` vs. `65.3%` on ETH), **Whalley-Wilmott** reduces live replay hedge costs by **84.8%** (`-$165` vs. `-$1,084` on BTC), while in Deribit-calibrated 48-hour stress Monte Carlo, **Full Desk** delivers **3.5–4.1× higher Sharpe** than fixed-interval hedging (`BTC SR = +2.68` with **positive 5% CVaR `+$3,683`** vs. `-$72,337`; `ETH SR = +2.15` with `5% CVaR = -$33` vs. `-$2,511`).

---

## 1. Mathematical Model & Verified Invariants

### 1.1 Black-76 Chain Pricing & Analytical Greeks

All options are priced on the underlying forward $F$ with discount factor $D = e^{-rT}$, matching Deribit and listed futures-option conventions. To eliminate catastrophic cancellation on deep in-the-money strikes, OTM contracts are evaluated directly via $\Phi(d_1), \Phi(d_2)$ and ITM contracts are derived via exact put-call parity:

$$C(K) - P(K) = D(F - K), \qquad \Delta_C(K) - \Delta_P(K) = D$$

Analytical first- and second-order Greeks ($\Delta, \Gamma, \mathcal{V}, \Theta, \text{Vanna}, \text{Volga}, \text{Charm}$) satisfy both central finite-difference checks to `< 1e-8` across 108 strike/maturity/vol/rate grid points and the Black-76 PDE identity $\Theta + \frac{1}{2}\sigma^2 F^2 \Gamma = r V$ to `< 1e-12` (`tests/test_pricing.py`).

### 1.2 Parity-Coupled Multi-Strike Quoting (Zero Static/Quote Arbitrage)

At every step, each policy prices reservation mids from a shared, arbitrage-free strike implied-volatility curve $\sigma_{\text{res}}(K)$ (falling back to a parallel vol shift if strike-local gamma skew ever threatens butterfly convexity) and sets quotes with positive half-spreads $h_{\text{bid}}, h_{\text{ask}} \ge 0$ subject to a hard **no-cross-fair guard** ($|\Delta \sigma_{\text{res}}| \le 0.75 \, h_{\text{vol,eff}}$). Because $C_{\text{bid}} \le C_{\text{res}} \le C_{\text{ask}}$ and $P_{\text{bid}} \le P_{\text{res}} \le P_{\text{ask}}$ with $C_{\text{res}}(K) - P_{\text{res}}(K) = D(F - K)$:

- Zero conversion/reversal arbitrage holds identically: $C_{\text{bid}}(K) - P_{\text{ask}}(K) \le D(F - K) \le C_{\text{ask}}(K) - P_{\text{bid}}(K)$.
- Zero cross-strike vertical arbitrage holds identically: $C_{\text{bid}}(K_{i+1}) \le C_{\text{ask}}(K_i)$ and $P_{\text{bid}}(K_i) \le P_{\text{ask}}(K_{i+1})$.
- Verified at every simulated step across all policies (`arb_violations == 0`).

### 1.3 Exact P&L Conservation Law

Using futures variation-margin accounting and telescoping MTM updates with Neumaier compensated summation (`src/optmm/engine.py`), terminal mark-to-market wealth $W_M = \text{Cash}_M + q_M^\top V_M$ decomposes identically on every path into:

$$W_M - W_0 \equiv \text{Spread/Edge} + \text{Delta} + \text{Gamma} + \text{Theta} + \text{Vega MTM} + \text{Vanna} + \text{Volga} + \text{Hedge TxCost} + \text{Higher-Order Residual}$$

Across all 100% of paths in Experiments 1–3 ($F_0 = 100$), the maximum conservation error is **`2.3 × 10⁻¹⁴` to `2.6 × 10⁻¹³`** (strictly `< 1e-12`). On smooth 5-minute diffusion steps, analytical Greeks explain **> 98%** of MTM variance (`tests/test_engine_and_invariants.py`).

### 1.4 Whalley-Wilmott Band & Dual-Channel Causal Bayesian Estimator

- **Scale-invariant Whalley-Wilmott (1997) band:** With $\gamma_{\text{CARA}} = \tilde{\gamma} / F_0$, the optimal no-trade delta half-width is:
  $$H_{\text{WW}} = \left(\frac{3}{2} \frac{e^{-rT} c_{\text{tx}} F F_0 \Gamma_{\text{port}}^2}{\tilde{\gamma}}\right)^{1/3}$$
  When $|\Delta_{\text{net}}| > H_{\text{WW}}$, the desk hedges **only to the band boundary** ($\pm H_{\text{WW}}$), cutting turnover via singular control while smoothly recovering frictionless continuous hedging as $c_{\text{tx}} \to 0$.
- **Dual-channel causal Bayesian filter (`src/optmm/estimator.py`):**
  1. *Vol-regime channel* $p_{\text{regime}, t} = P(S_t = \text{Stress} \mid r_{1:t})$: 2-state Hamilton HMM over realized squared returns $r_t^2 / \Delta t$.
  2. *Flow-toxicity channel* $p_{\text{toxic}, t}$: online Bayesian filter combining exact variance-standardized customer vega order-imbalance $z_{\text{flow}, t}^2$ and noise-calibrated 1-step realized fill markouts.
  Both channels are strictly causal (verified by bit-identical mutation testing in `test_bayesian_causality_no_future_leakage`).

---

## 2. Experiment 1: The Hidden Gamma Trap (Calm vs. Vol-Jump Regimes)

- **Configuration:** 9 strikes (`88..112`, $F_0 = 100$, $T_0 = 14\text{d}$), 192 steps (48h of 15-min bars), $N = 1000$ paths/regime, `c_tx = 2 bps`, `alpha = 0.20`, mild structural customer buy bias (`0.06`).

![Experiment 1: Hidden Gamma Trap](results/figures/fig1_hidden_gamma_trap.png)

| Regime | Policy | Mean P&L | Std | Sharpe | 5% CVaR | Win % | Spread | Gamma | Theta | Vega | Delta | TxCost | Higher-Ord | Max Cons. Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Calm** | Unhedged | +26.06 | 39.08 | +0.67 | -80.84 | 80.9% | +25.10 | -7.93 | +9.52 | -0.41 | -0.58 | 0.00 | +0.35 | 7.11e-14 |
| **Calm** | Fixed-Interval | +23.14 | 6.39 | +3.62 | +8.55 | 99.8% | +25.10 | -7.93 | +9.52 | -0.41 | 0.00 | -3.50 | +0.35 | 6.39e-14 |
| **Calm** | Whalley-Wilmott | +25.97 | 12.14 | +2.14 | -2.55 | 97.3% | +25.10 | -7.93 | +9.52 | -0.41 | +0.01 | -0.68 | +0.35 | 6.39e-14 |
| **Calm** | **Full Desk** | **+20.93** | **2.68** | **+7.82** | **+15.43** | **100.0%** | +22.63 | -0.41 | +0.53 | -0.30 | -0.01 | -1.55 | +0.06 | 2.84e-14 |
| **Vol-Jump** | Unhedged | +19.77 | 102.59 | +0.19 | -276.70 | 69.3% | +29.55 | -26.34 | +21.44 | -3.03 | -2.61 | 0.00 | +0.76 | 1.31e-13 |
| **Vol-Jump** | Fixed-Interval | +18.58 | 22.54 | +0.82 | -42.83 | 82.7% | +29.55 | -26.34 | +21.44 | -3.03 | 0.00 | -3.80 | +0.76 | 1.24e-13 |
| **Vol-Jump** | Whalley-Wilmott | +22.28 | 30.06 | +0.74 | -57.87 | 81.5% | +29.55 | -26.34 | +21.44 | -3.03 | +0.81 | -0.91 | +0.76 | 1.14e-13 |
| **Vol-Jump** | **Full Desk** | **+4.53** | **3.38** | **+1.34** | **-3.38** | **91.5%** | +5.37 | -0.95 | +0.59 | -0.08 | -0.06 | -0.35 | +0.02 | 1.73e-14 |

**Key takeaway:** In calm markets, structural customer option buying leaves naive policies short gamma, which actually *earns* net positive carry (`Theta +9.52` vs. `Gamma -7.93 = +1.59`). When the market enters a vol-jump regime, that exact same short-gamma inventory flips violently negative (`Gamma -26.34` vs. `Theta +21.44 = -4.90`, plus `-3.03` Vega bleed and `-$276.7` / `-$42.8` tail CVaR). **Full Desk** trades off raw vol-jump volume for strict convexity control—cutting Gamma bleed by **96.4%**, raising Sharpe to **`+1.34`**, and capping 5% CVaR at **`-$3.38`**.

---

## 3. Experiment 2: Hedging-Band vs. Transaction-Cost Pareto Frontier

- **Configuration:** 2-state `regime_switch` market ($N = 1000$ paths, `alpha = 0.15`), sweeping underlying hedge cost $c_{\text{tx}} \in [0, 10]$ bps, plus a full parameter sweep at $c_{\text{tx}} = 4$ bps (fixed intervals $k \in \{1, 2, 4, 8, 16, 32\}$ vs. WW risk aversion $\tilde{\gamma} \in \{0.008, \dots, 2.5\}$).

![Experiment 2: Hedging-Band vs Transaction-Cost Pareto Frontier](results/figures/fig2_hedging_pareto_frontier.png)

| Policy | 0 bps Mean (Tx) | 2 bps Mean (Tx) | 4 bps Mean (Tx) | 10 bps Mean (Tx) | Std at 4 bps | Sharpe at 4 bps |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed (1-step) | +8.23 (0.00) | +4.56 (3.67) | +0.88 (7.34) | **-10.13 (18.36)** | 81.87 | +0.01 |
| Fixed (4-step) | +8.38 (0.00) | +6.53 (1.85) | +4.68 (3.70) | -0.88 (9.26) | 82.10 | +0.06 |
| Fixed (12-step) | +8.35 (0.00) | +7.27 (1.08) | +6.19 (2.16) | +2.95 (5.40) | 83.71 | +0.07 |
| **Whalley-Wilmott** | +8.23 (0.00) | +7.29 (0.85) | **+6.36 (1.44)** | **+4.45 (2.83)** | 83.74 | +0.08 |
| **Full Desk** | +3.68 (0.00) | +2.55 (1.21) | +1.55 (2.19) | -1.03 (4.72) | **13.23** | **+0.12** |

**Key takeaway:** Under positive hedging costs, naive 1-step delta hedging destroys all spread edge past `~4.5 bps` and loses `-$10.13` at `10 bps`. **Whalley-Wilmott** cuts hedge cost drag by **80.4% at 4 bps** (`$1.44` vs. `$7.34`) and **84.6% at 10 bps** (`$2.83` vs. `$18.36`), dominating tight fixed-interval hedging (`k = 1..8`) on the Pareto frontier. At `4 bps`, **Full Desk** sits in an entirely separate low-risk regime (**6.2× lower P&L volatility**, `$13.23` vs. `$81.87`, highest Sharpe `+0.12`).

---

## 4. Experiment 3: Informed Vol-Flow Adverse Selection & Bayesian Defense

- **Configuration:** 2-state `regime_switch` market ($N = 1000$ paths, `c_tx = 2 bps`), sweeping informed vol/jump counterparty fraction $\alpha \in \{0\%, 10\%, 20\%, 30\%, 40\%, 50\%\}$ with a direct ablation isolating the causal Bayesian filter (`Full Desk` vs. `Full Desk No-Bayes`).

![Experiment 3: Informed Vol-Flow Adverse Selection & Bayesian Defense](results/figures/fig3_adverse_selection_bayesian.png)

| Policy | $\alpha = 0\%$ Mean / SR | $\alpha = 10\%$ Mean / SR | $\alpha = 20\%$ Mean / SR | $\alpha = 30\%$ Mean / SR | $\alpha = 40\%$ Mean / SR | $\alpha = 50\%$ Mean / SR (5% CVaR) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed-Interval | +26.59 / +0.30 | +15.60 / +0.19 | +3.70 / +0.05 | -7.78 / -0.10 | -19.81 / -0.26 | -31.87 / -0.40 (-228.0) |
| Whalley-Wilmott | +29.13 / +0.33 | +18.14 / +0.22 | +6.47 / +0.08 | -4.86 / -0.06 | -17.24 / -0.22 | -29.33 / -0.36 (-228.8) |
| Full Desk (No Bayes) | +25.34 / +2.78 | +9.44 / +0.78 | -7.96 / -0.43 | -26.22 / -0.99 | -44.58 / -1.29 | -61.52 / -1.47 (-148.4) |
| **Full Desk (Bayes+WW)** | **+16.98 / +1.87** | **+7.24 / +0.64** | **-2.18 / -0.15** | **-9.38 / -0.52** | **-14.09 / -0.71** | **-16.85 / -0.83 (-63.9)** |

**Key takeaway & honest trade-off:**
- **The Vol-Crush Whipsaw:** Surprisingly, **Full Desk (No Bayes)** performs *worse* in mean P&L than static-spread baselines for $\alpha \ge 20\%$ (`-$61.52` at $\alpha = 50\%$). Under mean-reverting regime-switching volatility, aggressive static inventory mean-reversion buys back short vega near volatility peaks right before informed sellers crush IV—paying adverse selection on *both* legs of the volatility cycle.
- **Bayesian Defense Value:** Enabling the dual-channel Bayesian filter recovers **`+$44.67`** of mean P&L over the non-Bayesian ablation at $\alpha = 50\%$ (`-$16.85` vs. `-$61.52`), achieves the **best mean P&L of all four policies for $\alpha \ge 40\%$**, cuts 5% CVaR by **3.6×** vs. naive hedging (`-$63.9` vs. `-$228.0`), and accurately tracks hidden volatility switches in real time (Panel D: calm `P(Vol-Stress) ~ 0.05`, stressed `~0.85–0.98`).
- **Honest limitation:** In low-toxicity markets ($\alpha = 0\%$), cautious Bayesian spread widening during occasional large Gaussian returns sacrifices `~$8.4` of uninformed spread relative to `No-Bayes` (`+16.98` vs. `+25.34`).

---

## 5. Experiment 4: Real Deribit 2026-11-25 BTC & ETH Smile Replay & Stress MC

- **Empirical Anchor:** Extracted read-only from 1-second public Deribit option books and DVOL snapshots over the 70-minute settlement window `2026-11-25 06:55–08:05 UTC` (`data/deribit_2026_11_25_calibration.json`):
  - **`BTC-4DEC26`** (9 strikes `$55k–$63k`, $T_0 = 9.05\text{d}$, $F_0 = \$59,200.27$): ATM IV `52.71%`, steep put skew `b₁ = -0.96`, curvature `b₂ = 3.92`, observed 70-minute realized volatility **`66.77%`** (`RV > IV` stress!), median Deribit mark put-call parity residual **`$0.19`** (`0.0003%` of forward).
  - **`ETH-4DEC26`** (9 strikes `$1,450–$1,850`, $T_0 = 9.05\text{d}$, $F_0 = \$1,659.45$): ATM IV `65.31%`, skew `b₁ = -0.65`, curvature `b₂ = 4.16`, observed 70-minute realized volatility **`87.76%`**, median mark parity residual **`$0.15`**.
  - At **minute 42 (`~07:37 UTC`)**, BTC plunged `-0.7%` and ETH plunged `-1.2%` within 60 seconds with an immediate `+1.0–1.4 vol pt` ATM IV jump (Panel B).

![Experiment 4: Real Deribit 2026-11-25 BTC & ETH Smile Replay & Stress MC](results/figures/fig4_deribit_smile_replay.png)

### 5.1 Live 70-Minute Smile Replay ($N = 500$ Flow Realizations, 10s Bars)

| Asset | Policy | Mean P&L | Std | Sharpe | 5% CVaR | Spread | Gamma | Vega MTM | Hedge TxCost | Max Cons. Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BTC-4DEC26** | Unhedged | +$8,091 | $2,129 | +3.80 | +$3,838 | +$8,957 | -$143 | -$942 | $0 | 1.64e-11 |
| **BTC-4DEC26** | Fixed-Interval | +$6,867 | $772 | +8.90 | +$5,303 | +$8,957 | -$143 | -$942 | -$1,084 | 1.36e-11 |
| **BTC-4DEC26** | Whalley-Wilmott | +$7,915 | $1,030 | +7.69 | +$5,643 | +$8,957 | -$143 | -$942 | **-$165** | 1.46e-11 |
| **BTC-4DEC26** | **Full Desk** | +$4,922 | **$718** | +6.86 | +$3,382 | +$5,228 | **-$18** | **-$126** | -$184 | 3.64e-12 |
| **ETH-4DEC26** | Unhedged | +$311.3 | $100.3 | +3.11 | +$113.4 | +$310.4 | -$4.6 | -$5.1 | $0.0 | 5.12e-13 |
| **ETH-4DEC26** | Fixed-Interval | +$274.4 | $26.3 | +10.43 | +$223.9 | +$310.4 | -$4.6 | -$5.1 | -$28.5 | 5.40e-13 |
| **ETH-4DEC26** | Whalley-Wilmott | +$298.4 | $37.6 | +7.94 | +$224.2 | +$310.4 | -$4.6 | -$5.1 | **-$5.7** | 5.12e-13 |
| **ETH-4DEC26** | **Full Desk** | +$176.4 | $30.5 | +5.79 | +$116.2 | +$182.9 | **-$0.8** | **-$0.9** | -$5.4 | 2.27e-13 |

### 5.2 Deribit-Calibrated 48-Hour Full-Session Stress Monte Carlo ($N = 1000$ Paths)

| Asset | Policy | Mean P&L | Std | Sharpe | 5% CVaR | Spread | Gamma | Vega MTM | Hedge TxCost |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BTC-4DEC26** | Unhedged | +$27,858 | $53,367 | +0.52 | -$111,296 | +$33,481 | -$11,661 | -$5,106 | $0 |
| **BTC-4DEC26** | Fixed-Interval | +$26,035 | $39,221 | +0.66 | -$72,337 | +$33,481 | -$11,661 | -$5,106 | -$2,199 |
| **BTC-4DEC26** | Whalley-Wilmott | +$27,841 | $40,508 | +0.69 | -$72,500 | +$33,481 | -$11,661 | -$5,106 | **-$400** |
| **BTC-4DEC26** | **Full Desk** | +$18,300 | **$6,820** | **+2.68** | **+$3,683** | +$22,688 | **-$630** | -$3,879 | -$640 |
| **ETH-4DEC26** | Unhedged | +$877.1 | $1,889.3 | +0.46 | -$4,036.5 | +$1,188.5 | -$372.1 | -$283.9 | $0.0 |
| **ETH-4DEC26** | Fixed-Interval | +$854.5 | $1,375.3 | +0.62 | -$2,511.3 | +$1,188.5 | -$372.1 | -$283.9 | -$59.1 |
| **ETH-4DEC26** | Whalley-Wilmott | +$903.5 | $1,409.0 | +0.64 | -$2,559.7 | +$1,188.5 | -$372.1 | -$283.9 | **-$12.5** |
| **ETH-4DEC26** | **Full Desk** | +$595.6 | **$276.6** | **+2.15** | **-$32.6** | +$782.5 | **-$27.9** | -$169.8 | -$18.0 |

**Key takeaway:** Over the short 70-minute live window, wide observed Deribit spreads (`~$30–$60` half-spread on BTC ATM) dominate single-hour moves, while **Full Desk** cuts the minute-42 crash's Gamma (`-$18` vs. `-$143`) and Vega (`-$126` vs. `-$942`) hits by **87%**. Over a full 48-hour stress session using Deribit's exact strike/smile/spread geometry, **Full Desk** improves Sharpe by **4.1× on BTC (`+2.68` vs. `+0.66`)** and **3.5× on ETH (`+2.15` vs. `+0.62`)**, turning catastrophic `-$72k / -$2.5k` 5% CVaR tails into **`+$3,683`** (BTC) and **`-$32.6`** (ETH).

---

## 6. Reproducibility

```powershell
uv sync --python 3.12
uv run pytest
uv run ruff check src tests scripts
uv run python scripts/run_experiments.py --output-dir results --n-paths 1000 --n-replay 500
```

All Monte Carlo seeds (`101`, `202`, `303`, `404`) and the bundled calibrated Deribit snapshot (`data/deribit_2026_11_25_calibration.json`) are deterministic and self-contained.
