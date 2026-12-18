# Multi-Strike Options Market Making Under Stochastic Volatility, Informed Vol-Flow, and Hedging Frictions

**Empirical & Monte Carlo Research Report (`optmm`)**

---

## Executive Summary

Options market making differs fundamentally from linear spot/futures market making: a desk quoting Calls and Puts across 5–9 strikes simultaneously must enforce cross-strike and put-call parity no-arbitrage, manage nonlinear second-order convexity (**Gamma**, **Vega**, **Vanna**, **Volga**), hedge discrete underlying delta under proportional transaction costs, and defend against informed volatility and jump counterparties.

Using a vectorized Black-76 multi-strike simulation engine (`optmm`) verified against analytical finite-difference Greeks (`< 1e-8`), zero static/quote-level conversion-reversal, vertical, or butterfly arbitrage across **100% of paths and steps** (`arb_violations == 0`), and an **exact P&L conservation law** (`< 1e-12` at normalized scale and `< 1e-14 × F₀` on BTC/ETH across 100% of simulated paths), we evaluate four policies across four reproducible experiments ($N = 1000$ Monte Carlo paths per configuration; $N = 500$ live replay paths) anchored to real 2026-11-25 Deribit BTC and ETH option books:

1. **Hidden Gamma Trap (Exp 1):** In calm volatility regimes, naive static-spread quoting appears profitable (`+$23.14` fixed-interval mean P&L), masking structural short-gamma exposure. Under stochastic vol-jump stress, naive **Unhedged** 5% CVaR collapses to **`-$276.70`** (Sharpe `+0.19`) and **Fixed-Interval** hedging suffers **`-$26.34`** mean Gamma bleed (`5% CVaR = -$42.83`, Sharpe `+0.82`). The **Full Desk** policy (decoupled dual-channel causal Bayesian filter + spread-relative inventory skew + regime-adaptive Whalley-Wilmott band + hard vega/gamma limits) stays actively quoting (**89.6%** calm / **43.9%** vol-jump fill retention), raises Sharpe to **`+8.45`** in calm regimes (`100.0%` win rate) and **`+3.77`** in vol-jump stress (`99.7%` win rate, **4.6×** fixed-interval), and turns vol-jump 5% CVaR positive (**`+$4.93`** vs. `-$42.83`).
2. **Hedging-Band vs. Transaction-Cost Pareto Frontier (Exp 2):** Sweeping underlying hedge costs from `0` to `10 bps`, continuous 1-step delta hedging turns deeply unprofitable (`-$10.13` mean P&L at `10 bps`, paying `$18.36` in hedge drag). **Whalley-Wilmott (1997)** boundary hedging cuts hedge transaction costs by **80.4% at 4 bps** (`$1.44` vs. `$7.34`) and **84.6% at 10 bps** (`$2.83` vs. `$18.36`, preserving `+$4.45` mean P&L), strictly dominating tight fixed-interval schedules (`k = 1..8`) on the pure hedging tracking-error Pareto frontier (`Std(Δ + Tx)` vs. `Mean(Δ + Tx)`), while **Full Desk** cuts total P&L standard deviation by **5.6×** (`$14.56` vs. `$81.87`).
3. **Informed Vol-Flow Adverse Selection & the Vol-Crush Whipsaw (Exp 3):** Sweeping informed vol/jump counterparty share $\alpha \in [0, 0.50]$ uncovers a non-obvious microstructure failure mode: static inventory-skewing without a toxicity filter (**Full Desk No-Bayes**) suffers a **vol-crush whipsaw** under mean-reverting volatility—buying back short vega near volatility peaks right before informed sellers crush IV—driving mean P&L to **`-$61.52`** at $\alpha = 50\%$. Adding the strictly causal **dual-channel Bayesian estimator** (`p_regime` return-HMM + `p_toxic` delta-hedged markout & lot-invariant vega-imbalance filter) recovers **`+$30.08`** (**48.9%** of the `No-Bayes` loss, `-$31.44` vs. `-$61.52`, with the lowest toxic fill share `38.9%` while keeping `56%` of baseline fill volume) and cuts 5% CVaR by **2.5×** vs. fixed-interval (`-$92.0` vs. `-$228.0`).
4. **Real Deribit 2026-11-25 BTC & ETH Smile Replay & Stress Calibration (Exp 4):** Calibrated read-only to live 1-second BTC and ETH option books (`06:55–08:05 UTC`, using liquid OTM-anchored parity half-spreads and strictly causal $t=0$ estimator parameters with zero lookahead into the minute-42 flash crash where 70-minute realized volatility hit `66.8%` vs. `52.7%` ATM IV on BTC and `87.8%` vs. `65.3%` on ETH), **Whalley-Wilmott** cuts live replay hedge costs by **84.8%** (`-$165.7` vs. `-$1,089.2` on BTC) and **Full Desk** achieves **`+8.06` Sharpe** on BTC live replay (`+$3,735.8` mean P&L, `68.5%` fill retention). Over Deribit-calibrated 48-hour stress Monte Carlo, **Full Desk** delivers **5.2× higher Sharpe on BTC** (`+1.24` vs. `+0.24`, cutting 5% CVaR **14.3×** from `-$92,143.9` to `-$6,428.3` at `74.3%` fill retention) and **3.6× higher Sharpe on ETH** (`+0.35` vs. `+0.10`, cutting 5% CVaR **6.2×** from `-$3,349.6` to `-$542.1` at `71.8%` fill retention).

---

## 1. Mathematical Model & Verified Invariants

### 1.1 Black-76 Chain Pricing & Analytical Greeks

All options are priced on the underlying forward $F$ with discount factor $D = e^{-rT}$, matching Deribit and listed futures-option conventions. To eliminate catastrophic cancellation on deep in-the-money strikes, OTM contracts are evaluated directly via $\Phi(d_1), \Phi(d_2)$ and ITM contracts are derived via exact put-call parity:

$$C(K) - P(K) = D(F - K), \qquad \Delta_C(K) - \Delta_P(K) = D$$

Analytical first- and second-order Greeks ($\Delta, \Gamma, \mathcal{V}, \Theta, \text{Vanna}, \text{Volga}, \text{Charm}$) satisfy central finite-difference checks to `< 1e-8` across 108 core strike/maturity/vol/rate states plus extreme deep-ITM/OTM, BTC-scale, and near-expiry grids, and satisfy the Black-76 PDE identity $\Theta + \frac{1}{2}\sigma^2 F^2 \Gamma = r V$ to `< 1e-12` (`tests/test_pricing.py`). Simulated market smiles enforce static no-arbitrage (`enforce_arbitrage_free_smile`) by damping extreme quadratic wings whenever Lee's moment bound would otherwise be breached under large forward moves.

### 1.2 Parity-Coupled Multi-Strike Quoting (Zero Static/Quote Arbitrage)

At every step, each policy prices reservation mids from a shared, arbitrage-free strike implied-volatility curve $\sigma_{\text{res}}(K)$ (checking call monotonicity, put monotonicity, and butterfly convexity, with parallel-shift and base-vol fallbacks) and sets quotes with positive half-spreads $h_{\text{bid}}, h_{\text{ask}} \ge 0$ subject to a hard **no-cross-fair guard** ($|\Delta \sigma_{\text{res}}| \le 0.75 \, h_{\text{vol,eff}}$). Because $C_{\text{bid}} \le C_{\text{res}} \le C_{\text{ask}}$ and $P_{\text{bid}} \le P_{\text{res}} \le P_{\text{ask}}$ with $C_{\text{res}}(K) - P_{\text{res}}(K) = D(F - K)$:

- Zero conversion/reversal arbitrage holds identically: $C_{\text{bid}}(K) - P_{\text{ask}}(K) \le D(F - K) \le C_{\text{ask}}(K) - P_{\text{bid}}(K)$.
- Zero cross-strike vertical arbitrage (both lower monotonicity and discounted spread cap $C_{\text{bid}}(K_i) - C_{\text{ask}}(K_{i+1}) \le D(K_{i+1} - K_i)$) and zero quote-level butterfly arbitrage hold identically.
- Vectorized verification runs across **100% of paths and every step (including $t=0$)** in all four experiments (`arb_violations == 0`).

### 1.3 Exact P&L Conservation Law

Using futures variation-margin accounting, self-financing cash interest (`cash * (exp(r * dt) - 1)`, identically `0` when $r=0$, eliminating riskless conversion carry when $r \neq 0$), and telescoping MTM updates with Neumaier compensated summation (`src/optmm/engine.py`), terminal mark-to-market wealth $W_M = \text{Cash}_M + q_M^\top V_M$ decomposes identically on every path into:

$$W_M - W_0 \equiv \text{Spread/Edge} + \text{Delta} + \text{Gamma} + \text{Theta} + \text{Vega MTM} + \text{Vanna} + \text{Volga} + \text{Financing} + \text{Hedge TxCost} + \text{Higher-Order Residual}$$

Across 100% of paths in Experiments 1–3 ($F_0 = 100$), the maximum conservation error is **`2.84 × 10⁻¹⁴` to `1.71 × 10⁻¹³`** (strictly `< 1e-12`). On smooth 5-minute diffusion steps, analytical Greeks explain **> 98%** of MTM variance (`tests/test_engine_and_invariants.py`).

### 1.4 Whalley-Wilmott Band & Decoupled Dual-Channel Causal Bayesian Estimator

- **Scale-invariant Whalley-Wilmott (1997) band:** With $\gamma_{\text{CARA}} = \tilde{\gamma} / F_0$, the optimal no-trade delta half-width is:
  $$H_{\text{WW}} = \left(\frac{3}{2} \frac{e^{-rT} c_{\text{tx}} F F_0 \Gamma_{\text{port}}^2}{\tilde{\gamma}}\right)^{1/3}$$
  When $|\Delta_{\text{net}}| > H_{\text{WW}}$, the desk hedges **only to the band boundary** ($\pm H_{\text{WW}}$), cutting turnover via singular control while smoothly recovering frictionless continuous hedging as $c_{\text{tx}} \to 0$.
- **Decoupled dual-channel causal Bayesian filter (`src/optmm/estimator.py`):**
  1. *Vol-regime channel* $p_{\text{regime}, t} = P(S_t = \text{Stress} \mid r_{1:t})$: 2-state Hamilton HMM over realized squared returns $r_t^2 / \Delta t$. Drives modest symmetric vol-regime spread widening (`+0.70 × p_regime²`), tighter WW hedge bands, and moderate risk-limit scaling so the desk keeps quoting actively through high-vol regimes.
  2. *Flow-toxicity channel* $p_{\text{toxic}, t}$: online Bayesian filter combining lot-size-invariant standardized customer vega order-imbalance $z_{\text{flow}, t}^2$ and causal 1-step **delta-hedged** fill markouts $(V_{t+1} - V_t) - \Delta_t (F_{t+1} - F_t)$. Drives sharp asymmetric spread widening, directional reservation IV shifts, and attacked-side quote pulls strictly when adverse selection is detected.
  Both channels are strictly causal (verified by bit-identical future-mutation tests with both $\alpha = 0$ and $\alpha = 0.30$ in `tests/test_engine_and_invariants.py`).

---

## 2. Experiment 1: The Hidden Gamma Trap (Calm vs. Vol-Jump Regimes)

- **Configuration:** 9 strikes (`88..112`, $F_0 = 100$, $T_0 = 14\text{d}$), 192 steps (48h of 15-min bars), $N = 1000$ paths/regime, `c_tx = 2 bps`, `alpha = 0.20`, mild structural customer buy bias (`0.06`).

![Experiment 1: Hidden Gamma Trap](results/figures/fig1_hidden_gamma_trap.png)

| Regime | Policy | Mean P&L | Std | Sharpe | 5% CVaR | Win % | Mean Fills | Spread | Gamma | Theta | Vega | Delta | TxCost | Higher-Ord | Max Cons. Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Calm** | Unhedged | +26.06 | 39.08 | +0.67 | -80.84 | 80.9% | 793.7 | +25.10 | -7.93 | +9.52 | -0.41 | -0.58 | 0.00 | +0.35 | 7.11e-14 |
| **Calm** | Fixed-Interval | +23.14 | 6.39 | +3.62 | +8.55 | 99.8% | 793.7 | +25.10 | -7.93 | +9.52 | -0.41 | 0.00 | -3.50 | +0.35 | 6.39e-14 |
| **Calm** | Whalley-Wilmott | +25.97 | 12.14 | +2.14 | -2.55 | 97.3% | 793.7 | +25.10 | -7.93 | +9.52 | -0.41 | +0.01 | -0.68 | +0.35 | 6.39e-14 |
| **Calm** | **Full Desk** | **+21.95** | **2.60** | **+8.45** | **+16.45** | **100.0%** | 710.9 | +23.68 | -0.42 | +0.54 | -0.33 | +0.05 | -1.64 | +0.06 | 3.20e-14 |
| **Vol-Jump** | Unhedged | +19.77 | 102.59 | +0.19 | -276.70 | 69.3% | 909.1 | +29.55 | -26.34 | +21.44 | -3.03 | -2.61 | 0.00 | +0.76 | 1.31e-13 |
| **Vol-Jump** | Fixed-Interval | +18.58 | 22.54 | +0.82 | -42.83 | 82.7% | 909.1 | +29.55 | -26.34 | +21.44 | -3.03 | 0.00 | -3.80 | +0.76 | 1.24e-13 |
| **Vol-Jump** | Whalley-Wilmott | +22.28 | 30.06 | +0.74 | -57.87 | 81.5% | 909.1 | +29.55 | -26.34 | +21.44 | -3.03 | +0.81 | -0.91 | +0.76 | 1.14e-13 |
| **Vol-Jump** | **Full Desk** | **+16.48** | **4.37** | **+3.77** | **+4.93** | **99.7%** | 399.2 | +18.61 | -0.97 | +0.52 | -0.61 | +0.17 | -1.32 | +0.07 | 4.62e-14 |

**Key takeaway:** In calm markets, structural customer option buying leaves naive policies short gamma, which actually *earns* net positive carry (`Theta +9.52` vs. `Gamma -7.93 = +1.59`). When the market enters a vol-jump regime, that exact same short-gamma inventory flips violently negative (`Gamma -26.34` vs. `Theta +21.44 = -4.90`, plus `-3.03` Vega bleed and `-$276.70` / `-$42.83` tail CVaR). By decoupling vol-regime widening from toxicity pulls, **Full Desk** stays actively quoting (**89.6%** fill retention in calm; **43.9%** in vol-jump, capturing `+$18.61` spread edge and `+$16.48` mean P&L), cuts Gamma bleed by **96.3%**, raises vol-jump Sharpe **4.6×** (`+3.77` vs. `+0.82`), and achieves **positive 5% CVaR (`+$4.93`)** with `99.7%` win rate.

---

## 3. Experiment 2: Hedging-Band vs. Transaction-Cost Pareto Frontier

- **Configuration:** 2-state `regime_switch` market ($N = 1000$ paths, `alpha = 0.15`), sweeping underlying hedge cost $c_{\text{tx}} \in [0, 10]$ bps, plus a full parameter sweep at $c_{\text{tx}} = 4$ bps (fixed intervals $k \in \{1, 2, 4, 8, 16, 32\}$ vs. WW risk aversion $\tilde{\gamma} \in \{0.008, \dots, 2.5\}$).

![Experiment 2: Hedging-Band vs Transaction-Cost Pareto Frontier](results/figures/fig2_hedging_pareto_frontier.png)

| Policy | 0 bps Mean (Tx) | 2 bps Mean (Tx) | 4 bps Mean (Tx) | 10 bps Mean (Tx) | Total Std (4 bps) | Hedge Std(Δ+Tx) (4 bps) | Hedge Mean(Δ+Tx) (4 bps) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed (1-step) | +8.23 (0.00) | +4.56 (3.67) | +0.88 (7.34) | **-10.13 (18.36)** | 81.87 | 0.67 | -7.34 |
| Fixed (4-step) | +8.38 (0.00) | +6.53 (1.85) | +4.68 (3.70) | -0.88 (9.26) | 82.10 | 7.86 | -3.55 |
| Fixed (12-step) | +8.35 (0.00) | +7.27 (1.08) | +6.19 (2.16) | +2.95 (5.40) | 83.71 | 13.76 | -2.04 |
| **Whalley-Wilmott** | +8.23 (0.00) | +7.29 (0.85) | **+6.36 (1.44)** | **+4.45 (2.83)** | 83.74 | 14.97 | -1.87 |
| **Full Desk** | +1.87 (0.00) | +0.40 (1.56) | -0.85 (2.82) | -4.17 (6.10) | **14.56** | **3.24** | -2.72 |

**Key takeaway:** Under positive hedging costs, naive 1-step delta hedging destroys all spread edge past `~4.5 bps` and loses `-$10.13` at `10 bps`. **Whalley-Wilmott** cuts hedge cost drag by **80.4% at 4 bps** (`$1.44` vs. `$7.34`) and **84.6% at 10 bps** (`$2.83` vs. `$18.36`). Isolating pure hedging tracking error `Std(Δ + Tx)` in Panel C removes `$81` of unhedged vega variance and shows **Whalley-Wilmott** strictly dominating fixed-interval schedules (`k = 1..8`) at matching tracking error (`Std ≈ 8`: `-$2.24` vs. `-$3.55`; `Std ≈ 11`: `-$1.84` vs. `-$2.38`), while honestly revealing an asymptotic limitation at ultra-wide bands ($\tilde{\gamma} \le 0.025$) where short-gamma unhedged delta interacts adversely with negative crash jumps ($\rho = -0.55$). **Full Desk** cuts total P&L standard deviation by **5.6×** (`$14.56` vs. `$81.87`, `640.8` fills vs. `886.8`), trading mean P&L at high hedge costs for tight tail control.

---

## 4. Experiment 3: Informed Vol-Flow Adverse Selection & Bayesian Defense

- **Configuration:** 2-state `regime_switch` market ($N = 1000$ paths, `c_tx = 2 bps`), sweeping informed vol/jump counterparty fraction $\alpha \in \{0\%, 10\%, 20\%, 30\%, 40\%, 50\%\}$ with a direct ablation isolating the causal Bayesian filter (`Full Desk` vs. `Full Desk No-Bayes`).

![Experiment 3: Informed Vol-Flow Adverse Selection & Bayesian Defense](results/figures/fig3_adverse_selection_bayesian.png)

| Policy | $\alpha = 0\%$ Mean / SR (Fills) | $\alpha = 10\%$ Mean / SR | $\alpha = 20\%$ Mean / SR | $\alpha = 30\%$ Mean / SR | $\alpha = 40\%$ Mean / SR | $\alpha = 50\%$ Mean / SR (5% CVaR, Fills, Inf%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed-Interval | +26.59 / +0.30 (922) | +15.60 / +0.19 | +3.70 / +0.05 | -7.78 / -0.10 | -19.81 / -0.26 | -31.87 / -0.40 (-228.0, 809, 43.0%) |
| Whalley-Wilmott | +29.13 / +0.33 (922) | +18.14 / +0.22 | +6.47 / +0.08 | -4.86 / -0.06 | -17.24 / -0.22 | -29.33 / -0.36 (-228.8, 809, 43.0%) |
| Full Desk (No Bayes) | +25.34 / +2.78 (862) | +9.44 / +0.78 | -7.96 / -0.43 | -26.22 / -0.99 | -44.58 / -1.29 | -61.52 / -1.47 (-148.4, 704, 39.7%) |
| **Full Desk (Bayes+WW)** | **+21.09 / +2.53 (687)** | **+6.87 / +0.57** | **-6.77 / -0.39** | **-18.20 / -0.82** | **-26.32 / -1.01** | **-31.44 / -1.12 (-92.0, 455, 38.9%)** |

**Key takeaway & honest trade-off:**
- **The Vol-Crush Whipsaw:** Surprisingly, **Full Desk (No Bayes)** performs *worse* in mean P&L than static-spread baselines for $\alpha \ge 20\%$ (`-$61.52` at $\alpha = 50\%$). Under mean-reverting regime-switching volatility, aggressive static inventory mean-reversion buys back short vega near volatility peaks right before informed sellers crush IV—paying adverse selection on *both* legs of the volatility cycle.
- **Bayesian Defense Value:** Enabling the decoupled dual-channel Bayesian filter recovers **`+$30.08`** (**48.9%** of the `No-Bayes` total loss at $\alpha = 50\%$: `-$31.44` vs. `-$61.52`), achieves the **lowest toxic fill capture rate** (`38.9%` vs. `43.0%` naive) while retaining `56%` of baseline fill volume (`455` vs. `809`), cuts 5% CVaR by **2.5×** vs. fixed-interval (`-$92.0` vs. `-$228.0`), and cleanly separates sustained vol-regime shifts (`HMM P(Vol-Stress | r)`) from acute toxic flow bursts (`Bayes P(Toxic Flow)` spiking to `~0.90` in Panel D).
- **Honest limitation:** In zero-toxicity markets ($\alpha = 0\%$), cautious regime-dependent widening sacrifices `~$4.2` of uninformed spread relative to `No-Bayes` (`+21.09` vs. `+25.34`), and at extreme $\alpha \in [20\%, 40\%]$ the mean-reversion whipsaw still leaves active inventory control below passive `Whalley-Wilmott` on raw mean P&L despite far tighter tail risk.

---

## 5. Experiment 4: Real Deribit 2026-11-25 BTC & ETH Smile Replay & Stress MC

- **Empirical Anchor:** Extracted read-only from 1-second public Deribit option books and DVOL snapshots over the 70-minute settlement window `2026-11-25 06:55–08:05 UTC` (`data/deribit_2026_11_25_calibration.json`), using liquid **OTM-anchored parity half-spreads** (`min(call, put)` at each strike, eliminating illiquid deep-ITM book spread distortion) and strictly causal $t=0$ estimator hyperparameters (`sigma_calm = 0.90 × ATM_IV₀`, `sigma_stress = 1.65 × ATM_IV₀`, zero lookahead into realized window volatility):
  - **`BTC-4DEC26`** (9 strikes `$55k–$63k`, $T_0 = 9.05\text{d}$, $F_0 = \$59,200.27$): ATM IV `52.71%`, steep put skew `b₁ = -0.96`, curvature `b₂ = 3.92`, observed 70-minute realized volatility **`66.77%`** (`RV > IV` stress!), liquid half-spreads `$14.80–$29.39`, median Deribit mark put-call parity residual **`$0.19`** (`0.0003%` of forward).
  - **`ETH-4DEC26`** (9 strikes `$1,450–$1,850`, $T_0 = 9.05\text{d}$, $F_0 = \$1,659.45$): ATM IV `65.31%`, skew `b₁ = -0.65`, curvature `b₂ = 4.16`, observed 70-minute realized volatility **`87.76%`**, liquid half-spreads `$0.82–$0.83`, median mark parity residual **`$0.15`**.
  - At **minute 42 (`~07:37 UTC`)**, BTC plunged `-0.7%` and ETH plunged `-1.2%` within 60 seconds with an immediate `+1.0–1.4 vol pt` ATM IV jump (Panel B).

![Experiment 4: Real Deribit 2026-11-25 BTC & ETH Smile Replay & Stress MC](results/figures/fig4_deribit_smile_replay.png)

### 5.1 Live 70-Minute Smile Replay ($N = 500$ Flow Realizations, 10s Bars)

| Asset | Policy | Mean P&L | Std | Sharpe | 5% CVaR | Mean Fills | Spread | Gamma | Vega MTM | Hedge TxCost | Max Cons. Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BTC-4DEC26** | Unhedged | +$4,255.9 | $2,112.1 | +2.02 | -$46.7 | 208.6 | +$5,135.4 | -$143.3 | -$943.1 | $0.0 | 1.46e-11 |
| **BTC-4DEC26** | Fixed-Interval | +$3,039.1 | $591.4 | +5.14 | +$1,778.6 | 208.6 | +$5,135.4 | -$143.3 | -$943.1 | -$1,089.2 | 1.46e-11 |
| **BTC-4DEC26** | Whalley-Wilmott | +$4,088.2 | $897.6 | +4.55 | +$1,905.4 | 208.6 | +$5,135.4 | -$143.3 | -$943.1 | **-$165.7** | 1.46e-11 |
| **BTC-4DEC26** | **Full Desk** | +$3,735.8 | **$463.5** | **+8.06** | **+$2,751.8** | 142.9 | +$4,101.7 | **-$15.3** | **-$98.2** | -$282.7 | 4.09e-12 |
| **ETH-4DEC26** | Unhedged | +$157.6 | $98.4 | +1.60 | -$37.5 | 190.7 | +$156.6 | -$4.6 | -$5.1 | $0.0 | 4.55e-13 |
| **ETH-4DEC26** | Fixed-Interval | +$120.6 | $12.2 | +9.89 | +$96.5 | 190.7 | +$156.6 | -$4.6 | -$5.1 | -$28.5 | 4.55e-13 |
| **ETH-4DEC26** | Whalley-Wilmott | +$144.6 | $28.9 | +5.00 | +$85.6 | 190.7 | +$156.6 | -$4.6 | -$5.1 | **-$5.7** | 4.69e-13 |
| **ETH-4DEC26** | **Full Desk** | +$115.3 | $15.8 | +7.30 | +$83.1 | 127.9 | +$123.8 | **-$0.7** | **-$0.7** | -$7.9 | 2.27e-13 |

### 5.2 Deribit-Calibrated 48-Hour Full-Session Stress Monte Carlo ($N = 1000$ Paths)

| Asset | Policy | Mean P&L | Std | Sharpe | 5% CVaR | Mean Fills | Spread | Gamma | Vega MTM | Hedge TxCost |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BTC-4DEC26** | Unhedged | +$11,563.3 | $55,335.2 | +0.21 | -$133,482.1 | 835.3 | +$20,181.7 | -$12,016.3 | -$7,939.6 | $0.0 |
| **BTC-4DEC26** | Fixed-Interval | +$9,688.5 | $40,098.8 | +0.24 | -$92,143.9 | 835.3 | +$20,181.7 | -$12,016.3 | -$7,939.6 | -$2,265.8 |
| **BTC-4DEC26** | Whalley-Wilmott | +$11,479.6 | $41,377.7 | +0.28 | -$92,508.2 | 835.3 | +$20,181.7 | -$12,016.3 | -$7,939.6 | **-$425.6** |
| **BTC-4DEC26** | **Full Desk** | +$7,757.3 | **$6,234.9** | **+1.24** | **-$6,428.3** | 620.7 | +$16,864.7 | **-$557.0** | -$8,397.3 | -$824.7 |
| **ETH-4DEC26** | Unhedged | +$145.8 | $1,960.8 | +0.07 | -$4,959.6 | 765.9 | +$628.9 | -$387.4 | -$437.6 | $0.0 |
| **ETH-4DEC26** | Fixed-Interval | +$136.8 | $1,413.5 | +0.10 | -$3,349.6 | 765.9 | +$628.9 | -$387.4 | -$437.6 | -$60.7 |
| **ETH-4DEC26** | Whalley-Wilmott | +$191.7 | $1,443.4 | +0.13 | -$3,390.1 | 765.9 | +$628.9 | -$387.4 | -$437.6 | **-$13.0** |
| **ETH-4DEC26** | **Full Desk** | +$97.1 | **$277.4** | **+0.35** | **-$542.1** | 550.0 | +$515.5 | **-$22.8** | -$396.5 | -$23.2 |

**Key takeaway:** Over the 70-minute live window with liquid OTM spreads, **Whalley-Wilmott** cuts hedge drag by **84.8%** on BTC (`-$165.7` vs. `-$1,089.2`) and **80.1%** on ETH (`-$5.7` vs. `-$28.5`), while **Full Desk** retains **67–69%** of baseline fills, slashes the minute-42 crash's Gamma (`-$15.3` vs. `-$143.3`) and Vega (`-$98.2` vs. `-$943.1`) hits by **89%**, and achieves the highest BTC live replay Sharpe (**`+8.06`**) and 5% CVaR (**`+$2,751.8`**). Over a full 48-hour stress session using Deribit's liquid strike/smile/spread geometry, **Full Desk** retains **72–74%** of fill volume while improving Sharpe by **5.2× on BTC (`+1.24` vs. `+0.24`)** and **3.6× on ETH (`+0.35` vs. `+0.10`)**, cutting 5% CVaR tail losses by **14.3×** on BTC (`-$6,428.3` vs. `-$92,143.9`) and **6.2×** on ETH (`-$542.1` vs. `-$3,349.6`).

---

## 6. Reproducibility

```powershell
uv sync --python 3.12
uv run pytest
uv run ruff check src tests scripts
uv run python scripts/run_experiments.py --output-dir results --n-paths 1000 --n-replay 500
```

All Monte Carlo seeds (`101`, `202`, `303`, `404`) and the bundled calibrated Deribit snapshot (`data/deribit_2026_11_25_calibration.json`) are deterministic and self-contained.
