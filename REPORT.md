# Multi-Strike Options Market Making Under Stochastic Volatility, Informed Vol-Flow, and Hedging Frictions

**Empirical & Monte Carlo Research Report (`optmm`)**

---

## Executive Summary

Options market making differs fundamentally from linear spot/futures market making: a desk quoting Calls and Puts across 5–9 strikes simultaneously must enforce cross-strike and put-call parity no-arbitrage, manage nonlinear second-order convexity (**Gamma**, **Vega**, **Vanna**, **Volga**), hedge discrete underlying delta under proportional transaction costs, and defend against informed volatility and jump counterparties.

Using a vectorized Black-76 multi-strike simulation engine (`optmm`) verified against analytical finite-difference Greeks (`< 1e-8`), zero static/quote-level conversion-reversal, vertical, butterfly, or two-expiry calendar arbitrage across **100% of paths and steps** (`arb_violations == 0`, `calendar_arb_violations == 0`), and an **exact P&L conservation law** (`< 1e-12` at normalized scale and `< 1e-14 × F₀` on BTC/ETH across 100% of simulated paths), we evaluate quoting, hedging, Shadow Delta, and cross-expiry policies across six reproducible experiments ($N = 1000$ Monte Carlo paths per configuration; $N = 500$ live replay paths) anchored to real 2026-11-25 Deribit BTC and ETH option books:

1. **Hidden Gamma Trap (Exp 1):** In calm volatility regimes, naive static-spread quoting appears profitable (`+$23.14` fixed-interval mean P&L), masking structural short-gamma exposure. Under stochastic vol-jump stress, naive **Unhedged** 5% CVaR collapses to **`-$276.70`** (Sharpe `+0.19`) and **Fixed-Interval** hedging suffers **`-$26.34`** mean Gamma bleed (`5% CVaR = -$42.83`, Sharpe `+0.82`). The **Full Desk** policy (decoupled dual-channel causal Bayesian filter + spread-relative inventory skew + regime-adaptive Whalley-Wilmott band + hard vega/gamma limits) stays actively quoting (**89.3%** calm / **42.9%** vol-jump fill retention), raises Sharpe to **`+8.51`** in calm regimes (`100.0%` win rate) and **`+3.72`** in vol-jump stress (`99.6%` win rate, **4.5×** fixed-interval), and turns vol-jump 5% CVaR positive (**`+$4.74`** vs. `-$42.83`).
2. **Hedging-Band vs. Transaction-Cost Pareto Frontier (Exp 2):** Sweeping underlying hedge costs from `0` to `10 bps`, continuous 1-step delta hedging turns deeply unprofitable (`-$10.13` mean P&L at `10 bps`, paying `$18.36` in hedge drag). **Whalley-Wilmott (1997)** boundary hedging cuts hedge transaction costs by **80.4% at 4 bps** (`$1.44` vs. `$7.34`) and **84.6% at 10 bps** (`$2.83` vs. `$18.36`, preserving `+$4.45` mean P&L), strictly dominating tight fixed-interval schedules (`k = 1..8`) on the pure hedging tracking-error Pareto frontier (`Std(Δ + Tx)` vs. `Mean(Δ + Tx)`), while **Full Desk** cuts total P&L standard deviation by **5.7×** (`$14.46` vs. `$81.87`).
3. **Informed Vol-Flow Adverse Selection & the Vol-Crush Whipsaw (Exp 3):** Sweeping informed vol/jump counterparty share $\alpha \in [0, 0.50]$ uncovers a non-obvious microstructure failure mode: static inventory-skewing without a toxicity filter (**Full Desk No-Bayes**) suffers a **vol-crush whipsaw** under mean-reverting volatility—buying back short vega near volatility peaks right before informed sellers crush IV—driving mean P&L to **`-$61.52`** at $\alpha = 50\%$. Adding the strictly causal **dual-channel Bayesian estimator** (`p_regime` return-HMM + `p_toxic` delta-hedged markout & lot-invariant multi-fill vega-imbalance filter) recovers **`+$33.57`** (**54.6%** of the `No-Bayes` loss, `-$27.95` vs. `-$61.52`, with the lowest toxic fill share `39.0%` while keeping `51.7%` of baseline fill volume) and cuts 5% CVaR by **2.6×** vs. fixed-interval (`-$86.1` vs. `-$228.0`).
4. **Real Deribit 2026-11-25 BTC & ETH Smile Replay & Stress Calibration (Exp 4):** Calibrated read-only to live 1-second BTC and ETH option books (`06:55–08:05 UTC`, using liquid OTM-anchored parity half-spreads and strictly causal $t=0$ replay estimator parameters with zero lookahead into the minute-42 flash crash where 70-minute realized volatility hit `66.8%` vs. `52.7%` ATM IV on BTC and `87.8%` vs. `65.3%` on ETH), **Whalley-Wilmott** cuts live replay hedge costs by **84.8%** (`-$165.7` vs. `-$1,089.2` on BTC) and **Full Desk** achieves **`+7.16` Sharpe** on BTC live replay (`+$3,415.9` mean P&L, `58.7%` fill retention). Over Deribit-calibrated 48-hour stress Monte Carlo, **Full Desk** delivers **5.2× higher Sharpe on BTC** (`+1.25` vs. `+0.24`, cutting 5% CVaR **14.9×** from `-$92,143.9` to `-$6,191.0` at `73.3%` fill retention) and **3.9× higher Sharpe on ETH** (`+0.38` vs. `+0.10`, cutting 5% CVaR **6.4×** from `-$3,349.6` to `-$526.0` at `70.9%` fill retention).
5. **Sticky-Delta vs. Sticky-Strike Strictly Causal Shadow Delta Hedging (Exp 5):** Under correlated spot-vol leverage ($\rho \in \{0, -0.4, -0.7\}, \xi_v = 1.80$), a strictly causal Shadow Delta hedger $\Delta_{\text{shadow}} = \Delta_{\text{BS}} + \mathcal{V} (d\sigma_{\text{imp}}/dF)$—identifying sticky-delta vs. sticky-strike slide ($\hat{\lambda}_{\text{slide}} \in [0, 1]$) from cross-strike quoted smile slopes and parallel spot-vol leverage ($\hat{\beta}_{\text{ATM}}$) via causal ridge-regularized RLS with zero lookahead—cuts spot-vol hedging tracking error `Std(Δ + Vega + Tx)` by **`26.5%`** (fixed-interval) and **`20.0%`** (Whalley-Wilmott) under sticky-strike at $\rho = -0.7$ (improving 5% CVaR by **`+$13.09`** and **`+$18.86`**), **`8.4%`** / **`7.5%`** under SABR-calibrated sticky-delta at $\rho = -0.7$ (driving both regimes to the identical orthogonal vol-of-vol floor `~$22.7`), and **`36.5%`** / **`22.2%`** under a low-vol-of-vol pure sticky-delta smile-slide ablation ($\rho = 0, b_1 = -0.65, \xi_v = 0.60$, flipping fixed-interval 5% CVaR from `-$11.85` to **`+$2.24`**), with `max_cons_err <= 1.28e-13` and `arb_violations == 0`.
6. **Two-Expiry Calendar Book (7d Front + 30d Back) & Cross-Expiry Gamma/Vega Hedging (Exp 6):** Extending the engine to a 2-expiry book enforcing both single-slice no-arbitrage and strict calendar total-variance monotonicity $w(k, T_{\text{back}}) \ge w(k, T_{\text{front}})$ across **100% of paths and steps** (`single_slice_arb_violations == 0`, `calendar_arb_violations == 0`, global $\min(w_2 - w_1) = 1.76 \times 10^{-2} > 0$), hedging dangerous short front-month gamma/vega with back-month 30d ATM straddles (paying `$11.10` total session back-month half-spread cost across `55.7` straddles at the optimal `6×` threshold) slashes front-month Gamma bleed by **94.5%** (`-$1.73` vs. `-$31.66`), cuts P&L volatility by **2.3×** (`$11.47` vs. `$26.77`), raises Sharpe **3.2×** (`+2.19` vs. `+0.69`), and flips 5% CVaR from **`-$53.91`** positive to **`+$4.62`**. Combining cross-expiry hedging with Full Desk Bayesian quoting achieves **`+3.81` Sharpe**, **`+$5.92` 5% CVaR**, and **`99.9%` win rate** while spending only **`$1.17`** in back-month option spreads (`max_cons_err <= 2.17e-13`).

---

## 1. Mathematical Model & Verified Invariants

### 1.1 Black-76 Chain Pricing & Analytical Greeks

All options are priced on the underlying forward $F$ with discount factor $D = e^{-rT}$, matching Deribit and listed futures-option conventions. To eliminate catastrophic cancellation on deep in-the-money strikes, OTM contracts are evaluated directly via $\Phi(d_1), \Phi(d_2)$ and ITM contracts are derived via exact put-call parity:

$$C(K) - P(K) = D(F - K), \qquad \Delta_C(K) - \Delta_P(K) = D$$

Analytical first- and second-order Greeks ($\Delta, \Gamma, \mathcal{V}, \Theta, \text{Vanna}, \text{Volga}, \text{Charm}$) satisfy central finite-difference checks to `< 1e-8` across 108 core strike/maturity/vol/rate states (`< 1e-6` across extreme deep-ITM/OTM, BTC-scale, and near-expiry grids), and satisfy the Black-76 PDE identity $\Theta + \frac{1}{2}\sigma^2 F^2 \Gamma = r V$ to `< 1e-12` (`< 1e-11` relative on extreme states; `tests/test_pricing.py`). Simulated market smiles enforce static no-arbitrage (`enforce_arbitrage_free_smile`) by damping extreme quadratic wings whenever Lee's moment bound would otherwise be breached under large forward moves.

### 1.2 Parity-Coupled Multi-Strike Quoting (Zero Static/Quote Arbitrage)

At every step, each policy prices reservation mids from a shared, arbitrage-free strike implied-volatility curve $\sigma_{\text{res}}(K)$ (checking call monotonicity, put monotonicity, and butterfly convexity, with parallel-shift and base-vol fallbacks) and sets quotes with positive half-spreads $h_{\text{bid}}, h_{\text{ask}} \ge 0$ subject to a hard **no-cross-fair guard** ($|\Delta \sigma_{\text{res}}| \le 0.75 \, h_{\text{vol,eff}}$). Because $C_{\text{bid}} \le C_{\text{res}} \le C_{\text{ask}}$ and $P_{\text{bid}} \le P_{\text{res}} \le P_{\text{ask}}$ with $C_{\text{res}}(K) - P_{\text{res}}(K) = D(F - K)$:

- Zero conversion/reversal arbitrage holds identically: $C_{\text{bid}}(K) - P_{\text{ask}}(K) \le D(F - K) \le C_{\text{ask}}(K) - P_{\text{bid}}(K)$, alongside non-negativity and discounted intrinsic/upper price bounds.
- Zero cross-strike vertical arbitrage (all-pairs lower monotonicity and discounted spread caps) and zero quote-level butterfly arbitrage (all-triples pure-call, pure-put, and mixed Call/Put synthetic butterflies) hold identically.
- Vectorized verification runs across **100% of paths and every step (including $t=0$)** in all six experiments (`arb_violations == 0`, with strict non-finite rejection).

### 1.3 Exact P&L Conservation Law

Using futures variation-margin accounting, self-financing cash interest (`cash * (exp(r * dt) - 1)`, identically `0` when $r=0$, eliminating riskless conversion carry when $r \neq 0$), and telescoping MTM updates with Neumaier compensated summation (`src/optmm/engine.py`), terminal mark-to-market wealth $W_M = \text{Cash}_M + q_M^\top V_M$ decomposes identically on every path into:

$$W_M - W_0 \equiv \text{Spread/Edge} + \text{Delta} + \text{Gamma} + \text{Theta} + \text{Vega MTM} + \text{Vanna} + \text{Volga} + \text{Financing} + \text{Hedge TxCost} + \text{Higher-Order Residual}$$

Across 100% of paths in all normalized-scale experiments (Experiments 1–3, 5, and 6; $F_0 = 100$), the maximum conservation error is **`2.84 × 10⁻¹⁴` to `2.17 × 10⁻¹³`** (strictly `< 1e-12`), and `< 1e-14 × F₀` on BTC/ETH. On smooth 5-minute diffusion steps, analytical Greeks explain **> 98%** of MTM variance (`tests/test_engine_and_invariants.py`).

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

| Regime | Policy | Mean P&L | Std | Sharpe | 5% CVaR | Win % | Mean Fills | Spread | Gamma | Theta | Vega | Delta | TxCost | Higher-Ord\* | Max Cons. Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Calm** | Unhedged | +26.06 | 39.08 | +0.67 | -80.84 | 80.9% | 793.7 | +25.10 | -7.93 | +9.52 | -0.41 | -0.58 | 0.00 | +0.35 | 7.11e-14 |
| **Calm** | Fixed-Interval | +23.14 | 6.39 | +3.62 | +8.55 | 99.8% | 793.7 | +25.10 | -7.93 | +9.52 | -0.41 | 0.00 | -3.50 | +0.35 | 6.04e-14 |
| **Calm** | Whalley-Wilmott | +25.97 | 12.14 | +2.14 | -2.55 | 97.3% | 793.7 | +25.10 | -7.93 | +9.52 | -0.41 | +0.01 | -0.68 | +0.35 | 7.11e-14 |
| **Calm** | **Full Desk** | **+21.92** | **2.58** | **+8.51** | **+16.43** | **100.0%** | 709.0 | +23.65 | -0.42 | +0.54 | -0.33 | +0.05 | -1.64 | +0.06 | 3.55e-14 |
| **Vol-Jump** | Unhedged | +19.77 | 102.59 | +0.19 | -276.70 | 69.3% | 909.1 | +29.55 | -26.34 | +21.44 | -3.03 | -2.61 | 0.00 | +0.76 | 1.71e-13 |
| **Vol-Jump** | Fixed-Interval | +18.58 | 22.54 | +0.82 | -42.83 | 82.7% | 909.1 | +29.55 | -26.34 | +21.44 | -3.03 | 0.00 | -3.80 | +0.76 | 1.17e-13 |
| **Vol-Jump** | Whalley-Wilmott | +22.28 | 30.06 | +0.74 | -57.87 | 81.5% | 909.1 | +29.55 | -26.34 | +21.44 | -3.03 | +0.81 | -0.91 | +0.76 | 1.17e-13 |
| **Vol-Jump** | **Full Desk** | **+16.22** | **4.36** | **+3.72** | **+4.74** | **99.6%** | 390.0 | +18.31 | -0.97 | +0.53 | -0.60 | +0.17 | -1.29 | +0.07 | 5.33e-14 |

\*`Higher-Ord` combines `Vanna + Volga + Higher-Order Residual`.

**Key takeaway:** In calm markets, structural customer option buying leaves naive policies short gamma, which actually *earns* net positive carry (`Theta +9.52` vs. `Gamma -7.93 = +1.59`). When the market enters a vol-jump regime, that exact same short-gamma inventory flips violently negative (`Gamma -26.34` vs. `Theta +21.44 = -4.90`, plus `-3.03` Vega bleed and `-$276.70` / `-$42.83` tail CVaR). By decoupling vol-regime widening from toxicity pulls, **Full Desk** stays actively quoting (**89.3%** fill retention in calm; **42.9%** in vol-jump, capturing `+$18.31` spread edge and `+$16.22` mean P&L), cuts Gamma bleed by **96.3%**, raises vol-jump Sharpe **4.5×** (`+3.72` vs. `+0.82`), and achieves **positive 5% CVaR (`+$4.74`)** with `99.6%` win rate.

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
| **Full Desk** | +2.08 (0.00) | +0.61 (1.54) | -0.64 (2.78) | -3.94 (6.01) | **14.46** | **3.26** | -2.72 |

**Key takeaway:** Under positive hedging costs, naive 1-step delta hedging destroys all spread edge past `~4.5 bps` and loses `-$10.13` at `10 bps`. **Whalley-Wilmott** cuts hedge cost drag by **80.4% at 4 bps** (`$1.44` vs. `$7.34`) and **84.6% at 10 bps** (`$2.83` vs. `$18.36`). Isolating pure hedging tracking error `Std(Δ + Tx)` in Panel C removes `$81` of unhedged vega variance and shows **Whalley-Wilmott** strictly dominating fixed-interval schedules (`k = 1..8`) at matching tracking error (`Std ≈ 8`: `-$2.24` vs. `-$3.55`; `Std ≈ 11`: `-$1.84` vs. `-$2.38`), while honestly revealing an asymptotic limitation at ultra-wide bands ($\tilde{\gamma} \le 0.025$) where short-gamma unhedged delta interacts adversely with negative crash jumps ($\rho = -0.55$). **Full Desk** cuts total P&L standard deviation by **5.7×** (`$14.46` vs. `$81.87`, `630.7` fills vs. `886.8`), trading mean P&L at high hedge costs for tight tail control.

---

## 4. Experiment 3: Informed Vol-Flow Adverse Selection & Bayesian Defense

- **Configuration:** 2-state `regime_switch` market ($N = 1000$ paths, `c_tx = 2 bps`), sweeping informed vol/jump counterparty fraction $\alpha \in \{0\%, 10\%, 20\%, 30\%, 40\%, 50\%\}$ with a direct ablation isolating the causal Bayesian filter (`Full Desk` vs. `Full Desk No-Bayes`).

![Experiment 3: Informed Vol-Flow Adverse Selection & Bayesian Defense](results/figures/fig3_adverse_selection_bayesian.png)

| Policy | $\alpha = 0\%$ Mean / SR (Fills) | $\alpha = 10\%$ Mean / SR | $\alpha = 20\%$ Mean / SR | $\alpha = 30\%$ Mean / SR | $\alpha = 40\%$ Mean / SR | $\alpha = 50\%$ Mean / SR (5% CVaR, Fills, Inf%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed-Interval | +26.59 / +0.30 (922) | +15.60 / +0.19 | +3.70 / +0.05 | -7.78 / -0.10 | -19.81 / -0.26 | -31.87 / -0.40 (-228.0, 809, 43.0%) |
| Whalley-Wilmott | +29.13 / +0.33 (922) | +18.14 / +0.22 | +6.47 / +0.08 | -4.86 / -0.06 | -17.24 / -0.22 | -29.33 / -0.36 (-228.8, 809, 43.0%) |
| Full Desk (No Bayes) | +25.34 / +2.78 (862) | +9.44 / +0.78 | -7.96 / -0.43 | -26.22 / -0.99 | -44.58 / -1.29 | -61.52 / -1.47 (-148.4, 704, 39.7%) |
| **Full Desk (Bayes+WW)** | **+20.94 / +2.51 (681)** | **+7.01 / +0.59** | **-6.28 / -0.37** | **-16.97 / -0.79** | **-24.03 / -0.96** | **-27.95 / -1.04 (-86.1, 419, 39.0%)** |

**Key takeaway & honest trade-off:**
- **The Vol-Crush Whipsaw:** Surprisingly, **Full Desk (No Bayes)** performs *worse* in mean P&L than static-spread baselines for $\alpha \ge 20\%$ (`-$61.52` at $\alpha = 50\%$). Under mean-reverting regime-switching volatility, aggressive static inventory mean-reversion buys back short vega near volatility peaks right before informed sellers crush IV—paying adverse selection on *both* legs of the volatility cycle.
- **Bayesian Defense Value:** Enabling the decoupled dual-channel Bayesian filter recovers **`+$33.57`** (**54.6%** of the `No-Bayes` total loss at $\alpha = 50\%$: `-$27.95` vs. `-$61.52`), achieves the **lowest toxic fill capture rate** (`39.0%` vs. `43.0%` naive) while retaining `51.7%` of baseline fill volume (`419` vs. `809`), cuts 5% CVaR by **2.6×** vs. fixed-interval (`-$86.1` vs. `-$228.0`), and cleanly separates sustained vol-regime shifts (`HMM P(Vol-Stress | r)`) from acute toxic flow bursts (`Bayes P(Toxic Flow)` peaking at `0.90` in Panel D).
- **Honest limitation:** In zero-toxicity markets ($\alpha = 0\%$), cautious regime-dependent widening sacrifices `~$4.4` of uninformed spread relative to `No-Bayes` (`+20.94` vs. `+25.34`), and at $\alpha \in [20\%, 40\%]$ the mean-reversion whipsaw still leaves active inventory control below passive `Whalley-Wilmott` on raw mean P&L despite far tighter tail risk.

---

## 5. Experiment 4: Real Deribit 2026-11-25 BTC & ETH Smile Replay & Stress MC

- **Empirical Anchor:** Extracted read-only from 1-second public Deribit option books and DVOL snapshots over the 70-minute settlement window `2026-11-25 06:55–08:05 UTC` (`data/deribit_2026_11_25_calibration.json`), using liquid **OTM-anchored parity half-spreads** (`min(call, put)` at each strike, eliminating illiquid deep-ITM book spread distortion). Part 4A live replay uses strictly causal $t=0$ estimator hyperparameters (`sigma_calm = 0.90 × ATM_IV₀`, `sigma_stress = 1.65 × ATM_IV₀`, zero lookahead into realized window volatility); Part 4B calibrated 48h stress MC uses historical-calibrated parameters matching the MC DGP (`sigma_calm = 0.92 × ATM_IV₀`, `sigma_stress = max(1.35 × RV_70m, 1.65 × ATM_IV₀)`):
  - **`BTC-4DEC26`** (9 strikes `$55k–$63k`, $T_0 = 9.05\text{d}$, $F_0 = \$59,200.27$): ATM IV `52.71%`, steep put skew `b₁ = -0.96`, curvature `b₂ = 3.92`, observed 70-minute realized volatility **`66.77%`** (`RV > IV` stress!), liquid half-spreads `$14.80–$29.39`, median Deribit mark put-call parity residual **`$0.19`** (`0.0003%` of forward).
  - **`ETH-4DEC26`** (9 strikes `$1,450–$1,850`, $T_0 = 9.05\text{d}$, $F_0 = \$1,659.45$): ATM IV `65.31%`, skew `b₁ = -0.65`, curvature `b₂ = 4.16`, observed 70-minute realized volatility **`87.76%`**, liquid half-spreads `$0.82–$0.83`, median mark parity residual **`$0.155`**.
  - Around **minute 42 (`~07:36–07:37 UTC`)**, BTC fell **`-0.63%`** (`+0.62` vol pt ATM IV jump) and ETH fell **`-1.13%`** (`+0.97` vol pt ATM IV jump) within 60 seconds, with peak-to-trough moves over minutes 40–45 reaching `-0.68%` / `+0.87` vol pts on BTC and `-1.29%` / `+1.22` vol pts on ETH (Panel B).

![Experiment 4: Real Deribit 2026-11-25 BTC & ETH Smile Replay & Stress MC](results/figures/fig4_deribit_smile_replay.png)

### 5.1 Live 70-Minute Smile Replay ($N = 500$ Flow Realizations, 10s Bars)

| Asset | Policy | Mean P&L | Std | Sharpe | 5% CVaR | Mean Fills | Spread | Gamma | Vega MTM | Hedge TxCost | Max Cons. Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BTC-4DEC26** | Unhedged | +$4,255.9 | $2,112.1 | +2.02 | -$46.7 | 208.6 | +$5,135.4 | -$143.3 | -$943.1 | $0.0 | 1.50e-11 |
| **BTC-4DEC26** | Fixed-Interval | +$3,039.1 | $591.4 | +5.14 | +$1,778.6 | 208.6 | +$5,135.4 | -$143.3 | -$943.1 | -$1,089.2 | 1.41e-11 |
| **BTC-4DEC26** | Whalley-Wilmott | +$4,088.2 | $897.6 | +4.55 | +$1,905.4 | 208.6 | +$5,135.4 | -$143.3 | -$943.1 | **-$165.7** | 1.50e-11 |
| **BTC-4DEC26** | **Full Desk** | +$3,415.9 | **$477.0** | **+7.16** | **+$2,414.2** | 122.5 | +$3,752.6 | **-$14.9** | **-$96.1** | -$250.3 | 3.64e-12 |
| **ETH-4DEC26** | Unhedged | +$157.6 | $98.4 | +1.60 | -$37.5 | 190.7 | +$156.6 | -$4.6 | -$5.1 | $0.0 | 4.55e-13 |
| **ETH-4DEC26** | Fixed-Interval | +$120.6 | $12.2 | +9.89 | +$96.5 | 190.7 | +$156.6 | -$4.6 | -$5.1 | -$28.5 | 4.69e-13 |
| **ETH-4DEC26** | Whalley-Wilmott | +$144.6 | $28.9 | +5.00 | +$85.6 | 190.7 | +$156.6 | -$4.6 | -$5.1 | **-$5.7** | 4.55e-13 |
| **ETH-4DEC26** | **Full Desk** | +$105.0 | $16.4 | +6.39 | +$70.3 | 108.4 | +$112.6 | **-$0.7** | **-$0.6** | -$6.9 | 2.27e-13 |

### 5.2 Deribit-Calibrated 48-Hour Full-Session Stress Monte Carlo ($N = 1000$ Paths)

| Asset | Policy | Mean P&L | Std | Sharpe | 5% CVaR | Mean Fills | Spread | Gamma | Vega MTM | Hedge TxCost |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BTC-4DEC26** | Unhedged | +$11,563.3 | $55,335.2 | +0.21 | -$133,482.1 | 835.3 | +$20,181.7 | -$12,016.3 | -$7,939.6 | $0.0 |
| **BTC-4DEC26** | Fixed-Interval | +$9,688.5 | $40,098.8 | +0.24 | -$92,143.9 | 835.3 | +$20,181.7 | -$12,016.3 | -$7,939.6 | -$2,265.8 |
| **BTC-4DEC26** | Whalley-Wilmott | +$11,479.6 | $41,377.7 | +0.28 | -$92,508.2 | 835.3 | +$20,181.7 | -$12,016.3 | -$7,939.6 | **-$425.6** |
| **BTC-4DEC26** | **Full Desk** | +$7,765.8 | **$6,198.6** | **+1.25** | **-$6,191.0** | 612.1 | +$16,682.5 | **-$564.2** | -$8,230.5 | -$815.2 |
| **ETH-4DEC26** | Unhedged | +$145.8 | $1,960.8 | +0.07 | -$4,959.6 | 765.9 | +$628.9 | -$387.4 | -$437.6 | $0.0 |
| **ETH-4DEC26** | Fixed-Interval | +$136.8 | $1,413.5 | +0.10 | -$3,349.6 | 765.9 | +$628.9 | -$387.4 | -$437.6 | -$60.7 |
| **ETH-4DEC26** | Whalley-Wilmott | +$191.7 | $1,443.4 | +0.13 | -$3,390.1 | 765.9 | +$628.9 | -$387.4 | -$437.6 | **-$13.0** |
| **ETH-4DEC26** | **Full Desk** | +$102.9 | **$273.3** | **+0.38** | **-$526.0** | 542.7 | +$510.3 | **-$23.1** | -$385.7 | -$23.0 |

**Key takeaway:** Over the 70-minute live window with liquid OTM spreads, **Whalley-Wilmott** cuts hedge drag by **84.8%** on BTC (`-$165.7` vs. `-$1,089.2`) and **80.1%** on ETH (`-$5.7` vs. `-$28.5`), while **Full Desk** retains **57–59%** of baseline fills, slashes the minute-42 crash's BTC Gamma (`-$14.9` vs. `-$143.3`, **89.6%**) and Vega (`-$96.1` vs. `-$943.1`, **89.8%**) hits by **~90%**, and achieves the highest BTC live replay Sharpe (**`+7.16`**) and 5% CVaR (**`+$2,414.2`**). Over a full 48-hour stress session using Deribit's liquid strike/smile/spread geometry, **Full Desk** retains **71–73%** of fill volume while improving Sharpe by **5.2× on BTC (`+1.25` vs. `+0.24`)** and **3.9× on ETH (`+0.38` vs. `+0.10`)**, cutting 5% CVaR tail losses by **14.9×** on BTC (`-$6,191.0` vs. `-$92,143.9`) and **6.4×** on ETH (`-$526.0` vs. `-$3,349.6`).

---

## 6. Experiment 5: Sticky-Delta vs. Sticky-Strike Strictly Causal Shadow Delta Hedging

- **Configuration:** 9 strikes (`88..112`, $F_0 = 100$, $T_0 = 14\text{d}$), 192 steps (48h of 15-min bars), $N = 1000$ paths per cell, `c_tx = 2 bps`, persistent Heston stochastic volatility ($\sigma_0 = 0.50, \kappa_v = 5.0, \xi_v = 1.80, \text{iv\_adjust\_speed} = 0.95$), SABR/Heston-consistent skew $b_1(\rho) = \frac{1}{2}\frac{\rho \xi_v}{2\sigma_0}$ ($\{0.00, -0.36, -0.63\}$ for $\rho \in \{0.0, -0.4, -0.7\}$, Bergomi Skew-Stickiness Ratio $\mathcal{R} \approx 2$), plus a pure sticky-delta smile-slide ablation at lower orthogonal vol-of-vol ($\rho = 0.0, b_1 = -0.65, \xi_v = 0.60$) to isolate cross-strike slide identification from unhedgeable vol variance.
- **Strictly Causal Shadow Delta Estimator (`src/optmm/estimator.py`):** At each step, the desk computes its fair mid smile slope $s_j(t) = \partial \sigma(K_j) / \partial \ln K$ via exact 3-point non-uniform Lagrange differentiation (`compute_quoted_smile_slope`), identifies sticky-delta vs. sticky-strike slide ($\hat{\lambda}_{\text{slide}, t} \in [0, 1]$) from past demeaned cross-strike IV changes using the causal trapezoidal midpoint slope $\frac{1}{2}(s_j(t-1) + s_j(t))$ (cancelling $O(b_2 r^2)$ quadratic smile curvature bias identically on large jumps), estimates parallel spot-vol leverage $\hat{\beta}_{\text{ATM}, t}$ via ridge-regularized causal RLS, and hedges $\Delta_{\text{shadow}}(K_j) = \Delta_{\text{BS}}(K_j) + \mathcal{V}(K_j) \cdot \frac{1}{F_t}(\hat{\beta}_{\text{ATM}, t} - \hat{\lambda}_{\text{slide}, t} s_j(t))$ (exact put-call parity preserved; bit-identical future-mutation causality verified in `tests/test_shadow_and_calendar.py`).

![Experiment 5: Sticky-Delta vs Sticky-Strike Shadow Delta Hedging](results/figures/fig5_shadow_delta.png)

| Smile Regime | $\rho$ ($b_1$) | Hedger | BS Mean / Std | Shadow Mean / Std | BS `Std(Δ+Vega+Tx)` | Shadow `Std(Δ+Vega+Tx)` | Tracking-Err Red. | BS 5% CVaR | Shadow 5% CVaR ($\Delta$) | BS / Shadow SR | Max Cons. Err |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Sticky-Delta** | `0.0` (`0.00`) | Fixed-Interval | +27.62 / 31.33 | +27.59 / 31.52 | 31.76 | 31.95 | -0.6% | -38.92 | -39.56 (-0.64) | +0.88 / +0.88 | 1.14e-13 |
| **Sticky-Delta** | `0.0` (`0.00`) | Whalley-Wilmott | +31.65 / 34.00 | +31.68 / 33.87 | 34.28 | 34.16 | +0.4% | -38.66 | -39.22 (-0.56) | +0.93 / +0.94 | 1.14e-13 |
| **Sticky-Delta** | `-0.4` (`-0.36`) | Fixed-Interval | +28.60 / 30.74 | +28.34 / 30.18 | 31.06 | 30.50 | +1.8% | -36.41 | -36.17 (+0.24) | +0.93 / +0.94 | 1.21e-13 |
| **Sticky-Delta** | `-0.4` (`-0.36`) | Whalley-Wilmott | +31.96 / 34.90 | +31.78 / 33.92 | 35.11 | 34.15 | +2.8% | -44.16 | -41.37 (+2.79) | +0.92 / +0.94 | 1.14e-13 |
| **Sticky-Delta** | `-0.7` (`-0.63`) | Fixed-Interval | +27.61 / 24.70 | +27.60 / 22.52 | 24.96 | **22.85** | **+8.4%** | -25.61 | **-21.27 (+4.34)** | +1.12 / **+1.23** | 1.28e-13 |
| **Sticky-Delta** | `-0.7` (`-0.63`) | Whalley-Wilmott | +31.64 / 28.70 | +31.47 / 26.50 | 28.89 | **26.74** | **+7.5%** | -36.17 | **-29.32 (+6.86)** | +1.10 / **+1.19** | 1.21e-13 |
| **Sticky-Strike** | `0.0` (`0.00`) | Fixed-Interval | +28.37 / 32.30 | +28.40 / 32.41 | 32.59 | 32.71 | -0.4% | -46.92 | -47.28 (-0.36) | +0.88 / +0.88 | 1.28e-13 |
| **Sticky-Strike** | `0.0` (`0.00`) | Whalley-Wilmott | +31.96 / 35.10 | +32.01 / 35.14 | 35.32 | 35.36 | -0.1% | -47.11 | -46.60 (+0.51) | +0.91 / +0.91 | 1.14e-13 |
| **Sticky-Strike** | `-0.4` (`-0.36`) | Fixed-Interval | +28.49 / 30.97 | +28.04 / 28.64 | 31.47 | **28.99** | **+7.9%** | -37.67 | **-33.08 (+4.58)** | +0.92 / **+0.98** | 1.21e-13 |
| **Sticky-Strike** | `-0.4` (`-0.36`) | Whalley-Wilmott | +32.17 / 33.69 | +31.83 / 31.89 | 34.07 | **32.17** | **+5.6%** | -40.09 | **-36.48 (+3.61)** | +0.95 / **+1.00** | 1.28e-13 |
| **Sticky-Strike** | `-0.7` (`-0.63`) | Fixed-Interval | +27.80 / 29.80 | +28.67 / 22.24 | 30.80 | **22.63** | **+26.5%** | -33.95 | **-20.86 (+13.09)** | +0.93 / **+1.29** | 1.28e-13 |
| **Sticky-Strike** | `-0.7` (`-0.63`) | Whalley-Wilmott | +31.93 / 32.91 | +32.71 / 26.59 | 33.70 | **26.95** | **+20.0%** | -43.37 | **-24.51 (+18.86)** | +0.97 / **+1.23** | 1.28e-13 |
| **Pure Sticky-Δ** ($\xi_v=0.6$) | `0.0` (`-0.65`) | Fixed-Interval | +25.72 / 16.41 | +25.93 / 10.92 | 17.17 | **10.91** | **+36.5%** | -11.85 | **+2.24 (+14.09)** | +1.57 / **+2.37** | 1.28e-13 |
| **Pure Sticky-Δ** ($\xi_v=0.6$) | `0.0` (`-0.65`) | Whalley-Wilmott | +28.00 / 22.52 | +28.35 / 17.86 | 23.07 | **17.96** | **+22.2%** | -29.35 | **-11.89 (+17.46)** | +1.24 / **+1.59** | 1.14e-13 |

**Key takeaway:**
- **Converging to the Orthogonal Vol-of-Vol Floor:** Under sticky-strike at $\rho = -0.7$, Shadow Delta achieves a **`26.5%`** fixed-interval (`20.0%` WW) spot-vol tracking-error reduction—closely matching the theoretical maximum $1 - \sqrt{1 - \rho^2} = 28.6\%$—and improves 5% CVaR by **`+$13.09`** (fixed) / **`+$18.86`** (WW) with almost zero extra hedge transaction cost (`$3.98` vs. `$3.94`). Under SABR-calibrated sticky-delta ($\mathcal{R} \approx 2$), the smile slide $-b_1 > 0$ naturally cancels half of the ATM leverage $\beta_{\text{ATM}} = 2 b_1 < 0$, so BS Delta starts with lower error (`$24.96` vs. `$30.80`), yet causal Shadow Delta eliminates the remaining correlated component and drives **both** regimes down to the exact same irreducible orthogonal vol floor (`$22.85` and `$22.63`).
- **Zero Degradation at $\rho = 0$ & Pure Smile-Slide Proof:** When $\rho = 0$ and $b_1 = 0$, Bayesian shrinkage keeps Shadow Delta within `0.6%` of vanilla BS Delta (zero overfitting). When $\rho = 0$ with steep sticky-delta put skew ($b_1 = -0.65$), causal slide identification ($\hat{\lambda}_{\text{slide}} \to 1$ on bar 1) cuts tracking error by **`36.5%`** (fixed) / **`22.2%`** (WW) and flips fixed-interval 5% CVaR positive (**`+$2.24`** vs. `-$11.85`).

---

## 7. Experiment 6: Two-Expiry Calendar Book (7d Front + 30d Back) & Cross-Expiry Gamma/Vega Hedging

- **Configuration:** 2-expiry option book (`T_front = 7d`, `T_back = 30d`) across 7 shared strikes (`88..112`, 28 total contracts), 192 steps (48h of 15-min bars), $N = 1000$ paths under front-expiry `vol_jump` stress (`c_tx = 2 bps`, realistic back-month half-spread `0.90` vol pts vs. `0.45` front, `78% / 22%` front/back customer flow split, `alpha = 0.20`, `uninformed_buy_bias = 0.08`).
- **Enforced Static + Calendar No-Arbitrage (`src/optmm/calendar.py`):** Under the shared-forward futures-option convention ($F(T_1) = F(T_2) = F$, where fixed strike $K$ coincides identically with fixed log-moneyness $k = \ln(K/F)$ even when $r \neq 0$), every simulated market step and every desk reservation surface enforces single-slice parity/vertical/butterfly convexity on **both** slices AND strict calendar total-variance monotonicity $w(k, T_{\text{back}}) = \sigma_{\text{back}}(k)^2 T_{\text{back}} \ge \sigma_{\text{front}}(k)^2 T_{\text{front}} = w(k, T_{\text{front}})$ (equivalently $e^{r T_{\text{back}}} V(K, T_{\text{back}}) \ge e^{r T_{\text{front}}} V(K, T_{\text{front}})$), yielding **`single_slice_arb_violations == 0`**, **`calendar_arb_violations == 0`**, and global $\min(w_2 - w_1) = 1.76 \times 10^{-2} > 0$ across 100% of paths, steps, and strikes.

![Experiment 6: Two-Expiry Calendar Book and Cross-Expiry Hedging](results/figures/fig6_calendar_hedging.png)

| Policy | Mean P&L | Std | Sharpe | 5% CVaR | Win % | Spread | Gamma | Theta | Vega MTM | Spot TxCost | Back Opt Spread Cost (Lots) | Cal. Arb | Max Cons. Err |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Spot-Delta Only (Fixed) | +14.55 | 17.95 | +0.81 | -33.87 | 83.5% | +27.29 | -31.66 | +23.57 | -1.96 | -3.55 | $0.00 (0.0) | 0 | 2.17e-13 |
| Spot-Delta Only (WW) | +18.39 | 26.77 | +0.69 | -53.91 | 80.6% | +27.29 | -31.66 | +23.57 | -1.96 | -0.72 | $0.00 (0.0) | 0 | 2.01e-13 |
| Cal-Hedge Loose (`20×`) | +22.30 | 11.85 | +1.88 | -3.48 | 97.0% | +27.29 | -9.54 | +13.62 | -0.03 | -0.89 | -9.41 (47.4) | 0 | 1.14e-13 |
| **Cal-Hedge Balanced (`6×`)** | **+25.17** | **11.47** | **+2.19** | **+4.62** | **99.4%** | +27.29 | **-1.73** | +10.16 | +0.70 | -1.45 | **-11.10 (55.7)** | 0 | 1.63e-13 |
| Cal-Hedge Tight (`2×`, target `0.40`) | +25.93 | 12.36 | +2.10 | +4.92 | 99.3% | +27.29 | +0.72 | +9.06 | +0.94 | -1.78 | -11.59 (58.1) | 0 | 1.71e-13 |
| **Cal Full Desk (Bayes+Cal)** | +14.16 | **3.72** | **+3.81** | **+5.92** | **99.9%** | +16.56 | **-1.21** | +0.97 | -0.14 | -0.90 | **-1.17 (5.9)** | 0 | 4.97e-14 |

**Exact Spread-Cost vs. Tail-CVaR Frontier (Whalley-Wilmott Base):**

| Trigger Threshold ($\times \Gamma_{\text{front, ATM}}$) | Spot-Only | `45×` | `30×` | `20×` | `12×` | **`6×` (Opt)** | `3×` | `1.5×` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Back-Month Spread Cost Paid (USD) | $0.00 | $6.49 | $8.23 | $9.41 | $10.38 | **$11.10** | $11.46 | $11.62 |
| Mean Cross-Hedge Trades (Lots) | 0.0 (0.0) | 2.1 (32.8) | 3.8 (41.5) | 6.1 (47.4) | 10.2 (52.1) | **18.6 (55.7)** | 30.1 (57.4) | 41.9 (58.3) |
| **5% CVaR (USD)** | **-53.91** | -24.46 | -12.68 | -3.48 | +1.79 | **+4.62** | +4.98 | +4.88 |
| **Session Sharpe** | **+0.69** | +1.10 | +1.48 | +1.88 | +2.12 | **+2.19** | +2.14 | +2.09 |

**Key takeaway:** Underlying futures carry zero Gamma and zero Vega, leaving spot-delta-only desks exposed to **`-$31.66`** mean Gamma bleed and **`-$53.91`** 5% CVaR under 7-day vol-jump stress. Crossing the back-month 30d ATM straddle when net short Gamma/Vega breaches `6×` pays **`$11.10`** in total back-month option half-spreads (`55.7` straddles), slashes Gamma bleed by **94.5%** (`-$1.73` vs. `-$31.66`), flips 5% CVaR from `-$53.91` positive to **`+$4.62`**, and raises Sharpe **3.2×** (`+2.19` vs. `+0.69`). Tightening further (`3×` / `1.5×`) illustrates the genuine institutional tradeoff: back-month spread cost rises to `$11.46–$11.62` and excess long back-month Vega increases P&L Std (`11.47` -> `12.45`), reducing Sharpe back down to `+2.09`. Pairing cross-expiry hedging with Full Desk Bayesian quoting achieves **`+3.81` Sharpe**, **`+$5.92` 5% CVaR**, and **`99.9%` win rate** while spending only **`$1.17`** in back-month spreads (`5.9` straddles).

---

## 8. Reproducibility

```powershell
uv sync --python 3.12
uv run pytest
uv run ruff check src tests scripts
uv run python scripts/run_experiments.py --output-dir results --n-paths 1000 --n-replay 500
```

All Monte Carlo seeds (`101`, `202`, `303`, `404`, `505`, `606`) and the bundled calibrated Deribit snapshot (`data/deribit_2026_11_25_calibration.json`) are deterministic and self-contained.
