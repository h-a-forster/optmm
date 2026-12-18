# Backlog

## In progress

## Waiting on me

## Decided
- 2026-12-18: Use Black-76 forward-based pricing with OTM-anchored put-call parity to match listed futures-option conventions and eliminate deep-ITM cancellation.
- 2026-12-18: Store compact calibrated Deribit 2026-11-25 BTC/ETH snapshot JSON in `data/` so experiments run offline and deterministically.
- 2026-12-18: Use spread-relative reservation IV skewing with a hard no-cross-fair guard and decoupled dual-channel causal Bayesian HMM (return-variance regime `p_regime` + delta-hedged markout / lot-invariant flow toxicity `p_toxic`) so high-vol regimes keep active fill participation while toxic sweeps trigger asymmetric defense.
- 2026-12-18: Accrue self-financing cash interest (`exp(r*dt) - 1`) under non-zero rates, enforce static no-arbitrage on extreme simulated smile wings, verify quote no-arbitrage across 100% of paths/steps, and anchor Deribit replay/MC to liquid OTM parity spreads with strictly causal `t=0` estimator initialization.
- 2026-12-18: Add sticky-delta vs. sticky-strike smile dynamics and strictly causal Shadow Delta hedging (`Delta_shadow = Delta_BS + Vega * d_sigma/dF` using 3-point Lagrange slope of the desk's quoted smile + causal cross-strike slide identification + ridge-regularized RLS spot-vol leverage).
- 2026-12-18: Add two-expiry calendar book (7d front + 30d back) enforcing both single-slice no-arbitrage and calendar total-variance monotonicity (`w(k, T_back) >= w(k, T_front)`) with cross-expiry back-month ATM straddle gamma/vega hedging and exact P&L conservation.
- 2026-12-18: Harden Shadow Delta & two-expiry calendar engine: use causal trapezoidal midpoint slope to eliminate $O(b_2 r^2)$ curvature bias on jumps, feed fair mid smile (not inventory-skewed reservation vols) to Shadow Delta, enforce post-trade hysteresis bounds on `hedge_long_side=True` to eliminate gamma-vs-vega oscillation churn, sync front-slice quotes on calendar repair, and tighten calendar crossed-quote validation.

## Proposed
- American early-exercise boundary extension via Barone-Adesi-Whaley approximation for single-stock equity options.
- GPU-accelerated path simulation option for 100k-path tail-risk importance sampling.
