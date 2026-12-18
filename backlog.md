# Backlog

## In progress

## Waiting on me

## Decided
- 2026-12-18: Use Black-76 forward-based pricing with OTM-anchored put-call parity to match listed futures-option conventions and eliminate deep-ITM cancellation.
- 2026-12-18: Store compact calibrated Deribit 2026-11-25 BTC/ETH snapshot JSON in `data/` so experiments run offline and deterministically.
- 2026-12-18: Use spread-relative reservation IV skewing with a hard no-cross-fair guard and decoupled dual-channel causal Bayesian HMM (return-variance regime `p_regime` + delta-hedged markout / lot-invariant flow toxicity `p_toxic`) so high-vol regimes keep active fill participation while toxic sweeps trigger asymmetric defense.
- 2026-12-18: Accrue self-financing cash interest (`exp(r*dt) - 1`) under non-zero rates, enforce static no-arbitrage on extreme simulated smile wings, verify quote no-arbitrage across 100% of paths/steps, and anchor Deribit replay/MC to liquid OTM parity spreads with strictly causal `t=0` estimator initialization.

## Proposed
- Multi-expiry calendar spread quoting and term-structure vega bucketing (weighted vega across front/back expiries).
- American early-exercise boundary extension via Barone-Adesi-Whaley approximation for single-stock equity options.
- GPU-accelerated path simulation option for 100k-path tail-risk importance sampling.
