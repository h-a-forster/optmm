# Backlog

## In progress

## Waiting on me

## Decided
- 2026-12-18: Use Black-76 forward-based pricing with OTM-anchored put-call parity to match listed futures-option conventions and eliminate deep-ITM cancellation.
- 2026-12-18: Store compact calibrated Deribit 2026-11-25 BTC/ETH snapshot JSON in `data/` so experiments run offline and deterministically.
- 2026-12-18: Use spread-relative reservation IV skewing with a hard no-cross-fair guard and dual-channel causal Bayesian HMM (return-variance regime + markout/flow toxicity) to prevent negative spread capture and vol-crush whipsaw.

## Proposed
- Multi-expiry calendar spread quoting and term-structure vega bucketing (weighted vega across front/back expiries).
- American early-exercise boundary extension via Barone-Adesi-Whaley approximation for single-stock equity options.
- GPU-accelerated path simulation option for 100k-path tail-risk importance sampling.
