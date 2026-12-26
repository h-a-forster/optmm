"""Extract calibrated BTC and ETH option smile & live replay geometry from Deribit NDJSON snapshots.

Reads raw NDJSON files strictly read-only and writes a compact JSON artifact suitable for
offline reproducible simulations.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

EXPIRY_UTC_HOUR = 8  # Deribit options expire at 08:00 UTC


def parse_deribit_expiry(expiry_code: str) -> datetime:
    """Parse Deribit expiry code such as '4DEC26' or '25DEC26' to UTC datetime."""
    dt = datetime.strptime(expiry_code, "%d%b%y").replace(
        hour=EXPIRY_UTC_HOUR, minute=0, second=0, tzinfo=UTC
    )
    return dt


def load_dvol_series(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load unique (timestamp_ms, dvol_decimal) pairs from a Deribit DVOL NDJSON file."""
    by_ts: dict[int, float] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            obj = json.loads(line)
            for row in obj.get("data", []):
                ts_ms = int(row[0])
                # row = [ts, open, high, low, close]
                by_ts[ts_ms] = float(row[4]) / 100.0
    ts = np.array(sorted(by_ts.keys()), dtype=np.int64)
    vals = np.array([by_ts[t] for t in ts], dtype=np.float64)
    return ts, vals


def extract_currency_dataset(
    input_dir: Path,
    ccy: str,
    expiry_code: str,
    n_strikes: int = 9,
    stride: int = 10,
) -> dict[str, Any]:
    """Extract a 9-strike multi-snapshot smile trajectory for one currency and expiry."""
    opt_path = input_dir / f"options-{ccy}.ndjson"
    dvol_path = input_dir / f"dvol-{ccy}.ndjson"
    expiry_dt = parse_deribit_expiry(expiry_code)

    dvol_ts, dvol_vals = load_dvol_series(dvol_path)

    # Pass 1: determine the 9 strikes closest to initial ATM forward with both C & P
    with opt_path.open("r", encoding="utf-8") as fh:
        first_obj = json.loads(fh.readline())

    first_rows = [r for r in first_obj["rows"] if r[0].split("-")[1] == expiry_code]
    f0 = float(next(r[5] for r in first_rows if r[5] is not None))
    by_strike_init: dict[float, dict[str, list[Any]]] = {}
    for r in first_rows:
        parts = r[0].split("-")
        k = float(parts[2])
        cp = parts[3]
        by_strike_init.setdefault(k, {})[cp] = r

    valid_strikes = [k for k, d in by_strike_init.items() if "C" in d and "P" in d]
    selected_strikes = sorted(sorted(valid_strikes, key=lambda x: abs(x - f0))[:n_strikes])
    strike_idx = {k: idx for idx, k in enumerate(selected_strikes)}

    # Pass 2: sample every `stride` snapshots across the full file
    timestamps_ms: list[int] = []
    forwards: list[float] = []
    dvol_aligned: list[float] = []
    iv_rows: list[list[float]] = []
    call_spreads_usd: list[list[float]] = [[] for _ in range(n_strikes)]
    put_spreads_usd: list[list[float]] = [[] for _ in range(n_strikes)]
    parity_errs_usd: list[float] = []

    with opt_path.open("r", encoding="utf-8") as fh:
        for line_idx, line in enumerate(fh):
            if line_idx % stride != 0:
                continue
            obj = json.loads(line)
            ts_ms = int(obj["t_recv_ms"])
            snap_by_k: dict[int, dict[str, list[Any]]] = {}
            f_val: float | None = None
            for r in obj["rows"]:
                parts = r[0].split("-")
                if parts[1] != expiry_code:
                    continue
                k = float(parts[2])
                idx = strike_idx.get(k)
                if idx is None:
                    continue
                if f_val is None and r[5] is not None:
                    f_val = float(r[5])
                snap_by_k.setdefault(idx, {})[parts[3]] = r

            if f_val is None or len(snap_by_k) < n_strikes:
                continue

            ivs = []
            ok = True
            for i in range(n_strikes):
                c_row = snap_by_k[i].get("C")
                p_row = snap_by_k[i].get("P")
                if (
                    c_row is None
                    or p_row is None
                    or c_row[3] is None
                    or c_row[4] is None
                    or p_row[3] is None
                    or p_row[4] is None
                ):
                    ok = False
                    break
                # Mark IV (percent -> decimal)
                iv_c = float(c_row[4]) / 100.0
                iv_p = float(p_row[4]) / 100.0
                ivs.append(0.5 * (iv_c + iv_p))

                # Observed bid-ask spread in USD (Deribit quotes in underlying coin)
                if c_row[1] is not None and c_row[2] is not None:
                    call_spreads_usd[i].append((float(c_row[2]) - float(c_row[1])) * f_val)
                if p_row[1] is not None and p_row[2] is not None:
                    put_spreads_usd[i].append((float(p_row[2]) - float(p_row[1])) * f_val)

                # Put-call parity check on Deribit mark prices (interest_rate = 0)
                c_mark_usd = float(c_row[3]) * f_val
                p_mark_usd = float(p_row[3]) * f_val
                k_val = selected_strikes[i]
                parity_errs_usd.append(abs((c_mark_usd - p_mark_usd) - (f_val - k_val)))

            if not ok:
                continue

            timestamps_ms.append(ts_ms)
            forwards.append(f_val)
            iv_rows.append(ivs)
            # Align DVOL to nearest earlier/equal timestamp
            pos = int(np.searchsorted(dvol_ts, ts_ms, side="right")) - 1
            pos = max(0, min(pos, len(dvol_vals) - 1))
            dvol_aligned.append(float(dvol_vals[pos]))

    ts_arr = np.array(timestamps_ms, dtype=np.int64)
    f_arr = np.array(forwards, dtype=np.float64)
    iv_mat = np.array(iv_rows, dtype=np.float64)
    k_arr = np.array(selected_strikes, dtype=np.float64)

    # Fit quadratic smile sigma(x) = a + b1*x + b2*x^2, x = ln(K/F) at every snapshot
    atm_ivs = []
    skews = []
    curvs = []
    for t in range(len(f_arr)):
        x = np.log(k_arr / f_arr[t])
        coeffs = np.polyfit(x, iv_mat[t], deg=2)  # [b2, b1, a]
        curvs.append(float(coeffs[0]))
        skews.append(float(coeffs[1]))
        atm_ivs.append(float(coeffs[2]))

    # Compute realized volatility from 10s log-returns
    dt_sec = float(np.median(np.diff(ts_arr)) / 1000.0)
    dt_yr = dt_sec / (365.0 * 86400.0)
    log_ret = np.diff(np.log(f_arr))
    rv_ann = float(np.sqrt(np.mean(log_ret**2) / dt_yr))

    # Time to expiry at start (years, ACT/365)
    t0_sec = ts_arr[0] / 1000.0
    t_expiry_yr = max((expiry_dt.timestamp() - t0_sec) / (365.0 * 86400.0), 1e-6)

    # Median half-spreads in USD (OTM-preferred reference spread, plus per-side)
    c_half = [round(0.5 * float(np.median(s)), 4) if s else 0.0 for s in call_spreads_usd]
    p_half = [round(0.5 * float(np.median(s)), 4) if s else 0.0 for s in put_spreads_usd]
    # Liquid OTM/ATM half-spread for parity-consistent market quoting: min of positive observed sides
    ref_half = []
    for c, p in zip(c_half, p_half, strict=True):
        pos = [v for v in (c, p) if v > 0.0]
        ref_half.append(round(min(pos), 4) if pos else 0.0)

    return {
        "currency": ccy,
        "expiry": expiry_code,
        "expiry_utc": expiry_dt.isoformat(),
        "start_utc": datetime.fromtimestamp(ts_arr[0] / 1000.0, tz=UTC).isoformat(),
        "end_utc": datetime.fromtimestamp(ts_arr[-1] / 1000.0, tz=UTC).isoformat(),
        "n_snapshots": int(len(ts_arr)),
        "dt_seconds": round(dt_sec, 3),
        "initial_ttm_years": round(t_expiry_yr, 6),
        "strikes": [float(k) for k in selected_strikes],
        "initial_forward": round(float(f_arr[0]), 4),
        "forward_range_pct": round(
            float((f_arr.max() - f_arr.min()) / f_arr[0] * 100.0), 4
        ),
        "realized_vol_annualized": round(rv_ann, 4),
        "initial_atm_iv": round(float(atm_ivs[0]), 5),
        "mean_skew_b1": round(float(np.mean(skews)), 5),
        "mean_curvature_b2": round(float(np.mean(curvs)), 5),
        "call_half_spread_usd": c_half,
        "put_half_spread_usd": p_half,
        "ref_half_spread_usd": ref_half,
        "deribit_parity_median_err_usd": round(float(np.median(parity_errs_usd)), 4),
        "deribit_parity_p95_err_usd": round(float(np.percentile(parity_errs_usd, 95)), 4),
        "timestamps_ms": [int(t) for t in ts_arr],
        "forward_path": [round(float(v), 4) for v in f_arr],
        "dvol_path": [round(float(v), 5) for v in dvol_aligned],
        "atm_iv_path": [round(float(v), 5) for v in atm_ivs],
        "skew_path": [round(float(v), 5) for v in skews],
        "curvature_path": [round(float(v), 5) for v in curvs],
        "mark_iv_matrix": [[round(float(v), 5) for v in row] for row in iv_mat],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate Deribit option books to JSON.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory with Deribit NDJSON files")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/deribit_2026_11_25_calibration.json"),
        help="Output JSON path",
    )
    parser.add_argument("--stride", type=int, default=10, help="Snapshot stride in seconds")
    args = parser.parse_args()

    payload = {
        "source": "Deribit live public option book & DVOL snapshots (2026-11-25 06:55-08:05 UTC)",
        "stride_seconds": args.stride,
        "datasets": {
            "BTC_4DEC26": extract_currency_dataset(args.input_dir, "BTC", "4DEC26", n_strikes=9, stride=args.stride),
            "BTC_25DEC26": extract_currency_dataset(args.input_dir, "BTC", "25DEC26", n_strikes=9, stride=args.stride),
            "ETH_4DEC26": extract_currency_dataset(args.input_dir, "ETH", "4DEC26", n_strikes=9, stride=args.stride),
            "ETH_25DEC26": extract_currency_dataset(args.input_dir, "ETH", "25DEC26", n_strikes=9, stride=args.stride),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    size_kb = args.output.stat().st_size / 1024.0
    print(f"Wrote {args.output} ({size_kb:.1f} KB)")
    for key, ds in payload["datasets"].items():
        print(
            f"  {key}: F0={ds['initial_forward']:.2f}, T0={ds['initial_ttm_years']*365:.2f}d, "
            f"ATM_IV={ds['initial_atm_iv']*100:.2f}%, RV={ds['realized_vol_annualized']*100:.2f}%, "
            f"skew={ds['mean_skew_b1']:.2f}, curv={ds['mean_curvature_b2']:.2f}, "
            f"parity_med_err=${ds['deribit_parity_median_err_usd']:.2f}"
        )


if __name__ == "__main__":
    main()
