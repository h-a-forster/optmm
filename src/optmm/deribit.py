"""Loader for calibrated real Deribit BTC & ETH option smile and replay datasets."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from optmm.market import MarketConfig, MarketPaths, simulate_market_paths

DEFAULT_CALIBRATION_PATH = Path(__file__).resolve().parents[2] / "data" / "deribit_2026_11_25_calibration.json"


@dataclass(frozen=True)
class DeribitDataset:
    """Calibrated live Deribit option book geometry and 70-minute smile trajectory."""

    key: str
    currency: str
    expiry: str
    start_utc: str
    end_utc: str
    dt_seconds: float
    initial_ttm_years: float
    strikes: np.ndarray
    initial_forward: float
    realized_vol_annualized: float
    initial_atm_iv: float
    mean_skew_b1: float
    mean_curvature_b2: float
    call_half_spread_usd: np.ndarray
    put_half_spread_usd: np.ndarray
    ref_half_spread_usd: np.ndarray
    deribit_parity_median_err_usd: float
    forward_path: np.ndarray
    dvol_path: np.ndarray
    atm_iv_path: np.ndarray
    skew_path: np.ndarray
    curvature_path: np.ndarray
    mark_iv_matrix: np.ndarray


def load_deribit_calibration(
    path: Path | None = None,
) -> dict[str, DeribitDataset]:
    """Load calibrated Deribit BTC/ETH datasets from the bundled JSON artifact."""
    calib_path = path or DEFAULT_CALIBRATION_PATH
    raw: dict[str, Any] = json.loads(calib_path.read_text(encoding="utf-8"))
    out: dict[str, DeribitDataset] = {}
    for key, ds in raw["datasets"].items():
        out[key] = DeribitDataset(
            key=key,
            currency=ds["currency"],
            expiry=ds["expiry"],
            start_utc=ds["start_utc"],
            end_utc=ds["end_utc"],
            dt_seconds=float(ds["dt_seconds"]),
            initial_ttm_years=float(ds["initial_ttm_years"]),
            strikes=np.array(ds["strikes"], dtype=np.float64),
            initial_forward=float(ds["initial_forward"]),
            realized_vol_annualized=float(ds["realized_vol_annualized"]),
            initial_atm_iv=float(ds["initial_atm_iv"]),
            mean_skew_b1=float(ds["mean_skew_b1"]),
            mean_curvature_b2=float(ds["mean_curvature_b2"]),
            call_half_spread_usd=np.array(ds["call_half_spread_usd"], dtype=np.float64),
            put_half_spread_usd=np.array(ds["put_half_spread_usd"], dtype=np.float64),
            ref_half_spread_usd=np.array(ds["ref_half_spread_usd"], dtype=np.float64),
            deribit_parity_median_err_usd=float(ds["deribit_parity_median_err_usd"]),
            forward_path=np.array(ds["forward_path"], dtype=np.float64),
            dvol_path=np.array(ds["dvol_path"], dtype=np.float64),
            atm_iv_path=np.array(ds["atm_iv_path"], dtype=np.float64),
            skew_path=np.array(ds["skew_path"], dtype=np.float64),
            curvature_path=np.array(ds["curvature_path"], dtype=np.float64),
            mark_iv_matrix=np.array(ds["mark_iv_matrix"], dtype=np.float64),
        )
    return out


def build_deribit_replay_paths(
    ds: DeribitDataset,
    n_paths: int = 500,
) -> MarketPaths:
    """Wrap the recorded Deribit live trajectory into a MarketPaths object for Monte Carlo flow replay."""
    m = len(ds.forward_path) - 1
    dt_years = ds.dt_seconds / (365.0 * 86400.0)
    ttms = np.maximum(ds.initial_ttm_years - np.arange(m + 1, dtype=np.float64) * dt_years, 1e-6)

    forwards = np.broadcast_to(ds.forward_path[np.newaxis, :], (n_paths, m + 1)).copy()
    atm_ivs = np.broadcast_to(ds.atm_iv_path[np.newaxis, :], (n_paths, m + 1)).copy()
    strike_vols = np.broadcast_to(ds.mark_iv_matrix[np.newaxis, :, :], (n_paths, m + 1, len(ds.strikes))).copy()

    # Empirically mark steps where single-bar realized vol exceeds ATM IV as stressed (diagnostic only)
    log_ret = np.diff(np.log(ds.forward_path))
    inst_rv = np.concatenate([[ds.realized_vol_annualized], np.abs(log_ret) / np.sqrt(dt_years)])
    regimes_1d = (inst_rv > ds.atm_iv_path * 1.15).astype(np.int8)
    regimes = np.broadcast_to(regimes_1d[np.newaxis, :], (n_paths, m + 1)).copy()
    inst_vols = np.broadcast_to(inst_rv[np.newaxis, :], (n_paths, m + 1)).copy()
    jump_sizes = np.zeros((n_paths, m + 1), dtype=np.float64)

    # Liquid OTM-anchored parity-consistent half-spreads across Call and Put books
    # (avoids inflated deep-ITM Deribit book spreads that no liquidity taker would cross vs OTM+futures)
    ref_hs = np.concatenate([ds.ref_half_spread_usd, ds.ref_half_spread_usd])
    # Safeguard against zero spreads
    floor_usd = ds.initial_forward * 2e-4
    ref_hs = np.maximum(ref_hs, floor_usd)

    return MarketPaths(
        forwards=forwards,
        atm_ivs=atm_ivs,
        strike_vols=strike_vols,
        regimes=regimes,
        inst_vols=inst_vols,
        jump_sizes=jump_sizes,
        ttms=ttms,
        strikes=ds.strikes.copy(),
        ref_half_spreads=ref_hs,
        dt_years=dt_years,
        rate=0.0,
    )


def simulate_deribit_calibrated_mc(
    ds: DeribitDataset,
    n_paths: int = 1000,
    n_steps: int = 192,
    dt_minutes: float = 15.0,
    seed: int = 404,
) -> MarketPaths:
    """Simulate full-session stochastic-vol/jump Monte Carlo anchored to Deribit's real strike/smile/spread geometry."""
    ref_hs = np.concatenate([ds.ref_half_spread_usd, ds.ref_half_spread_usd])
    ref_hs = np.maximum(ref_hs, ds.initial_forward * 2e-4)

    cfg = MarketConfig(
        strikes=ds.strikes.copy(),
        f0=ds.initial_forward,
        ttm0=ds.initial_ttm_years,
        dt_years=(dt_minutes / 60.0) / (24.0 * 365.0),
        n_steps=n_steps,
        rate=0.0,
        regime_mode="regime_switch",
        sigma_calm=ds.initial_atm_iv * 0.92,
        sigma_stress=max(ds.realized_vol_annualized * 1.35, ds.initial_atm_iv * 1.65),
        skew_b1=ds.mean_skew_b1,
        curv_b2=ds.mean_curvature_b2,
        skew_stress_add=-0.25,
        ref_half_spreads=ref_hs,
    )
    return simulate_market_paths(cfg, n_paths=n_paths, seed=seed)
