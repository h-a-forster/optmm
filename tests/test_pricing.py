"""Unit tests for Black-76 pricing, analytical Greeks (<1e-8 vs FD), IV solver, and no-arbitrage."""

from __future__ import annotations

import numpy as np
import pytest

from optmm.pricing import (
    black76_price_and_greeks,
    check_chain_no_arbitrage,
    count_chain_no_arbitrage_violations,
    enforce_arbitrage_free_smile,
    implied_vol_black76,
    price_full_chain,
    smile_iv,
)


@pytest.mark.parametrize("is_call", [True, False])
@pytest.mark.parametrize("rate", [0.0, 0.05])
@pytest.mark.parametrize("strike", [85.0, 100.0, 118.0])
@pytest.mark.parametrize("ttm", [7.0 / 365.0, 30.0 / 365.0, 0.5])
@pytest.mark.parametrize("sigma", [0.25, 0.55, 0.90])
def test_analytical_greeks_match_finite_differences(
    is_call: bool,
    rate: float,
    strike: float,
    ttm: float,
    sigma: float,
) -> None:
    """Verify Delta, Gamma, Vega, Theta, Vanna, Volga, and Charm to <1e-8 vs central FD."""
    forward = 100.0
    val = black76_price_and_greeks(forward, strike, ttm, sigma, is_call, rate=rate)

    # Optimal central FD step sizes balancing O(h^2) truncation vs float64 rounding
    df = 1e-5 * forward
    ds = 1e-5
    dt = 1e-5 * ttm

    vp_f = black76_price_and_greeks(forward + df, strike, ttm, sigma, is_call, rate=rate)
    vm_f = black76_price_and_greeks(forward - df, strike, ttm, sigma, is_call, rate=rate)

    vp_s = black76_price_and_greeks(forward, strike, ttm, sigma + ds, is_call, rate=rate)
    vm_s = black76_price_and_greeks(forward, strike, ttm, sigma - ds, is_call, rate=rate)

    vp_t = black76_price_and_greeks(forward, strike, ttm + dt, sigma, is_call, rate=rate)
    vm_t = black76_price_and_greeks(forward, strike, ttm - dt, sigma, is_call, rate=rate)

    fd_delta = (vp_f.price - vm_f.price) / (2.0 * df)
    fd_gamma = (vp_f.delta - vm_f.delta) / (2.0 * df)
    fd_vega = (vp_s.price - vm_s.price) / (2.0 * ds)
    # Theta = dV/dt = -dV/dT
    fd_theta = -(vp_t.price - vm_t.price) / (2.0 * dt)
    fd_vanna = (vp_s.delta - vm_s.delta) / (2.0 * ds)
    fd_volga = (vp_s.vega - vm_s.vega) / (2.0 * ds)
    fd_charm = -(vp_t.delta - vm_t.delta) / (2.0 * dt)

    assert np.isclose(val.delta, fd_delta, rtol=1e-8, atol=1e-9)
    assert np.isclose(val.gamma, fd_gamma, rtol=1e-8, atol=1e-9)
    assert np.isclose(val.vega, fd_vega, rtol=1e-8, atol=1e-9)
    assert np.isclose(val.theta, fd_theta, rtol=1e-8, atol=1e-7)
    assert np.isclose(val.vanna, fd_vanna, rtol=1e-8, atol=1e-8)
    assert np.isclose(val.volga, fd_volga, rtol=1e-8, atol=1e-8)
    assert np.isclose(val.charm, fd_charm, rtol=1e-8, atol=1e-7)

    # Black-76 PDE identity: Theta + 0.5 * sigma^2 * F^2 * Gamma == r * V
    pde_lhs = val.theta + 0.5 * sigma * sigma * forward * forward * val.gamma
    assert np.isclose(pde_lhs, rate * val.price, rtol=1e-12, atol=1e-12)


def test_put_call_parity_and_static_no_arbitrage() -> None:
    """Verify exact put-call parity (<1e-12) and zero static/quote arbitrage across 9 strikes."""
    forward = 59200.0
    strikes = np.array([55000, 56000, 57000, 58000, 59000, 60000, 61000, 62000, 63000], dtype=float)
    ttm = 9.0 / 365.0
    vols = smile_iv(strikes, forward, atm_iv=0.53, skew_b1=-0.90, curv_b2=3.5)

    chain = price_full_chain(forward, strikes, ttm, vols, rate=0.0)
    half_spread = np.full_like(chain.price, 35.0)
    bids = np.maximum(chain.price - half_spread, 0.0)
    asks = chain.price + half_spread

    check = check_chain_no_arbitrage(strikes, forward, ttm, chain.price, bids, asks, rate=0.0)
    assert check.parity_max_err < 1e-12
    assert check.all_passed

    # Also test with non-zero discount rate
    chain_r = price_full_chain(forward, strikes, ttm, vols, rate=0.04)
    check_r = check_chain_no_arbitrage(strikes, forward, ttm, chain_r.price, rate=0.04)
    assert check_r.parity_max_err < 1e-11
    assert check_r.all_passed


def test_implied_vol_roundtrip() -> None:
    """Verify Black-76 implied volatility inversion matches input vol to <1e-9."""
    forward = 1660.0
    ttm = 14.0 / 365.0
    for strike in (1500.0, 1660.0, 1850.0):
        for sigma in (0.30, 0.65, 1.10):
            for is_call in (True, False):
                price = float(black76_price_and_greeks(forward, strike, ttm, sigma, is_call).price)
                iv = implied_vol_black76(price, forward, strike, ttm, is_call)
                assert abs(iv - sigma) < 1e-9


def test_implied_vol_extreme_high_vol_btc_scale_and_bounds() -> None:
    """Verify IV inversion works for extreme vol (>5.0), BTC scale, and rejects arb prices."""
    # High volatility beyond default 5.0 initial bracket
    p_hi = float(black76_price_and_greeks(100.0, 100.0, 14.0 / 365.0, 6.0, True).price)
    assert abs(implied_vol_black76(p_hi, 100.0, 100.0, 14.0 / 365.0, True) - 6.0) < 1e-9

    # Large forward BTC-scale deep ITM with non-zero rate
    p_btc = float(black76_price_and_greeks(59200.0, 50000.0, 9.0 / 365.0, 0.55, True, rate=0.05).price)
    assert abs(implied_vol_black76(p_btc, 59200.0, 50000.0, 9.0 / 365.0, True, rate=0.05) - 0.55) < 1e-9

    # Arbitrage-violating price above discounted forward/strike must raise ValueError
    with pytest.raises(ValueError):
        implied_vol_black76(105.0, 100.0, 100.0, 14.0 / 365.0, True, rate=0.0)
    with pytest.raises(ValueError):
        implied_vol_black76(1.0, 100.0, 100.0, 0.0, True, rate=0.0)


@pytest.mark.parametrize(
    ("forward", "strike", "ttm", "sigma", "rate"),
    [
        (100.0, 55.0, 30.0 / 365.0, 0.50, 0.05),
        (100.0, 165.0, 30.0 / 365.0, 0.50, -0.02),
        (59200.0, 52000.0, 9.0 / 365.0, 0.62, 0.0),
        (100.0, 100.0, 1e-4, 0.50, 0.05),
    ],
)
def test_extreme_strikes_and_maturities_greeks(
    forward: float,
    strike: float,
    ttm: float,
    sigma: float,
    rate: float,
) -> None:
    """Verify analytical Greeks and Black-76 PDE hold at extreme strikes, maturities, and rates."""
    for is_call in (True, False):
        val = black76_price_and_greeks(forward, strike, ttm, sigma, is_call, rate=rate)
        df = 1e-5 * forward
        ds = 1e-5 * sigma
        dt = 1e-5 * ttm

        vp_f = black76_price_and_greeks(forward + df, strike, ttm, sigma, is_call, rate=rate)
        vm_f = black76_price_and_greeks(forward - df, strike, ttm, sigma, is_call, rate=rate)
        vp_s = black76_price_and_greeks(forward, strike, ttm, sigma + ds, is_call, rate=rate)
        vm_s = black76_price_and_greeks(forward, strike, ttm, sigma - ds, is_call, rate=rate)
        vp_t = black76_price_and_greeks(forward, strike, ttm + dt, sigma, is_call, rate=rate)
        vm_t = black76_price_and_greeks(forward, strike, ttm - dt, sigma, is_call, rate=rate)

        assert np.isclose(val.delta, (vp_f.price - vm_f.price) / (2 * df), rtol=1e-6, atol=1e-9)
        assert np.isclose(val.gamma, (vp_f.delta - vm_f.delta) / (2 * df), rtol=1e-6, atol=1e-9)
        assert np.isclose(val.vanna, (vp_s.delta - vm_s.delta) / (2 * ds), rtol=1e-6, atol=1e-8)
        assert np.isclose(val.volga, (vp_s.vega - vm_s.vega) / (2 * ds), rtol=1e-6, atol=1e-8)
        assert np.isclose(val.charm, -(vp_t.delta - vm_t.delta) / (2 * dt), rtol=1e-6, atol=1e-6)
        pde_lhs = val.theta + 0.5 * sigma * sigma * forward * forward * val.gamma
        assert np.isclose(pde_lhs, rate * val.price, rtol=1e-11, atol=1e-10 * forward)


def test_quote_level_vertical_cap_and_butterfly_arbitrage_detection() -> None:
    """Verify both scalar and vectorized no-arb checkers catch vertical-cap and butterfly quote arb."""
    strikes = np.array([90.0, 100.0, 110.0])
    forward = 100.0
    ttm = 30.0 / 365.0
    vols = np.array([0.55, 0.50, 0.52])
    chain = price_full_chain(forward, strikes, ttm, vols, rate=0.05)

    # Clean quotes pass both scalar and vectorized checks
    hs = np.full(6, 0.25)
    bids = np.maximum(chain.price - hs, 0.0)
    asks = chain.price + hs
    assert check_chain_no_arbitrage(strikes, forward, ttm, chain.price, bids, asks, rate=0.05).all_passed
    assert (
        count_chain_no_arbitrage_violations(
            strikes, np.array([forward]), ttm, chain.price[None, :], bids[None, :], asks[None, :], rate=0.05
        )
        == 0
    )

    # Inject a quote-level butterfly arbitrage (bid at center strike K=100 far above average of wing asks)
    bad_bids = bids.copy()
    bad_asks = asks.copy()
    bad_bids[1] = 0.5 * (bad_asks[0] + bad_asks[2]) + 0.50
    bad_asks[1] = bad_bids[1] + 0.10
    chk_bfly = check_chain_no_arbitrage(strikes, forward, ttm, chain.price, bad_bids, bad_asks, rate=0.05)
    assert not chk_bfly.quote_cross_strike_ok
    assert (
        count_chain_no_arbitrage_violations(
            strikes, np.array([forward]), ttm, chain.price[None, :], bad_bids[None, :], bad_asks[None, :], rate=0.05
        )
        == 1
    )


def test_enforce_arbitrage_free_smile_eliminates_far_wing_monotonicity_violation() -> None:
    """Verify steep quadratic curvature under extreme forward rally is repaired to zero static arb."""
    strikes = np.array([1450.0, 1500.0, 1550.0, 1600.0, 1650.0, 1700.0, 1750.0, 1800.0, 1850.0])
    forward = np.array([2043.0])
    atm_iv = np.array([0.65])
    ttm = 7.5 / 365.0
    raw_vols = smile_iv(strikes, forward, atm_iv, skew_b1=-0.90, curv_b2=4.16)
    raw_chain = price_full_chain(forward, strikes, ttm, raw_vols, rate=0.0)
    assert not check_chain_no_arbitrage(strikes, float(forward[0]), ttm, raw_chain.price[0], rate=0.0).all_passed

    clean_vols = enforce_arbitrage_free_smile(forward, strikes, ttm, raw_vols, atm_iv, rate=0.0)
    clean_chain = price_full_chain(forward, strikes, ttm, clean_vols, rate=0.0)
    assert check_chain_no_arbitrage(strikes, float(forward[0]), ttm, clean_chain.price[0], rate=0.0).all_passed
