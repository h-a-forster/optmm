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
        assert np.isclose(val.vega, (vp_s.price - vm_s.price) / (2 * ds), rtol=1e-6, atol=1e-8)
        assert np.isclose(val.theta, -(vp_t.price - vm_t.price) / (2 * dt), rtol=1e-6, atol=1e-6 * forward)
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


def test_deep_otm_put_delta_no_cancellation_and_broadcasting() -> None:
    """Deep OTM put delta avoids 1 - ndtr(-d1) cancellation, and price_full_chain broadcasts 1D F + 1D vols."""
    from scipy.special import ndtr

    f, k, ttm, sigma, rate = 100.0, 30.0, 30.0 / 365.0, 0.50, 0.05
    put = black76_price_and_greeks(f, k, ttm, sigma, False, rate=rate)
    call = black76_price_and_greeks(f, k, ttm, sigma, True, rate=rate)
    disc = float(np.exp(-rate * ttm))
    d1 = (np.log(f / k) + 0.5 * sigma * sigma * ttm) / (sigma * np.sqrt(ttm))
    expected_put_delta = -disc * float(ndtr(-d1))
    assert expected_put_delta < 0.0
    assert np.isclose(float(put.delta), expected_put_delta, rtol=1e-12, atol=0.0)
    assert np.isclose(float(call.delta - put.delta), disc, rtol=1e-14, atol=1e-14)

    # 1D forwards (N,) with shared 1D strike_vols (K,) -> (N, 2K)
    ch = price_full_chain(np.array([95.0, 100.0, 105.0]), np.array([90.0, 100.0, 110.0]), 0.1, np.array([0.5, 0.5, 0.5]))
    assert ch.price.shape == (3, 6)


def test_black76_exact_expiry_zero_vol_and_domain_guards() -> None:
    """T=0 and sigma=0 return exact intrinsic settlement with zero phantom time value; invalid inputs raise."""
    atm_exp = black76_price_and_greeks(60000.0, 60000.0, 0.0, 0.80, True, rate=0.05)
    assert float(atm_exp.price) == 0.0
    assert float(atm_exp.delta) == 0.5
    assert float(atm_exp.gamma) == 0.0
    assert float(atm_exp.theta) == 0.0

    itm_zv = black76_price_and_greeks(105.0, 100.0, 0.25, 0.0, True, rate=0.04)
    disc = float(np.exp(-0.04 * 0.25))
    assert np.isclose(float(itm_zv.price), disc * 5.0, rtol=1e-14)
    assert np.isclose(float(itm_zv.delta), disc, rtol=1e-14)
    assert np.isclose(float(itm_zv.theta), 0.04 * float(itm_zv.price), rtol=1e-14)
    assert float(itm_zv.gamma) == 0.0

    # Ultra-short positive T=1e-12 is not clamped to MIN_T=1e-10
    p_tiny = float(black76_price_and_greeks(100.0, 100.0, 1e-12, 0.50, True).price)
    iv_tiny = implied_vol_black76(p_tiny, 100.0, 100.0, 1e-12, True)
    assert np.isclose(iv_tiny, 0.50, rtol=1e-8)

    for bad_kwargs in (
        {"forward": -100.0, "strike": 100.0, "ttm": 0.1, "sigma": 0.5},
        {"forward": 100.0, "strike": 0.0, "ttm": 0.1, "sigma": 0.5},
        {"forward": 100.0, "strike": 100.0, "ttm": -0.1, "sigma": 0.5},
        {"forward": 100.0, "strike": 100.0, "ttm": 0.1, "sigma": -0.2},
        {"forward": float("nan"), "strike": 100.0, "ttm": 0.1, "sigma": 0.5},
    ):
        with pytest.raises(ValueError):
            black76_price_and_greeks(is_call=True, **bad_kwargs)


def test_implied_vol_deep_otm_and_invalid_edge_cases() -> None:
    """IV inversion stays accurate down to deep OTM 1e-17 prices and rejects NaN/invalid/unconverged inputs."""
    for strike in (160.0, 170.0, 180.0):
        p = float(black76_price_and_greeks(100.0, strike, 7.0 / 365.0, 0.50, True).price)
        iv = implied_vol_black76(p, 100.0, strike, 7.0 / 365.0, True)
        assert abs(iv - 0.50) < 1e-8

    with pytest.raises(ValueError):
        implied_vol_black76(float("nan"), 100.0, 100.0, 0.1, True)
    with pytest.raises(ValueError):
        implied_vol_black76(5.0, 100.0, 100.0, float("nan"), True)
    with pytest.raises(ValueError):
        implied_vol_black76(-10.0, 100.0, 100.0, 0.0, True)
    with pytest.raises(ValueError):
        implied_vol_black76(5.0, 100.0, 80.0, 0.0, True)
    # Ultra-high-vol quote (sigma ~ 1041) solves accurately instead of silently capping at 40
    iv_extreme = implied_vol_black76(100.0 - 1e-6, 100.0, 100.0, 1e-4, True)
    p_re = float(black76_price_and_greeks(100.0, 100.0, 1e-4, iv_extreme, True).price)
    assert abs(p_re - (100.0 - 1e-6)) < 1e-7
    # Unreachable price requiring sigma > 1e4 raises ValueError instead of silently capping
    with pytest.raises(ValueError):
        implied_vol_black76(99.999, 100.0, 100.0, 1e-10, True)


def test_no_arb_validators_catch_nan_bounds_nonadjacent_synthetic_and_btc_butterfly() -> None:
    """No-arb validators reject NaN, price-bound violations, non-adjacent & synthetic butterflies, and bad strikes."""
    from optmm.pricing import compute_quoted_smile_slope

    strikes = np.array([90.0, 100.0, 110.0, 120.0])
    f = 100.0
    ttm = 30.0 / 365.0
    rate = 0.05
    ch = price_full_chain(f, strikes, ttm, np.array([0.55, 0.50, 0.50, 0.52]), rate=rate)
    hs = np.full(8, 0.25)
    bids = np.maximum(ch.price - hs, 0.0)
    asks = ch.price + hs

    # 1. NaN must fail both scalar and vectorized checkers
    nan_bids = bids.copy()
    nan_bids[0] = np.nan
    assert not check_chain_no_arbitrage(strikes, f, ttm, ch.price, nan_bids, asks, rate=rate).all_passed
    assert count_chain_no_arbitrage_violations(strikes, np.array([f]), ttm, ch.price[None, :], nan_bids[None, :], asks[None, :], rate=rate) == 1

    # 2. Negative bid / ask below intrinsic / bid above upper bound
    neg_bid = bids.copy()
    neg_bid[2] = -1.0
    assert not check_chain_no_arbitrage(strikes, f, ttm, ch.price, neg_bid, asks, rate=rate).all_passed
    assert count_chain_no_arbitrage_violations(strikes, np.array([f]), ttm, ch.price[None, :], neg_bid[None, :], asks[None, :], rate=rate) == 1

    hi_bid = bids.copy()
    hi_ask = asks.copy()
    hi_bid[0] = f + 10.0
    hi_ask[0] = f + 12.0
    assert not check_chain_no_arbitrage(strikes, f, ttm, ch.price, hi_bid, hi_ask, rate=rate).all_passed
    assert count_chain_no_arbitrage_violations(strikes, np.array([f]), ttm, ch.price[None, :], hi_bid[None, :], hi_ask[None, :], rate=rate) == 1

    # 3. Non-adjacent vertical arbitrage (c_bid[2] > c_ask[0] with wide spread at K=100)
    nv_bid = bids.copy()
    nv_ask = asks.copy()
    nv_ask[1] += 20.0
    nv_bid[1] = 0.0
    nv_bid[2] = nv_ask[0] + 0.50
    nv_ask[2] = nv_bid[2] + 0.50
    assert not check_chain_no_arbitrage(strikes, f, ttm, ch.price, nv_bid, nv_ask, rate=rate).all_passed
    assert count_chain_no_arbitrage_violations(strikes, np.array([f]), ttm, ch.price[None, :], nv_bid[None, :], nv_ask[None, :], rate=rate) == 1

    # 4. Mixed Call/Put synthetic butterfly arbitrage on 3 strikes
    k3 = np.array([90.0, 100.0, 110.0])
    ch3 = price_full_chain(f, k3, ttm, np.array([0.55, 0.50, 0.52]), rate=rate)
    b3 = np.maximum(ch3.price - 0.50, 0.0)
    a3 = ch3.price + 0.50
    # Make synthetic call ask at K=90 (via P_ask(90) + D*(F-90)) cheap enough to violate 0.5*C_eff_ask(90) - C_bid(100) + 0.5*C_ask(110) < 0
    disc = float(np.exp(-rate * ttm))
    b3[1] = ch3.price[1] + 0.25
    a3[1] = b3[1] + 0.25
    a3[3] = max(0.0, (2.0 * b3[1] - a3[2] - 0.50) - disc * (f - k3[0]))
    b3[3] = max(0.0, a3[3] - 0.10)
    assert not check_chain_no_arbitrage(k3, f, ttm, ch3.price, b3, a3, rate=rate).all_passed
    assert count_chain_no_arbitrage_violations(k3, np.array([f]), ttm, ch3.price[None, :], b3[None, :], a3[None, :], rate=rate) == 1

    # 5. Unsorted / duplicate strikes raise ValueError
    with pytest.raises(ValueError):
        compute_quoted_smile_slope(np.array([100.0, 100.0, 110.0]), np.array([0.5, 0.5, 0.5]))
    with pytest.raises(ValueError):
        check_chain_no_arbitrage(np.array([110.0, 90.0, 100.0]), f, ttm, ch3.price)

    # 6. ArbitrageCheckResult respects custom caller tol at large forward scale
    ch_big = price_full_chain(1e7, np.array([9e6, 1e7, 1.1e7]), ttm, np.array([0.5, 0.5, 0.5]), rate=rate)
    assert check_chain_no_arbitrage(np.array([9e6, 1e7, 1.1e7]), 1e7, ttm, ch_big.price, rate=rate, tol=1e-6).all_passed

    # 7. BTC-scale butterfly arbitrage is repaired consistently by enforce_arbitrage_free_smile
    k_btc = np.array([58000.0, 60000.0, 62000.0])
    f_btc = np.array([60000.0])
    v_bad = np.array([[0.50, 0.80, 0.50]])
    v_fix = enforce_arbitrage_free_smile(f_btc, k_btc, ttm, v_bad, np.array([0.50]), rate=0.0)
    ch_fix = price_full_chain(f_btc, k_btc, ttm, v_fix, rate=0.0)
    assert count_chain_no_arbitrage_violations(k_btc, f_btc, ttm, ch_fix.price, ch_fix.price, ch_fix.price) == 0
