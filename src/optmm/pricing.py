"""Vectorized Black-76 pricing, analytical Greeks, IV inversion, and static no-arbitrage checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)
MIN_T = 1e-10
MIN_SIGMA = 1e-6


def _norm_pdf(x: np.ndarray) -> np.ndarray:
    return INV_SQRT_2PI * np.exp(-0.5 * x * x)


@dataclass(frozen=True)
class ChainValuation:
    """Prices and analytical Greeks for a multi-strike Call+Put chain.

    All arrays have shape ``(..., 2 * n_strikes)`` ordered as
    ``[C(K_0), ..., C(K_{n-1}), P(K_0), ..., P(K_{n-1})]`` unless otherwise noted.
    """

    price: np.ndarray
    delta: np.ndarray
    gamma: np.ndarray
    vega: np.ndarray
    theta: np.ndarray
    vanna: np.ndarray
    volga: np.ndarray
    charm: np.ndarray


def black76_price_and_greeks(
    forward: float | np.ndarray,
    strike: float | np.ndarray,
    ttm: float | np.ndarray,
    sigma: float | np.ndarray,
    is_call: bool | np.ndarray,
    rate: float = 0.0,
) -> ChainValuation:
    """Compute vectorized Black-76 option prices and analytical first/second-order Greeks.

    Parameters
    ----------
    forward : float or ndarray
        Underlying forward price $F > 0$.
    strike : float or ndarray
        Option strike(s) $K > 0$.
    ttm : float or ndarray
        Time to expiry $T$ in years.
    sigma : float or ndarray
        Annualized implied volatility (decimal, e.g. 0.50 for 50%).
    is_call : bool or ndarray
        Boolean mask where ``True`` denotes Call and ``False`` denotes Put.
    rate : float
        Continuously compounded discount rate $r$ (discount factor $D = e^{-rT}$).

    Returns
    -------
    ChainValuation
        Broadcasted arrays of price, delta, gamma, vega (per 1.00 vol),
        theta (per year, dV/dt = -dV/dT), vanna (d2V/dF dsigma),
        volga (d2V/dsigma^2), and charm (dDelta/dt).
    """
    f = np.asarray(forward, dtype=np.float64)
    k = np.asarray(strike, dtype=np.float64)
    t = np.maximum(np.asarray(ttm, dtype=np.float64), MIN_T)
    vol = np.maximum(np.asarray(sigma, dtype=np.float64), MIN_SIGMA)
    call_mask = np.asarray(is_call, dtype=bool)

    sqrt_t = np.sqrt(t)
    vol_sqrt_t = vol * sqrt_t
    disc = np.exp(-rate * t)

    d1 = (np.log(f / k) + 0.5 * vol * vol * t) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    nd1 = ndtr(d1)
    nd2 = ndtr(d2)
    n_md1 = ndtr(-d1)
    n_md2 = ndtr(-d2)
    pdf_d1 = _norm_pdf(d1)

    # Compute OTM option directly and derive ITM option via exact put-call parity to avoid
    # catastrophic cancellation on deep-ITM strikes and guarantee machine-zero parity error.
    raw_call = disc * (f * nd1 - k * nd2)
    raw_put = disc * (k * n_md2 - f * n_md1)
    parity_diff = disc * (f - k)
    otm_call = k >= f
    call_price = np.where(otm_call, raw_call, raw_put + parity_diff)
    put_price = np.where(otm_call, raw_call - parity_diff, raw_put)
    price = np.where(call_mask, call_price, put_price)

    call_delta = np.where(otm_call, disc * nd1, disc * (1.0 - n_md1))
    put_delta = call_delta - disc
    delta = np.where(call_mask, call_delta, put_delta)

    gamma = disc * pdf_d1 / (f * vol_sqrt_t)
    vega = disc * f * pdf_d1 * sqrt_t
    theta = -disc * f * pdf_d1 * vol / (2.0 * sqrt_t) + rate * price
    vanna = -disc * pdf_d1 * (d2 / vol)
    volga = vega * (d1 * d2 / vol)
    charm = rate * delta + disc * pdf_d1 * (d2 / (2.0 * t))

    return ChainValuation(
        price=price,
        delta=delta,
        gamma=gamma,
        vega=vega,
        theta=theta,
        vanna=vanna,
        volga=volga,
        charm=charm,
    )


def price_full_chain(
    forward: float | np.ndarray,
    strikes: np.ndarray,
    ttm: float | np.ndarray,
    strike_vols: np.ndarray,
    rate: float = 0.0,
) -> ChainValuation:
    """Price Calls and Puts across all strikes using shared strike vols (exact put-call parity).

    If ``forward`` is scalar and ``strikes`` has shape ``(K,)``, returns arrays of shape ``(2K,)``
    ordered ``[C_0..C_{K-1}, P_0..P_{K-1}]``.
    If ``forward`` has shape ``(N,)`` and ``strike_vols`` has shape ``(N, K)``, returns arrays of
    shape ``(N, 2K)``.
    """
    k_arr = np.asarray(strikes, dtype=np.float64)
    n_k = k_arr.shape[-1]
    k_both = np.concatenate([k_arr, k_arr], axis=-1)
    vols_arr = np.asarray(strike_vols, dtype=np.float64)
    vols_both = np.concatenate([vols_arr, vols_arr], axis=-1)
    is_call = np.concatenate([np.ones(n_k, dtype=bool), np.zeros(n_k, dtype=bool)])

    f_arr = np.asarray(forward, dtype=np.float64)
    t_arr = np.asarray(ttm, dtype=np.float64)
    if f_arr.ndim > 0 and vols_both.ndim == f_arr.ndim + 1:
        f_arr = f_arr[..., np.newaxis]
    if t_arr.ndim > 0 and vols_both.ndim == t_arr.ndim + 1:
        t_arr = t_arr[..., np.newaxis]

    return black76_price_and_greeks(
        forward=f_arr,
        strike=k_both,
        ttm=t_arr,
        sigma=vols_both,
        is_call=is_call,
        rate=rate,
    )


def smile_iv(
    strikes: np.ndarray,
    forward: float | np.ndarray,
    atm_iv: float | np.ndarray,
    skew_b1: float | np.ndarray = -0.35,
    curv_b2: float | np.ndarray = 0.80,
    min_iv: float = 0.05,
    max_iv: float = 3.00,
) -> np.ndarray:
    """Evaluate quadratic log-moneyness smile sigma(K) = atm_iv + b1*x + b2*x^2, x = ln(K/F)."""
    k_arr = np.asarray(strikes, dtype=np.float64)
    f_arr = np.asarray(forward, dtype=np.float64)
    a_arr = np.asarray(atm_iv, dtype=np.float64)
    b1_arr = np.asarray(skew_b1, dtype=np.float64)
    b2_arr = np.asarray(curv_b2, dtype=np.float64)

    if f_arr.ndim > 0 and k_arr.ndim == 1:
        f_arr = f_arr[..., np.newaxis]
        a_arr = a_arr[..., np.newaxis] if a_arr.ndim > 0 else a_arr
        b1_arr = b1_arr[..., np.newaxis] if b1_arr.ndim > 0 else b1_arr
        b2_arr = b2_arr[..., np.newaxis] if b2_arr.ndim > 0 else b2_arr

    x = np.log(k_arr / f_arr)
    iv = a_arr + b1_arr * x + b2_arr * (x * x)
    return np.clip(iv, min_iv, max_iv)


def implied_vol_black76(
    price: float,
    forward: float,
    strike: float,
    ttm: float,
    is_call: bool,
    rate: float = 0.0,
    tol: float = 1e-11,
    max_iter: int = 80,
) -> float:
    """Invert Black-76 price to implied volatility via safeguarded Newton-Raphson."""
    if ttm <= 0.0:
        intrinsic_0 = max(forward - strike, 0.0) if is_call else max(strike - forward, 0.0)
        if price <= intrinsic_0 + 1e-14:
            return MIN_SIGMA
        raise ValueError(f"Non-intrinsic option price {price} at non-positive ttm={ttm}")

    disc = float(np.exp(-rate * ttm))
    intrinsic = disc * max(forward - strike, 0.0) if is_call else disc * max(strike - forward, 0.0)
    upper_bound = disc * forward if is_call else disc * strike
    if price < intrinsic - 1e-12 or price >= upper_bound:
        raise ValueError(
            f"Option price {price} outside Black-76 no-arbitrage bounds [{intrinsic}, {upper_bound})"
        )
    if price <= intrinsic + 1e-14:
        return MIN_SIGMA

    # Dynamically expand upper volatility bracket for extreme high-vol quotes
    lo, hi = MIN_SIGMA, 5.0
    while hi < 25.0:
        hi_price = float(black76_price_and_greeks(forward, strike, ttm, hi, is_call, rate=rate).price)
        if hi_price >= price:
            break
        lo = hi
        hi *= 2.0

    price_tol = max(tol, tol * abs(price))
    sigma = min(max(0.50, 0.5 * (lo + hi)), hi)
    for _ in range(max_iter):
        val = black76_price_and_greeks(forward, strike, ttm, sigma, is_call, rate=rate)
        diff = float(val.price) - price
        if abs(diff) <= price_tol:
            return sigma
        if diff > 0.0:
            hi = sigma
        else:
            lo = sigma
        vega = float(val.vega)
        if vega > 1e-12:
            cand = sigma - diff / vega
            if lo < cand < hi:
                sigma = cand
                continue
        sigma = 0.5 * (lo + hi)
        if hi - lo < tol:
            return sigma
    return sigma


@dataclass(frozen=True)
class ArbitrageCheckResult:
    """Summary of static put-call parity, monotonicity, and butterfly checks."""

    parity_max_err: float
    call_monotonicity_ok: bool
    put_monotonicity_ok: bool
    butterfly_ok: bool
    quote_parity_ok: bool
    quote_cross_strike_ok: bool

    @property
    def all_passed(self) -> bool:
        return (
            self.parity_max_err < 1e-10
            and self.call_monotonicity_ok
            and self.put_monotonicity_ok
            and self.butterfly_ok
            and self.quote_parity_ok
            and self.quote_cross_strike_ok
        )


def check_chain_no_arbitrage(
    strikes: np.ndarray,
    forward: float,
    ttm: float,
    mid_prices: np.ndarray,
    bid_prices: np.ndarray | None = None,
    ask_prices: np.ndarray | None = None,
    rate: float = 0.0,
    tol: float = 1e-10,
) -> ArbitrageCheckResult:
    """Verify put-call parity, vertical monotonicity, butterfly convexity, and quote no-arb."""
    k = np.asarray(strikes, dtype=np.float64)
    n_k = len(k)
    c_mid = np.asarray(mid_prices[:n_k], dtype=np.float64)
    p_mid = np.asarray(mid_prices[n_k:], dtype=np.float64)
    disc = float(np.exp(-rate * ttm))
    synth_fwd = disc * (forward - k)

    parity_err = float(np.max(np.abs((c_mid - p_mid) - synth_fwd)))
    call_mono = bool(np.all(np.diff(c_mid) <= tol))
    put_mono = bool(np.all(np.diff(p_mid) >= -tol))

    # Non-negative call butterfly spread (convexity in strike): slope of C(K) must be non-decreasing
    if n_k >= 3:
        slopes = np.diff(c_mid) / np.diff(k)
        butterfly_ok = bool(np.all(np.diff(slopes) >= -tol))
    else:
        butterfly_ok = True

    quote_parity_ok = True
    quote_cross_ok = True
    if bid_prices is not None and ask_prices is not None:
        c_bid = np.asarray(bid_prices[:n_k], dtype=np.float64)
        p_bid = np.asarray(bid_prices[n_k:], dtype=np.float64)
        c_ask = np.asarray(ask_prices[:n_k], dtype=np.float64)
        p_ask = np.asarray(ask_prices[n_k:], dtype=np.float64)

        # No crossed quotes & no conversion/reversal arbitrage against synthetic forward:
        # Selling Call at bid & buying Put at ask cannot exceed synth_fwd;
        # Buying Call at ask & selling Put at bid cannot be below synth_fwd.
        not_crossed = bool(np.all(bid_prices <= ask_prices + tol))
        conv_rev_ok = bool(
            np.all(c_bid - p_ask <= synth_fwd + tol)
            and np.all(c_ask - p_bid >= synth_fwd - tol)
        )
        quote_parity_ok = not_crossed and conv_rev_ok

        # No cross-strike vertical arbitrage (both lower monotonicity and upper discounted spread cap)
        dk = np.diff(k)
        call_vert_ok = bool(
            np.all(c_bid[1:] <= c_ask[:-1] + tol)
            and np.all(c_bid[:-1] - c_ask[1:] <= disc * dk + tol)
        )
        put_vert_ok = bool(
            np.all(p_bid[:-1] <= p_ask[1:] + tol)
            and np.all(p_bid[1:] - p_ask[:-1] <= disc * dk + tol)
        )
        # No quote-level butterfly arbitrage (buying a nonnegative call/put butterfly cannot cost < 0)
        if n_k >= 3:
            w1 = (k[2:] - k[1:-1]) / (k[2:] - k[:-2])
            w3 = (k[1:-1] - k[:-2]) / (k[2:] - k[:-2])
            call_bfly_q_ok = bool(np.all(w1 * c_ask[:-2] - c_bid[1:-1] + w3 * c_ask[2:] >= -tol))
            put_bfly_q_ok = bool(np.all(w1 * p_ask[:-2] - p_bid[1:-1] + w3 * p_ask[2:] >= -tol))
        else:
            call_bfly_q_ok = True
            put_bfly_q_ok = True
        quote_cross_ok = call_vert_ok and put_vert_ok and call_bfly_q_ok and put_bfly_q_ok

    return ArbitrageCheckResult(
        parity_max_err=parity_err,
        call_monotonicity_ok=call_mono,
        put_monotonicity_ok=put_mono,
        butterfly_ok=butterfly_ok,
        quote_parity_ok=quote_parity_ok,
        quote_cross_strike_ok=quote_cross_ok,
    )


def count_chain_no_arbitrage_violations(
    strikes: np.ndarray,
    forwards: np.ndarray,
    ttm: float,
    mid_prices: np.ndarray,
    bid_prices: np.ndarray,
    ask_prices: np.ndarray,
    rate: float = 0.0,
    tol: float = 1e-10,
) -> int:
    """Vectorized check of static & quote-level no-arbitrage across ALL N paths simultaneously."""
    k = np.asarray(strikes, dtype=np.float64)
    n_k = len(k)
    f = np.asarray(forwards, dtype=np.float64)[:, np.newaxis]
    disc = float(np.exp(-rate * ttm))
    synth_fwd = disc * (f - k[np.newaxis, :])

    c_mid = mid_prices[:, :n_k]
    p_mid = mid_prices[:, n_k:]
    c_bid = bid_prices[:, :n_k]
    p_bid = bid_prices[:, n_k:]
    c_ask = ask_prices[:, :n_k]
    p_ask = ask_prices[:, n_k:]

    # Scale tolerance minimally for large forwards ($60k BTC float64 ULP ~ 1e-11)
    eff_tol = tol * np.maximum(1.0, np.abs(f[:, 0]) / 100.0)
    eff_tol_2d = eff_tol[:, np.newaxis]

    bad = np.any(np.abs((c_mid - p_mid) - synth_fwd) > eff_tol_2d, axis=1)
    bad |= np.any(np.diff(c_mid, axis=1) > eff_tol_2d, axis=1)
    bad |= np.any(np.diff(p_mid, axis=1) < -eff_tol_2d, axis=1)

    dk = np.diff(k)[np.newaxis, :]
    if n_k >= 3:
        slopes = np.diff(c_mid, axis=1) / dk
        bad |= np.any(np.diff(slopes, axis=1) < -eff_tol_2d, axis=1)

    bad |= np.any(bid_prices > ask_prices + eff_tol_2d, axis=1)
    bad |= np.any(c_bid - p_ask > synth_fwd + eff_tol_2d, axis=1)
    bad |= np.any(c_ask - p_bid < synth_fwd - eff_tol_2d, axis=1)
    bad |= np.any(c_bid[:, 1:] > c_ask[:, :-1] + eff_tol_2d, axis=1)
    bad |= np.any(p_bid[:, :-1] > p_ask[:, 1:] + eff_tol_2d, axis=1)
    bad |= np.any(c_bid[:, :-1] - c_ask[:, 1:] > disc * dk + eff_tol_2d, axis=1)
    bad |= np.any(p_bid[:, 1:] - p_ask[:, :-1] > disc * dk + eff_tol_2d, axis=1)

    if n_k >= 3:
        w1 = ((k[2:] - k[1:-1]) / (k[2:] - k[:-2]))[np.newaxis, :]
        w3 = ((k[1:-1] - k[:-2]) / (k[2:] - k[:-2]))[np.newaxis, :]
        bad |= np.any(w1 * c_ask[:, :-2] - c_bid[:, 1:-1] + w3 * c_ask[:, 2:] < -eff_tol_2d, axis=1)
        bad |= np.any(w1 * p_ask[:, :-2] - p_bid[:, 1:-1] + w3 * p_ask[:, 2:] < -eff_tol_2d, axis=1)

    return int(np.sum(bad))


def enforce_arbitrage_free_smile(
    forward: np.ndarray,
    strikes: np.ndarray,
    ttm: float,
    strike_vols: np.ndarray,
    atm_iv: np.ndarray,
    rate: float = 0.0,
) -> np.ndarray:
    """Guarantee static no-arbitrage (call/put monotonicity & butterfly) on simulated smile vols.

    Under extreme forward moves, quadratic log-moneyness wings can violate Lee's moment bound
    and produce non-monotone put/call prices. Any offending path smoothly damps its smile wings
    toward its flat ATM implied vol until all static arbitrage checks pass.
    """
    vols = np.asarray(strike_vols, dtype=np.float64).copy()
    n_k = len(strikes)
    if n_k < 2:
        return vols

    f = np.asarray(forward, dtype=np.float64)
    atm = np.asarray(atm_iv, dtype=np.float64)[:, np.newaxis]
    dk = np.diff(strikes)[np.newaxis, :]
    tol = (1e-10 * np.maximum(1.0, np.abs(f) / 100.0))[:, np.newaxis]

    def _bad_mask(v: np.ndarray) -> np.ndarray:
        ch = price_full_chain(f, strikes, ttm, v, rate=rate)
        c_mid = ch.price[:, :n_k]
        p_mid = ch.price[:, n_k:]
        bad = np.any(np.diff(c_mid, axis=1) > tol, axis=1) | np.any(np.diff(p_mid, axis=1) < -tol, axis=1)
        if n_k >= 3:
            slopes = np.diff(c_mid, axis=1) / dk
            bad |= np.any(np.diff(slopes, axis=1) < -tol, axis=1)
        return bad

    bad = _bad_mask(vols)
    if not np.any(bad):
        return vols

    orig_vols = vols.copy()
    for damp in (0.75, 0.50, 0.25, 0.10, 0.0):
        vols[bad] = atm[bad] + damp * (orig_vols[bad] - atm[bad])
        bad = _bad_mask(vols)
        if not np.any(bad):
            break
    return vols


def compute_quoted_smile_slope(
    strikes: np.ndarray,
    strike_vols: np.ndarray,
) -> np.ndarray:
    """Compute d(sigma)/d(ln K) strictly causally from a quoted strike-vol curve.

    Uses 3-point non-uniform Lagrange differentiation in ln(K), which is exact to machine
    precision for any quadratic log-moneyness smile across both interior and wing strikes.

    Parameters
    ----------
    strikes : ndarray, shape (K,)
        Sorted positive option strikes.
    strike_vols : ndarray, shape (..., K)
        Desk's current quoted implied volatility curve per strike.

    Returns
    -------
    ndarray, shape (..., K)
        Local smile slope d(sigma)/d(ln K) at every strike.
    """
    k_arr = np.asarray(strikes, dtype=np.float64)
    vols = np.asarray(strike_vols, dtype=np.float64)
    n_k = k_arr.shape[0]
    if n_k <= 1:
        return np.zeros_like(vols, dtype=np.float64)

    x = np.log(k_arr)
    if n_k == 2:
        slope = (vols[..., 1:2] - vols[..., 0:1]) / (x[1] - x[0])
        return np.repeat(slope, 2, axis=-1)

    out = np.empty_like(vols, dtype=np.float64)

    # Interior strikes j = 1 .. K-2
    h_l = x[1:-1] - x[:-2]
    h_r = x[2:] - x[1:-1]
    c_m = -h_r / (h_l * (h_l + h_r))
    c_0 = (h_r - h_l) / (h_l * h_r)
    c_p = h_l / (h_r * (h_l + h_r))
    out[..., 1:-1] = c_m * vols[..., :-2] + c_0 * vols[..., 1:-1] + c_p * vols[..., 2:]

    # Left boundary j = 0
    h1 = x[1] - x[0]
    h2 = x[2] - x[1]
    out[..., 0] = (
        (-(2.0 * h1 + h2) / (h1 * (h1 + h2))) * vols[..., 0]
        + ((h1 + h2) / (h1 * h2)) * vols[..., 1]
        - (h1 / (h2 * (h1 + h2))) * vols[..., 2]
    )

    # Right boundary j = K-1
    h1_r = x[-2] - x[-3]
    h2_r = x[-1] - x[-2]
    out[..., -1] = (
        (h2_r / (h1_r * (h1_r + h2_r))) * vols[..., -3]
        - ((h1_r + h2_r) / (h1_r * h2_r)) * vols[..., -2]
        + ((h1_r + 2.0 * h2_r) / (h2_r * (h1_r + h2_r))) * vols[..., -1]
    )
    return out


def enforce_calendar_no_arbitrage(
    forward: np.ndarray,
    strikes: np.ndarray,
    ttm_front: float,
    ttm_back: float,
    vols_front: np.ndarray,
    vols_back: np.ndarray,
    atm_iv_front: np.ndarray,
    atm_iv_back: np.ndarray,
    rate: float = 0.0,
    min_var_gap: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """Enforce BOTH single-slice no-arb (front & back) AND calendar total-variance monotonicity.

    Guarantees on 100% of paths:
    1. Front and back slices individually satisfy put-call parity, vertical monotonicity,
       and butterfly convexity.
    2. Total implied variance is non-decreasing in maturity at every strike:
       ``w(K, T_back) = sigma_back(K)^2 * T_back >= sigma_front(K)^2 * T_front = w(K, T_front)``.
    """
    if ttm_back <= ttm_front:
        raise ValueError(f"Expected ttm_back ({ttm_back}) > ttm_front ({ttm_front})")

    vf = enforce_arbitrage_free_smile(forward, strikes, ttm_front, vols_front, atm_iv_front, rate=rate)
    vb = enforce_arbitrage_free_smile(forward, strikes, ttm_back, vols_back, atm_iv_back, rate=rate)

    w_front = (vf * vf) * ttm_front
    min_vb = np.sqrt(np.maximum(w_front + min_var_gap, 1e-12) / ttm_back)
    if not np.any(vb < min_vb):
        return vf, vb

    # First try minimal point-wise lift of back vols where total variance would invert
    vb_lifted = np.maximum(vb, min_vb)
    f = np.asarray(forward, dtype=np.float64)
    n_k = len(strikes)
    if n_k < 2:
        return vf, vb_lifted

    dk = np.diff(strikes)[np.newaxis, :]
    tol = (1e-10 * np.maximum(1.0, np.abs(f) / 100.0))[:, np.newaxis]

    def _slice_bad(v: np.ndarray) -> np.ndarray:
        ch = price_full_chain(f, strikes, ttm_back, v, rate=rate)
        c_mid = ch.price[:, :n_k]
        p_mid = ch.price[:, n_k:]
        bad = np.any(np.diff(c_mid, axis=1) > tol, axis=1) | np.any(np.diff(p_mid, axis=1) < -tol, axis=1)
        if n_k >= 3:
            slopes = np.diff(c_mid, axis=1) / dk
            bad |= np.any(np.diff(slopes, axis=1) < -tol, axis=1)
        return bad

    bad = _slice_bad(vb_lifted)
    if not np.any(bad):
        return vf, vb_lifted

    # For any path where point-wise lift created a butterfly kink, try a clean parallel lift first
    parallel_lift = np.max(np.maximum(min_vb - vb, 0.0), axis=1, keepdims=True)
    vb_lifted[bad] = vb[bad] + parallel_lift[bad]
    bad = _slice_bad(vb_lifted)
    if not np.any(bad):
        return vf, vb_lifted

    # Ultimate fallback: damp back smile wings toward a flat vol >= max_K min_vb(K),
    # which is guaranteed to satisfy both single-slice convexity and w_back >= w_front everywhere.
    flat_floor = np.maximum(np.asarray(atm_iv_back, dtype=np.float64)[:, np.newaxis], np.max(min_vb, axis=1, keepdims=True))
    orig_bad = vb_lifted.copy()
    for damp in (0.50, 0.25, 0.10, 0.0):
        cand = np.maximum(flat_floor + damp * (orig_bad - flat_floor), min_vb)
        vb_lifted[bad] = cand[bad]
        bad = _slice_bad(vb_lifted)
        if not np.any(bad):
            break
    return vf, vb_lifted


def count_calendar_no_arbitrage_violations(
    strikes: np.ndarray,
    forwards: np.ndarray,
    ttm_front: float,
    ttm_back: float,
    vols_front: np.ndarray,
    vols_back: np.ndarray,
    mid_front: np.ndarray,
    mid_back: np.ndarray,
    bid_front: np.ndarray | None = None,
    ask_front: np.ndarray | None = None,
    bid_back: np.ndarray | None = None,
    ask_back: np.ndarray | None = None,
    rate: float = 0.0,
    tol: float = 1e-10,
) -> int:
    """Vectorized verification of calendar total-variance and mid/quote no-arbitrage across ALL paths.

    Assumes both expiries share the same underlying forward $F(T_1) = F(T_2) = F$ (futures-option
    / zero-basis convention), so fixed strike $K$ coincides with fixed log-moneyness $k = \\ln(K/F)$.

    Checks on every path and every strike K:
    1. Total implied variance monotonicity: ``w(K, T_back) >= w(K, T_front) - tol``.
    2. Forward-value mid monotonicity: ``exp(r*T_back) * V_mid(K, T_back) >= exp(r*T_front) * V_mid(K, T_front) - tol``.
    3. Forward-value quote calendar no-arb (when bid/ask provided):
       ``exp(r*T_front) * V_bid(K, T_front) <= exp(r*T_back) * V_ask(K, T_back) + tol``,
       plus non-crossed quote checks for each provided slice.
    """
    if ttm_back <= ttm_front:
        raise ValueError(f"Expected ttm_back ({ttm_back}) > ttm_front ({ttm_front})")

    _ = strikes  # kept for signature symmetry with count_chain_no_arbitrage_violations
    f = np.asarray(forwards, dtype=np.float64)
    eff_tol = (tol * np.maximum(1.0, np.abs(f) / 100.0))[:, np.newaxis]

    w_front = (vols_front * vols_front) * ttm_front
    w_back = (vols_back * vols_back) * ttm_back
    bad = np.any(w_back < w_front - tol, axis=1)

    inv_disc_f = float(np.exp(rate * ttm_front))
    inv_disc_b = float(np.exp(rate * ttm_back))
    bad |= np.any(inv_disc_b * mid_back < inv_disc_f * mid_front - eff_tol, axis=1)

    if bid_front is not None and ask_back is not None:
        bad |= np.any(inv_disc_f * bid_front > inv_disc_b * ask_back + eff_tol, axis=1)
    if bid_front is not None and ask_front is not None:
        bad |= np.any(bid_front > ask_front + eff_tol, axis=1)
    if bid_back is not None and ask_back is not None:
        bad |= np.any(bid_back > ask_back + eff_tol, axis=1)

    return int(np.sum(bad))
