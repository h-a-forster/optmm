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
    max_iter: int = 60,
) -> float:
    """Invert Black-76 price to implied volatility via safeguarded Newton-Raphson."""
    disc = float(np.exp(-rate * ttm))
    intrinsic = disc * max(forward - strike, 0.0) if is_call else disc * max(strike - forward, 0.0)
    if price <= intrinsic + 1e-14:
        return MIN_SIGMA

    lo, hi = MIN_SIGMA, 5.0
    sigma = 0.50
    for _ in range(max_iter):
        val = black76_price_and_greeks(forward, strike, ttm, sigma, is_call, rate=rate)
        diff = float(val.price) - price
        if abs(diff) < tol:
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

        # No cross-strike vertical arbitrage: cannot buy lower-K call cheaper than selling higher-K call
        call_vert_ok = bool(np.all(c_bid[1:] <= c_ask[:-1] + tol))
        put_vert_ok = bool(np.all(p_bid[:-1] <= p_ask[1:] + tol))
        quote_cross_ok = call_vert_ok and put_vert_ok

    return ArbitrageCheckResult(
        parity_max_err=parity_err,
        call_monotonicity_ok=call_mono,
        put_monotonicity_ok=put_mono,
        butterfly_ok=butterfly_ok,
        quote_parity_ok=quote_parity_ok,
        quote_cross_strike_ok=quote_cross_ok,
    )
