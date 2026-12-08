"""
Black-Scholes pricer for European options.

A European option can only be used (exercised) on the expiry date.
Black-Scholes gives an exact formula for its price.

Inputs used everywhere in this project:
    S      = today's stock price
    K      = strike price (the price we can buy/sell at)
    T      = time to expiry, in years (0.5 = six months)
    r      = risk-free interest rate per year (0.05 = 5%)
    sigma  = volatility per year (0.20 = 20%)
    q      = dividend yield per year (default 0)
    kind   = "call" or "put"
"""

import math

from scipy.stats import norm


def _check_inputs(S, K, T, sigma):
    """Stop early with a clear message if an input makes no sense."""
    if S <= 0:
        raise ValueError("Stock price S must be positive.")
    if K <= 0:
        raise ValueError("Strike K must be positive.")
    if T < 0:
        raise ValueError("Time to expiry T cannot be negative.")
    if sigma < 0:
        raise ValueError("Volatility sigma cannot be negative.")


def _intrinsic_value(S, K, kind):
    """What the option is worth if we use it right now."""
    if kind == "call":
        return max(S - K, 0.0)
    return max(K - S, 0.0)


def _d1_d2(S, K, T, r, sigma, q):
    """The two helper numbers in the Black-Scholes formula."""
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return d1, d2


def bs_price(S, K, T, r, sigma, kind="call", q=0.0):
    """Black-Scholes price of a European call or put."""
    _check_inputs(S, K, T, sigma)
    if kind not in ("call", "put"):
        raise ValueError('kind must be "call" or "put".')

    # Edge case 1: the option expires today, so it is worth its intrinsic value.
    if T == 0:
        return _intrinsic_value(S, K, kind)

    # Edge case 2: zero volatility, so the future price is certain.
    if sigma == 0:
        forward = S * math.exp((r - q) * T)
        payoff = max(forward - K, 0.0) if kind == "call" else max(K - forward, 0.0)
        return math.exp(-r * T) * payoff

    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    if kind == "call":
        return S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * math.exp(-q * T) * norm.cdf(-d1)


def bs_greeks(S, K, T, r, sigma, kind="call", q=0.0):
    """
    The Greeks: how much the price changes when one input changes.

        delta = change in price for a $1 move in the stock
        gamma = change in delta for a $1 move in the stock
        vega  = change in price for a 1.00 (100 point) move in volatility
        theta = change in price per year as time passes
        rho   = change in price for a 1.00 (100 point) move in interest rate
    """
    _check_inputs(S, K, T, sigma)
    if T == 0 or sigma == 0:
        raise ValueError("Greeks need T > 0 and sigma > 0.")

    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    disc_q = math.exp(-q * T)
    disc_r = math.exp(-r * T)
    pdf_d1 = norm.pdf(d1)

    gamma = disc_q * pdf_d1 / (S * sigma * math.sqrt(T))
    vega = S * disc_q * pdf_d1 * math.sqrt(T)

    if kind == "call":
        delta = disc_q * norm.cdf(d1)
        theta = (-S * disc_q * pdf_d1 * sigma / (2 * math.sqrt(T))
                 - r * K * disc_r * norm.cdf(d2)
                 + q * S * disc_q * norm.cdf(d1))
        rho = K * T * disc_r * norm.cdf(d2)
    elif kind == "put":
        delta = disc_q * (norm.cdf(d1) - 1)
        theta = (-S * disc_q * pdf_d1 * sigma / (2 * math.sqrt(T))
                 + r * K * disc_r * norm.cdf(-d2)
                 - q * S * disc_q * norm.cdf(-d1))
        rho = -K * T * disc_r * norm.cdf(-d2)
    else:
        raise ValueError('kind must be "call" or "put".')

    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}
