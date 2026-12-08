"""
Implied volatility solver.

Black-Scholes turns volatility into a price. Implied volatility goes the
other way: given a market price, find the volatility that gives that price.

We use Brent's method, a safe root-finder: it searches between a low and a
high volatility until the model price matches the market price.
"""

import math

from scipy.optimize import brentq

from .black_scholes import bs_price


def implied_vol(price, S, K, T, r, kind="call", q=0.0, low=1e-6, high=5.0):
    """Find the volatility that makes the Black-Scholes price equal `price`."""
    if T <= 0:
        raise ValueError("Implied volatility needs T > 0.")

    # A price outside these limits is impossible for any volatility.
    if kind == "call":
        lower_bound = max(S * math.exp(-q * T) - K * math.exp(-r * T), 0.0)
        upper_bound = S * math.exp(-q * T)
    else:
        lower_bound = max(K * math.exp(-r * T) - S * math.exp(-q * T), 0.0)
        upper_bound = K * math.exp(-r * T)
    if not lower_bound < price < upper_bound:
        raise ValueError(
            f"Price {price:.4f} is outside the no-arbitrage range "
            f"({lower_bound:.4f}, {upper_bound:.4f}); no volatility fits."
        )

    def gap(sigma):
        return bs_price(S, K, T, r, sigma, kind, q) - price

    return brentq(gap, low, high, xtol=1e-10)
