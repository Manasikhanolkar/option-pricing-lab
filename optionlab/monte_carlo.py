"""
Monte Carlo pricer for European options.

Idea: simulate many random possible stock prices at expiry, work out
the option payoff for each one, take the average, and discount it back
to today.

Monte Carlo is never exact. It also returns a "standard error", which
tells us how far the answer may be from the true price. More paths
give a smaller error.

We use "antithetic" paths: for every random draw z we also use -z.
This cancels some of the noise and makes the answer more accurate.
"""

import numpy as np


def mc_price(S, K, T, r, sigma, kind="call", paths=200_000, seed=42, q=0.0):
    """Return (price, standard_error) for a European option."""
    if S <= 0 or K <= 0:
        raise ValueError("S and K must be positive.")
    if T < 0 or sigma < 0:
        raise ValueError("T and sigma cannot be negative.")
    if kind not in ("call", "put"):
        raise ValueError('kind must be "call" or "put".')
    if paths < 2:
        raise ValueError("Need at least 2 paths.")

    rng = np.random.default_rng(seed)       # fixed seed = same answer every run
    half = paths // 2
    z = rng.standard_normal(half)
    z = np.concatenate([z, -z])             # antithetic pairs

    # Stock price at expiry under geometric Brownian motion.
    ST = S * np.exp((r - q - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * z)

    if kind == "call":
        payoffs = np.maximum(ST - K, 0.0)
    else:
        payoffs = np.maximum(K - ST, 0.0)

    discounted = np.exp(-r * T) * payoffs
    # Average each antithetic pair first, so the error estimate is honest.
    pair_means = 0.5 * (discounted[:half] + discounted[half:])
    price = pair_means.mean()
    std_error = pair_means.std(ddof=1) / np.sqrt(half)
    return float(price), float(std_error)
