"""
Binomial tree pricer (Cox-Ross-Rubinstein).

Idea: split the time to expiry into many small steps. In each step the
stock can only go UP by a factor u or DOWN by a factor d. This builds a
"tree" of possible prices. We find the option value at the end, then
walk backwards through the tree to today.

With many steps, the European price gets very close to Black-Scholes.
This lets us use one pricer to check the other.

The tree can also price American options (can be used any day),
which Black-Scholes cannot.
"""

import math


def binomial_price(S, K, T, r, sigma, kind="call", steps=500, american=False, q=0.0):
    """Price a European or American option on a binomial tree."""
    if S <= 0 or K <= 0:
        raise ValueError("S and K must be positive.")
    if T < 0 or sigma < 0:
        raise ValueError("T and sigma cannot be negative.")
    if kind not in ("call", "put"):
        raise ValueError('kind must be "call" or "put".')
    if steps < 1:
        raise ValueError("steps must be at least 1.")

    def payoff(price):
        return max(price - K, 0.0) if kind == "call" else max(K - price, 0.0)

    # Expiry today: the option is worth what we get by using it now.
    if T == 0:
        return payoff(S)

    dt = T / steps

    # Zero volatility: the stock path is certain, so no tree is needed.
    # (Bug 1 in BUGS.md: a tiny sigma made the up-probability go above 1.)
    if sigma == 0:
        best = 0.0
        # European: only expiry counts. American: any step can be the exercise day.
        exercise_steps = range(steps + 1) if american else [steps]
        for i in exercise_steps:
            t = i * dt
            value = math.exp(-r * t) * payoff(S * math.exp((r - q) * t))
            best = max(best, value)
        return best

    u = math.exp(sigma * math.sqrt(dt))   # up factor
    d = 1 / u                           # down factor
    growth = math.exp((r - q) * dt)
    p = (growth - d) / (u - d)          # "risk-neutral" chance of an up move
    if not 0 <= p <= 1:
        raise ValueError("Too few steps for these inputs: up-probability is outside 0 to 1.")
    disc = math.exp(-r * dt)

    # Option values at expiry, for every end point of the tree.
    values = [payoff(S * u ** j * d ** (steps - j)) for j in range(steps + 1)]

    # Walk backwards to today.
    for i in range(steps - 1, -1, -1):
        for j in range(i + 1):
            hold = disc * (p * values[j + 1] + (1 - p) * values[j])
            if american:
                stock = S * u ** j * d ** (i - j)
                values[j] = max(hold, payoff(stock))   # use early if that is worth more
            else:
                values[j] = hold
    return values[0]
