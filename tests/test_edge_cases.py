"""
Edge cases: unusual inputs where code often breaks.
Every pricer must handle them the same way.
"""

import math

import pytest

from optionlab import binomial_price, bs_price, mc_price


def all_prices(S, K, T, r, sigma, kind):
    """Price with all three methods."""
    return [
        bs_price(S, K, T, r, sigma, kind),
        binomial_price(S, K, T, r, sigma, kind, steps=200),
        mc_price(S, K, T, r, sigma, kind, paths=20_000)[0],
    ]


# At expiry (T = 0) the option is worth exactly its intrinsic value.
@pytest.mark.parametrize("S,kind,expected", [
    (120, "call", 20), (80, "call", 0), (80, "put", 20), (120, "put", 0),
])
def test_expiry_equals_intrinsic_value(S, kind, expected):
    for p in all_prices(S, 100, 0.0, 0.05, 0.2, kind):
        assert p == pytest.approx(expected, abs=1e-9)


# Zero volatility: the future price is certain, so the option price is known exactly.
@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("K", [90, 110])
def test_zero_volatility(kind, K):
    S, T, r = 100, 1.0, 0.05
    forward = S * math.exp(r * T)
    payoff = max(forward - K, 0) if kind == "call" else max(K - forward, 0)
    expected = math.exp(-r * T) * payoff
    for p in all_prices(S, K, T, r, 0.0, kind):
        assert p == pytest.approx(expected, abs=1e-6)


# Deep in the money call: worth about S - K*e^(-rT).
def test_deep_in_the_money_call():
    S, K, T, r = 200, 50, 1.0, 0.05
    assert bs_price(S, K, T, r, 0.2, "call") == pytest.approx(S - K * math.exp(-r * T), abs=1e-6)


# Deep out of the money call: worth almost nothing, but never negative.
def test_deep_out_of_the_money_call():
    price = bs_price(50, 200, 0.25, 0.05, 0.2, "call")
    assert 0 <= price < 1e-10


# Bad inputs must be rejected with a clear error, not a wrong number.
@pytest.mark.parametrize("bad", [
    {"S": -1}, {"K": 0}, {"T": -0.5}, {"sigma": -0.2},
])
@pytest.mark.parametrize("pricer", ["bs", "tree", "mc"])
def test_rejects_bad_inputs(bad, pricer):
    inputs = {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.2, **bad}
    funcs = {"bs": bs_price, "tree": binomial_price, "mc": mc_price}
    with pytest.raises(ValueError):
        funcs[pricer](**inputs)


def test_rejects_unknown_option_type():
    with pytest.raises(ValueError):
        bs_price(100, 100, 1.0, 0.05, 0.2, kind="straddle")
