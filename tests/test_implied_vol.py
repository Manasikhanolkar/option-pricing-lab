"""Tests for the implied volatility solver."""

import pytest

from optionlab import bs_price, implied_vol


# Round trip: price an option with a known volatility, then solve it back.
@pytest.mark.parametrize("sigma", [0.05, 0.2, 0.5, 1.2])
@pytest.mark.parametrize("K", [80, 100, 120])
@pytest.mark.parametrize("kind", ["call", "put"])
def test_round_trip(sigma, K, kind):
    S, T, r = 100, 1.0, 0.03
    price = bs_price(S, K, T, r, sigma, kind)
    assert implied_vol(price, S, K, T, r, kind) == pytest.approx(sigma, abs=1e-6)


# A price that breaks no-arbitrage limits has no implied volatility.
def test_rejects_impossible_price():
    with pytest.raises(ValueError):
        implied_vol(150.0, 100, 100, 1.0, 0.03, "call")   # call above stock price
    with pytest.raises(ValueError):
        implied_vol(0.0, 100, 100, 1.0, 0.03, "call")     # zero price, at the money
