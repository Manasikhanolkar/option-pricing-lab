"""Tests for the Black-Scholes pricer and its Greeks."""

import math

import pytest

from optionlab import bs_greeks, bs_price


# 1. Known answer: match the textbook value.
def test_matches_textbook_values(base):
    assert bs_price(**base, kind="call") == pytest.approx(4.76, abs=0.01)
    assert bs_price(**base, kind="put") == pytest.approx(0.81, abs=0.01)


# 2. Put-call parity: C - P = S - K * e^(-rT). Must hold for any inputs.
@pytest.mark.parametrize("S", [50, 100, 150])
@pytest.mark.parametrize("sigma", [0.05, 0.2, 0.8])
@pytest.mark.parametrize("T", [0.1, 1.0, 5.0])
def test_put_call_parity(S, sigma, T):
    K, r = 100, 0.03
    call = bs_price(S, K, T, r, sigma, "call")
    put = bs_price(S, K, T, r, sigma, "put")
    assert call - put == pytest.approx(S - K * math.exp(-r * T), abs=1e-9)


# 3. Price bounds: a call is worth at least S - K*e^(-rT) and at most S.
@pytest.mark.parametrize("K", [50, 100, 150])
def test_call_price_bounds(K):
    S, T, r, sigma = 100, 1.0, 0.05, 0.25
    call = bs_price(S, K, T, r, sigma, "call")
    assert max(S - K * math.exp(-r * T), 0) <= call <= S


@pytest.mark.parametrize("K", [50, 100, 150])
def test_put_price_bounds(K):
    S, T, r, sigma = 100, 1.0, 0.05, 0.25
    put = bs_price(S, K, T, r, sigma, "put")
    assert max(K * math.exp(-r * T) - S, 0) <= put <= K * math.exp(-r * T)


# 4. Common sense: more volatility = more valuable option.
def test_price_rises_with_volatility(base):
    low = bs_price(**{**base, "sigma": 0.10}, kind="call")
    high = bs_price(**{**base, "sigma": 0.40}, kind="call")
    assert high > low


# 5. Greeks: check each formula against a small "bump and reprice" calculation.
@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_bump_and_reprice(base, kind):
    g = bs_greeks(**base, kind=kind)
    h = 1e-4

    def price(**change):
        return bs_price(**{**base, **change}, kind=kind)

    S, T, r, sigma = base["S"], base["T"], base["r"], base["sigma"]
    delta = (price(S=S + h) - price(S=S - h)) / (2 * h)
    gamma = (price(S=S + h) - 2 * price() + price(S=S - h)) / h ** 2
    vega = (price(sigma=sigma + h) - price(sigma=sigma - h)) / (2 * h)
    rho = (price(r=r + h) - price(r=r - h)) / (2 * h)
    theta = -(price(T=T + h) - price(T=T - h)) / (2 * h)

    assert g["delta"] == pytest.approx(delta, rel=1e-5)
    assert g["gamma"] == pytest.approx(gamma, rel=1e-3)
    assert g["vega"] == pytest.approx(vega, rel=1e-5)
    assert g["rho"] == pytest.approx(rho, rel=1e-5)
    assert g["theta"] == pytest.approx(theta, rel=1e-5)


def test_delta_ranges(base):
    assert 0 < bs_greeks(**base, kind="call")["delta"] < 1
    assert -1 < bs_greeks(**base, kind="put")["delta"] < 0
