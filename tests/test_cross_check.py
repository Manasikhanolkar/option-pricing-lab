"""
Cross-checks: the three pricers must agree with each other.

Black-Scholes is exact, so it is the "reference" for the other two.
If the binomial tree or Monte Carlo drifts away from it, one of them has a bug.
"""

import pytest

from optionlab import binomial_price, bs_price, mc_price

CASES = [
    # (S, K, T, r, sigma)
    (100, 100, 1.0, 0.05, 0.20),   # at the money
    (100, 80, 0.5, 0.03, 0.30),    # in the money call
    (100, 130, 2.0, 0.02, 0.40),   # out of the money call
]


@pytest.mark.parametrize("S,K,T,r,sigma", CASES)
@pytest.mark.parametrize("kind", ["call", "put"])
def test_binomial_matches_black_scholes(S, K, T, r, sigma, kind):
    exact = bs_price(S, K, T, r, sigma, kind)
    tree = binomial_price(S, K, T, r, sigma, kind, steps=1000)
    assert tree == pytest.approx(exact, abs=0.01)


@pytest.mark.parametrize("S,K,T,r,sigma", CASES)
@pytest.mark.parametrize("kind", ["call", "put"])
def test_monte_carlo_matches_black_scholes(S, K, T, r, sigma, kind):
    exact = bs_price(S, K, T, r, sigma, kind)
    price, se = mc_price(S, K, T, r, sigma, kind, paths=400_000)
    # Monte Carlo is random: allow 4 standard errors of difference.
    assert abs(price - exact) < 4 * se


# Convergence: more steps must bring the tree closer to the exact price.
def test_binomial_converges():
    exact = bs_price(100, 100, 1.0, 0.05, 0.2, "call")
    errors = [abs(binomial_price(100, 100, 1.0, 0.05, 0.2, "call", steps=n) - exact)
              for n in (10, 100, 1000)]
    assert errors[0] > errors[1] > errors[2]


# Convergence: more paths must shrink the Monte Carlo standard error.
def test_monte_carlo_error_shrinks():
    _, se_small = mc_price(100, 100, 1.0, 0.05, 0.2, "call", paths=10_000)
    _, se_large = mc_price(100, 100, 1.0, 0.05, 0.2, "call", paths=1_000_000)
    # 100x more paths should give about 10x smaller error (square-root rule).
    assert se_large < se_small / 5


# American options: early exercise is never worth less than European.
@pytest.mark.parametrize("K", [90, 100, 110])
def test_american_put_at_least_european(K):
    euro = binomial_price(100, K, 1.0, 0.05, 0.3, "put", steps=500)
    amer = binomial_price(100, K, 1.0, 0.05, 0.3, "put", steps=500, american=True)
    assert amer >= euro - 1e-12


# With no dividends, an American call is never exercised early, so it equals the European call.
def test_american_call_equals_european_without_dividends():
    euro = binomial_price(100, 100, 1.0, 0.05, 0.3, "call", steps=500)
    amer = binomial_price(100, 100, 1.0, 0.05, 0.3, "call", steps=500, american=True)
    assert amer == pytest.approx(euro, abs=1e-10)
