# Option Pricing Lab

Three option pricers that check each other, plus an automated test harness that runs on every push.

![tests](https://github.com/Manasikhanolkar/option-pricing-lab/actions/workflows/tests.yml/badge.svg)

## What is inside

| File | What it does |
| --- | --- |
| `optionlab/black_scholes.py` | Exact price of European options, plus the Greeks (delta, gamma, vega, theta, rho) |
| `optionlab/binomial.py` | Binomial tree pricer for European and American options |
| `optionlab/monte_carlo.py` | Monte Carlo pricer: price plus standard error |
| `optionlab/implied_vol.py` | Finds the volatility that matches a market price |
| `tests/` | 104 automated tests |
| `.github/workflows/tests.yml` | Runs all tests on GitHub on every push |
| `BUGS.md` | Bugs the tests caught, and how they were fixed |

## The main idea: pricers that check each other

Black-Scholes gives an exact answer, so it is the reference.
The binomial tree and Monte Carlo get the same answer a different way.
If one of them drifts away from Black-Scholes, the tests fail and point to the bug.

## What the tests check

1. **Known answers:** match textbook values (Hull: call 4.76, put 0.81).
2. **Put-call parity:** call minus put must equal S - K·e^(-rT), for 27 input combinations.
3. **Price bounds:** prices stay inside no-arbitrage limits.
4. **Greeks:** each formula matches a "bump and reprice" estimate.
5. **Cross-checks:** binomial and Monte Carlo match Black-Scholes.
6. **Convergence:** more tree steps give smaller errors; more Monte Carlo paths give a smaller standard error.
7. **American options:** an American put is never worth less than a European put.
8. **Edge cases:** expiry today, zero volatility, deep in and out of the money.
9. **Bad inputs:** negative price, zero strike and so on give a clear error, not a wrong number.
10. **Implied volatility:** price, then solve back to the same volatility.

## How to run

```bash
pip install -r requirements.txt
python -m pytest -v
```

## Quick example

```python
from optionlab import bs_price, binomial_price, mc_price, implied_vol

bs_price(42, 40, 0.5, 0.10, 0.20, "call")          # 4.76
binomial_price(42, 40, 0.5, 0.10, 0.20, "call")    # about 4.76
mc_price(42, 40, 0.5, 0.10, 0.20, "call")          # (about 4.76, standard error)
implied_vol(4.76, 42, 40, 0.5, 0.10, "call")       # about 0.20
```
