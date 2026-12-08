# Bug log

Bugs found by the automated tests, how they were found, and how they were fixed.

## Bug 1: Binomial tree crashed when volatility was zero

- **Found by:** `tests/test_edge_cases.py::test_zero_volatility` (4 cases failed)
- **What happened:** With `sigma = 0`, the tree replaced sigma with a tiny number (1e-8). The up and down moves became almost equal, but interest still grew the price each step. The "up-probability" `p` went above 1, so the pricer stopped with an error instead of giving a price.
- **Why it matters:** Zero volatility is a real edge case (for example, a model input that was set wrong or not loaded). The pricer must give the correct answer or a clear error, never crash on a valid input.
- **Fix:** When `sigma = 0`, the future stock price is certain. The pricer now skips the tree and discounts the known payoff. For American options it checks every step and takes the best exercise day.
- **Check:** All 4 zero-volatility tests pass. The binomial price now matches Black-Scholes and Monte Carlo exactly.

<!-- Add new bugs below as the tests find them. -->
