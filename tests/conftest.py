"""Shared test settings: one standard option used in many tests."""

import pytest


@pytest.fixture
def base():
    # Textbook example (Hull): S=42, K=40, T=0.5, r=10%, sigma=20%.
    # Known answers: call = 4.76, put = 0.81.
    return {"S": 42.0, "K": 40.0, "T": 0.5, "r": 0.10, "sigma": 0.20}
