
import numpy as np
import pytest

from quant_research.pricing.engines.binomial_tree import (
    build_crr_tree,
)


@pytest.fixture
def tree_params():
    return {
        "spot": 100,
        "maturity": 1,
        "risk_free_rate": 0.05,
        "volatility": 0.20,
        "dividend_yield": 0.02,
        "steps": 500,
    }


def test_tree_parameters_are_valid(tree_params):
    tree = build_crr_tree(**tree_params)

    assert tree.up_factor > 1
    assert tree.down_factor < 1
    assert 0 <= tree.probability_up <= 1
    assert 0 <= tree.probability_down <= 1


def test_probabilities_sum_to_one(tree_params):
    tree = build_crr_tree(**tree_params)

    assert (
        tree.probability_up + tree.probability_down
    ) == pytest.approx(1.0)


def test_tree_initial_price(tree_params):
    tree = build_crr_tree(**tree_params)

    prices = tree.stock_prices_at_step(0)

    assert len(prices) == 1
    assert prices[0] == pytest.approx(100)


def test_tree_number_of_nodes(tree_params):
    tree = build_crr_tree(**tree_params)

    prices = tree.stock_prices_at_step(10)

    assert len(prices) == 11


def test_invalid_step(tree_params):
    tree = build_crr_tree(**tree_params)

    with pytest.raises(ValueError):
        tree.stock_prices_at_step(501)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"spot": 0},
        {"maturity": 0},
        {"volatility": 0},
        {"steps": 0},
        {"steps": 1.5},
        {"risk_free_rate": np.nan},
        {"dividend_yield": np.inf},
    ],
)
def test_invalid_tree_parameters(tree_params, kwargs):
    params = tree_params.copy()
    params.update(kwargs)

    with pytest.raises(ValueError):
        build_crr_tree(**params)