
import numpy as np
import pytest

from quant_research.pricing.convertible_bonds.pricing import (
    price_convertible_bond,
)


@pytest.fixture
def cb_params():
    return {
        "spot": 100,
        "face_value": 1000,
        "coupon_rate": 0.02,
        "maturity": 5,
        "risk_free_rate": 0.03,
        "credit_spread": 0.015,
        "volatility": 0.25,
        "conversion_ratio": 10,
        "dividend_yield": 0.01,
        "coupon_frequency": 2,
    }


def test_cb_pricing_components(cb_params):
    result = price_convertible_bond(**cb_params)

    assert result["bond_value"] > 0
    assert result["conversion_option_value"] >= 0
    assert result["convertible_bond_value"] > result["bond_value"]


def test_cb_pricing_decomposition(cb_params):
    result = price_convertible_bond(**cb_params)

    expected = (
        result["bond_value"]
        + result["conversion_option_value"]
    )

    assert result["convertible_bond_value"] == pytest.approx(
        expected
    )


def test_conversion_price(cb_params):
    result = price_convertible_bond(**cb_params)

    assert result["conversion_price"] == pytest.approx(100)


def test_zero_volatility(cb_params):
    cb_params = cb_params.copy()
    cb_params["volatility"] = 0

    result = price_convertible_bond(**cb_params)

    assert result["conversion_option_value"] >= 0
    assert np.isfinite(result["convertible_bond_value"])


def test_increasing_volatility_increases_conversion_option(cb_params):
    low_vol = price_convertible_bond(
        **{**cb_params, "volatility": 0.15}
    )

    high_vol = price_convertible_bond(
        **{**cb_params, "volatility": 0.35}
    )

    assert (
        high_vol["conversion_option_value"]
        > low_vol["conversion_option_value"]
    )


def test_increasing_credit_spread_decreases_bond_value(cb_params):
    low_spread = price_convertible_bond(
        **{**cb_params, "credit_spread": 0.01}
    )

    high_spread = price_convertible_bond(
        **{**cb_params, "credit_spread": 0.03}
    )

    assert high_spread["bond_value"] < low_spread["bond_value"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"spot": 0},
        {"face_value": 0},
        {"coupon_rate": -0.01},
        {"maturity": 0},
        {"credit_spread": -0.01},
        {"volatility": -0.01},
        {"conversion_ratio": 0},
        {"dividend_yield": -0.01},
        {"option_type": "put"},
    ],
)
def test_invalid_cb_parameters(cb_params, kwargs):
    params = cb_params.copy()
    params.update(kwargs)

    with pytest.raises(ValueError):
        price_convertible_bond(**params)


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_non_finite_cb_parameters(cb_params, value):
    params = cb_params.copy()
    params["spot"] = value

    with pytest.raises(ValueError):
        price_convertible_bond(**params)