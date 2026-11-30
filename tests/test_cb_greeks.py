import numpy as np
import pytest

from quant_research.pricing.convertible_bonds.greeks import (
    convertible_bond_greeks,
)


@pytest.fixture
def cb_parameters():
    return {
        "spot": 100.0,
        "face_value": 1000.0,
        "coupon_rate": 0.05,
        "maturity": 2.0,
        "risk_free_rate": 0.03,
        "credit_spread": 0.02,
        "volatility": 0.25,
        "conversion_ratio": 10.0,
        "dividend_yield": 0.01,
        "coupon_frequency": 2,
        "steps": 400,
    }


def test_greeks_returns_expected_keys(cb_parameters):
    result = convertible_bond_greeks(**cb_parameters)

    expected_keys = {
        "price",
        "delta",
        "gamma",
        "vega",
        "rho",
        "cs01",
        "spot_bump",
        "volatility_bump",
        "rate_bump",
        "credit_spread_bump",
    }

    assert set(result.keys()) == expected_keys


def test_all_greeks_are_finite(cb_parameters):
    result = convertible_bond_greeks(**cb_parameters)

    greek_names = ["delta", "gamma", "vega", "rho", "cs01"]

    for greek in greek_names:
        assert np.isfinite(result[greek])


def test_price_is_positive(cb_parameters):
    result = convertible_bond_greeks(**cb_parameters)

    assert result["price"] > 0


def test_delta_is_positive(cb_parameters):
    result = convertible_bond_greeks(**cb_parameters)

    assert result["delta"] > 0


def test_vega_is_positive(cb_parameters):
    result = convertible_bond_greeks(**cb_parameters)

    assert result["vega"] > 0


def test_cs01_is_negative(cb_parameters):
    result = convertible_bond_greeks(**cb_parameters)

    assert result["cs01"] < 0


def test_cs01_uses_one_basis_point(cb_parameters):
    result = convertible_bond_greeks(**cb_parameters)

    assert result["credit_spread_bump"] == pytest.approx(0.0001)


@pytest.mark.parametrize(
    "bump_name",
    [
        "spot_bump",
        "volatility_bump",
        "rate_bump",
        "credit_spread_bump",
    ],
)
def test_invalid_bumps_raise_value_error(cb_parameters, bump_name):
    parameters = cb_parameters.copy()
    parameters[bump_name] = 0.0

    with pytest.raises(ValueError):
        convertible_bond_greeks(**parameters)


def test_spot_bump_must_be_smaller_than_spot(cb_parameters):
    parameters = cb_parameters.copy()
    parameters["spot_bump"] = 100.0

    with pytest.raises(ValueError):
        convertible_bond_greeks(**parameters)


def test_volatility_bump_must_be_smaller_than_volatility(
    cb_parameters,
):
    parameters = cb_parameters.copy()
    parameters["volatility_bump"] = 0.25

    with pytest.raises(ValueError):
        convertible_bond_greeks(**parameters)


def test_non_finite_bump_raises_value_error(cb_parameters):
    parameters = cb_parameters.copy()
    parameters["rate_bump"] = float("nan")

    with pytest.raises(ValueError):
        convertible_bond_greeks(**parameters)
