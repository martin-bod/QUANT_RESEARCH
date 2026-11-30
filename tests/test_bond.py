
import numpy as np
import pytest

from quant_research.pricing.convertible_bonds.bond import (
    price_fixed_rate_bond,
)


def test_zero_coupon_bond():
    price = price_fixed_rate_bond(
        face_value=1000,
        coupon_rate=0,
        maturity=2,
        risk_free_rate=0.05,
    )

    expected = 1000 * np.exp(-0.05 * 2)

    assert price == pytest.approx(expected)


def test_fixed_rate_bond():
    price = price_fixed_rate_bond(
        face_value=1000,
        coupon_rate=0.05,
        maturity=2,
        risk_free_rate=0.03,
        credit_spread=0.02,
    )

    expected = (
        50 * np.exp(-0.05 * 1)
        + 1050 * np.exp(-0.05 * 2)
    )

    assert price == pytest.approx(expected)


def test_semiannual_coupon_bond():
    price = price_fixed_rate_bond(
        face_value=1000,
        coupon_rate=0.06,
        maturity=2,
        risk_free_rate=0.04,
        coupon_frequency=2,
    )

    coupon = 1000 * 0.06 / 2
    times = np.array([0.5, 1.0, 1.5, 2.0])

    expected = np.sum(
        coupon * np.exp(-0.04 * times)
    ) + 1000 * np.exp(-0.04 * 2)

    assert price == pytest.approx(expected)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"face_value": -1000},
        {"face_value": 0},
        {"coupon_rate": -0.01},
        {"maturity": 0},
        {"credit_spread": -0.01},
        {"coupon_frequency": 0},
        {"coupon_frequency": 1.5},
    ],
)
def test_invalid_bond_parameters(kwargs):
    params = {
        "face_value": 1000,
        "coupon_rate": 0.05,
        "maturity": 2,
        "risk_free_rate": 0.03,
        "credit_spread": 0.01,
        "coupon_frequency": 1,
    }

    params.update(kwargs)

    with pytest.raises(ValueError):
        price_fixed_rate_bond(**params)


def test_maturity_must_match_coupon_frequency():
    with pytest.raises(ValueError):
        price_fixed_rate_bond(
            face_value=1000,
            coupon_rate=0.05,
            maturity=1.25,
            risk_free_rate=0.03,
            coupon_frequency=2,
        )


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_non_finite_parameters(value):
    with pytest.raises(ValueError):
        price_fixed_rate_bond(
            face_value=1000,
            coupon_rate=0.05,
            maturity=2,
            risk_free_rate=value,
        )