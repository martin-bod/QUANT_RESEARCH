
import pytest

from quant_research.pricing.convertible_bonds.conversion import (
    calculate_conversion_ratio,
    adjust_conversion_ratio_for_dividend,
    adjust_conversion_price_for_dividend,
)


def test_calculate_conversion_ratio():
    ratio = calculate_conversion_ratio(
        face_value=1000,
        conversion_price=100,
    )

    assert ratio == pytest.approx(10)


def test_full_dividend_protection():
    adjusted_ratio = adjust_conversion_ratio_for_dividend(
        conversion_ratio=10,
        spot_before_dividend=100,
        dividend_per_share=5,
        protection_factor=1.0,
    )

    assert adjusted_ratio == pytest.approx(10 * 100 / 95)


def test_partial_dividend_protection():
    adjusted_ratio = adjust_conversion_ratio_for_dividend(
        conversion_ratio=10,
        spot_before_dividend=100,
        dividend_per_share=5,
        protection_factor=0.5,
    )

    assert adjusted_ratio == pytest.approx(10 * 100 / 97.5)


def test_no_dividend_protection():
    adjusted_ratio = adjust_conversion_ratio_for_dividend(
        conversion_ratio=10,
        spot_before_dividend=100,
        dividend_per_share=5,
        protection_factor=0,
    )

    assert adjusted_ratio == pytest.approx(10)


def test_conversion_price_adjustment():
    adjusted_price = adjust_conversion_price_for_dividend(
        conversion_price=100,
        spot_before_dividend=100,
        dividend_per_share=5,
    )

    assert adjusted_price == pytest.approx(95)


def test_conversion_ratio_and_price_are_consistent():
    original_ratio = 10
    original_price = 100

    adjusted_ratio = adjust_conversion_ratio_for_dividend(
        conversion_ratio=original_ratio,
        spot_before_dividend=100,
        dividend_per_share=5,
    )

    adjusted_price = adjust_conversion_price_for_dividend(
        conversion_price=original_price,
        spot_before_dividend=100,
        dividend_per_share=5,
    )

    assert adjusted_ratio * adjusted_price == pytest.approx(
        original_ratio * original_price
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"conversion_ratio": 0},
        {"spot_before_dividend": 0},
        {"dividend_per_share": -1},
        {"protection_factor": -0.1},
        {"protection_factor": 1.1},
        {"dividend_per_share": 100},
    ],
)
def test_invalid_dividend_adjustment(kwargs):
    params = {
        "conversion_ratio": 10,
        "spot_before_dividend": 100,
        "dividend_per_share": 5,
        "protection_factor": 1.0,
    }

    params.update(kwargs)

    with pytest.raises(ValueError):
        adjust_conversion_ratio_for_dividend(**params)