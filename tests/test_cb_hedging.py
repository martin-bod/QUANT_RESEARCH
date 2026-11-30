import numpy as np
import pytest

from quant_research.pricing.convertible_bonds.hedging import (
    calculate_delta_hedge,
    simulate_delta_hedge_pnl,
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


def test_delta_hedge_returns_expected_keys(cb_parameters):
    result = calculate_delta_hedge(cb_parameters)

    expected_keys = {
        "number_of_bonds",
        "cb_price_per_bond",
        "delta_per_bond",
        "total_delta",
        "stock_position",
        "stock_hedge_market_value",
        "residual_delta",
    }

    assert set(result.keys()) == expected_keys


def test_delta_hedge_neutralizes_delta(cb_parameters):
    result = calculate_delta_hedge(cb_parameters)

    assert result["residual_delta"] == pytest.approx(0.0)


def test_long_convertible_requires_short_stock_hedge(cb_parameters):
    result = calculate_delta_hedge(cb_parameters)

    assert result["delta_per_bond"] > 0
    assert result["stock_position"] < 0


def test_hedge_scales_with_number_of_bonds(cb_parameters):
    one_bond = calculate_delta_hedge(
        cb_parameters,
        number_of_bonds=1,
    )

    ten_bonds = calculate_delta_hedge(
        cb_parameters,
        number_of_bonds=10,
    )

    assert ten_bonds["stock_position"] == pytest.approx(
        10 * one_bond["stock_position"]
    )


def test_hedge_market_value_is_correct(cb_parameters):
    result = calculate_delta_hedge(cb_parameters)

    expected = (
        result["stock_position"] * cb_parameters["spot"]
    )

    assert result["stock_hedge_market_value"] == pytest.approx(
        expected
    )


def test_zero_market_change_produces_zero_pnl(cb_parameters):
    result = simulate_delta_hedge_pnl(
        cb_parameters,
        spot_change=0.0,
        volatility_change=0.0,
    )

    assert result["cb_pnl"] == pytest.approx(0.0)
    assert result["stock_hedge_pnl"] == pytest.approx(0.0)
    assert result["total_hedged_pnl"] == pytest.approx(0.0)


def test_hedged_pnl_decomposition_is_correct(cb_parameters):
    result = simulate_delta_hedge_pnl(
        cb_parameters,
        spot_change=2.0,
        volatility_change=0.01,
    )

    assert result["total_hedged_pnl"] == pytest.approx(
        result["cb_pnl"] + result["stock_hedge_pnl"]
    )


def test_delta_hedge_pnl_is_finite(cb_parameters):
    result = simulate_delta_hedge_pnl(
        cb_parameters,
        spot_change=2.0,
        volatility_change=0.01,
    )

    for value in result.values():
        assert np.isfinite(value)


def test_approximated_pnl_contains_greek_components(cb_parameters):
    result = simulate_delta_hedge_pnl(
        cb_parameters,
        spot_change=2.0,
        volatility_change=0.01,
    )

    expected = (
        result["delta_pnl"]
        + result["gamma_pnl"]
        + result["vega_pnl"]
    )

    assert result["approximated_cb_pnl"] == pytest.approx(
        expected
    )


def test_stock_hedge_pnl_offsets_delta_component(cb_parameters):
    result = simulate_delta_hedge_pnl(
        cb_parameters,
        spot_change=2.0,
        volatility_change=0.0,
    )

    assert result["stock_hedge_pnl"] == pytest.approx(
        -result["delta_pnl"]
    )


@pytest.mark.parametrize(
    "number_of_bonds",
    [0, -1, float("nan"), float("inf")],
)
def test_invalid_number_of_bonds_raises(cb_parameters, number_of_bonds):
    with pytest.raises(ValueError):
        calculate_delta_hedge(
            cb_parameters,
            number_of_bonds=number_of_bonds,
        )


@pytest.mark.parametrize(
    "spot_change",
    [float("nan"), float("inf"), float("-inf")],
)
def test_non_finite_spot_change_raises(cb_parameters, spot_change):
    with pytest.raises(ValueError):
        simulate_delta_hedge_pnl(
            cb_parameters,
            spot_change=spot_change,
        )


def test_shocked_spot_must_be_positive(cb_parameters):
    with pytest.raises(ValueError):
        simulate_delta_hedge_pnl(
            cb_parameters,
            spot_change=-100.0,
        )


def test_shocked_volatility_must_be_positive(cb_parameters):
    with pytest.raises(ValueError):
        simulate_delta_hedge_pnl(
            cb_parameters,
            spot_change=0.0,
            volatility_change=-0.25,
        )
