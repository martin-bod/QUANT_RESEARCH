
import pytest

from quant_research.portfolio.pnl_attribution import (
    attribute_convertible_bond_pnl,
)


@pytest.fixture
def greeks():
    return {
        "delta": 0.50,
        "gamma": 0.02,
        "vega": 10.0,
        "rho": 5.0,
        "cs01": -0.04,
    }


@pytest.fixture
def base_parameters(greeks):
    return {
        "initial_price": 100.0,
        "shocked_price": 100.0,
        "initial_greeks": greeks,
        "initial_spot": 100.0,
    }


def test_zero_shock_produces_zero_pnl(base_parameters):
    result = attribute_convertible_bond_pnl(
        **base_parameters,
    )

    assert result["exact_cb_pnl"] == pytest.approx(0.0)
    assert result["explained_cb_pnl"] == pytest.approx(0.0)
    assert result["exact_hedged_pnl"] == pytest.approx(0.0)


def test_delta_pnl(base_parameters):
    result = attribute_convertible_bond_pnl(
        **base_parameters,
        spot_change=2.0,
    )

    assert result["delta_pnl"] == pytest.approx(1.0)


def test_gamma_pnl(base_parameters):
    result = attribute_convertible_bond_pnl(
        **base_parameters,
        spot_change=2.0,
    )

    assert result["gamma_pnl"] == pytest.approx(0.04)


def test_vega_pnl(base_parameters):
    result = attribute_convertible_bond_pnl(
        **base_parameters,
        volatility_change=0.02,
    )

    assert result["vega_pnl"] == pytest.approx(0.20)


def test_theta_pnl(base_parameters):
    result = attribute_convertible_bond_pnl(
        **base_parameters,
        dt_years=0.25,
        theta_per_year=-4.0,
    )

    assert result["theta_pnl"] == pytest.approx(-1.0)
    assert result["theta_available"] is True


def test_theta_is_unavailable_by_default(base_parameters):
    result = attribute_convertible_bond_pnl(
        **base_parameters,
        dt_years=0.25,
    )

    assert result["theta_pnl"] == pytest.approx(0.0)
    assert result["theta_available"] is False


def test_rho_pnl(base_parameters):
    result = attribute_convertible_bond_pnl(
        **base_parameters,
        rate_change=0.01,
    )

    assert result["rho_pnl"] == pytest.approx(0.05)


def test_cs01_pnl(base_parameters):
    result = attribute_convertible_bond_pnl(
        **base_parameters,
        credit_spread_change=0.001,
    )

    # A +10 bp spread shock with CS01 = -0.04.
    assert result["cs01_pnl"] == pytest.approx(-0.40)


def test_exact_cb_pnl(base_parameters):
    result = attribute_convertible_bond_pnl(
        **(base_parameters | {"shocked_price": 103.0}),
        number_of_bonds=10,
    )

    assert result["exact_cb_pnl"] == pytest.approx(30.0)


def test_residual_pnl(base_parameters):
    result = attribute_convertible_bond_pnl(
    **(base_parameters | {"shocked_price": 102.0}),
    spot_change=2.0,
    )


    expected_explained = 1.0 + 0.04
    expected_residual = 2.0 - expected_explained

    assert result["explained_cb_pnl"] == pytest.approx(
        expected_explained
    )
    assert result["residual_pnl"] == pytest.approx(
        expected_residual
    )


def test_initial_stock_hedge_is_short(base_parameters):
    result = attribute_convertible_bond_pnl(
        **base_parameters,
    )

    assert result["initial_stock_position"] == pytest.approx(-0.5)


def test_stock_hedge_pnl(base_parameters):
    result = attribute_convertible_bond_pnl(
        **base_parameters,
        spot_change=2.0,
    )

    assert result["stock_hedge_pnl"] == pytest.approx(-1.0)


def test_transaction_cost(base_parameters):
    result = attribute_convertible_bond_pnl(
        **base_parameters,
        final_stock_position=-0.6,
        transaction_cost_bps=10,
    )

    # Rebalance 0.1 shares at a shocked spot of 100.
    assert result["rehedging_turnover"] == pytest.approx(10.0)
    assert result["transaction_cost"] == pytest.approx(0.01)


def test_borrow_cost(base_parameters):
    result = attribute_convertible_bond_pnl(
        **base_parameters,
        dt_years=0.5,
        stock_borrow_rate=0.04,
    )

    # 0.5 short shares * 100 spot * 4% * 0.5 years.
    assert result["borrow_cost"] == pytest.approx(1.0)


def test_number_of_bonds_scales_pnl(base_parameters):
    result = attribute_convertible_bond_pnl(
        **base_parameters,
        spot_change=2.0,
        number_of_bonds=10,
    )

    assert result["delta_pnl"] == pytest.approx(10.0)
    assert result["gamma_pnl"] == pytest.approx(0.40)
    assert result["initial_stock_position"] == pytest.approx(-5.0)


def test_hedged_pnl_identity(base_parameters):
    result = attribute_convertible_bond_pnl(
        **(base_parameters | {"shocked_price": 102.0}),
        spot_change=2.0,
        dt_years=0.25,
        theta_per_year=-1.0,
        stock_borrow_rate=0.02,
        transaction_cost_bps=5,
        final_stock_position=-0.55,
    )

    expected = (
        result["exact_cb_pnl"]
        + result["stock_hedge_pnl"]
        - result["transaction_cost"]
        - result["borrow_cost"]
    )

    assert result["exact_hedged_pnl"] == pytest.approx(expected)


def test_hedged_residual_equals_cb_residual(base_parameters):
    result = attribute_convertible_bond_pnl(
        **(base_parameters | {"shocked_price": 102.0}),
        spot_change=2.0,
    )

    assert result["hedged_residual_pnl"] == pytest.approx(
        result["residual_pnl"]
    )


def test_missing_greek_raises_error(base_parameters):
    incomplete_greeks = {
        "delta": 0.5,
        "gamma": 0.02,
        "vega": 10.0,
        "rho": 5.0,
    }

    with pytest.raises(ValueError):
        attribute_convertible_bond_pnl(
            initial_price=100.0,
            shocked_price=100.0,
            initial_greeks=incomplete_greeks,
            initial_spot=100.0,
        )


def test_invalid_spot_raises_error(base_parameters):
    with pytest.raises(ValueError):
        attribute_convertible_bond_pnl(
            **base_parameters,
            spot_change=-100.0,
        )


def test_invalid_number_of_bonds_raises_error(base_parameters):
    with pytest.raises(ValueError):
        attribute_convertible_bond_pnl(
            **base_parameters,
            number_of_bonds=0,
        )


def test_negative_transaction_cost_raises_error(base_parameters):
    with pytest.raises(ValueError):
        attribute_convertible_bond_pnl(
            **base_parameters,
            transaction_cost_bps=-1.0,
        )


def test_negative_borrow_rate_raises_error(base_parameters):
    with pytest.raises(ValueError):
        attribute_convertible_bond_pnl(
            **base_parameters,
            stock_borrow_rate=-0.01,
        )


def test_non_finite_shocked_price_raises_error(base_parameters):
    with pytest.raises(ValueError):
        attribute_convertible_bond_pnl(
            **(base_parameters | {"shocked_price": float("nan")}),
        )