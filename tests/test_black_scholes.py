
import numpy as np
import pytest

from quant_research.pricing.vanilla.black_scholes import (
    black_scholes_price,
)


# ---------------------------------------------------------------------
# Standard pricing and put-call parity
# ---------------------------------------------------------------------

def test_put_call_parity():
    """Verify European put-call parity with continuous dividends."""

    spot = 100.0
    strike = 100.0
    maturity = 1.0
    risk_free_rate = 0.05
    volatility = 0.20
    dividend_yield = 0.02

    call = black_scholes_price(
        spot=spot,
        strike=strike,
        maturity=maturity,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        dividend_yield=dividend_yield,
        option_type="call",
    )

    put = black_scholes_price(
        spot=spot,
        strike=strike,
        maturity=maturity,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        dividend_yield=dividend_yield,
        option_type="put",
    )

    theoretical_difference = (
        spot * np.exp(-dividend_yield * maturity)
        - strike * np.exp(-risk_free_rate * maturity)
    )

    assert np.isclose(call - put, theoretical_difference, atol=1e-10)


# ---------------------------------------------------------------------
# Expiry
# ---------------------------------------------------------------------

def test_option_price_at_expiry():
    """Verify option prices at maturity."""

    call = black_scholes_price(
        spot=110.0,
        strike=100.0,
        maturity=0.0,
        risk_free_rate=0.05,
        volatility=0.20,
        option_type="call",
    )

    put = black_scholes_price(
        spot=90.0,
        strike=100.0,
        maturity=0.0,
        risk_free_rate=0.05,
        volatility=0.20,
        option_type="put",
    )

    assert call == 10.0
    assert put == 10.0


# ---------------------------------------------------------------------
# Zero volatility
# ---------------------------------------------------------------------

def test_option_price_with_zero_volatility():
    """Verify option prices when volatility is zero."""

    call = black_scholes_price(
        spot=100.0,
        strike=90.0,
        maturity=1.0,
        risk_free_rate=0.05,
        volatility=0.0,
        option_type="call",
    )

    put = black_scholes_price(
        spot=100.0,
        strike=110.0,
        maturity=1.0,
        risk_free_rate=0.05,
        volatility=0.0,
        option_type="put",
    )

    expected_call = max(100.0 - 90.0 * np.exp(-0.05), 0.0)
    expected_put = max(110.0 * np.exp(-0.05) - 100.0, 0.0)

    assert np.isclose(call, expected_call)
    assert np.isclose(put, expected_put)


# ---------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------

@pytest.mark.parametrize("spot", [0.0, -100.0])
def test_invalid_spot(spot):
    """Verify that non-positive spot prices raise a ValueError."""

    with pytest.raises(ValueError, match="Spot price must be strictly positive."):
        black_scholes_price(
            spot=spot,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.20,
        )


@pytest.mark.parametrize("strike", [0.0, -100.0])
def test_invalid_strike(strike):
    """Verify that non-positive strike prices raise a ValueError."""

    with pytest.raises(ValueError, match="Strike price must be strictly positive."):
        black_scholes_price(
            spot=100.0,
            strike=strike,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.20,
        )


@pytest.mark.parametrize("maturity", [-1.0, -0.5])
def test_invalid_maturity(maturity):
    """Verify that negative maturities raise a ValueError."""

    with pytest.raises(ValueError, match="Maturity cannot be negative."):
        black_scholes_price(
            spot=100.0,
            strike=100.0,
            maturity=maturity,
            risk_free_rate=0.05,
            volatility=0.20,
        )


@pytest.mark.parametrize("volatility", [-0.20, -1.0])
def test_invalid_volatility(volatility):
    """Verify that negative volatilities raise a ValueError."""

    with pytest.raises(ValueError, match="Volatility cannot be negative."):
        black_scholes_price(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=volatility,
        )


@pytest.mark.parametrize("option_type", ["invalid", "CALLL", ""])
def test_invalid_option_type(option_type):
    """Verify that invalid option types raise a ValueError."""

    with pytest.raises(ValueError, match="Option type must be 'call' or 'put'."):
        black_scholes_price(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.20,
            option_type=option_type,
        )


# ---------------------------------------------------------------------
# Non-finite numerical inputs
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "parameter",
    [
        "spot",
        "strike",
        "maturity",
        "risk_free_rate",
        "volatility",
        "dividend_yield",
    ],
)
@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_non_finite_inputs(parameter, value):
    """Verify that non-finite numerical inputs raise a ValueError."""

    params = {
        "spot": 100.0,
        "strike": 100.0,
        "maturity": 1.0,
        "risk_free_rate": 0.05,
        "volatility": 0.20,
        "dividend_yield": 0.0,
    }

    params[parameter] = value

    with pytest.raises(
        ValueError,
        match=f"{parameter} must be a finite number.",
    ):
        black_scholes_price(**params)


# ---------------------------------------------------------------------
# Negative interest rates
# ---------------------------------------------------------------------

def test_negative_interest_rate():
    """Verify that negative interest rates are accepted."""

    price = black_scholes_price(
        spot=100.0,
        strike=100.0,
        maturity=1.0,
        risk_free_rate=-0.01,
        volatility=0.20,
    )

    assert np.isfinite(price)
    assert price > 0.0

