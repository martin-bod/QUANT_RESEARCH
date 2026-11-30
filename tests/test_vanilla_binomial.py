
import pytest

from quant_research.pricing.vanilla.binomial import (
    binomial_option_price,
)

from quant_research.pricing.vanilla.black_scholes import (
    black_scholes_price,
)


@pytest.fixture
def option_params():
    return {
        "spot": 100,
        "strike": 100,
        "maturity": 1,
        "risk_free_rate": 0.05,
        "volatility": 0.20,
        "dividend_yield": 0.02,
        "steps": 1000,
    }


def test_european_call_is_close_to_black_scholes(option_params):
    binomial_price = binomial_option_price(
        **option_params,
        option_type="call",
        exercise_style="european",
    )

    bs_price = black_scholes_price(
        spot=option_params["spot"],
        strike=option_params["strike"],
        maturity=option_params["maturity"],
        risk_free_rate=option_params["risk_free_rate"],
        volatility=option_params["volatility"],
        dividend_yield=option_params["dividend_yield"],
        option_type="call",
    )

    assert binomial_price == pytest.approx(
        bs_price,
        abs=0.03,
    )


def test_european_put_is_close_to_black_scholes(option_params):
    binomial_price = binomial_option_price(
        **option_params,
        option_type="put",
        exercise_style="european",
    )

    bs_price = black_scholes_price(
        spot=option_params["spot"],
        strike=option_params["strike"],
        maturity=option_params["maturity"],
        risk_free_rate=option_params["risk_free_rate"],
        volatility=option_params["volatility"],
        dividend_yield=option_params["dividend_yield"],
        option_type="put",
    )

    assert binomial_price == pytest.approx(
        bs_price,
        abs=0.03,
    )


def test_american_put_is_at_least_european_put(option_params):
    european = binomial_option_price(
        **option_params,
        option_type="put",
        exercise_style="european",
    )

    american = binomial_option_price(
        **option_params,
        option_type="put",
        exercise_style="american",
    )

    assert american >= european


def test_american_call_without_dividend_matches_european(option_params):
    params = {
        **option_params,
        "dividend_yield": 0.0,
    }

    european = binomial_option_price(
        **params,
        option_type="call",
        exercise_style="european",
    )

    american = binomial_option_price(
        **params,
        option_type="call",
        exercise_style="american",
    )

    assert american == pytest.approx(european, abs=0.01)


def test_american_call_with_dividend_is_not_below_european(option_params):
    european = binomial_option_price(
        **option_params,
        option_type="call",
        exercise_style="european",
    )

    american = binomial_option_price(
        **option_params,
        option_type="call",
        exercise_style="american",
    )

    assert american >= european


def test_call_price_is_positive(option_params):
    price = binomial_option_price(
        **option_params,
        option_type="call",
    )

    assert price > 0


def test_put_price_is_positive(option_params):
    price = binomial_option_price(
        **option_params,
        option_type="put",
    )

    assert price > 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"strike": 0},
        {"strike": -100},
        {"option_type": "invalid"},
        {"exercise_style": "invalid"},
    ],
)
def test_invalid_parameters(option_params, kwargs):
    params = option_params.copy()
    params.update(kwargs)

    with pytest.raises(ValueError):
        binomial_option_price(**params)