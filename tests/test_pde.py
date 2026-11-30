import pytest

from quant_research.pricing.vanilla.pde import pde_option_price
from quant_research.pricing.vanilla.black_scholes import black_scholes_price
from quant_research.pricing.vanilla.binomial import binomial_option_price


class TestPDEConvergesToBlackScholes:
    """
    The Crank-Nicolson PDE solver must converge to the Black-Scholes
    price for European options as the grid is refined.
    """

    @pytest.mark.parametrize("option_type", ["call", "put"])
    def test_converges_at_the_money(self, option_type):
        bs_price = black_scholes_price(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.2,
            option_type=option_type,
        )

        pde_price = pde_option_price(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.2,
            option_type=option_type,
            space_steps=400,
            time_steps=400,
        )

        assert pde_price == pytest.approx(bs_price, abs=0.01)

    @pytest.mark.parametrize("spot", [80.0, 100.0, 120.0])
    def test_converges_itm_and_otm(self, spot):
        bs_price = black_scholes_price(
            spot=spot,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.2,
            option_type="call",
        )

        pde_price = pde_option_price(
            spot=spot,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.2,
            option_type="call",
            space_steps=400,
            time_steps=400,
        )

        assert pde_price == pytest.approx(bs_price, abs=0.01)

    def test_converges_with_dividend_yield(self):
        bs_price = black_scholes_price(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.2,
            dividend_yield=0.03,
            option_type="call",
        )

        pde_price = pde_option_price(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.2,
            dividend_yield=0.03,
            option_type="call",
            space_steps=400,
            time_steps=400,
        )

        assert pde_price == pytest.approx(bs_price, abs=0.01)

    def test_error_shrinks_as_grid_refines(self):
        bs_price = black_scholes_price(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.2,
            option_type="call",
        )

        errors = [
            abs(
                pde_option_price(
                    spot=100.0,
                    strike=100.0,
                    maturity=1.0,
                    risk_free_rate=0.05,
                    volatility=0.2,
                    option_type="call",
                    space_steps=n,
                    time_steps=n,
                )
                - bs_price
            )
            for n in (50, 200, 800)
        ]

        assert errors[0] > errors[1] > errors[2]


class TestPDEAmericanExercise:
    """American exercise via the projected Crank-Nicolson scheme."""

    def test_american_put_close_to_binomial_reference(self):
        binomial_reference = binomial_option_price(
            spot=90.0,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.2,
            option_type="put",
            exercise_style="american",
            steps=1000,
        )

        pde_price = pde_option_price(
            spot=90.0,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.2,
            option_type="put",
            exercise_style="american",
            space_steps=400,
            time_steps=400,
        )

        assert pde_price == pytest.approx(binomial_reference, abs=0.05)

    def test_american_put_premium_over_european(self):
        european = pde_option_price(
            spot=90.0,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.2,
            option_type="put",
            exercise_style="european",
            space_steps=400,
            time_steps=400,
        )

        american = pde_option_price(
            spot=90.0,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.2,
            option_type="put",
            exercise_style="american",
            space_steps=400,
            time_steps=400,
        )

        assert american >= european


class TestPDEValidation:
    """Input validation."""

    def test_invalid_space_steps(self):
        with pytest.raises(ValueError):
            pde_option_price(
                spot=100.0, strike=100.0, maturity=1.0,
                risk_free_rate=0.05, volatility=0.2, space_steps=1,
            )

    def test_invalid_option_type(self):
        with pytest.raises(ValueError):
            pde_option_price(
                spot=100.0, strike=100.0, maturity=1.0,
                risk_free_rate=0.05, volatility=0.2, option_type="invalid",
            )

    def test_invalid_strike(self):
        with pytest.raises(ValueError):
            pde_option_price(
                spot=100.0, strike=-10.0, maturity=1.0,
                risk_free_rate=0.05, volatility=0.2,
            )
