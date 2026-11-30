import pytest

from quant_research.pricing.vanilla.monte_carlo import monte_carlo_option_price
from quant_research.pricing.vanilla.black_scholes import black_scholes_price
from quant_research.pricing.vanilla.binomial import binomial_option_price


class TestMonteCarloConvergesToBlackScholes:
    """
    European Monte Carlo prices must be statistically close to the
    Black-Scholes price. Since Monte Carlo is noisy by nature, the
    tolerance is set to several standard errors rather than an exact
    match, and a fixed seed is used for reproducibility.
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

        mc_price = monte_carlo_option_price(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.2,
            option_type=option_type,
            num_paths=80_000,
            num_steps=50,
            seed=7,
        )

        assert mc_price == pytest.approx(bs_price, abs=0.25)

    def test_fixed_seed_is_reproducible(self):
        kwargs = dict(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.2,
            option_type="call",
            num_paths=10_000,
            num_steps=20,
            seed=123,
        )

        price_1 = monte_carlo_option_price(**kwargs)
        price_2 = monte_carlo_option_price(**kwargs)

        assert price_1 == price_2

    def test_american_put_at_least_european_put(self):
        european = monte_carlo_option_price(
            spot=90.0,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.2,
            option_type="put",
            exercise_style="european",
            num_paths=40_000,
            num_steps=50,
            seed=11,
        )

        american = monte_carlo_option_price(
            spot=90.0,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.2,
            option_type="put",
            exercise_style="american",
            num_paths=40_000,
            num_steps=50,
            seed=11,
        )

        assert american >= european - 0.05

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

        lsm_price = monte_carlo_option_price(
            spot=90.0,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.2,
            option_type="put",
            exercise_style="american",
            num_paths=80_000,
            num_steps=50,
            seed=99,
        )

        assert lsm_price == pytest.approx(binomial_reference, abs=0.3)


class TestMonteCarloValidation:
    """Input validation."""

    def test_invalid_num_paths(self):
        with pytest.raises(ValueError):
            monte_carlo_option_price(
                spot=100.0, strike=100.0, maturity=1.0,
                risk_free_rate=0.05, volatility=0.2, num_paths=0,
            )

    def test_invalid_option_type(self):
        with pytest.raises(ValueError):
            monte_carlo_option_price(
                spot=100.0, strike=100.0, maturity=1.0,
                risk_free_rate=0.05, volatility=0.2, option_type="invalid",
            )

    def test_invalid_strike(self):
        with pytest.raises(ValueError):
            monte_carlo_option_price(
                spot=100.0, strike=-10.0, maturity=1.0,
                risk_free_rate=0.05, volatility=0.2,
            )
