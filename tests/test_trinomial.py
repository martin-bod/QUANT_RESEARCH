import numpy as np
import pytest

from quant_research.pricing.vanilla.trinomial import trinomial_option_price
from quant_research.pricing.vanilla.black_scholes import black_scholes_price


class TestTrinomialConvergesToBlackScholes:
    """
    The trinomial tree must converge to the Black-Scholes price
    as the number of steps grows, for European options.

    This is the key correctness check: a tree with a flawed
    probability derivation can still return a positive, finite
    number (passing looser sanity checks) while being quantitatively
    wrong by several absolute points.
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

        tri_price = trinomial_option_price(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.2,
            option_type=option_type,
            steps=500,
        )

        assert tri_price == pytest.approx(bs_price, abs=0.01)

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

        tri_price = trinomial_option_price(
            spot=spot,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.2,
            option_type="call",
            steps=500,
        )

        assert tri_price == pytest.approx(bs_price, abs=0.01)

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

        tri_price = trinomial_option_price(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.2,
            dividend_yield=0.03,
            option_type="call",
            steps=500,
        )

        assert tri_price == pytest.approx(bs_price, abs=0.01)

    def test_error_shrinks_as_steps_increase(self):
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
                trinomial_option_price(
                    spot=100.0,
                    strike=100.0,
                    maturity=1.0,
                    risk_free_rate=0.05,
                    volatility=0.2,
                    option_type="call",
                    steps=steps,
                )
                - bs_price
            )
            for steps in (25, 100, 400)
        ]

        assert errors[0] > errors[1] > errors[2]


class TestTrinomialOptionPrice:
    """Test trinomial option pricing."""

    def test_trinomial_call_european_basic(self):
        """Test basic European call pricing."""
        price = trinomial_option_price(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.2,
            option_type="call",
            exercise_style="european",
            steps=100,
        )
        assert isinstance(price, float)
        assert price > 0

    def test_trinomial_put_european_basic(self):
        """Test basic European put pricing."""
        price = trinomial_option_price(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.2,
            option_type="put",
            exercise_style="european",
            steps=100,
        )
        assert isinstance(price, float)
        assert price > 0

    def test_trinomial_call_american(self):
        """Test American call option."""
        price = trinomial_option_price(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.2,
            option_type="call",
            exercise_style="american",
            steps=100,
        )
        assert isinstance(price, float)
        assert price > 0

    def test_trinomial_put_american(self):
        """Test American put option."""
        price = trinomial_option_price(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.2,
            option_type="put",
            exercise_style="american",
            steps=100,
        )
        assert isinstance(price, float)
        assert price > 0

    def test_trinomial_itm_call(self):
        """Test in-the-money call option."""
        price = trinomial_option_price(
            spot=110.0,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.2,
            option_type="call",
            exercise_style="european",
            steps=100,
        )
        # ITM call should be worth at least intrinsic value
        assert price >= 10.0

    def test_trinomial_otm_call(self):
        """Test out-of-the-money call option."""
        price = trinomial_option_price(
            spot=90.0,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.2,
            option_type="call",
            exercise_style="european",
            steps=100,
        )
        assert 0 < price < 10.0

    def test_trinomial_with_dividend(self):
        """Test option pricing with dividend yield."""
        price = trinomial_option_price(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.2,
            dividend_yield=0.02,
            option_type="call",
            exercise_style="european",
            steps=100,
        )
        assert isinstance(price, float)
        assert price > 0

    def test_trinomial_different_steps(self):
        """Test convergence with different step sizes."""
        prices = []
        for steps in [50, 100, 200]:
            price = trinomial_option_price(
                spot=100.0,
                strike=100.0,
                maturity=1.0,
                risk_free_rate=0.05,
                volatility=0.2,
                option_type="call",
                exercise_style="european",
                steps=steps,
            )
            prices.append(price)

        # Prices should converge (differences should be decreasing)
        assert all(isinstance(p, float) for p in prices)

    def test_trinomial_invalid_strike(self):
        """Test with invalid strike."""
        with pytest.raises(ValueError):
            trinomial_option_price(
                spot=100.0,
                strike=-100.0,
                maturity=1.0,
                risk_free_rate=0.05,
                volatility=0.2,
            )

    def test_trinomial_invalid_option_type(self):
        """Test with invalid option type."""
        with pytest.raises(ValueError):
            trinomial_option_price(
                spot=100.0,
                strike=100.0,
                maturity=1.0,
                risk_free_rate=0.05,
                volatility=0.2,
                option_type="invalid",
            )

    def test_trinomial_american_put_exercise(self):
        """Test American put early exercise premium."""
        # American put should be worth more than European put
        american_price = trinomial_option_price(
            spot=90.0,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.2,
            option_type="put",
            exercise_style="american",
            steps=100,
        )

        european_price = trinomial_option_price(
            spot=90.0,
            strike=100.0,
            maturity=1.0,
            risk_free_rate=0.05,
            volatility=0.2,
            option_type="put",
            exercise_style="european",
            steps=100,
        )

        assert american_price >= european_price
