
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TrinomialTree:
    """
    Trinomial recombining tree for option pricing.

    Uses the Kamrad-Ritchken (1991) parametrization with
    spacing parameter lambda = sqrt(3), the standard choice
    that guarantees valid (non-negative) probabilities and
    efficient convergence to the Black-Scholes price.

    At each step, the log-price can move up, stay (middle)
    or move down by +/- lambda * volatility * sqrt(dt). The
    resulting lattice recombines perfectly, with 2*step + 1
    nodes at step `step`.
    """

    spot: float
    maturity: float
    steps: int
    risk_free_rate: float
    dividend_yield: float
    volatility: float

    dt: float
    up_factor: float
    down_factor: float
    probability_up: float
    probability_middle: float
    probability_down: float

    discount_factor: float

    def stock_prices_at_step(self, step: int) -> np.ndarray:
        """
        Return all underlying prices at a given tree step.

        The returned array contains 2*step + 1 prices,
        ordered from the lowest to the highest. Node j
        (j = -step, ..., step) has price spot * up_factor**j.
        """

        if (
            isinstance(step, (bool, np.bool_))
            or not isinstance(step, (int, np.integer))
        ):
            raise ValueError("Step must be an integer.")

        if not 0 <= step <= self.steps:
            raise ValueError("Step must be between 0 and tree steps.")

        exponents = np.arange(-step, step + 1)

        return self.spot * self.up_factor**exponents


def build_trinomial_tree(
    spot: float,
    maturity: float,
    risk_free_rate: float,
    volatility: float,
    steps: int,
    dividend_yield: float = 0.0,
) -> TrinomialTree:
    """
    Build a trinomial tree for option pricing.

    Kamrad-Ritchken (1991) construction with lambda = sqrt(3):
    the up/down jump size in log-price is lambda * vol * sqrt(dt),
    and probabilities are derived by matching the first two moments
    of the risk-neutral log-price increment (drift and variance).

    This is the same spacing parameter (alpha = exp(vol * sqrt(3 * dt)))
    used in moment-matching forward trinomial trees, chosen because it
    keeps probabilities valid over a wide range of inputs and gives
    efficient, stable convergence to Black-Scholes.

    Parameters
    ----------
    spot : float
        Current underlying price.
    maturity : float
        Time to maturity in years.
    risk_free_rate : float
        Continuously compounded risk-free rate.
    volatility : float
        Annualized volatility.
    steps : int
        Number of time steps.
    dividend_yield : float
        Continuous dividend yield.

    Returns
    -------
    TrinomialTree
        Tree parameters and probabilities.
    """

    parameters = {
        "spot": spot,
        "maturity": maturity,
        "risk_free_rate": risk_free_rate,
        "volatility": volatility,
        "dividend_yield": dividend_yield,
    }

    for name, value in parameters.items():
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(
                value,
                (int, float, np.integer, np.floating),
            )
            or not np.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number.")

    if spot <= 0:
        raise ValueError("Spot must be strictly positive.")

    if maturity <= 0:
        raise ValueError("Maturity must be strictly positive.")

    if volatility <= 0:
        raise ValueError("Volatility must be strictly positive.")

    if (
        isinstance(steps, (bool, np.bool_))
        or not isinstance(steps, (int, np.integer))
        or steps <= 0
    ):
        raise ValueError("Steps must be a positive integer.")

    dt = maturity / steps

    # Spacing parameter: lambda = sqrt(3) (Kamrad-Ritchken optimal choice).
    lambda_param = np.sqrt(3.0)

    up_factor = np.exp(lambda_param * volatility * np.sqrt(dt))
    down_factor = 1.0 / up_factor

    # Risk-neutral drift of the log-price over one step.
    drift = (
        risk_free_rate - dividend_yield - 0.5 * volatility**2
    ) * dt

    # Moment-matching probabilities:
    #   p_u + p_m + p_d = 1
    #   (p_u - p_d) * lambda * vol * sqrt(dt) = drift
    #   (p_u + p_d) * (lambda * vol * sqrt(dt))**2 = vol**2 * dt
    half_spread = drift / (
        2.0 * lambda_param * volatility * np.sqrt(dt)
    )

    probability_up = 1.0 / (2.0 * lambda_param**2) + half_spread
    probability_down = 1.0 / (2.0 * lambda_param**2) - half_spread
    probability_middle = 1.0 - 1.0 / lambda_param**2

    if not (
        0.0 <= probability_up <= 1.0
        and 0.0 <= probability_middle <= 1.0
        and 0.0 <= probability_down <= 1.0
    ):
        raise ValueError(
            "Invalid risk-neutral probabilities. "
            "Increase the number of steps or review the inputs."
        )

    discount_factor = np.exp(-risk_free_rate * dt)

    return TrinomialTree(
        spot=float(spot),
        maturity=float(maturity),
        steps=int(steps),
        risk_free_rate=float(risk_free_rate),
        dividend_yield=float(dividend_yield),
        volatility=float(volatility),
        dt=float(dt),
        up_factor=float(up_factor),
        down_factor=float(down_factor),
        probability_up=float(probability_up),
        probability_middle=float(probability_middle),
        probability_down=float(probability_down),
        discount_factor=float(discount_factor),
    )
