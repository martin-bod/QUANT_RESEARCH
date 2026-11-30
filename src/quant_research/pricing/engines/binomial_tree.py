
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CRRBinomialTree:
    """
    Cox-Ross-Rubinstein recombining binomial tree.

    The tree describes the evolution of an underlying asset
    under a risk-neutral probability measure.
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
    probability_down: float

    discount_factor: float

    def stock_prices_at_step(self, step: int) -> np.ndarray:
        """
        Return all underlying prices at a given tree step.

        The returned array contains step + 1 prices,
        ordered from the lowest to the highest.
        """

        if (
            isinstance(step, (bool, np.bool_))
            or not isinstance(step, (int, np.integer))
        ):
            raise ValueError("Step must be an integer.")

        if not 0 <= step <= self.steps:
            raise ValueError("Step must be between 0 and tree steps.")

        up_moves = np.arange(step + 1)
        down_moves = step - up_moves

        return (
            self.spot
            * self.up_factor**up_moves
            * self.down_factor**down_moves
        )


def build_crr_tree(
    spot: float,
    maturity: float,
    risk_free_rate: float,
    volatility: float,
    steps: int,
    dividend_yield: float = 0.0,
) -> CRRBinomialTree:
    """
    Build a Cox-Ross-Rubinstein binomial tree.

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
    CRRBinomialTree
        Tree parameters and underlying price lattice.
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

    up_factor = np.exp(volatility * np.sqrt(dt))
    down_factor = 1.0 / up_factor

    growth_factor = np.exp(
        (risk_free_rate - dividend_yield) * dt
    )

    probability_up = (
        growth_factor - down_factor
    ) / (
        up_factor - down_factor
    )

    if not 0.0 <= probability_up <= 1.0:
        raise ValueError(
            "Invalid risk-neutral probability. "
            "Increase the number of steps or review the inputs."
        )

    probability_down = 1.0 - probability_up

    discount_factor = np.exp(-risk_free_rate * dt)

    return CRRBinomialTree(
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
        probability_down=float(probability_down),
        discount_factor=float(discount_factor),
    )
