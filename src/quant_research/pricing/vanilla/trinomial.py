
import numpy as np

from quant_research.pricing.engines.trinomial_tree import (
    build_trinomial_tree,
)


def trinomial_option_price(
    spot: float,
    strike: float,
    maturity: float,
    risk_free_rate: float,
    volatility: float,
    option_type: str = "call",
    exercise_style: str = "european",
    dividend_yield: float = 0.0,
    steps: int = 500,
) -> float:
    """
    Price a European or American vanilla option
    using a Kamrad-Ritchken trinomial tree.

    Parameters
    ----------
    spot : float
        Current underlying price.
    strike : float
        Option strike.
    maturity : float
        Time to maturity in years.
    risk_free_rate : float
        Continuously compounded risk-free rate.
    volatility : float
        Annualized volatility.
    option_type : str
        "call" or "put".
    exercise_style : str
        "european" or "american".
    dividend_yield : float
        Continuous dividend yield.
    steps : int
        Number of trinomial time steps.

    Returns
    -------
    float
        Theoretical option price.
    """

    if (
        isinstance(strike, (bool, np.bool_))
        or not isinstance(
            strike,
            (int, float, np.integer, np.floating),
        )
        or not np.isfinite(strike)
    ):
        raise ValueError("Strike must be a finite number.")

    if strike <= 0:
        raise ValueError("Strike must be strictly positive.")

    if not isinstance(option_type, str):
        raise ValueError("Option type must be 'call' or 'put'.")

    if option_type.lower() not in {"call", "put"}:
        raise ValueError("Option type must be 'call' or 'put'.")

    if not isinstance(exercise_style, str):
        raise ValueError(
            "Exercise style must be 'european' or 'american'."
        )

    if exercise_style.lower() not in {"european", "american"}:
        raise ValueError(
            "Exercise style must be 'european' or 'american'."
        )

    option_type = option_type.lower()
    exercise_style = exercise_style.lower()

    tree = build_trinomial_tree(
        spot=spot,
        maturity=maturity,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        dividend_yield=dividend_yield,
        steps=steps,
    )

    # Terminal stock prices: 2*steps + 1 nodes, lowest to highest.
    terminal_prices = tree.stock_prices_at_step(steps)

    if option_type == "call":
        option_values = np.maximum(terminal_prices - strike, 0.0)
    else:
        option_values = np.maximum(strike - terminal_prices, 0.0)

    # Backward induction.
    #
    # At `step`, node j (j = -step, ..., step) has array position
    # i = j + step. Its three successors at step+1 (down, mid, up)
    # sit at positions i, i+1, i+2 of the step+1 array (which has
    # 2*step+3 entries), since position there is j' + (step+1).
    for step in range(steps - 1, -1, -1):
        continuation_values = tree.discount_factor * (
            tree.probability_down * option_values[:-2]
            + tree.probability_middle * option_values[1:-1]
            + tree.probability_up * option_values[2:]
        )

        if exercise_style == "american":
            current_prices = tree.stock_prices_at_step(step)

            if option_type == "call":
                exercise_values = np.maximum(
                    current_prices - strike,
                    0.0,
                )
            else:
                exercise_values = np.maximum(
                    strike - current_prices,
                    0.0,
                )

            option_values = np.maximum(
                continuation_values,
                exercise_values,
            )
        else:
            option_values = continuation_values

    return float(option_values[0])
