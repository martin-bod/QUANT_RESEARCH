import numpy as np

from quant_research.pricing.convertible_bonds.binomial import (
    price_convertible_bond_binomial,
)
from quant_research.pricing.convertible_bonds.greeks import (
    convertible_bond_greeks,
)


def _validate_finite(name: str, value: float) -> None:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(
            value,
            (int, float, np.integer, np.floating),
        )
        or not np.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number.")


def _validate_number_of_bonds(number_of_bonds: float) -> None:
    _validate_finite("number_of_bonds", number_of_bonds)

    if number_of_bonds <= 0:
        raise ValueError("Number of bonds must be strictly positive.")


def calculate_delta_hedge(
    cb_parameters: dict[str, float],
    number_of_bonds: float = 1.0,
) -> dict[str, float]:
    """
    Calculate the stock position required to delta-hedge
    a convertible bond position.

    Parameters
    ----------
    cb_parameters:
        Parameters accepted by convertible_bond_greeks().
    number_of_bonds:
        Number of convertible bonds held long.

    Returns
    -------
    dict
        Convertible bond exposure and corresponding stock hedge.

    Convention
    ----------
    A negative stock position represents a short position.
    """

    _validate_number_of_bonds(number_of_bonds)

    greeks = convertible_bond_greeks(**cb_parameters)

    delta_per_bond = greeks["delta"]
    total_delta = delta_per_bond * number_of_bonds

    stock_position = -total_delta
    spot = cb_parameters["spot"]

    return {
        "number_of_bonds": float(number_of_bonds),
        "cb_price_per_bond": float(greeks["price"]),
        "delta_per_bond": float(delta_per_bond),
        "total_delta": float(total_delta),
        "stock_position": float(stock_position),
        "stock_hedge_market_value": float(stock_position * spot),
        "residual_delta": float(total_delta + stock_position),
    }


def simulate_delta_hedge_pnl(
    cb_parameters: dict[str, float],
    spot_change: float,
    volatility_change: float = 0.0,
    number_of_bonds: float = 1.0,
) -> dict[str, float]:
    """
    Simulate the P&L of a long convertible bond position
    hedged with a static short stock position.

    The convertible bond is repriced after the market shocks.

    The stock hedge is kept unchanged during the simulation.

    P&L attribution uses a second-order approximation:
        Delta P&L = Delta * dS
        Gamma P&L = 0.5 * Gamma * dS²
        Vega P&L = Vega * dVol

    Rates, credit spread, dividends and all other parameters
    are held constant.

    No financing, borrow fees, transaction costs, coupons
    received during the horizon or rehedging are included.
    """

    _validate_finite("spot_change", spot_change)
    _validate_finite("volatility_change", volatility_change)
    _validate_number_of_bonds(number_of_bonds)

    initial_spot = cb_parameters["spot"]
    initial_volatility = cb_parameters["volatility"]

    shocked_spot = initial_spot + spot_change
    shocked_volatility = initial_volatility + volatility_change

    if shocked_spot <= 0:
        raise ValueError("Shocked spot must be strictly positive.")

    if shocked_volatility <= 0:
        raise ValueError(
            "Shocked volatility must be strictly positive."
        )

    # Initial convertible bond price and Greeks
    initial_greeks = convertible_bond_greeks(**cb_parameters)

    initial_price = initial_greeks["price"]
    delta = initial_greeks["delta"]
    gamma = initial_greeks["gamma"]
    vega = initial_greeks["vega"]

    # Initial static stock hedge
    stock_position = -delta * number_of_bonds

    # Reprice the convertible bond after the shocks
    shocked_parameters = cb_parameters.copy()
    shocked_parameters["spot"] = shocked_spot
    shocked_parameters["volatility"] = shocked_volatility

    shocked_result = price_convertible_bond_binomial(
        **shocked_parameters
    )

    shocked_price = shocked_result["convertible_bond_value"]

    # Exact model P&L
    cb_pnl = (
        shocked_price - initial_price
    ) * number_of_bonds

    # P&L of the static stock hedge
    stock_hedge_pnl = stock_position * spot_change

    total_hedged_pnl = cb_pnl + stock_hedge_pnl

    # Second-order Greek P&L attribution
    delta_pnl = (
        delta * spot_change * number_of_bonds
    )

    gamma_pnl = (
        0.5 * gamma * spot_change**2 * number_of_bonds
    )

    vega_pnl = (
        vega * volatility_change * number_of_bonds
    )

    approximated_cb_pnl = delta_pnl + gamma_pnl + vega_pnl

    approximated_hedged_pnl = (
        approximated_cb_pnl + stock_hedge_pnl
    )

    return {
        "initial_cb_price": float(initial_price),
        "shocked_cb_price": float(shocked_price),
        "number_of_bonds": float(number_of_bonds),
        "initial_stock_position": float(stock_position),
        "spot_change": float(spot_change),
        "volatility_change": float(volatility_change),
        "cb_pnl": float(cb_pnl),
        "stock_hedge_pnl": float(stock_hedge_pnl),
        "total_hedged_pnl": float(total_hedged_pnl),
        "delta_pnl": float(delta_pnl),
        "gamma_pnl": float(gamma_pnl),
        "vega_pnl": float(vega_pnl),
        "approximated_cb_pnl": float(approximated_cb_pnl),
        "approximated_hedged_pnl": float(
            approximated_hedged_pnl
        ),
        "attribution_residual": float(
            total_hedged_pnl - approximated_hedged_pnl
        ),
    }
