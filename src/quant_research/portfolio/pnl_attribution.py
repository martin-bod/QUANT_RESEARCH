from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def _validate_finite(name: str, value: float) -> None:
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite.")


def _validate_non_negative(name: str, value: float) -> None:
    _validate_finite(name, value)

    if value < 0:
        raise ValueError(f"{name} must be non-negative.")


def _validate_positive(name: str, value: float) -> None:
    _validate_finite(name, value)

    if value <= 0:
        raise ValueError(f"{name} must be positive.")


def attribute_convertible_bond_pnl(
    initial_price: float,
    shocked_price: float,
    initial_greeks: Mapping[str, float],
    initial_spot: float,
    spot_change: float = 0.0,
    volatility_change: float = 0.0,
    rate_change: float = 0.0,
    credit_spread_change: float = 0.0,
    dt_years: float = 0.0,
    number_of_bonds: float = 1.0,
    theta_per_year: float | None = None,
    initial_stock_position: float | None = None,
    final_stock_position: float | None = None,
    transaction_cost_bps: float = 0.0,
    stock_borrow_rate: float = 0.0,
) -> dict[str, float | bool]:
    """
    Attribute the P&L of a convertible bond and its stock hedge.

    The function compares the exact CB mark-to-market P&L with a
    first- and second-order Greek approximation.

    Greek conventions
    -----------------
    delta:
        Price change per 1.00 unit change in the underlying spot.

    gamma:
        Second derivative of CB price with respect to spot.

    vega:
        Price change per 1.00 absolute change in volatility.

    rho:
        Price change per 1.00 absolute change in the risk-free rate.

    cs01:
        Signed price change for a +1 basis point credit spread move.

    theta_per_year:
        Price change per year of elapsed time. Usually negative.

    All Greeks are expressed per one convertible bond.

    Notes
    -----
    - The exact CB P&L is shocked_price - initial_price.
    - The Greek approximation uses initial Greeks.
    - The stock hedge P&L uses the initial stock position.
    - Transaction costs are charged on the change in stock position.
    - Borrow costs are approximated using the initial short position.
    - Coupons, dividends, financing and cash interest are excluded.
    """

    _validate_positive("initial_price", initial_price)
    _validate_finite("shocked_price", shocked_price)
    _validate_positive("initial_spot", initial_spot)
    _validate_positive("number_of_bonds", number_of_bonds)

    _validate_finite("spot_change", spot_change)
    _validate_finite("volatility_change", volatility_change)
    _validate_finite("rate_change", rate_change)
    _validate_finite("credit_spread_change", credit_spread_change)

    _validate_non_negative("dt_years", dt_years)
    _validate_non_negative("transaction_cost_bps", transaction_cost_bps)
    _validate_non_negative("stock_borrow_rate", stock_borrow_rate)

    shocked_spot = initial_spot + spot_change

    _validate_positive("shocked_spot", shocked_spot)

    required_greeks = ("delta", "gamma", "vega", "rho", "cs01")

    for greek_name in required_greeks:
        if greek_name not in initial_greeks:
            raise ValueError(
                f"Missing required Greek: '{greek_name}'."
            )

        _validate_finite(
            greek_name,
            float(initial_greeks[greek_name]),
        )

    if theta_per_year is None:
        theta = 0.0
        theta_available = False
    else:
        _validate_finite("theta_per_year", theta_per_year)
        theta = float(theta_per_year)
        theta_available = True

    delta = float(initial_greeks["delta"])
    gamma = float(initial_greeks["gamma"])
    vega = float(initial_greeks["vega"])
    rho = float(initial_greeks["rho"])
    cs01 = float(initial_greeks["cs01"])

    # Initial hedge: short the CB's total Delta.
    if initial_stock_position is None:
        initial_stock_position = -delta * number_of_bonds
    else:
        _validate_finite(
            "initial_stock_position",
            initial_stock_position,
        )

    if final_stock_position is not None:
        _validate_finite(
            "final_stock_position",
            final_stock_position,
        )

    # Exact convertible bond P&L.
    cb_pnl_per_bond = shocked_price - initial_price
    exact_cb_pnl = cb_pnl_per_bond * number_of_bonds

    # Greek-based CB P&L attribution.
    delta_pnl = delta * spot_change * number_of_bonds

    gamma_pnl = (
        0.5
        * gamma
        * spot_change**2
        * number_of_bonds
    )

    vega_pnl = (
        vega
        * volatility_change
        * number_of_bonds
    )

    theta_pnl = (
        theta
        * dt_years
        * number_of_bonds
    )

    rho_pnl = (
        rho
        * rate_change
        * number_of_bonds
    )

    # CS01 is the signed price change for a +1 bp spread move.
    cs01_pnl = (
        cs01
        * (credit_spread_change / 0.0001)
        * number_of_bonds
    )

    explained_cb_pnl = (
        delta_pnl
        + gamma_pnl
        + vega_pnl
        + theta_pnl
        + rho_pnl
        + cs01_pnl
    )

    residual_pnl = exact_cb_pnl - explained_cb_pnl

    # P&L generated by the initial stock hedge.
    stock_hedge_pnl = (
        initial_stock_position * spot_change
    )

    # Rehedging turnover and transaction costs.
    if final_stock_position is None:
        rehedging_turnover = 0.0
    else:
        rehedging_turnover = (
            abs(final_stock_position - initial_stock_position)
            * shocked_spot
        )

    transaction_cost = (
        rehedging_turnover
        * transaction_cost_bps
        / 10_000
    )

    # Approximate borrow fee on the initial short position.
    borrow_cost = (
        max(-initial_stock_position, 0.0)
        * initial_spot
        * stock_borrow_rate
        * dt_years
    )

    exact_hedged_pnl = (
        exact_cb_pnl
        + stock_hedge_pnl
        - transaction_cost
        - borrow_cost
    )

    explained_hedged_pnl = (
        explained_cb_pnl
        + stock_hedge_pnl
        - transaction_cost
        - borrow_cost
    )

    hedged_residual_pnl = (
        exact_hedged_pnl - explained_hedged_pnl
    )

    return {
        "initial_cb_price": float(initial_price),
        "shocked_cb_price": float(shocked_price),
        "number_of_bonds": float(number_of_bonds),

        "initial_spot": float(initial_spot),
        "shocked_spot": float(shocked_spot),

        "initial_stock_position": float(initial_stock_position),
        "final_stock_position": (
            float(final_stock_position)
            if final_stock_position is not None
            else float(initial_stock_position)
        ),

        "exact_cb_pnl": float(exact_cb_pnl),

        "delta_pnl": float(delta_pnl),
        "gamma_pnl": float(gamma_pnl),
        "vega_pnl": float(vega_pnl),
        "theta_pnl": float(theta_pnl),
        "rho_pnl": float(rho_pnl),
        "cs01_pnl": float(cs01_pnl),

        "explained_cb_pnl": float(explained_cb_pnl),
        "residual_pnl": float(residual_pnl),
        "theta_available": theta_available,

        "stock_hedge_pnl": float(stock_hedge_pnl),
        "rehedging_turnover": float(rehedging_turnover),
        "transaction_cost": float(transaction_cost),
        "borrow_cost": float(borrow_cost),

        "exact_hedged_pnl": float(exact_hedged_pnl),
        "explained_hedged_pnl": float(explained_hedged_pnl),
        "hedged_residual_pnl": float(hedged_residual_pnl),
    }

