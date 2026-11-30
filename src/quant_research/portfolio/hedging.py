
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from quant_research.pricing.convertible_bonds.greeks import (
    convertible_bond_greeks,
)


def _validate_positive_finite(name: str, value: float) -> None:
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite.")


def _validate_non_negative_finite(name: str, value: float) -> None:
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be non-negative and finite.")


def _get_tree_steps(
    parameters: dict[str, Any],
    remaining_maturity: float,
    initial_maturity: float,
    steps_key: str,
    coupon_frequency_key: str,
) -> None:
    """
    Scale the number of tree steps with remaining maturity.

    When coupon frequency is available, keep the number of steps
    divisible by it. This is a numerical approximation, not an
    exact representation of the remaining contractual coupon dates.
    """
    if steps_key not in parameters:
        return

    original_steps = parameters[steps_key]

    if not isinstance(original_steps, int) or original_steps <= 0:
        raise ValueError(f"{steps_key} must be a positive integer.")

    scaled_steps = max(
        1,
        int(round(original_steps * remaining_maturity / initial_maturity)),
    )

    frequency = parameters.get(coupon_frequency_key, 1)

    if not isinstance(frequency, int) or frequency <= 0:
        raise ValueError(
            f"{coupon_frequency_key} must be a positive integer."
        )

    if scaled_steps < frequency:
        scaled_steps = frequency
    else:
        scaled_steps = max(
            frequency,
            round(scaled_steps / frequency) * frequency,
        )

    parameters[steps_key] = scaled_steps


def simulate_dynamic_delta_hedge(
    cb_parameters: dict[str, Any],
    spot_path: Sequence[float],
    dt_years: float,
    number_of_bonds: float = 1.0,
    transaction_cost_bps: float = 0.0,
    stock_borrow_rate: float = 0.0,
    maturity_key: str = "maturity",
    spot_key: str = "spot",
    steps_key: str = "steps",
    coupon_frequency_key: str = "coupon_frequency",
    liquidate_at_end: bool = True,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """
    Simulate a dynamically delta-hedged convertible bond position.

    Parameters
    ----------
    cb_parameters:
        Parameters accepted by convertible_bond_greeks().
        Must contain at least the spot and maturity fields.

    spot_path:
        Sequence of underlying stock prices, including the initial spot.
        Each value represents one simulation date.

    dt_years:
        Time between two consecutive observations, expressed in years.
        Example: 1 / 252 for daily observations.

    number_of_bonds:
        Number of convertible bonds held.

    transaction_cost_bps:
        Transaction cost in basis points of the traded stock notional.
        Example: 2 means 2 bps = 0.02%.

    stock_borrow_rate:
        Annual stock borrow fee, expressed as a decimal.
        Example: 0.03 means 3% per year.

    maturity_key, spot_key, steps_key, coupon_frequency_key:
        Names of the corresponding parameters in cb_parameters.

    liquidate_at_end:
        If True, close the stock hedge at the final observation and
        include the associated transaction cost.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, float]]
        Detailed period-by-period results and aggregate statistics.

    Notes
    -----
    This is a simplified mark-to-market simulation.

    It excludes coupon cash flows, cash financing, dividends paid
    on the stock hedge, taxes, market impact and settlement effects.
    The volatility, risk-free rate and credit spread remain constant.
    """

    if not isinstance(cb_parameters, dict):
        raise TypeError("cb_parameters must be a dictionary.")

    if len(spot_path) < 2:
        raise ValueError("spot_path must contain at least two prices.")

    spots = np.asarray(spot_path, dtype=float)

    if not np.all(np.isfinite(spots)):
        raise ValueError("spot_path must contain only finite values.")

    if np.any(spots <= 0):
        raise ValueError("All spot prices must be strictly positive.")

    _validate_positive_finite("dt_years", dt_years)
    _validate_positive_finite("number_of_bonds", number_of_bonds)
    _validate_non_negative_finite(
        "transaction_cost_bps", transaction_cost_bps
    )
    _validate_non_negative_finite(
        "stock_borrow_rate", stock_borrow_rate
    )

    if not isinstance(liquidate_at_end, bool):
        raise TypeError("liquidate_at_end must be a boolean.")

    if maturity_key not in cb_parameters:
        raise ValueError(
            f"Missing maturity parameter: '{maturity_key}'."
        )

    if spot_key not in cb_parameters:
        raise ValueError(f"Missing spot parameter: '{spot_key}'.")

    initial_maturity = float(cb_parameters[maturity_key])
    _validate_positive_finite("initial maturity", initial_maturity)

    total_elapsed_time = (len(spots) - 1) * dt_years

    if total_elapsed_time >= initial_maturity:
        raise ValueError(
            "The simulated horizon must be shorter than the CB maturity."
        )

    transaction_cost_rate = transaction_cost_bps / 10_000

    def value_cb(spot: float, elapsed_time: float) -> dict[str, float]:
        remaining_maturity = initial_maturity - elapsed_time

        parameters = dict(cb_parameters)
        parameters[spot_key] = float(spot)
        parameters[maturity_key] = float(remaining_maturity)

        _get_tree_steps(
            parameters=parameters,
            remaining_maturity=remaining_maturity,
            initial_maturity=initial_maturity,
            steps_key=steps_key,
            coupon_frequency_key=coupon_frequency_key,
        )

        result = convertible_bond_greeks(parameters)

        if "price" not in result or "delta" not in result:
            raise ValueError(
                "convertible_bond_greeks must return 'price' and 'delta'."
            )

        price = float(result["price"])
        delta = float(result["delta"])

        if not np.isfinite(price) or not np.isfinite(delta):
            raise ValueError("The CB model returned a non-finite value.")

        return {
            "price": price,
            "delta": delta,
            "remaining_maturity": remaining_maturity,
        }

    records: list[dict[str, float]] = []

    initial_valuation = value_cb(
        spot=float(spots[0]),
        elapsed_time=0.0,
    )

    initial_cb_value = initial_valuation["price"] * number_of_bonds
    initial_delta = initial_valuation["delta"] * number_of_bonds

    # Negative position means short stock.
    stock_position = -initial_delta

    # Charge the transaction cost required to open the initial hedge.
    initial_transaction_cost = (
        abs(stock_position)
        * float(spots[0])
        * transaction_cost_rate
)

    records.append(
        {
            "step": 0,
            "elapsed_time": 0.0,
            "remaining_maturity": initial_valuation["remaining_maturity"],
            "spot": float(spots[0]),
            "cb_price": initial_valuation["price"],
            "cb_position_value": initial_cb_value,
            "delta_per_bond": initial_valuation["delta"],
            "target_stock_position": stock_position,
            "stock_position": stock_position,
            "cb_pnl": 0.0,
            "stock_hedge_pnl": 0.0,
            "transaction_cost": initial_transaction_cost,
            "borrow_cost": 0.0,
            "net_pnl": -initial_transaction_cost,
            "cumulative_net_pnl": -initial_transaction_cost,
        }
    )

    cumulative_net_pnl = -initial_transaction_cost
    previous_cb_value = initial_cb_value
    previous_spot = float(spots[0])

    for step in range(1, len(spots)):
        elapsed_time = step * dt_years
        current_spot = float(spots[step])

        valuation = value_cb(
            spot=current_spot,
            elapsed_time=elapsed_time,
        )

        current_cb_value = valuation["price"] * number_of_bonds

        # Mark-to-market P&L before rebalancing the stock hedge.
        cb_pnl = current_cb_value - previous_cb_value
        stock_hedge_pnl = stock_position * (
            current_spot - previous_spot
        )

        # Recalculate the target hedge using the new CB delta.
        current_delta = valuation["delta"] * number_of_bonds
        target_stock_position = -current_delta

        traded_shares = target_stock_position - stock_position
        transaction_cost = (
            abs(traded_shares)
            * current_spot
            * transaction_cost_rate
        )

        # Borrow fees apply to the short stock position held
        # over the period, approximated using the previous spot.
        borrow_cost = (
            max(-stock_position, 0.0)
            * previous_spot
            * stock_borrow_rate
            * dt_years
        )

        net_pnl = (
            cb_pnl
            + stock_hedge_pnl
            - transaction_cost
            - borrow_cost
        )

        cumulative_net_pnl += net_pnl

        # The new hedge is held from this observation onward.
        stock_position = target_stock_position

        # Optionally close the hedge at the end of the simulation.
        if liquidate_at_end and step == len(spots) - 1:
            liquidation_cost = (
                abs(stock_position)
                * current_spot
                * transaction_cost_rate
            )
            transaction_cost += liquidation_cost
            net_pnl -= liquidation_cost
            cumulative_net_pnl -= liquidation_cost
            stock_position = 0.0

        records.append(
            {
                "step": step,
                "elapsed_time": elapsed_time,
                "remaining_maturity": valuation["remaining_maturity"],
                "spot": current_spot,
                "cb_price": valuation["price"],
                "cb_position_value": current_cb_value,
                "delta_per_bond": valuation["delta"],
                "target_stock_position": target_stock_position,
                "stock_position": stock_position,
                "cb_pnl": cb_pnl,
                "stock_hedge_pnl": stock_hedge_pnl,
                "transaction_cost": transaction_cost,
                "borrow_cost": borrow_cost,
                "net_pnl": net_pnl,
                "cumulative_net_pnl": cumulative_net_pnl,
            }
        )

        previous_cb_value = current_cb_value
        previous_spot = current_spot

    results = pd.DataFrame(records)

    summary = {
        "number_of_bonds": float(number_of_bonds),
        "initial_cb_value": float(initial_cb_value),
        "final_cb_value": float(results["cb_position_value"].iloc[-1]),
        "total_cb_pnl": float(results["cb_pnl"].sum()),
        "total_stock_hedge_pnl": float(
            results["stock_hedge_pnl"].sum()
        ),
        "total_transaction_cost": float(
            results["transaction_cost"].sum()
        ),
        "total_borrow_cost": float(results["borrow_cost"].sum()),
        "total_net_pnl": float(cumulative_net_pnl),
        "total_rehedging_turnover": float(
        abs(results["target_stock_position"].iloc[0])
        * results["spot"].iloc[0]
        + (
            results["target_stock_position"].diff().abs()
            * results["spot"]
        ).fillna(0.0).sum()
        + (
            abs(results["target_stock_position"].iloc[-1])
            * results["spot"].iloc[-1]
            if liquidate_at_end
            else 0.0
        )
),
    }

    return results, summary