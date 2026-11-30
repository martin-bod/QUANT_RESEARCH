import numpy as np

from quant_research.pricing.convertible_bonds.binomial import (
    price_convertible_bond_binomial,
)


def _validate_bump(name: str, value: float) -> None:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not np.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a finite positive number.")


def convertible_bond_greeks(
    spot: float,
    face_value: float,
    coupon_rate: float,
    maturity: float,
    risk_free_rate: float,
    credit_spread: float,
    volatility: float,
    conversion_ratio: float,
    dividend_yield: float = 0.0,
    coupon_frequency: int = 2,
    steps: int = 500,
    spot_bump: float = 0.01,
    volatility_bump: float = 0.01,
    rate_bump: float = 0.0001,
    credit_spread_bump: float = 0.0001,
) -> dict[str, float]:
    """
    Calculate convertible bond Greeks using finite differences.

    The underlying price is calculated with the current simplified
    binomial convertible bond model.

    Conventions
    -----------
    Delta:
        dV / dS

    Gamma:
        d²V / dS²

    Vega:
        dV / dσ, where volatility is expressed as a decimal.
        For example, 0.01 represents one volatility point.

    Rho:
        dV / dr, where rates are expressed as decimals.

    CS01:
        Change in convertible bond value for a +1 bp credit spread
        bump. It is signed and is generally negative.

    Notes
    -----
    Greeks are numerical approximations. Their stability depends
    on the bump sizes and the number of binomial tree steps.
    """

    _validate_bump("spot_bump", spot_bump)
    _validate_bump("volatility_bump", volatility_bump)
    _validate_bump("rate_bump", rate_bump)
    _validate_bump("credit_spread_bump", credit_spread_bump)

    if spot_bump >= spot:
        raise ValueError("spot_bump must be smaller than spot.")

    if volatility_bump >= volatility:
        raise ValueError(
            "volatility_bump must be smaller than volatility."
        )

    base_parameters = {
        "spot": spot,
        "face_value": face_value,
        "coupon_rate": coupon_rate,
        "maturity": maturity,
        "risk_free_rate": risk_free_rate,
        "credit_spread": credit_spread,
        "volatility": volatility,
        "conversion_ratio": conversion_ratio,
        "dividend_yield": dividend_yield,
        "coupon_frequency": coupon_frequency,
        "steps": steps,
    }

    def price(**overrides: float) -> float:
        parameters = base_parameters.copy()
        parameters.update(overrides)

        result = price_convertible_bond_binomial(**parameters)

        return result["convertible_bond_value"]

    base_price = price()

    # Delta and Gamma: spot sensitivity
    price_spot_up = price(spot=spot + spot_bump)
    price_spot_down = price(spot=spot - spot_bump)

    delta = (
        price_spot_up - price_spot_down
    ) / (2.0 * spot_bump)

    gamma = (
        price_spot_up - 2.0 * base_price + price_spot_down
    ) / (spot_bump**2)

    # Vega: volatility sensitivity
    price_vol_up = price(
        volatility=volatility + volatility_bump
    )
    price_vol_down = price(
        volatility=volatility - volatility_bump
    )

    vega = (
        price_vol_up - price_vol_down
    ) / (2.0 * volatility_bump)

    # Rho: risk-free rate sensitivity
    price_rate_up = price(
        risk_free_rate=risk_free_rate + rate_bump
    )
    price_rate_down = price(
        risk_free_rate=risk_free_rate - rate_bump
    )

    rho = (
        price_rate_up - price_rate_down
    ) / (2.0 * rate_bump)

    # CS01: signed price change for a +1 bp credit spread bump
    price_spread_up = price(
        credit_spread=credit_spread + credit_spread_bump
    )

    cs01 = price_spread_up - base_price

    return {
        "price": float(base_price),
        "delta": float(delta),
        "gamma": float(gamma),
        "vega": float(vega),
        "rho": float(rho),
        "cs01": float(cs01),
        "spot_bump": float(spot_bump),
        "volatility_bump": float(volatility_bump),
        "rate_bump": float(rate_bump),
        "credit_spread_bump": float(credit_spread_bump),
    }