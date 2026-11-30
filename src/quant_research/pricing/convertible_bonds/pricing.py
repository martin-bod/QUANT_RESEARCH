
import numpy as np

from quant_research.pricing.vanilla.black_scholes import (
    black_scholes_price,
)

from quant_research.pricing.convertible_bonds.bond import (
    price_fixed_rate_bond,
)


def price_convertible_bond(
    spot: float,
    face_value: float,
    coupon_rate: float,
    maturity: float,
    risk_free_rate: float,
    credit_spread: float,
    volatility: float,
    conversion_ratio: float,
    dividend_yield: float = 0.0,
    coupon_frequency: int = 1,
    option_type: str = "call",
) -> dict[str, float]:
    """
    Price a simplified convertible bond.

    Model:
        Convertible Bond = Straight Bond + Conversion Option

    The conversion option is represented by a Black-Scholes call.

    The conversion ratio must already include any contractual
    anti-dilution adjustments for protected dividends.

    Dividend yield represents dividends that are NOT protected
    by a conversion ratio adjustment.

    Returns
    -------
    dict[str, float]
        Bond value, conversion option value and total CB value.
    """

    parameters = {
        "spot": spot,
        "face_value": face_value,
        "coupon_rate": coupon_rate,
        "maturity": maturity,
        "risk_free_rate": risk_free_rate,
        "credit_spread": credit_spread,
        "volatility": volatility,
        "conversion_ratio": conversion_ratio,
        "dividend_yield": dividend_yield,
    }

    for name, value in parameters.items():
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number.")

    if spot <= 0:
        raise ValueError("Spot price must be strictly positive.")

    if face_value <= 0:
        raise ValueError("Face value must be strictly positive.")

    if coupon_rate < 0:
        raise ValueError("Coupon rate cannot be negative.")

    if maturity <= 0:
        raise ValueError("Maturity must be strictly positive.")

    if credit_spread < 0:
        raise ValueError("Credit spread cannot be negative.")

    if volatility < 0:
        raise ValueError("Volatility cannot be negative.")

    if conversion_ratio <= 0:
        raise ValueError("Conversion ratio must be strictly positive.")

    if dividend_yield < 0:
        raise ValueError("Dividend yield cannot be negative.")

    if not isinstance(option_type, str):
        raise ValueError("Option type must be 'call'.")

    if option_type.lower() != "call":
        raise ValueError(
            "A convertible bond conversion option must be a call."
        )

    # Conversion price implied by the conversion ratio
    conversion_price = face_value / conversion_ratio

    # Straight bond component
    bond_value = price_fixed_rate_bond(
        face_value=face_value,
        coupon_rate=coupon_rate,
        maturity=maturity,
        risk_free_rate=risk_free_rate,
        credit_spread=credit_spread,
        coupon_frequency=coupon_frequency,
    )

    # Conversion option component
    conversion_option_per_share = black_scholes_price(
        spot=spot,
        strike=conversion_price,
        maturity=maturity,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        dividend_yield=dividend_yield,
        option_type="call",
    )

    conversion_option_value = (
        conversion_ratio * conversion_option_per_share
    )

    # Total convertible bond value
    convertible_bond_value = (
        bond_value + conversion_option_value
    )

    return {
        "bond_value": float(bond_value),
        "conversion_price": float(conversion_price),
        "conversion_ratio": float(conversion_ratio),
        "conversion_option_value": float(conversion_option_value),
        "convertible_bond_value": float(convertible_bond_value),
    }
