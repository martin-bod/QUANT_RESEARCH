
import numpy as np


def calculate_conversion_ratio(
    face_value: float,
    conversion_price: float,
) -> float:
    """
    Calculate the initial conversion ratio.

    Conversion Ratio = Face Value / Conversion Price.
    """

    parameters = {
        "face_value": face_value,
        "conversion_price": conversion_price,
    }

    for name, value in parameters.items():
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number.")

    if face_value <= 0:
        raise ValueError("Face value must be strictly positive.")

    if conversion_price <= 0:
        raise ValueError("Conversion price must be strictly positive.")

    return float(face_value / conversion_price)


def adjust_conversion_ratio_for_dividend(
    conversion_ratio: float,
    spot_before_dividend: float,
    dividend_per_share: float,
    protection_factor: float = 1.0,
) -> float:
    """
    Adjust the conversion ratio for a protected cash dividend.

    Simplified anti-dilution adjustment:

    CR_new = CR_old * S / (S - protection_factor * D)

    Parameters
    ----------
    conversion_ratio : float
        Conversion ratio before adjustment.
    spot_before_dividend : float
        Share price immediately before the ex-dividend date.
    dividend_per_share : float
        Cash dividend per share.
    protection_factor : float
        Fraction of the dividend protected by the bond terms.
        1.0 means full protection; 0.0 means no protection.

    Returns
    -------
    float
        Adjusted conversion ratio.
    """

    parameters = {
        "conversion_ratio": conversion_ratio,
        "spot_before_dividend": spot_before_dividend,
        "dividend_per_share": dividend_per_share,
        "protection_factor": protection_factor,
    }

    for name, value in parameters.items():
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number.")

    if conversion_ratio <= 0:
        raise ValueError("Conversion ratio must be strictly positive.")

    if spot_before_dividend <= 0:
        raise ValueError("Spot price must be strictly positive.")

    if dividend_per_share < 0:
        raise ValueError("Dividend cannot be negative.")

    if not 0 <= protection_factor <= 1:
        raise ValueError("Protection factor must be between 0 and 1.")

    protected_dividend = (
        protection_factor * dividend_per_share
    )

    if protected_dividend >= spot_before_dividend:
        raise ValueError(
            "Protected dividend must be smaller than the spot price."
        )

    adjusted_ratio = (
        conversion_ratio
        * spot_before_dividend
        / (spot_before_dividend - protected_dividend)
    )

    return float(adjusted_ratio)


def adjust_conversion_price_for_dividend(
    conversion_price: float,
    spot_before_dividend: float,
    dividend_per_share: float,
    protection_factor: float = 1.0,
) -> float:
    """
    Adjust the conversion price for a protected cash dividend.
    """

    parameters = {
        "conversion_price": conversion_price,
        "spot_before_dividend": spot_before_dividend,
        "dividend_per_share": dividend_per_share,
        "protection_factor": protection_factor,
    }

    for name, value in parameters.items():
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number.")

    if conversion_price <= 0:
        raise ValueError("Conversion price must be strictly positive.")

    if spot_before_dividend <= 0:
        raise ValueError("Spot price must be strictly positive.")

    if dividend_per_share < 0:
        raise ValueError("Dividend cannot be negative.")

    if not 0 <= protection_factor <= 1:
        raise ValueError("Protection factor must be between 0 and 1.")

    protected_dividend = (
        protection_factor * dividend_per_share
    )

    if protected_dividend >= spot_before_dividend:
        raise ValueError(
            "Protected dividend must be smaller than the spot price."
        )

    adjusted_price = (
        conversion_price
        * (spot_before_dividend - protected_dividend)
        / spot_before_dividend
    )

    return float(adjusted_price)
