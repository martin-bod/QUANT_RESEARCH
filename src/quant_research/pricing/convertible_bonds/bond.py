
import numpy as np


def price_fixed_rate_bond(
    face_value: float,
    coupon_rate: float,
    maturity: float,
    risk_free_rate: float,
    credit_spread: float = 0.0,
    coupon_frequency: int = 1,
) -> float:
    """
    Price a fixed-rate bond using continuous discounting.

    Parameters
    ----------
    face_value : float
        Bond nominal value.
    coupon_rate : float
        Annual coupon rate (e.g. 0.05 for 5%).
    maturity : float
        Time to maturity in years.
    risk_free_rate : float
        Continuously compounded risk-free rate.
    credit_spread : float
        Constant issuer credit spread.
    coupon_frequency : int
        Number of coupon payments per year.

    Returns
    -------
    float
        Theoretical bond price.
    """

    parameters = {
        "face_value": face_value,
        "coupon_rate": coupon_rate,
        "maturity": maturity,
        "risk_free_rate": risk_free_rate,
        "credit_spread": credit_spread,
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

    if coupon_rate < 0:
        raise ValueError("Coupon rate cannot be negative.")

    if maturity <= 0:
        raise ValueError("Maturity must be strictly positive.")

    if credit_spread < 0:
        raise ValueError("Credit spread cannot be negative.")

    if (
        isinstance(coupon_frequency, (bool, np.bool_))
        or not isinstance(coupon_frequency, (int, np.integer))
        or coupon_frequency <= 0
    ):
        raise ValueError("Coupon frequency must be a positive integer.")

    # Require an integer number of coupon periods.
    number_of_periods = maturity * coupon_frequency

    if not np.isclose(number_of_periods, round(number_of_periods)):
        raise ValueError(
            "Maturity must correspond to a whole number of coupon periods."
        )

    number_of_periods = int(round(number_of_periods))

    # Discount rate
    discount_rate = risk_free_rate + credit_spread

    # Coupon per period
    coupon_payment = (
        face_value * coupon_rate / coupon_frequency
    )

    # Coupon payment dates
    payment_times = (
        np.arange(1, number_of_periods + 1) / coupon_frequency
    )

    # Discount factors
    discount_factors = np.exp(
        -discount_rate * payment_times
    )

    # Present value of coupons
    coupon_pv = np.sum(
        coupon_payment * discount_factors
    )

    # Present value of principal
    principal_pv = (
        face_value
        * np.exp(-discount_rate * maturity)
    )

    return float(coupon_pv + principal_pv)
