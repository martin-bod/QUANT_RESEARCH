import numpy as np
from scipy.stats import norm


def black_scholes_price(
    spot: float,
    strike: float,
    maturity: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
    option_type: str = "call",
) -> float:
    """
    Calculate the Black-Scholes-Merton price of a European option.

    Parameters
    ----------
    spot : float
        Current underlying asset price.
    strike : float
        Option strike price.
    maturity : float
        Time to maturity in years.
    risk_free_rate : float
        Continuously compounded risk-free interest rate.
    volatility : float
        Annualized volatility.
    dividend_yield : float, optional
        Continuously compounded dividend yield. Default is 0.0.
    option_type : str, optional
        Option type: "call" or "put". Default is "call".

    Returns
    -------
    float
        Theoretical option price.
    """

    # Validate numerical inputs
    parameters = {
        "spot": spot,
        "strike": strike,
        "maturity": maturity,
        "risk_free_rate": risk_free_rate,
        "volatility": volatility,
        "dividend_yield": dividend_yield,
    }

    for name, value in parameters.items():
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number.")

    # Validate economic constraints
    if spot <= 0:
        raise ValueError("Spot price must be strictly positive.")

    if strike <= 0:
        raise ValueError("Strike price must be strictly positive.")

    if maturity < 0:
        raise ValueError("Maturity cannot be negative.")

    if volatility < 0:
        raise ValueError("Volatility cannot be negative.")

    # Validate option type
    if not isinstance(option_type, str):
        raise ValueError("Option type must be 'call' or 'put'.")

    if option_type.lower() not in {"call", "put"}:
        raise ValueError("Option type must be 'call' or 'put'.")

    option_type = option_type.lower()

    # Handle expiry
    if maturity == 0:
        if option_type == "call":
            return max(spot - strike, 0.0)

        return max(strike - spot, 0.0)

    # Discount factors
    discounted_spot = spot * np.exp(-dividend_yield * maturity)
    discounted_strike = strike * np.exp(-risk_free_rate * maturity)

    # Handle zero volatility
    if volatility == 0:
        if option_type == "call":
            return float(max(discounted_spot - discounted_strike, 0.0))

        return float(max(discounted_strike - discounted_spot, 0.0))

    # Black-Scholes-Merton parameters
    sqrt_t = np.sqrt(maturity)

    d1 = (
        np.log(spot / strike)
        + (
            risk_free_rate
            - dividend_yield
            + 0.5 * volatility**2
        ) * maturity
    ) / (volatility * sqrt_t)

    d2 = d1 - volatility * sqrt_t

    # Option pricing
    if option_type == "call":
        price = (
            discounted_spot * norm.cdf(d1)
            - discounted_strike * norm.cdf(d2)
        )
    else:
        price = (
            discounted_strike * norm.cdf(-d2)
            - discounted_spot * norm.cdf(-d1)
        )

    return float(price)
