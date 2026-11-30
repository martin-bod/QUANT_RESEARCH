
import numpy as np


def monte_carlo_option_price(
    spot: float,
    strike: float,
    maturity: float,
    risk_free_rate: float,
    volatility: float,
    option_type: str = "call",
    exercise_style: str = "european",
    dividend_yield: float = 0.0,
    num_paths: int = 20_000,
    num_steps: int = 100,
    seed: int | None = None,
) -> float:
    """
    Price a European or American vanilla option by Monte Carlo
    simulation of the risk-neutral geometric Brownian motion.

    European options are priced as the discounted average terminal
    payoff. American options use the Longstaff-Schwartz (2001)
    least-squares Monte Carlo algorithm: at each exercise date, the
    continuation value is estimated by regressing discounted future
    cash flows (for in-the-money paths only) on a quadratic polynomial
    of the simulated price, and early exercise is taken whenever the
    immediate payoff exceeds the estimated continuation value.

    Antithetic variates are used to reduce the variance of the
    estimator.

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
    num_paths : int
        Number of simulated price paths. Antithetic pairing means the
        effective number of independent draws is num_paths // 2.
    num_steps : int
        Number of time steps per simulated path (also the number of
        exercise opportunities used by the American algorithm).
    seed : int, optional
        Seed for the random number generator. Pass the same seed to
        compare prices, or to compute finite-difference Greeks with
        common random numbers (otherwise the sampling noise swamps
        the sensitivity, especially for Gamma).

    Returns
    -------
    float
        Monte Carlo estimate of the option price.
    """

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

    if spot <= 0:
        raise ValueError("Spot must be strictly positive.")

    if strike <= 0:
        raise ValueError("Strike must be strictly positive.")

    if maturity <= 0:
        raise ValueError("Maturity must be strictly positive.")

    if volatility <= 0:
        raise ValueError("Volatility must be strictly positive.")

    if not isinstance(option_type, str) or option_type.lower() not in {"call", "put"}:
        raise ValueError("Option type must be 'call' or 'put'.")

    if (
        not isinstance(exercise_style, str)
        or exercise_style.lower() not in {"european", "american"}
    ):
        raise ValueError("Exercise style must be 'european' or 'american'.")

    if (
        isinstance(num_paths, (bool, np.bool_))
        or not isinstance(num_paths, (int, np.integer))
        or num_paths <= 0
    ):
        raise ValueError("num_paths must be a positive integer.")

    if (
        isinstance(num_steps, (bool, np.bool_))
        or not isinstance(num_steps, (int, np.integer))
        or num_steps <= 0
    ):
        raise ValueError("num_steps must be a positive integer.")

    option_type = option_type.lower()
    exercise_style = exercise_style.lower()

    rng = np.random.default_rng(seed)

    dt = maturity / num_steps
    drift = (risk_free_rate - dividend_yield - 0.5 * volatility**2) * dt
    diffusion = volatility * np.sqrt(dt)

    half_paths = max(1, num_paths // 2)
    z = rng.standard_normal((half_paths, num_steps))
    z = np.concatenate([z, -z], axis=0)  # antithetic variates

    log_increments = drift + diffusion * z
    log_paths = np.cumsum(log_increments, axis=1)
    log_paths = np.concatenate(
        [np.zeros((z.shape[0], 1)), log_paths], axis=1
    )
    price_paths = spot * np.exp(log_paths)  # shape (n_paths, num_steps + 1)

    if option_type == "call":
        def payoff(prices: np.ndarray) -> np.ndarray:
            return np.maximum(prices - strike, 0.0)
    else:
        def payoff(prices: np.ndarray) -> np.ndarray:
            return np.maximum(strike - prices, 0.0)

    if exercise_style == "european":
        terminal_payoff = payoff(price_paths[:, -1])
        discounted = terminal_payoff * np.exp(-risk_free_rate * maturity)
        return float(np.mean(discounted))

    # American exercise: Longstaff-Schwartz least-squares Monte Carlo.
    discount_step = np.exp(-risk_free_rate * dt)
    cash_flow = payoff(price_paths[:, -1])

    for step in range(num_steps - 1, 0, -1):
        cash_flow = cash_flow * discount_step

        spot_t = price_paths[:, step]
        intrinsic = payoff(spot_t)
        in_the_money = intrinsic > 0.0

        if np.count_nonzero(in_the_money) >= 3:
            x = spot_t[in_the_money]
            y = cash_flow[in_the_money]
            basis = np.column_stack([np.ones_like(x), x, x**2])
            coeffs, *_ = np.linalg.lstsq(basis, y, rcond=None)
            continuation = basis @ coeffs

            exercise_now = intrinsic[in_the_money] > continuation
            itm_indices = np.flatnonzero(in_the_money)
            cash_flow[itm_indices[exercise_now]] = (
                intrinsic[in_the_money][exercise_now]
            )

    continuation_value = float(np.mean(cash_flow * discount_step))
    immediate_exercise_value = float(payoff(np.array([spot]))[0])

    return max(continuation_value, immediate_exercise_value)
