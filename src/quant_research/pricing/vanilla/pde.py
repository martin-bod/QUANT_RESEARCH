
import numpy as np
from scipy.linalg import solve_banded


def pde_option_price(
    spot: float,
    strike: float,
    maturity: float,
    risk_free_rate: float,
    volatility: float,
    option_type: str = "call",
    exercise_style: str = "european",
    dividend_yield: float = 0.0,
    space_steps: int = 200,
    time_steps: int = 200,
) -> float:
    """
    Price a European or American vanilla option using a Crank-Nicolson
    finite-difference scheme on the Black-Scholes PDE.

    The PDE is solved on a uniform grid in log-price x = ln(S), where
    it has constant coefficients:

        dV/dtau = 0.5 * sigma^2 * d2V/dx2
                  + (r - q - 0.5 * sigma^2) * dV/dx
                  - r * V

    with tau the time to maturity (tau=0 at expiry, tau=maturity at
    the pricing date). At each time step a tridiagonal system is
    solved with the Thomas algorithm (scipy.linalg.solve_banded).
    Dirichlet boundary conditions use the asymptotic option value deep
    in and out of the money.

    For American options, the solution is projected onto the payoff
    after each step (V = max(V, payoff)) -- the standard explicit
    early-exercise approximation for Crank-Nicolson schemes.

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
    space_steps : int
        Number of grid intervals in log-price.
    time_steps : int
        Number of time steps.

    Returns
    -------
    float
        Theoretical option price, linearly interpolated at `spot`.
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

    for name, value in (("space_steps", space_steps), ("time_steps", time_steps)):
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value <= 1
        ):
            raise ValueError(f"{name} must be an integer greater than 1.")

    option_type = option_type.lower()
    exercise_style = exercise_style.lower()

    sigma = volatility
    r = risk_free_rate
    q = dividend_yield

    # Grid in log-price, centered on ln(spot) and wide enough (several
    # standard deviations) that the Dirichlet boundary conditions have
    # a negligible effect on the price near the spot.
    x0 = np.log(spot)
    width = 8.0 * sigma * np.sqrt(maturity) + 1.0
    x_min = x0 - width
    x_max = x0 + width

    dx = (x_max - x_min) / space_steps
    dt = maturity / time_steps

    x_grid = x_min + dx * np.arange(space_steps + 1)
    s_grid = np.exp(x_grid)

    if option_type == "call":
        payoff = np.maximum(s_grid - strike, 0.0)
    else:
        payoff = np.maximum(strike - s_grid, 0.0)

    values = payoff.copy()

    alpha = 0.5 * sigma**2
    beta = r - q - 0.5 * sigma**2

    coeff_down = alpha / dx**2 - beta / (2.0 * dx)   # multiplies V_{i-1}
    coeff_mid = -2.0 * alpha / dx**2 - r             # multiplies V_i
    coeff_up = alpha / dx**2 + beta / (2.0 * dx)      # multiplies V_{i+1}

    lower = -0.5 * dt * coeff_down
    diag = 1.0 - 0.5 * dt * coeff_mid
    upper = -0.5 * dt * coeff_up

    n_interior = space_steps - 1  # interior nodes 1 .. space_steps - 1

    banded = np.zeros((3, n_interior))
    banded[0, 1:] = upper   # super-diagonal
    banded[1, :] = diag     # main diagonal
    banded[2, :-1] = lower  # sub-diagonal

    for step in range(time_steps):
        tau = (step + 1) * dt

        rhs = (
            0.5 * dt * coeff_down * values[:-2]
            + (1.0 + 0.5 * dt * coeff_mid) * values[1:-1]
            + 0.5 * dt * coeff_up * values[2:]
        )

        if option_type == "call":
            v_min = 0.0
            v_max = (
                s_grid[-1] * np.exp(-q * tau) - strike * np.exp(-r * tau)
            )
        else:
            v_min = strike * np.exp(-r * tau) - s_grid[0] * np.exp(-q * tau)
            v_max = 0.0

        if exercise_style == "american":
            v_min = max(v_min, payoff[0])
            v_max = max(v_max, payoff[-1])

        rhs[0] -= lower * v_min
        rhs[-1] -= upper * v_max

        new_interior = solve_banded((1, 1), banded, rhs)

        values = np.empty_like(values)
        values[0] = v_min
        values[-1] = v_max
        values[1:-1] = new_interior

        if exercise_style == "american":
            values = np.maximum(values, payoff)

    return float(np.interp(x0, x_grid, values))
