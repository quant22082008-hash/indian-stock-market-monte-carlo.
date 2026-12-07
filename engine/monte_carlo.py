
import math
from numbers import Integral, Real
from typing import Optional

import numpy as np
import pandas as pd


def run_monte_carlo(
    initial_price: float,
    annual_return: float,
    annual_volatility: float,
    days: int = 252,
    simulations: int = 10000,
    trading_days: int = 252,
    seed: Optional[object] = None,
) -> pd.DataFrame:
    """
    Simulate stock-price paths using a discrete-time Geometric Brownian Motion.

    The process uses ``dS / S = annual_return * dt + volatility * dW``,
    discretized exactly over each time step:
    ``S[t+1] = S[t] * exp((annual_return - volatility**2 / 2) * dt
    + volatility * sqrt(dt) * Z)``, where ``dt = 1 / trading_days`` and
    ``Z`` is standard normal.

    Args:
        initial_price: Positive starting price.
        annual_return: Annualized arithmetic drift, as a decimal.
        annual_volatility: Non-negative annualized volatility, as a decimal.
        days: Number of simulated time steps.
        simulations: Number of independent paths.
        trading_days: Number of time steps per year.
        seed: Seed accepted by ``numpy.random.default_rng``. An integer seed
            makes repeated calls reproducible.

    Returns:
        A DataFrame with ``days + 1`` rows and ``simulations`` columns.
        Row zero contains the initial price; each subsequent row is one
        simulated time step.

    Raises:
        ValueError: If a financial input is non-finite or out of domain, or
            if a step/path count is not a positive integer.
        FloatingPointError: If a simulated price is outside the representable
            positive float64 range.
    """

    financial_inputs = (
        ("Initial price", initial_price),
        ("Annual return", annual_return),
        ("Annual volatility", annual_volatility),
    )
    for name, value in financial_inputs:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{name} must be a finite number.")
        try:
            is_finite = math.isfinite(float(value))
        except OverflowError:
            is_finite = False
        if not is_finite:
            raise ValueError(f"{name} must be a finite number.")

    initial_price = float(initial_price)
    annual_return = float(annual_return)
    annual_volatility = float(annual_volatility)

    if initial_price <= 0:
        raise ValueError("Initial price must be positive.")

    if annual_volatility < 0:
        raise ValueError("Volatility cannot be negative.")

    counts = (
        ("Days", days),
        ("Simulations", simulations),
        ("Trading days", trading_days),
    )
    for name, value in counts:
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")

    days = int(days)
    simulations = int(simulations)
    trading_days = int(trading_days)

    rng = np.random.default_rng(seed)
    dt = 1 / trading_days
    random_returns = rng.standard_normal((days, simulations))

    with np.errstate(over="raise", invalid="raise"):
        log_returns = (
            annual_return - 0.5 * np.square(annual_volatility)
        ) * dt + annual_volatility * np.sqrt(dt) * random_returns
        log_price_paths = np.log(initial_price) + np.cumsum(log_returns, axis=0)

    float_limits = np.finfo(np.float64)
    min_log_price = np.log(np.nextafter(np.float64(0), np.float64(1)))
    max_log_price = np.log(float_limits.max)
    if (
        not np.isfinite(log_price_paths).all()
        or np.any(log_price_paths < min_log_price)
        or np.any(log_price_paths > max_log_price)
    ):
        raise FloatingPointError(
            "A simulated price is outside the representable positive float64 range."
        )

    price_paths = np.empty((days + 1, simulations), dtype=np.float64)
    price_paths[0] = initial_price
    with np.errstate(over="raise", under="ignore", invalid="raise"):
        price_paths[1:] = np.exp(log_price_paths)
    if not np.isfinite(price_paths[1:]).all() or np.any(price_paths[1:] == 0):
        raise FloatingPointError(
            "A simulated price is outside the representable positive float64 range."
        )

    return pd.DataFrame(price_paths)


if __name__ == "__main__":

    results: pd.DataFrame = run_monte_carlo(
        initial_price=2500,
        annual_return=0.12,
        annual_volatility=0.25,
        days=252,
        simulations=10000,
        seed=42
    )

    print("MONTE CARLO SIMULATION RESULTS")
    print("--------------------------------")

    print("Number of simulations:", results.shape[1])
    print("Initial stock price: ₹2500")

    final_prices = results.iloc[-1]
    

    print("Average final price:", round(final_prices.mean(), 2))
    print("Median final price:", round(final_prices.median(), 2))
    print("5th percentile:", round(final_prices.quantile(0.05), 2))
    print("95th percentile:", round(final_prices.quantile(0.95), 2))

    print(
        "Probability of profit:",
        round((final_prices > 2500).mean() * 100, 2),
        "%"
    )
