
import numpy as np
import pandas as pd

from data.historical_data import download_stock_data


# Default portfolio allocation
DEFAULT_WEIGHTS = {
    "RELIANCE.NS": 0.20,
    "TCS.NS": 0.15,
    "HDFCBANK.NS": 0.15,
    "INFY.NS": 0.15,
    "SBIN.NS": 0.10,
    "BEL.NS": 0.10,
    "ONGC.NS": 0.10,
    "GRSE.NS": 0.05
}


def get_historical_returns(tickers, period="5y"):
    """Download stock prices and calculate aligned daily log returns."""

    prices = {}

    for ticker in tickers:
        print(f"Downloading {ticker}...")

        stock_prices = download_stock_data(ticker, period)

        if stock_prices.empty:
            raise ValueError(f"No data available for {ticker}")

        prices[ticker] = stock_prices

    price_df = pd.concat(prices, axis=1).dropna()

    if len(price_df) < 30:
        raise ValueError("Insufficient common historical data.")

    returns = np.log(price_df / price_df.shift(1)).dropna()

    return returns


def run_portfolio_monte_carlo(
    initial_investment=1000000,
    simulations=10000,
    trading_days=252,
    period="5y",
    seed=42,
    weights_dict=None
):
    """
    Simulate correlated stock returns for a customizable portfolio.
    """

    # Use default allocation if no custom allocation is provided
    if weights_dict is None:
        weights_dict = DEFAULT_WEIGHTS.copy()
    else:
        weights_dict = weights_dict.copy()

    # Validate inputs
    if initial_investment <= 0:
        raise ValueError("Initial investment must be greater than zero.")

    if simulations < 1:
        raise ValueError("At least one simulation is required.")

    if trading_days < 1:
        raise ValueError("Trading days must be greater than zero.")

    if not weights_dict:
        raise ValueError("Portfolio cannot be empty.")

    weights = np.array(list(weights_dict.values()), dtype=float)

    if not np.all(np.isfinite(weights)):
        raise ValueError("Portfolio weights must be valid numbers.")

    if np.any(weights < 0):
        raise ValueError("Portfolio weights cannot be negative.")

    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("Portfolio weights must total 100%.")

    tickers = list(weights_dict.keys())

    # Download historical returns
    returns = get_historical_returns(tickers, period)

    # Historical daily statistics
    daily_mean = returns.mean().to_numpy()

    daily_covariance = returns.cov().to_numpy()

    # Annualized portfolio statistics
    annual_return = float(
        np.dot(weights, daily_mean) * 252
    )

    annual_volatility = float(
        np.sqrt(weights @ daily_covariance @ weights) * np.sqrt(252)
    )

    # Generate correlated future returns
    rng = np.random.default_rng(seed)

    simulated_log_returns = rng.multivariate_normal(
        mean=daily_mean,
        cov=daily_covariance,
        size=(trading_days, simulations)
    )

    # Convert log returns to simple returns
    simulated_returns = np.expm1(simulated_log_returns)

    # Calculate daily portfolio returns
    portfolio_daily_returns = np.sum(
        simulated_returns * weights,
        axis=2
    )

    # Calculate portfolio value over time
    portfolio_values = initial_investment * np.cumprod(
        1 + portfolio_daily_returns,
        axis=0
    )

    # Include initial investment as the starting portfolio value
    portfolio_values = np.vstack([
        np.full(simulations, initial_investment),
        portfolio_values
    ])

    final_values = portfolio_values[-1]

    # --------------------------------------------------
    # MAXIMUM DRAWDOWN ANALYSIS
    # --------------------------------------------------

    running_peaks = np.maximum.accumulate(
        portfolio_values,
        axis=0
    )

    drawdowns = (
        portfolio_values / running_peaks
    ) - 1

    maximum_drawdowns = np.min(
        drawdowns,
        axis=0
    )

    mean_maximum_drawdown = float(
        np.mean(maximum_drawdowns) * 100
    )

    worst_maximum_drawdown = float(
        np.min(maximum_drawdowns) * 100
    )

    # --------------------------------------------------
    # PORTFOLIO STATISTICS
    # --------------------------------------------------

    mean_final_value = float(np.mean(final_values))
    median_final_value = float(np.median(final_values))

    percentile_5 = float(np.percentile(final_values, 5))
    percentile_95 = float(np.percentile(final_values, 95))

    # Risk analytics
    profit_probability = float(
        np.mean(final_values > initial_investment) * 100
    )

    var_95 = float(initial_investment - percentile_5)

    worst_5_percent = final_values[final_values <= percentile_5]

    cvar_95 = float(
        initial_investment - np.mean(worst_5_percent)
    )

    # --------------------------------------------------
    # DISPLAY RESULTS IN TERMINAL
    # --------------------------------------------------

    print("\n" + "=" * 55)
    print("INDIAN STOCK MARKET PORTFOLIO MONTE CARLO")
    print("=" * 55)

    print(f"Initial Investment: ₹{initial_investment:,.2f}")
    print(f"Number of Simulations: {simulations:,}")
    print(f"Investment Horizon: {trading_days} trading days")

    print("\nPORTFOLIO ALLOCATION")
    print("-" * 55)

    for ticker, weight in weights_dict.items():
        print(f"{ticker:<18} {weight * 100:>7.2f}%")

    print("\nHISTORICAL PORTFOLIO ESTIMATES")
    print("-" * 55)
    print(f"Annualized Return: {annual_return * 100:.2f}%")
    print(f"Annualized Volatility: {annual_volatility * 100:.2f}%")

    print("\nMONTE CARLO RESULTS")
    print("-" * 55)
    print(f"Mean Final Value: ₹{mean_final_value:,.2f}")
    print(f"Median Final Value: ₹{median_final_value:,.2f}")
    print(f"5th Percentile: ₹{percentile_5:,.2f}")
    print(f"95th Percentile: ₹{percentile_95:,.2f}")
    print(f"Probability of Profit: {profit_probability:.2f}%")

    print("\nRISK ANALYSIS")
    print("-" * 55)
    print(f"95% VaR: ₹{var_95:,.2f}")
    print(f"95% CVaR: ₹{cvar_95:,.2f}")

    print("\nDRAWDOWN ANALYSIS")
    print("-" * 55)
    print(f"Average Maximum Drawdown: {mean_maximum_drawdown:.2f}%")
    print(f"Worst Maximum Drawdown: {worst_maximum_drawdown:.2f}%")

    print("\nSIMULATION COMPLETED SUCCESSFULLY!")

    # Return results for Streamlit and other applications
    return {
        "initial_investment": initial_investment,
        "simulations": simulations,
        "trading_days": trading_days,
        "tickers": tickers,
        "weights_dict": weights_dict,
        "final_values": final_values,
        "portfolio_values": portfolio_values,
        "annual_return": annual_return,
        "annual_volatility": annual_volatility,
        "mean_final_value": mean_final_value,
        "median_final_value": median_final_value,
        "percentile_5": percentile_5,
        "percentile_95": percentile_95,
        "profit_probability": profit_probability,
        "var_95": var_95,
        "cvar_95": cvar_95,
        "mean_maximum_drawdown": mean_maximum_drawdown,
        "worst_maximum_drawdown": worst_maximum_drawdown,
        "correlation_matrix": returns.corr()
    }


if __name__ == "__main__":
    results = run_portfolio_monte_carlo()


