

import yfinance as yf
import pandas as pd
import numpy as np


def download_stock_data(ticker="RELIANCE.NS", period="5y"):
    """Download historical NSE stock prices."""

    data = yf.download(
        ticker,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        raise ValueError(f"No historical data found for {ticker}")

    prices = data["Close"]

    if isinstance(prices, pd.DataFrame):
        prices = prices.iloc[:, 0]

    return prices.dropna()


def analyze_multiple_stocks(tickers, period="5y"):
    """Download stocks and calculate returns, volatility and correlation."""

    prices = {}

    for ticker in tickers:
        try:
            print(f"Downloading {ticker}...")

            prices[ticker] = download_stock_data(ticker, period)

        except Exception as error:
            print(f"Could not download {ticker}: {error}")

    if len(prices) < 2:
        raise ValueError("At least two stocks are required.")

    price_df = pd.concat(prices, axis=1).dropna()

    if len(price_df) < 2:
        raise ValueError("Not enough common historical dates.")

    returns_df = np.log(price_df / price_df.shift(1)).dropna()

    annual_returns = returns_df.mean() * 252
    annual_volatility = returns_df.std() * np.sqrt(252)

    correlation_matrix = returns_df.corr()

    summary = pd.DataFrame({
        "Annual Return (%)": annual_returns * 100,
        "Annual Volatility (%)": annual_volatility * 100
    })

    return summary, correlation_matrix


def run_portfolio_analysis():

    tickers = [
        "RELIANCE.NS",
        "TCS.NS",
        "HDFCBANK.NS",
        "INFY.NS",
        "SBIN.NS",
        "BEL.NS",
        "ONGC.NS",
        "GRSE.NS"
    ]

    summary, correlation = analyze_multiple_stocks(tickers)

    print("\nSTOCK PERFORMANCE SUMMARY")
    print("=" * 60)
    print(summary.round(2))

    print("\nSTOCK CORRELATION MATRIX")
    print("=" * 60)
    print(correlation.round(2))

    print("\nPORTFOLIO DATA ANALYSIS COMPLETED!")


if __name__ == "__main__":
    run_portfolio_analysis()
