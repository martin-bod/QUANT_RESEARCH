
from datetime import date, datetime

import pandas as pd
import yfinance as yf


def download_history(
    ticker: str,
    start: str | date | datetime,
    end: str | date | datetime,
) -> pd.DataFrame:
    """
    Download historical market data from Yahoo Finance.

    Parameters
    ----------
    ticker : str
        Financial instrument symbol (e.g. "AAPL").
    start : str, date or datetime
        Start date of the historical data.
    end : str, date or datetime
        End date (exclusive).

    Returns
    -------
    pd.DataFrame
        Historical OHLCV data with adjusted prices.
    """

    if not ticker or not ticker.strip():
        raise ValueError("Ticker cannot be empty.")

    data = yf.Ticker(ticker.strip()).history(
        start=start,
        end=end,
        interval="1d",
        auto_adjust=True,
        actions=False,
    )

    if data.empty:
        raise ValueError(
            f"No historical data found for ticker '{ticker}'."
        )

    data.index.name = "Date"

    return data
