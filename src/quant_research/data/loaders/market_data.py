from datetime import date, datetime

import pandas as pd

from quant_research.data.providers.yfinance import download_history
from quant_research.data.processing.validation import validate_market_data


def get_historical_data(
    ticker: str,
    start: str | date | datetime,
    end: str | date | datetime,
) -> pd.DataFrame:
    """
    Retrieve and validate historical market data.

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
        Validated historical OHLCV market data.
    """

    data = download_history(
        ticker=ticker,
        start=start,
        end=end,
    )

    validate_market_data(data)

    return data
