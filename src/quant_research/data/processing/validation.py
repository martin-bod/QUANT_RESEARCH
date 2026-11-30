
import pandas as pd


def validate_market_data(data: pd.DataFrame) -> None:
    """
    Validate historical market data.

    Checks:
    - DataFrame is not empty.
    - Required OHLCV columns are present.
    - No missing values.
    - No duplicate dates.
    - Prices are positive.
    - High is greater than or equal to Open, Close and Low.
    - Low is less than or equal to Open and Close.
    - Volume is non-negative.
    """

    required_columns = ["Open", "High", "Low", "Close", "Volume"]

    if data.empty:
        raise ValueError("Market data is empty.")

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    if data[required_columns].isna().any().any():
        raise ValueError("Market data contains missing values.")

    if data.index.has_duplicates:
        raise ValueError("Market data contains duplicate dates.")

    price_columns = ["Open", "High", "Low", "Close"]

    if (data[price_columns] <= 0).any().any():
        raise ValueError("Prices must be strictly positive.")

    if (data["High"] < data[["Open", "Close", "Low"]].max(axis=1)).any():
        raise ValueError("High price is inconsistent.")

    if (data["Low"] > data[["Open", "Close"]].min(axis=1)).any():
        raise ValueError("Low price is inconsistent.")

    if (data["Volume"] < 0).any():
        raise ValueError("Volume cannot be negative.")
