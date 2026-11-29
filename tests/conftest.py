"""Deterministic OHLCV fixture with irregular session-to-session returns."""
import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def bars() -> pd.DataFrame:
    rng = np.random.default_rng(23)
    close = 100 * np.exp(np.cumsum(rng.normal(0, .015, 220)))
    opening = close * np.exp(rng.normal(0, .005, len(close)))
    return pd.DataFrame({"Open": opening, "High": np.maximum(opening, close) * 1.01,
                         "Low": np.minimum(opening, close) * .99, "Close": close,
                         "Volume": rng.integers(1000, 8000, len(close))},
                        index=pd.bdate_range("2020-01-01", periods=len(close), name="Date"))
