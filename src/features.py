"""Causal technical indicators and separately constructed forward labels."""
import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.trend import MACD
from ta.volatility import AverageTrueRange, BollingerBands
from ta.volume import OnBalanceVolumeIndicator


def indicators(bars: pd.DataFrame) -> pd.DataFrame:
    """Calculate features known after each session closes."""
    if len(bars) < 51:
        raise ValueError("Indicators need at least 51 daily bars.")
    close, high, low = bars.Close, bars.High, bars.Low
    out = pd.DataFrame(index=bars.index)
    for n in (10, 20, 50):
        out[f"SMA {n}"] = close.rolling(n).mean()
        out[f"EMA {n}"] = close.ewm(span=n, adjust=False, min_periods=n).mean()
    macd = MACD(close)
    out["MACD"], out["MACD signal"] = macd.macd(), macd.macd_signal()
    out["RSI"] = RSIIndicator(close).rsi()
    stoch = StochasticOscillator(high, low, close)
    # A completely flat range has no directional information.
    flat = high.rolling(14).max().eq(low.rolling(14).min())
    out["Stochastic K"] = stoch.stoch().mask(flat, 50)
    out["Stochastic D"] = out["Stochastic K"].rolling(3).mean()
    bands = BollingerBands(close)
    out["BB upper"], out["BB lower"] = bands.bollinger_hband(), bands.bollinger_lband()
    out["ATR"] = AverageTrueRange(high, low, close).average_true_range()
    out["OBV"] = OnBalanceVolumeIndicator(close, bars.Volume).on_balance_volume()
    out["Return"] = close.pct_change(fill_method=None)
    for lag in range(1, 6):
        out[f"Return lag {lag}"] = out["Return"].shift(lag)
    return out.replace([np.inf, -np.inf], np.nan).dropna()


def target(close: pd.Series) -> pd.Series:
    """Keep the last session unlabeled until the following close exists."""
    future = close.shift(-1)
    return future.gt(close).astype("Int64").where(future.notna() & close.notna()).rename("up")
