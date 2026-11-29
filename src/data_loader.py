"""Download split/dividend-adjusted daily bars and cache validated snapshots."""
import hashlib
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import yfinance as yf

COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
LOG = logging.getLogger(__name__)


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    """Discard invalid bars without filling gaps with fabricated prices."""
    frame = frame.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values("Price" if "Price" in frame.columns.names else 0)
    frame = frame[COLUMNS].apply(pd.to_numeric, errors="coerce")
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index)).tz_localize(None)
    frame = frame.loc[~frame.index.duplicated(keep="last")].sort_index()
    prices = frame[COLUMNS[:4]]
    valid = (prices > 0).all(axis=1) & (frame.Volume >= 0)
    valid &= frame.High >= prices.max(axis=1)
    valid &= frame.Low <= prices.min(axis=1)
    frame = frame.replace([float("inf"), -float("inf")], float("nan")).loc[valid].dropna()
    if frame.empty:
        raise ValueError("No valid OHLCV bars. Check the symbol and date range.")
    frame.index.name = "Date"
    return frame


def load_prices(ticker: str, start: str, end: str, directory: Path) -> pd.DataFrame:
    """Return a cached snapshot or fetch bars for [start, end)."""
    ticker = ticker.strip().upper()
    if not ticker or pd.Timestamp(start) >= pd.Timestamp(end):
        raise ValueError("Enter a ticker and an end date after the start date.")
    key = hashlib.sha256(f"adjusted-v1|{ticker}|{start}|{end}".encode()).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{key}.csv"
    if path.exists():
        try:
            return clean(pd.read_csv(path, index_col="Date"))
        except (ValueError, KeyError, OSError) as exc:
            LOG.warning("Refreshing unreadable cache: %s", exc)
    try:
        raw = yf.download(ticker, start=start, end=end, interval="1d", auto_adjust=True,
                          progress=False, threads=False, timeout=20)
        frame = clean(raw)
    except Exception as exc:
        raise ValueError(f"Could not load {ticker}. Check the ticker, dates and Yahoo connectivity.") from exc
    with NamedTemporaryFile(dir=directory, delete=False, suffix=".tmp") as tmp:
        staged = Path(tmp.name)
    try:
        frame.to_csv(staged)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    return frame
