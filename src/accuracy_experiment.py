"""Select features and cutoffs by expanding validation, then test on fresh dates."""
import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from .data_loader import load_prices
from .evaluate import score
from .features import indicators, target
from .models import NAMES, fit_predict
from .train import Config, read_config


def relative_features(bars: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Describe momentum, trend distance, volatility and activity in relative units."""
    close = bars.Close
    out = raw.filter(regex=r"^(Return|RSI|Stochastic)").copy()
    for col in raw.filter(regex=r"^(SMA|EMA|BB )"):
        out[col] = raw[col] / close - 1
    for col in ("MACD", "MACD signal", "ATR"):
        out[col] = raw[col] / close
    out["Overnight"] = bars.Open / close.shift(1) - 1
    out["Intraday"] = close / bars.Open - 1
    out["Relative volume"] = (1 + bars.Volume) / (1 + bars.Volume.rolling(20).mean()) - 1
    for days in (5, 20):
        out[f"Momentum {days}"] = close.pct_change(days)
        out[f"Volatility {days}"] = close.pct_change().rolling(days).std()
    return out


def partition(index: pd.DatetimeIndex, cutoff: str, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Purge the last pre-cutoff endpoint because its label uses the next close."""
    boundary = int(index.searchsorted(pd.Timestamp(cutoff)))
    train = np.arange(window - 1, boundary - 1)
    test = np.arange(boundary, len(index))
    if len(train) < 40 or not len(test):
        raise ValueError("Need training history and labeled sessions after the cutoff.")
    return train, test


def experiment(bars: pd.DataFrame, cfg: Config, cutoff: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Rank candidate recipes on development dates before fitting any holdout model."""
    raw = indicators(bars)
    y = target(bars.Close).reindex(raw.index).dropna().astype(int)
    sets = {"original": raw.loc[y.index], "relative": relative_features(bars, raw).loc[y.index]}
    train, test = partition(y.index, cutoff, cfg.window)
    candidates = []
    for name in NAMES:
        for variant, x in sets.items():
            actual, probs = [], []
            for a, b in TimeSeriesSplit(n_splits=cfg.folds, gap=1).split(train):
                prob, _ = fit_predict(name, x, y, train[a], train[b], cfg.window, cfg.seed, cfg.epochs)
                actual.extend(y.iloc[train[b]])
                probs.extend(prob)
            for threshold in (0.50, 0.45, 0.55):
                accuracy = np.mean((np.asarray(probs) >= threshold) == actual)
                candidates.append((name, variant, threshold, accuracy))
    rankings = pd.DataFrame(candidates, columns=["Model", "Features", "Threshold", "Validation accuracy"])
    # Stable tie breaking favors original inputs and 0.50 within an input set.
    chosen = rankings.sort_values("Validation accuracy", ascending=False, kind="stable").drop_duplicates("Model")
    predictions = pd.DataFrame({"Actual": y.iloc[test]})
    results = []
    for name, variant, threshold, validation in chosen.itertuples(index=False, name=None):
        prob, _ = fit_predict(name, sets[variant], y, train, test, cfg.window, cfg.seed, cfg.epochs)
        predictions[name + " probability"] = prob
        predictions[name] = (prob >= threshold).astype(int)
        metrics = score(predictions.Actual, predictions[name + " probability"], threshold)
        results.append({"Model": name, "Features": variant, "Threshold": threshold,
                        "Validation accuracy": validation, **metrics})
    predictions["Always up"] = 1
    predictions["Previous direction"] = raw["Return"].loc[predictions.index].gt(0).astype(int)
    for name in ("Always up", "Previous direction"):
        results.append({"Model": name, **score(predictions.Actual, predictions[name])})
    return rankings, pd.DataFrame(results).set_index("Model"), predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end", default="2026-11-30", help="Exclusive download end")
    args = parser.parse_args()
    cfg = read_config()
    bars = load_prices(cfg.ticker, cfg.start, args.end, cfg.data_dir)
    rankings, results, predictions = experiment(bars, cfg, cfg.end)
    directory = cfg.output_dir / "accuracy_experiment"
    directory.mkdir(parents=True, exist_ok=True)
    rankings.to_csv(directory / "validation.csv", index=False)
    results.to_csv(directory / "scores.csv")
    predictions.to_csv(directory / "predictions.csv")
    print(f"Validation selection: {results.index[0]}")
    print(f"Signal dates: {predictions.index.min():%Y-%m-%d} to {predictions.index.max():%Y-%m-%d}")
    print(results.round(4).to_string())


if __name__ == "__main__":
    main()
