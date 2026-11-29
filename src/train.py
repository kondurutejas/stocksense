"""Train every model and export chronological research results."""
import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from .backtest import simulate_trades
from .data_loader import load_prices
from .evaluate import score, splits
from .features import indicators, target
from .models import NAMES, fit_predict

DEFAULT = Path(__file__).resolve().parents[1] / "config.yaml"
LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Config:
    """Research and execution assumptions read from the project YAML."""
    ticker: str
    start: str
    end: str
    data_dir: Path
    output_dir: Path
    window: int
    seed: int
    folds: int
    test_fraction: float
    epochs: int
    commission_bps: float
    slippage_bps: float


def read_config(path: Path = DEFAULT) -> Config:
    """Resolve relative directories against the supplied configuration file."""
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in ("data_dir", "output_dir"):
        settings[key] = path.resolve().parent / settings[key]
    return Config(**settings)


@dataclass
class Result:
    """Shared CLI and dashboard research outputs."""
    features: pd.DataFrame
    predictions: pd.DataFrame
    comparison: pd.DataFrame
    importance: pd.DataFrame
    equity: pd.DataFrame
    performance: pd.DataFrame
    trades: pd.DataFrame


def research(bars: pd.DataFrame, cfg: Config) -> Result:
    """Fit on expanding histories, pool validation predictions, and score holdout once."""
    features = indicators(bars)
    labels = target(bars.Close).reindex(features.index).dropna().astype(int)
    x = features.loc[labels.index]
    if cfg.epochs < 1:
        raise ValueError("LSTM training needs at least one epoch.")
    rows, weights = [], {}
    for fold, (period, train, test) in enumerate(splits(len(x), cfg.window, cfg.test_fraction, cfg.folds)):
        LOG.info("%s: %d training and %d evaluation sessions", period, len(train), len(test))
        frame = pd.DataFrame({"Period": period, "Fold": fold + 1, "Actual": labels.iloc[test],
                              "Always up": 1.0, "Previous direction": x["Return"].iloc[test].gt(0).astype(float)})
        for name in NAMES:
            frame[name], importance = fit_predict(name, x, labels, train, test, cfg.window, cfg.seed, cfg.epochs)
            if period == "Holdout" and not importance.empty:
                weights[name] = importance
        rows.append(frame)
    predictions = pd.concat(rows)
    logs = []
    scores, curves, stats = [], {}, {}
    for period, block in predictions.groupby("Period", sort=False):
        for name in [*NAMES, "Always up", "Previous direction"]:
            scores.append({"Period": period, "Model": name, **score(block.Actual, block[name])})
            if period == "Holdout":
                curve, summary, ledger = simulate_trades(bars, block[name].ge(0.5), cfg.commission_bps, cfg.slippage_bps)
                logs.append(ledger.loc[ledger.Portfolio == "Strategy"].assign(Model=name))
                if name == "Always up":
                    logs.append(ledger.loc[ledger.Portfolio == "Buy and hold"].assign(Model="Buy and hold"))
                curves[name], stats[name] = curve.Strategy, summary.loc["Strategy"]
                curves["Buy and hold"], stats["Buy and hold"] = curve["Buy and hold"], summary.loc["Buy and hold"]
    return Result(features, predictions, pd.DataFrame(scores).set_index(["Period", "Model"]),
                  pd.DataFrame(weights), pd.DataFrame(curves), pd.DataFrame(stats).T,
                  pd.concat(logs, ignore_index=True).drop(columns="Portfolio").set_index("Model"))


def main() -> None:
    """Run from the project directory with python -m src.train."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = read_config(args.config)
    try:
        bars = load_prices(cfg.ticker, cfg.start, cfg.end, cfg.data_dir)
        result = research(bars, cfg)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"StockSense: {exc}\n")
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("predictions", "comparison", "importance", "equity", "performance", "trades"):
        getattr(result, name).to_csv(cfg.output_dir / f"{name}.csv")
    print(result.comparison.round(3).to_string())
    print(result.performance.round(3).to_string())


if __name__ == "__main__":
    main()
