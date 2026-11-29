"""Fully invested long/cash accounting at the next observed session's open."""
import numpy as np
import pandas as pd


def simulate(bars: pd.DataFrame, signals: pd.Series, commission_bps: float,
             slippage_bps: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Trade at next open, mark daily at close, and liquidate at final close."""
    equity, metrics, _ = simulate_trades(bars, signals, commission_bps, slippage_bps)
    return equity, metrics


def simulate_trades(bars: pd.DataFrame, signals: pd.Series, commission_bps: float,
                    slippage_bps: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Record each round trip from the same executions that determine equity."""
    cost = (commission_bps + slippage_bps) / 10_000
    if min(commission_bps, slippage_bps) < 0 or not 0 <= cost < 1:
        raise ValueError("One-way costs must be nonnegative and below 100%.")
    loc = bars.index.get_indexer(signals.index)
    if (not len(loc) or min(loc) < 0 or max(loc) + 1 >= len(bars) or
            not np.all(np.diff(loc) == 1) or not signals.isin([0, 1]).all()):
        raise ValueError("Use contiguous binary signals with an available next session.")
    sessions = bars.iloc[loc + 1]
    index = signals.index[:1].append(sessions.index)
    equity = pd.DataFrame(index=index)
    metrics = {}
    records = []
    columns = ["Portfolio", "Signal date", "Entry date", "Exit date", "Entry price", "Exit price",
               "Exit at", "Holding sessions", "Net return", "PnL per starting unit"]
    for name, positions in {"Strategy": signals.to_numpy(), "Buy and hold": np.ones(len(loc))}.items():
        wealth, entry, shares = 1.0, 0.0, 0.0
        history, trades = [wealth], []
        for i, (bar, long) in enumerate(zip(sessions.itertuples(), positions)):
            if long and shares == 0:
                start = i
                entry = wealth
                shares = wealth / (bar.Open * (1 + cost))
            if shares:
                wealth = shares * bar.Close
                if not long or i == len(sessions) - 1:
                    exit_price = bar.Open if not long else bar.Close
                    wealth = shares * exit_price * (1 - cost)
                    net = wealth / entry - 1
                    trades.append(net)
                    records.append((name, signals.index[start], sessions.index[start], sessions.index[i],
                                    sessions.Open.iloc[start], exit_price, "Open" if not long else "Close",
                                    i - start + int(bool(long)), net, wealth - entry))
                    shares = 0.0
            history.append(wealth)
        equity[name] = history
        daily = equity[name].pct_change().dropna()
        vol = daily.std()
        metrics[name] = {"Total return": wealth - 1, "Annualized return": wealth ** (252 / len(daily)) - 1,
                         "Volatility": vol * np.sqrt(252),
                         "Sharpe": daily.mean() / vol * np.sqrt(252) if vol > 0 else np.nan,
                         "Max drawdown": (equity[name] / equity[name].cummax() - 1).min(),
                         "Win rate": np.mean(np.array(trades) > 0) if trades else np.nan,
                         "Trades": len(trades)}
    return equity, pd.DataFrame(metrics).T, pd.DataFrame(records, columns=columns)
