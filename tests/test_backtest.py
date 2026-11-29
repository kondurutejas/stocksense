import pandas as pd
import pytest

from src.backtest import simulate


def test_next_open_gaps_costs_and_closed_trades():
    bars = pd.DataFrame({"Open": [1, 100, 120, 90], "Close": [1, 110, 140, 99]},
                        index=pd.date_range("2023-01-01", periods=4))
    signals = pd.Series([1, 0, 1], index=bars.index[:3])
    equity, stats = simulate(bars, signals, 50, 50)
    rt = .99 / 1.01
    assert equity.Strategy.tolist() == pytest.approx([1, 1.1 / 1.01, 1.2 * rt, 1.2 * rt * 1.1 * rt])
    assert equity["Buy and hold"].iloc[-1] == pytest.approx(99 / 100 * rt)
    assert stats.loc["Strategy", ["Trades", "Win rate"]].tolist() == [2, 1]


def test_cash_and_always_in(bars):
    for signal in (0, 1):
        equity, stats = simulate(bars, pd.Series(signal, index=bars.index[:-1]), 5, 3)
        assert stats.at["Strategy", "Trades"] == signal
        if signal:
            assert equity.Strategy.equals(equity["Buy and hold"])
        else:
            assert equity.Strategy.eq(1).all()
            assert pd.isna(stats.at["Strategy", "Win rate"])


def test_trade_log_reconciles_and_records_final_close(bars):
    from src.backtest import simulate_trades

    signal = pd.Series([0, 1, 1, 0, 1], index=bars.index[:5])
    equity, stats, ledger = simulate_trades(bars, signal, 5, 3)
    trades = ledger.loc[ledger.Portfolio == "Strategy"]
    assert len(trades) == stats.at["Strategy", "Trades"]
    assert trades["Holding sessions"].tolist() == [2, 1]
    assert trades["Exit at"].tolist() == ["Open", "Close"]
    assert trades["Signal date"].tolist() == list(bars.index[[1, 4]])
    assert trades["Entry date"].tolist() == list(bars.index[[2, 5]])
    assert trades["Exit price"].tolist() == [bars.Open.iloc[4], bars.Close.iloc[5]]
    assert trades["PnL per starting unit"].sum() == pytest.approx(equity.Strategy.iloc[-1] - 1)
    assert (1 + trades["Net return"]).prod() == pytest.approx(equity.Strategy.iloc[-1])
