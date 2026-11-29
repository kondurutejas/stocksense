from dataclasses import replace

from src.data_loader import load_prices
from src.models import NAMES
from src.train import read_config, research


def test_cache_roundtrip(monkeypatch, tmp_path, bars):
    calls = []

    def fetch(*args, **kwargs):
        calls.append(kwargs)
        return bars

    monkeypatch.setattr("src.data_loader.yf.download", fetch)
    for _ in range(2):
        cached = load_prices("^NSEI", "2020-01-01", "2021-01-01", tmp_path)
        assert len(cached) == len(bars)
    assert len(calls) == 1


def test_all_models_share_holdout_dates(bars):
    result = research(bars, replace(read_config(), window=8, folds=2, epochs=1))
    table = result.comparison.loc["Holdout"]
    assert set(table.index) == {*NAMES, "Always up", "Previous direction"}
    assert table.Samples.nunique() == 1
    assert (table[["TN", "FP", "FN", "TP"]].sum(axis=1) == table.Samples).all()
    assert set(result.importance) == {"Random forest", "XGBoost"}
    assert result.equity.index[-1] == bars.index[-1]
