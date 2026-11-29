import pandas as pd
import pytest

from src.evaluate import splits
from src.features import indicators, target


def test_indicator_values_and_lags(bars):
    frame = indicators(bars)
    assert frame.index[0] == bars.index[49]
    assert frame.iloc[0]["SMA 50"] == pytest.approx(bars.Close.iloc[:50].mean())
    assert frame.iloc[0]["Return lag 5"] == pytest.approx(bars.Close.iloc[44] / bars.Close.iloc[43] - 1)
    assert frame.RSI.between(0, 100).all()
    assert not frame.isna().any().any()


def test_features_are_prefix_invariant(bars):
    pd.testing.assert_frame_equal(indicators(bars.iloc[:100]), indicators(bars).iloc[:51])


def test_target_tie_and_unknown():
    label = target(pd.Series([5, 6, 6, 4]))
    assert label.iloc[:3].tolist() == [1, 0, 0]
    assert pd.isna(label.iloc[-1])


def test_expanding_windows_purge_boundary_labels():
    partitions = splits(200, 30, .2, 3)
    for (_, train, test), (_, larger, later) in zip(partitions, partitions[1:]):
        assert train[0] == larger[0] == 29
        assert train[-1] + 1 < test[0]
        assert larger[-1] > train[-1]
        assert test[-1] < later[0]
    assert partitions[-1][1][-1] + 1 < partitions[-1][2][0]
