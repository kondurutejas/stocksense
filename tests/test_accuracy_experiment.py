import pandas as pd
from src.accuracy_experiment import partition, relative_features
from src.features import indicators


def test_new_features_are_causal(bars):
    full = relative_features(bars, indicators(bars))
    prefix = bars.iloc[:-15]
    earlier = relative_features(prefix, indicators(prefix))
    pd.testing.assert_frame_equal(earlier, full.loc[earlier.index])
    assert full.notna().all().all()


def test_holdout_covers_all_labeled_sessions_and_purges_one(bars):
    index = bars.index[:-1]
    train, test = partition(index, str(index[140].date()), 30)
    assert train[-1] == 138
    assert test.tolist() == list(range(140, len(index)))
