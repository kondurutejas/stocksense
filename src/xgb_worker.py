"""Fit XGBoost in a clean process to isolate native OpenMP runtimes on macOS."""
import sys
from pathlib import Path

import numpy as np
from xgboost import XGBClassifier


def main(directory: Path, seed: int) -> None:
    """Read one fold, fit the CPU model, and return probabilities and importances."""
    with np.load(directory / "fold.npz") as fold:
        model = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.04,
                              random_state=seed, n_jobs=1, eval_metric="logloss")
        model.fit(fold["train"], fold["labels"])
        np.savez(directory / "result.npz", probability=model.predict_proba(fold["test"])[:, 1],
                 importance=model.feature_importances_)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
