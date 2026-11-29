"""Seeded CPU estimators, including a chronological minibatch LSTM."""
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn

NAMES = ("Logistic regression", "Random forest", "XGBoost", "LSTM")


class SequenceClassifier(nn.Module):
    """Map the final recurrent state to a single direction logit."""

    def __init__(self, features: int) -> None:
        super().__init__()
        self.encoder = nn.LSTM(features, 24, batch_first=True)
        self.output = nn.Linear(24, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        states, _ = self.encoder(x)
        return self.output(states[:, -1]).squeeze(-1)


def fit_predict(name: str, features: pd.DataFrame, labels: pd.Series, train: np.ndarray,
                test: np.ndarray, window: int, seed: int, epochs: int) -> tuple[np.ndarray, pd.Series]:
    """Fit on explicit endpoints and predict using trailing feature windows."""
    y = labels.iloc[train].to_numpy(dtype=int)
    if np.unique(y).size == 1:
        return np.full(len(test), float(y[0])), pd.Series(dtype=float)
    if name in ("LSTM", "Logistic regression"):
        first = train[0] - window + 1 if name == "LSTM" else train[0]
        scaler = StandardScaler().fit(features.iloc[first:train[-1] + 1])
        x = scaler.transform(features.iloc[:test[-1] + 1])
    else:
        x = features.to_numpy()
    importance = pd.Series(dtype=float)
    if name == "LSTM":
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        model = SequenceClassifier(x.shape[1])
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        windows = np.lib.stride_tricks.sliding_window_view(x, window, axis=0).swapaxes(1, 2)

        def batch(indices: np.ndarray) -> torch.Tensor:
            return torch.tensor(windows[indices - window + 1], dtype=torch.float32)

        loss_fn = nn.BCEWithLogitsLoss()
        model.train()
        for _ in range(epochs):
            for offset in range(0, len(train), 64):
                group = train[offset:offset + 64]
                optimizer.zero_grad()
                loss = loss_fn(model(batch(group)), torch.tensor(y[offset:offset + 64], dtype=torch.float32))
                loss.backward()
                optimizer.step()
        model.eval()
        with torch.no_grad():
            probabilities = [model(batch(test[i:i + 256])).sigmoid().numpy() for i in range(0, len(test), 256)]
        return np.concatenate(probabilities), importance
    if name == "XGBoost":
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            np.savez(directory / "fold.npz", train=x[train], labels=y, test=x[test])
            subprocess.run([sys.executable, str(Path(__file__).with_name("xgb_worker.py")),
                            temp, str(seed)], check=True)
            with np.load(directory / "result.npz") as result:
                return result["probability"], pd.Series(result["importance"], index=features.columns)
    estimator = {
        "Logistic regression": LogisticRegression(max_iter=1500, random_state=seed),
        "Random forest": RandomForestClassifier(n_estimators=120, max_depth=5, min_samples_leaf=8,
                                                random_state=seed, n_jobs=1, bootstrap=False),
    }[name]
    estimator.fit(x[train], y)
    if hasattr(estimator, "feature_importances_"):
        importance = pd.Series(estimator.feature_importances_, index=features.columns)
    return estimator.predict_proba(x[test])[:, 1], importance
