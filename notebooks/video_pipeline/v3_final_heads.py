"""Final heads of the v3 behaviour classifier on frozen backbone features.

Each head is fitted once on all 19 train + validation recordings, with the setting chosen by the
cross-validation over recordings (``classifier_v3_phase_a_cv_recordings.ipynb``), and fitted exactly
as there: features standardised, class-weighted loss, logistic regression by L-BFGS on scikit-learn's
objective (fits chained from the strongest regularisation), MLP trained for the chosen number of epochs.

Using a saved head::

    from video_pipeline.v3_final_heads import FinalHead
    head = FinalHead.load("final_models/privi_logreg.pt")
    probs = head.predict_proba(features)     # features: (n, d) mean-pooled backbone features of 16-frame windows
    labels = [head.class_names[i] for i in probs.argmax(1)]

``head.backbone`` and ``head.feature_config`` say which features the head expects (the extraction
notebooks' settings: backbone, clip, input size, layer and pooling).
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FORMAT_VERSION = 1


def class_weights(y: np.ndarray, k: int) -> np.ndarray:
    """training windows / (k x windows of the class); 0 for a class with no training windows."""
    counts = np.bincount(y, minlength=k).astype(np.float64)
    return np.where(counts > 0, len(y) / (k * np.maximum(counts, 1)), 0.0)


def fit_logreg(x: np.ndarray, y: np.ndarray, k: int, c_grid, chosen_c: float, max_iter: int = 500,
               device: str | torch.device = "cpu") -> dict:
    """Multinomial logistic regression (scikit-learn's objective, balanced class weights) on standardised x.

    As in the CV notebook, the fits run from the strongest regularisation (smallest C) upwards, each
    starting from the previous solution, and stop at ``chosen_c``.
    """
    xt, yt = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
    w = torch.tensor(class_weights(y, k), dtype=torch.float32, device=device)[yt]
    W, b = torch.zeros(x.shape[1], k, device=device), torch.zeros(k, device=device)
    chain = [c for c in sorted(c_grid) if c <= chosen_c]
    assert chain and chain[-1] == chosen_c, f"C={chosen_c} is not in the grid {c_grid}"
    for C in chain:
        W, b = W.clone().requires_grad_(True), b.clone().requires_grad_(True)
        optimiser = torch.optim.LBFGS([W, b], lr=1, max_iter=max_iter, history_size=20, tolerance_grad=1e-6,
                                      tolerance_change=1e-10, line_search_fn="strong_wolfe")

        def closure():
            optimiser.zero_grad()
            loss = (F.cross_entropy(xt @ W + b, yt, reduction="none") * w).sum() / len(yt) + (W * W).sum() / (2 * C * len(yt))
            loss.backward()
            return loss

        optimiser.step(closure)
        W, b = W.detach(), b.detach()
    return {"weight": W.cpu(), "bias": b.cpu()}


def build_mlp(d: int, k: int, hidden: int, dropout: float) -> nn.Module:
    return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, k))


def fit_mlp(x: np.ndarray, y: np.ndarray, k: int, settings: dict, epochs: int,
            device: str | torch.device = "cpu") -> dict:
    """The CV notebook's MLP (same seed and batch order), trained for the chosen number of epochs."""
    seed = settings["seed"]
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
    model = build_mlp(x.shape[1], k, settings["hidden"], settings["dropout"]).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(class_weights(y, k), dtype=torch.float32, device=device))
    optimiser = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    xt, yt = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        for batch in torch.randperm(len(xt), generator=generator).split(settings["batch_size"]):
            batch = batch.to(device)
            loss = loss_fn(model(xt[batch]), yt[batch])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    return {k_: v.detach().cpu() for k_, v in model.state_dict().items()}


class FinalHead:
    """A saved head: standardisation + logistic regression or MLP, with its class names and provenance."""

    def __init__(self, saved: dict):
        assert saved.get("format_version") == FORMAT_VERSION, "unknown final-head file format"
        self.info = saved
        self.backbone, self.head, self.setting = saved["backbone"], saved["head"], saved["setting"]
        self.class_names = list(saved["class_names"])
        self.feature_config = saved["feature_config"]
        self.mean = np.asarray(saved["scaler_mean"], dtype=np.float32)
        self.scale = np.asarray(saved["scaler_scale"], dtype=np.float32)
        k, d = len(self.class_names), len(self.mean)
        if self.head == "logreg":
            self._W, self._b = saved["params"]["weight"].float(), saved["params"]["bias"].float()
            self._model = None
        else:
            s = saved["head_settings"]
            self._model = build_mlp(d, k, s["hidden"], s["dropout"])
            self._model.load_state_dict(saved["params"])
            self._model.eval()

    @classmethod
    def load(cls, path: str | Path) -> "FinalHead":
        return cls(torch.load(path, map_location="cpu", weights_only=False))

    def predict_proba(self, features: np.ndarray, batch: int = 8192) -> np.ndarray:
        x = (np.asarray(features, dtype=np.float32) - self.mean) / self.scale
        assert x.ndim == 2 and x.shape[1] == len(self.mean), f"expected (n, {len(self.mean)}) {self.backbone} features"
        out = []
        with torch.no_grad():
            for i in range(0, len(x), batch):
                xt = torch.from_numpy(x[i:i + batch])
                logits = xt @ self._W + self._b if self._model is None else self._model(xt)
                out.append(logits.softmax(1).numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.class_names)), np.float32)


def save_head(path: str | Path, **fields) -> None:
    torch.save({"format_version": FORMAT_VERSION, **fields}, path)
