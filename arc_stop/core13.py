"""Minimal, causal ARC-Stop inference reference.

This module contains only the public runtime contract: Core13 feature
construction, the 649-parameter score head, and the frozen patience-2 policy.
It never reads events, hidden state, a future endpoint, or suffix logits.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max(axis=-1, keepdims=True)
    probability = np.exp(shifted)
    return probability / probability.sum(axis=-1, keepdims=True)


def _statistics(logits: np.ndarray) -> tuple[np.ndarray, ...]:
    probability = _softmax(logits)
    ordered_probability = np.sort(probability, axis=-1)
    msp = ordered_probability[..., -1]
    margin = msp - ordered_probability[..., -2]
    entropy_confidence = 1.0 - (
        -(probability * np.log(np.clip(probability, 1e-15, 1.0))).sum(axis=-1)
        / math.log(probability.shape[-1])
    )
    ordered_logits = np.sort(logits, axis=-1)
    mean = logits.mean(axis=-1)
    std = logits.std(axis=-1)
    scale = np.maximum(std, 1e-6)
    normalized_margin = (ordered_logits[..., -1] - ordered_logits[..., -2]) / scale
    top1_zscore = (ordered_logits[..., -1] - mean) / scale
    concentration = np.square(probability).sum(axis=-1)
    return msp, margin, entropy_confidence, normalized_margin, std, top1_zscore, concentration


def core13_features(cumulative_logits: np.ndarray, max_steps: int | None = None) -> np.ndarray:
    """Return the 13 causal features for every observed prefix.

    Args:
        cumulative_logits: ``[rows, observed_steps, classes]`` cumulative
            class-support vectors. Only the supplied prefix is accessed.
        max_steps: Global dataset horizon used for time normalization. It must
            not be replaced by a sample-specific future endpoint.
    """
    logits = np.asarray(cumulative_logits, dtype=np.float64)
    if logits.ndim != 3 or logits.shape[-1] < 2:
        raise ValueError("logits must have shape [rows, steps, classes>=2]")
    if not np.isfinite(logits).all():
        raise ValueError("logits contain non-finite values")

    rows, steps, _ = logits.shape
    horizon = int(max_steps if max_steps is not None else steps)
    if horizon < steps:
        raise ValueError("max_steps cannot be shorter than the observed prefix")

    elapsed = np.broadcast_to(np.arange(1, steps + 1, dtype=np.float64), (rows, steps))
    step_logits = np.empty_like(logits)
    step_logits[:, 0] = logits[:, 0]
    for index in range(1, steps):
        step_logits[:, index] = (index + 1) * logits[:, index] - index * logits[:, index - 1]

    cumulative = _statistics(logits)
    step = _statistics(step_logits)
    winner = logits.argmax(axis=-1)
    step_winner = step_logits.argmax(axis=-1)
    row_index = np.arange(rows)[:, None]
    time_index = np.arange(steps)[None, :]
    winner_value = step_logits[row_index, time_index, winner]
    other = step_logits.copy()
    other[row_index, time_index, winner] = -np.inf
    signed_support = (
        winner_value - other.max(axis=-1)
    ) / np.maximum(step_logits.std(axis=-1), 1e-6)
    agreement = (step_winner == winner).astype(np.float64)

    features = np.stack(
        (
            elapsed / float(horizon),
            np.log1p(elapsed) / math.log1p(float(horizon)),
            *cumulative,
            agreement,
            signed_support,
            step[0] - cumulative[0],
            step[1] - cumulative[1],
        ),
        axis=-1,
    )
    if features.shape != (rows, steps, 13) or not np.isfinite(features).all():
        raise RuntimeError("Core13 feature contract failed")
    return features


class Core13RiskHead(nn.Module):
    """Physical ``13 -> 24 -> 12 -> 1`` harmful-revision score head."""

    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(13, 24),
            nn.ReLU(),
            nn.Linear(24, 12),
            nn.ReLU(),
            nn.Linear(12, 1),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.network(value).squeeze(-1)


def patience2_exit(
    scores: np.ndarray,
    winners: np.ndarray,
    threshold: float,
    start_index: int,
    lengths: np.ndarray | None = None,
) -> np.ndarray:
    """Apply two-step low-score persistence with Natural-Full fallback.

    Indices are zero based. A release at ``t`` requires legal candidates at
    ``t-1`` and ``t``, both scores at or below ``threshold``, and the same
    predicted winner. Otherwise the returned exit is the natural endpoint.
    """
    score = np.asarray(scores, dtype=np.float64)
    winner = np.asarray(winners)
    if score.ndim != 2 or winner.shape != score.shape:
        raise ValueError("scores and winners must have shape [rows, steps]")
    rows, steps = score.shape
    endpoint = (
        np.full(rows, steps, dtype=np.int64)
        if lengths is None
        else np.asarray(lengths, dtype=np.int64)
    )
    if endpoint.shape != (rows,) or np.any(endpoint < 1) or np.any(endpoint > steps):
        raise ValueError("invalid natural endpoints")

    exits = endpoint - 1
    for row in range(rows):
        last = int(endpoint[row]) - 1
        first = max(int(start_index), 1)
        for current in range(first, last + 1):
            if (
                score[row, current - 1] <= threshold
                and score[row, current] <= threshold
                and winner[row, current - 1] == winner[row, current]
            ):
                exits[row] = current
                break
    return exits

