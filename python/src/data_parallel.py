"""
data_parallel.py
----------------
The core mechanic of DISTRIBUTED DATA-PARALLEL training, implemented from
scratch so the key idea is visible and testable — no GPU cluster required.

The idea (this is exactly what PyTorch DDP / Horovod do under the hood):
  1. Split a batch of data across N workers ("shards").
  2. Each worker computes gradients on ITS shard independently.
  3. ALL-REDUCE: average the gradients across all workers.
  4. Every worker applies the SAME averaged gradient -> models stay in sync.

Because averaging gradients over shards equals computing the gradient on the
full batch, N workers train on N times the data per step without diverging.
We demonstrate this on a real (small) linear-regression training loop and show
that distributed training converges to the same answer as single-node.
"""

from __future__ import annotations

import numpy as np


def shard_data(X: np.ndarray, y: np.ndarray, n_workers: int):
    """Split the dataset into n_workers roughly-equal shards."""
    return list(zip(np.array_split(X, n_workers), np.array_split(y, n_workers)))


def local_gradient(w: np.ndarray, Xb: np.ndarray, yb: np.ndarray) -> np.ndarray:
    """
    Compute the MSE-loss gradient for linear regression on one shard.
    grad = (2/n) * X^T (Xw - y)
    """
    n = len(yb)
    if n == 0:
        return np.zeros_like(w)
    preds = Xb @ w
    return (2.0 / n) * Xb.T @ (preds - yb)


def all_reduce(gradients: list[np.ndarray]) -> np.ndarray:
    """
    All-reduce = average the gradients across workers. This is the single most
    important primitive in distributed training; every worker ends up with the
    same averaged gradient.
    """
    return np.mean(np.stack(gradients), axis=0)


def train_distributed(X: np.ndarray, y: np.ndarray, n_workers: int = 4,
                      lr: float = 0.01, epochs: int = 500) -> np.ndarray:
    """
    Simulate synchronous data-parallel training across n_workers.
    Returns the learned weight vector.
    """
    w = np.zeros(X.shape[1])
    shards = shard_data(X, y, n_workers)

    for _ in range(epochs):
        # Each worker computes its local gradient (in reality, in parallel).
        grads = [local_gradient(w, Xb, yb) for Xb, yb in shards]
        # All-reduce: average across workers.
        avg_grad = all_reduce(grads)
        # Every worker applies the same update -> models stay identical.
        w = w - lr * avg_grad
    return w


def train_single_node(X: np.ndarray, y: np.ndarray,
                      lr: float = 0.01, epochs: int = 500) -> np.ndarray:
    """Baseline: ordinary single-node gradient descent (for comparison)."""
    w = np.zeros(X.shape[1])
    for _ in range(epochs):
        w = w - lr * local_gradient(w, X, y)
    return w
