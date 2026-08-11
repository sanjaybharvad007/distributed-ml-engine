"""
Tests proving the distributed training is CORRECT — the key claim is that
data-parallel training converges to the same answer as single-node training.
"""
import numpy as np
from src.data_parallel import (
    train_distributed, train_single_node, all_reduce, shard_data,
)


def make_data(seed=0, n=400):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    true_w = np.array([2.0, -1.0, 0.5])
    y = X @ true_w + rng.normal(scale=0.01, size=n)
    return X, y, true_w


def test_distributed_recovers_true_weights():
    X, y, true_w = make_data()
    w = train_distributed(X, y, n_workers=4, lr=0.05, epochs=2000)
    assert np.allclose(w, true_w, atol=0.05)


def test_distributed_matches_single_node():
    # THE key correctness property: N workers give ~the same result as 1 node.
    X, y, _ = make_data(seed=1)
    w_dist = train_distributed(X, y, n_workers=4, lr=0.05, epochs=1000)
    w_single = train_single_node(X, y, lr=0.05, epochs=1000)
    assert np.allclose(w_dist, w_single, atol=1e-6)


def test_all_reduce_averages():
    g1 = np.array([1.0, 2.0])
    g2 = np.array([3.0, 4.0])
    avg = all_reduce([g1, g2])
    assert np.allclose(avg, [2.0, 3.0])


def test_sharding_covers_all_data():
    X, y, _ = make_data(n=100)
    shards = shard_data(X, y, 4)
    total = sum(len(yb) for _, yb in shards)
    assert total == 100
