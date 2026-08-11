"""demo.py — show distributed training converging to the same result as single-node."""
import numpy as np
from src.data_parallel import train_distributed, train_single_node

rng = np.random.default_rng(0)
X = rng.normal(size=(800, 3))
true_w = np.array([2.0, -1.0, 0.5])
y = X @ true_w + rng.normal(scale=0.01, size=800)

print("True weights          :", true_w)
for workers in [1, 2, 4, 8]:
    w = train_distributed(X, y, n_workers=workers, lr=0.05, epochs=1500)
    err = np.linalg.norm(w - true_w)
    print(f"Distributed ({workers} workers): {np.round(w, 4)}  |err|={err:.5f}")

single = train_single_node(X, y, lr=0.05, epochs=1500)
print("Single-node baseline  :", np.round(single, 4))
print("\nKey property: all worker counts converge to the SAME weights.")
