<div align="center">

# 🧠 distributed-ml-engine

**Distributed data-parallel training + a Go serving API.**

The real all-reduce training mechanic, from scratch — plus a concurrent inference server.

`Python` · `C++` · `Go` · `distributed systems`

</div>

---

## What it is

Two halves of an ML platform, each showing the real mechanism rather than
calling a black-box library:

- **Distributed data-parallel training (Python)** — the all-reduce gradient
  averaging that PyTorch DDP / Horovod do under the hood, implemented and
  proven correct.
- **Model serving API (Go)** — a concurrent, low-latency inference server for
  the trained model.

---

## The core idea: data-parallel training

```
 batch ──split──▶ shard 1 ─▶ worker computes local gradient ─┐
              └──▶ shard 2 ─▶ worker computes local gradient ─┤
              └──▶ shard N ─▶ worker computes local gradient ─┤
                                                              ▼
                                              ALL-REDUCE (average gradients)
                                                              ▼
                        every worker applies the SAME averaged gradient
                        → all models stay in sync, N× data per step
```

**Why it's correct:** averaging the gradients over shards equals the gradient
on the full batch. So N workers train on N× the data per step *without
diverging* from single-node training.

The demo proves exactly this — 1, 2, 4, and 8 workers all converge to
**identical** weights:

```
Distributed (1 workers): [ 2.0004 -0.9993  0.5002]
Distributed (8 workers): [ 2.0004 -0.9993  0.5002]
Single-node baseline  : [ 2.0004 -0.9993  0.5002]
```

That equivalence is the whole guarantee behind distributed training, shown
concretely.

---

## Go serving API

A concurrent inference server. Endpoints:

```
POST /predict   {"features": [1, 2, 4]} -> {"prediction": 3.0}
GET  /health
GET  /metrics   -> request count + average latency
```

Metrics are updated with atomics so they're correct under concurrent load —
Go's strength for high-throughput serving.

---

## Run it

**Training (Python):**
```bash
cd python
pip install -r requirements.txt
python demo.py               # shows 1/2/4/8 workers converging identically
python -m pytest -q          # 4 tests (incl. distributed == single-node)
```

**Serving (Go):**
```bash
cd go-serving
go test ./...                # unit tests
go run .                     # serves on :8090
# curl -X POST localhost:8090/predict -d '{"features":[1,2,4]}'
```

---

## Structure

```
distributed-ml-engine/
├── python/
│   ├── src/data_parallel.py   # shard -> local gradient -> all-reduce
│   └── tests/                 # proves distributed == single-node
├── cpp-inference/            # C++: fast inference kernel (predict, softmax, argmax)
│   └── include/inference.hpp
├── go-serving/
│   ├── main.go                # concurrent inference server
│   └── model_test.go
└── .github/workflows/ci.yml   # tests both languages
```

---

## Scope note

This is the **algorithmic core** — the training mechanic and serving logic —
built to be understood and defended. A production system adds real GPU workers,
a PyTorch model, network all-reduce (NCCL), GKE autoscaling, and a storage
backend. The pieces here are what those layers are built around.

---

## Possible extensions

- A real PyTorch model with `torch.distributed` instead of the NumPy demo
- Load trained weights into the Go server at startup
- gRPC serving with batching for higher throughput
- Async / asynchronous SGD as an alternative to synchronous all-reduce
