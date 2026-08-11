// Go model-serving API.
// ---------------------
// A high-throughput inference server in Go. In the platform, the model is
// trained in Python (data-parallel) and its learned weights are served here —
// Go is used for serving because it handles high concurrency with low latency,
// exactly what an inference endpoint needs.
//
// This serves a linear model (weights loaded at startup) and exposes:
//   POST /predict   -> {"features": [..]} -> {"prediction": x}
//   GET  /health
//   GET  /metrics   -> request count + running latency stats
package main

import (
	"encoding/json"
	"log"
	"net/http"
	"os"
	"sync"
	"sync/atomic"
	"time"
)

// The served model: a simple linear model w·x + b.
type Model struct {
	Weights []float64
	Bias    float64
}

func (m *Model) Predict(features []float64) (float64, bool) {
	if len(features) != len(m.Weights) {
		return 0, false // shape mismatch
	}
	sum := m.Bias
	for i, f := range features {
		sum += m.Weights[i] * f
	}
	return sum, true
}

// Server holds the model and thread-safe metrics.
type Server struct {
	model      *Model
	requests   int64
	totalNanos int64
	mu         sync.Mutex
}

type predictRequest struct {
	Features []float64 `json:"features"`
}
type predictResponse struct {
	Prediction float64 `json:"prediction"`
}

func (s *Server) predict(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "use POST", http.StatusMethodNotAllowed)
		return
	}
	start := time.Now()

	var req predictRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "bad json", http.StatusBadRequest)
		return
	}
	pred, ok := s.model.Predict(req.Features)
	if !ok {
		http.Error(w, "feature length mismatch", http.StatusBadRequest)
		return
	}

	// Update metrics atomically (safe under concurrent requests).
	atomic.AddInt64(&s.requests, 1)
	atomic.AddInt64(&s.totalNanos, time.Since(start).Nanoseconds())

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(predictResponse{Prediction: pred})
}

func (s *Server) health(w http.ResponseWriter, r *http.Request) {
	json.NewEncoder(w).Encode(map[string]string{"status": "ok"})
}

func (s *Server) metrics(w http.ResponseWriter, r *http.Request) {
	n := atomic.LoadInt64(&s.requests)
	total := atomic.LoadInt64(&s.totalNanos)
	avg := int64(0)
	if n > 0 {
		avg = total / n
	}
	json.NewEncoder(w).Encode(map[string]int64{
		"requests":        n,
		"avg_latency_nanos": avg,
	})
}

func main() {
	// A demo model (in production, load weights from the trained Python model).
	srv := &Server{model: &Model{Weights: []float64{2.0, -1.0, 0.5}, Bias: 0.0}}

	http.HandleFunc("/predict", srv.predict)
	http.HandleFunc("/health", srv.health)
	http.HandleFunc("/metrics", srv.metrics)

	port := os.Getenv("PORT")
	if port == "" {
		port = "8090"
	}
	log.Printf("serving on :%s", port)
	if err := http.ListenAndServe(":"+port, nil); err != nil {
		log.Fatal(err)
	}
}
