package main

import (
	"math"
	"testing"
)

func TestPredict(t *testing.T) {
	m := &Model{Weights: []float64{2.0, -1.0, 0.5}, Bias: 1.0}

	// 2*1 + (-1)*2 + 0.5*4 + 1 = 2 - 2 + 2 + 1 = 3
	got, ok := m.Predict([]float64{1, 2, 4})
	if !ok {
		t.Fatal("expected prediction to succeed")
	}
	if math.Abs(got-3.0) > 1e-9 {
		t.Errorf("expected 3.0, got %v", got)
	}
}

func TestPredictShapeMismatch(t *testing.T) {
	m := &Model{Weights: []float64{1.0, 2.0}, Bias: 0}
	if _, ok := m.Predict([]float64{1.0}); ok {
		t.Error("expected shape mismatch to fail")
	}
}
