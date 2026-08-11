// inference.hpp — fast C++ inference kernel for the trained model.
// Python trains (data-parallel all-reduce); this C++ kernel is the latency-
// critical prediction path. Linear model + batched version + numerically
// stable softmax + argmax — the core inference math, testable without a GPU.
#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace mlinfer {

inline double predict(const std::vector<double>& weights, double bias,
                      const std::vector<double>& features) {
    if (weights.size() != features.size())
        throw std::invalid_argument("feature/weight size mismatch");
    double sum = bias;
    for (std::size_t i = 0; i < weights.size(); ++i)
        sum += weights[i] * features[i];
    return sum;
}

inline std::vector<double> predict_batch(
    const std::vector<double>& weights, double bias,
    const std::vector<std::vector<double>>& batch) {
    std::vector<double> out;
    out.reserve(batch.size());
    for (const auto& row : batch) out.push_back(predict(weights, bias, row));
    return out;
}

// Numerically-stable softmax (subtract max to avoid exp overflow).
inline std::vector<double> softmax(const std::vector<double>& logits) {
    if (logits.empty()) return {};
    double m = logits[0];
    for (double v : logits) m = std::max(m, v);
    std::vector<double> e(logits.size());
    double s = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i) { e[i] = std::exp(logits[i] - m); s += e[i]; }
    for (double& x : e) x /= s;
    return e;
}

inline std::size_t argmax(const std::vector<double>& scores) {
    if (scores.empty()) throw std::invalid_argument("empty scores");
    std::size_t best = 0;
    for (std::size_t i = 1; i < scores.size(); ++i)
        if (scores[i] > scores[best]) best = i;
    return best;
}

}  // namespace mlinfer
