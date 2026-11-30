#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>

struct Errors {
    std::size_t bit_diffs = 0, nonfinite = 0;
    double max_abs = 0, max_rel = 0, rmse = 0;
    bool pass() const { return bit_diffs == 0 && nonfinite == 0; }
};

inline Errors compare(std::span<const float> ref, std::span<const float> got) {
    if (ref.size() != got.size() || ref.empty()) throw std::logic_error("invalid comparison size");
    Errors errors;
    double squares = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        errors.bit_diffs += std::bit_cast<std::uint32_t>(ref[i]) != std::bit_cast<std::uint32_t>(got[i]);
        const double a = ref[i], b = got[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            ++errors.nonfinite;
            continue;
        }
        const double diff = std::abs(a - b), scale = std::max(std::abs(a), std::abs(b));
        errors.max_abs = std::max(errors.max_abs, diff);
        errors.max_rel = std::max(errors.max_rel, scale == 0 ? 0 : diff / scale);
        squares += diff * diff;
    }
    if (errors.nonfinite < ref.size()) errors.rmse = std::sqrt(squares / (ref.size() - errors.nonfinite));
    return errors;
}

inline double nearest_rank(std::span<const double> sorted, unsigned percentile) {
    if (sorted.empty() || percentile < 1 || percentile > 100) throw std::logic_error("invalid percentile");
    return sorted[(percentile * sorted.size() + 99) / 100 - 1];
}
