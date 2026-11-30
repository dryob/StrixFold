#include "metrics.hpp"

#include <array>
#include <iostream>
#include <limits>

int main() {
    const std::array<float, 3> ref{0.f, 2.f, -8.f};
    const auto equal = compare(ref, ref);
    if (!equal.pass() || equal.max_abs != 0 || equal.max_rel != 0 || equal.rmse != 0) return 1;
    const auto mismatch = compare(ref, std::array<float, 3>{-0.f, 1.f, -4.f});
    if (mismatch.pass() || mismatch.bit_diffs != 3 || mismatch.nonfinite || mismatch.max_abs != 4
        || mismatch.max_rel != 0.5 || std::abs(mismatch.rmse - std::sqrt(17.0 / 3)) > 1e-15) return 2;
    const std::array<float, 1> nan{std::numeric_limits<float>::quiet_NaN()};
    const auto unwritten = compare(nan, nan);
    if (unwritten.pass() || unwritten.bit_diffs || unwritten.nonfinite != 1) return 3;
    const std::array<double, 20> samples{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 99};
    if (nearest_rank(samples, 50) != 10 || nearest_rank(samples, 95) != 19) return 4;
    std::cout << "PASS: exact bits, error summaries, nonfinite gate and nearest-rank percentiles\n";
}
