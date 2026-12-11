#include <limits>
#include "../工具/candidate.hpp"

extern "C" int fused_bias_relu(const float* x, const float* b, float* y, int n, int h) noexcept {
    if (!x || !b || !y || n <= 0 || h <= 0 || n % h != 0 ||
        n > std::numeric_limits<int>::max() - 127) {
        return 1;
    }
    candidate(x, b, y, n, h);
    return 0;
}
