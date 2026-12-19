#include <limits>

// CPU performance variant. Keep the original shared index/GPU implementation intact.
extern "C" int fused_bias_relu(const float* x, const float* b, float* y, int n, int h) noexcept {
    if (!x || !b || !y || n <= 0 || h <= 0 || n % h != 0 ||
        n > std::numeric_limits<int>::max() - 127) {
        return 1;
    }
    for (int row = 0; row < n; row += h) {
        for (int col = 0; col < h; ++col) {
            const float value = x[row + col] + b[col];
            y[row + col] = value > 0.f ? value : 0.f;
        }
    }
    return 0;
}
