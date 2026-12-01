#pragma once
#include "element.cuh"
inline void candidate(const float* x, const float* b, float* y, int n, int h) {
    constexpr int block = 128;
    const int blocks = (n + block - 1) / block;
    for (int i = 0; i < blocks * block; ++i) element(i, x, b, y, n, h);
}
