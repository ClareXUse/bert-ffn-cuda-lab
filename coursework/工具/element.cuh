#pragma once
#ifdef __CUDACC__
#define PORTABLE_FN __host__ __device__
#else
#define PORTABLE_FN
#endif

// 行优先 FP32 Bias + ReLU；CPU 模拟与 CUDA 共用相同语义。
PORTABLE_FN inline void element(int i, const float* x, const float* b, float* y, int n, int h) {
    if (i < 0 || i >= n || h <= 0) return;
    const float value = x[i] + b[i % h];
    y[i] = value > 0.f ? value : 0.f;
}
