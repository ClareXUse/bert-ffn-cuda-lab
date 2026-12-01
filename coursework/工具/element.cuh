#pragma once
#ifdef __CUDACC__
#define PORTABLE_FN __host__ __device__
#else
#define PORTABLE_FN
#endif

// 第2周补全边界判断、偏置广播和激活。起点只复制有效元素。
PORTABLE_FN inline void element(int i, const float* x, const float* b, float* y, int n, int h) {
    if (i < n) y[i] = x[i];
    (void)b;
    (void)h;
}
