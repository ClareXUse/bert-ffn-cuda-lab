#include "element.cuh"
// 相邻线程访问相邻列，尾块由共享逐元素函数保护。
__global__ void bias_relu(const float* x, const float* b, float* y, int n, int h) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    element(i, x, b, y, n, h);
}
