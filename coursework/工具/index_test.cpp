// 用标准 C++ 检查 CUDA 入口的索引、尾块和写入范围。
#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>
#define __global__
struct Axis { int x; };
Axis blockIdx{}, blockDim{}, threadIdx{};
#include "kernel.cu"
int main() {
    for (int n : {1, 127, 128, 129, 5383}) {
        const int h = n == 5383 ? 769 : 1;
        std::vector<float> x(n, 1.f), b(h, -.5f), y(n + 128, -9.f);
        blockDim.x = 128;
        for (blockIdx.x = 0; blockIdx.x * blockDim.x < n; ++blockIdx.x)
            for (threadIdx.x = 0; threadIdx.x < blockDim.x; ++threadIdx.x)
                bias_relu(x.data(), b.data(), y.data(), n, h);
        for (int i = 0; i < int(y.size()); ++i)
            if (y[i] != (i < n ? .5f : -9.f)) {
                std::cerr << "FAIL n=" << n << " i=" << i << '\n';
                return 1;
            }
    }
    std::cout << "PASS\n";
}
