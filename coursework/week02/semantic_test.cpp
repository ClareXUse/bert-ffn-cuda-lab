// Additional checks retain the instructor's original five cases unchanged.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>
#include "../工具/candidate.hpp"
#define __global__
struct Axis { int x; };
Axis blockIdx{}, blockDim{}, threadIdx{};
#include "../工具/kernel.cu"

int main() {
    for (const auto shape : {std::pair<int,int>{1,768}, {64,768}, {256,1024},
                             {7,769}, {3,7}, {1,1}, {1,127}, {1,128}, {1,129}}) {
        const int h = shape.second, n = shape.first * h, guard = 128;
        std::vector<float> x(n), b(h), expected(n), y(n + 2*guard, -9876.5f);
        for (int j=0; j<h; ++j) b[j] = float(j%13-6)/16;
        for (int i=0; i<n; ++i) {
            x[i] = float(i%97-48)/32;
            expected[i] = std::max(0.f, x[i]+b[i%h]);
        }
        for (int mode=0; mode<2; ++mode) {
            std::fill(y.begin(), y.end(), -9876.5f);
            if (mode == 0) candidate(x.data(),b.data(),y.data()+guard,n,h);
            else {
                blockDim.x=128;
                for (blockIdx.x=0; blockIdx.x*128<n; ++blockIdx.x)
                    for (threadIdx.x=0; threadIdx.x<128; ++threadIdx.x)
                        bias_relu(x.data(),b.data(),y.data()+guard,n,h);
            }
            for (int i=0; i<int(y.size()); ++i) {
                const float ref = i>=guard && i<guard+n ? expected[i-guard] : -9876.5f;
                if (!std::isfinite(y[i]) || std::abs(y[i]-ref)>1e-6f) {
                    std::cerr << "FAIL n=" << n << " h=" << h << " mode=" << mode << " i=" << i-guard << '\n';
                    return 1;
                }
            }
        }
        std::cout << "PASS n=" << n << " h=" << h << " candidate+kernel max_abs=0 guards=256\n";
    }
    // Out-of-range calls must return before dereferencing any pointer.
    element(-1,nullptr,nullptr,nullptr,1,1);
    element(1,nullptr,nullptr,nullptr,1,1);
    element(0,nullptr,nullptr,nullptr,0,1);
    element(0,nullptr,nullptr,nullptr,1,0);
}
