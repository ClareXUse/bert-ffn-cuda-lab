#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include "candidate.hpp"

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    const std::string mode = argv[1];
    if (mode != "base" && mode != "candidate") return 2;
    const int tokens = std::stoi(argv[2]), h = std::stoi(argv[3]);
    if (tokens < 1 || h < 1 || tokens > 10000000 / h) return 2;
    const int n = tokens * h;
    // Allocate the full intermediate only for the unfused path, outside timing.
    std::vector<float> x(n), b(h), tmp(mode == "base" ? n : 0), y(n), ref(n);
    for (int j = 0; j < h; ++j) b[j] = float(j % 13 - 6) / 16;
    for (int i = 0; i < n; ++i) {
        x[i] = float(i % 97 - 48) / 32;
        ref[i] = std::max(0.f, x[i] + b[i % h]);
    }
    volatile float guard = 0;
    std::cout << "trial,us,max_abs\n" << std::setprecision(10);
    for (int k = -10; k < 50; ++k) {
        auto start = std::chrono::steady_clock::now();
        if (mode == "base") {
            for (int i = 0; i < n; ++i) tmp[i] = x[i] + b[i % h];
            for (int i = 0; i < n; ++i) y[i] = std::max(0.f, tmp[i]);
        } else {
            candidate(x.data(), b.data(), y.data(), n, h);
        }
        auto end = std::chrono::steady_clock::now();
        float err = 0;
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(y[i])) return 3;
            err = std::max(err, std::abs(y[i] - ref[i]));
        }
        guard = y[k < 0 ? 0 : k % n];
        if (k >= 0) std::cout << k << ',' << std::chrono::duration<double,std::micro>(end-start).count() << ',' << err << '\n';
        if (err > 1e-6f) return 4;
    }
    (void)guard;
}
