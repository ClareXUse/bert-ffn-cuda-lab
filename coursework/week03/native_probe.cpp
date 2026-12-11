// Test driver for the Week 2 CPU candidate. Files contain native float32 values.
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../工具/candidate.hpp"

int main(int argc, char** argv) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    if (argc != 5) return 2;
    int n, hidden;
    try {
        n = std::stoi(argv[1]);
        hidden = std::stoi(argv[2]);
    } catch (const std::logic_error&) {
        return 2;
    }
    if (n < 1 || n > 10000000 || hidden < 1 || n % hidden != 0) return 2;

    std::ifstream input(argv[3], std::ios::binary);
    std::vector<float> x(n), bias(hidden);
    if (!input.read(reinterpret_cast<char*>(x.data()), n * sizeof(float)) ||
        !input.read(reinterpret_cast<char*>(bias.data()), hidden * sizeof(float)) ||
        input.peek() != std::char_traits<char>::eof()) return 3;

    constexpr float sentinel = -12345.0f;
    constexpr int guard = 128;
    std::vector<float> result(n + 2 * guard, sentinel);
    candidate(x.data(), bias.data(), result.data() + guard, n, hidden);
    for (int i = 0; i < guard; ++i) {
        if (result[i] != sentinel || result[guard + n + i] != sentinel) return 4;
    }

    std::ofstream output(argv[4], std::ios::binary);
    output.write(reinterpret_cast<const char*>(result.data() + guard), n * sizeof(float));
    output.close();
    return output ? 0 : 5;
}
