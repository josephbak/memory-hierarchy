#pragma once                 // include this header at most once per .cpp
#include <cmath>
#include <cstddef>
#include <vector>
#include <algorithm>
#include <limits>
#include <chrono>

constexpr std::size_t M = 256, K = 512, N = 128;

inline void fill(std::vector<float>& X){
    // X[index] = (index % 7) - 3
    for (std::size_t index = 0; index < X.size(); ++index){
        X[index] = static_cast<int>(index % 7) - 3;
    }
}

inline void matmul_naive(const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C){
    // C = A @ B, i-j-k loops
    //
    
    // zeroing C
    std::fill(C.begin(), C.end(), 0.0f);

    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            for (std::size_t k = 0; k < K; ++k) {
                C[i * N + j] += A[i * K + k] * B[k * N + j];
            }
        }
    }
}

inline void matmul_ikj(const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C){
    // zeroing C
    std::fill(C.begin(), C.end(), 0.0f);

    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t k = 0; k < K; ++k) {
            float a = A[i * K + k];
            for (std::size_t j = 0; j < N; ++j) {
                C[i * N + j] += a * B[k * N + j];
            }
        }
    }
}

// c (m×n) += a (m×k) @ b (k×n); caller zeroes c
void kernel_ikj_acc(const std::vector<float>& a, const std::vector<float>& b,
                    std::vector<float>& c,
                    std::size_t m, std::size_t k, std::size_t n) {
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t p = 0; p < k; ++p) {
            const float a_ip = a[i * k + p];
            for (std::size_t j = 0; j < n; ++j) {
                c[i * n + j] += a_ip * b[p * n + j];
            }
        }
    }
}

// c (m×n) += a (m×k) @ b (k×n); caller zeroes c; a, b, c must not overlap
inline void kernel_ikj_acc(const float* __restrict a, const float* __restrict b,
                           float* __restrict c,
                           std::size_t m, std::size_t k, std::size_t n) {
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t p = 0; p < k; ++p) {
            const float a_ip = a[i * k + p];
            for (std::size_t j = 0; j < n; ++j) {
                c[i * n + j] += a_ip * b[p * n + j];
            }
        }
    }
}

inline double checksum(const std::vector<float>& C){
    double tmp = 0;
    for (float v: C) tmp += v;
    return tmp;
}

template <typename F>
double time_best_ms(F&& f, int reps){
    // call f() once (warm-up), then reps times; return the minimum ms
    f();
    
    double best = std::numeric_limits<double>::infinity();
    for (int r = 0; r < reps; ++r) {
        const auto start = std::chrono::steady_clock::now();
        f();
        const auto end = std::chrono::steady_clock::now();
        const std::chrono::duration<double, std::milli> elapsed = end - start;
        best = std::min(best, elapsed.count());
    }
    return best;
}