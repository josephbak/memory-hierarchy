#include <iostream>
#include <vector>
#include <chrono>
#include "common.h"

int main() {
    
    std::vector<float> A(M * K);
    std::vector<float> B(K * N);
    std::vector<float> C(M * N);
    
    fill(A);
    fill(B);

    // 1. Capture start time
    const auto start = std::chrono::steady_clock::now();
    // Simulate work
    matmul_naive(A, B, C);
    // 2. Capture end time
    const auto end = std::chrono::steady_clock::now();
    
    double checkSum = checksum(C);
    
    // time difference
    const std::chrono::duration<double, std::milli> elapsed = end - start;
    
    std::cout << "C[0][0] is " << C[0] << std::endl;
    std::cout << "the checksum for C is " << checkSum << std::endl;

    std::cout << "Elapsed: " << elapsed.count() << " ms\n";
}