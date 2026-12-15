#include <iostream>
#include <vector>
#include "common.h"

int main() {
    
    std::vector<float> A(M * K);
    std::vector<float> B(K * N);
    std::vector<float> C(M * N);
    std::vector<float> C_ref(M * N);
    
    fill(A);
    fill(B);
    
    double t_naive = time_best_ms([&] { matmul_naive(A, B, C_ref); }, 5);
    double t_ikj = time_best_ms([&] { matmul_ikj(A, B, C); }, 5); 

    int diff_cnt = 0;
    for (std::size_t i = 0; i < C.size(); ++i) {
        if (C[i] != C_ref[i]) diff_cnt++;
    }
    
    std::cout << "Elapsed (naive): " << t_naive << " ms\n";
    std::cout << "Elapsed (ikj): " << t_ikj << " ms\n";
    
    std::cout << "diff count is: " << diff_cnt << "\n";
    std::cout << "the speed up is: " << t_naive / t_ikj << "\n";
}