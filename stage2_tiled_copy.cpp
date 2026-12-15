#include <iostream>
#include <vector>
#include <algorithm>
#include "common.h"
    
constexpr std::size_t TILE = 64, CHUNK = 128;
static_assert(M % TILE == 0 && N % TILE == 0 && K % CHUNK == 0);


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

void matmul_tiled_copy(const std::vector<float>& A, const std::vector<float>& B,
                        std::vector<float>& C, std::size_t& bytes_loaded) {

    // a_buf, b_buf, c_buf here
    std::vector<float> a_buf(TILE * CHUNK);
    std::vector<float> b_buf(CHUNK * TILE);
    std::vector<float> c_buf(TILE * TILE);

    for (std::size_t ti = 0; ti < M; ti += TILE){
        for (std::size_t tj = 0; tj <N; tj += TILE){
            // zero c_buf
            std::fill(c_buf.begin(), c_buf.end(), 0.0f);
            for (std::size_t kc = 0; kc < K; kc += CHUNK) {
                // copy A piece → a_buf  (TILE rows, each CHUNK floats, row stride K)
                for (std::size_t r = 0; r < TILE; ++r) {
                    std::copy_n(A.begin() + (ti + r) * K + kc,   // source: A row ti+r, column kc
                                CHUNK,                            // 128 floats
                                a_buf.begin() + r * CHUNK);       // dest: row r of a_buf
                }
                // copy B piece → b_buf  (CHUNK rows, each TILE floats, row stride N)
                for (std::size_t p = 0; p < CHUNK; ++p) {
                    std::copy_n(B.begin() + (kc + p) * N + tj,   // source: B row kc+p, column tj
                                TILE,                            // 64 floats
                                b_buf.begin() + p * TILE);       // dest: row p of b_buf
                }
                bytes_loaded += sizeof(float) * (a_buf.size() + b_buf.size());
                kernel_ikj_acc(a_buf, b_buf, c_buf, TILE, CHUNK, TILE);
            }
            // write c_buf → C  (TILE rows, each TILE floats, row stride N)
            for (std::size_t r = 0; r < TILE; ++r) {
                std::copy_n(c_buf.begin() + r * TILE, 
                            TILE,                
                            C.begin() + (ti + r) * N + tj);
            }
        }
    }
}

int main() {
    
    std::vector<float> A(M * K);
    std::vector<float> B(K * N);
    std::vector<float> C(M * N);
    std::vector<float> C_ref(M * N);

    fill(A);
    fill(B);
    
    matmul_naive(A, B, C_ref);
    std::size_t bytes = 0;
    matmul_tiled_copy(A, B, C, bytes);   // the function adds into `bytes`
    
    int diff_cnt = 0;
    for (std::size_t i = 0; i < C.size(); ++i) {
        if (C[i] != C_ref[i]) diff_cnt++;
    }

    std::size_t dummy = 0;
    double t_ikj = time_best_ms([&] { matmul_ikj(A, B, C); }, 5); 
    double t_tiled = time_best_ms([&] { matmul_tiled_copy(A, B, C, dummy); }, 5);


    // print bytes: expect 2,097,152
    std::cout << "bytes counted: " << bytes << "\n";

    std::cout << "Elapsed (ikj): " << t_ikj << " ms\n";
    std::cout << "Elapsed (tiled): " << t_tiled << " ms\n";
    
    std::cout << "diff count is: " << diff_cnt << "\n";
    std::cout << "tiled time / ikj time: " << t_tiled / t_ikj << "\n";
}