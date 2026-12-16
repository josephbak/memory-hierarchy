#include <iostream>
#include <vector>
#include <algorithm>
#include "common.h"
    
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

template <std::size_t TILE, std::size_t CHUNK>
void matmul_tiled_copy(const std::vector<float>& A, const std::vector<float>& B,
                        std::vector<float>& C, std::size_t& bytes_loaded) {
// call: matmul_tiled_copy<64, 128>(A, B, C, bytes);

    static_assert(M % TILE == 0 && N % TILE == 0 && K % CHUNK == 0);
    // a_buf, b_buf, c_buf here
    std::vector<float> a_buf(TILE * CHUNK);
    std::vector<float> b_buf(CHUNK * TILE);
    std::vector<float> c_buf(TILE * TILE);

    for (std::size_t ti = 0; ti < M; ti += TILE){
        for (std::size_t tj = 0; tj < N; tj += TILE){
            // zero c_buf
            std::fill(c_buf.begin(), c_buf.end(), 0.0f);
            for (std::size_t kc = 0; kc < K; kc += CHUNK) {
                // copy A piece → a_buf  (TILE rows, each CHUNK floats, row stride K)
                for (std::size_t r = 0; r < TILE; ++r) {
                    std::copy_n(A.begin() + (ti + r) * K + kc,   // source: A row ti+r, column kc
                                CHUNK,                            // CHUNK floats
                                a_buf.begin() + r * CHUNK);       // dest: row r of a_buf
                }
                // copy B piece → b_buf  (CHUNK rows, each TILE floats, row stride N)
                for (std::size_t p = 0; p < CHUNK; ++p) {
                    std::copy_n(B.begin() + (kc + p) * N + tj,   // source: B row kc+p, column tj
                                TILE,                            // TILE floats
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

template <std::size_t TILE, std::size_t CHUNK>
void run_one(const std::vector<float>& A, const std::vector<float>& B,
                        std::vector<float>& C, const std::vector<float>& C_ref) {
    
    std::cout << "TILE: " << TILE << "\n";
    std::cout << "CHUNK: " << CHUNK << "\n";

    std::fill(C.begin(), C.end(), std::numeric_limits<float>::quiet_NaN());
    
    std::size_t bytes = 0;
    matmul_tiled_copy<TILE, CHUNK> (A, B, C, bytes);
    
    int diff_cnt = 0;
    for (std::size_t i = 0; i < C.size(); ++i) {
        if (C[i] != C_ref[i]) diff_cnt++;
    }
    
    std::size_t dummy = 0;
    double t_tiled = time_best_ms([&] { matmul_tiled_copy<TILE, CHUNK>(A, B, C, dummy); }, 5);


    std::cout << "bytes counted: " << bytes << "\n";
    std::cout << "working set: " << sizeof(float) * (2 * TILE * CHUNK + TILE * TILE) / 1024 << " KiB\n";
    std::cout << "Elapsed (tiled): " << t_tiled << " ms\n";
    std::cout << "diff count is: " << diff_cnt << "\n";
    std::cout << "---------------------------------------------\n";
}




int main() {
    
    std::vector<float> A(M * K);
    std::vector<float> B(K * N);
    std::vector<float> C(M * N);
    std::vector<float> C_ref(M * N);

    fill(A);
    fill(B);
    
    matmul_naive(A, B, C_ref);
    
    run_one<32, 64>(A, B, C, C_ref);
    run_one<64, 128>(A, B, C, C_ref);
    run_one<64, 256>(A, B, C, C_ref);
    run_one<128, 128>(A, B, C, C_ref);
    run_one<128, 256>(A, B, C, C_ref);
    

    double t_ikj = time_best_ms([&] { matmul_ikj(A, B, C); }, 5); 
    std::cout << "Elapsed (ikj): " << t_ikj << " ms\n";
}