#include <iostream>
#include "common.h"

constexpr std::size_t TILE = 64, CHUNK = 128;
constexpr std::size_t TILES_PER_ROW   = N / TILE;    // 2
constexpr std::size_t CHUNKS_PER_TILE = K / CHUNK;   // 4
constexpr std::size_t NUM_STEPS = (M / TILE) * TILES_PER_ROW * CHUNKS_PER_TILE;  // 32
static_assert(M % TILE == 0 && N % TILE == 0 && K % CHUNK == 0);

struct Step { std::size_t ti, tj, kc; };
Step step_coords(std::size_t s){
    std::size_t t = s / CHUNKS_PER_TILE;
    std::size_t c = s % CHUNKS_PER_TILE;

    Step step;
    step.ti = (t / TILES_PER_ROW) * TILE;
    step.tj = (t % TILES_PER_ROW) * TILE;
    step.kc = c * CHUNK;
    return step;
}

void matmul_flat(const std::vector<float>& A, const std::vector<float>& B, 
    std::vector<float>& C,  std::size_t& bytes_loaded) {
    // a_buf, b_buf, c_buf here
    std::vector<float> a_buf(TILE * CHUNK);
    std::vector<float> b_buf(CHUNK * TILE);
    std::vector<float> c_buf(TILE * TILE);

    for (std::size_t s = 0; s < NUM_STEPS; ++s){
        Step step = step_coords(s);
        // copy A piece → a_buf  (TILE rows, each CHUNK floats, row stride K)
        for (std::size_t r = 0; r < TILE; ++r) {
            std::copy_n(A.begin() + (step.ti + r) * K + step.kc,   // source: A row ti+r, column kc
                        CHUNK,                            // CHUNK floats
                        a_buf.begin() + r * CHUNK);       // dest: row r of a_buf
        }
        // copy B piece → b_buf  (CHUNK rows, each TILE floats, row stride N)
        for (std::size_t p = 0; p < CHUNK; ++p) {
            std::copy_n(B.begin() + (step.kc + p) * N + step.tj,   // source: B row kc+p, column tj
                        TILE,                            // TILE floats
                        b_buf.begin() + p * TILE);       // dest: row p of b_buf
        }
        bytes_loaded += sizeof(float) * (a_buf.size() + b_buf.size());

        if (step.kc == 0) {
            // new tile starts: zero c_buf
            std::fill(c_buf.begin(), c_buf.end(), 0.0f);
        }
        // kernel_ikj_acc(a_buf, b_buf, c_buf, TILE, CHUNK, TILE);
        kernel_ikj_acc(a_buf.data(), b_buf.data(), c_buf.data(), TILE, CHUNK, TILE);
        if (step.kc == K - CHUNK) {
            // write c_buf → C  (TILE rows, each TILE floats, row stride N)
            for (std::size_t r = 0; r < TILE; ++r) {
                std::copy_n(c_buf.begin() + r * TILE, 
                            TILE,                
                            C.begin() + (step.ti + r) * N + step.tj);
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

    std::fill(C.begin(), C.end(), std::numeric_limits<float>::quiet_NaN());
    std::size_t bytes = 0;
    matmul_flat(A, B, C, bytes);   // the function adds into `bytes`
    
    int diff_cnt = 0;
    for (std::size_t i = 0; i < C.size(); ++i) {
        if (C[i] != C_ref[i]) diff_cnt++;
    }
    
    std::size_t dummy = 0;
    double t_flat = time_best_ms([&] { matmul_flat(A, B, C, dummy); }, 5);
    
    // print bytes: expect 2,097,152
    std::cout << "bytes counted: " << bytes << "\n";
    std::cout << "Elapsed (flat): " << t_flat << " ms\n";
    std::cout << "diff count is: " << diff_cnt << "\n";
}