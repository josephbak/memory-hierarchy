#include <iostream>
#include <array>
#include <cstdint>
#include <chrono>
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

void copy_step(const std::vector<float>& A, const std::vector<float>& B, std::size_t s,
    std::vector<float>& a_buf, std::vector<float>& b_buf, std::size_t& bytes_loaded){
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
    }

void compute_step(std::size_t s, const std::vector<float>& a_buf, const std::vector<float>& b_buf,
    std::vector<float>& c_buf, std::vector<float>& C){
    Step step = step_coords(s);
    if (step.kc == 0) {
        // new tile starts: zero c_buf
        std::fill(c_buf.begin(), c_buf.end(), 0.0f);
    }
    // call the kernel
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

// void matmul_double(const std::vector<float>& A, const std::vector<float>& B, 
//     std::vector<float>& C,  std::size_t& bytes_loaded)
    
void matmul_double(const std::vector<float>& A, const std::vector<float>& B,
                std::vector<float>& C, std::size_t& bytes_loaded,
                double& copy_ms, double& compute_ms){

    std::array<std::vector<float>, 2> a_bufs = { std::vector<float>(TILE * CHUNK), std::vector<float>(TILE * CHUNK) };
    std::array<std::vector<float>, 2> b_bufs = { std::vector<float>(CHUNK * TILE), std::vector<float>(CHUNK * TILE) };
    std::vector<float> c_buf(TILE * TILE);
    
    // for (auto* p : {a_bufs[0].data(), a_bufs[1].data(), b_bufs[0].data(), b_bufs[1].data(), c_buf.data()}) {
    // std::cout << std::hex << reinterpret_cast<std::uintptr_t>(p)
    //           << "  mod 16 KiB = " << std::dec << (reinterpret_cast<std::uintptr_t>(p) % 16384) << "\n";
    //         }

    for (std::size_t s = 0; s < NUM_STEPS; ++s) {
        const std::size_t slot = s % 2;
        // const std::size_t slot = 0;   // experiment: always slot 0 (was s % 2)
        const auto t0 = std::chrono::steady_clock::now();
        copy_step(A, B, s, a_bufs[slot], b_bufs[slot], bytes_loaded);
        const auto t1 = std::chrono::steady_clock::now();
        // #ifdef SLOW_SLOT
        //         compute_step(s, a_bufs[slot], b_bufs[slot], c_buf, C);          // slow: slot chosen at run time
        // #else
        //         if (slot == 0) compute_step(s, a_bufs[0], b_bufs[0], c_buf, C); // fast: fixed buffer per branch
        //         else           compute_step(s, a_bufs[1], b_bufs[1], c_buf, C);
        // #endif
        // compute_step(s, a_bufs[slot], b_bufs[slot], c_buf, C);
        if (slot == 0) compute_step(s, a_bufs[0], b_bufs[0], c_buf, C);
        else           compute_step(s, a_bufs[1], b_bufs[1], c_buf, C);
        const auto t2 = std::chrono::steady_clock::now();
        copy_ms    += std::chrono::duration<double, std::milli>(t1 - t0).count();
        compute_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
        // copy_step(A, B, s, a_bufs[slot], b_bufs[slot], bytes_loaded);
        // compute_step(s, a_bufs[slot], b_bufs[slot], c_buf, C);
    }
}

int main() {
    std::vector<float> A(M * K);
    std::vector<float> B(K * N);
    std::vector<float> C(M * N);
    std::vector<float> C_ref(M * N);

    fill(A);
    fill(B);
    
    
    // matmul_naive(A, B, C_ref);

    // std::fill(C.begin(), C.end(), std::numeric_limits<float>::quiet_NaN());
    // std::size_t bytes = 0;
    // matmul_double(A, B, C, bytes);   // the function adds into `bytes`
    
    // int diff_cnt = 0;
    // for (std::size_t i = 0; i < C.size(); ++i) {
    //     if (C[i] != C_ref[i]) diff_cnt++;
    // }
    
    // std::size_t dummy = 0;
    // double t_double = time_best_ms([&] { matmul_double(A, B, C, dummy); }, 5);
    
    // // print bytes: expect 2,097,152
    // std::cout << "bytes counted: " << bytes << "\n";
    // std::cout << "Elapsed (double): " << t_double << " ms\n";
    // std::cout << "diff count is: " << diff_cnt << "\n";
    
    double c_ms = 0, k_ms = 0, d1 = 0, d2 = 0;
    std::size_t d3 = 0;
    matmul_double(A, B, C, d3, d1, d2);              // warm-up
    for (int r = 0; r < 5; ++r) matmul_double(A, B, C, d3, c_ms, k_ms);
    std::cout << "copy: " << c_ms / 5 << " ms, compute: " << k_ms / 5 << " ms\n";
}