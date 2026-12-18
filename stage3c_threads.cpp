#include <iostream>
#include <array>
#include <chrono>
#include <limits>
#include <thread>
#include <semaphore>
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

// void matmul_threads(const std::vector<float>& A, const std::vector<float>& B, 
//     std::vector<float>& C,  std::size_t& bytes_loaded){
void matmul_threads(const std::vector<float>& A, const std::vector<float>& B, 
    std::vector<float>& C,  std::size_t& bytes_loaded, double& wait_ms, double& compute_ms){
    std::array<std::vector<float>, 2> a_bufs = { std::vector<float>(TILE * CHUNK), std::vector<float>(TILE * CHUNK) };
    std::array<std::vector<float>, 2> b_bufs = { std::vector<float>(CHUNK * TILE), std::vector<float>(CHUNK * TILE) };
    std::vector<float> c_buf(TILE * TILE);

    std::counting_semaphore<2> ready_to_fill(2);     // both slots start empty
    std::counting_semaphore<2> ready_to_compute(0);  // nothing filled yet
    
    std::thread copier([&] {                  // thread 2 starts here and runs this loop:
        for (std::size_t s = 0; s < NUM_STEPS; ++s) {
            ready_to_fill.acquire();                    // wait for an empty slot
            const std::size_t slot = s % 2;
            copy_step(A, B, s, a_bufs[slot], b_bufs[slot], bytes_loaded);
            ready_to_compute.release();                 // slot is filled
        }
    });                                       // ← returns at once; main thread continues below

    
    for (std::size_t s = 0; s < NUM_STEPS; ++s) {   // main thread runs this loop AT THE SAME TIME:
        const auto t0 = std::chrono::steady_clock::now();
        ready_to_compute.acquire();
        const auto t1 = std::chrono::steady_clock::now();
        const std::size_t slot = s % 2;
        if (slot == 0) compute_step(s, a_bufs[0], b_bufs[0], c_buf, C);
        else           compute_step(s, a_bufs[1], b_bufs[1], c_buf, C);
        const auto t2 = std::chrono::steady_clock::now();
        wait_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        compute_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
        ready_to_fill.release();
    }

    copier.join();                            // wait for thread 2 to finish
}

int main() {
    std::vector<float> A(M * K);
    std::vector<float> B(K * N);
    std::vector<float> C(M * N);
    std::vector<float> C_ref(M * N);

    fill(A);
    fill(B);
    matmul_naive(A, B, C_ref);
    
    long total_mismatches = 0;
    double dummy_w = 0, dummy_c = 0;
    std::size_t bytes = 0;                     // declared outside, so it still exists after the loop
    for (int run = 0; run < 100; ++run) {
        std::fill(C.begin(), C.end(), std::numeric_limits<float>::quiet_NaN());
        bytes = 0;                             // reset each run
        matmul_threads(A, B, C, bytes, dummy_w, dummy_c);       // starts a new copier thread each time
        for (std::size_t i = 0; i < C.size(); ++i)
            if (C[i] != C_ref[i]) ++total_mismatches;
    }

    // print total_mismatches: expected 0
    std::cout << "total_mismatches: " << total_mismatches << "\n";
    // print bytes: expect 2,097,152
    std::cout << "bytes counted: " << bytes << "\n";
    
    std::size_t dummy = 0;
    double w_ms = 0, c_ms = 0;
    double dw = 0, dc = 0;
    matmul_threads(A, B, C, dummy, dw, dc);              // warm-up
    for (int r = 0; r < 5; ++r) matmul_threads(A, B, C, dummy, w_ms, c_ms);
    std::cout << "wait: " << w_ms / 5 << " ms, compute: " << c_ms / 5 << " ms\n";
    // double t_threads = time_best_ms([&] { matmul_threads(A, B, C, dummy, w_ms, c_ms); }, 5);
    // std::cout << "Elapsed (thread): " << t_threads << " ms\n";
}