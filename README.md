# memory-hierarchy

Hands-on study of tiling and memory-hierarchy effects on a matmul in C++,
measured on an Apple M4 (L1D 128 KiB, L2 16 MiB, 128 B cache lines).

Problem: C = A @ B, A 256×512, B 512×128, f32. Inputs are small integers,
so every result is exact and each version is checked with `==` against a naive reference.

| Stage | File | What it shows |
|---|---|---|
| 1 | `stage1_naive.cpp` | Naive i-j-k loop (baseline) |
| 1b | `stage1b_loop_order.cpp` | Loop order i-k-j: contiguous access + vectorization |
| 2 | `stage2_tiled_copy.cpp` | Tiling with explicit copies into small "SRAM" buffers |

Results so far (best of 5, clang++ -O2): naive 12.1 ms · i-k-j 0.68 ms · tiled (64×64, chunk 128) 0.44 ms.
Notes, hypotheses and corrections: `notes.md`.

Build: `clang++ -std=c++20 -O2 -Wall -Wextra -o stage2 stage2_tiled_copy.cpp`