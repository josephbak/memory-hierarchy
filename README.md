# memory-hierarchy

Hands-on study of tiling, data movement and double buffering on a matmul in C++,
measured on an Apple M4 (L1D 128 KiB, L2 16 MiB, 128 B cache lines), Apple clang 17, `-O2`.

Problem: C = A @ B, A 256×512, B 512×128, f32. Inputs are small integers,
so every result is exact and each version is checked with `==` against a naive reference.

| Stage | File | What it shows |
|---|---|---|
| 1 | `stage1_naive.cpp` | Naive i-j-k loop (baseline) |
| 1b | `stage1b_loop_order.cpp` | Loop order i-k-j: contiguous access + vectorization |
| 2 | `stage2_tiled_copy.cpp` | Tiling with explicit copies into small "SRAM" buffers |
| 2b | `stage2b_tile_sweep.cpp` | TILE/CHUNK sweep (working set vs bytes copied) |
| 3a | `stage3a_flat.cpp` | Tiled loop as one flat sequence of 32 steps |
| 3b | `stage3b_two_slots.cpp` | Two buffer slots, one thread (aliasing slowdown and fix) |
| 3c | `stage3c_threads.cpp` | Double buffering: copy thread ("DMA") + main thread, synchronized with semaphores |

Shared helpers (fill, naive matmul, kernel, timing): `common.h`.

## Key findings (best of 5 unless noted)
- Loop order: naive 12.1 ms → i-k-j 0.67 ms (~18×): contiguous rows enable 4-wide NEON; naive is bound by one chain of dependent adds.
- Tiling with explicit copies: 0.39–0.45 ms (TILE 64, CHUNK 128). "Working set fits in L1" did *not* explain the speed (sweep).
- Aliasing: indexing buffers by a run-time slot made the kernel ~3.4× slower; `__restrict` on the kernel removed it.
- Double buffering (3c): correct over 100 runs and ThreadSanitizer-clean. On this CPU copies are <10% of a step,
  so overlap gains little; the 3c kernel runs ~2.7× slower than in 3b (open, suspected cross-core data movement).

Details, hypotheses and corrections: `notes.md`.

## Build
    clang++ -std=c++20 -O2 -Wall -Wextra -o stage3c stage3c_threads.cpp && ./stage3c
    # race check
    clang++ -std=c++20 -O1 -g -fsanitize=thread -o stage3c_tsan stage3c_threads.cpp && ./stage3c_tsan