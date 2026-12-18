# Notes: measurements, hypotheses, corrections

Machine: Apple M4, L1D 128 KiB, L2 16 MiB, cache line 128 B (sysctl). Apple clang 17, -O2.

## Methods (what made results trustworthy)
- Exact inputs ((index % 7) − 3) → compare every element with `==` against a naive reference.
- Fill C with NaN before a checked run, so unwritten elements count as mismatches.
- Timing: one warm-up, then best of 5 (`time_best_ms`). Single runs swung up to ~2×.
- Change one thing per experiment; trust only orderings stable across repeated passes.
- Threads: repeat the correctness check 100 times; run ThreadSanitizer.
- Vectorizer remarks: `-Rpass=loop-vectorize -Rpass-missed=loop-vectorize -Rpass-analysis=loop-vectorize`.

## Stage 1: naive i-j-k
- C[0][0] = 1031, checksum = 1052 (exact).
- 18.9 ms single run; 12.1 ms best of 5 (stage 1b) → ~1.4 G multiply-adds/s.
- Correction: B's stride is not the main cost. Each 128 B line serves 32 consecutive j and stays in L1.
  Main cost: one chain of dependent multiply-adds per C element (no reordering without fast-math);
  -Rpass: "vectorization not beneficial" for the k loop.

## Stage 1b: loop order i-k-j
- 0.67 ms best of 5, ~18× faster than naive, identical results.
- Inner loop walks contiguous rows of B and C; vectorized 4-wide (fmla.4s), many independent C updates.
- Verified with -Rpass remarks and .loc line info in the assembly.

## Stage 2: tiled with explicit copies (TILE=64, CHUNK=128)
- 0 mismatches; bytes copied 2,097,152 (= 8 tiles × 4 chunks × 64 KiB).
- 0.445 ms vs i-k-j 0.682 ms (same run) → ~1.5× faster. My prediction (tiled slower) was wrong.
- Hypothesis "80 KiB working set fits in L1, i-k-j's 256 KiB B doesn't" → REJECTED by stage 2b.

## Stage 2b: TILE/CHUNK sweep (best of 5, 3 passes, stable order)
| TILE/CHUNK | working set | bytes | time |
|---|---|---|---|
| 64/128 | 80 KiB | 2 MiB | 0.39 ms |
| 64/256 | 144 KiB | 2 MiB | 0.39 ms |
| 32/64 | 20 KiB | 4 MiB | 0.46 ms |
| 128/128 | 192 KiB | 1 MiB | 0.53 ms |
| 128/256 | 320 KiB | 1 MiB | 0.56 ms |
- Bytes copied depend only on TILE (each A element copied 128/TILE times, each B element 256/TILE times).
- CHUNK 128 vs 256 identical despite crossing 128 KiB → "fits in L1 → fast" rejected.
- Open (parked): why TILE 128 is slower despite the fewest bytes.

## Stage 3a: one flat loop over 32 steps
- step s → tile s/4, chunk s%4; zero c_buf at chunk 0, write back at the last chunk.
- 0 mismatches, 2,097,152 bytes, ~0.40 ms (= stage 2).

## Stage 3b: two slots, one thread
- copy_step / compute_step split; slot = s % 2. ~1.33 ms total, 3.4× slower than 3a.
- Split timing: copy ~0.04 ms, compute ~1.38 ms → the kernel got slower, not the copies.
- slot = 0 → fast; if/else giving each call a fixed buffer → compute 0.37 ms, fast.
- -Rpass: kernel j-loop vectorized (width 4, interleave 4) in BOTH builds → not "no vectorization".
- Cause: aliasing. With b_bufs[slot] the compiler can't prove c_buf and the B buffer don't overlap.
  CONFIRMED: kernel with __restrict pointers → slow build 1.40 → 0.52 ms compute.
- Likely mechanism (unverified): with proof of no overlap, the C row stays in registers across the p loop.
- Rejected along the way: my cache-set-conflict hypothesis (each step uses only one 80 KiB slot).

## Stage 3c: copy thread + semaphores (double buffering)
- ready_to_fill (starts 2) / ready_to_compute (starts 0); copier: acquire fill → copy → release compute;
  main: acquire compute → compute → release fill; join at the end.
- Correct: 0 mismatches over 100 runs; bytes 2,097,152; ThreadSanitizer clean.
- Main thread: wait ~0.01 ms, compute ~1.45 ms (vs ~0.5 ms for the same kernel in 3b; averages of 5).
- NOT aliasing (__restrict didn't help); probably not core type (QoS USER_INTERACTIVE didn't help).
  Main suspect (unverified, parked): slot data written on the copier's core must move to the main core's cache.
- Copies are <10% of a step here, so overlap can save at most ~10%. On an NPU, copies from DRAM are
  often as long as compute, which is where double buffering pays off.

## Lessons
- zsh: `echo ===` triggers equals-expansion; quote it.
- Aliasing knowledge can cost 3×: give the compiler fixed buffers or promise no overlap (__restrict).
- Include what you use; `compile_flags.txt` tells clangd the build flags (-std=c++20).