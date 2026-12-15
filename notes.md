## Stage 1: naive i-j-k matmul (256×512 @ 512×128, f32)
- Correctness: C[0][0] = 1031, checksum = 1052 (exact; inputs are small integers)
- Time: ~18.9 ms on M4, clang++ -O2 → ~0.9 G multiply-adds/s (a few % of one core)
- Likely causes: B read with stride 512 B in the inner loop (poor cache-line use);
  strict-order float sum along k (one dependency chain)
  
  ## Stage 2: tiled with explicit copies (TILE=64, CHUNK=128)
- Correct: 0 mismatches vs naive; bytes copied = 2,097,152 (= 8 tiles × 4 chunks × 64 KiB)
- Time (best of 5): tiled 0.445 ms vs ikj 0.682 ms → tiled ~1.5× faster (~38 vs ~25 G MAC/s)
- My prediction (tiled slower) was wrong. Hypothesis: ikj sweeps all of B (256 KiB) per C row,
  more than L1; tiled works on 80 KiB (a_buf 32 + b_buf 32 + c_buf 16), which fits in L1.
- To test: check L1 size (sysctl), then sweep TILE/CHUNK past it.