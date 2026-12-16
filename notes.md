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

## Stage 2b: TILE/CHUNK sweep (best of 5, 3 passes, stable order)
| TILE/CHUNK | working set | bytes | time |
|---|---|---|---|
| 64/128 | 80 KiB | 2 MiB | 0.39 ms |
| 64/256 | 144 KiB | 2 MiB | 0.39 ms |
| 32/64 | 20 KiB | 4 MiB | 0.46 ms |
| 128/128 | 192 KiB | 1 MiB | 0.53 ms |
| 128/256 | 320 KiB | 1 MiB | 0.56 ms |
- REJECTED: "fits in L1 → fast". CHUNK 128 vs 256 identical despite crossing 128 KiB.
- Open: why TILE 128 is slower despite the fewest bytes. Next: split copy vs kernel time.
- Single runs swing up to ~2×; trust only orderings stable across passes.
- Lesson: zsh `echo ===` triggers equals-expansion; quote it.