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

## Stage 3a/3b: flat step loop; two slots
- 3a (flat loop, one buffer pair): 0 mismatches, 2,097,152 bytes, ~0.40 ms (= stage 2).
- 3b (two slots, sequential): ~1.33 ms, 3.4× slower.
  - Split timing: copy ~0.04 ms, compute 1.38 ms → the kernel got slower, not the copies.
  - slot = 0 (one slot): fast again. if/else with a fixed buffer per branch: compute 0.37 ms, fast.
  - Cause: code generation (aliasing). With a_bufs[slot] chosen at run time, the compiler can't prove
    c_buf and the B buffer don't overlap → no fast vector code. Each branch with a known buffer → fast.
  - Rejected along the way: my cache-set-conflict hypothesis (each step only uses one 80 KiB slot).
- Copies are <10% of a step on this CPU → overlapping them (3c) can save at most ~10%.

## Stage 3b follow-up: why b_bufs[slot] is slow (parked)
- One file, two builds via -DSLOW_SLOT: slow (b_bufs[slot]) compute 1.40 ms vs fast (if/else, fixed buffer) 0.39 ms.
- -Rpass remarks: the kernel j-loop (common.h:55) is "vectorized, width 4, interleave 4" in BOTH builds
  → slowdown is not "no vectorization" (my earlier guess was wrong).
- Hypothesis: fast build keeps the C row in registers across the p loop (needs proof c_buf ≠ b buffer);
  slow build reloads/stores C every p. Check later: count loads/stores in the kernel loop in each build's asm.
- Lesson: aliasing knowledge can matter beyond vectorization; giving the compiler fixed buffers fixed it.