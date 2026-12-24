# XPv4 D=128 pruning in CUDA

> **Verified on a Tesla T4 (sm_75, CUDA 13.0):** `nvcc` rc=0 and `./xp_d128`
> prints `RESULT: PASS` (arg=704246, 759/65536 chunks = 1.158 %, 0.594 ms),
> identical to the host oracle. **Reproduced on DGX Spark (GB10, sm_121):**
> `RESULT: PASS` on all 9 `SIGMA × CHUNK` sweep configs (argmax 704246 exact,
> 0 bound violations; 0.203–4.620 ms; chunk fractions 0.258 % / 1.158 % / 35.29 %
> for SIGMA 0.05 / 0.1 / 0.3).

A GPU port of the verified CPU D=128 XPv4 search: N = 2^20 keys in R^128, pages
of 256, chunks of 16, the exact dual bound

```
UB(B) = min( sum_d max(Q_d L_B[d], Q_d U_B[d]),  <Q,mu_B> + |Q| R_B )
```

and a brute-force FP32 oracle on the host to compare the argmax.

## What the kernel does

One CUDA block owns one page (16 threads, one per chunk):

1. thread 0 computes the page bound; if `UB_page < seed - dp` the whole page is
   skipped;
2. each thread computes its chunk bound; if `UB_chunk < seed - dc` the chunk is
   skipped;
3. otherwise the 16 tokens are scored exactly and the running `(score, argmax)`
   is updated with a packed `atomicMax` (monotonic float key in the high 32
   bits).

`seed` is the exact max over the 8 highest-UB pages, computed on the host. Any
token with score `> seed` lies in a page (and chunk) whose bound is `>=` its
score, so it is always scanned: the returned argmax is exact given a valid
bound. The counters `page_open` / `chunk_open` report the pruning.

## Status: CUDA verified on T4 (sm_75) and DGX Spark (GB10, sm_121), algorithm host-validated

- **Compiled and run on a Tesla T4** (sm_75, CUDA 13.0): `RESULT: PASS`, the
  CUDA argmax equals the host oracle with the same chunk fraction as
  `hostsim.c`. **Reproduced on DGX Spark GB10 (sm_121, CUDA 13.0.88):** all 9
  `SIGMA × CHUNK` sweep configs `RESULT: PASS` (argmax 704246 exact, 0 bound
  violations; 0.203–4.620 ms; chunk fractions 0.258 % / 1.158 % / 35.29 % for
  SIGMA 0.05 / 0.1 / 0.3).
- **The algorithm is validated on the host.** `hostsim.c` executes the exact
  `scan()` logic (same dual bound, same seed from the 8 highest-UB pages, same
  page gate `seed-dp` and chunk gate `seed-dc`) in plain C against a
  brute-force FP32 oracle. Measured (WSL, gcc 13.3, `SIGMA=0.1 DP=3 DC=1`):
  ```
  Oracle: arg=704246 score=39.35788
  Scan  : arg=704246 score=39.35788 | match=1 | pages 88/4096 chunks 759/65536 (1.158%) | bounds 0 viol | 7.6 ms
  RESULT: PASS
  ```
  So the decision logic in `xp_d128.cu` is correct. The CUDA plumbing
  (constant memory, shared-memory gate, packed `atomicMax`, the float-ordering
  key) was since compiled and run on a T4 with the same PASS; the sm_121
  target reproduces PASS across the full sweep on DGX Spark.
- Ties on equal scores would resolve to the larger argmax; with continuous
  random data there are none.

## Build (on a CUDA machine)

DGX Spark (GB10, Blackwell, compute capability 12.1) needs CUDA >= 13.0:

```bash
nvcc -O3 -gencode arch=compute_121,code=sm_121 xp_d128.cu -o xp_d128
./xp_d128                 # SIGMA=0.1
SIGMA=0.3 DP=2 DC=1 ./xp_d128
```

Turing/T4-era GPUs (sm_75): `nvcc -O3 -arch=sm_75 xp_d128.cu -o xp_d128`.

or `make` (defaults to sm_121; `make ARCH=-arch=sm_75` for Turing). `make CHUNK=1`
exposes the finest chunk granularity, the one lever that moves the fidelity
frontier (the CPU port measured cos 0.9993 -> 0.99998 from CHUNK=16 to 1).
The DGX
Spark is aarch64: nvcc runs natively there, but any x86-only path of the wider
XENO tree is not available on it.

Expect on the host line `RESULT: PASS` (the CUDA argmax equals the
host oracle) with a chunk fraction well below 100%. If it fails, the suspicion
order is: `f2key`/`key2f` inversion, the shared-memory gate, then the bound
math (which is the part already verified on CPU).

## License

MIT.
