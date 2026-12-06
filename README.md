# XPv4 D=128 pruning in CUDA

> **COMPILE-UNVERIFIED.** This code was written on a machine with **no GPU and
> no `nvcc`**. It has **never been compiled and never been run**. Its CUDA
> correctness is unproven. Build and check it on a CUDA machine before trusting
> it.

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

## Status: unverified

- **Not compiled, not run.** `nvcc` is absent and there is no GPU where this was
  written.
- The bound algebra and the stop rule mirror the CPU ports, which are verified
  (0 bound violations, exact argmax against a brute-force oracle). The CUDA
  plumbing (constant memory, shared-memory gate, packed `atomicMax`, the
  float-ordering key) is hand-checked only.
- Ties on equal scores would resolve to the larger argmax; with continuous
  random data there are none.

## Build (on a CUDA machine)

```bash
nvcc -O3 -arch=sm_75 xp_d128.cu -o xp_d128
./xp_d128                 # SIGMA=0.1
SIGMA=0.3 DP=2 DC=1 ./xp_d128
```

or `make`. Expect on the host line `RESULT: PASS` (the CUDA argmax equals the
host oracle) with a chunk fraction well below 100%. If it fails, the suspicion
order is: `f2key`/`key2f` inversion, the shared-memory gate, then the bound
math (which is the part already verified on CPU).

## License

MIT.
