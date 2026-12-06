/* Host simulation of xp_d128.cu's scan() -- plain C, no CUDA.
 *
 * The CUDA kernel cannot be compiled here (no GPU, no nvcc), but its ALGORITHM
 * can be executed on the host with the exact same logic: same page/chunk dual
 * bound, same seed = exact max over the 8 highest-UB pages, same page gate
 * (seed - dp) and chunk gate (seed - dc). This program runs that logic against
 * a brute-force FP32 oracle. If it reports PASS, the algorithm in xp_d128.cu is
 * validated; only the CUDA plumbing (constant memory, shared gate, atomicMax)
 * stays unverified.
 *
 * Build/run:  gcc -O3 -march=native hostsim.c -o hostsim -lm && ./hostsim
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define D 128
#define N_TOK (1u << 20)
#define PAGE 256
#define CHUNK 16
#define CHUNKS_PER_PAGE (PAGE / CHUNK)
#define N_PAGES (N_TOK / PAGE)
#define N_CHUNKS (N_TOK / CHUNK)

typedef struct { float L[D], U[D], mu[D], radius; } Block;

static uint64_t rng = 0x243F6A8885A308D3ULL;
static uint64_t xs(void) { uint64_t z = (rng += 0x9E3779B97F4A7C15ULL); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31); }
static float urand(void) { return (float)((xs() >> 40) * (1.0 / 16777216.0)); }
static float nrand(void) { float u = urand(); if (u < 1e-7f) u = 1e-7f; return sqrtf(-2.0f * logf(u)) * cosf(6.283185307f * urand()); }
static double now_ms(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6; }

static float *K, Qg[D], Qn;

static inline float dot128(const float *a, const float *b) { float s = 0; for (int d = 0; d < D; d++) s += a[d] * b[d]; return s; }
static inline float exact_score(uint32_t t) { return dot128(Qg, K + (size_t)t * D); }
/* identical bound to xp_d128.cu block_ub() */
static inline float block_ub(const Block *b) {
    float box = 0.0f, m = 0.0f;
    for (int d = 0; d < D; d++) { float q = Qg[d]; float v = (q >= 0.0f) ? q * b->U[d] : q * b->L[d]; box += v; m += q * b->mu[d]; }
    float ball = m + Qn * b->radius;
    return box < ball ? box : ball;
}
static void build_block(Block *b, uint32_t first, uint32_t count) {
    for (int d = 0; d < D; d++) { b->L[d] = 1e30f; b->U[d] = -1e30f; b->mu[d] = 0; }
    for (uint32_t i = 0; i < count; i++) { const float *k = K + (size_t)(first + i) * D; for (int d = 0; d < D; d++) { if (k[d] < b->L[d]) b->L[d] = k[d]; if (k[d] > b->U[d]) b->U[d] = k[d]; b->mu[d] += k[d]; } }
    for (int d = 0; d < D; d++) b->mu[d] /= count;
    float r2 = 0; for (uint32_t i = 0; i < count; i++) { const float *k = K + (size_t)(first + i) * D; float r = 0; for (int d = 0; d < D; d++) { float df = k[d] - b->mu[d]; r += df * df; } if (r > r2) r2 = r; }
    b->radius = sqrtf(r2) * (1.0f + 1e-6f);
}

int main(void) {
    double sigma = 0.1; if (getenv("SIGMA")) sigma = atof(getenv("SIGMA"));
    float dp = 3.0f, dc = 1.0f; if (getenv("DP")) dp = (float)atof(getenv("DP")); if (getenv("DC")) dc = (float)atof(getenv("DC"));

    K = malloc((size_t)N_TOK * D * sizeof(float));
    Block *pages = malloc((size_t)N_PAGES * sizeof(Block));
    Block *chunks = malloc((size_t)N_CHUNKS * sizeof(Block));

    for (uint32_t p = 0; p < N_PAGES; p++) {
        float proto[D]; for (int d = 0; d < D; d++) proto[d] = nrand();
        for (uint32_t i = 0; i < PAGE; i++) { float *k = K + (size_t)(p * PAGE + i) * D; for (int d = 0; d < D; d++) k[d] = proto[d] + (float)sigma * nrand(); }
    }
    for (int d = 0; d < D; d++) Qg[d] = nrand();
    Qn = sqrtf(dot128(Qg, Qg));
    for (uint32_t g = 0; g < N_CHUNKS; g++) build_block(&chunks[g], g * CHUNK, CHUNK);
    for (uint32_t p = 0; p < N_PAGES; p++) build_block(&pages[p], p * PAGE, PAGE);

    /* oracle */
    float orc = -1e30f; uint32_t orc_arg = 0;
    for (uint32_t t = 0; t < N_TOK; t++) { float s = exact_score(t); if (s > orc) { orc = s; orc_arg = t; } }

    /* seed: exact max over the 8 highest-UB pages (same as the .cu) */
    float page_ub[N_PAGES]; for (uint32_t p = 0; p < N_PAGES; p++) page_ub[p] = block_ub(&pages[p]);
    int order[8]; for (int k = 0; k < 8; k++) order[k] = -1;
    for (uint32_t p = 0; p < N_PAGES; p++) for (int k = 0; k < 8; k++) if (order[k] < 0 || page_ub[p] > page_ub[order[k]]) { for (int j = 7; j > k; j--) order[j] = order[j - 1]; order[k] = (int)p; break; }
    float seed = -1e30f; uint32_t seed_arg = 0;
    for (int k = 0; k < 8; k++) for (uint32_t i = 0; i < PAGE; i++) { uint32_t t = (uint32_t)order[k] * PAGE + i; float s = exact_score(t); if (s > seed) { seed = s; seed_arg = t; } }

    /* scan(): page gate seed-dp, chunk gate seed-dc, track best */
    double t0 = now_ms();
    float best = seed; uint32_t best_arg = seed_arg;
    uint32_t page_open = 0, chunk_open = 0;
    for (uint32_t p = 0; p < N_PAGES; p++) {
        if (block_ub(&pages[p]) < seed - dp) continue;
        page_open++;
        for (uint32_t c = 0; c < CHUNKS_PER_PAGE; c++) {
            uint32_t g = p * CHUNKS_PER_PAGE + c;
            if (block_ub(&chunks[g]) < seed - dc) continue;
            chunk_open++;
            for (uint32_t i = 0; i < CHUNK; i++) { uint32_t t = g * CHUNK + i; float s = exact_score(t); if (s > best) { best = s; best_arg = t; } }
        }
    }
    double ms = now_ms() - t0;

    long viol = 0;
    for (uint32_t p = 0; p < N_PAGES; p++) { float ub = block_ub(&pages[p]); for (uint32_t i = 0; i < PAGE; i++) if (exact_score(p * PAGE + i) > ub + 1e-3f) viol++; }
    for (uint32_t g = 0; g < N_CHUNKS; g++) { float ub = block_ub(&chunks[g]); for (uint32_t i = 0; i < CHUNK; i++) if (exact_score(g * CHUNK + i) > ub + 1e-3f) viol++; }

    printf("Host simulation of xp_d128.cu scan()  (D=%d N=%u sigma=%.3f dp=%.2f dc=%.2f)\n", D, N_TOK, sigma, dp, dc);
    printf("Oracle: arg=%u score=%.5f\n", orc_arg, orc);
    printf("Scan  : arg=%u score=%.5f | match=%d | pages %u/%u chunks %u/%u (%.3f%%) | bounds %ld viol | %.1f ms\n",
           best_arg, best, best_arg == orc_arg ? 1 : 0, page_open, N_PAGES, chunk_open, N_CHUNKS,
           100.0 * (double)chunk_open / N_CHUNKS, viol, ms);
    printf("RESULT: %s\n", (viol == 0 && best_arg == orc_arg) ? "PASS" : "FAIL");
    return (viol == 0 && best_arg == orc_arg) ? 0 : 1;
}
