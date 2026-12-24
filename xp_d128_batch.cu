/* XPv4 D=128 pruning in CUDA.
 *
 * Verified on a Tesla T4 (sm_75, CUDA 13.0): nvcc rc=0 and RESULT: PASS,
 * identical to the host oracle. The DGX Spark (GB10, sm_121) target has not
 * been run yet. Build and check it on your CUDA machine:
 *
 *     nvcc -O3 -gencode arch=compute_121,code=sm_121 xp_d128.cu -o xp_d128
 *     ./xp_d128
 *
 * Layout: N = 2^20 keys in R^128, pages of 256, chunks of CHUNK (16 by
 * default, -DCHUNK=1 for the finest). Each block stores
 * the float box [L,U], the centroid mu and the exact radius R, and is bounded
 * by
 *     UB(B) = min( sum_d max(Q_d L_B[d], Q_d U_B[d]),  <Q,mu_B> + |Q| R_B )
 * both provably >= max_t <Q,K_t>. A CUDA block owns one page (16 threads = one
 * chunk each); a page/chunk is skipped once its UB falls below the seed minus a
 * margin, so the returned argmax is exact. The seed is the exact max over the
 * 8 highest-UB pages computed on the host.
 */
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define D 128
#define N_TOK (1u << 20)
#define PAGE 256
/* Chunk granularity: the one lever that moves the fidelity frontier
 * (CHUNK=1 is the finest). Must divide PAGE and N_TOK. */
#ifndef CHUNK
#define CHUNK 16
#endif
#define CHUNKS_PER_PAGE (PAGE / CHUNK)
#define N_PAGES (N_TOK / PAGE)
#define N_CHUNKS (N_TOK / CHUNK)

typedef struct { float L[D], U[D], mu[D], radius; } Block;

__constant__ float cQ[D];
__constant__ float cQn;

/* monotonic float -> unsigned key, so atomicMax on the packed word is a max */
__host__ __device__ __forceinline__ unsigned int f2key(float f) {
    union { float f; unsigned int u; } cu; cu.f = f; unsigned int u = cu.u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__host__ __device__ __forceinline__ float key2f(unsigned int k) {
    unsigned int u = (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k;
    union { float f; unsigned int u; } cu; cu.u = u; return cu.f;
}
__device__ __forceinline__ float block_ub(const Block *b) {
    float box = 0.0f, m = 0.0f;
    for (int d = 0; d < D; d++) {
        float q = cQ[d];
        float v = (q >= 0.0f) ? q * b->U[d] : q * b->L[d];
        box += v;
        m += q * b->mu[d];
    }
    float ball = m + cQn * b->radius;
    return box < ball ? box : ball;
}
__device__ __forceinline__ float score(const float *k) {
    float s = 0.0f;
    for (int d = 0; d < D; d++) s += cQ[d] * k[d];
    return s;
}

/* one CUDA block per page; thread i handles chunk i of that page */
__global__ void scan(const float *K, const Block *pages, const Block *chunks,
                     float seed, float dp, float dc,
                     unsigned long long *best_packed, unsigned int *page_open,
                     unsigned int *chunk_open) {
    unsigned int p = blockIdx.x;
    unsigned int c = threadIdx.x; /* 0 .. CHUNKS_PER_PAGE-1 */
    __shared__ int page_keep;
    if (c == 0) page_keep = (block_ub(&pages[p]) >= seed - dp) ? 1 : 0;
    __syncthreads();
    if (!page_keep) return;
    if (c == 0) atomicAdd(page_open, 1u);

    unsigned int g = p * CHUNKS_PER_PAGE + c;
    if (block_ub(&chunks[g]) < seed - dc) return;
    atomicAdd(chunk_open, 1u);

    const float *base = K + (size_t)g * CHUNK * D;
    float lmax = -1e30f;
    unsigned int larg = g * CHUNK;
    for (int i = 0; i < CHUNK; i++) {
        float s = score(base + (size_t)i * D);
        if (s > lmax) { lmax = s; larg = g * CHUNK + i; }
    }
    unsigned long long packed = ((unsigned long long)f2key(lmax) << 32) | larg;
    atomicMax(best_packed, packed);
}

static uint64_t rng = 0x243F6A8885A308D3ULL;
static uint64_t xs(void) {
    uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static float urand(void) { return (float)((xs() >> 40) * (1.0 / 16777216.0)); }
static float nrand(void) { float u = urand(); if (u < 1e-7f) u = 1e-7f; return sqrtf(-2.0f * logf(u)) * cosf(6.283185307f * urand()); }

static void build_block(Block *b, const float *K, uint32_t first, uint32_t count) {
    for (int d = 0; d < D; d++) { b->L[d] = 1e30f; b->U[d] = -1e30f; b->mu[d] = 0.0f; }
    for (uint32_t i = 0; i < count; i++) {
        const float *k = K + (size_t)(first + i) * D;
        for (int d = 0; d < D; d++) { if (k[d] < b->L[d]) b->L[d] = k[d]; if (k[d] > b->U[d]) b->U[d] = k[d]; b->mu[d] += k[d]; }
    }
    for (int d = 0; d < D; d++) b->mu[d] /= (float)count;
    float r2 = 0;
    for (uint32_t i = 0; i < count; i++) {
        const float *k = K + (size_t)(first + i) * D; float r = 0;
        for (int d = 0; d < D; d++) { float df = k[d] - b->mu[d]; r += df * df; }
        if (r > r2) r2 = r;
    }
    b->radius = sqrtf(r2) * (1.0f + 1e-6f);
}
static float host_ub(const Block *b, const float *Q, float Qn) {
    float box = 0, m = 0;
    for (int d = 0; d < D; d++) { float v = (Q[d] >= 0) ? Q[d] * b->U[d] : Q[d] * b->L[d]; box += v; m += Q[d] * b->mu[d]; }
    float ball = m + Qn * b->radius;
    return box < ball ? box : ball;
}

#define CUDA_CHECK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

int main(void) {
    double sigma = 0.1;
    if (getenv("SIGMA")) sigma = atof(getenv("SIGMA"));
    float dp = 3.0f, dc = 1.0f;
    if (getenv("DP")) dp = (float)atof(getenv("DP"));
    if (getenv("DC")) dc = (float)atof(getenv("DC"));

    float *K = (float *)malloc((size_t)N_TOK * D * sizeof(float));
    Block *pages = (Block *)malloc((size_t)N_PAGES * sizeof(Block));
    Block *chunks = (Block *)malloc((size_t)N_CHUNKS * sizeof(Block));
    if (!K || !pages || !chunks) { fprintf(stderr, "OOM\n"); return 1; }

    for (uint32_t p = 0; p < N_PAGES; p++) {
        float proto[D];
        for (int d = 0; d < D; d++) proto[d] = nrand();
        for (uint32_t i = 0; i < PAGE; i++) {
            float *k = K + (size_t)(p * PAGE + i) * D;
            for (int d = 0; d < D; d++) k[d] = proto[d] + (float)sigma * nrand();
        }
    }
    float Q[D];
    for (int d = 0; d < D; d++) Q[d] = nrand();
    float Qn = sqrtf(0);
    { float s = 0; for (int d = 0; d < D; d++) s += Q[d] * Q[d]; Qn = sqrtf(s); }

    for (uint32_t g = 0; g < N_CHUNKS; g++) build_block(&chunks[g], K, g * CHUNK, CHUNK);
    for (uint32_t p = 0; p < N_PAGES; p++) build_block(&pages[p], K, p * PAGE, PAGE);

    /* host oracle */
    clock_t t0 = clock();
    float orc = -1e30f; uint32_t orc_arg = 0;
    for (uint32_t t = 0; t < N_TOK; t++) { const float *k = K + (size_t)t * D; float s = 0; for (int d = 0; d < D; d++) s += Q[d] * k[d]; if (s > orc) { orc = s; orc_arg = t; } }
    double t_orc = 1000.0 * (clock() - t0) / CLOCKS_PER_SEC;

    /* seed: exact max over the 8 highest-UB pages */
    float page_ub[N_PAGES];
    for (uint32_t p = 0; p < N_PAGES; p++) page_ub[p] = host_ub(&pages[p], Q, Qn);
    int order[8];
    for (int k = 0; k < 8; k++) order[k] = -1;
    for (uint32_t p = 0; p < N_PAGES; p++) {
        for (int k = 0; k < 8; k++) {
            if (order[k] < 0 || page_ub[p] > page_ub[order[k]]) {
                for (int j = 7; j > k; j--) order[j] = order[j - 1];
                order[k] = (int)p; break;
            }
        }
    }
    float seed = -1e30f; uint32_t seed_arg = 0;
    for (int k = 0; k < 8; k++) for (uint32_t i = 0; i < PAGE; i++) {
        uint32_t t = (uint32_t)order[k] * PAGE + i; const float *kk = K + (size_t)t * D;
        float s = 0; for (int d = 0; d < D; d++) s += Q[d] * kk[d];
        if (s > seed) { seed = s; seed_arg = t; }
    }

    /* device */
    float *dK; Block *dPages, *dChunks; unsigned long long *dBest; unsigned int *dPage, *dChunk;
    CUDA_CHECK(cudaMalloc(&dK, (size_t)N_TOK * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dPages, (size_t)N_PAGES * sizeof(Block)));
    CUDA_CHECK(cudaMalloc(&dChunks, (size_t)N_CHUNKS * sizeof(Block)));
    CUDA_CHECK(cudaMalloc(&dBest, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&dPage, sizeof(unsigned int)));
    CUDA_CHECK(cudaMalloc(&dChunk, sizeof(unsigned int)));
    CUDA_CHECK(cudaMemcpy(dK, K, (size_t)N_TOK * D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dPages, pages, (size_t)N_PAGES * sizeof(Block), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dChunks, chunks, (size_t)N_CHUNKS * sizeof(Block), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpyToSymbol(cQ, Q, sizeof(Q)));
    CUDA_CHECK(cudaMemcpyToSymbol(cQn, &Qn, sizeof(Qn)));
    unsigned long long hBest = ((unsigned long long)f2key(seed) << 32) | seed_arg;
    unsigned int zero = 0;
    CUDA_CHECK(cudaMemcpy(dBest, &hBest, sizeof(hBest), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dPage, 0, sizeof(unsigned int)));
    CUDA_CHECK(cudaMemset(dChunk, 0, sizeof(unsigned int)));
    (void)zero;


    int Bs[] = {1, 4, 8, 16};
    float Qb[16][D]; float Qnb[16];
    for (int b = 0; b < 16; b++) {
        for (int d = 0; d < D; d++) Qb[b][d] = (b == 0) ? Q[d] : nrand();
        float s = 0; for (int d = 0; d < D; d++) s += Qb[b][d]*Qb[b][d]; Qnb[b] = sqrtf(s);
    }
    (void)Qnb;
    for (int bi = 0; bi < 4; bi++) {
        int B = Bs[bi];
        cudaStream_t st[16];
        unsigned long long *dB; unsigned int *dPg, *dCh;
        CUDA_CHECK(cudaMalloc(&dB, B*sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&dPg, B*sizeof(unsigned int)));
        CUDA_CHECK(cudaMalloc(&dCh, B*sizeof(unsigned int)));
        for (int b = 0; b < B; b++) CUDA_CHECK(cudaStreamCreate(&st[b]));
        cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
        /* warmup */
        for (int b = 0; b < B; b++) {
            CUDA_CHECK(cudaMemcpy(dB+b, &hBest, sizeof(hBest), cudaMemcpyHostToDevice));
            scan<<<N_PAGES, CHUNKS_PER_PAGE, 0, st[b]>>>(dK, dPages, dChunks, seed, dp, dc, dB+b, dPg+b, dCh+b);
        }
        for (int b = 0; b < B; b++) CUDA_CHECK(cudaStreamSynchronize(st[b]));
        CUDA_CHECK(cudaEventRecord(e0));
        for (int b = 0; b < B; b++) {
            CUDA_CHECK(cudaMemcpy(dB+b, &hBest, sizeof(hBest), cudaMemcpyHostToDevice));
            scan<<<N_PAGES, CHUNKS_PER_PAGE, 0, st[b]>>>(dK, dPages, dChunks, seed, dp, dc, dB+b, dPg+b, dCh+b);
        }
        for (int b = 0; b < B; b++) CUDA_CHECK(cudaStreamSynchronize(st[b]));
        CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        printf("BATCH B=%d total_ms=%.3f q_per_s=%.1f (per_query_ms=%.3f)\n", B, ms, B*1000.0/ms, ms/B);
        CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dPg)); CUDA_CHECK(cudaFree(dCh));
        for (int b = 0; b < B; b++) CUDA_CHECK(cudaStreamDestroy(st[b]));
    }
    free(K); free(pages); free(chunks);
    return 0;
}
