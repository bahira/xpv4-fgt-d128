/* XPv4 D=128 on a Fast Gauss Transform / RBF lifting.
   127-d inputs are lifted to D=128:
       K_t = [ x_t , -0.5*||x_t||^2 ]        (128 dims)
       Q   = [ q   ,  1            ]
   so  <Q,K_t> = <q,x_t> - 0.5*||x_t||^2 = -0.5*||x_t - q||^2 + 0.5*||q||^2,
   i.e. the softmax is exactly the Gaussian kernel exp(-0.5||x_t-q||^2) up to
   a constant. The XPv4 page/chunk hierarchy prunes with the exact dual bound
       UB(B) = min( sum_d max(Q_d L_B[d], Q_d U_B[d]),  <Q,mu_B> + |Q| R_B )
   both provably >= max_t <Q,K_t>. Checked against a brute-force FP32 oracle. */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define D 128
#define DIN 127
#define N_TOK (1u << 20)
#define PAGE 256
#define CHUNK 16
#define N_PAGES (N_TOK / PAGE)
#define N_CHUNKS (N_TOK / CHUNK)

static uint64_t rng = 0x243F6A8885A308D3ULL;
static uint64_t xs(void) {
    uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static float urand(void) { return (float)((xs() >> 40) * (1.0 / 16777216.0)); }
static float nrand(void) { float u = urand(); if (u < 1e-7f) u = 1e-7f; return sqrtf(-2.0f * logf(u)) * cosf(6.283185307f * urand()); }
static double now_ms(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6; }

static float  *K;       /* N*D lifted keys */
static int8_t *Vi8;     /* N*D */
static float  *Vsc;     /* N */
static float   Q[D];
static float   Qn;

typedef struct { float L[D], U[D]; float mu[D]; float radius; float vmean[D]; } Block;
static Block *pages, *chunks;

static void gen_query(void) {
    for (int d = 0; d < DIN; d++) Q[d] = nrand();
    Q[DIN] = 1.0f;
    float n2 = 0.0f;
    for (int d = 0; d < D; d++) n2 += Q[d] * Q[d];
    Qn = sqrtf(n2);
}
static void put_point(uint32_t t, const float *x) {
    float n2 = 0.0f;
    for (int d = 0; d < DIN; d++) { K[(size_t)t * D + d] = x[d]; n2 += x[d] * x[d]; }
    K[(size_t)t * D + DIN] = -0.5f * n2;
}

int main(void) {
    double sigma = 0.05;
    if (getenv("SIGMA")) sigma = atof(getenv("SIGMA"));
    double dp = 10.0, dc = 5.0;
    if (getenv("DP")) dp = atof(getenv("DP"));
    if (getenv("DC")) dc = atof(getenv("DC"));

    K = malloc((size_t)N_TOK * D * sizeof(float));
    Vi8 = malloc((size_t)N_TOK * D);
    Vsc = malloc((size_t)N_TOK * sizeof(float));
    pages = malloc((size_t)N_PAGES * sizeof(Block));
    chunks = malloc((size_t)N_CHUNKS * sizeof(Block));
    if (!K || !Vi8 || !Vsc || !pages || !chunks) { fprintf(stderr, "OOM\n"); return 1; }

    double tb = now_ms();
    gen_query();
    float proto[DIN];
    for (uint32_t p = 0; p < N_PAGES; p++) {
        for (int d = 0; d < DIN; d++) proto[d] = nrand();
        for (uint32_t i = 0; i < PAGE; i++) {
            uint32_t t = p * PAGE + i;
            float x[DIN];
            for (int d = 0; d < DIN; d++) x[d] = proto[d] + (float)sigma * nrand();
            put_point(t, x);
        }
    }
    /* needle page centred on the query, needle exactly at q */
    uint32_t needle = 123456, np = needle / PAGE;
    for (uint32_t i = 0; i < PAGE; i++) {
        uint32_t t = np * PAGE + i;
        float x[DIN];
        for (int d = 0; d < DIN; d++) x[d] = Q[d] + (float)sigma * nrand();
        put_point(t, x);
    }
    {
        float x[DIN]; for (int d = 0; d < DIN; d++) x[d] = Q[d];
        put_point(needle, x);
    }
    for (uint32_t t = 0; t < N_TOK; t++) {
        Vsc[t] = 0.5f + (float)(xs() % 1000) / 1000.0f;
        for (int d = 0; d < D; d++) Vi8[(size_t)t * D + d] = (int8_t)((int)(xs() % 255) - 127);
    }

    for (uint32_t g = 0; g < N_CHUNKS; g++) {
        Block *b = &chunks[g]; uint32_t first = g * CHUNK;
        for (int d = 0; d < D; d++) { b->L[d] = 1e30f; b->U[d] = -1e30f; b->mu[d] = 0; b->vmean[d] = 0; }
        for (uint32_t i = 0; i < CHUNK; i++) {
            uint32_t t = first + i;
            for (int d = 0; d < D; d++) { float k = K[(size_t)t * D + d]; if (k < b->L[d]) b->L[d] = k; if (k > b->U[d]) b->U[d] = k; b->mu[d] += k; b->vmean[d] += (float)Vi8[(size_t)t * D + d] * Vsc[t]; }
        }
        for (int d = 0; d < D; d++) { b->mu[d] /= CHUNK; b->vmean[d] /= CHUNK; }
        float r2 = 0;
        for (uint32_t i = 0; i < CHUNK; i++) { uint32_t t = first + i; float r = 0; for (int d = 0; d < D; d++) { float df = K[(size_t)t * D + d] - b->mu[d]; r += df * df; } if (r > r2) r2 = r; }
        b->radius = sqrtf(r2) * (1.0f + 1e-6f);
    }
    for (uint32_t p = 0; p < N_PAGES; p++) {
        Block *b = &pages[p]; uint32_t first = p * PAGE;
        for (int d = 0; d < D; d++) { b->L[d] = 1e30f; b->U[d] = -1e30f; b->mu[d] = 0; b->vmean[d] = 0; }
        for (uint32_t i = 0; i < PAGE; i++) {
            uint32_t t = first + i;
            for (int d = 0; d < D; d++) { float k = K[(size_t)t * D + d]; if (k < b->L[d]) b->L[d] = k; if (k > b->U[d]) b->U[d] = k; b->mu[d] += k; b->vmean[d] += (float)Vi8[(size_t)t * D + d] * Vsc[t]; }
        }
        for (int d = 0; d < D; d++) { b->mu[d] /= PAGE; b->vmean[d] /= PAGE; }
        float r2 = 0;
        for (uint32_t i = 0; i < PAGE; i++) { uint32_t t = first + i; float r = 0; for (int d = 0; d < D; d++) { float df = K[(size_t)t * D + d] - b->mu[d]; r += df * df; } if (r > r2) r2 = r; }
        b->radius = sqrtf(r2) * (1.0f + 1e-6f);
    }
    double dtb = now_ms() - tb;

    double t0 = now_ms();
    float mx = -1e30f; uint32_t barg = 0;
    for (uint32_t t = 0; t < N_TOK; t++) { float s = 0; const float *k = K + (size_t)t * D; for (int d = 0; d < D; d++) s += Q[d] * k[d]; if (s > mx) { mx = s; barg = t; } }
    double sum = 0.0, acc[D]; memset(acc, 0, sizeof(acc));
    for (uint32_t t = 0; t < N_TOK; t++) {
        float s = 0; const float *k = K + (size_t)t * D; for (int d = 0; d < D; d++) s += Q[d] * k[d];
        double w = exp((double)(s - mx)); sum += w;
        for (int d = 0; d < D; d++) acc[d] += w * (double)Vi8[(size_t)t * D + d] * Vsc[t];
    }
    float bf_out[D], bf_logZ = mx + (float)log(sum);
    for (int d = 0; d < D; d++) bf_out[d] = (float)(acc[d] / sum);
    double dtbf = now_ms() - t0;

    /* bound safety */
    long viol = 0;
    for (uint32_t p = 0; p < N_PAGES; p++) {
        const Block *b = &pages[p]; float box = 0, m = 0;
        for (int d = 0; d < D; d++) { float v = (Q[d] >= 0) ? Q[d] * b->U[d] : Q[d] * b->L[d]; box += v; m += Q[d] * b->mu[d]; }
        float ub = fminf(box, m + Qn * b->radius);
        for (uint32_t i = 0; i < PAGE; i++) { uint32_t t = p * PAGE + i; float s = 0; for (int d = 0; d < D; d++) s += Q[d] * K[(size_t)t * D + d]; if (s > ub + 1e-3f) viol++; }
    }
    for (uint32_t g = 0; g < N_CHUNKS; g++) {
        const Block *b = &chunks[g]; float box = 0, m = 0;
        for (int d = 0; d < D; d++) { float v = (Q[d] >= 0) ? Q[d] * b->U[d] : Q[d] * b->L[d]; box += v; m += Q[d] * b->mu[d]; }
        float ub = fminf(box, m + Qn * b->radius);
        for (uint32_t i = 0; i < CHUNK; i++) { uint32_t t = g * CHUNK + i; float s = 0; for (int d = 0; d < D; d++) s += Q[d] * K[(size_t)t * D + d]; if (s > ub + 1e-3f) viol++; }
    }

    t0 = now_ms();
    typedef struct { float s; uint32_t p; } Cand;
    Cand top[8]; for (int k = 0; k < 8; k++) { top[k].s = -1e30f; top[k].p = 0; }
    for (uint32_t p = 0; p < N_PAGES; p++) {
        const Block *b = &pages[p]; float box = 0, m = 0;
        for (int d = 0; d < D; d++) { box += (Q[d] >= 0) ? Q[d] * b->U[d] : Q[d] * b->L[d]; m += Q[d] * b->mu[d]; }
        float ub = fminf(box, m + Qn * b->radius);
        if (ub > top[7].s) { int pos = 7; while (pos > 0 && ub > top[pos - 1].s) { top[pos] = top[pos - 1]; pos--; } top[pos].s = ub; top[pos].p = p; }
    }
    float m_best = -1e30f; uint32_t arg_best = 0;
    for (int k = 0; k < 8; k++) { uint32_t p = top[k].p; for (uint32_t i = 0; i < PAGE; i++) { uint32_t t = p * PAGE + i; float s = 0; for (int d = 0; d < D; d++) s += Q[d] * K[(size_t)t * D + d]; if (s > m_best) { m_best = s; arg_best = t; } } }
    sum = 0.0; memset(acc, 0, sizeof(acc));
    uint64_t ck = 0; float l0max = -1e30f; uint32_t l0arg = 0;
    for (uint32_t p = 0; p < N_PAGES; p++) {
        const Block *b = &pages[p]; float box = 0, m = 0;
        for (int d = 0; d < D; d++) { box += (Q[d] >= 0) ? Q[d] * b->U[d] : Q[d] * b->L[d]; m += Q[d] * b->mu[d]; }
        float ub = fminf(box, m + Qn * b->radius);
        if (ub < m_best - (float)dp) {
            double w = PAGE * exp((double)(m - m_best)); sum += w;
            for (int d = 0; d < D; d++) acc[d] += w * (double)b->vmean[d];
            continue;
        }
        for (uint32_t c = 0; c < PAGE / CHUNK; c++) {
            uint32_t g = p * (PAGE / CHUNK) + c; const Block *cb = &chunks[g];
            float cbox = 0, cm = 0;
            for (int d = 0; d < D; d++) { cbox += (Q[d] >= 0) ? Q[d] * cb->U[d] : Q[d] * cb->L[d]; cm += Q[d] * cb->mu[d]; }
            float cub = fminf(cbox, cm + Qn * cb->radius);
            if (cub < m_best - (float)dc) {
                double w = CHUNK * exp((double)(cm - m_best)); sum += w;
                for (int d = 0; d < D; d++) acc[d] += w * (double)cb->vmean[d];
                continue;
            }
            for (uint32_t i = 0; i < CHUNK; i++) {
                uint32_t t = g * CHUNK + i; float s = 0; const float *k = K + (size_t)t * D;
                for (int d = 0; d < D; d++) s += Q[d] * k[d];
                if (i == 0) ck++; if (s > l0max) { l0max = s; l0arg = t; }
                double w = exp((double)(s - m_best)); sum += w;
                for (int d = 0; d < D; d++) acc[d] += w * (double)Vi8[(size_t)t * D + d] * Vsc[t];
            }
        }
    }
    float xp_out[D], xp_logZ = m_best + (float)log(sum);
    for (int d = 0; d < D; d++) xp_out[d] = (float)(acc[d] / sum);
    uint32_t xp_arg = (l0max > m_best) ? l0arg : arg_best;
    double dt_xp = now_ms() - t0;

    double dot = 0, na = 0, nb = 0;
    for (int d = 0; d < D; d++) { dot += (double)xp_out[d] * bf_out[d]; na += (double)xp_out[d] * xp_out[d]; nb += (double)bf_out[d] * bf_out[d]; }
    float cos = (float)(dot / (sqrt(na) * sqrt(nb)));

    printf("Build+index: %.1f ms (D=%d=%d+norm, N=%u, sigma=%.3f)\n", dtb, D, DIN, N_TOK, sigma);
    printf("Brute force FP32: %.1f ms  max=%.5f arg=%u (needle=%u)\n", dtbf, mx, barg, needle);
    printf("XPv4: %.1f ms | hits=%d/1 (arg=%u) | cos=%.6f | dlogZ=%.5f | chunks %llu/%d (%.3f%%)\n",
           dt_xp, xp_arg == barg ? 1 : 0, xp_arg, cos, fabsf(xp_logZ - bf_logZ),
           (unsigned long long)ck, N_CHUNKS, 100.0 * (double)ck / N_CHUNKS);
    printf("Bound check (UB >= true max): %ld violations over %d blocks\n", viol, N_PAGES + N_CHUNKS);
    return (viol == 0 && xp_arg == barg) ? 0 : 1;
}
