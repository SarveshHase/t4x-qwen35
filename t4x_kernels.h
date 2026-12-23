/*
 * t4x_kernels.h - Bare-metal compute kernels & big-core spin-pool
 *                 for Vivo T4x 5G (MediaTek Dimensity 7300, 4x Cortex-A78).
 *
 * Highlights:
 *   - Auto-detects & pins 4 worker threads exclusively to Cortex-A78 cores
 *   - Zero-futex atomic spin-barrier for sub-microsecond layer sync
 *   - 4-row unrolled Q4_0 x Q8_0 ARMv8.2 SDOT (vdotq_s32) GEMV
 *   - Fused 2-pass L2-cache-resident Gated DeltaNet kernel (64 KB/head)
 *   - Exact Qwen3.5 Partial RoPE (64/256 dims), QK-RMSNorm, and Output Gate
 */

#ifndef T4X_KERNELS_H
#define T4X_KERNELS_H

#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "t4x_format.h"

/* ======================== FP16 <-> FP32 helpers ======================== */

static inline float t4x_fp16_to_fp32(uint16_t h) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC)
    __fp16 v;
    memcpy(&v, &h, sizeof(v));
    return (float)v;
#else
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            out = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &out, sizeof(f));
    return f;
#endif
}

static inline uint16_t t4x_fp32_to_fp16(float f) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC)
    __fp16 v = (__fp16)f;
    uint16_t h;
    memcpy(&h, &v, sizeof(h));
    return h;
#else
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint16_t sign = (uint16_t)((x >> 16) & 0x8000u);
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t rounded = mant + 0x00001000u;
    if (rounded & 0x00800000u) { rounded = 0; exp++; }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (rounded >> 13));
#endif
}

static inline float t4x_silu(float x) {
    return x / (1.0f + expf(-x));
}

static inline float t4x_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float t4x_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

/* ==================== Big-Core Spin-Barrier Threadpool ==================== */

#define T4X_MAX_THREADS 8

typedef void (*t4x_task_fn)(int tid, int nthreads, void *ctx);

typedef struct {
    int nthreads;
    int cpu_ids[T4X_MAX_THREADS];
    pthread_t threads[T4X_MAX_THREADS];

    _Atomic uint64_t generation;
    _Atomic int done_count;
    _Atomic int shutdown;

    t4x_task_fn fn;
    void *ctx;
} t4x_pool_t;

typedef struct {
    t4x_pool_t *pool;
    int tid;
} t4x_worker_arg_t;

static inline void t4x_cpu_relax(void) {
#if defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__)
    __asm__ __volatile__("pause" ::: "memory");
#endif
}

static void t4x_pin_core(int cpu_id) {
#if defined(__linux__)
    if (cpu_id < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    sched_setaffinity(0, sizeof(set), &set);
#else
    (void)cpu_id;
#endif
}

typedef struct { int id; long khz; } t4x_cpu_freq_t;

static int t4x_cmp_freq_desc(const void *a, const void *b) {
    const t4x_cpu_freq_t *ca = (const t4x_cpu_freq_t *)a;
    const t4x_cpu_freq_t *cb = (const t4x_cpu_freq_t *)b;
    if (cb->khz != ca->khz) return (cb->khz > ca->khz) ? 1 : -1;
    return ca->id - cb->id;
}

static int t4x_detect_big_cores(int *out_ids, int max_out) {
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu <= 0) ncpu = 4;
    if (ncpu > 64) ncpu = 64;
    t4x_cpu_freq_t info[64];
    long max_khz = 0;
    for (int i = 0; i < (int)ncpu; i++) {
        info[i].id = i;
        info[i].khz = 0;
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", i);
        FILE *f = fopen(path, "r");
        if (f) {
            if (fscanf(f, "%ld", &info[i].khz) != 1) info[i].khz = 0;
            fclose(f);
        }
        if (info[i].khz > max_khz) max_khz = info[i].khz;
    }
    qsort(info, (size_t)ncpu, sizeof(t4x_cpu_freq_t), t4x_cmp_freq_desc);
    int n = 0;
    for (int i = 0; i < (int)ncpu && n < max_out; i++) {
        if (max_khz > 0 && info[i].khz < (max_khz * 90) / 100) break;
        out_ids[n++] = info[i].id;
    }
    if (n == 0) {
        for (int i = 0; i < (int)ncpu && i < max_out; i++) out_ids[n++] = i;
    }
    return n;
}

static void *t4x_worker_main(void *arg) {
    t4x_worker_arg_t wa = *(t4x_worker_arg_t *)arg;
    free(arg);
    t4x_pool_t *p = wa.pool;
    int tid = wa.tid;
    t4x_pin_core(p->cpu_ids[tid]);

    uint64_t last_gen = 0;
    while (1) {
        uint64_t g;
        int spins = 0;
        while ((g = atomic_load_explicit(&p->generation, memory_order_acquire)) == last_gen) {
            if (atomic_load_explicit(&p->shutdown, memory_order_relaxed)) return NULL;
            if (++spins < 20000) t4x_cpu_relax();
            else sched_yield();
        }
        if (atomic_load_explicit(&p->shutdown, memory_order_acquire)) return NULL;
        last_gen = g;

        p->fn(tid, p->nthreads, p->ctx);
        atomic_fetch_add_explicit(&p->done_count, 1, memory_order_release);
    }
    return NULL;
}

static void t4x_pool_init(t4x_pool_t *p, int requested_threads) {
    memset(p, 0, sizeof(*p));
    int detected[T4X_MAX_THREADS];
    int n_big = t4x_detect_big_cores(detected, T4X_MAX_THREADS);
    if (requested_threads <= 0) requested_threads = (n_big > 4) ? 4 : n_big;
    if (requested_threads > T4X_MAX_THREADS) requested_threads = T4X_MAX_THREADS;
    p->nthreads = requested_threads;

    for (int i = 0; i < p->nthreads; i++) {
        p->cpu_ids[i] = (i < n_big) ? detected[i] : -1;
    }
    t4x_pin_core(p->cpu_ids[0]);

    atomic_init(&p->generation, 0);
    atomic_init(&p->done_count, 0);
    atomic_init(&p->shutdown, 0);

    for (int t = 1; t < p->nthreads; t++) {
        t4x_worker_arg_t *wa = (t4x_worker_arg_t *)malloc(sizeof(*wa));
        wa->pool = p;
        wa->tid = t;
        pthread_create(&p->threads[t], NULL, t4x_worker_main, wa);
    }
}

static void t4x_pool_run(t4x_pool_t *p, t4x_task_fn fn, void *ctx) {
    if (p->nthreads == 1) {
        fn(0, 1, ctx);
        return;
    }
    p->fn = fn;
    p->ctx = ctx;
    atomic_store_explicit(&p->done_count, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&p->generation, 1, memory_order_release);

    fn(0, p->nthreads, ctx);

    int expected = p->nthreads - 1;
    while (atomic_load_explicit(&p->done_count, memory_order_acquire) < expected) {
        t4x_cpu_relax();
    }
}

static void t4x_pool_destroy(t4x_pool_t *p) {
    atomic_store_explicit(&p->shutdown, 1, memory_order_release);
    atomic_fetch_add_explicit(&p->generation, 1, memory_order_release);
    for (int t = 1; t < p->nthreads; t++) {
        pthread_join(p->threads[t], NULL);
    }
}

/* ==================== Q8_0 Activation Quantization ==================== */

static void t4x_quantize_q8_0(const float *x, block_q8_0_t *out, int n) {
    const int nb = n / 32;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + b * 32;
        float amax = 0.0f;
#if defined(__aarch64__) && defined(__ARM_NEON)
        float32x4_t vmax = vdupq_n_f32(0.0f);
        for (int j = 0; j < 32; j += 4) {
            vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(xb + j)));
        }
        amax = vmaxvq_f32(vmax);
#else
        for (int j = 0; j < 32; j++) {
            float a = fabsf(xb[j]);
            if (a > amax) amax = a;
        }
#endif
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        out[b].d = d;
        for (int j = 0; j < 32; j++) {
            float v = xb[j] * id;
            int q = (int)lrintf(v);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            out[b].qs[j] = (int8_t)q;
        }
    }
}

/* Dequantize a single Q4_0 row into FP32 (used for embed_tokens lookup) */
static void t4x_dequant_q4_0_row(const block_q4_0_t *row, float *out, int cols) {
    const int nb = cols / 32;
    for (int b = 0; b < nb; b++) {
        const float d = t4x_fp16_to_fp32(row[b].d);
        float *dst = out + b * 32;
        for (int j = 0; j < 16; j++) {
            uint8_t byte = row[b].qs[j];
            dst[j]      = (float)((int)(byte & 0x0F) - 8) * d;
            dst[j + 16] = (float)((int)(byte >> 4)   - 8) * d;
        }
    }
}

/* ================ Bare-Metal 4-Row Q4_0 x Q8_0 SDOT GEMV ================ */

static inline float t4x_dot_q4_q8_1row(const block_q4_0_t *w, const block_q8_0_t *x, int nb) {
    float sum = 0.0f;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t  v8  = vdupq_n_s8(8);
    const int32x4_t  z0  = vdupq_n_s32(0);
    for (int i = 0; i < nb; i++) {
        uint8x16_t q  = vld1q_u8(w[i].qs);
        int8x16_t  lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, m0f)), v8);
        int8x16_t  hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), v8);
        int32x4_t  a  = vdotq_s32(z0, lo, vld1q_s8(x[i].qs));
        a = vdotq_s32(a, hi, vld1q_s8(x[i].qs + 16));
        sum += (float)vaddvq_s32(a) * (t4x_fp16_to_fp32(w[i].d) * x[i].d);
    }
#else
    for (int i = 0; i < nb; i++) {
        int32_t sumi = 0;
        const int8_t *xq = x[i].qs;
        for (int j = 0; j < 16; j++) {
            uint8_t byte = w[i].qs[j];
            int32_t lo = (int32_t)(byte & 0x0F) - 8;
            int32_t hi = (int32_t)(byte >> 4) - 8;
            sumi += lo * xq[j] + hi * xq[j + 16];
        }
        sum += (float)sumi * (t4x_fp16_to_fp32(w[i].d) * x[i].d);
    }
#endif
    return sum;
}

static inline void t4x_dot_q4_q8_4rows(
    const block_q4_0_t *w0, const block_q4_0_t *w1,
    const block_q4_0_t *w2, const block_q4_0_t *w3,
    const block_q8_0_t *x, int nb, float out[4]
) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t  v8  = vdupq_n_s8(8);
    const int32x4_t  z0  = vdupq_n_s32(0);
    float32x4_t vsum = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        __builtin_prefetch(&w0[i + 4], 0, 0);
        __builtin_prefetch(&w1[i + 4], 0, 0);
        __builtin_prefetch(&w2[i + 4], 0, 0);
        __builtin_prefetch(&w3[i + 4], 0, 0);

        const float xd = x[i].d;
        const int8x16_t xlo = vld1q_s8(x[i].qs);
        const int8x16_t xhi = vld1q_s8(x[i].qs + 16);

        uint8x16_t q0 = vld1q_u8(w0[i].qs);
        uint8x16_t q1 = vld1q_u8(w1[i].qs);
        uint8x16_t q2 = vld1q_u8(w2[i].qs);
        uint8x16_t q3 = vld1q_u8(w3[i].qs);

        int32x4_t a0 = vdotq_s32(z0, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, m0f)), v8), xlo);
        int32x4_t a1 = vdotq_s32(z0, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, m0f)), v8), xlo);
        int32x4_t a2 = vdotq_s32(z0, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q2, m0f)), v8), xlo);
        int32x4_t a3 = vdotq_s32(z0, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q3, m0f)), v8), xlo);

        a0 = vdotq_s32(a0, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), v8), xhi);
        a1 = vdotq_s32(a1, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), v8), xhi);
        a2 = vdotq_s32(a2, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q2, 4)), v8), xhi);
        a3 = vdotq_s32(a3, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q3, 4)), v8), xhi);

        /* Pairwise reduce all 4 row accumulators into one int32x4_t without scalar stalls! */
        int32x4_t p01 = vpaddq_s32(a0, a1);
        int32x4_t p23 = vpaddq_s32(a2, a3);
        int32x4_t sums4 = vpaddq_s32(p01, p23);

        /* Load 4 fp16 scales -> fp32 vector */
        uint16_t d4[4] = { w0[i].d, w1[i].d, w2[i].d, w3[i].d };
        float32x4_t vd = vcvt_f32_f16(vld1_f16((const __fp16 *)d4));
        vsum = vfmaq_f32(vsum, vcvtq_f32_s32(sums4), vmulq_n_f32(vd, xd));
    }
    vst1q_f32(out, vsum);
#else
    out[0] = t4x_dot_q4_q8_1row(w0, x, nb);
    out[1] = t4x_dot_q4_q8_1row(w1, x, nb);
    out[2] = t4x_dot_q4_q8_1row(w2, x, nb);
    out[3] = t4x_dot_q4_q8_1row(w3, x, nb);
#endif
}

typedef struct {
    const block_q4_0_t *W;
    const block_q8_0_t *X;
    float *Y;
    int rows;
    int nb;
} t4x_gemv_ctx_t;

static void t4x_gemv_task(int tid, int nthreads, void *arg) {
    t4x_gemv_ctx_t *c = (t4x_gemv_ctx_t *)arg;
    int chunk = (c->rows + nthreads - 1) / nthreads;
    chunk = (chunk + 3) & ~3; /* align chunk to 4 rows */
    int r0 = tid * chunk;
    int r1 = r0 + chunk;
    if (r0 >= c->rows) return;
    if (r1 > c->rows) r1 = c->rows;

    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const block_q4_0_t *w0 = c->W + (size_t)(r + 0) * c->nb;
        const block_q4_0_t *w1 = c->W + (size_t)(r + 1) * c->nb;
        const block_q4_0_t *w2 = c->W + (size_t)(r + 2) * c->nb;
        const block_q4_0_t *w3 = c->W + (size_t)(r + 3) * c->nb;
        t4x_dot_q4_q8_4rows(w0, w1, w2, w3, c->X, c->nb, c->Y + r);
    }
    for (; r < r1; r++) {
        c->Y[r] = t4x_dot_q4_q8_1row(c->W + (size_t)r * c->nb, c->X, c->nb);
    }
}

static void t4x_gemv_q4(t4x_pool_t *pool, const block_q4_0_t *W, const block_q8_0_t *X,
                        float *Y, int rows, int cols) {
    t4x_gemv_ctx_t ctx = { .W = W, .X = X, .Y = Y, .rows = rows, .nb = cols / 32 };
    t4x_pool_run(pool, t4x_gemv_task, &ctx);
}

/* Fused SwiGLU MLP gate+up projection: computes silu(W_gate * x) * (W_up * x) in one dispatch! */
typedef struct {
    const block_q4_0_t *W_gate;
    const block_q4_0_t *W_up;
    const block_q8_0_t *X;
    float *Y;
    int rows;
    int nb;
} t4x_swiglu_ctx_t;

static void t4x_swiglu_task(int tid, int nthreads, void *arg) {
    t4x_swiglu_ctx_t *c = (t4x_swiglu_ctx_t *)arg;
    int chunk = (c->rows + nthreads - 1) / nthreads;
    chunk = (chunk + 3) & ~3;
    int r0 = tid * chunk;
    int r1 = r0 + chunk;
    if (r0 >= c->rows) return;
    if (r1 > c->rows) r1 = c->rows;

    for (int r = r0; r < r1; r += 4) {
        float g[4], u[4];
        int rem = r1 - r;
        if (rem >= 4) {
            t4x_dot_q4_q8_4rows(
                c->W_gate + (size_t)(r+0)*c->nb, c->W_gate + (size_t)(r+1)*c->nb,
                c->W_gate + (size_t)(r+2)*c->nb, c->W_gate + (size_t)(r+3)*c->nb,
                c->X, c->nb, g);
            t4x_dot_q4_q8_4rows(
                c->W_up + (size_t)(r+0)*c->nb, c->W_up + (size_t)(r+1)*c->nb,
                c->W_up + (size_t)(r+2)*c->nb, c->W_up + (size_t)(r+3)*c->nb,
                c->X, c->nb, u);
            for (int k = 0; k < 4; k++) c->Y[r + k] = t4x_silu(g[k]) * u[k];
        } else {
            for (int k = 0; k < rem; k++) {
                float gv = t4x_dot_q4_q8_1row(c->W_gate + (size_t)(r+k)*c->nb, c->X, c->nb);
                float uv = t4x_dot_q4_q8_1row(c->W_up   + (size_t)(r+k)*c->nb, c->X, c->nb);
                c->Y[r + k] = t4x_silu(gv) * uv;
            }
        }
    }
}

static void t4x_mlp_gate_up_fused(t4x_pool_t *pool,
                                  const block_q4_0_t *W_gate, const block_q4_0_t *W_up,
                                  const block_q8_0_t *X, float *Y, int rows, int cols) {
    t4x_swiglu_ctx_t ctx = {
        .W_gate = W_gate, .W_up = W_up, .X = X, .Y = Y, .rows = rows, .nb = cols / 32
    };
    t4x_pool_run(pool, t4x_swiglu_task, &ctx);
}

/* ============ Batched Q4_0 x Q8_0 SDOT GEMM for Fast Prefill ============ */
/*
 * Loads each Q4_0 weight block ONCE from LPDDR4X and dots it across B tokens
 * (B <= T4X_PREFILL_CHUNK) held hot in L1/L2 cache -> 4-6x faster prompt reading!
 */
#define T4X_PREFILL_CHUNK 32

typedef struct {
    const block_q4_0_t *W;
    const block_q8_0_t *X; /* [B, nb] */
    float              *Y; /* [B, rows] */
    int rows;
    int nb;
    int B;
} t4x_gemm_ctx_t;

static void t4x_gemm_q4_task(int tid, int nthreads, void *arg) {
    t4x_gemm_ctx_t *c = (t4x_gemm_ctx_t *)arg;
    const int B = c->B;
    const int nb = c->nb;
    const int rows = c->rows;
    int chunk = (rows + nthreads - 1) / nthreads;
    int r0 = tid * chunk;
    int r1 = r0 + chunk;
    if (r0 >= rows) return;
    if (r1 > rows) r1 = rows;

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t  v8  = vdupq_n_s8(8);
    const int32x4_t  z0  = vdupq_n_s32(0);
#endif

    for (int r = r0; r < r1; r++) {
        const block_q4_0_t *wr = c->W + (size_t)r * nb;
        float acc[T4X_PREFILL_CHUNK];
        for (int t = 0; t < B; t++) acc[t] = 0.0f;

        for (int b = 0; b < nb; b++) {
            const float wd = t4x_fp16_to_fp32(wr[b].d);
            /* X is packed as [nb, B] so xb[0..B-1] is 100% contiguous in L1 cache! */
            const block_q8_0_t *xb_row = c->X + (size_t)b * B;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
            uint8x16_t q  = vld1q_u8(wr[b].qs);
            int8x16_t  lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, m0f)), v8);
            int8x16_t  hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), v8);
            int t = 0;
            for (; t + 3 < B; t += 4) {
                int32x4_t a0 = vdotq_s32(vdotq_s32(z0, lo, vld1q_s8(xb_row[t+0].qs)), hi, vld1q_s8(xb_row[t+0].qs + 16));
                int32x4_t a1 = vdotq_s32(vdotq_s32(z0, lo, vld1q_s8(xb_row[t+1].qs)), hi, vld1q_s8(xb_row[t+1].qs + 16));
                int32x4_t a2 = vdotq_s32(vdotq_s32(z0, lo, vld1q_s8(xb_row[t+2].qs)), hi, vld1q_s8(xb_row[t+2].qs + 16));
                int32x4_t a3 = vdotq_s32(vdotq_s32(z0, lo, vld1q_s8(xb_row[t+3].qs)), hi, vld1q_s8(xb_row[t+3].qs + 16));
                int32x4_t sums4 = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
                float d4[4] = { xb_row[t+0].d, xb_row[t+1].d, xb_row[t+2].d, xb_row[t+3].d };
                float32x4_t prev = vld1q_f32(acc + t);
                vst1q_f32(acc + t, vfmaq_f32(prev, vcvtq_f32_s32(sums4), vmulq_n_f32(vld1q_f32(d4), wd)));
            }
            for (; t < B; t++) {
                int32x4_t a = vdotq_s32(vdotq_s32(z0, lo, vld1q_s8(xb_row[t].qs)), hi, vld1q_s8(xb_row[t].qs + 16));
                acc[t] += (float)vaddvq_s32(a) * (wd * xb_row[t].d);
            }
#else
            int8_t wq[32];
            for (int j = 0; j < 16; j++) {
                uint8_t byte = wr[b].qs[j];
                wq[j]      = (int8_t)((int)(byte & 0x0F) - 8);
                wq[j + 16] = (int8_t)((int)(byte >> 4)   - 8);
            }
            for (int t = 0; t < B; t++) {
                const block_q8_0_t *xb = &xb_row[t];
                int32_t sumi = 0;
                for (int j = 0; j < 32; j++) sumi += (int32_t)wq[j] * (int32_t)xb->qs[j];
                acc[t] += (float)sumi * (wd * xb->d);
            }
#endif
        }
        for (int t = 0; t < B; t++) {
            c->Y[(size_t)t * rows + r] = acc[t];
        }
    }
}

/* Pack X[B, nb] -> X_packed[nb, B] once per GEMM (~5 us) for L1-contiguous inner loop */
static void t4x_pack_q8_batch(const block_q8_0_t *src, block_q8_0_t *dst, int B, int nb) {
    for (int b = 0; b < nb; b++) {
        for (int t = 0; t < B; t++) {
            dst[(size_t)b * B + t] = src[(size_t)t * nb + b];
        }
    }
}

static void t4x_gemm_q4(t4x_pool_t *pool, const block_q4_0_t *W, const block_q8_0_t *X_packed,
                        float *Y, int rows, int cols, int B) {
    if (B == 1) {
        t4x_gemv_q4(pool, W, X_packed, Y, rows, cols);
        return;
    }
    t4x_gemm_ctx_t ctx = { .W = W, .X = X_packed, .Y = Y, .rows = rows, .nb = cols / 32, .B = B };
    t4x_pool_run(pool, t4x_gemm_q4_task, &ctx);
}

typedef struct {
    const block_q4_0_t *W_gate;
    const block_q4_0_t *W_up;
    const block_q8_0_t *X; /* packed [nb, B] */
    float              *Y; /* [B, rows] */
    int rows;
    int nb;
    int B;
} t4x_swiglu_gemm_ctx_t;

static void t4x_swiglu_gemm_task(int tid, int nthreads, void *arg) {
    t4x_swiglu_gemm_ctx_t *c = (t4x_swiglu_gemm_ctx_t *)arg;
    const int B = c->B;
    const int nb = c->nb;
    const int rows = c->rows;
    int chunk = (rows + nthreads - 1) / nthreads;
    int r0 = tid * chunk;
    int r1 = r0 + chunk;
    if (r0 >= rows) return;
    if (r1 > rows) r1 = rows;

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t  v8  = vdupq_n_s8(8);
    const int32x4_t  z0  = vdupq_n_s32(0);
#endif

    for (int r = r0; r < r1; r++) {
        const block_q4_0_t *wg = c->W_gate + (size_t)r * nb;
        const block_q4_0_t *wu = c->W_up   + (size_t)r * nb;
        float gacc[T4X_PREFILL_CHUNK], uacc[T4X_PREFILL_CHUNK];
        for (int t = 0; t < B; t++) { gacc[t] = 0.0f; uacc[t] = 0.0f; }

        for (int b = 0; b < nb; b++) {
            const float gd = t4x_fp16_to_fp32(wg[b].d);
            const float ud = t4x_fp16_to_fp32(wu[b].d);
            const block_q8_0_t *xb_row = c->X + (size_t)b * B;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
            uint8x16_t qg = vld1q_u8(wg[b].qs);
            int8x16_t glo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qg, m0f)), v8);
            int8x16_t ghi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qg, 4)), v8);
            uint8x16_t qu = vld1q_u8(wu[b].qs);
            int8x16_t ulo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qu, m0f)), v8);
            int8x16_t uhi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qu, 4)), v8);
            int t = 0;
            for (; t + 3 < B; t += 4) {
                int8x16_t xl0 = vld1q_s8(xb_row[t+0].qs), xh0 = vld1q_s8(xb_row[t+0].qs + 16);
                int8x16_t xl1 = vld1q_s8(xb_row[t+1].qs), xh1 = vld1q_s8(xb_row[t+1].qs + 16);
                int8x16_t xl2 = vld1q_s8(xb_row[t+2].qs), xh2 = vld1q_s8(xb_row[t+2].qs + 16);
                int8x16_t xl3 = vld1q_s8(xb_row[t+3].qs), xh3 = vld1q_s8(xb_row[t+3].qs + 16);

                int32x4_t g0 = vdotq_s32(vdotq_s32(z0, glo, xl0), ghi, xh0);
                int32x4_t g1 = vdotq_s32(vdotq_s32(z0, glo, xl1), ghi, xh1);
                int32x4_t g2 = vdotq_s32(vdotq_s32(z0, glo, xl2), ghi, xh2);
                int32x4_t g3 = vdotq_s32(vdotq_s32(z0, glo, xl3), ghi, xh3);

                int32x4_t u0 = vdotq_s32(vdotq_s32(z0, ulo, xl0), uhi, xh0);
                int32x4_t u1 = vdotq_s32(vdotq_s32(z0, ulo, xl1), uhi, xh1);
                int32x4_t u2 = vdotq_s32(vdotq_s32(z0, ulo, xl2), uhi, xh2);
                int32x4_t u3 = vdotq_s32(vdotq_s32(z0, ulo, xl3), uhi, xh3);

                int32x4_t gs4 = vpaddq_s32(vpaddq_s32(g0, g1), vpaddq_s32(g2, g3));
                int32x4_t us4 = vpaddq_s32(vpaddq_s32(u0, u1), vpaddq_s32(u2, u3));

                float d4[4] = { xb_row[t+0].d, xb_row[t+1].d, xb_row[t+2].d, xb_row[t+3].d };
                float32x4_t vd = vld1q_f32(d4);
                vst1q_f32(gacc + t, vfmaq_f32(vld1q_f32(gacc + t), vcvtq_f32_s32(gs4), vmulq_n_f32(vd, gd)));
                vst1q_f32(uacc + t, vfmaq_f32(vld1q_f32(uacc + t), vcvtq_f32_s32(us4), vmulq_n_f32(vd, ud)));
            }
            for (; t < B; t++) {
                int8x16_t xlo = vld1q_s8(xb_row[t].qs);
                int8x16_t xhi = vld1q_s8(xb_row[t].qs + 16);
                int32x4_t ag = vdotq_s32(vdotq_s32(z0, glo, xlo), ghi, xhi);
                int32x4_t au = vdotq_s32(vdotq_s32(z0, ulo, xlo), uhi, xhi);
                gacc[t] += (float)vaddvq_s32(ag) * (gd * xb_row[t].d);
                uacc[t] += (float)vaddvq_s32(au) * (ud * xb_row[t].d);
            }
#else
            int8_t gq[32], uq[32];
            for (int j = 0; j < 16; j++) {
                uint8_t bg = wg[b].qs[j], bu = wu[b].qs[j];
                gq[j] = (int8_t)((int)(bg & 0x0F) - 8); gq[j+16] = (int8_t)((int)(bg >> 4) - 8);
                uq[j] = (int8_t)((int)(bu & 0x0F) - 8); uq[j+16] = (int8_t)((int)(bu >> 4) - 8);
            }
            for (int t = 0; t < B; t++) {
                const block_q8_0_t *xb = &xb_row[t];
                int32_t sg = 0, su = 0;
                for (int j = 0; j < 32; j++) {
                    sg += (int32_t)gq[j] * (int32_t)xb->qs[j];
                    su += (int32_t)uq[j] * (int32_t)xb->qs[j];
                }
                gacc[t] += (float)sg * (gd * xb->d);
                uacc[t] += (float)su * (ud * xb->d);
            }
#endif
        }
        for (int t = 0; t < B; t++) {
            c->Y[(size_t)t * rows + r] = t4x_silu(gacc[t]) * uacc[t];
        }
    }
}

static void t4x_mlp_gate_up_gemm(t4x_pool_t *pool,
                                 const block_q4_0_t *W_gate, const block_q4_0_t *W_up,
                                 const block_q8_0_t *X_packed, float *Y, int rows, int cols, int B) {
    if (B == 1) {
        t4x_mlp_gate_up_fused(pool, W_gate, W_up, X_packed, Y, rows, cols);
        return;
    }
    t4x_swiglu_gemm_ctx_t ctx = {
        .W_gate = W_gate, .W_up = W_up, .X = X_packed, .Y = Y, .rows = rows, .nb = cols / 32, .B = B
    };
    t4x_pool_run(pool, t4x_swiglu_gemm_task, &ctx);
}

/* Tiny FP32 GEMV for in_proj_a and in_proj_b (16 x 2048) */
static void t4x_gemv_fp32(const float *W, const float *x, float *y, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        const float *wr = W + (size_t)r * cols;
#if defined(__aarch64__) && defined(__ARM_NEON)
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        for (int c = 0; c < cols; c += 8) {
            a0 = vfmaq_f32(a0, vld1q_f32(wr + c),     vld1q_f32(x + c));
            a1 = vfmaq_f32(a1, vld1q_f32(wr + c + 4), vld1q_f32(x + c + 4));
        }
        y[r] = vaddvq_f32(vaddq_f32(a0, a1));
#else
        float sum = 0.0f;
        for (int c = 0; c < cols; c++) sum += wr[c] * x[c];
        y[r] = sum;
#endif
    }
}

/* ======================== Norms & Activations ======================== */

/* Standard RMSNorm (converter pre-folds 1.0 + weight for Qwen3_5RMSNorm!) */
static void t4x_rmsnorm(float *out, const float *x, const float *w, int n, float eps) {
    float ss = 0.0f;
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int i = 0; i < n; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        acc = vfmaq_f32(acc, v, v);
    }
    ss = vaddvq_f32(acc);
#else
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
#endif
    float scale = 1.0f / sqrtf(ss / (float)n + eps);
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t vs = vdupq_n_f32(scale);
    for (int i = 0; i < n; i += 4) {
        float32x4_t xv = vld1q_f32(x + i);
        float32x4_t wv = vld1q_f32(w + i);
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(xv, vs), wv));
    }
#else
    for (int i = 0; i < n; i++) out[i] = x[i] * scale * w[i];
#endif
}

/* Qwen3_5RMSNormGated: rmsnorm(x, w) * silu(z)  (w is NOT zero-centered!) */
static void t4x_rmsnorm_gated(float *out, const float *x, const float *z,
                              const float *w, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float scale = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) {
        out[i] = (x[i] * scale * w[i]) * t4x_silu(z[i]);
    }
}

/* ==================== Causal Conv1d (k=4) + SiLU ==================== */
/*
 * state layout: [channels, 3] storing [x_{t-3}, x_{t-2}, x_{t-1}]
 * weight layout: [channels, 4] storing [w0, w1, w2, w3]
 */
static void t4x_conv1d_silu_step(float *x_io, float *conv_state, const float *w, int channels) {
    for (int c = 0; c < channels; c++) {
        float *st = conv_state + (size_t)c * 3;
        const float *wc = w + (size_t)c * 4;
        float x0 = st[0], x1 = st[1], x2 = st[2], x3 = x_io[c];
        float acc = x0 * wc[0] + x1 * wc[1] + x2 * wc[2] + x3 * wc[3];
        st[0] = x1;
        st[1] = x2;
        st[2] = x3;
        x_io[c] = t4x_silu(acc);
    }
}

/* ========== L2-Cache-Resident Fused 2-Pass Gated DeltaNet Kernel ========== */

typedef struct {
    const float *q;       /* [16, 128] */
    const float *k;       /* [16, 128] */
    const float *v;       /* [16, 128] */
    const float *z;       /* [16, 128] */
    const float *g;       /* [16] log-decay <= 0 */
    const float *beta;    /* [16] sigmoid(b) */
    const float *norm_w;  /* [128] shared across heads */
    float *state;         /* [16, 128, 128] FP32 (64 KB/head -> L2 resident!) */
    float *out;           /* [16, 128] */
} t4x_gdn_ctx_t;

static void t4x_gdn_task(int tid, int nthreads, void *arg) {
    t4x_gdn_ctx_t *c = (t4x_gdn_ctx_t *)arg;
    const int H = Q35_LIN_V_HEADS; /* 16 */
    const int D = Q35_LIN_K_DIM;   /* 128 */
    const float q_scale = 1.0f / sqrtf((float)D);

    int h_per = (H + nthreads - 1) / nthreads;
    int h0 = tid * h_per;
    int h1 = h0 + h_per;
    if (h1 > H) h1 = H;

    for (int h = h0; h < h1; h++) {
        float qh[128], kh[128];
        const float *q_src = c->q + h * D;
        const float *k_src = c->k + h * D;
        const float *v_src = c->v + h * D;

        /* L2-normalize q and k (eps=1e-6), scale q by 1/sqrt(128) */
        float q_ss = 0.0f, k_ss = 0.0f;
        for (int i = 0; i < D; i++) {
            q_ss += q_src[i] * q_src[i];
            k_ss += k_src[i] * k_src[i];
        }
        float q_inv = (1.0f / sqrtf(q_ss + 1e-6f)) * q_scale;
        float k_inv =  1.0f / sqrtf(k_ss + 1e-6f);
        for (int i = 0; i < D; i++) {
            qh[i] = q_src[i] * q_inv;
            kh[i] = k_src[i] * k_inv;
        }

        float *Sh = c->state + (size_t)h * D * D;
        const float decay = expf(c->g[h]);
        const float beta  = c->beta[h];

        float kv_mem[128] = {0};
        float delta[128];
        float oh[128] = {0};

        /* Pass 1 (fused): S = S * decay, kv_mem = k^T S */
        for (int i = 0; i < D; i++) {
            float *row = Sh + i * D;
            const float ki = kh[i];
#if defined(__aarch64__) && defined(__ARM_NEON)
            float32x4_t vd = vdupq_n_f32(decay);
            float32x4_t vk = vdupq_n_f32(ki);
            for (int j = 0; j < D; j += 4) {
                float32x4_t s = vmulq_f32(vld1q_f32(row + j), vd);
                vst1q_f32(row + j, s);
                vst1q_f32(kv_mem + j, vfmaq_f32(vld1q_f32(kv_mem + j), s, vk));
            }
#else
            for (int j = 0; j < D; j++) {
                float s = row[j] * decay;
                row[j] = s;
                kv_mem[j] += s * ki;
            }
#endif
        }

        for (int j = 0; j < D; j++) {
            delta[j] = (v_src[j] - kv_mem[j]) * beta;
        }

        /* Pass 2 (fused): S += k * delta^T, oh = q^T S */
        for (int i = 0; i < D; i++) {
            float *row = Sh + i * D;
            const float ki = kh[i];
            const float qi = qh[i];
#if defined(__aarch64__) && defined(__ARM_NEON)
            float32x4_t vk = vdupq_n_f32(ki);
            float32x4_t vq = vdupq_n_f32(qi);
            for (int j = 0; j < D; j += 4) {
                float32x4_t s = vfmaq_f32(vld1q_f32(row + j), vk, vld1q_f32(delta + j));
                vst1q_f32(row + j, s);
                vst1q_f32(oh + j, vfmaq_f32(vld1q_f32(oh + j), s, vq));
            }
#else
            for (int j = 0; j < D; j++) {
                float s = row[j] + ki * delta[j];
                row[j] = s;
                oh[j] += s * qi;
            }
#endif
        }

        /* Fused Qwen3_5RMSNormGated while oh is hot in L1 cache! */
        t4x_rmsnorm_gated(c->out + h * D, oh, c->z + h * D, c->norm_w, D, Q35_RMS_EPS);
    }
}

/* ==================== Partial RoPE (64 / 256 dims) ==================== */
/*
 * Matches Qwen3_5TextRotaryEmbedding + apply_rotary_pos_emb (rotate_half):
 * Only dims [0..63] are rotated: pair (i, i+32) for i in 0..31.
 * Dims [64..255] pass through untouched.
 */
static void t4x_apply_partial_rope(float *vec, int n_heads, int head_dim, int pos) {
    const int rdim = Q35_ROPE_DIM;     /* 64 */
    const int half = rdim / 2;         /* 32 */
    float cos_t[32], sin_t[32];
    for (int i = 0; i < half; i++) {
        float inv_freq = 1.0f / powf(Q35_ROPE_THETA, (float)(2 * i) / (float)rdim);
        float angle = (float)pos * inv_freq;
        cos_t[i] = cosf(angle);
        sin_t[i] = sinf(angle);
    }
    for (int h = 0; h < n_heads; h++) {
        float *v = vec + h * head_dim;
        for (int i = 0; i < half; i++) {
            float x1 = v[i];
            float x2 = v[i + half];
            v[i]        = x1 * cos_t[i] - x2 * sin_t[i];
            v[i + half] = x2 * cos_t[i] + x1 * sin_t[i];
        }
    }
}

/* ============ Full GQA Attention (8 Q heads, 2 KV heads, FP16 KV) ============ */

typedef struct {
    const float    *q;       /* [8, 256] */
    const float    *gate;    /* [8, 256] */
    const uint16_t *k_cache; /* [max_seq, 2, 256] fp16 */
    const uint16_t *v_cache; /* [max_seq, 2, 256] fp16 */
    float          *scores;  /* [8, max_seq] scratch */
    float          *out;     /* [8, 256] */
    int             seq_len; /* inclusive: pos + 1 */
    int             max_seq;
} t4x_attn_ctx_t;

static void t4x_attn_task(int tid, int nthreads, void *arg) {
    t4x_attn_ctx_t *c = (t4x_attn_ctx_t *)arg;
    const int Hq = Q35_ATTN_Q_HEADS;   /* 8 */
    const int Hkv = Q35_ATTN_KV_HEADS; /* 2 */
    const int D = Q35_ATTN_HEAD_DIM;   /* 256 */
    const int groups = Hq / Hkv;       /* 4 */
    const float scale = 1.0f / sqrtf((float)D);

    int h_per = (Hq + nthreads - 1) / nthreads;
    int h0 = tid * h_per;
    int h1 = h0 + h_per;
    if (h1 > Hq) h1 = Hq;

    for (int h = h0; h < h1; h++) {
        const int kvh = h / groups;
        const float *qh = c->q + h * D;
        const float *gh = c->gate + h * D;
        float *sc = c->scores + (size_t)h * c->max_seq;
        float *oh = c->out + h * D;

        float max_s = -1e30f;
        for (int t = 0; t < c->seq_len; t++) {
            const uint16_t *kt = c->k_cache + ((size_t)t * Hkv + kvh) * D;
            float dot = 0.0f;
            for (int d = 0; d < D; d++) {
                dot += qh[d] * t4x_fp16_to_fp32(kt[d]);
            }
            float s = dot * scale;
            sc[t] = s;
            if (s > max_s) max_s = s;
        }

        float sum_exp = 0.0f;
        for (int t = 0; t < c->seq_len; t++) {
            float e = expf(sc[t] - max_s);
            sc[t] = e;
            sum_exp += e;
        }
        float inv_sum = 1.0f / sum_exp;
        for (int t = 0; t < c->seq_len; t++) sc[t] *= inv_sum;

        memset(oh, 0, sizeof(float) * D);
        for (int t = 0; t < c->seq_len; t++) {
            const float w = sc[t];
            const uint16_t *vt = c->v_cache + ((size_t)t * Hkv + kvh) * D;
            for (int d = 0; d < D; d++) {
                oh[d] += w * t4x_fp16_to_fp32(vt[d]);
            }
        }

        /* Apply Qwen3.5 attention output gate: out *= sigmoid(gate) */
        for (int d = 0; d < D; d++) {
            oh[d] *= t4x_sigmoid(gh[d]);
        }
    }
}

#endif /* T4X_KERNELS_H */
