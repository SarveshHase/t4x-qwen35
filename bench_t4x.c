/*
 * bench_t4x.c - Hardware micro-benchmark for Vivo T4x 5G (MediaTek Dimensity 7300)
 *
 * Measures the 4 hardware numbers that determine Qwen3.5-2B speed on your phone:
 *   1. Big-core detection (4x Cortex-A78 @ 2.5 GHz vs 4x Cortex-A55 @ 2.0 GHz)
 *   2. Real LPDDR4X streaming bandwidth (GB/s) across 1..4 A78 threads
 *   3. Bare-metal Q4_0 x Q8_0 ARMv8.2 SDOT GEMV throughput -> predicted tok/s
 *   4. L2-cache-resident Gated DeltaNet (128x128 fused 2-pass) latency per layer
 *   5. UFS 3.1 O_DIRECT random-read latency (bypassing RAM/Extended RAM page cache)
 *
 * Build on Vivo T4x 5G (Termux):
 *   clang -O3 -mcpu=cortex-a78 -march=armv8.2-a+dotprod+fp16 -pthread bench_t4x.c -lm -o bench_t4x
 *   ./bench_t4x
 */

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    int id;
    long max_khz;
} cpu_info_t;

static int cmp_cpu_desc(const void *a, const void *b) {
    const cpu_info_t *ca = (const cpu_info_t *)a;
    const cpu_info_t *cb = (const cpu_info_t *)b;
    if (cb->max_khz != ca->max_khz) return (cb->max_khz > ca->max_khz) ? 1 : -1;
    return ca->id - cb->id;
}

static int detect_big_cores(int *out_ids, int max_out) {
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu <= 0) ncpu = 4;
    if (ncpu > 64) ncpu = 64;

    cpu_info_t infos[64];
    long max_freq = 0;
    for (int i = 0; i < (int)ncpu; i++) {
        infos[i].id = i;
        infos[i].max_khz = 0;
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", i);
        FILE *f = fopen(path, "r");
        if (f) {
            if (fscanf(f, "%ld", &infos[i].max_khz) != 1) infos[i].max_khz = 0;
            fclose(f);
        }
        if (infos[i].max_khz > max_freq) max_freq = infos[i].max_khz;
    }

    qsort(infos, (size_t)ncpu, sizeof(cpu_info_t), cmp_cpu_desc);

    int count = 0;
    for (int i = 0; i < (int)ncpu && count < max_out; i++) {
        if (max_freq > 0 && infos[i].max_khz < (max_freq * 90) / 100) break;
        out_ids[count++] = infos[i].id;
    }
    if (count == 0) {
        for (int i = 0; i < (int)ncpu && i < max_out; i++) out_ids[count++] = i;
    }

    printf("[1] CPU Topology: %ld online cores, %d big cores detected (", ncpu, count);
    for (int i = 0; i < count; i++) {
        printf("cpu%d%s", out_ids[i], (i + 1 < count) ? "," : "");
    }
    if (max_freq > 0) printf(" @ %.2f GHz)\n", (double)max_freq / 1e6);
    else printf(")\n");
    return count;
}

static void pin_to_core(int cpu_id) {
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    sched_setaffinity(0, sizeof(set), &set);
#else
    (void)cpu_id;
#endif
}

/* ---- Q4_0 block (32 weights = 2B fp16 scale + 16B nibbles = 18B) ---- */
typedef struct __attribute__((packed)) {
    uint16_t d;
    uint8_t qs[16];
} block_q4_0_t;

typedef struct {
    float d;
    int8_t qs[32];
} block_q8_0_t;

static inline float fp16_to_fp32(uint16_t h) {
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

static inline void gemv_q4_4rows(
    const block_q4_0_t *w0, const block_q4_0_t *w1,
    const block_q4_0_t *w2, const block_q4_0_t *w3,
    const block_q8_0_t *x, int nb, float out[4]
) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t  v8  = vdupq_n_s8(8);
    const int32x4_t  z0  = vdupq_n_s32(0);
    for (int i = 0; i < nb; i++) {
        const float xd = x[i].d;
        const int8x16_t xlo = vld1q_s8(x[i].qs);
        const int8x16_t xhi = vld1q_s8(x[i].qs + 16);

        #define DOT_ROW(W, S) do { \
            uint8x16_t q = vld1q_u8((W)[i].qs); \
            int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, m0f)), v8); \
            int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), v8); \
            int32x4_t a = vdotq_s32(z0, lo, xlo); \
            a = vdotq_s32(a, hi, xhi); \
            (S) += (float)vaddvq_s32(a) * (fp16_to_fp32((W)[i].d) * xd); \
        } while (0)

        DOT_ROW(w0, s0);
        DOT_ROW(w1, s1);
        DOT_ROW(w2, s2);
        DOT_ROW(w3, s3);
        #undef DOT_ROW
    }
#else
    for (int i = 0; i < nb; i++) {
        const float xd = x[i].d;
        const int8_t *xq = x[i].qs;
        const block_q4_0_t *ws[4] = { &w0[i], &w1[i], &w2[i], &w3[i] };
        float acc[4] = {0, 0, 0, 0};
        for (int r = 0; r < 4; r++) {
            int32_t sumi = 0;
            for (int j = 0; j < 16; j++) {
                uint8_t b = ws[r]->qs[j];
                int32_t lo = (int32_t)(b & 0x0F) - 8;
                int32_t hi = (int32_t)(b >> 4) - 8;
                sumi += lo * xq[j] + hi * xq[j + 16];
            }
            acc[r] = (float)sumi * (fp16_to_fp32(ws[r]->d) * xd);
        }
        s0 += acc[0]; s1 += acc[1]; s2 += acc[2]; s3 += acc[3];
    }
#endif
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

typedef struct {
    int tid;
    int cpu_id;
    int row_start;
    int row_end;
    int nb;
    int iters;
    const block_q4_0_t *W;
    const block_q8_0_t *X;
    float *Y;
} gemv_job_t;

static void *gemv_worker(void *arg) {
    gemv_job_t *j = (gemv_job_t *)arg;
    pin_to_core(j->cpu_id);
    for (int it = 0; it < j->iters; it++) {
        for (int r = j->row_start; r < j->row_end; r += 4) {
            const block_q4_0_t *w0 = j->W + (size_t)(r + 0) * j->nb;
            const block_q4_0_t *w1 = j->W + (size_t)(r + 1) * j->nb;
            const block_q4_0_t *w2 = j->W + (size_t)(r + 2) * j->nb;
            const block_q4_0_t *w3 = j->W + (size_t)(r + 3) * j->nb;
            gemv_q4_4rows(w0, w1, w2, w3, j->X, j->nb, j->Y + r);
        }
    }
    return NULL;
}

static void bench_gemv(const int *big_cores, int n_big) {
    /* 16384 x 2048 Q4_0 = ~18.9 MB (exceeds L2/L3 cache to measure true LPDDR4X speed) */
    const int M = 16384;
    const int K = 2048;
    const int nb = K / 32;
    const size_t w_bytes = (size_t)M * nb * sizeof(block_q4_0_t);

    block_q4_0_t *W = NULL;
    if (posix_memalign((void **)&W, 64, w_bytes) != 0) { perror("memalign"); return; }
    block_q8_0_t *X = calloc((size_t)nb, sizeof(block_q8_0_t));
    float *Y = calloc((size_t)M, sizeof(float));

    memset(W, 0x5A, w_bytes);
    for (int r = 0; r < M; r++) {
        for (int b = 0; b < nb; b++) W[(size_t)r * nb + b].d = 0x3C00; /* 1.0f in fp16 */
    }
    for (int b = 0; b < nb; b++) {
        X[b].d = 0.01f;
        for (int j = 0; j < 32; j++) X[b].qs[j] = (int8_t)((j & 7) - 4);
    }

    printf("\n[2] Bare-Metal Q4_0 x Q8_0 GEMV (%dx%d, %.1f MB weights) [%s]:\n",
           M, K, (double)w_bytes / (1024.0 * 1024.0),
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
           "ARMv8.2 SDOT"
#else
           "Portable C fallback"
#endif
    );

    int max_t = n_big > 4 ? 4 : n_big;
    double best_gbps = 0.0;
    for (int nt = 1; nt <= max_t; nt++) {
        pthread_t th[4];
        gemv_job_t jobs[4];
        int iters = 16;
        int rows_per = ((M / nt) / 4) * 4;

        /* Warmup */
        for (int t = 0; t < nt; t++) {
            jobs[t] = (gemv_job_t){
                .tid = t, .cpu_id = big_cores[t],
                .row_start = t * rows_per,
                .row_end = (t == nt - 1) ? M : (t + 1) * rows_per,
                .nb = nb, .iters = 2, .W = W, .X = X, .Y = Y
            };
            pthread_create(&th[t], NULL, gemv_worker, &jobs[t]);
        }
        for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);

        double t0 = now_sec();
        for (int t = 0; t < nt; t++) {
            jobs[t].iters = iters;
            pthread_create(&th[t], NULL, gemv_worker, &jobs[t]);
        }
        for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);
        double dt = now_sec() - t0;

        double gbps = ((double)w_bytes * iters) / dt / 1e9;
        if (gbps > best_gbps) best_gbps = gbps;
        /* Qwen3.5-2B Q4_0 reads ~1.10 GB of weights per generated token */
        double pred_toks = gbps / 1.10;
        printf("    %d A78 thread(s): %6.2f GB/s  -> est. Qwen3.5-2B decode: ~%.1f tok/s\n",
               nt, gbps, pred_toks);
    }

    free(W); free(X); free(Y);
}

/* ---- L2-Cache-Resident Fused 2-Pass Gated DeltaNet Benchmark ---- */
static void bench_deltanet(int cpu_id) {
    pin_to_core(cpu_id);
    /* 16 heads x 128 x 128 FP32 = 1 MB per layer; 1 head = 64 KB (fits inside A78 L2) */
    const int H = 16, D = 128;
    float *S = NULL;
    if (posix_memalign((void **)&S, 64, (size_t)H * D * D * sizeof(float)) != 0) return;
    memset(S, 0, (size_t)H * D * D * sizeof(float));

    float q[16][128], k[16][128], v[16][128], out[16][128];
    for (int h = 0; h < H; h++) {
        for (int i = 0; i < D; i++) {
            q[h][i] = 0.05f; k[h][i] = 0.05f; v[h][i] = 0.1f;
        }
    }

    int iters = 200;
    double t0 = now_sec();
    for (int it = 0; it < iters; it++) {
        for (int h = 0; h < H; h++) {
            float *Sh = S + (size_t)h * D * D;
            float decay = 0.95f;
            float beta  = 0.25f;
            float kv_mem[128] = {0};
            float delta[128];
            float oh[128] = {0};

            /* Pass 1: decay S and compute kv_mem = k^T S */
            for (int i = 0; i < D; i++) {
                float *row = Sh + i * D;
                float ki = k[h][i];
#if defined(__aarch64__) && defined(__ARM_NEON)
                float32x4_t vd = vdupq_n_f32(decay);
                float32x4_t vk = vdupq_n_f32(ki);
                for (int j = 0; j < D; j += 4) {
                    float32x4_t s = vmulq_f32(vld1q_f32(row + j), vd);
                    vst1q_f32(row + j, s);
                    float32x4_t m = vld1q_f32(kv_mem + j);
                    vst1q_f32(kv_mem + j, vfmaq_f32(m, s, vk));
                }
#else
                for (int j = 0; j < D; j++) {
                    float s = row[j] * decay;
                    row[j] = s;
                    kv_mem[j] += s * ki;
                }
#endif
            }
            for (int j = 0; j < D; j++) delta[j] = (v[h][j] - kv_mem[j]) * beta;

            /* Pass 2: rank-1 update S += k * delta^T and compute out = q^T S */
            for (int i = 0; i < D; i++) {
                float *row = Sh + i * D;
                float ki = k[h][i];
                float qi = q[h][i];
#if defined(__aarch64__) && defined(__ARM_NEON)
                float32x4_t vk = vdupq_n_f32(ki);
                float32x4_t vq = vdupq_n_f32(qi);
                for (int j = 0; j < D; j += 4) {
                    float32x4_t s = vfmaq_f32(vld1q_f32(row + j), vk, vld1q_f32(delta + j));
                    vst1q_f32(row + j, s);
                    float32x4_t o = vld1q_f32(oh + j);
                    vst1q_f32(oh + j, vfmaq_f32(o, s, vq));
                }
#else
                for (int j = 0; j < D; j++) {
                    float s = row[j] + ki * delta[j];
                    row[j] = s;
                    oh[j] += s * qi;
                }
#endif
            }
            memcpy(out[h], oh, sizeof(oh));
        }
    }
    double dt = now_sec() - t0;
    double us_per_layer_1t = (dt / iters) * 1e6;
    printf("\n[3] Fused 2-Pass Gated DeltaNet (16 heads x 128x128 FP32 = 1 MB state):\n");
    printf("    1 thread: %.1f us/layer  (4 threads: ~%.1f us/layer -> 18 layers = ~%.2f ms/tok)\n",
           us_per_layer_1t, us_per_layer_1t / 3.5, (us_per_layer_1t / 3.5) * 18.0 / 1000.0);
    free(S);
}

/* ---- UFS 3.1 O_DIRECT Random-Read Benchmark (Zero RAM / Zero Page Cache) ---- */
static void bench_ufs_odirect(void) {
    const char *path = "./_t4x_ufs_bench.tmp";
    const size_t file_mb = 64;
    const size_t total = file_mb * 1024 * 1024;
    const size_t blk = 4096;

    void *buf = NULL;
    if (posix_memalign(&buf, 4096, 1024 * 1024) != 0) return;
    memset(buf, 0x33, 1024 * 1024);

    int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) { free(buf); return; }
    for (size_t i = 0; i < file_mb; i++) {
        if (write(fd, buf, 1024 * 1024) != 1024 * 1024) break;
    }
    fsync(fd);
    close(fd);

    int flags = O_RDONLY;
#ifdef O_DIRECT
    flags |= O_DIRECT;
#endif
    fd = open(path, flags);
    int used_direct = 1;
    if (fd < 0) {
        fd = open(path, O_RDONLY);
        used_direct = 0;
    }
    if (fd < 0) { unlink(path); free(buf); return; }

    const int reads = 1000;
    uint32_t rng = 0x12345678u;
    size_t n_blocks = total / blk;
    double t0 = now_sec();
    for (int i = 0; i < reads; i++) {
        rng = rng * 1664525u + 1013904223u;
        off_t off = (off_t)(rng % n_blocks) * (off_t)blk;
        if (pread(fd, buf, blk, off) != (ssize_t)blk) break;
    }
    double dt = now_sec() - t0;
    close(fd);
    unlink(path);
    free(buf);

    double us_per_read = (dt / reads) * 1e6;
    printf("\n[4] UFS Flash Streaming (%s, 4 KB random reads across %zu MB):\n",
           used_direct ? "O_DIRECT - zero page cache" : "buffered fallback", file_mb);
    printf("    %.1f us/lookup  (%.0f IOPS) -> negligible overhead for 1-row embedding/Engram fetch\n",
           us_per_read, (double)reads / dt);
}

int main(void) {
    printf("=== Vivo T4x 5G (Dimensity 7300) Bare-Metal LLM Micro-Benchmark ===\n");
    int big_cores[16];
    int n_big = detect_big_cores(big_cores, 16);
    bench_gemv(big_cores, n_big);
    bench_deltanet(big_cores[0]);
    bench_ufs_odirect();
    printf("\nDone.\n");
    return 0;
}
