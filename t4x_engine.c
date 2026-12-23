/*
 * t4x_engine.c - Bare-metal single-model LLM engine for Qwen/Qwen3.5-2B
 *                tuned for Vivo T4x 5G (MediaTek Dimensity 7300).
 *
 * Zero dependencies: no llama.cpp, no PyTorch, no ONNX, no NeuroPilot.
 * Pure C11 + ARMv8.2-A NEON/SDOT + pthreads + Linux UFS O_DIRECT.
 *
 * Usage:
 *   ./t4x_qwen35 model.t4x tok.bin -p "Explain quantum tunneling simply."
 *   ./t4x_qwen35 model.t4x tok.bin --chat
 *   ./t4x_qwen35 model.t4x tok.bin --ufs-embed -n 128 -p "Hello"
 */

#define _GNU_SOURCE
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "t4x_format.h"
#include "t4x_kernels.h"
#include "t4x_ufs.h"
#include "t4x_tokenizer.h"

static double t4x_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline size_t align64(size_t x) {
    return (x + 63u) & ~(size_t)63u;
}

/* ==================== Model Pointers (Zero-Copy mmap) ==================== */

typedef struct {
    int is_full_attn;
    const float *in_norm;     /* [2048] (1+w folded) */
    const float *post_norm;   /* [2048] (1+w folded) */

    /* Linear attention (Gated DeltaNet) weights */
    const block_q4_0_t *in_proj_qkv; /* [6144, 2048] */
    const block_q4_0_t *in_proj_z;   /* [2048, 2048] */
    const float        *in_proj_a;   /* [16, 2048] FP32 */
    const float        *in_proj_b;   /* [16, 2048] FP32 */
    const float        *conv1d_w;    /* [6144, 4] FP32 */
    const float        *A_log;       /* [16] FP32 */
    const float        *dt_bias;     /* [16] FP32 */
    const float        *gdn_norm_w;  /* [128] FP32 (NOT +1) */
    const block_q4_0_t *out_proj;    /* [2048, 2048] */

    /* Full attention (GQA + output gate) weights */
    const block_q4_0_t *q_proj;      /* [4096, 2048] */
    const block_q4_0_t *k_proj;      /* [512, 2048] */
    const block_q4_0_t *v_proj;      /* [512, 2048] */
    const block_q4_0_t *o_proj;      /* [2048, 2048] */
    const float        *q_norm;      /* [256] (1+w folded) */
    const float        *k_norm;      /* [256] (1+w folded) */

    /* SwiGLU MLP weights */
    const block_q4_0_t *gate_proj;   /* [6144, 2048] */
    const block_q4_0_t *up_proj;     /* [6144, 2048] */
    const block_q4_0_t *down_proj;   /* [2048, 6144] */
} t4x_layer_weights_t;

typedef struct {
    int      fd;
    size_t   file_size;
    uint8_t *mmap_base;

    t4x_header_t hdr;
    int num_layers;
    int vocab_size;

    const block_q4_0_t *embed_tokens; /* [vocab_size, 2048] Q4_0 */
    const float        *final_norm;   /* [2048] (1+w folded) */
    t4x_layer_weights_t layers[Q35_NUM_LAYERS];

    int use_ufs_embed;
    t4x_ufs_reader_t ufs_embed;
} t4x_model_t;

/* ==================== Runtime State (Fixed Memory Budget) ==================== */

typedef struct {
    int max_seq;
    int n_lin;
    int n_full;
    int layer_to_subidx[Q35_NUM_LAYERS];

    /* Persistent recurrent state (18 layers: ~19.3 MB total!) */
    float *gdn_state;   /* [n_lin, 16, 128, 128] FP32 (18 MB) */
    float *conv_state;  /* [n_lin, 6144, 3] FP32 (1.3 MB) */

    /* Persistent KV cache (ONLY 6 full-attn layers: 12 KB/token!) */
    uint16_t *k_cache;  /* [n_full, max_seq, 2, 256] FP16 */
    uint16_t *v_cache;  /* [n_full, max_seq, 2, 256] FP16 */

    /* Activation scratch buffers (< 2 MB total) */
    float        *x;          /* [2048] */
    float        *xb;         /* [2048] */
    float        *xb2;        /* [2048] */
    float        *qkv;        /* [6144] */
    float        *z_buf;      /* [2048] */
    float        *qg_buf;     /* [4096] */
    float        *q_buf;      /* [2048] */
    float        *gate_buf;   /* [2048] */
    float        *k_buf;      /* [512] */
    float        *v_buf;      /* [512] */
    float        *attn_sc;    /* [8 * max_seq] */
    float        *mlp_buf;    /* [6144] */
    float        *logits;     /* [vocab_size] */
    block_q8_0_t *xq_2048;    /* [B, 2048 / 32] */
    block_q8_0_t *xq_6144;    /* [B, 6144 / 32] */
    block_q8_0_t *xq_pack;    /* [6144 / 32, B] L1-contiguous packed batch */
} t4x_state_t;

static void *t4x_alloc64(size_t bytes) {
    void *p = NULL;
    if (posix_memalign(&p, 64, bytes ? bytes : 64) != 0) {
        fprintf(stderr, "OOM allocating %zu bytes\n", bytes);
        exit(1);
    }
    memset(p, 0, bytes);
    return p;
}

static int t4x_model_load(t4x_model_t *m, const char *path, int use_ufs_embed) {
    memset(m, 0, sizeof(*m));
    m->fd = open(path, O_RDONLY);
    if (m->fd < 0) { perror("open model"); return -1; }

    struct stat st;
    if (fstat(m->fd, &st) != 0) { perror("fstat"); close(m->fd); return -1; }
    m->file_size = (size_t)st.st_size;

    m->mmap_base = (uint8_t *)mmap(NULL, m->file_size, PROT_READ, MAP_PRIVATE, m->fd, 0);
    if (m->mmap_base == MAP_FAILED) { perror("mmap"); close(m->fd); return -1; }
    if (!use_ufs_embed) {
        madvise(m->mmap_base, m->file_size, MADV_WILLNEED);
    }

    memcpy(&m->hdr, m->mmap_base, sizeof(t4x_header_t));
    if (m->hdr.magic != T4X_MAGIC || m->hdr.version != T4X_VERSION) {
        fprintf(stderr, "Invalid T4X model file (bad magic/version)\n");
        munmap(m->mmap_base, m->file_size);
        close(m->fd);
        return -1;
    }
    if (m->hdr.hidden_size != Q35_HIDDEN_SIZE ||
        m->hdr.intermediate_size != Q35_INTERMEDIATE_SIZE ||
        m->hdr.num_layers == 0 || m->hdr.num_layers > Q35_NUM_LAYERS) {
        fprintf(stderr, "Model dimensions do not match Qwen3.5-2B bare-metal engine\n");
        munmap(m->mmap_base, m->file_size);
        close(m->fd);
        return -1;
    }

    m->num_layers   = (int)m->hdr.num_layers;
    m->vocab_size   = (int)m->hdr.vocab_size;
    m->embed_tokens = (const block_q4_0_t *)(m->mmap_base + m->hdr.embed_offset);
    m->final_norm   = (const float *)(m->mmap_base + m->hdr.final_norm_offset);

    for (int l = 0; l < m->num_layers; l++) {
        t4x_layer_weights_t *lw = &m->layers[l];
        lw->is_full_attn = is_full_attn_layer(l);
        size_t off = (size_t)m->hdr.layers_offset[l];

        lw->in_norm   = (const float *)(m->mmap_base + off); off = align64(off + Q35_HIDDEN_SIZE * sizeof(float));
        lw->post_norm = (const float *)(m->mmap_base + off); off = align64(off + Q35_HIDDEN_SIZE * sizeof(float));

        if (!lw->is_full_attn) {
            lw->in_proj_qkv = (const block_q4_0_t *)(m->mmap_base + off);
            off = align64(off + q4_mat_bytes(Q35_LIN_QKV_DIM, Q35_HIDDEN_SIZE));
            lw->in_proj_z   = (const block_q4_0_t *)(m->mmap_base + off);
            off = align64(off + q4_mat_bytes(Q35_LIN_VAL_DIM, Q35_HIDDEN_SIZE));
            lw->in_proj_a   = (const float *)(m->mmap_base + off);
            off = align64(off + Q35_LIN_V_HEADS * Q35_HIDDEN_SIZE * sizeof(float));
            lw->in_proj_b   = (const float *)(m->mmap_base + off);
            off = align64(off + Q35_LIN_V_HEADS * Q35_HIDDEN_SIZE * sizeof(float));
            lw->conv1d_w    = (const float *)(m->mmap_base + off);
            off = align64(off + Q35_LIN_QKV_DIM * Q35_LIN_CONV_K * sizeof(float));
            lw->A_log       = (const float *)(m->mmap_base + off);
            off = align64(off + Q35_LIN_V_HEADS * sizeof(float));
            lw->dt_bias     = (const float *)(m->mmap_base + off);
            off = align64(off + Q35_LIN_V_HEADS * sizeof(float));
            lw->gdn_norm_w  = (const float *)(m->mmap_base + off);
            off = align64(off + Q35_LIN_V_DIM * sizeof(float));
            lw->out_proj    = (const block_q4_0_t *)(m->mmap_base + off);
            off = align64(off + q4_mat_bytes(Q35_HIDDEN_SIZE, Q35_LIN_VAL_DIM));
        } else {
            lw->q_proj = (const block_q4_0_t *)(m->mmap_base + off);
            off = align64(off + q4_mat_bytes(Q35_ATTN_QG_DIM, Q35_HIDDEN_SIZE));
            lw->k_proj = (const block_q4_0_t *)(m->mmap_base + off);
            off = align64(off + q4_mat_bytes(Q35_ATTN_KV_DIM, Q35_HIDDEN_SIZE));
            lw->v_proj = (const block_q4_0_t *)(m->mmap_base + off);
            off = align64(off + q4_mat_bytes(Q35_ATTN_KV_DIM, Q35_HIDDEN_SIZE));
            lw->o_proj = (const block_q4_0_t *)(m->mmap_base + off);
            off = align64(off + q4_mat_bytes(Q35_HIDDEN_SIZE, Q35_ATTN_Q_DIM));
            lw->q_norm = (const float *)(m->mmap_base + off);
            off = align64(off + Q35_ATTN_HEAD_DIM * sizeof(float));
            lw->k_norm = (const float *)(m->mmap_base + off);
            off = align64(off + Q35_ATTN_HEAD_DIM * sizeof(float));
        }

        lw->gate_proj = (const block_q4_0_t *)(m->mmap_base + off);
        off = align64(off + q4_mat_bytes(Q35_INTERMEDIATE_SIZE, Q35_HIDDEN_SIZE));
        lw->up_proj   = (const block_q4_0_t *)(m->mmap_base + off);
        off = align64(off + q4_mat_bytes(Q35_INTERMEDIATE_SIZE, Q35_HIDDEN_SIZE));
        lw->down_proj = (const block_q4_0_t *)(m->mmap_base + off);
    }

    m->use_ufs_embed = use_ufs_embed;
    if (use_ufs_embed) {
        if (t4x_ufs_open(&m->ufs_embed, path, m->hdr.embed_offset, q4_row_bytes(Q35_HIDDEN_SIZE)) != 0) {
            fprintf(stderr, "Warning: UFS O_DIRECT open failed, falling back to mmap embeddings\n");
            m->use_ufs_embed = 0;
        }
    }
    return 0;
}

static void t4x_model_free(t4x_model_t *m) {
    if (m->use_ufs_embed) t4x_ufs_close(&m->ufs_embed);
    if (m->mmap_base && m->mmap_base != MAP_FAILED) munmap(m->mmap_base, m->file_size);
    if (m->fd >= 0) close(m->fd);
    memset(m, 0, sizeof(*m));
}

static void t4x_state_init(t4x_state_t *s, const t4x_model_t *m, int max_seq) {
    memset(s, 0, sizeof(*s));
    s->max_seq = max_seq;
    for (int l = 0; l < m->num_layers; l++) {
        if (is_full_attn_layer(l)) s->layer_to_subidx[l] = s->n_full++;
        else                       s->layer_to_subidx[l] = s->n_lin++;
    }

    s->gdn_state  = (float *)t4x_alloc64((size_t)s->n_lin * Q35_LIN_V_HEADS * Q35_LIN_K_DIM * Q35_LIN_V_DIM * sizeof(float));
    s->conv_state = (float *)t4x_alloc64((size_t)s->n_lin * Q35_LIN_QKV_DIM * 3 * sizeof(float));
    s->k_cache    = (uint16_t *)t4x_alloc64((size_t)s->n_full * max_seq * Q35_ATTN_KV_HEADS * Q35_ATTN_HEAD_DIM * sizeof(uint16_t));
    s->v_cache    = (uint16_t *)t4x_alloc64((size_t)s->n_full * max_seq * Q35_ATTN_KV_HEADS * Q35_ATTN_HEAD_DIM * sizeof(uint16_t));

    s->x        = (float *)t4x_alloc64((size_t)T4X_PREFILL_CHUNK * Q35_HIDDEN_SIZE * sizeof(float));
    s->xb       = (float *)t4x_alloc64((size_t)T4X_PREFILL_CHUNK * Q35_HIDDEN_SIZE * sizeof(float));
    s->xb2      = (float *)t4x_alloc64((size_t)T4X_PREFILL_CHUNK * Q35_HIDDEN_SIZE * sizeof(float));
    s->qkv      = (float *)t4x_alloc64((size_t)T4X_PREFILL_CHUNK * Q35_LIN_QKV_DIM * sizeof(float));
    s->z_buf    = (float *)t4x_alloc64((size_t)T4X_PREFILL_CHUNK * Q35_LIN_VAL_DIM * sizeof(float));
    s->qg_buf   = (float *)t4x_alloc64((size_t)T4X_PREFILL_CHUNK * Q35_ATTN_QG_DIM * sizeof(float));
    s->q_buf    = (float *)t4x_alloc64(Q35_ATTN_Q_DIM * sizeof(float));
    s->gate_buf = (float *)t4x_alloc64(Q35_ATTN_Q_DIM * sizeof(float));
    s->k_buf    = (float *)t4x_alloc64((size_t)T4X_PREFILL_CHUNK * Q35_ATTN_KV_DIM * sizeof(float));
    s->v_buf    = (float *)t4x_alloc64((size_t)T4X_PREFILL_CHUNK * Q35_ATTN_KV_DIM * sizeof(float));
    s->attn_sc  = (float *)t4x_alloc64((size_t)Q35_ATTN_Q_HEADS * max_seq * sizeof(float));
    s->mlp_buf  = (float *)t4x_alloc64((size_t)T4X_PREFILL_CHUNK * Q35_INTERMEDIATE_SIZE * sizeof(float));
    s->logits   = (float *)t4x_alloc64((size_t)m->vocab_size * sizeof(float));
    s->xq_2048  = (block_q8_0_t *)t4x_alloc64((size_t)T4X_PREFILL_CHUNK * (Q35_HIDDEN_SIZE / 32) * sizeof(block_q8_0_t));
    s->xq_6144  = (block_q8_0_t *)t4x_alloc64((size_t)T4X_PREFILL_CHUNK * (Q35_INTERMEDIATE_SIZE / 32) * sizeof(block_q8_0_t));
    s->xq_pack  = (block_q8_0_t *)t4x_alloc64((size_t)T4X_PREFILL_CHUNK * (Q35_INTERMEDIATE_SIZE / 32) * sizeof(block_q8_0_t));
}

static void t4x_state_reset(t4x_state_t *s) {
    memset(s->gdn_state,  0, (size_t)s->n_lin * Q35_LIN_V_HEADS * Q35_LIN_K_DIM * Q35_LIN_V_DIM * sizeof(float));
    memset(s->conv_state, 0, (size_t)s->n_lin * Q35_LIN_QKV_DIM * 3 * sizeof(float));
}

static void t4x_state_free(t4x_state_t *s) {
    free(s->gdn_state); free(s->conv_state);
    free(s->k_cache);   free(s->v_cache);
    free(s->x);         free(s->xb);        free(s->xb2);
    free(s->qkv);       free(s->z_buf);     free(s->qg_buf);
    free(s->q_buf);     free(s->gate_buf);  free(s->k_buf);
    free(s->v_buf);     free(s->attn_sc);   free(s->mlp_buf);
    free(s->logits);    free(s->xq_2048);   free(s->xq_6144);   free(s->xq_pack);
    memset(s, 0, sizeof(*s));
}

/* ==================== Single-Token Forward Pass ==================== */

static void t4x_forward_token(t4x_model_t *m, t4x_state_t *s, t4x_pool_t *pool,
                              int32_t token_id, int pos, int compute_logits) {
    /* 1. Token embedding lookup (from RAM mmap OR straight from UFS 3.1 O_DIRECT) */
    if (token_id < 0 || token_id >= m->vocab_size) token_id = 0;
    if (m->use_ufs_embed) {
        t4x_ufs_read_q4_row(&m->ufs_embed, (uint64_t)token_id, s->x, Q35_HIDDEN_SIZE);
    } else {
        const block_q4_0_t *row = m->embed_tokens + (size_t)token_id * (Q35_HIDDEN_SIZE / 32);
        t4x_dequant_q4_0_row(row, s->x, Q35_HIDDEN_SIZE);
    }

    /* 2. 24-Layer Hybrid Transformer Stack (18 Gated DeltaNet + 6 Full Attention) */
    for (int l = 0; l < m->num_layers; l++) {
        const t4x_layer_weights_t *lw = &m->layers[l];

        /* Pre-attention RMSNorm (1+w already folded) */
        t4x_rmsnorm(s->xb, s->x, lw->in_norm, Q35_HIDDEN_SIZE, Q35_RMS_EPS);
        t4x_quantize_q8_0(s->xb, s->xq_2048, Q35_HIDDEN_SIZE);

        if (!lw->is_full_attn) {
            /* ---------- Gated DeltaNet Linear Attention Layer ---------- */
            const int lin_idx = s->layer_to_subidx[l];
            t4x_gemv_q4(pool, lw->in_proj_qkv, s->xq_2048, s->qkv,   Q35_LIN_QKV_DIM, Q35_HIDDEN_SIZE);
            t4x_gemv_q4(pool, lw->in_proj_z,   s->xq_2048, s->z_buf, Q35_LIN_VAL_DIM, Q35_HIDDEN_SIZE);

            float a_val[Q35_LIN_V_HEADS], b_val[Q35_LIN_V_HEADS];
            float g_val[Q35_LIN_V_HEADS], beta_val[Q35_LIN_V_HEADS];
            t4x_gemv_fp32(lw->in_proj_a, s->xb, a_val, Q35_LIN_V_HEADS, Q35_HIDDEN_SIZE);
            t4x_gemv_fp32(lw->in_proj_b, s->xb, b_val, Q35_LIN_V_HEADS, Q35_HIDDEN_SIZE);

            for (int h = 0; h < Q35_LIN_V_HEADS; h++) {
                beta_val[h] = t4x_sigmoid(b_val[h]);
                g_val[h]    = -expf(lw->A_log[h]) * t4x_softplus(a_val[h] + lw->dt_bias[h]);
            }

            /* Causal Conv1d (kernel=4) + SiLU */
            float *cstate = s->conv_state + (size_t)lin_idx * Q35_LIN_QKV_DIM * 3;
            t4x_conv1d_silu_step(s->qkv, cstate, lw->conv1d_w, Q35_LIN_QKV_DIM);

            /* Fused 2-pass L2-resident Gated Delta Rule + Qwen3_5RMSNormGated */
            t4x_gdn_ctx_t gctx = {
                .q      = s->qkv,
                .k      = s->qkv + Q35_LIN_KEY_DIM,
                .v      = s->qkv + Q35_LIN_KEY_DIM * 2,
                .z      = s->z_buf,
                .g      = g_val,
                .beta   = beta_val,
                .norm_w = lw->gdn_norm_w,
                .state  = s->gdn_state + (size_t)lin_idx * Q35_LIN_V_HEADS * Q35_LIN_K_DIM * Q35_LIN_V_DIM,
                .out    = s->xb2
            };
            t4x_pool_run(pool, t4x_gdn_task, &gctx);

            /* Output projection -> residual add */
            t4x_quantize_q8_0(s->xb2, s->xq_2048, Q35_LIN_VAL_DIM);
            t4x_gemv_q4(pool, lw->out_proj, s->xq_2048, s->xb, Q35_HIDDEN_SIZE, Q35_LIN_VAL_DIM);
        } else {
            /* ---------- Full GQA Softmax Attention + Output Gate ---------- */
            const int f_idx = s->layer_to_subidx[l];
            t4x_gemv_q4(pool, lw->q_proj, s->xq_2048, s->qg_buf, Q35_ATTN_QG_DIM, Q35_HIDDEN_SIZE);
            t4x_gemv_q4(pool, lw->k_proj, s->xq_2048, s->k_buf,  Q35_ATTN_KV_DIM, Q35_HIDDEN_SIZE);
            t4x_gemv_q4(pool, lw->v_proj, s->xq_2048, s->v_buf,  Q35_ATTN_KV_DIM, Q35_HIDDEN_SIZE);

            /* De-interleave per-head [Q(256), gate(256)] and apply Q-RMSNorm */
            for (int h = 0; h < Q35_ATTN_Q_HEADS; h++) {
                const float *src_q = s->qg_buf + h * (Q35_ATTN_HEAD_DIM * 2);
                const float *src_g = src_q + Q35_ATTN_HEAD_DIM;
                t4x_rmsnorm(s->q_buf + h * Q35_ATTN_HEAD_DIM, src_q, lw->q_norm, Q35_ATTN_HEAD_DIM, Q35_RMS_EPS);
                memcpy(s->gate_buf + h * Q35_ATTN_HEAD_DIM, src_g, Q35_ATTN_HEAD_DIM * sizeof(float));
            }
            /* K-RMSNorm */
            for (int h = 0; h < Q35_ATTN_KV_HEADS; h++) {
                float *kh = s->k_buf + h * Q35_ATTN_HEAD_DIM;
                t4x_rmsnorm(kh, kh, lw->k_norm, Q35_ATTN_HEAD_DIM, Q35_RMS_EPS);
            }

            /* Partial RoPE (64/256 dims) */
            t4x_apply_partial_rope(s->q_buf, Q35_ATTN_Q_HEADS,  Q35_ATTN_HEAD_DIM, pos);
            t4x_apply_partial_rope(s->k_buf, Q35_ATTN_KV_HEADS, Q35_ATTN_HEAD_DIM, pos);

            /* Store K, V in FP16 KV cache */
            size_t kv_stride = (size_t)s->max_seq * Q35_ATTN_KV_DIM;
            uint16_t *k_layer = s->k_cache + (size_t)f_idx * kv_stride;
            uint16_t *v_layer = s->v_cache + (size_t)f_idx * kv_stride;
            uint16_t *k_dst = k_layer + (size_t)pos * Q35_ATTN_KV_DIM;
            uint16_t *v_dst = v_layer + (size_t)pos * Q35_ATTN_KV_DIM;
            for (int i = 0; i < Q35_ATTN_KV_DIM; i++) {
                k_dst[i] = t4x_fp32_to_fp16(s->k_buf[i]);
                v_dst[i] = t4x_fp32_to_fp16(s->v_buf[i]);
            }

            t4x_attn_ctx_t actx = {
                .q = s->q_buf, .gate = s->gate_buf,
                .k_cache = k_layer, .v_cache = v_layer,
                .scores = s->attn_sc, .out = s->xb2,
                .seq_len = pos + 1, .max_seq = s->max_seq
            };
            t4x_pool_run(pool, t4x_attn_task, &actx);

            /* Output projection -> residual add */
            t4x_quantize_q8_0(s->xb2, s->xq_2048, Q35_ATTN_Q_DIM);
            t4x_gemv_q4(pool, lw->o_proj, s->xq_2048, s->xb, Q35_HIDDEN_SIZE, Q35_ATTN_Q_DIM);
        }

        for (int i = 0; i < Q35_HIDDEN_SIZE; i++) s->x[i] += s->xb[i];

        /* ---------- SwiGLU MLP (Fused gate+up -> down) ---------- */
        t4x_rmsnorm(s->xb, s->x, lw->post_norm, Q35_HIDDEN_SIZE, Q35_RMS_EPS);
        t4x_quantize_q8_0(s->xb, s->xq_2048, Q35_HIDDEN_SIZE);
        t4x_mlp_gate_up_fused(pool, lw->gate_proj, lw->up_proj, s->xq_2048, s->mlp_buf,
                              Q35_INTERMEDIATE_SIZE, Q35_HIDDEN_SIZE);
        t4x_quantize_q8_0(s->mlp_buf, s->xq_6144, Q35_INTERMEDIATE_SIZE);
        t4x_gemv_q4(pool, lw->down_proj, s->xq_6144, s->xb, Q35_HIDDEN_SIZE, Q35_INTERMEDIATE_SIZE);

        for (int i = 0; i < Q35_HIDDEN_SIZE; i++) s->x[i] += s->xb[i];
    }

    if (!compute_logits) return;

    /* 3. Final RMSNorm + tied lm_head (Q4_0) */
    t4x_rmsnorm(s->xb, s->x, m->final_norm, Q35_HIDDEN_SIZE, Q35_RMS_EPS);
    t4x_quantize_q8_0(s->xb, s->xq_2048, Q35_HIDDEN_SIZE);
    t4x_gemv_q4(pool, m->embed_tokens, s->xq_2048, s->logits, m->vocab_size, Q35_HIDDEN_SIZE);
}

/* ==================== Batched Prefill Forward Pass (B <= 32) ==================== */

static void t4x_forward_batch(t4x_model_t *m, t4x_state_t *s, t4x_pool_t *pool,
                              const int32_t *token_ids, int B, int start_pos, int compute_logits) {
    if (B == 1) {
        t4x_forward_token(m, s, pool, token_ids[0], start_pos, compute_logits);
        return;
    }

    const int nb2048 = Q35_HIDDEN_SIZE / 32;
    const int nb6144 = Q35_INTERMEDIATE_SIZE / 32;

    /* 1. Embedding lookup for all B tokens */
    for (int t = 0; t < B; t++) {
        int32_t tid = token_ids[t];
        if (tid < 0 || tid >= m->vocab_size) tid = 0;
        float *xt = s->x + (size_t)t * Q35_HIDDEN_SIZE;
        if (m->use_ufs_embed) {
            t4x_ufs_read_q4_row(&m->ufs_embed, (uint64_t)tid, xt, Q35_HIDDEN_SIZE);
        } else {
            const block_q4_0_t *row = m->embed_tokens + (size_t)tid * nb2048;
            t4x_dequant_q4_0_row(row, xt, Q35_HIDDEN_SIZE);
        }
    }

    /* 2. 24-Layer Hybrid Stack with single-load batched SDOT GEMM */
    for (int l = 0; l < m->num_layers; l++) {
        const t4x_layer_weights_t *lw = &m->layers[l];

        for (int t = 0; t < B; t++) {
            float *xt  = s->x  + (size_t)t * Q35_HIDDEN_SIZE;
            float *xbt = s->xb + (size_t)t * Q35_HIDDEN_SIZE;
            t4x_rmsnorm(xbt, xt, lw->in_norm, Q35_HIDDEN_SIZE, Q35_RMS_EPS);
            t4x_quantize_q8_0(xbt, s->xq_2048 + (size_t)t * nb2048, Q35_HIDDEN_SIZE);
        }
        t4x_pack_q8_batch(s->xq_2048, s->xq_pack, B, nb2048);

        if (!lw->is_full_attn) {
            const int lin_idx = s->layer_to_subidx[l];
            t4x_gemm_q4(pool, lw->in_proj_qkv, s->xq_pack, s->qkv,   Q35_LIN_QKV_DIM, Q35_HIDDEN_SIZE, B);
            t4x_gemm_q4(pool, lw->in_proj_z,   s->xq_pack, s->z_buf, Q35_LIN_VAL_DIM, Q35_HIDDEN_SIZE, B);

            float *cstate = s->conv_state + (size_t)lin_idx * Q35_LIN_QKV_DIM * 3;
            float *gstate = s->gdn_state  + (size_t)lin_idx * Q35_LIN_V_HEADS * Q35_LIN_K_DIM * Q35_LIN_V_DIM;

            for (int t = 0; t < B; t++) {
                float *xbt  = s->xb    + (size_t)t * Q35_HIDDEN_SIZE;
                float *qkvt = s->qkv   + (size_t)t * Q35_LIN_QKV_DIM;
                float *zt   = s->z_buf + (size_t)t * Q35_LIN_VAL_DIM;
                float *outt = s->xb2   + (size_t)t * Q35_HIDDEN_SIZE;

                float a_val[Q35_LIN_V_HEADS], b_val[Q35_LIN_V_HEADS];
                float g_val[Q35_LIN_V_HEADS], beta_val[Q35_LIN_V_HEADS];
                t4x_gemv_fp32(lw->in_proj_a, xbt, a_val, Q35_LIN_V_HEADS, Q35_HIDDEN_SIZE);
                t4x_gemv_fp32(lw->in_proj_b, xbt, b_val, Q35_LIN_V_HEADS, Q35_HIDDEN_SIZE);
                for (int h = 0; h < Q35_LIN_V_HEADS; h++) {
                    beta_val[h] = t4x_sigmoid(b_val[h]);
                    g_val[h]    = -expf(lw->A_log[h]) * t4x_softplus(a_val[h] + lw->dt_bias[h]);
                }

                t4x_conv1d_silu_step(qkvt, cstate, lw->conv1d_w, Q35_LIN_QKV_DIM);

                t4x_gdn_ctx_t gctx = {
                    .q = qkvt, .k = qkvt + Q35_LIN_KEY_DIM, .v = qkvt + Q35_LIN_KEY_DIM * 2,
                    .z = zt, .g = g_val, .beta = beta_val, .norm_w = lw->gdn_norm_w,
                    .state = gstate, .out = outt
                };
                t4x_pool_run(pool, t4x_gdn_task, &gctx);
                t4x_quantize_q8_0(outt, s->xq_2048 + (size_t)t * nb2048, Q35_LIN_VAL_DIM);
            }

            t4x_pack_q8_batch(s->xq_2048, s->xq_pack, B, nb2048);
            t4x_gemm_q4(pool, lw->out_proj, s->xq_pack, s->xb, Q35_HIDDEN_SIZE, Q35_LIN_VAL_DIM, B);
        } else {
            const int f_idx = s->layer_to_subidx[l];
            t4x_gemm_q4(pool, lw->q_proj, s->xq_pack, s->qg_buf, Q35_ATTN_QG_DIM, Q35_HIDDEN_SIZE, B);
            t4x_gemm_q4(pool, lw->k_proj, s->xq_pack, s->k_buf,  Q35_ATTN_KV_DIM, Q35_HIDDEN_SIZE, B);
            t4x_gemm_q4(pool, lw->v_proj, s->xq_pack, s->v_buf,  Q35_ATTN_KV_DIM, Q35_HIDDEN_SIZE, B);

            size_t kv_stride = (size_t)s->max_seq * Q35_ATTN_KV_DIM;
            uint16_t *k_layer = s->k_cache + (size_t)f_idx * kv_stride;
            uint16_t *v_layer = s->v_cache + (size_t)f_idx * kv_stride;

            for (int t = 0; t < B; t++) {
                int pos = start_pos + t;
                const float *qgt = s->qg_buf + (size_t)t * Q35_ATTN_QG_DIM;
                float *kt = s->k_buf + (size_t)t * Q35_ATTN_KV_DIM;
                float *vt = s->v_buf + (size_t)t * Q35_ATTN_KV_DIM;
                float *outt = s->xb2 + (size_t)t * Q35_HIDDEN_SIZE;

                for (int h = 0; h < Q35_ATTN_Q_HEADS; h++) {
                    const float *src_q = qgt + h * (Q35_ATTN_HEAD_DIM * 2);
                    const float *src_g = src_q + Q35_ATTN_HEAD_DIM;
                    t4x_rmsnorm(s->q_buf + h * Q35_ATTN_HEAD_DIM, src_q, lw->q_norm, Q35_ATTN_HEAD_DIM, Q35_RMS_EPS);
                    memcpy(s->gate_buf + h * Q35_ATTN_HEAD_DIM, src_g, Q35_ATTN_HEAD_DIM * sizeof(float));
                }
                for (int h = 0; h < Q35_ATTN_KV_HEADS; h++) {
                    float *kh = kt + h * Q35_ATTN_HEAD_DIM;
                    t4x_rmsnorm(kh, kh, lw->k_norm, Q35_ATTN_HEAD_DIM, Q35_RMS_EPS);
                }

                t4x_apply_partial_rope(s->q_buf, Q35_ATTN_Q_HEADS,  Q35_ATTN_HEAD_DIM, pos);
                t4x_apply_partial_rope(kt,       Q35_ATTN_KV_HEADS, Q35_ATTN_HEAD_DIM, pos);

                uint16_t *k_dst = k_layer + (size_t)pos * Q35_ATTN_KV_DIM;
                uint16_t *v_dst = v_layer + (size_t)pos * Q35_ATTN_KV_DIM;
                for (int i = 0; i < Q35_ATTN_KV_DIM; i++) {
                    k_dst[i] = t4x_fp32_to_fp16(kt[i]);
                    v_dst[i] = t4x_fp32_to_fp16(vt[i]);
                }

                t4x_attn_ctx_t actx = {
                    .q = s->q_buf, .gate = s->gate_buf,
                    .k_cache = k_layer, .v_cache = v_layer,
                    .scores = s->attn_sc, .out = outt,
                    .seq_len = pos + 1, .max_seq = s->max_seq
                };
                t4x_pool_run(pool, t4x_attn_task, &actx);
                t4x_quantize_q8_0(outt, s->xq_2048 + (size_t)t * nb2048, Q35_ATTN_Q_DIM);
            }

            t4x_pack_q8_batch(s->xq_2048, s->xq_pack, B, nb2048);
            t4x_gemm_q4(pool, lw->o_proj, s->xq_pack, s->xb, Q35_HIDDEN_SIZE, Q35_ATTN_Q_DIM, B);
        }

        for (int i = 0; i < B * Q35_HIDDEN_SIZE; i++) s->x[i] += s->xb[i];

        /* Batched SwiGLU MLP */
        for (int t = 0; t < B; t++) {
            float *xt  = s->x  + (size_t)t * Q35_HIDDEN_SIZE;
            float *xbt = s->xb + (size_t)t * Q35_HIDDEN_SIZE;
            t4x_rmsnorm(xbt, xt, lw->post_norm, Q35_HIDDEN_SIZE, Q35_RMS_EPS);
            t4x_quantize_q8_0(xbt, s->xq_2048 + (size_t)t * nb2048, Q35_HIDDEN_SIZE);
        }
        t4x_pack_q8_batch(s->xq_2048, s->xq_pack, B, nb2048);
        t4x_mlp_gate_up_gemm(pool, lw->gate_proj, lw->up_proj, s->xq_pack, s->mlp_buf,
                             Q35_INTERMEDIATE_SIZE, Q35_HIDDEN_SIZE, B);
        for (int t = 0; t < B; t++) {
            t4x_quantize_q8_0(s->mlp_buf + (size_t)t * Q35_INTERMEDIATE_SIZE,
                              s->xq_6144 + (size_t)t * nb6144, Q35_INTERMEDIATE_SIZE);
        }
        t4x_pack_q8_batch(s->xq_6144, s->xq_pack, B, nb6144);
        t4x_gemm_q4(pool, lw->down_proj, s->xq_pack, s->xb, Q35_HIDDEN_SIZE, Q35_INTERMEDIATE_SIZE, B);

        for (int i = 0; i < B * Q35_HIDDEN_SIZE; i++) s->x[i] += s->xb[i];
    }

    if (!compute_logits) return;

    /* 3. Final RMSNorm + tied lm_head ONLY for the last token in the chunk */
    const float *x_last = s->x + (size_t)(B - 1) * Q35_HIDDEN_SIZE;
    t4x_rmsnorm(s->xb, x_last, m->final_norm, Q35_HIDDEN_SIZE, Q35_RMS_EPS);
    t4x_quantize_q8_0(s->xb, s->xq_2048, Q35_HIDDEN_SIZE);
    t4x_gemv_q4(pool, m->embed_tokens, s->xq_2048, s->logits, m->vocab_size, Q35_HIDDEN_SIZE);
}

/* ==================== Sampling (Greedy / Top-p) ==================== */

static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;

static float t4x_randf(void) {
    g_rng ^= g_rng >> 12;
    g_rng ^= g_rng << 25;
    g_rng ^= g_rng >> 27;
    return (float)((g_rng * 2685821657736338717ULL) >> 40) / (float)(1ULL << 24);
}

static int32_t t4x_sample(const float *logits, int n, float temp, float top_p) {
    if (temp <= 1e-5f) {
        int32_t best = 0;
        float best_v = logits[0];
        for (int i = 1; i < n; i++) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }

    /* Fast top-64 candidate filter before softmax (huge speedup for 248k vocab!) */
    const int K = (n < 64) ? n : 64;
    int32_t idx[64];
    float   val[64];
    for (int i = 0; i < K; i++) { idx[i] = i; val[i] = logits[i]; }
    int min_k = 0;
    for (int i = 1; i < K; i++) if (val[i] < val[min_k]) min_k = i;

    for (int i = K; i < n; i++) {
        if (logits[i] > val[min_k]) {
            val[min_k] = logits[i];
            idx[min_k] = i;
            min_k = 0;
            for (int j = 1; j < K; j++) if (val[j] < val[min_k]) min_k = j;
        }
    }

    /* Sort descending */
    for (int i = 0; i < K - 1; i++) {
        for (int j = i + 1; j < K; j++) {
            if (val[j] > val[i]) {
                float tv = val[i]; val[i] = val[j]; val[j] = tv;
                int32_t ti = idx[i]; idx[i] = idx[j]; idx[j] = ti;
            }
        }
    }

    float max_v = val[0];
    float sum = 0.0f;
    for (int i = 0; i < K; i++) {
        val[i] = expf((val[i] - max_v) / temp);
        sum += val[i];
    }
    for (int i = 0; i < K; i++) val[i] /= sum;

    float cum = 0.0f;
    int cut = K;
    for (int i = 0; i < K; i++) {
        cum += val[i];
        if (cum >= top_p) { cut = i + 1; break; }
    }

    float r = t4x_randf() * cum;
    float acc = 0.0f;
    for (int i = 0; i < cut; i++) {
        acc += val[i];
        if (r <= acc) return idx[i];
    }
    return idx[0];
}

static long get_rss_mb(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (f) {
        char line[256];
        long kb = -1;
        while (fgets(line, sizeof(line), f)) {
            if (strncmp(line, "VmRSS:", 6) == 0) {
                sscanf(line + 6, "%ld", &kb);
                break;
            }
        }
        fclose(f);
        if (kb >= 0) return kb / 1024;
    }
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) return ru.ru_maxrss / 1024;
    return 0;
}

static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s <model.t4x> <tok.bin> [options]\n"
        "Options:\n"
        "  --serve [port]      Start embedded mobile Web UI + OpenAI API server (default port: 8080)\n"
        "  --host <ip>         Bind address for --serve (default: 127.0.0.1)\n"
        "  -p <prompt>         Single prompt (auto-wrapped in Qwen chat template unless --raw)\n"
        "  --raw               Do not wrap prompt in <|im_start|> chat template\n"
        "  --chat              Interactive multi-turn CLI chat mode\n"
        "  -n <steps>          Max tokens to generate (default: 256)\n"
        "  -c <max_seq>        Max context length for 6 full-attn KV layers (default: 4096)\n"
        "  -t <threads>        Worker threads (default: auto-detect 4x Cortex-A78)\n"
        "  --temp <float>      Sampling temperature (default: 0.6, 0 = greedy)\n"
        "  --top-p <float>     Nucleus top-p (default: 0.9)\n"
        "  --ufs-embed         Stream input embeddings from UFS 3.1 via O_DIRECT\n"
        "  --token-ids <a,b>   Run exact comma-separated token IDs (skips tokenizer)\n"
        "  --dump-logits <f>   Dump final FP32 logits to binary file (for parity testing)\n",
        prog);
}

#include "t4x_server.h"

int main(int argc, char **argv) {
    if (argc < 3) { print_usage(argv[0]); return 1; }
    const char *model_path = argv[1];
    const char *tok_path   = argv[2];

    const char *prompt = NULL;
    const char *token_ids_str = NULL;
    const char *dump_logits_path = NULL;
    const char *bind_host = "127.0.0.1";
    int raw_mode = 0, chat_mode = 0, use_ufs_embed = 0, serve_port = 0;
    int max_new = 256, max_seq = 4096, nthreads = 0;
    float temp = 0.6f, top_p = 0.9f;

    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--serve") == 0) {
            if (i + 1 < argc && argv[i + 1][0] != '-') serve_port = atoi(argv[++i]);
            else serve_port = 8080;
        }
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) bind_host = argv[++i];
        else if (strcmp(argv[i], "--raw") == 0) raw_mode = 1;
        else if (strcmp(argv[i], "--chat") == 0) chat_mode = 1;
        else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) max_new = atoi(argv[++i]);
        else if (strcmp(argv[i], "-c") == 0 && i + 1 < argc) max_seq = atoi(argv[++i]);
        else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) nthreads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) top_p = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--ufs-embed") == 0) use_ufs_embed = 1;
        else if (strcmp(argv[i], "--token-ids") == 0 && i + 1 < argc) token_ids_str = argv[++i];
        else if (strcmp(argv[i], "--dump-logits") == 0 && i + 1 < argc) dump_logits_path = argv[++i];
    }

    t4x_pool_t pool;
    t4x_pool_init(&pool, nthreads);

    t4x_model_t model;
    if (t4x_model_load(&model, model_path, use_ufs_embed) != 0) return 1;

    t4x_tokenizer_t tok;
    int has_tok = 0;
    if (!token_ids_str) {
        if (t4x_tok_load(&tok, tok_path) != 0) return 1;
        has_tok = 1;
    }

    t4x_state_t state;
    t4x_state_init(&state, &model, max_seq);

    fprintf(stderr,
        "[t4x-qwen35] Loaded %s (%d layers, vocab=%d, %.1f MB file)\n"
        "[t4x-qwen35] Threads: %d (big-core pinned) | Kernel: %s | Embed: %s\n",
        model_path, model.num_layers, model.vocab_size,
        (double)model.file_size / (1024.0 * 1024.0),
        pool.nthreads,
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        "ARMv8.2 SDOT",
#else
        "Portable C",
#endif
        model.use_ufs_embed ? (model.ufs_embed.is_direct ? "UFS O_DIRECT" : "UFS pread") : "mmap");

    /* Mode 0: Embedded Mobile Web UI + OpenAI HTTP/SSE Server */
    if (serve_port > 0) {
        int rc = t4x_run_server(&model, &state, &pool, &tok, bind_host, serve_port);
        t4x_state_free(&state);
        if (has_tok) t4x_tok_free(&tok);
        t4x_model_free(&model);
        t4x_pool_destroy(&pool);
        return rc;
    }

    /* Mode 1: Direct token IDs (used by automated parity test & scripting) */
    if (token_ids_str) {
        int32_t ids[1024];
        int n_ids = 0;
        char *copy = strdup(token_ids_str);
        for (char *p = strtok(copy, ","); p && n_ids < 1024; p = strtok(NULL, ",")) {
            ids[n_ids++] = atoi(p);
        }
        free(copy);

        double t0 = t4x_now_sec();
        int done = 0;
        while (done < n_ids) {
            int chunk = n_ids - done;
            if (chunk > T4X_PREFILL_CHUNK) chunk = T4X_PREFILL_CHUNK;
            int is_last = (done + chunk == n_ids);
            t4x_forward_batch(&model, &state, &pool, ids + done, chunk, done, is_last);
            done += chunk;
        }
        double dt = t4x_now_sec() - t0;
        fprintf(stderr, "[t4x-qwen35] Ran %d tokens in %.3f s (%.1f tok/s) | Peak RSS: %ld MB\n",
                n_ids, dt, (double)n_ids / dt, get_rss_mb());

        if (dump_logits_path) {
            FILE *lf = fopen(dump_logits_path, "wb");
            if (lf) {
                fwrite(state.logits, sizeof(float), (size_t)model.vocab_size, lf);
                fclose(lf);
            }
        }
        int32_t next_id = t4x_sample(state.logits, model.vocab_size, temp, top_p);
        printf("next_token=%d logit=%.6f\n", next_id, state.logits[next_id]);
        goto cleanup;
    }

    /* Mode 2: Interactive chat or single prompt */
    int32_t *prompt_ids = (int32_t *)malloc((size_t)max_seq * sizeof(int32_t));
    char line_buf[4096];
    char fmt_buf[8192];
    int pos = 0;
    int turn = 0;

    do {
        const char *user_text = prompt;
        if (chat_mode) {
            printf("\nYou> ");
            fflush(stdout);
            if (!fgets(line_buf, sizeof(line_buf), stdin)) break;
            size_t l = strlen(line_buf);
            while (l > 0 && (line_buf[l-1] == '\n' || line_buf[l-1] == '\r')) line_buf[--l] = '\0';
            if (l == 0) continue;
            if (strcmp(line_buf, "/quit") == 0 || strcmp(line_buf, "/exit") == 0) break;
            if (strcmp(line_buf, "/reset") == 0) {
                t4x_state_reset(&state);
                pos = 0; turn = 0;
                printf("[context reset]\n");
                continue;
            }
            user_text = line_buf;
        } else if (!user_text) {
            user_text = "Hello! Explain in two sentences why linear attention helps mobile phones.";
        }

        if (raw_mode) {
            snprintf(fmt_buf, sizeof(fmt_buf), "%s", user_text);
        } else if (turn == 0) {
            snprintf(fmt_buf, sizeof(fmt_buf),
                     "<|im_start|>system\nYou are a helpful, concise assistant.<|im_end|>\n"
                     "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n",
                     user_text);
        } else {
            snprintf(fmt_buf, sizeof(fmt_buf),
                     "\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n",
                     user_text);
        }

        int n_in = t4x_tok_encode(&tok, fmt_buf, prompt_ids, max_seq - pos - 1);
        if (n_in <= 0) break;

        /* Prefill ("reading") using batched SDOT GEMM chunks */
        double t_pre0 = t4x_now_sec();
        int pre_done = 0;
        int pre_limit = n_in;
        if (pos + pre_limit >= max_seq) pre_limit = max_seq - 1 - pos;
        while (pre_done < pre_limit) {
            int chunk = pre_limit - pre_done;
            if (chunk > T4X_PREFILL_CHUNK) chunk = T4X_PREFILL_CHUNK;
            int is_last = (pre_done + chunk == pre_limit);
            t4x_forward_batch(&model, &state, &pool, prompt_ids + pre_done, chunk, pos, is_last);
            pos += chunk;
            pre_done += chunk;
        }
        double t_pre = t4x_now_sec() - t_pre0;

        /* Decode ("writing") */
        if (chat_mode) printf("Qwen3.5> ");
        fflush(stdout);

        double t_dec0 = t4x_now_sec();
        int n_gen = 0;
        int32_t tok_id = t4x_sample(state.logits, model.vocab_size, temp, top_p);

        while (n_gen < max_new && pos < max_seq - 1) {
            if (tok_id == Q35_EOS_TOKEN || tok_id == Q35_IM_END_TOKEN) break;
            size_t plen = 0;
            const char *piece = t4x_tok_decode_piece(&tok, tok_id, &plen);
            if (plen > 0) { fwrite(piece, 1, plen, stdout); fflush(stdout); }
            n_gen++;

            if (n_gen >= max_new) break;
            t4x_forward_token(&model, &state, &pool, tok_id, pos++, 1);
            tok_id = t4x_sample(state.logits, model.vocab_size, temp, top_p);
        }
        double t_dec = t4x_now_sec() - t_dec0;

        printf("\n");
        fflush(stdout);
        fprintf(stderr,
            "[stats] prefill: %d tok @ %.1f tok/s | decode: %d tok @ %.1f tok/s | Peak RSS: %ld MB\n",
            n_in, t_pre > 0 ? (double)n_in / t_pre : 0.0,
            n_gen, t_dec > 0 ? (double)n_gen / t_dec : 0.0,
            get_rss_mb());

        if (dump_logits_path) {
            FILE *lf = fopen(dump_logits_path, "wb");
            if (lf) {
                fwrite(state.logits, sizeof(float), (size_t)model.vocab_size, lf);
                fclose(lf);
            }
        }
        turn++;
    } while (chat_mode);

    free(prompt_ids);

cleanup:
    t4x_state_free(&state);
    if (has_tok) t4x_tok_free(&tok);
    t4x_model_free(&model);
    t4x_pool_destroy(&pool);
    return 0;
}
