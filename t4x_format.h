/*
 * t4x_format.h - Single-model binary format & exact compile-time constants
 *                for Qwen/Qwen3.5-2B on Vivo T4x 5G (MediaTek Dimensity 7300).
 *
 * Exact architecture verified against HuggingFace Qwen/Qwen3.5-2B config.json
 * and transformers modeling_qwen3_5.py:
 *   - 24 layers: 18 Gated DeltaNet (linear_attention) + 6 Full GQA (3:1 pattern)
 *   - Full attention at layers: 3, 7, 11, 15, 19, 23 (i % 4 == 3)
 *   - Hidden size: 2048, Intermediate size (SwiGLU): 6144
 *   - Vocab size: 248320 (tied word embeddings)
 *   - Linear attn: 16 K/V heads, head_dim=128, causal conv1d kernel=4, Gated RMSNorm
 *   - Full attn: 8 Q heads, 2 KV heads, head_dim=256, output gate, QK-RMSNorm,
 *                partial RoPE (rotary_dim=64, theta=10,000,000)
 *   - Zero-centered RMSNorm (1.0 + weight) everywhere EXCEPT linear_attn.norm
 */

#ifndef T4X_FORMAT_H
#define T4X_FORMAT_H

#include <stdint.h>
#include <stddef.h>

#define T4X_MAGIC   0x51583454u /* "T4XQ" little-endian */
#define T4X_VERSION 1u

/* Compile-time Qwen3.5-2B dimensions (hard-coded for zero-overhead codegen) */
#define Q35_HIDDEN_SIZE        2048
#define Q35_INTERMEDIATE_SIZE  6144
#define Q35_NUM_LAYERS         24
#define Q35_FULL_ATTN_INTERVAL 4    /* full_attention when (layer % 4) == 3 */
#define Q35_NUM_FULL_LAYERS    6
#define Q35_NUM_LIN_LAYERS     18

/* Full Attention (layers 3, 7, 11, 15, 19, 23) */
#define Q35_ATTN_Q_HEADS       8
#define Q35_ATTN_KV_HEADS      2
#define Q35_ATTN_HEAD_DIM      256
#define Q35_ATTN_Q_DIM         (Q35_ATTN_Q_HEADS * Q35_ATTN_HEAD_DIM)   /* 2048 */
#define Q35_ATTN_QG_DIM        (Q35_ATTN_Q_DIM * 2)                      /* 4096 (interleaved per head!) */
#define Q35_ATTN_KV_DIM        (Q35_ATTN_KV_HEADS * Q35_ATTN_HEAD_DIM)  /* 512 */
#define Q35_ROPE_DIM           64   /* head_dim * partial_rotary_factor (256 * 0.25) */
#define Q35_ROPE_THETA         10000000.0f

/* Gated DeltaNet Linear Attention (all other 18 layers) */
#define Q35_LIN_K_HEADS        16
#define Q35_LIN_V_HEADS        16
#define Q35_LIN_K_DIM          128
#define Q35_LIN_V_DIM          128
#define Q35_LIN_KEY_DIM        (Q35_LIN_K_HEADS * Q35_LIN_K_DIM)        /* 2048 */
#define Q35_LIN_VAL_DIM        (Q35_LIN_V_HEADS * Q35_LIN_V_DIM)        /* 2048 */
#define Q35_LIN_QKV_DIM        (Q35_LIN_KEY_DIM * 2 + Q35_LIN_VAL_DIM)  /* 6144 */
#define Q35_LIN_CONV_K         4

/* Vocab & special tokens */
#define Q35_VOCAB_SIZE         248320
#define Q35_EOS_TOKEN          248044
#define Q35_IM_START_TOKEN     248045
#define Q35_IM_END_TOKEN       248046
#define Q35_RMS_EPS            1e-6f

/* Q4_0 quantization block: 32 weights -> 2B fp16 scale + 16B nibbles = 18B
 * Low nibbles  (qs[0..15] & 0x0F) - 8  -> elements  0..15
 * High nibbles (qs[0..15] >> 4)   - 8  -> elements 16..31
 * Matches ARMv8.2 SDOT (vdotq_s32) with zero shuffle overhead!
 */
#define Q4_BLOCK_SIZE 32

typedef struct __attribute__((packed)) {
    uint16_t d;      /* IEEE 754 fp16 scale */
    uint8_t  qs[16]; /* 32x 4-bit signed values shifted by +8 */
} block_q4_0_t;

typedef struct {
    float  d;
    int8_t qs[32];
} block_q8_0_t;

static inline size_t q4_row_bytes(int cols) {
    return (size_t)(cols / Q4_BLOCK_SIZE) * sizeof(block_q4_0_t);
}

static inline size_t q4_mat_bytes(int rows, int cols) {
    return (size_t)rows * q4_row_bytes(cols);
}

/* File header: 4096 bytes so payload starts on a UFS 3.1 O_DIRECT page boundary! */
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_layers;
    uint32_t vocab_size;
    uint32_t max_seq_len_hint;
    uint32_t flags;             /* bit 0: has_engram_table */
    uint64_t embed_offset;      /* 4096-aligned offset of tied embed_tokens [vocab_size x hidden_size] Q4_0 */
    uint64_t embed_bytes;
    uint64_t final_norm_offset; /* FP32 [hidden_size] (already +1.0 folded!) */
    uint64_t layers_offset[Q35_NUM_LAYERS]; /* 64-byte aligned start of each layer */
    /* Optional UFS-streamed Engram / external knowledge table (4096-byte aligned) */
    uint64_t engram_offset;
    uint64_t engram_entries;    /* number of 4096-byte aligned rows (0 if unused) */
    uint32_t engram_dim;
    uint32_t reserved0;
    uint8_t  _pad[4096 - 8*4 - 3*8 - Q35_NUM_LAYERS*8 - 2*8 - 2*4];
} t4x_header_t;

_Static_assert(sizeof(t4x_header_t) == 4096, "t4x_header_t must be exactly 4096 bytes");
_Static_assert(sizeof(block_q4_0_t) == 18, "block_q4_0_t must be exactly 18 bytes");

static inline int is_full_attn_layer(int layer_idx) {
    return ((layer_idx + 1) % Q35_FULL_ATTN_INTERVAL) == 0;
}

#endif /* T4X_FORMAT_H */
