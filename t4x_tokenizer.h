/*
 * t4x_tokenizer.h - Zero-dependency Byte-Level BPE tokenizer for Qwen3.5-2B
 *
 * Loads a compact binary vocabulary file (t4x_tok.bin) exported from
 * HuggingFace tokenizer.json by convert_qwen35.py.
 *
 * Binary format ("T4XT"):
 *   u32 magic = 0x54583454 ("T4XT")
 *   u32 vocab_size
 *   u32 num_merges
 *   u32 num_specials
 *   For each token id in 0..vocab_size-1:
 *     u16 byte_len
 *     u8  bytes[byte_len]   (already decoded from GPT-2 byte-level unicode -> raw UTF-8 bytes!)
 *   For each merge rank in 0..num_merges-1:
 *     u32 left_id, u32 right_id, u32 merged_id
 *   For each special token in 0..num_specials-1:
 *     u32 id, u16 byte_len, u8 bytes[byte_len]
 */

#ifndef T4X_TOKENIZER_H
#define T4X_TOKENIZER_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define T4X_TOK_MAGIC 0x54583454u

typedef struct {
    uint64_t key;   /* ((uint64_t)left << 32) | right */
    uint32_t rank;
    uint32_t merged;
} t4x_merge_entry_t;

typedef struct {
    uint32_t id;
    char    *text;
    size_t   len;
} t4x_special_t;

typedef struct {
    uint32_t vocab_size;
    uint32_t num_merges;
    uint32_t num_specials;

    char    *blob;        /* contiguous decoded token byte strings */
    uint32_t *offsets;    /* [vocab_size] */
    uint16_t *lengths;    /* [vocab_size] */

    int32_t  byte_to_id[256];

    /* Open-addressing hash table for O(1) BPE pair merge lookup */
    t4x_merge_entry_t *merge_tab;
    uint32_t           merge_mask;

    t4x_special_t *specials;
} t4x_tokenizer_t;

static inline uint64_t t4x_hash64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static int t4x_tok_load(t4x_tokenizer_t *t, const char *path) {
    memset(t, 0, sizeof(*t));
    for (int i = 0; i < 256; i++) t->byte_to_id[i] = -1;

    FILE *f = fopen(path, "rb");
    if (!f) { perror("fopen tokenizer"); return -1; }

    uint32_t hdr[4];
    if (fread(hdr, sizeof(uint32_t), 4, f) != 4 || hdr[0] != T4X_TOK_MAGIC) {
        fprintf(stderr, "Invalid tokenizer file: %s\n", path);
        fclose(f);
        return -1;
    }
    t->vocab_size   = hdr[1];
    t->num_merges   = hdr[2];
    t->num_specials = hdr[3];

    t->offsets = (uint32_t *)malloc((size_t)t->vocab_size * sizeof(uint32_t));
    t->lengths = (uint16_t *)malloc((size_t)t->vocab_size * sizeof(uint16_t));

    size_t cap = (size_t)t->vocab_size * 8 + 4096;
    size_t used = 0;
    t->blob = (char *)malloc(cap);

    for (uint32_t i = 0; i < t->vocab_size; i++) {
        uint16_t len = 0;
        if (fread(&len, sizeof(uint16_t), 1, f) != 1) { fclose(f); return -1; }
        if (used + len + 1 > cap) {
            cap = (used + len + 1) * 2;
            t->blob = (char *)realloc(t->blob, cap);
        }
        t->offsets[i] = (uint32_t)used;
        t->lengths[i] = len;
        if (len > 0 && fread(t->blob + used, 1, len, f) != len) { fclose(f); return -1; }
        t->blob[used + len] = '\0';
        if (len == 1) {
            uint8_t b = (uint8_t)t->blob[used];
            if (t->byte_to_id[b] < 0) t->byte_to_id[b] = (int32_t)i;
        }
        used += len + 1;
    }

    uint32_t tab_sz = 1;
    while (tab_sz < t->num_merges * 2 + 16) tab_sz <<= 1;
    t->merge_mask = tab_sz - 1;
    t->merge_tab = (t4x_merge_entry_t *)malloc((size_t)tab_sz * sizeof(t4x_merge_entry_t));
    for (uint32_t i = 0; i < tab_sz; i++) t->merge_tab[i].key = UINT64_MAX;

    for (uint32_t r = 0; r < t->num_merges; r++) {
        uint32_t rec[3];
        if (fread(rec, sizeof(uint32_t), 3, f) != 3) { fclose(f); return -1; }
        uint64_t key = ((uint64_t)rec[0] << 32) | (uint64_t)rec[1];
        uint32_t slot = (uint32_t)(t4x_hash64(key) & t->merge_mask);
        while (t->merge_tab[slot].key != UINT64_MAX) slot = (slot + 1) & t->merge_mask;
        t->merge_tab[slot].key = key;
        t->merge_tab[slot].rank = r;
        t->merge_tab[slot].merged = rec[2];
    }

    if (t->num_specials > 0) {
        t->specials = (t4x_special_t *)calloc(t->num_specials, sizeof(t4x_special_t));
        for (uint32_t i = 0; i < t->num_specials; i++) {
            uint32_t id = 0;
            uint16_t len = 0;
            if (fread(&id, sizeof(uint32_t), 1, f) != 1 ||
                fread(&len, sizeof(uint16_t), 1, f) != 1) { fclose(f); return -1; }
            t->specials[i].id = id;
            t->specials[i].len = len;
            t->specials[i].text = (char *)malloc(len + 1);
            if (len > 0 && fread(t->specials[i].text, 1, len, f) != len) { fclose(f); return -1; }
            t->specials[i].text[len] = '\0';
        }
    }

    fclose(f);
    return 0;
}

static void t4x_tok_free(t4x_tokenizer_t *t) {
    free(t->blob);
    free(t->offsets);
    free(t->lengths);
    free(t->merge_tab);
    if (t->specials) {
        for (uint32_t i = 0; i < t->num_specials; i++) free(t->specials[i].text);
        free(t->specials);
    }
    memset(t, 0, sizeof(*t));
}

static inline int t4x_merge_lookup(const t4x_tokenizer_t *t, uint32_t a, uint32_t b,
                                   uint32_t *out_rank, uint32_t *out_merged) {
    uint64_t key = ((uint64_t)a << 32) | (uint64_t)b;
    uint32_t slot = (uint32_t)(t4x_hash64(key) & t->merge_mask);
    while (t->merge_tab[slot].key != UINT64_MAX) {
        if (t->merge_tab[slot].key == key) {
            *out_rank = t->merge_tab[slot].rank;
            *out_merged = t->merge_tab[slot].merged;
            return 1;
        }
        slot = (slot + 1) & t->merge_mask;
    }
    return 0;
}

static int t4x_bpe_encode_chunk(const t4x_tokenizer_t *t, const uint8_t *bytes, size_t len,
                                int32_t *out, int max_out) {
    if (len == 0) return 0;
    int32_t *ids = (int32_t *)malloc(len * sizeof(int32_t));
    size_t n = 0;
    for (size_t i = 0; i < len; i++) {
        int32_t id = t->byte_to_id[bytes[i]];
        if (id >= 0) ids[n++] = id;
    }
    while (n >= 2) {
        uint32_t best_rank = UINT32_MAX;
        uint32_t best_merged = 0;
        size_t best_pos = (size_t)-1;
        for (size_t i = 0; i + 1 < n; i++) {
            uint32_t r, m;
            if (t4x_merge_lookup(t, (uint32_t)ids[i], (uint32_t)ids[i + 1], &r, &m)) {
                if (r < best_rank) {
                    best_rank = r;
                    best_merged = m;
                    best_pos = i;
                }
            }
        }
        if (best_pos == (size_t)-1) break;
        ids[best_pos] = (int32_t)best_merged;
        memmove(ids + best_pos + 1, ids + best_pos + 2, (n - best_pos - 2) * sizeof(int32_t));
        n--;
    }
    int written = (int)n;
    if (written > max_out) written = max_out;
    memcpy(out, ids, (size_t)written * sizeof(int32_t));
    free(ids);
    return written;
}

/* Encode text, recognizing special tokens verbatim and BPE-merging spans between them */
static int t4x_tok_encode(const t4x_tokenizer_t *t, const char *text,
                          int32_t *out, int max_out) {
    size_t len = strlen(text);
    size_t pos = 0;
    size_t span_start = 0;
    int total = 0;

    while (pos < len && total < max_out) {
        int matched = -1;
        for (uint32_t s = 0; s < t->num_specials; s++) {
            size_t slen = t->specials[s].len;
            if (slen > 0 && pos + slen <= len && memcmp(text + pos, t->specials[s].text, slen) == 0) {
                matched = (int)s;
                break;
            }
        }
        if (matched >= 0) {
            if (pos > span_start) {
                total += t4x_bpe_encode_chunk(t, (const uint8_t *)(text + span_start),
                                              pos - span_start, out + total, max_out - total);
            }
            if (total < max_out) out[total++] = (int32_t)t->specials[matched].id;
            pos += t->specials[matched].len;
            span_start = pos;
        } else {
            pos++;
        }
    }
    if (pos > span_start && total < max_out) {
        total += t4x_bpe_encode_chunk(t, (const uint8_t *)(text + span_start),
                                      pos - span_start, out + total, max_out - total);
    }
    return total;
}

static inline const char *t4x_tok_decode_piece(const t4x_tokenizer_t *t, int32_t id, size_t *out_len) {
    if (id < 0 || (uint32_t)id >= t->vocab_size) {
        *out_len = 0;
        return "";
    }
    *out_len = t->lengths[id];
    return t->blob + t->offsets[id];
}

#endif /* T4X_TOKENIZER_H */
