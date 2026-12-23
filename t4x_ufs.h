/*
 * t4x_ufs.h - Zero-RAM UFS 3.1 O_DIRECT Row Streamer
 *
 * Reads single rows (input token embeddings OR an external Engram table)
 * straight from UFS 3.1 flash storage into a tiny 4 KB aligned scratch buffer
 * using O_DIRECT so Linux NEVER caches the table in RAM or pushes Android
 * into "Extended RAM" swap.
 */

#ifndef T4X_UFS_H
#define T4X_UFS_H

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "t4x_format.h"
#include "t4x_kernels.h"

#define T4X_UFS_ALIGN 4096u

typedef struct {
    int      fd;
    int      is_direct;
    uint64_t base_offset; /* must be 4096-byte aligned */
    size_t   row_bytes;   /* e.g. 1152 bytes for Q4_0 [2048] */
    uint8_t *io_buf;      /* 8192-byte 4096-aligned bounce buffer */
    size_t   io_buf_size;
} t4x_ufs_reader_t;

static int t4x_ufs_open(t4x_ufs_reader_t *r, const char *path,
                        uint64_t base_offset, size_t row_bytes) {
    memset(r, 0, sizeof(*r));
    r->fd = -1;
    r->base_offset = base_offset;
    r->row_bytes = row_bytes;

    size_t need = ((row_bytes + T4X_UFS_ALIGN * 2) / T4X_UFS_ALIGN) * T4X_UFS_ALIGN;
    if (posix_memalign((void **)&r->io_buf, T4X_UFS_ALIGN, need) != 0) return -1;
    r->io_buf_size = need;

    int flags = O_RDONLY;
#ifdef O_DIRECT
    flags |= O_DIRECT;
#endif
    r->fd = open(path, flags);
    r->is_direct = 1;
    if (r->fd < 0) {
        /* Filesystems like tmpfs or some Android FUSE paths reject O_DIRECT */
        r->fd = open(path, O_RDONLY);
        r->is_direct = 0;
    }
    if (r->fd < 0) {
        free(r->io_buf);
        r->io_buf = NULL;
        return -1;
    }
    return 0;
}

static void t4x_ufs_close(t4x_ufs_reader_t *r) {
    if (r->fd >= 0) close(r->fd);
    free(r->io_buf);
    memset(r, 0, sizeof(*r));
    r->fd = -1;
}

/* Stream a single Q4_0 row from flash directly into FP32 output without page-cache pollution */
static int t4x_ufs_read_q4_row(t4x_ufs_reader_t *r, uint64_t row_idx, float *out, int cols) {
    uint64_t exact_off = r->base_offset + row_idx * (uint64_t)r->row_bytes;
    uint64_t aligned_off = exact_off & ~(uint64_t)(T4X_UFS_ALIGN - 1);
    size_t   lead = (size_t)(exact_off - aligned_off);
    size_t   read_len = ((lead + r->row_bytes + T4X_UFS_ALIGN - 1) / T4X_UFS_ALIGN) * T4X_UFS_ALIGN;

    ssize_t n = pread(r->fd, r->io_buf, read_len, (off_t)aligned_off);
    if (n < (ssize_t)(lead + r->row_bytes)) return -1;

    t4x_dequant_q4_0_row((const block_q4_0_t *)(r->io_buf + lead), out, cols);
    return 0;
}

#endif /* T4X_UFS_H */
