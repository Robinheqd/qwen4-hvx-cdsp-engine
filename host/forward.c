//=============================================================================
// forward.c - Full-token cDSP dispatch, cold-expert staging & Engram lookup
//=============================================================================

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "AEEStdDef.h"
#include "AEEStdErr.h"
#include "qwen4_dsp.h"
#include "fastrpc_bridge.h"
#include "model_loader.h"
#include "forward.h"

#define Q4_FWD_DONE              0
#define Q4_FWD_NEED_COLD_EXPERTS 1
#define Q4_FWD_NEED_ENGRAM       2
#define Q4_FWD_NEED_SLABS        3
#define Q4_MAX_STAGED_DESCS      128

typedef struct {
    uint32_t tensor_idx;
    uint32_t stage_offset;
    uint32_t nbytes;
    uint32_t kind; // 0 = cold expert tensor, 1 = dequantized FP32 engram row
} q4_staged_entry_t;

// Matches q4_doorbell_t in dsp/qwen4_dsp_imp.c (4 KB uncached rpcmem page)
typedef struct __attribute__((aligned(128))) {
    // Line 0 (offset 0, 128B): written by cDSP, polled by ARM64
    volatile uint32_t dsp_seq;
    volatile int32_t  status;
    volatile int32_t  pause_layer;
    volatile int32_t  n_cold_reqs;
    uint8_t           pad0[112];

    // Line 1 (offset 128, 128B): written by ARM64, polled by cDSP
    volatile uint32_t host_seq;
    volatile int32_t  n_staged;
    volatile uint32_t stage_len;
    volatile uint32_t abort_flag;
    volatile uint64_t stage_dsp_vaddr;
    uint8_t           pad1[104];

    // Lines 2..5 (offset 256, 512B): written by cDSP
    int32_t           cold_reqs[Q4_MAX_STAGED_DESCS];

    // Lines 6..21 (offset 768, 2048B): written by ARM64
    q4_staged_entry_t staged_descs[Q4_MAX_STAGED_DESCS];
} q4_doorbell_t;

static double host_monotonic_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline size_t align_up_sz(size_t n, size_t a) {
    return (n + a - 1U) & ~(a - 1U);
}

static float host_fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000U) << 16;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x03FFU;
    uint32_t bits;
    if (exp == 0U) {
        if (mant == 0U) bits = sign;
        else {
            exp = 127U - 14U;
            while ((mant & 0x0400U) == 0U) { mant <<= 1; exp--; }
            mant &= 0x03FFU;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31U) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + (127U - 15U)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static void host_dequant_q4_0_row(
    const uint8_t *w_blob, int rows, int cols, int row_idx, float *out_f32)
{
    int k_pad      = (int)align_up_sz((size_t)cols, 256U);
    int q_stride   = k_pad >> 1;
    int s_stride   = k_pad >> 5;
    int plane_q_sz = (int)align_up_sz((size_t)rows * (size_t)q_stride, 128U);

    const uint8_t  *q_row = w_blob + (size_t)row_idx * (size_t)q_stride;
    const uint16_t *s_row = (const uint16_t *)(w_blob + plane_q_sz) + (size_t)row_idx * (size_t)s_stride;

    for (int i = 0; i < cols; i += 2) {
        uint8_t b  = q_row[i >> 1];
        float   sc = host_fp16_to_f32(s_row[i >> 5]);
        out_f32[i] = (float)((int)(b & 0x0FU) - 8) * sc;
        if (i + 1 < cols) {
            out_f32[i + 1] = (float)((int)((b >> 4) & 0x0FU) - 8) * sc;
        }
    }
}

static int pread_slab_exact(int fd, void *buf, size_t len, uint64_t offset) {
    uint8_t *dst = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = pread(fd, dst + done, len - done, (off_t)(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -2;
        done += (size_t)n;
    }
    return 0;
}

//-----------------------------------------------------------------------------
// Layer-1 PLE 16-head 3-gram Hash Embedding Lookup (exact qwen4exp.cpp parity)
// Reads only 16 x 144B = 2.3 KB via pread() per token -> 2048 FP32 floats (8 KB)
//-----------------------------------------------------------------------------
static const uint64_t k_ple_multipliers[3] = {
    23703573157769ULL, 20109073645365ULL, 8052911324071ULL
};
static const uint64_t k_ple_head_offsets[16] = {
    0ULL, 10000019ULL, 20000098ULL, 30000201ULL,
    40000322ULL, 50000461ULL, 60000602ULL, 70000771ULL,
    80000960ULL, 90001183ULL, 100001412ULL, 110001659ULL,
    120001912ULL, 130002173ULL, 140002444ULL, 150002747ULL
};
static const uint64_t k_ple_head_vocab[16] = {
    10000019ULL, 10000079ULL, 10000103ULL, 10000121ULL,
    10000139ULL, 10000141ULL, 10000169ULL, 10000189ULL,
    10000223ULL, 10000229ULL, 10000247ULL, 10000253ULL,
    10000261ULL, 10000271ULL, 10000303ULL, 10000339ULL
};
#define Q4_PLE_EOS_TOKEN_ID 248044

static int host_ple_lookup_3gram(
    q4_forward_ctx_t *ctx,
    int token_id,
    float *out_2048)
{
    if (!ctx || ctx->ple_n_shards == 0U) return 0;
    const q4bin_model_t *m = ctx->model;

    // Rolling 3-gram context: ctx_t[0]=tok[t], ctx_t[1]=tok[t-1], ctx_t[2]=tok[t-2]
    // EOS or missing predecessor cuts everything at or before it (exact qwen4exp.cpp lines 1638-1646)
    int64_t ctx_t[3];
    ctx_t[0] = (int64_t)token_id;
    int cut = 0;
    for (int s = 1; s < 3; ++s) {
        int prev_t = cut ? -1 : ctx->ple_prev_toks[2 - s]; // s=1 -> prev[1] (t-1), s=2 -> prev[0] (t-2)
        if (prev_t < 0 || prev_t == Q4_PLE_EOS_TOKEN_ID) cut = 1;
        ctx_t[s] = cut ? (int64_t)Q4_PLE_EOS_TOKEN_ID : (int64_t)prev_t;
    }

    // Update rolling history for next token
    ctx->ple_prev_toks[0] = ctx->ple_prev_toks[1];
    ctx->ple_prev_toks[1] = token_id;

    // Hash 8 bigram heads (n=2) + 8 trigram heads (n=3) -> 16 global rows -> 16 x 128 floats
    uint64_t mixed2 = ((uint64_t)ctx_t[0] * k_ple_multipliers[0])
                    ^ ((uint64_t)ctx_t[1] * k_ple_multipliers[1]);
    uint64_t mixed3 = mixed2
                    ^ ((uint64_t)ctx_t[2] * k_ple_multipliers[2]);

    for (int h = 0; h < 16; ++h) {
        uint64_t mixed = (h < 8) ? mixed2 : mixed3;
        uint64_t global_row = (mixed % k_ple_head_vocab[h]) + k_ple_head_offsets[h];

        // All 128 shards have uniform rows_per_shard = shard_0.shape[0] (1,250,028)
        uint32_t s0_tid = ctx->ple_shard_tids[0];
        uint64_t rows_per_shard = (uint64_t)m->entries[s0_tid].shape[0];
        uint32_t shard_id = (uint32_t)(global_row / rows_per_shard);
        uint64_t local_row = global_row % rows_per_shard;
        if (shard_id >= ctx->ple_n_shards) {
            memset(out_2048 + h * 128, 0, 128 * sizeof(float));
            continue;
        }
        uint32_t tidx = ctx->ple_shard_tids[shard_id];
        const q4bin_tensor_entry_t *e = &m->entries[tidx];
        int rows = (int)e->shape[0];
        int cols = (int)e->shape[1]; // 128
        int k_pad = (int)align_up_sz((size_t)cols, 256U); // 256
        int q_stride = k_pad >> 1; // 128B
        int s_stride = k_pad >> 5; // 8 FP16s = 16B
        uint64_t plane_q_sz = (uint64_t)align_up_sz((size_t)rows * (size_t)q_stride, 128U);

        uint8_t  q_row[128];
        uint16_t s_row[8];
        if (pread_slab_exact(m->fd, q_row, (size_t)q_stride, e->file_offset + local_row * (uint64_t)q_stride) != 0 ||
            pread_slab_exact(m->fd, s_row, (size_t)s_stride * 2U, e->file_offset + plane_q_sz + local_row * (uint64_t)(s_stride * 2)) != 0) {
            memset(out_2048 + h * 128, 0, 128 * sizeof(float));
            continue;
        }
        float *dst = out_2048 + h * 128;
        for (int i = 0; i < 128; i += 2) {
            uint8_t b = q_row[i >> 1];
            float sc = host_fp16_to_f32(s_row[i >> 5]);
            dst[i + 0] = (float)((int)(b & 0x0FU) - 8) * sc;
            dst[i + 1] = (float)((int)((b >> 4) & 0x0FU) - 8) * sc;
        }
    }
    return 1;
}

//-----------------------------------------------------------------------------
// Persistent 4-thread UFS pread pool + async next-layer dense prefetch thread
//-----------------------------------------------------------------------------
#define Q4_IO_WORKERS        8
#define Q4_MAX_LAYERS_CACHE  64
#define Q4_MAX_DENSE_TENSORS 32
#define Q4_LRU_DEFAULT_MB    0ULL // Kernel page cache outperforms anonymous malloc LRU on Android (opt-in via Q4_LRU_CACHE_MB)

typedef struct q4_lru_node {
    uint32_t            tidx;
    uint8_t            *data;
    size_t              nbytes;
    struct q4_lru_node *prev;
    struct q4_lru_node *next;
} q4_lru_node_t;

typedef struct {
    // Parallel batch pread pool
    pthread_t       workers[Q4_IO_WORKERS];
    int             workers_started;
    pthread_mutex_t mu;
    pthread_cond_t  cv_start;
    pthread_cond_t  cv_done;
    uint64_t        gen;
    int             shutdown;
    int             n_jobs;
    int             next_job;
    int             active_workers;
    int             batch_err;
    int             batch_hits;
    int             batch_misses;
    const q4bin_model_t     *batch_model;
    uint8_t                 *batch_dst;
    const q4_staged_entry_t *batch_descs;
    int                      batch_evict;

    // User-space malloc LRU cache for deferred/cold expert tensors (zero DMA-BUF!)
    pthread_mutex_t  lru_mu;
    q4_lru_node_t  **lru_map;       // [n_tensors]
    uint32_t         lru_map_len;
    q4_lru_node_t   *lru_head;      // MRU
    q4_lru_node_t   *lru_tail;      // LRU
    uint64_t         lru_used_bytes;
    uint64_t         lru_cap_bytes;

    // Pre-indexed deferred non-expert (dense) tensors per layer
    uint32_t layer_dense_tids[Q4_MAX_LAYERS_CACHE][Q4_MAX_DENSE_TENSORS];
    int      layer_dense_cnt[Q4_MAX_LAYERS_CACHE];
    int      n_layers;

    // Previous token's routed expert tensor IDs per layer (for POSIX_FADV_WILLNEED readahead)
    uint32_t prev_exp_tids[Q4_MAX_LAYERS_CACHE][24];
    int      prev_exp_cnt[Q4_MAX_LAYERS_CACHE];

    // Async background prefetch thread for next layer's deferred dense tensors
    pthread_t       pf_thread;
    int             pf_started;
    pthread_mutex_t pf_mu;
    pthread_cond_t  pf_cv_req;
    pthread_cond_t  pf_cv_done;
    int             pf_shutdown;
    int             pf_busy;
    int             pf_has_req;
    int             pf_req_layer;
    uint32_t        pf_req_slot;
    int             pf_req_evict;
    const q4bin_model_t *pf_model;
    uint8_t        *pf_dst_buf;
    int             pf_dst_fd;
    size_t          pf_dst_cap;

    // Completed prefetch result
    int               pf_ready_layer;
    uint32_t          pf_ready_slot;
    size_t            pf_ready_sub_off;
    int               pf_ready_ndesc;
    size_t            pf_ready_len;
    q4_staged_entry_t pf_ready_descs[Q4_MAX_STAGED_DESCS];

    // UFS I/O mode controls (env Q4_USE_ODIRECT / Q4_DONTNEED_COLD) + worker IDs for core pinning
    int               use_odirect;
    int               dontneed_cold;
    int               worker_next_id;
    size_t            pf_req_sub_off;

    // Persistent single-invoke FastRPC doorbell thread (pinned to Oryon Prime core 7)
    pthread_t       db_thread;
    int             db_started;
    pthread_mutex_t db_mu;
    pthread_cond_t  db_cv_req;
    pthread_cond_t  db_cv_done;
    int             db_shutdown;
    int             db_busy;
    int             db_has_req;
    remote_handle64 db_h;
    int             db_token_id;
    int             db_pos;
    uint64_t        db_vaddr;
    float          *db_logits;
    int             db_vocab;
    uint64          db_pcyc;
    uint64          db_dus;
    uint64          db_prof[9];
    int             db_err;
} q4_io_pool_t;

static void lru_move_front_locked(q4_io_pool_t *p, q4_lru_node_t *n) {
    if (p->lru_head == n) return;
    if (n->prev) n->prev->next = n->next;
    if (n->next) n->next->prev = n->prev;
    if (p->lru_tail == n) p->lru_tail = n->prev;
    n->prev = NULL;
    n->next = p->lru_head;
    if (p->lru_head) p->lru_head->prev = n;
    p->lru_head = n;
    if (!p->lru_tail) p->lru_tail = n;
}

static int lru_lookup_copy(q4_io_pool_t *p, uint32_t tidx, uint8_t *dst, size_t nb) {
    if (!p || !p->lru_map || p->lru_cap_bytes == 0 || tidx >= p->lru_map_len) return 0;
    pthread_mutex_lock(&p->lru_mu);
    q4_lru_node_t *n = p->lru_map[tidx];
    if (!n || n->nbytes != nb) {
        pthread_mutex_unlock(&p->lru_mu);
        return 0;
    }
    lru_move_front_locked(p, n);
    // Copy while holding lock? Better: node stays pinned only during memcpy (nb ~384KB = ~20us)
    memcpy(dst, n->data, nb);
    pthread_mutex_unlock(&p->lru_mu);
    return 1;
}

static void lru_insert_copy(q4_io_pool_t *p, uint32_t tidx, const uint8_t *src, size_t nb, int evict_mem) {
    if (!p || !p->lru_map || p->lru_cap_bytes == 0 || tidx >= p->lru_map_len) return;
    if (nb == 0 || nb > 16U * 1024U * 1024U || nb > p->lru_cap_bytes) return;

    uint8_t *copy = NULL;
    pthread_mutex_lock(&p->lru_mu);
    if (p->lru_map[tidx] != NULL) {
        lru_move_front_locked(p, p->lru_map[tidx]);
        pthread_mutex_unlock(&p->lru_mu);
        return;
    }
    // Evict LRU tail until under capacity (or if system MemAvailable is low, don't grow beyond current)
    uint64_t eff_cap = evict_mem ? (p->lru_used_bytes > nb ? p->lru_used_bytes : nb) : p->lru_cap_bytes;
    if (eff_cap > p->lru_cap_bytes) eff_cap = p->lru_cap_bytes;
    while (p->lru_used_bytes + nb > eff_cap && p->lru_tail) {
        q4_lru_node_t *vic = p->lru_tail;
        p->lru_tail = vic->prev;
        if (p->lru_tail) p->lru_tail->next = NULL;
        else             p->lru_head = NULL;
        p->lru_map[vic->tidx] = NULL;
        p->lru_used_bytes -= vic->nbytes;
        free(vic->data);
        free(vic);
    }
    if (p->lru_used_bytes + nb <= eff_cap) {
        copy = (uint8_t *)malloc(nb);
        if (copy) {
            q4_lru_node_t *n = (q4_lru_node_t *)calloc(1, sizeof(q4_lru_node_t));
            if (n) {
                memcpy(copy, src, nb);
                n->tidx   = tidx;
                n->data   = copy;
                n->nbytes = nb;
                n->prev   = NULL;
                n->next   = p->lru_head;
                if (p->lru_head) p->lru_head->prev = n;
                p->lru_head = n;
                if (!p->lru_tail) p->lru_tail = n;
                p->lru_map[tidx] = n;
                p->lru_used_bytes += nb;
            } else {
                free(copy);
            }
        }
    }
    pthread_mutex_unlock(&p->lru_mu);
}

static void pin_thread_cpus(uint32_t cpu_mask) {
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c = 0; c < 32; ++c) {
        if (cpu_mask & (1U << c)) CPU_SET(c, &set);
    }
    (void)sched_setaffinity(0, sizeof(set), &set);
}

#define Q4_ODIRECT_BOUNCE_BYTES (4U * 1024U * 1024U)
static __thread uint8_t *tls_odirect_buf = NULL;

static int pread_odirect_unaligned(int fd_direct, void *dst, size_t nbytes, uint64_t offset) {
    if (fd_direct < 0 || nbytes == 0) return -1;
    uint64_t off_a = offset & ~4095ULL;
    size_t   lead  = (size_t)(offset - off_a);
    size_t   len_a = (size_t)(((offset + nbytes + 4095ULL) & ~4095ULL) - off_a);
    if (len_a > Q4_ODIRECT_BOUNCE_BYTES) return -1;
    if (!tls_odirect_buf) {
        if (posix_memalign((void **)&tls_odirect_buf, 4096U, Q4_ODIRECT_BOUNCE_BYTES) != 0) {
            tls_odirect_buf = NULL;
            return -1;
        }
    }
    size_t done = 0;
    while (done < len_a) {
        ssize_t n = pread(fd_direct, tls_odirect_buf + done, len_a - done, (off_t)(off_a + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) break;
        done += (size_t)n;
    }
    if (done < lead + nbytes) return -1;
    memcpy(dst, tls_odirect_buf + lead, nbytes);
    return 0;
}

static int read_one_staged_tensor(
    q4_io_pool_t *p,
    const q4bin_model_t *m,
    uint8_t *dst_base,
    const q4_staged_entry_t *d,
    int evict_cache,
    int *was_hit_out)
{
    uint32_t tidx = d->tensor_idx;
    const q4bin_tensor_entry_t *e = &m->entries[tidx];
    size_t nb = (size_t)d->nbytes;
    uint8_t *dst = dst_base + d->stage_offset;

    if (lru_lookup_copy(p, tidx, dst, nb)) {
        if (was_hit_out) *was_hit_out = 1;
        return 0;
    }
    if (was_hit_out) *was_hit_out = 0;

    if (p && p->use_odirect && m->fd_direct >= 0 &&
        pread_odirect_unaligned(m->fd_direct, dst, nb, e->file_offset) == 0) {
        lru_insert_copy(p, tidx, dst, nb, evict_cache);
        return 0;
    }

    int do_evict = evict_cache || (p && p->dontneed_cold && e->tier != Q4_TIER_PINNED_RPCMEM);
    if (m->tensor_ptrs[tidx]) {
        memcpy(dst, m->tensor_ptrs[tidx], nb);
        if (do_evict) {
            uintptr_t addr  = (uintptr_t)m->tensor_ptrs[tidx];
            uintptr_t pbase = addr & ~(uintptr_t)4095U;
            size_t    plen  = (size_t)((addr - pbase) + nb);
            madvise((void *)pbase, plen, MADV_DONTNEED);
            posix_fadvise(m->fd, (off_t)e->file_offset, (off_t)nb, POSIX_FADV_DONTNEED);
        }
    } else {
        if (pread_slab_exact(m->fd, dst, nb, e->file_offset) != 0) {
            return -1;
        }
        if (do_evict) {
            posix_fadvise(m->fd, (off_t)e->file_offset, (off_t)nb, POSIX_FADV_DONTNEED);
        }
    }
    lru_insert_copy(p, tidx, dst, nb, evict_cache);
    return 0;
}

static void *io_worker_main(void *arg) {
    q4_io_pool_t *p = (q4_io_pool_t *)arg;
    // Spread I/O workers across all 8 cores (including Oryon Prime cores 6 & 7)
    int wid = __sync_fetch_and_add(&p->worker_next_id, 1);
    pin_thread_cpus(1U << (wid & 7));
    uint64_t my_gen = 0;

    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (!p->shutdown && p->gen == my_gen) {
            pthread_cond_wait(&p->cv_start, &p->mu);
        }
        if (p->shutdown) {
            pthread_mutex_unlock(&p->mu);
            break;
        }
        my_gen = p->gen;
        const q4bin_model_t     *m     = p->batch_model;
        uint8_t                 *dst   = p->batch_dst;
        const q4_staged_entry_t *descs = p->batch_descs;
        int                      evict = p->batch_evict;
        int                      njobs = p->n_jobs;

        for (;;) {
            int idx = p->next_job++;
            if (idx >= njobs) break;
            pthread_mutex_unlock(&p->mu);

            int hit = 0;
            int rc = read_one_staged_tensor(p, m, dst, &descs[idx], evict, &hit);

            pthread_mutex_lock(&p->mu);
            if (rc != 0) p->batch_err = rc;
            if (hit) p->batch_hits++;
            else     p->batch_misses++;
        }

        if (--p->active_workers == 0) {
            pthread_cond_signal(&p->cv_done);
        }
        pthread_mutex_unlock(&p->mu);
    }
    return NULL;
}

static int io_pool_read_batch(
    q4_io_pool_t *p,
    const q4bin_model_t *m,
    uint8_t *dst_buf,
    const q4_staged_entry_t *descs,
    int n_descs,
    int evict_cache,
    int *hits_out,
    int *misses_out)
{
    if (n_descs <= 0) return 0;

    // Issue kernel readahead hints only for slices not already in user-space LRU cache
    for (int i = 0; i < n_descs; ++i) {
        uint32_t tidx = descs[i].tensor_idx;
        if (p && p->lru_map && tidx < p->lru_map_len && p->lru_map[tidx] != NULL) continue;
        if (m->tensor_ptrs[tidx]) {
            model_prefetch_tensor(m, tidx);
        } else {
            const q4bin_tensor_entry_t *e = &m->entries[tidx];
            posix_fadvise(m->fd, (off_t)e->file_offset, (off_t)e->nbytes, POSIX_FADV_WILLNEED);
        }
    }

    if (!p || !p->workers_started || n_descs == 1) {
        int h = 0, ms = 0;
        for (int i = 0; i < n_descs; ++i) {
            int hit = 0;
            if (read_one_staged_tensor(p, m, dst_buf, &descs[i], evict_cache, &hit) != 0) return -1;
            if (hit) h++; else ms++;
        }
        if (hits_out)   *hits_out   += h;
        if (misses_out) *misses_out += ms;
        return 0;
    }

    pthread_mutex_lock(&p->mu);
    p->batch_model    = m;
    p->batch_dst      = dst_buf;
    p->batch_descs    = descs;
    p->batch_evict    = evict_cache;
    p->n_jobs         = n_descs;
    p->next_job       = 0;
    p->batch_err      = 0;
    p->batch_hits     = 0;
    p->batch_misses   = 0;
    p->active_workers = Q4_IO_WORKERS;
    p->gen++;
    pthread_cond_broadcast(&p->cv_start);
    while (p->active_workers > 0) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    int err = p->batch_err;
    if (hits_out)   *hits_out   += p->batch_hits;
    if (misses_out) *misses_out += p->batch_misses;
    pthread_mutex_unlock(&p->mu);
    return err;
}

static void *db_rpc_thread_main(void *arg) {
    q4_io_pool_t *p = (q4_io_pool_t *)arg;
    pin_thread_cpus(1U << 7);
    for (;;) {
        pthread_mutex_lock(&p->db_mu);
        while (!p->db_shutdown && !p->db_has_req) {
            pthread_cond_wait(&p->db_cv_req, &p->db_mu);
        }
        if (p->db_shutdown) {
            pthread_mutex_unlock(&p->db_mu);
            break;
        }
        remote_handle64 h       = p->db_h;
        int             tok     = p->db_token_id;
        int             pos     = p->db_pos;
        uint64_t        vaddr   = p->db_vaddr;
        float          *logits  = p->db_logits;
        int             vocab   = p->db_vocab;
        p->db_has_req = 0;
        pthread_mutex_unlock(&p->db_mu);

        uint64 pcyc = 0, dus = 0;
        uint64 prof[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        int err = qwen4_dsp_forward_token_db(
            h, tok, pos, (uint64)vaddr,
            logits, vocab, &pcyc, &dus, prof, 9);

        pthread_mutex_lock(&p->db_mu);
        p->db_pcyc = pcyc;
        p->db_dus  = dus;
        memcpy(p->db_prof, prof, sizeof(prof));
        p->db_err  = err;
        p->db_busy = 0;
        pthread_cond_signal(&p->db_cv_done);
        pthread_mutex_unlock(&p->db_mu);
    }
    return NULL;
}

static void *pf_thread_main(void *arg) {
    q4_io_pool_t *p = (q4_io_pool_t *)arg;
    // Pin async next-layer dense prefetcher to Oryon Prime cores (6 & 7, 4.47 GHz)
    pin_thread_cpus((1U << 6) | (1U << 7));
    for (;;) {
        pthread_mutex_lock(&p->pf_mu);
        while (!p->pf_shutdown && !p->pf_has_req) {
            pthread_cond_wait(&p->pf_cv_req, &p->pf_mu);
        }
        if (p->pf_shutdown) {
            pthread_mutex_unlock(&p->pf_mu);
            break;
        }
        int                  layer   = p->pf_req_layer;
        uint32_t             slot    = p->pf_req_slot;
        size_t               sub_off = p->pf_req_sub_off;
        int                  evict   = p->pf_req_evict;
        const q4bin_model_t *m       = p->pf_model;
        uint8_t             *dst     = p->pf_dst_buf + sub_off;
        int                  fd      = p->pf_dst_fd;
        size_t               cap     = (p->pf_dst_cap > sub_off) ? (p->pf_dst_cap - sub_off) : 0;
        p->pf_has_req = 0;
        pthread_mutex_unlock(&p->pf_mu);

        int nd = 0;
        size_t slen = 0;
        q4_staged_entry_t local_descs[Q4_MAX_STAGED_DESCS];
        int cnt = (layer >= 0 && layer < p->n_layers) ? p->layer_dense_cnt[layer] : 0;
        int ok = 1;
        for (int i = 0; i < cnt && nd < Q4_MAX_STAGED_DESCS; ++i) {
            uint32_t tidx = p->layer_dense_tids[layer][i];
            size_t nb = (size_t)m->entries[tidx].nbytes;
            if (slen + nb > cap) { ok = 0; break; }
            local_descs[nd].tensor_idx   = tidx;
            local_descs[nd].stage_offset = (uint32_t)slen;
            local_descs[nd].nbytes       = (uint32_t)nb;
            local_descs[nd].kind         = 0U;
            nd++;
            slen += align_up_sz(nb, 128U);
        }

        if (ok && nd > 0) {
            // Lock-free direct pread (never contends on p->mu with main-thread Stage 2 expert reads!)
            for (int i = 0; i < nd; ++i) {
                if (read_one_staged_tensor(p, m, dst, &local_descs[i], evict, NULL) != 0) {
                    ok = 0;
                    break;
                }
            }
            if (ok) {
                fastrpc_sync_dmabuf(fd);
            }
        } else {
            ok = 0;
        }

        pthread_mutex_lock(&p->pf_mu);
        if (ok) {
            p->pf_ready_layer   = layer;
            p->pf_ready_slot    = slot;
            p->pf_ready_sub_off = sub_off;
            p->pf_ready_ndesc   = nd;
            p->pf_ready_len     = slen;
            memcpy(p->pf_ready_descs, local_descs, (size_t)nd * sizeof(q4_staged_entry_t));
        } else {
            p->pf_ready_layer   = -1;
            p->pf_ready_sub_off = 0;
            p->pf_ready_ndesc   = 0;
            p->pf_ready_len     = 0;
        }
        p->pf_busy = 0;
        pthread_cond_signal(&p->pf_cv_done);
        pthread_mutex_unlock(&p->pf_mu);
    }
    return NULL;
}

static void pf_wait(q4_io_pool_t *p) {
    if (!p || !p->pf_started) return;
    pthread_mutex_lock(&p->pf_mu);
    while (p->pf_busy) {
        pthread_cond_wait(&p->pf_cv_done, &p->pf_mu);
    }
    pthread_mutex_unlock(&p->pf_mu);
}

static void pf_kick(
    q4_io_pool_t *p,
    const q4bin_model_t *m,
    int layer,
    uint32_t slot,
    size_t sub_off,
    uint8_t *dst_buf,
    int dst_fd,
    size_t cap,
    int evict)
{
    if (!p || !p->pf_started) return;
    if (layer < 0 || layer >= p->n_layers || p->layer_dense_cnt[layer] <= 0) return;
    pthread_mutex_lock(&p->pf_mu);
    if (!p->pf_busy && p->pf_ready_layer != layer) {
        p->pf_busy        = 1;
        p->pf_has_req     = 1;
        p->pf_req_layer   = layer;
        p->pf_req_slot    = slot;
        p->pf_req_sub_off = sub_off;
        p->pf_req_evict   = evict;
        p->pf_model       = m;
        p->pf_dst_buf     = dst_buf;
        p->pf_dst_fd      = dst_fd;
        p->pf_dst_cap     = cap;
        pthread_cond_signal(&p->pf_cv_req);
    }
    pthread_mutex_unlock(&p->pf_mu);
}

static int tensor_in_static_slab(const q4_forward_ctx_t *ctx, uint64_t file_offset) {
    const q4bin_model_t *m = ctx->model;
    for (uint32_t s = 0; s < ctx->n_mapped_slabs; ++s) {
        if (ctx->slab_is_static[s] &&
            file_offset >= m->slabs[s].region_start &&
            file_offset <  m->slabs[s].region_end) {
            return 1;
        }
    }
    return 0;
}

static q4_io_pool_t *io_pool_create(const q4_forward_ctx_t *ctx) {
    q4_io_pool_t *p = (q4_io_pool_t *)calloc(1, sizeof(q4_io_pool_t));
    if (!p) return NULL;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_start, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    pthread_mutex_init(&p->pf_mu, NULL);
    pthread_cond_init(&p->pf_cv_req, NULL);
    pthread_cond_init(&p->pf_cv_done, NULL);
    pthread_mutex_init(&p->lru_mu, NULL);
    pthread_mutex_init(&p->db_mu, NULL);
    pthread_cond_init(&p->db_cv_req, NULL);
    pthread_cond_init(&p->db_cv_done, NULL);
    p->pf_ready_layer = -1;

    const q4bin_model_t *m = ctx->model;
    uint64_t lru_mb = Q4_LRU_DEFAULT_MB;
    const char *env_lru = getenv("Q4_LRU_CACHE_MB");
    if (env_lru && env_lru[0] != '\0') {
        long long v = strtoll(env_lru, NULL, 10);
        if (v >= 0 && v <= 4096) lru_mb = (uint64_t)v;
    }
    if (m->hdr.n_layers <= 4) lru_mb = 0; // skip LRU for tiny synthetic models
    if (lru_mb > 0 && m->hdr.n_tensors > 0) {
        p->lru_map = (q4_lru_node_t **)calloc(m->hdr.n_tensors, sizeof(q4_lru_node_t *));
        if (p->lru_map) {
            p->lru_map_len   = m->hdr.n_tensors;
            p->lru_cap_bytes = lru_mb * 1024ULL * 1024ULL;
        }
    }
    p->n_layers = (int)m->hdr.n_layers;
    if (p->n_layers > Q4_MAX_LAYERS_CACHE) p->n_layers = Q4_MAX_LAYERS_CACHE;

    // Index deferred non-expert (dense) tensors per layer for background prefetch
    int total_indexed = 0;
    for (uint32_t i = 0; i < m->hdr.n_tensors; ++i) {
        const q4bin_tensor_entry_t *e = &m->entries[i];
        if (strncmp(e->name, "model.layers.", 13) != 0) continue;
        if (strstr(e->name, "experts.") != NULL) continue;
        if (strstr(e->name, ".ple.") != NULL) continue;
        if (tensor_in_static_slab(ctx, e->file_offset)) continue;
        int layer = atoi(e->name + 13);
        if (layer >= 0 && layer < p->n_layers) {
            int c = p->layer_dense_cnt[layer];
            if (c < Q4_MAX_DENSE_TENSORS) {
                p->layer_dense_tids[layer][c] = i;
                p->layer_dense_cnt[layer] = c + 1;
                total_indexed++;
            }
        }
    }

    const char *env_odir = getenv("Q4_USE_ODIRECT");
    if (env_odir && atoi(env_odir) > 0 && m->fd_direct >= 0) p->use_odirect = 1;
    const char *env_dn = getenv("Q4_DONTNEED_COLD");
    if (env_dn && atoi(env_dn) > 0) p->dontneed_cold = 1;

    // Pin main RPC/inference thread to Oryon Prime cores (6 & 7, 4.47 GHz)
    pin_thread_cpus((1U << 6) | (1U << 7));

    int ok = 1;
    for (int i = 0; i < Q4_IO_WORKERS; ++i) {
        if (pthread_create(&p->workers[i], NULL, io_worker_main, p) != 0) {
            ok = 0;
            break;
        }
    }
    if (ok) {
        p->workers_started = 1;
        if (pthread_create(&p->pf_thread, NULL, pf_thread_main, p) == 0) {
            p->pf_started = 1;
        }
        if (pthread_create(&p->db_thread, NULL, db_rpc_thread_main, p) == 0) {
            p->db_started = 1;
        }
    }
    printf("[fwd]  UFS I/O Pool Ready: %d parallel pread workers (pinned 0-7, RPC/pf pinned 6-7) | O_DIRECT=%d DONTNEED_COLD=%d | async prefetch (%d dense tensors) | LRU=%.0f MB\n",
           p->workers_started ? Q4_IO_WORKERS : 1,
           p->use_odirect, p->dontneed_cold, total_indexed,
           (double)p->lru_cap_bytes / (1024.0 * 1024.0));
    return p;
}

static void io_pool_destroy(q4_io_pool_t *p) {
    if (!p) return;
    if (p->db_started) {
        pthread_mutex_lock(&p->db_mu);
        p->db_shutdown = 1;
        pthread_cond_signal(&p->db_cv_req);
        pthread_mutex_unlock(&p->db_mu);
        pthread_join(p->db_thread, NULL);
    }
    if (p->pf_started) {
        pthread_mutex_lock(&p->pf_mu);
        p->pf_shutdown = 1;
        pthread_cond_signal(&p->pf_cv_req);
        pthread_mutex_unlock(&p->pf_mu);
        pthread_join(p->pf_thread, NULL);
    }
    if (p->workers_started) {
        pthread_mutex_lock(&p->mu);
        p->shutdown = 1;
        pthread_cond_broadcast(&p->cv_start);
        pthread_mutex_unlock(&p->mu);
        for (int i = 0; i < Q4_IO_WORKERS; ++i) {
            pthread_join(p->workers[i], NULL);
        }
    }
    q4_lru_node_t *cur = p->lru_head;
    while (cur) {
        q4_lru_node_t *nxt = cur->next;
        free(cur->data);
        free(cur);
        cur = nxt;
    }
    free(p->lru_map);
    pthread_mutex_destroy(&p->lru_mu);
    pthread_cond_destroy(&p->pf_cv_done);
    pthread_cond_destroy(&p->pf_cv_req);
    pthread_mutex_destroy(&p->pf_mu);
    pthread_cond_destroy(&p->db_cv_done);
    pthread_cond_destroy(&p->db_cv_req);
    pthread_mutex_destroy(&p->db_mu);
    pthread_cond_destroy(&p->cv_done);
    pthread_cond_destroy(&p->cv_start);
    pthread_mutex_destroy(&p->mu);
    free(p);
}

int forward_init(const q4bin_model_t *model, q4_forward_ctx_t *out) {
    if (!model || !out) return -1;
    memset(out, 0, sizeof(*out));
    out->model = model;
    out->kv_fd = -1;
    out->doorbell_fd = -1;
    for (uint32_t sl = 0; sl < Q4_STAGE_RING_SLOTS; ++sl) {
        out->stage_ring_fd[sl] = -1;
    }

    remote_handle64 h = fastrpc_bridge_handle();
    if (h == (remote_handle64)-1) {
        fprintf(stderr, "[fwd] ERROR: FastRPC handle not initialized\n");
        return -2;
    }

    // Vote Turbo cDSP + HVX power and query accepted DCVS v3 corners & live clock
    qwen4_dsp_set_power_mode(h, 1);
    {
        unsigned int core_c = 0, bus_c = 0, clk_mhz = 0, dcvs_en = 0;
        uint64 max_bw = 0;
        if (qwen4_dsp_get_power_info(h, &core_c, &bus_c, &clk_mhz, &dcvs_en, &max_bw) == AEE_SUCCESS) {
            printf("[fwd]  cDSP Power/DCVS v3: core_corner=%u bus_corner=%u clk=%u MHz dcvs_enabled=%u max_bus_bw=%.2f GB/s\n",
                   core_c, bus_c, clk_mhz, dcvs_en, (double)max_bw / (1024.0 * 1024.0 * 1024.0));
        }
    }

    // 1. Statically map pinned rpcmem slabs (~2.54 GB for 6 slabs); deferred slabs are staged
    //    per-tensor-slice through the 2 x 64 MB (128 MB) rpcmem staging ring (~2.82 GB total DMA-BUF).
    uint32_t ns = model->n_slabs;
    if (ns == 0 || ns > Q4_MAX_MAPPED_SLABS) {
        fprintf(stderr, "[fwd] ERROR: invalid slab count %u\n", ns);
        return -3;
    }

    out->n_mapped_slabs = ns;

    uint64 slab_vaddrs[Q4_MAX_MAPPED_SLABS];
    uint64 slab_starts[Q4_MAX_MAPPED_SLABS];
    uint64 slab_ends[Q4_MAX_MAPPED_SLABS];
    uint64_t static_mapped_bytes = 0;
    uint32_t n_static_mapped = 0, n_deferred = 0;

    for (uint32_t s = 0; s < ns; ++s) {
        out->slab_bytes[s] = model->slabs[s].bytes;
        slab_starts[s]     = (uint64)model->slabs[s].region_start;
        slab_ends[s]       = (uint64)model->slabs[s].region_end;

        if (model->slabs[s].is_pinned_in_ram && model->slabs[s].ptr) {
            fastrpc_sync_dmabuf(model->slabs[s].fd);
            uint64_t dv = 0;
            if (fastrpc_map_slab_static(model->slabs[s].fd, model->slabs[s].ptr,
                                        model->slabs[s].bytes, &dv) != 0) {
                forward_free(out);
                return -4;
            }
            out->slab_dsp_vaddr[s] = dv;
            out->slab_is_static[s] = 1;
            slab_vaddrs[s]         = (uint64)dv;
            static_mapped_bytes   += (uint64_t)model->slabs[s].bytes;
            n_static_mapped++;
            printf("[fwd]  Mapped static slab %u -> cDSP SMMU 0x%" PRIx64 " (%.2f MB)\n",
                   s, dv, (double)model->slabs[s].bytes / (1024.0 * 1024.0));
        } else {
            out->slab_dsp_vaddr[s] = 0;
            out->slab_is_static[s] = 0;
            slab_vaddrs[s]         = 0;
            n_deferred++;
        }
    }

    // 2. Allocate & statically map 4-bit GQA KV cache (+ DeltaNet live/backup/replay tail for 40L models)
    uint32_t hd = model->hdr.head_dim;
    uint32_t kv_ctx = (model->hdr.n_deltanet_layers > 4U && model->hdr.max_ctx_len > 8192U)
                      ? 8192U : model->hdr.max_ctx_len;
    size_t kv_slot_b = (size_t)(hd >> 1) + (size_t)((hd >> 5) * 2);
    size_t kv_bytes  = (size_t)model->hdr.n_gqa_layers * (size_t)kv_ctx
                     * 2U * (size_t)model->hdr.n_kv_heads * kv_slot_b;
    // Reserve space for DeltaNet state spill + speculative checkpoint/replay when 30-layer states exceed 8 MB VTCM
    if (model->hdr.n_deltanet_layers > 4) {
        uint32_t kh = model->hdr.linear_k_heads ? model->hdr.linear_k_heads : model->hdr.n_heads;
        uint32_t vh = model->hdr.linear_v_heads ? model->hdr.linear_v_heads : model->hdr.n_heads;
        uint32_t dk = model->hdr.linear_k_dim   ? model->hdr.linear_k_dim   : (hd >> 1);
        uint32_t dv = model->hdr.linear_v_dim   ? model->hdr.linear_v_dim   : (hd >> 1);
        size_t qkv_ch      = (size_t)(2U * kh * dk + vh * dv);
        size_t dn_conv_b   = align_up_sz((size_t)model->hdr.n_deltanet_layers * qkv_ch * 4U * sizeof(float), 128U);
        size_t dn_rec_b    = align_up_sz((size_t)model->hdr.n_deltanet_layers * (size_t)vh * dk * dv * sizeof(float), 128U);
        size_t dn_rep_qkv  = align_up_sz((size_t)model->hdr.n_deltanet_layers * 4U * qkv_ch * sizeof(float), 128U);
        size_t dn_rep_ab   = align_up_sz((size_t)model->hdr.n_deltanet_layers * 4U * (size_t)vh * sizeof(float), 128U);
        size_t dn_full_sz  = (dn_conv_b + dn_rec_b) * 2U + dn_rep_qkv * 2U + dn_rep_ab * 2U;
        kv_bytes += align_up_sz(dn_full_sz, 4096U);
    }
    if (kv_bytes < 4096U) kv_bytes = 4096U;
    kv_bytes = align_up_sz(kv_bytes, 4096U);

    out->kv_ptr = fastrpc_alloc_aligned128(kv_bytes, &out->kv_fd);
    if (!out->kv_ptr) {
        forward_free(out);
        return -5;
    }
    memset(out->kv_ptr, 0, kv_bytes);
    fastrpc_sync_dmabuf(out->kv_fd);
    if (fastrpc_map_slab_static(out->kv_fd, out->kv_ptr, kv_bytes, &out->kv_dsp_vaddr) != 0) {
        forward_free(out);
        return -6;
    }
    out->kv_bytes = kv_bytes;
    printf("[fwd]  Mapped 4-bit KV cache -> cDSP SMMU 0x%" PRIx64 " (%.2f MB, max_ctx=%u)\n",
           out->kv_dsp_vaddr, (double)kv_bytes / (1024.0 * 1024.0), model->hdr.max_ctx_len);

    // 3. Allocate & statically SMMU-map 2 x 64 MB (128 MB) reusable rpcmem tensor-slice staging ring
    size_t ring_slot_sz = (n_deferred > 0) ? Q4_STAGE_SLOT_BYTES : (16U * 1024U * 1024U);
    for (uint32_t sl = 0; sl < Q4_STAGE_RING_SLOTS; ++sl) {
        out->stage_ring[sl] = (uint8_t *)fastrpc_alloc_aligned128(ring_slot_sz, &out->stage_ring_fd[sl]);
        if (!out->stage_ring[sl]) {
            forward_free(out);
            return -7;
        }
        uint64_t sv = 0;
        if (fastrpc_map_slab_static(out->stage_ring_fd[sl], out->stage_ring[sl], ring_slot_sz, &sv) != 0) {
            forward_free(out);
            return -7;
        }
        out->stage_ring_vaddr[sl] = sv;
        printf("[fwd]  Mapped zero-copy staging ring slot %u -> cDSP SMMU 0x%" PRIx64 " (%.2f MB)\n",
               sl, sv, (double)ring_slot_sz / (1024.0 * 1024.0));
    }
    out->stage_cap      = ring_slot_sz;
    out->stage_ring_idx = 0;

    // 3b. Allocate & map 4 KB uncached rpcmem doorbell page for persistent single-invoke cDSP queue
    out->doorbell_ptr = fastrpc_alloc_uncached(4096U, &out->doorbell_fd);
    if (out->doorbell_ptr) {
        memset(out->doorbell_ptr, 0, 4096U);
        uint64_t dbv = 0;
        if (fastrpc_map_slab_static(out->doorbell_fd, out->doorbell_ptr, 4096U, &dbv) == 0) {
            out->doorbell_dsp_vaddr = dbv;
            printf("[fwd]  Mapped persistent cDSP doorbell -> SMMU 0x%" PRIx64 " (4 KB uncached)\n", dbv);
        } else {
            fastrpc_free(out->doorbell_ptr);
            out->doorbell_ptr = NULL;
            out->doorbell_fd  = -1;
        }
    }
    printf("[fwd]  DMA-BUF plan: %u static slabs (%.2f MB) + KV (%.2f MB) + %ux%.0f MB zero-copy ring -> %.2f MB total (%u deferred slabs)\n",
           n_static_mapped, (double)static_mapped_bytes / (1024.0 * 1024.0),
           (double)kv_bytes / (1024.0 * 1024.0),
           Q4_STAGE_RING_SLOTS, (double)ring_slot_sz / (1024.0 * 1024.0),
           (double)(static_mapped_bytes + kv_bytes + (uint64_t)Q4_STAGE_RING_SLOTS * ring_slot_sz) / (1024.0 * 1024.0),
           n_deferred);

    // 4. Pack header + directory and invoke qwen4_dsp_model_init()
    size_t dir_bytes = (size_t)model->hdr.n_tensors * sizeof(q4bin_tensor_entry_t);
    size_t meta_bytes = sizeof(q4bin_header_t) + dir_bytes;
    uint8_t *meta_buf = (uint8_t *)malloc(meta_bytes);
    if (!meta_buf) {
        forward_free(out);
        return -8;
    }
    memcpy(meta_buf, &model->hdr, sizeof(q4bin_header_t));
    memcpy(meta_buf + sizeof(q4bin_header_t), model->entries, dir_bytes);

    int err = qwen4_dsp_model_init(
        h,
        meta_buf, (int)meta_bytes,
        slab_vaddrs, (int)ns,
        slab_starts, (int)ns,
        slab_ends,   (int)ns,
        (uint64)out->kv_dsp_vaddr,
        (uint64)out->kv_bytes,
        &out->vtcm_acquired_kb,
        &out->worker_threads);
    free(meta_buf);

    if (err != AEE_SUCCESS) {
        fprintf(stderr, "[fwd] ERROR: qwen4_dsp_model_init failed (0x%x)\n", err);
        forward_free(out);
        return -9;
    }

    printf("[fwd]  cDSP Engine Ready: VTCM=%u KB | HVX Worker Threads=%u\n",
           out->vtcm_acquired_kb, out->worker_threads);
    out->io_pool = io_pool_create(out);

    // Index Layer-1 PLE n-gram shards (ple.ngram.shard_0 .. ple.ngram.shard_127)
    out->ple_prev_toks[0] = -1;
    out->ple_prev_toks[1] = -1;
    out->ple_n_shards     = 0;
    for (uint32_t i = 0; i < model->hdr.n_tensors; ++i) {
        const char *nm = model->entries[i].name;
        if (strncmp(nm, "ple.ngram.shard_", 16) == 0) {
            int sid = atoi(nm + 16);
            if (sid >= 0 && sid < 128) {
                out->ple_shard_tids[sid] = i;
                if ((uint32_t)(sid + 1) > out->ple_n_shards) {
                    out->ple_n_shards = (uint32_t)(sid + 1);
                }
            }
        }
    }
    if (out->ple_n_shards > 0U) {
        printf("[fwd]  Layer-1 PLE 3-gram table indexed: %u shards (16 heads x 128D = 2048D, 2.3 KB pread/tok)\n",
               out->ple_n_shards);
    }

    // Optional: auto-load native 1-layer MTP drafter (mtp.q4bin, ~28.8 MB pinned DMA-BUF + ~240 MB UFS experts)
    if (model->hdr.n_layers > 4U) {
        const char *mtp_path = getenv("Q4_MTP_MODEL");
        if (!mtp_path || mtp_path[0] == '\0') mtp_path = "/data/local/tmp/qwen4_engine/mtp.q4bin";
        if (access(mtp_path, R_OK) == 0) {
            if (model_load(mtp_path, 0, &out->mtp_model) == 0 && out->mtp_model.n_slabs >= 1U &&
                out->mtp_model.slabs[0].is_pinned_in_ram && out->mtp_model.slabs[0].ptr) {
                fastrpc_sync_dmabuf(out->mtp_model.slabs[0].fd);
                uint64_t mv = 0;
                size_t   mb = out->mtp_model.slabs[0].bytes;
                if (fastrpc_map_slab_static(out->mtp_model.slabs[0].fd, out->mtp_model.slabs[0].ptr, mb, &mv) == 0) {
                    size_t mdir_b = (size_t)out->mtp_model.hdr.n_tensors * sizeof(q4bin_tensor_entry_t);
                    if (qwen4_dsp_mtp_init(h, (const unsigned char *)out->mtp_model.entries, (int)mdir_b,
                                           (uint64)mv, (unsigned int)mb) == AEE_SUCCESS) {
                        out->has_mtp         = 1;
                        out->mtp_dense_vaddr = mv;
                        out->mtp_dense_bytes = mb;
                        printf("[fwd]  Native 1-Layer MTP Drafter Ready: %s (pinned=%.2f MB -> SMMU 0x%" PRIx64 ", cold=%.2f MB)\n",
                               mtp_path, (double)mb / (1024.0 * 1024.0), mv,
                               (double)out->mtp_model.hdr.mmap_region_bytes / (1024.0 * 1024.0));
                    } else {
                        fastrpc_unmap_slab_static(mv, mb);
                        model_free(&out->mtp_model);
                    }
                } else {
                    model_free(&out->mtp_model);
                }
            }
        }
    }
    return 0;
}

int forward_reset(q4_forward_ctx_t *ctx) {
    if (!ctx) return -1;
    ctx->ple_prev_toks[0] = -1;
    ctx->ple_prev_toks[1] = -1;
    return qwen4_dsp_model_reset_state(fastrpc_bridge_handle());
}

int forward_step(
    q4_forward_ctx_t *ctx,
    int token_id,
    int pos,
    float *logits_out,
    q4_step_stats_t *stats_out)
{
    if (!ctx || !logits_out) return -1;

    remote_handle64 h = fastrpc_bridge_handle();
    const q4bin_model_t *m = ctx->model;
    const int vocab = (int)m->hdr.vocab_size;

    q4_staged_entry_t descs[Q4_MAX_STAGED_DESCS];
    int    n_descs   = 0;
    size_t stage_len = 0;

    int start_layer = 0;
    q4_step_stats_t st;
    memset(&st, 0, sizeof(st));

    double t_start = host_monotonic_us();
    q4_io_pool_t *pool = (q4_io_pool_t *)ctx->io_pool;
    if (pool) {
        pf_wait(pool);
        pool->pf_ready_layer = -1;
    }

    uint32_t cur_slot        = 0;
    uint8_t *cur_stage       = ctx->stage_ring[0];
    uint64_t cur_stage_vaddr = ctx->stage_ring_vaddr[0];

    // Kick non-blocking kernel readahead for layer 0's previous-token experts
    if (pool && pool->prev_exp_cnt[0] > 0) {
        for (int i = 0; i < pool->prev_exp_cnt[0]; ++i) {
            const q4bin_tensor_entry_t *pe = &m->entries[pool->prev_exp_tids[0][i]];
            posix_fadvise(m->fd, (off_t)pe->file_offset, (off_t)pe->nbytes, POSIX_FADV_WILLNEED);
        }
    }

    // Stage Layer-1 PLE 16-head 3-gram embedding (2048 floats = 8 KB) into slot 0 before layer 0 (zero extra RPC!)
    if (ctx->ple_n_shards > 0U) {
        double t_ple0 = host_monotonic_us();
        if (host_ple_lookup_3gram(ctx, token_id, (float *)cur_stage)) {
            st.ufs_pread_us += host_monotonic_us() - t_ple0;
            double t_sy0 = host_monotonic_us();
            fastrpc_sync_dmabuf(ctx->stage_ring_fd[0]);
            st.sync_cache_us += host_monotonic_us() - t_sy0;
            descs[0].tensor_idx   = 0U;
            descs[0].stage_offset = 0U;
            descs[0].nbytes       = 2048U * sizeof(float);
            descs[0].kind         = 2U; // kind=2 -> Layer-1 PLE 2048D embedding
            n_descs   = 1;
            stage_len = 2048U * sizeof(float);
            st.engram_stages++;
        }
    }

    // Persistent single-invoke cDSP doorbell queue (1 FastRPC invoke per token instead of ~60!)
    q4_doorbell_t *db = (q4_doorbell_t *)ctx->doorbell_ptr;
    int use_db = (pool && pool->db_started && db && ctx->doorbell_dsp_vaddr != 0ULL && m->hdr.n_layers > 4U);
    uint32_t db_seen_seq = 0;

    if (use_db) {
        db->dsp_seq         = 0;
        db->status          = 0;
        db->pause_layer     = 0;
        db->n_cold_reqs     = 0;
        db->host_seq        = 0;
        db->abort_flag      = 0;
        db->n_staged        = n_descs;
        db->stage_len       = (uint32_t)stage_len;
        db->stage_dsp_vaddr = cur_stage_vaddr;
        if (n_descs > 0) {
            memcpy(db->staged_descs, descs, (size_t)n_descs * sizeof(q4_staged_entry_t));
        }
        __atomic_thread_fence(__ATOMIC_RELEASE);

        pthread_mutex_lock(&pool->db_mu);
        pool->db_h        = h;
        pool->db_token_id = token_id;
        pool->db_pos      = pos;
        pool->db_vaddr    = ctx->doorbell_dsp_vaddr;
        pool->db_logits   = logits_out;
        pool->db_vocab    = vocab;
        pool->db_busy     = 1;
        pool->db_has_req  = 1;
        pthread_cond_signal(&pool->db_cv_req);
        pthread_mutex_unlock(&pool->db_mu);
    }

    int db_step_err = 0;
    for (;;) {
        int    status      = 0;
        int    pause_layer = 0;
        int    cold_reqs[Q4_MAX_STAGED_DESCS];
        uint64 pcyc        = 0;
        uint64 dus         = 0;
        uint64 prof_us[9]  = {0, 0, 0, 0, 0, 0, 0, 0, 0};

        for (int i = 0; i < Q4_MAX_STAGED_DESCS; ++i) cold_reqs[i] = -1;

        if (use_db) {
            // Tight poll on uncached doorbell (~50 ns wakeup latency vs ~400 us FastRPC ioctl!)
            while (__atomic_load_n(&db->dsp_seq, __ATOMIC_ACQUIRE) == db_seen_seq) {
#if defined(__aarch64__)
                __asm__ volatile("yield" ::: "memory");
#endif
            }
            db_seen_seq = __atomic_load_n(&db->dsp_seq, __ATOMIC_ACQUIRE);
            status      = db->status;
            pause_layer = db->pause_layer;
            int n_cr    = db->n_cold_reqs;
            if (n_cr > Q4_MAX_STAGED_DESCS) n_cr = Q4_MAX_STAGED_DESCS;
            for (int i = 0; i < n_cr; ++i) cold_reqs[i] = db->cold_reqs[i];

            if (status == Q4_FWD_DONE || status < 0) {
                if (pool) pf_wait(pool);
                pthread_mutex_lock(&pool->db_mu);
                while (pool->db_busy) pthread_cond_wait(&pool->db_cv_done, &pool->db_mu);
                db_step_err = pool->db_err;
                pcyc        = pool->db_pcyc;
                dus         = pool->db_dus;
                memcpy(prof_us, pool->db_prof, sizeof(prof_us));
                pthread_mutex_unlock(&pool->db_mu);

                st.rpc_calls = 1;
                st.dsp_pcycles          += (uint64_t)pcyc;
                st.dsp_time_us          += (uint64_t)dus;
                st.dsp_hc_us            += (uint64_t)prof_us[0];
                st.dsp_attn_us          += (uint64_t)prof_us[1];
                st.dsp_moe_shared_us    += (uint64_t)prof_us[2];
                st.dsp_moe_routed_us    += (uint64_t)prof_us[3];
                st.dsp_lm_head_us       += (uint64_t)prof_us[4];
                st.dsp_dn_proj_us       += (uint64_t)prof_us[5];
                st.dsp_dn_state_us      += (uint64_t)prof_us[6];
                st.dsp_gqa_us           += (uint64_t)prof_us[7];
                st.dsp_scalar_fallbacks += (uint32_t)prof_us[8];
                st.dsp_layers_us        += (dus >= prof_us[4]) ? (uint64_t)(dus - prof_us[4]) : 0ULL;
                if (db_step_err != AEE_SUCCESS) {
                    fprintf(stderr, "[fwd] ERROR: qwen4_dsp_forward_token_db failed (0x%x)\n", db_step_err);
                    return db_step_err;
                }
                break;
            }
        } else {
            // Legacy multi-invoke path (used for tiny synthetic models)
            float  logits_dummy = 0.0f;
            int    need_logits  = (m->hdr.n_layers <= 4U || start_layer >= (int)m->hdr.n_layers - 1);
            float *rpc_logits   = need_logits ? logits_out : &logits_dummy;
            int    rpc_vocab    = need_logits ? vocab : 1;

            int err = qwen4_dsp_forward_token(
                h,
                token_id,
                pos,
                start_layer,
                (const unsigned char *)descs, n_descs * (int)sizeof(q4_staged_entry_t),
                (uint64)cur_stage_vaddr,
                (unsigned int)stage_len,
                &status,
                &pause_layer,
                cold_reqs, Q4_MAX_STAGED_DESCS,
                rpc_logits, rpc_vocab,
                &pcyc,
                &dus,
                prof_us, 9);

            st.rpc_calls++;
            st.dsp_pcycles       += (uint64_t)pcyc;
            st.dsp_time_us       += (uint64_t)dus;
            st.dsp_hc_us         += (uint64_t)prof_us[0];
            st.dsp_attn_us       += (uint64_t)prof_us[1];
            st.dsp_moe_shared_us += (uint64_t)prof_us[2];
            st.dsp_moe_routed_us += (uint64_t)prof_us[3];
            st.dsp_lm_head_us    += (uint64_t)prof_us[4];
            st.dsp_dn_proj_us    += (uint64_t)prof_us[5];
            st.dsp_dn_state_us   += (uint64_t)prof_us[6];
            st.dsp_gqa_us        += (uint64_t)prof_us[7];
            st.dsp_scalar_fallbacks += (uint32_t)prof_us[8];
            st.dsp_layers_us     += (dus >= prof_us[4]) ? (uint64_t)(dus - prof_us[4]) : 0ULL;

            if (err != AEE_SUCCESS) {
                if (pool) pf_wait(pool);
                fprintf(stderr, "[fwd] ERROR: qwen4_dsp_forward_token failed (0x%x)\n", err);
                return err;
            }

            if (status == Q4_FWD_DONE) {
                if (pool) pf_wait(pool);
                break;
            }
        }

        if (status == Q4_FWD_NEED_ENGRAM) {
            if (pool) {
                double t_pfw0 = host_monotonic_us();
                pf_wait(pool);
                st.ufs_pread_us += host_monotonic_us() - t_pfw0;
                pool->pf_ready_layer = -1;
            }
            cur_slot        = cur_slot ^ 1U;
            cur_stage       = ctx->stage_ring[cur_slot];
            cur_stage_vaddr = ctx->stage_ring_vaddr[cur_slot];

            uint32_t tidx    = (uint32_t)cold_reqs[0];
            int      row_idx = cold_reqs[1];
            if (tidx >= m->hdr.n_tensors || !m->tensor_ptrs[tidx]) {
                fprintf(stderr, "[fwd] ERROR: invalid Engram tensor idx %u\n", tidx);
                return -2;
            }
            const q4bin_tensor_entry_t *e = &m->entries[tidx];
            double t_io0 = host_monotonic_us();
            model_prefetch_tensor(m, tidx);
            host_dequant_q4_0_row((const uint8_t *)m->tensor_ptrs[tidx],
                                  (int)e->shape[0], (int)e->shape[1],
                                  row_idx, (float *)cur_stage);
            model_release_cold_tensor(m, tidx);
            st.ufs_pread_us += host_monotonic_us() - t_io0;

            double t_sy0 = host_monotonic_us();
            fastrpc_sync_dmabuf(ctx->stage_ring_fd[cur_slot]);
            st.sync_cache_us += host_monotonic_us() - t_sy0;

            size_t row_bytes = align_up_sz((size_t)e->shape[1] * sizeof(float), 128U);
            descs[0].tensor_idx   = tidx;
            descs[0].stage_offset = 0;
            descs[0].nbytes       = (uint32_t)row_bytes;
            descs[0].kind         = 1U;
            n_descs   = 1;
            stage_len = row_bytes;
            start_layer = pause_layer;
            st.engram_stages++;
            if (use_db) {
                db->n_staged        = n_descs;
                db->stage_len       = (uint32_t)stage_len;
                db->stage_dsp_vaddr = cur_stage_vaddr;
                memcpy(db->staged_descs, descs, (size_t)n_descs * sizeof(q4_staged_entry_t));
                __atomic_thread_fence(__ATOMIC_RELEASE);
                __atomic_store_n(&db->host_seq, db_seen_seq, __ATOMIC_RELEASE);
            }
            continue;
        }

        if (status == Q4_FWD_NEED_COLD_EXPERTS) {
            // Classify whether this yield is Stage 2 routed experts vs Stage 0+1 deferred dense tensors
            int has_expert_tensor = 0;
            for (int r = 0; r < Q4_MAX_STAGED_DESCS && cold_reqs[r] >= 0; ++r) {
                uint32_t tidx = (uint32_t)cold_reqs[r];
                if (tidx < m->hdr.n_tensors && strstr(m->entries[tidx].name, "experts.") != NULL) {
                    has_expert_tensor = 1;
                    break;
                }
            }

            if (has_expert_tensor) {
                // Stage 2 routed experts: use a non-overlapping 16 MB sub-window so we NEVER
                // collide with Stage 0+1 dense tensors in cDSP L2 cache AND never block `pf_thread`!
                // Static layers (<19, no pf_thread active): rotate across all 8 x 16 MB windows.
                // Deferred layers (>=19): stay in `cur_slot` at +16 MB or +48 MB (dense uses +0/+32 MB).
                size_t exp_sub_off = 0;
                if (pause_layer < 19 && pool && !pool->pf_busy) {
                    uint32_t widx = (uint32_t)(pause_layer & 7);
                    cur_slot    = widx >> 2;
                    exp_sub_off = (size_t)(widx & 3U) * (16U * 1024U * 1024U);
                } else {
                    exp_sub_off = (size_t)(((pause_layer >> 1) & 1) * 32U + 16U) * (1024U * 1024U);
                }
                if (exp_sub_off + (16U * 1024U * 1024U) > ctx->stage_cap) exp_sub_off = 0;
                cur_stage       = ctx->stage_ring[cur_slot] + exp_sub_off;
                cur_stage_vaddr = ctx->stage_ring_vaddr[cur_slot] + (uint64_t)exp_sub_off;
                size_t win_cap  = ctx->stage_cap - exp_sub_off;

                n_descs   = 0;
                stage_len = 0;
                int exp_rec = 0;
                for (int r = 0; r < Q4_MAX_STAGED_DESCS && cold_reqs[r] >= 0; ++r) {
                    uint32_t tidx = (uint32_t)cold_reqs[r];
                    if (tidx >= m->hdr.n_tensors) {
                        fprintf(stderr, "[fwd] ERROR: invalid staged tensor idx %u\n", tidx);
                        return -3;
                    }
                    const q4bin_tensor_entry_t *e = &m->entries[tidx];
                    size_t nb = (size_t)e->nbytes;
                    if (stage_len + nb > win_cap) {
                        fprintf(stderr, "[fwd] ERROR: tensor-slice stage ring overflow (%zu + %zu > %zu)\n",
                                stage_len, nb, win_cap);
                        return -4;
                    }
                    descs[n_descs].tensor_idx   = tidx;
                    descs[n_descs].stage_offset = (uint32_t)stage_len;
                    descs[n_descs].nbytes       = (uint32_t)nb;
                    descs[n_descs].kind         = 0U;
                    n_descs++;
                    stage_len += align_up_sz(nb, 128U);
                    st.cold_expert_stages++;
                    if (pool && pause_layer >= 0 && pause_layer < Q4_MAX_LAYERS_CACHE && exp_rec < 24) {
                        pool->prev_exp_tids[pause_layer][exp_rec++] = tidx;
                    }
                }
                if (pool && pause_layer >= 0 && pause_layer < Q4_MAX_LAYERS_CACHE) {
                    pool->prev_exp_cnt[pause_layer] = exp_rec;
                }

                // Kick layer `pause_layer + 1` dense prefetch (e.g. L19->L20 transition) if not already in flight
                if (pool && pause_layer + 1 < pool->n_layers && pool->layer_dense_cnt[pause_layer + 1] > 0) {
                    uint32_t alt_slot = cur_slot ^ 1U;
                    size_t next_sub   = (size_t)(((pause_layer + 1) >> 1) & 1) * (32U * 1024U * 1024U);
                    if (next_sub + (16U * 1024U * 1024U) > ctx->stage_cap) next_sub = 0;
                    int evict_pf = (model_read_mem_available_mb() < Q4BIN_MEM_AVAIL_EVICT_MB);
                    pf_kick(pool, m, pause_layer + 1, alt_slot, next_sub,
                            ctx->stage_ring[alt_slot], ctx->stage_ring_fd[alt_slot],
                            ctx->stage_cap, evict_pf);
                }

                int evict_cache = (model_read_mem_available_mb() < Q4BIN_MEM_AVAIL_EVICT_MB);
                double t_io0 = host_monotonic_us();
                if (io_pool_read_batch(pool, m, cur_stage, descs, n_descs, evict_cache,
                                       &st.lru_hits, &st.lru_misses) != 0) {
                    fprintf(stderr, "[fwd] ERROR: parallel pread batch failed at layer %d\n", pause_layer);
                    return -5;
                }
                st.ufs_pread_us += host_monotonic_us() - t_io0;

                double t_sy0 = host_monotonic_us();
                fastrpc_sync_dmabuf(ctx->stage_ring_fd[cur_slot]);
                st.sync_cache_us += host_monotonic_us() - t_sy0;

                // Non-blocking kernel readahead for next static layer's likely experts (L0..L18 -> L1..L19)
                if (pool && !pool->use_odirect && !pool->dontneed_cold &&
                    pause_layer + 1 < pool->n_layers &&
                    pool->layer_dense_cnt[pause_layer + 1] == 0 &&
                    pool->prev_exp_cnt[pause_layer + 1] > 0) {
                    for (int i = 0; i < pool->prev_exp_cnt[pause_layer + 1]; ++i) {
                        const q4bin_tensor_entry_t *pe = &m->entries[pool->prev_exp_tids[pause_layer + 1][i]];
                        posix_fadvise(m->fd, (off_t)pe->file_offset, (off_t)pe->nbytes, POSIX_FADV_WILLNEED);
                    }
                }

                start_layer = pause_layer;
                if (use_db) {
                    db->n_staged        = n_descs;
                    db->stage_len       = (uint32_t)stage_len;
                    db->stage_dsp_vaddr = cur_stage_vaddr;
                    memcpy(db->staged_descs, descs, (size_t)n_descs * sizeof(q4_staged_entry_t));
                    __atomic_thread_fence(__ATOMIC_RELEASE);
                    __atomic_store_n(&db->host_seq, db_seen_seq, __ATOMIC_RELEASE);
                }
                continue;
            }

            // Stage 0+1 deferred dense tensors: NOW wait for `pf_thread` targeting `cur_slot ^ 1`
            if (pool) {
                double t_pfw0 = host_monotonic_us();
                pf_wait(pool);
                st.ufs_pread_us += host_monotonic_us() - t_pfw0;
            }

            uint32_t next_slot = cur_slot ^ 1U;
            int pf_hit = 0;
            if (pool && pool->pf_ready_layer == pause_layer && pool->pf_ready_slot == next_slot &&
                pool->pf_ready_ndesc > 0) {
                int all_hit = 1;
                int n_reqs = 0;
                for (int r = 0; r < Q4_MAX_STAGED_DESCS && cold_reqs[r] >= 0; ++r) {
                    uint32_t want = (uint32_t)cold_reqs[r];
                    int found = 0;
                    for (int k = 0; k < pool->pf_ready_ndesc; ++k) {
                        if (pool->pf_ready_descs[k].tensor_idx == want) {
                            found = 1;
                            break;
                        }
                    }
                    if (!found) { all_hit = 0; break; }
                    n_reqs++;
                }
                if (all_hit && n_reqs > 0) {
                    size_t sub      = pool->pf_ready_sub_off;
                    cur_slot        = next_slot;
                    cur_stage       = ctx->stage_ring[cur_slot] + sub;
                    cur_stage_vaddr = ctx->stage_ring_vaddr[cur_slot] + (uint64_t)sub;
                    n_descs         = pool->pf_ready_ndesc;
                    stage_len       = pool->pf_ready_len;
                    memcpy(descs, pool->pf_ready_descs, (size_t)n_descs * sizeof(q4_staged_entry_t));
                    pool->pf_ready_layer = -1;
                    st.cold_expert_stages += n_reqs;
                    pf_hit = 1;
                }
            }

            if (!pf_hit) {
                size_t sub      = (size_t)((pause_layer >> 1) & 1) * (32U * 1024U * 1024U);
                if (sub + (16U * 1024U * 1024U) > ctx->stage_cap) sub = 0;
                cur_slot        = next_slot;
                cur_stage       = ctx->stage_ring[cur_slot] + sub;
                cur_stage_vaddr = ctx->stage_ring_vaddr[cur_slot] + (uint64_t)sub;
                size_t win_cap  = ctx->stage_cap - sub;
                if (pool) pool->pf_ready_layer = -1;

                n_descs   = 0;
                stage_len = 0;
                for (int r = 0; r < Q4_MAX_STAGED_DESCS && cold_reqs[r] >= 0; ++r) {
                    uint32_t tidx = (uint32_t)cold_reqs[r];
                    if (tidx >= m->hdr.n_tensors) {
                        fprintf(stderr, "[fwd] ERROR: invalid staged tensor idx %u\n", tidx);
                        return -3;
                    }
                    const q4bin_tensor_entry_t *e = &m->entries[tidx];
                    size_t nb = (size_t)e->nbytes;
                    if (stage_len + nb > win_cap) {
                        fprintf(stderr, "[fwd] ERROR: tensor-slice stage ring overflow (%zu + %zu > %zu)\n",
                                stage_len, nb, win_cap);
                        return -4;
                    }
                    descs[n_descs].tensor_idx   = tidx;
                    descs[n_descs].stage_offset = (uint32_t)stage_len;
                    descs[n_descs].nbytes       = (uint32_t)nb;
                    descs[n_descs].kind         = 0U;
                    n_descs++;
                    stage_len += align_up_sz(nb, 128U);
                    st.cold_expert_stages++;
                }

                int evict_cache = (model_read_mem_available_mb() < Q4BIN_MEM_AVAIL_EVICT_MB);
                double t_io0 = host_monotonic_us();
                if (io_pool_read_batch(pool, m, cur_stage, descs, n_descs, evict_cache,
                                       &st.lru_hits, &st.lru_misses) != 0) {
                    fprintf(stderr, "[fwd] ERROR: parallel pread batch failed at layer %d\n", pause_layer);
                    return -5;
                }
                st.ufs_pread_us += host_monotonic_us() - t_io0;

                double t_sy0 = host_monotonic_us();
                fastrpc_sync_dmabuf(ctx->stage_ring_fd[cur_slot]);
                st.sync_cache_us += host_monotonic_us() - t_sy0;
            }

            // IMMEDIATELY kick prefetch for `pause_layer + 1` into `cur_slot ^ 1` so it runs across
            // the ENTIRE Stage 0 + Stage 1 + Stage 2 of `pause_layer` (~6.8 ms overlap)!
            if (pool && pause_layer + 1 < pool->n_layers && pool->layer_dense_cnt[pause_layer + 1] > 0) {
                uint32_t alt_slot = cur_slot ^ 1U;
                size_t next_sub   = (size_t)(((pause_layer + 1) >> 1) & 1) * (32U * 1024U * 1024U);
                if (next_sub + (16U * 1024U * 1024U) > ctx->stage_cap) next_sub = 0;
                int evict_pf = (model_read_mem_available_mb() < Q4BIN_MEM_AVAIL_EVICT_MB);
                pf_kick(pool, m, pause_layer + 1, alt_slot, next_sub,
                        ctx->stage_ring[alt_slot], ctx->stage_ring_fd[alt_slot],
                        ctx->stage_cap, evict_pf);
            }
            // Non-blocking kernel readahead for `pause_layer`'s previous-token experts during Stage 0+1
            if (pool && !pool->use_odirect && !pool->dontneed_cold &&
                pause_layer >= 0 && pause_layer < Q4_MAX_LAYERS_CACHE &&
                pool->prev_exp_cnt[pause_layer] > 0) {
                for (int i = 0; i < pool->prev_exp_cnt[pause_layer]; ++i) {
                    const q4bin_tensor_entry_t *pe = &m->entries[pool->prev_exp_tids[pause_layer][i]];
                    posix_fadvise(m->fd, (off_t)pe->file_offset, (off_t)pe->nbytes, POSIX_FADV_WILLNEED);
                }
            }

            start_layer = pause_layer;
            if (use_db) {
                db->n_staged        = n_descs;
                db->stage_len       = (uint32_t)stage_len;
                db->stage_dsp_vaddr = cur_stage_vaddr;
                memcpy(db->staged_descs, descs, (size_t)n_descs * sizeof(q4_staged_entry_t));
                __atomic_thread_fence(__ATOMIC_RELEASE);
                __atomic_store_n(&db->host_seq, db_seen_seq, __ATOMIC_RELEASE);
            }
            continue;
        }

        fprintf(stderr, "[fwd] ERROR: unexpected cDSP status %d\n", status);
        return -5;
    }

    st.host_wall_us = host_monotonic_us() - t_start;
    double accounted = (double)st.dsp_time_us + st.ufs_pread_us + st.sync_cache_us;
    st.rpc_overhead_us = (st.host_wall_us > accounted) ? (st.host_wall_us - accounted) : 0.0;
    if (stats_out) *stats_out = st;
    return 0;
}

int forward_save_checkpoint(q4_forward_ctx_t *ctx) {
    if (!ctx) return -1;
    ctx->ple_prev_toks_bak[0] = ctx->ple_prev_toks[0];
    ctx->ple_prev_toks_bak[1] = ctx->ple_prev_toks[1];
    ctx->last_batch_m         = 0;
    return qwen4_dsp_save_checkpoint(fastrpc_bridge_handle());
}

int forward_restore_and_replay(q4_forward_ctx_t *ctx, int accepted_count) {
    if (!ctx) return -1;
    if (accepted_count < 0) accepted_count = 0;
    if (accepted_count > 4) accepted_count = 4;

    // Restore host PLE 3-gram rolling history and replay accepted_count tokens
    ctx->ple_prev_toks[0] = ctx->ple_prev_toks_bak[0];
    ctx->ple_prev_toks[1] = ctx->ple_prev_toks_bak[1];
    int n_rep = accepted_count < ctx->last_batch_m ? accepted_count : ctx->last_batch_m;
    for (int m = 0; m < n_rep; ++m) {
        int tid = ctx->last_batch_toks[m];
        if (tid == 248044) {
            ctx->ple_prev_toks[0] = -1;
            ctx->ple_prev_toks[1] = -1;
        } else {
            ctx->ple_prev_toks[0] = ctx->ple_prev_toks[1];
            ctx->ple_prev_toks[1] = tid;
        }
    }
    return qwen4_dsp_restore_and_replay(fastrpc_bridge_handle(), accepted_count);
}

int forward_batch(
    q4_forward_ctx_t *ctx,
    const int *token_ids,
    int M,
    int start_pos,
    int top_k_override,
    float *logits_out,
    q4_step_stats_t *stats_out)
{
    if (!ctx || !token_ids || M < 1 || M > 4 || !logits_out) return -1;

    remote_handle64 h = fastrpc_bridge_handle();
    const q4bin_model_t *m = ctx->model;
    const int vocab = (int)m->hdr.vocab_size;

    q4_staged_entry_t descs[Q4_MAX_STAGED_DESCS];
    int    n_descs   = 0;
    size_t stage_len = 0;

    int start_layer = 0;
    q4_step_stats_t st;
    memset(&st, 0, sizeof(st));

    for (int i = 0; i < M; ++i) ctx->last_batch_toks[i] = token_ids[i];
    ctx->last_batch_m = M;

    double t_start = host_monotonic_us();
    q4_io_pool_t *pool = (q4_io_pool_t *)ctx->io_pool;
    if (pool) {
        pf_wait(pool);
        pool->pf_ready_layer = -1;
    }

    uint32_t cur_slot        = 0;
    uint8_t *cur_stage       = ctx->stage_ring[0];
    uint64_t cur_stage_vaddr = ctx->stage_ring_vaddr[0];

    // Kick non-blocking kernel readahead for layer 0's previous-token experts
    if (pool && pool->prev_exp_cnt[0] > 0) {
        for (int i = 0; i < pool->prev_exp_cnt[0]; ++i) {
            const q4bin_tensor_entry_t *pe = &m->entries[pool->prev_exp_tids[0][i]];
            posix_fadvise(m->fd, (off_t)pe->file_offset, (off_t)pe->nbytes, POSIX_FADV_WILLNEED);
        }
    }

    // Stage M Layer-1 PLE 16-head 3-gram embeddings (M * 8 KB) into slot 0 before layer 0
    int just_staged_experts = 0;
    if (ctx->ple_n_shards > 0U) {
        double t_ple0 = host_monotonic_us();
        int staged_any = 0;
        for (int mi = 0; mi < M; ++mi) {
            float *dst_emb = (float *)(cur_stage + stage_len);
            if (host_ple_lookup_3gram(ctx, token_ids[mi], dst_emb)) {
                descs[n_descs].tensor_idx   = (uint32_t)mi;
                descs[n_descs].stage_offset = (uint32_t)stage_len;
                descs[n_descs].nbytes       = 2048U * sizeof(float);
                descs[n_descs].kind         = 2U;
                n_descs++;
                stage_len += 2048U * sizeof(float);
                st.engram_stages++;
                staged_any = 1;
            }
        }
        st.ufs_pread_us += host_monotonic_us() - t_ple0;
        if (staged_any) {
            double t_sy0 = host_monotonic_us();
            fastrpc_sync_dmabuf(ctx->stage_ring_fd[0]);
            st.sync_cache_us += host_monotonic_us() - t_sy0;
        }
    }

    for (;;) {
        int    status      = 0;
        int    pause_layer = 0;
        int    cold_reqs[Q4_MAX_STAGED_DESCS];
        uint64 pcyc        = 0;
        uint64 dus         = 0;
        uint64 prof_us[5]  = {0, 0, 0, 0, 0};

        for (int i = 0; i < Q4_MAX_STAGED_DESCS; ++i) cold_reqs[i] = -1;

        if (pool && just_staged_experts && start_layer + 1 < pool->n_layers &&
            pool->layer_dense_cnt[start_layer + 1] > 0) {
            uint32_t alt_slot = cur_slot ^ 1U;
            int evict_pf = (model_read_mem_available_mb() < Q4BIN_MEM_AVAIL_EVICT_MB);
            pf_kick(pool, m, start_layer + 1, alt_slot, 0,
                    ctx->stage_ring[alt_slot], ctx->stage_ring_fd[alt_slot],
                    ctx->stage_cap, evict_pf);
        }
        just_staged_experts = 0;

        float  logits_dummy = 0.0f;
        int    need_logits  = (m->hdr.n_layers <= 4U || start_layer >= (int)m->hdr.n_layers - 1);
        float *rpc_logits   = need_logits ? logits_out : &logits_dummy;
        int    rpc_vocab    = need_logits ? (M * vocab) : 1;

        int err = qwen4_dsp_forward_batch(
            h,
            token_ids, M,
            start_pos,
            start_layer,
            top_k_override,
            (const unsigned char *)descs, n_descs * (int)sizeof(q4_staged_entry_t),
            (uint64)cur_stage_vaddr,
            (unsigned int)stage_len,
            &status,
            &pause_layer,
            cold_reqs, Q4_MAX_STAGED_DESCS,
            rpc_logits, rpc_vocab,
            &pcyc,
            &dus,
            prof_us, 5);

        st.rpc_calls++;
        st.dsp_pcycles       += (uint64_t)pcyc;
        st.dsp_time_us       += (uint64_t)dus;
        st.dsp_hc_us         += (uint64_t)prof_us[0];
        st.dsp_attn_us       += (uint64_t)prof_us[1];
        st.dsp_moe_shared_us += (uint64_t)prof_us[2];
        st.dsp_moe_routed_us += (uint64_t)prof_us[3];
        st.dsp_lm_head_us    += (uint64_t)prof_us[4];
        st.dsp_layers_us     += (dus >= prof_us[4]) ? (uint64_t)(dus - prof_us[4]) : 0ULL;

        if (err != AEE_SUCCESS) {
            if (pool) pf_wait(pool);
            fprintf(stderr, "[fwd] ERROR: qwen4_dsp_forward_batch failed (0x%x)\n", err);
            return err;
        }

        if (status == Q4_FWD_DONE) {
            if (pool) pf_wait(pool);
            break;
        }

        if (pool) pf_wait(pool);
        uint32_t next_slot = cur_slot ^ 1U;

        if (status == Q4_FWD_NEED_COLD_EXPERTS) {
            if (pool && pool->pf_ready_layer == pause_layer && pool->pf_ready_slot == next_slot &&
                pool->pf_ready_ndesc > 0) {
                int all_hit = 1;
                int n_reqs = 0;
                for (int r = 0; r < Q4_MAX_STAGED_DESCS && cold_reqs[r] >= 0; ++r) {
                    uint32_t want = (uint32_t)cold_reqs[r];
                    int found = 0;
                    for (int k = 0; k < pool->pf_ready_ndesc; ++k) {
                        if (pool->pf_ready_descs[k].tensor_idx == want) { found = 1; break; }
                    }
                    if (!found) { all_hit = 0; break; }
                    n_reqs++;
                }
                if (all_hit && n_reqs > 0) {
                    cur_slot        = next_slot;
                    cur_stage       = ctx->stage_ring[cur_slot];
                    cur_stage_vaddr = ctx->stage_ring_vaddr[cur_slot];
                    n_descs         = pool->pf_ready_ndesc;
                    stage_len       = pool->pf_ready_len;
                    memcpy(descs, pool->pf_ready_descs, (size_t)n_descs * sizeof(q4_staged_entry_t));
                    pool->pf_ready_layer = -1;
                    start_layer = pause_layer;
                    st.cold_expert_stages += n_reqs;
                    continue;
                }
            }

            cur_slot        = next_slot;
            cur_stage       = ctx->stage_ring[cur_slot];
            cur_stage_vaddr = ctx->stage_ring_vaddr[cur_slot];
            if (pool) pool->pf_ready_layer = -1;

            n_descs   = 0;
            stage_len = 0;
            int has_expert_tensor = 0;
            for (int r = 0; r < Q4_MAX_STAGED_DESCS && cold_reqs[r] >= 0; ++r) {
                uint32_t tidx = (uint32_t)cold_reqs[r];
                if (tidx >= m->hdr.n_tensors) {
                    fprintf(stderr, "[fwd] ERROR: invalid staged tensor idx %u\n", tidx);
                    return -3;
                }
                const q4bin_tensor_entry_t *e = &m->entries[tidx];
                size_t nb = (size_t)e->nbytes;
                if (stage_len + nb > ctx->stage_cap) {
                    fprintf(stderr, "[fwd] ERROR: batch stage ring overflow (%zu + %zu > %zu)\n",
                            stage_len, nb, ctx->stage_cap);
                    return -4;
                }
                if (strstr(e->name, "experts.") != NULL) has_expert_tensor = 1;
                descs[n_descs].tensor_idx   = tidx;
                descs[n_descs].stage_offset = (uint32_t)stage_len;
                descs[n_descs].nbytes       = (uint32_t)nb;
                descs[n_descs].kind         = 0U;
                n_descs++;
                stage_len += align_up_sz(nb, 128U);
                st.cold_expert_stages++;
            }

            int evict_cache = (model_read_mem_available_mb() < Q4BIN_MEM_AVAIL_EVICT_MB);
            double t_io0 = host_monotonic_us();
            if (io_pool_read_batch(pool, m, cur_stage, descs, n_descs, evict_cache,
                                   &st.lru_hits, &st.lru_misses) != 0) {
                fprintf(stderr, "[fwd] ERROR: parallel pread batch failed at layer %d\n", pause_layer);
                return -5;
            }
            st.ufs_pread_us += host_monotonic_us() - t_io0;

            double t_sy0 = host_monotonic_us();
            fastrpc_sync_dmabuf(ctx->stage_ring_fd[cur_slot]);
            st.sync_cache_us += host_monotonic_us() - t_sy0;

            just_staged_experts = has_expert_tensor;
            start_layer = pause_layer;
            continue;
        }

        fprintf(stderr, "[fwd] ERROR: unexpected cDSP batch status %d\n", status);
        return -5;
    }

    st.host_wall_us = host_monotonic_us() - t_start;
    double accounted = (double)st.dsp_time_us + st.ufs_pread_us + st.sync_cache_us;
    st.rpc_overhead_us = (st.host_wall_us > accounted) ? (st.host_wall_us - accounted) : 0.0;
    if (stats_out) *stats_out = st;
    return 0;
}

int forward_has_mtp(const q4_forward_ctx_t *ctx) {
    return (ctx && ctx->has_mtp) ? 1 : 0;
}

int forward_mtp_draft(
    q4_forward_ctx_t *ctx,
    int token_id,
    int pos,
    int step_idx,
    float *logits_out,
    double *ms_out)
{
    if (!ctx || !ctx->has_mtp || !logits_out) return -1;
    double t0 = host_monotonic_us();
    remote_handle64 h = fastrpc_bridge_handle();
    const q4bin_model_t *mm = &ctx->mtp_model;
    q4_io_pool_t *pool = (q4_io_pool_t *)ctx->io_pool;
    const int vocab = (int)ctx->model->hdr.vocab_size;

    q4_staged_entry_t descs[Q4_MAX_STAGED_DESCS];
    int    n_descs = 0;
    size_t stage_len = 0;
    uint64_t stage_vaddr = ctx->stage_ring_vaddr[0];
    uint8_t *stage_buf   = ctx->stage_ring[0];

    for (int iter = 0; iter < 3; ++iter) {
        int status = 0;
        int cold_reqs[Q4_MAX_STAGED_DESCS];
        for (int i = 0; i < Q4_MAX_STAGED_DESCS; ++i) cold_reqs[i] = -1;
        uint64 dus = 0;

        float dummy = 0.0f;
        int need_logits = (iter > 0);
        int err = qwen4_dsp_mtp_draft_step(
            h, token_id, pos, step_idx,
            (const unsigned char *)descs, n_descs * (int)sizeof(q4_staged_entry_t),
            (uint64)stage_vaddr, (unsigned int)stage_len,
            &status, cold_reqs, Q4_MAX_STAGED_DESCS,
            need_logits ? logits_out : &dummy,
            need_logits ? vocab : 1,
            &dus);
        if (err != AEE_SUCCESS) return err;
        if (status == Q4_FWD_DONE) {
            if (!need_logits) {
                // Unlikely (if all experts were static), re-fetch logits not needed since MTP experts are cold
            }
            if (ms_out) *ms_out = (host_monotonic_us() - t0) * 1e-3;
            return 0;
        }
        if (status == Q4_FWD_NEED_COLD_EXPERTS) {
            n_descs   = 0;
            stage_len = 0;
            for (int r = 0; r < Q4_MAX_STAGED_DESCS && cold_reqs[r] >= 0; ++r) {
                uint32_t tidx = (uint32_t)cold_reqs[r];
                if (tidx >= mm->hdr.n_tensors) return -2;
                size_t nb = (size_t)mm->entries[tidx].nbytes;
                if (stage_len + nb > ctx->stage_cap) return -3;
                descs[n_descs].tensor_idx   = tidx;
                descs[n_descs].stage_offset = (uint32_t)stage_len;
                descs[n_descs].nbytes       = (uint32_t)nb;
                descs[n_descs].kind         = 0U;
                n_descs++;
                stage_len += align_up_sz(nb, 128U);
            }
            if (io_pool_read_batch(pool, mm, stage_buf, descs, n_descs, 0, NULL, NULL) != 0) {
                return -4;
            }
            fastrpc_sync_dmabuf(ctx->stage_ring_fd[0]);
            continue;
        }
        return -5;
    }
    return -6;
}

int forward_argmax(const float *logits, int vocab_size) {
    int   best_i = 0;
    float best_v = logits[0];
    for (int i = 1; i < vocab_size; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best_i = i;
        }
    }
    return best_i;
}

void forward_free(q4_forward_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->has_mtp) {
        if (ctx->mtp_dense_vaddr != 0) {
            fastrpc_unmap_slab_static(ctx->mtp_dense_vaddr, ctx->mtp_dense_bytes);
            ctx->mtp_dense_vaddr = 0;
        }
        model_free(&ctx->mtp_model);
        ctx->has_mtp = 0;
    }
    if (ctx->io_pool) {
        io_pool_destroy((q4_io_pool_t *)ctx->io_pool);
        ctx->io_pool = NULL;
    }
    if (ctx->doorbell_dsp_vaddr != 0) {
        fastrpc_unmap_slab_static(ctx->doorbell_dsp_vaddr, 4096U);
        ctx->doorbell_dsp_vaddr = 0;
    }
    if (ctx->doorbell_ptr) {
        fastrpc_free(ctx->doorbell_ptr);
        ctx->doorbell_ptr = NULL;
        ctx->doorbell_fd  = -1;
    }
    if (ctx->kv_dsp_vaddr != 0) {
        fastrpc_unmap_slab_static(ctx->kv_dsp_vaddr, ctx->kv_bytes);
        ctx->kv_dsp_vaddr = 0;
    }
    if (ctx->kv_ptr) {
        fastrpc_free(ctx->kv_ptr);
        ctx->kv_ptr = NULL;
    }
    for (uint32_t sl = 0; sl < Q4_STAGE_RING_SLOTS; ++sl) {
        if (ctx->stage_ring_vaddr[sl] != 0) {
            fastrpc_unmap_slab_static(ctx->stage_ring_vaddr[sl], ctx->stage_cap);
            ctx->stage_ring_vaddr[sl] = 0;
        }
        if (ctx->stage_ring[sl]) {
            fastrpc_free(ctx->stage_ring[sl]);
            ctx->stage_ring[sl] = NULL;
        }
        ctx->stage_ring_fd[sl] = -1;
    }
    for (uint32_t s = 0; s < ctx->n_mapped_slabs; ++s) {
        if (ctx->slab_is_static[s] && ctx->slab_dsp_vaddr[s] != 0) {
            fastrpc_unmap_slab_static(ctx->slab_dsp_vaddr[s], ctx->slab_bytes[s]);
            ctx->slab_dsp_vaddr[s] = 0;
        }
    }
    ctx->n_mapped_slabs = 0;
    if (fastrpc_bridge_handle() != (remote_handle64)-1) {
        qwen4_dsp_set_power_mode(fastrpc_bridge_handle(), 0);
    }
}
