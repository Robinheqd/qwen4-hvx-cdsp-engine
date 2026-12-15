//=============================================================================
// forward.h - Token decode orchestration, static SMMU mapping & cold staging
//=============================================================================

#ifndef QWEN4_FORWARD_H
#define QWEN4_FORWARD_H

#include <stddef.h>
#include <stdint.h>
#include "model_loader.h"

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_MAX_MAPPED_SLABS         16U
#define Q4_STAGE_RING_SLOTS         2U
#define Q4_STAGE_SLOT_BYTES         (64U * 1024U * 1024U)

typedef struct {
    const q4bin_model_t *model;

    uint32_t n_mapped_slabs;
    uint64_t slab_dsp_vaddr[Q4_MAX_MAPPED_SLABS];
    size_t   slab_bytes[Q4_MAX_MAPPED_SLABS];
    uint8_t  slab_is_static[Q4_MAX_MAPPED_SLABS];

    // Dedicated 4-bit GQA KV cache rpcmem slab
    void    *kv_ptr;
    int      kv_fd;
    size_t   kv_bytes;
    uint64_t kv_dsp_vaddr;

    // 2 x 64 MB (128 MB) reusable rpcmem tensor-slice staging ring (statically mapped onto cDSP SMMU)
    uint8_t *stage_ring[Q4_STAGE_RING_SLOTS];
    int      stage_ring_fd[Q4_STAGE_RING_SLOTS];
    uint64_t stage_ring_vaddr[Q4_STAGE_RING_SLOTS];
    size_t   stage_cap;
    uint32_t stage_ring_idx;

    // 4 KB uncached rpcmem doorbell page for persistent single-invoke cDSP queue
    void    *doorbell_ptr;
    int      doorbell_fd;
    uint64_t doorbell_dsp_vaddr;

    // Optional native 1-layer MTP speculative drafter (mtp.q4bin)
    q4bin_model_t mtp_model;
    int           has_mtp;
    uint64_t      mtp_dense_vaddr;
    size_t        mtp_dense_bytes;

    unsigned int vtcm_acquired_kb;
    unsigned int worker_threads;
    void        *io_pool;

    // Layer-1 PLE 3-gram lookup state (128 shards, zero extra DMA-BUF)
    uint32_t     ple_n_shards;
    uint32_t     ple_shard_tids[128];
    int          ple_prev_toks[2];     // [t-2, t-1], -1 = missing/EOS
    int          ple_prev_toks_bak[2]; // checkpoint backup for speculative rollback
    int          last_batch_toks[4];   // tokens passed to last forward_batch
    int          last_batch_m;
} q4_forward_ctx_t;

typedef struct {
    uint64_t dsp_pcycles;
    uint64_t dsp_time_us;
    uint64_t dsp_layers_us;
    uint64_t dsp_lm_head_us;
    uint64_t dsp_hc_us;
    uint64_t dsp_attn_us;
    uint64_t dsp_dn_proj_us;
    uint64_t dsp_dn_state_us;
    uint64_t dsp_gqa_us;
    uint64_t dsp_moe_shared_us;
    uint64_t dsp_moe_routed_us;
    uint32_t dsp_scalar_fallbacks;
    double   ufs_pread_us;
    double   sync_cache_us;
    double   host_wall_us;
    double   rpc_overhead_us;
    int      rpc_calls;
    int      cold_expert_stages;
    int      engram_stages;
    int      lru_hits;
    int      lru_misses;
} q4_step_stats_t;

int  forward_init(const q4bin_model_t *model, q4_forward_ctx_t *out);
int  forward_reset(q4_forward_ctx_t *ctx);
int  forward_step(q4_forward_ctx_t *ctx, int token_id, int pos,
                  float *logits_out, q4_step_stats_t *stats_out);
int  forward_save_checkpoint(q4_forward_ctx_t *ctx);
int  forward_restore_and_replay(q4_forward_ctx_t *ctx, int accepted_count);
int  forward_batch(q4_forward_ctx_t *ctx, const int *token_ids, int M,
                   int start_pos, int top_k_override,
                   float *logits_out, q4_step_stats_t *stats_out);
int  forward_has_mtp(const q4_forward_ctx_t *ctx);
int  forward_mtp_draft(q4_forward_ctx_t *ctx, int token_id, int pos, int step_idx,
                       float *logits_out, double *ms_out);
int  forward_argmax(const float *logits, int vocab_size);
void forward_free(q4_forward_ctx_t *ctx);

#ifdef __cplusplus
}
#endif

#endif // QWEN4_FORWARD_H
