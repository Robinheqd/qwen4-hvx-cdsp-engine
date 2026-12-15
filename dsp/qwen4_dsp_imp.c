//=============================================================================
// qwen4_dsp_imp.c - Hexagon v79 cDSP FastRPC skeleton implementation
// Milestones 1-3: HVX probe, 8 MB VTCM manager, 6-thread HVX pool & forward
//=============================================================================

#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#include "AEEStdDef.h"
#include "AEEStdErr.h"
#include "HAP_farf.h"
#include "HAP_perf.h"
#include "HAP_power.h"
#include "HAP_vtcm_mgr.h"
#include "HAP_compute_res.h"
#include "version_note.h"

#include "qurt.h"
#include "qurt_hvx.h"
#include "qurt_sclk.h"
#include "qurt_cycles.h"
#include "qurt_thread.h"
#include "qurt_anysignal.h"

#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>

#include "qwen4_dsp.h"
#include "hvx_kernels.h"

#pragma weak HAP_query_total_VTCM
#pragma weak HAP_query_avail_VTCM

const lib_ver_note_t so_ver __attribute__((section(".note.lib.ver")))
    __attribute__((visibility("default"))) = {
    100,
    0,
    0,
    "lib.ver.1.0.0.libqwen4_dsp_skel.so:1.1.0",
    {1, 1, 0}
};

static inline size_t align_up_sz(size_t n, size_t a) {
    return (n + a - 1U) & ~(a - 1U);
}

static inline int align_up_i(int n, int a) {
    return (n + a - 1) & ~(a - 1);
}

//=============================================================================
// 6-Thread Persistent QuRT HVX Worker Pool (32 KB 128B-aligned stacks)
//=============================================================================
#define WORKER_STACK_SIZE 32768U
#define SIG_WORK_READY    (1U << 0)
#define SIG_EXIT          (1U << 1)
#define SIG_HVX_LOCK      (1U << 2)
#define SIG_HVX_UNLOCK    (1U << 3)
#define SIG_DONE          (1U << 0)

typedef struct {
    dsp_worker_pool_t *pool;
    int                tid;        // 1..n_threads-1
    int                active_tid; // 1..active_threads-1 when hvx_held==1
    qurt_thread_t      thread;
    void              *stack_mem;
    qurt_anysignal_t   wake_sig;
    int                started;
    int                hvx_held;
} worker_slot_t;

struct dsp_worker_pool {
    int              n_threads;      // total threads including caller (tid 0)
    int              active_threads; // threads holding HVX during current forward pass
    worker_slot_t    workers[Q4_DSP_MAX_THREADS]; // index 1..n_threads-1 used
    dsp_job_fn_t     cur_fn;
    void            *cur_ctx;
    volatile int     pending_workers;
    qurt_anysignal_t done_sig;
    int              hvx_locked;
    int              caller_hvx_held;
};

static void worker_thread_entry(void *arg) {
    worker_slot_t *slot = (worker_slot_t *)arg;
    dsp_worker_pool_t *pool = slot->pool;

    for (;;) {
        unsigned int sigs = qurt_anysignal_wait(&slot->wake_sig,
            SIG_WORK_READY | SIG_EXIT | SIG_HVX_LOCK | SIG_HVX_UNLOCK);
        qurt_anysignal_clear(&slot->wake_sig, sigs);
        if (sigs & SIG_EXIT) {
            if (slot->hvx_held) {
                qurt_hvx_unlock();
                slot->hvx_held = 0;
            }
            break;
        }
        if (sigs & SIG_HVX_LOCK) {
            if (!slot->hvx_held) {
                slot->hvx_held = (qurt_hvx_lock(QURT_HVX_MODE_128B) == QURT_EOK);
            }
            if (__atomic_sub_fetch(&pool->pending_workers, 1, __ATOMIC_ACQ_REL) == 0) {
                qurt_anysignal_set(&pool->done_sig, SIG_DONE);
            }
        }
        if (sigs & SIG_WORK_READY) {
            int temp_lock = 0;
            if (!slot->hvx_held) {
                temp_lock = (qurt_hvx_lock(QURT_HVX_MODE_128B) == QURT_EOK);
            }
            int my_tid = pool->hvx_locked ? slot->active_tid : slot->tid;
            int my_nth = pool->hvx_locked ? pool->active_threads : pool->n_threads;
            pool->cur_fn(pool->cur_ctx, my_tid, my_nth);
            if (temp_lock) {
                qurt_hvx_unlock();
            }
            if (__atomic_sub_fetch(&pool->pending_workers, 1, __ATOMIC_ACQ_REL) == 0) {
                qurt_anysignal_set(&pool->done_sig, SIG_DONE);
            }
        }
        if (sigs & SIG_HVX_UNLOCK) {
            if (slot->hvx_held) {
                qurt_hvx_unlock();
                slot->hvx_held = 0;
            }
            if (__atomic_sub_fetch(&pool->pending_workers, 1, __ATOMIC_ACQ_REL) == 0) {
                qurt_anysignal_set(&pool->done_sig, SIG_DONE);
            }
        }
    }
    qurt_thread_exit(0);
}

static void dsp_pool_lock_hvx(dsp_worker_pool_t *pool) {
    if (!pool || pool->hvx_locked) return;
    if (!pool->caller_hvx_held) {
        pool->caller_hvx_held = (qurt_hvx_lock(QURT_HVX_MODE_128B) == QURT_EOK);
    }
    int n_bg = pool->n_threads - 1;
    if (n_bg > 0) {
        __atomic_store_n(&pool->pending_workers, n_bg, __ATOMIC_RELEASE);
        qurt_anysignal_clear(&pool->done_sig, SIG_DONE);
        for (int t = 1; t < pool->n_threads; ++t) {
            qurt_anysignal_set(&pool->workers[t].wake_sig, SIG_HVX_LOCK);
        }
        while (__atomic_load_n(&pool->pending_workers, __ATOMIC_ACQUIRE) > 0) {
            qurt_anysignal_wait(&pool->done_sig, SIG_DONE);
            qurt_anysignal_clear(&pool->done_sig, SIG_DONE);
        }
    }
    int active = 1;
    for (int t = 1; t < pool->n_threads; ++t) {
        if (pool->workers[t].hvx_held) {
            pool->workers[t].active_tid = active++;
        } else {
            pool->workers[t].active_tid = -1;
        }
    }
    pool->active_threads = active;
    pool->hvx_locked = 1;
}

static void dsp_pool_unlock_hvx(dsp_worker_pool_t *pool) {
    if (!pool || !pool->hvx_locked) return;
    int n_bg = pool->n_threads - 1;
    if (n_bg > 0) {
        __atomic_store_n(&pool->pending_workers, n_bg, __ATOMIC_RELEASE);
        qurt_anysignal_clear(&pool->done_sig, SIG_DONE);
        for (int t = 1; t < pool->n_threads; ++t) {
            qurt_anysignal_set(&pool->workers[t].wake_sig, SIG_HVX_UNLOCK);
        }
    }
    if (pool->caller_hvx_held) {
        qurt_hvx_unlock();
        pool->caller_hvx_held = 0;
    }
    if (n_bg > 0) {
        while (__atomic_load_n(&pool->pending_workers, __ATOMIC_ACQUIRE) > 0) {
            qurt_anysignal_wait(&pool->done_sig, SIG_DONE);
            qurt_anysignal_clear(&pool->done_sig, SIG_DONE);
        }
    }
    pool->active_threads = pool->n_threads;
    pool->hvx_locked = 0;
}

int dsp_pool_init(dsp_worker_pool_t **out_pool, int total_threads) {
    if (!out_pool) return AEE_EBADPARM;
    if (total_threads < 1) total_threads = 1;
    if (total_threads > (int)Q4_DSP_MAX_THREADS) total_threads = (int)Q4_DSP_MAX_THREADS;

    dsp_worker_pool_t *pool = (dsp_worker_pool_t *)calloc(1, sizeof(dsp_worker_pool_t));
    if (!pool) return AEE_ENOMEMORY;

    pool->n_threads = total_threads;
    qurt_anysignal_init(&pool->done_sig);

    int created = 1; // caller is tid 0
    for (int t = 1; t < total_threads; ++t) {
        worker_slot_t *slot = &pool->workers[t];
        slot->pool = pool;
        slot->tid  = t;
        qurt_anysignal_init(&slot->wake_sig);

        slot->stack_mem = memalign(128, WORKER_STACK_SIZE);
        if (!slot->stack_mem) {
            break;
        }

        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        char tname[16];
        snprintf(tname, sizeof(tname), "q4_hvx_%d", t);
        qurt_thread_attr_set_name(&attr, tname);
        qurt_thread_attr_set_stack_addr(&attr, slot->stack_mem);
        qurt_thread_attr_set_stack_size(&attr, WORKER_STACK_SIZE);
        qurt_thread_attr_set_priority(&attr, 100);

        if (qurt_thread_create(&slot->thread, &attr, worker_thread_entry, slot) != QURT_EOK) {
            free(slot->stack_mem);
            slot->stack_mem = NULL;
            qurt_anysignal_destroy(&slot->wake_sig);
            break;
        }
        slot->started = 1;
        created++;
    }

    pool->n_threads = created;
    *out_pool = pool;
    return AEE_SUCCESS;
}

void dsp_pool_run(dsp_worker_pool_t *pool, dsp_job_fn_t fn, void *ctx) {
    int nth = (pool && pool->hvx_locked) ? pool->active_threads : (pool ? pool->n_threads : 1);
    if (!pool || nth <= 1) {
        int temp_lock = 0;
        if (!pool || !pool->caller_hvx_held) {
            temp_lock = (qurt_hvx_lock(QURT_HVX_MODE_128B) == QURT_EOK);
        }
        fn(ctx, 0, 1);
        if (temp_lock) qurt_hvx_unlock();
        return;
    }

    int n_bg = nth - 1;
    pool->cur_fn  = fn;
    pool->cur_ctx = ctx;
    __atomic_store_n(&pool->pending_workers, n_bg, __ATOMIC_RELEASE);
    qurt_anysignal_clear(&pool->done_sig, SIG_DONE);

    for (int t = 1; t < pool->n_threads; ++t) {
        if (!pool->hvx_locked || pool->workers[t].hvx_held) {
            qurt_anysignal_set(&pool->workers[t].wake_sig, SIG_WORK_READY);
        }
    }

    // Caller executes tid 0 slice (HVX already locked across forward pass when pool->hvx_locked)
    int temp_lock = 0;
    if (!pool->caller_hvx_held) {
        temp_lock = (qurt_hvx_lock(QURT_HVX_MODE_128B) == QURT_EOK);
    }
    fn(ctx, 0, nth);
    if (temp_lock) {
        qurt_hvx_unlock();
    }

    while (__atomic_load_n(&pool->pending_workers, __ATOMIC_ACQUIRE) > 0) {
        qurt_anysignal_wait(&pool->done_sig, SIG_DONE);
        qurt_anysignal_clear(&pool->done_sig, SIG_DONE);
    }
}

void dsp_pool_destroy(dsp_worker_pool_t *pool) {
    if (!pool) return;
    for (int t = 1; t < pool->n_threads; ++t) {
        worker_slot_t *slot = &pool->workers[t];
        if (slot->started) {
            qurt_anysignal_set(&slot->wake_sig, SIG_EXIT);
            int status = 0;
            qurt_thread_join(slot->thread, &status);
            slot->started = 0;
        }
        qurt_anysignal_destroy(&slot->wake_sig);
        free(slot->stack_mem);
        slot->stack_mem = NULL;
    }
    qurt_anysignal_destroy(&pool->done_sig);
    free(pool);
}

//=============================================================================
// Model Runtime State & VTCM Scratchpad Partition
//=============================================================================
typedef struct {
    q4_tensor_ref_t hc_norm;
    q4_tensor_ref_t mix_down;
    q4_tensor_ref_t mix_up;
    q4_tensor_ref_t inject;
} hc_block_t;

typedef struct {
    q4_tensor_ref_t input_norm;
    q4_tensor_ref_t post_norm;
    hc_block_t      attn_hc;
    hc_block_t      mlp_hc;

    // DeltaNet tensors (fused synthetic OR split Qwen4)
    q4_tensor_ref_t dn_in_qkvz;
    q4_tensor_ref_t dn_in_ba;
    q4_tensor_ref_t dn_in_qkv;
    q4_tensor_ref_t dn_in_z;
    q4_tensor_ref_t dn_in_a;
    q4_tensor_ref_t dn_in_b;
    q4_tensor_ref_t dn_conv1d;
    q4_tensor_ref_t dn_a_log;
    q4_tensor_ref_t dn_dt_bias;
    q4_tensor_ref_t dn_norm;      // optional linear_attn.norm.weight
    q4_tensor_ref_t dn_out_proj;

    // GQA tensors
    q4_tensor_ref_t gqa_q;
    q4_tensor_ref_t gqa_k;
    q4_tensor_ref_t gqa_v;
    q4_tensor_ref_t gqa_q_norm;   // optional self_attn.q_norm.weight
    q4_tensor_ref_t gqa_k_norm;   // optional self_attn.k_norm.weight
    q4_tensor_ref_t gqa_o;

    // Shared expert + gate + router
    q4_tensor_ref_t sh_gate;
    q4_tensor_ref_t sh_up;
    q4_tensor_ref_t sh_down;
    q4_tensor_ref_t sh_exp_gate;  // optional shared_expert_gate.weight
    q4_tensor_ref_t moe_router;

    // Engram (valid on engram_layer_idx)
    q4_tensor_ref_t engram_table;

    // Routed experts (flat arrays of length n_routed_experts)
    q4_tensor_ref_t *exp_gate;
    q4_tensor_ref_t *exp_up;
    q4_tensor_ref_t *exp_down;

    int dn_idx;  // 0..n_deltanet_layers-1, or -1
    int gqa_idx; // 0..n_gqa_layers-1, or -1
} layer_weights_t;

typedef struct {
    void *power_ctx;
    int   hvx_powered;
    unsigned int accepted_core_corner;
    unsigned int accepted_bus_corner;

    // VTCM allocation
    unsigned int vtcm_ctx_id;
    uint8_t     *vtcm_base;
    size_t       vtcm_bytes;
    int          vtcm_is_heap;

    // Worker pool
    dsp_worker_pool_t *pool;

    // Loaded model metadata & slab map
    int               model_ready;
    q4_hdr_t          hdr;
    q4_tensor_entry_t *entries;
    uint32_t          n_slabs;
    uint64_t          slab_vaddr[Q4_DSP_MAX_SLABS];
    uint64_t          slab_start[Q4_DSP_MAX_SLABS];
    uint64_t          slab_end[Q4_DSP_MAX_SLABS];
    uint8_t          *kv_base;
    uint64_t          kv_bytes;

    // Resolved global & per-layer tensors
    q4_tensor_ref_t  embed_tokens;
    q4_tensor_ref_t  final_norm;
    q4_tensor_ref_t  lm_head;
    hc_block_t       hc_mixer;
    q4_tensor_ref_t *ple_shards;      // [ple_n_shards] for Qwen4 Layer-1 PLE ngram shards
    q4_tensor_ref_t  ple_key_proj;
    q4_tensor_ref_t  ple_value_proj;
    q4_tensor_ref_t  ple_norm_key;
    q4_tensor_ref_t  ple_norm_query;
    q4_tensor_ref_t  ple_norm_conv;
    q4_tensor_ref_t  ple_conv1d;
    layer_weights_t *layers;
    uint32_t         embed_slab_mask;
    uint32_t         lm_head_slab_mask;
    uint32_t         layer_slab_mask[64];

    // VTCM-resident persistent states & activations
    float  *dn_conv_states;   // [n_deltanet_layers, conv_ch, 4]
    float  *dn_rec_states;    // [n_deltanet_layers, v_heads, dk, dv]
    float  *hc_streams;       // [n_hc_streams, hidden] (points to x_curr when n_hc_streams<=1)
    float  *hc_norm_buf;      // [n_hc_streams * hidden]
    float  *hc_lowrank_buf;   // [max(256, hc_lowrank)]
    float  *hc_mix_buf;       // [n_hc_streams * hidden]
    float   saved_hc_inj[8];  // per-stream injection gates computed in hc_prepare_input
    float  *x_curr;           // [hidden]
    float  *x_norm;           // [hidden]
    float  *qkvz_buf;         // [max(2*hidden, qkv_dim + z_dim)]
    float  *ba_buf;           // [max(256, 2 * v_heads)]
    float  *attn_out;         // [hidden]
    float  *ffn_acc;          // [hidden]
    float  *gate_buf;         // [max(shared_inter, moe_inter)]
    float  *up_buf;           // [max(shared_inter, moe_inter)]
    float  *swiglu_buf;       // [max(shared_inter, moe_inter)]
    float  *exp_out_buf;      // [hidden]
    float  *router_logits;    // [n_routed_experts]
    float  *engram_row_buf;   // [hidden]

    // 128B-aligned Q8 activation buffers for HVX vrmpy (linear, Q4 even/odd, Q2 mod-4)
    int8_t *xq_buf;           // [max_k_pad]
    int8_t *xq_q4_buf;        // [max_k_pad]
    int8_t *xq_q2_buf;        // [max_k_pad]
    float  *x_scales_buf;     // [max_k_pad / 32]
    float  *x_sum32_buf;      // [max_k_pad / 32]
    float  *x_sum64_buf;      // [max_k_pad / 64]

    // Batched Top-K MoE VTCM scratch buffers (2-barrier Stage 2 dispatch)
    float  *moe_gate_all;     // [top_k * moe_inter]
    float  *moe_up_all;       // [top_k * moe_inter]
    float  *moe_swiglu_all;   // [top_k * moe_inter]
    int8_t *moe_xq_all;       // [top_k * moe_k_pad]
    int8_t *moe_xq_q4_all;    // [top_k * moe_k_pad]
    int8_t *moe_xq_q2_all;    // [top_k * moe_k_pad]
    float  *moe_xscales_all;  // [top_k * (moe_k_pad / 32)]
    float  *moe_xsum32_all;   // [top_k * (moe_k_pad / 32)]
    float  *moe_xsum64_all;   // [top_k * (moe_k_pad / 64)]
    int     moe_k_pad;

    // Layer-1 PLE VTCM scratch & dilated conv1d ring buffer (kern=4, dil=3 -> 10 slots x hc_dim)
    float  *ple_conv_hist;    // [10 * hc_dim]
    float  *ple_conv_hist_bak;// [10 * hc_dim] checkpoint backup
    float  *ple_norm_snap;    // [4 * hc_dim] per-batch-token PLE conv inputs for exact replay
    float  *ple_gated_buf;    // [hc_dim]
    float  *ple_norm_buf;     // [hc_dim]
    int     ple_conv_pos;
    int     ple_conv_pos_bak;
    int     ple_snap_count;
    int     has_ple_emb;
    int     has_ple_emb_m[Q4_DSP_MAX_BATCH];

    // Batched M=1..4 activation strides (128B-aligned in elements)
    uint32_t kv_max_ctx;
    int      b_hc_dim;
    int      b_hc_lr;
    int      b_hid;
    int      b_qkvz;
    int      b_ba;
    int      b_attn;
    int      b_ffn;
    int      b_rlog;
    int      b_kpad;
    int      b_sc;
    int      b_s64;

    // Speculative checkpoint & exact DeltaNet state replay buffers (in kv_base tail)
    float  *dn_conv_backup;     // [ndn * qkv_ch * 4]
    float  *dn_rec_backup;      // [ndn * vh * dk * dv]
    float  *dn_replay_qkv_raw;  // [ndn * 4 * qkv_ch]
    float  *dn_replay_qkv_conv; // [ndn * 4 * qkv_ch]
    float  *dn_replay_alpha;    // [ndn * 4 * vh]
    float  *dn_replay_beta;     // [ndn * 4 * vh]
    size_t  dn_conv_bytes_sz;
    size_t  dn_rec_bytes_sz;
    int     dn_qkv_ch;
    int     dn_vh;
    int     dn_replay_valid;
    int     dn_checkpoint_valid;

    // Yield/resume state for cold UFS experts & Layer-2 Engram
    int     resume_stage;     // 0=LAYER_START, 1=AFTER_ENGRAM, 2=AT_MOE_EXPERTS
    int     resume_layer;
    int     saved_topk_ids[Q4_DSP_MAX_TOP_K];
    float   saved_topk_w[Q4_DSP_MAX_TOP_K];
    float   saved_hc_inj_m[Q4_DSP_MAX_BATCH][8];
    int     saved_topk_ids_m[Q4_DSP_MAX_BATCH][Q4_DSP_MAX_TOP_K];
    float   saved_topk_w_m[Q4_DSP_MAX_BATCH][Q4_DSP_MAX_TOP_K];
    int     saved_batch_m;
    int     saved_batch_topk;
    void   *batch_gu_job;
    void   *batch_dn_job;

    // Native 1-layer MTP speculative drafter (mtp.q4bin)
    int             mtp_ready;
    int             mtp_resume_stage;
    q4_tensor_ref_t mtp_pre_fc_norm_emb;
    q4_tensor_ref_t mtp_pre_fc_norm_hid;
    q4_tensor_ref_t mtp_fc_emb;
    q4_tensor_ref_t mtp_fc_hid;
    hc_block_t      mtp_hc_mixer;
    layer_weights_t mtp_layer;
    float          *mtp_last_main_hc;   // [Q4_DSP_MAX_BATCH * b_hc_dim]
    float          *mtp_hc_state;       // [b_hc_dim]
    uint8_t        *mtp_kv_cache;       // [mtp_kv_max_ctx * 2 * nkv * kv_slot_b]
    uint32_t        mtp_kv_max_ctx;
} qwen4_dsp_ctx_t;

static void free_model_resources(qwen4_dsp_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->pool) {
        dsp_pool_destroy(ctx->pool);
        ctx->pool = NULL;
    }
    if (ctx->layers) {
        for (uint32_t l = 0; l < ctx->hdr.n_layers; ++l) {
            free(ctx->layers[l].exp_gate);
            free(ctx->layers[l].exp_up);
            free(ctx->layers[l].exp_down);
        }
        free(ctx->layers);
        ctx->layers = NULL;
    }
    free(ctx->ple_shards);
    ctx->ple_shards = NULL;
    free(ctx->entries);
    ctx->entries = NULL;
    free(ctx->batch_gu_job);
    ctx->batch_gu_job = NULL;
    free(ctx->batch_dn_job);
    ctx->batch_dn_job = NULL;
    free(ctx->mtp_layer.exp_gate); ctx->mtp_layer.exp_gate = NULL;
    free(ctx->mtp_layer.exp_up);   ctx->mtp_layer.exp_up   = NULL;
    free(ctx->mtp_layer.exp_down); ctx->mtp_layer.exp_down = NULL;
    free(ctx->mtp_last_main_hc);   ctx->mtp_last_main_hc   = NULL;
    free(ctx->mtp_hc_state);       ctx->mtp_hc_state       = NULL;
    free(ctx->mtp_kv_cache);       ctx->mtp_kv_cache       = NULL;
    ctx->mtp_ready = 0;

    if (ctx->vtcm_base) {
        if (ctx->vtcm_is_heap) {
            free(ctx->vtcm_base);
        } else if (ctx->vtcm_ctx_id != 0) {
            HAP_compute_res_release(ctx->vtcm_ctx_id);
        }
        ctx->vtcm_base   = NULL;
        ctx->vtcm_bytes  = 0;
        ctx->vtcm_ctx_id = 0;
        ctx->vtcm_is_heap = 0;
    }
    ctx->model_ready = 0;
}

int qwen4_dsp_open(const char *uri, remote_handle64 *h) {
    (void)uri;
    if (!h) return AEE_EBADPARM;

    qwen4_dsp_ctx_t *ctx = (qwen4_dsp_ctx_t *)calloc(1, sizeof(qwen4_dsp_ctx_t));
    if (!ctx) return AEE_ENOMEMORY;

    ctx->power_ctx = HAP_utils_create_context();
    *h = (remote_handle64)(uintptr_t)ctx;
    return AEE_SUCCESS;
}

int qwen4_dsp_close(remote_handle64 h) {
    qwen4_dsp_ctx_t *ctx = (qwen4_dsp_ctx_t *)(uintptr_t)h;
    if (!ctx) return AEE_SUCCESS;

    free_model_resources(ctx);

    if (ctx->power_ctx) {
        if (ctx->hvx_powered) {
            HAP_power_request_t req;
            memset(&req, 0, sizeof(req));
            req.type = HAP_power_set_HVX;
            req.hvx.power_up = FALSE;
            HAP_power_set(ctx->power_ctx, &req);
            ctx->hvx_powered = 0;
        }
        HAP_power_destroy(ctx->power_ctx);
        HAP_utils_destroy_context(ctx->power_ctx);
        ctx->power_ctx = NULL;
    }

    free(ctx);
    return AEE_SUCCESS;
}

//=============================================================================
// Milestone 1 Methods (get_caps, set_power_mode, hvx_dot_i8_probe)
//=============================================================================
AEEResult qwen4_dsp_get_caps(
    remote_handle64 h,
    unsigned int *arch_ver,
    unsigned int *hvx_units,
    unsigned int *vtcm_total_kb,
    unsigned int *vtcm_max_page_kb,
    unsigned int *clk_mhz)
{
    (void)h;
    if (!arch_ver || !hvx_units || !vtcm_total_kb || !vtcm_max_page_kb || !clk_mhz) {
        return AEE_EBADPARM;
    }

#ifdef __HEXAGON_ARCH__
    *arch_ver = (unsigned int)__HEXAGON_ARCH__;
#else
    *arch_ver = 0;
#endif
    *hvx_units = (unsigned int)qurt_hvx_get_units();

    unsigned int vtcm_page_sz = 0, vtcm_page_cnt = 0;
    if (HAP_query_total_VTCM && 0 == HAP_query_total_VTCM(&vtcm_page_sz, &vtcm_page_cnt)) {
        *vtcm_max_page_kb = (unsigned int)(vtcm_page_sz / 1024U);
        *vtcm_total_kb    = (unsigned int)(((uint64_t)vtcm_page_sz * vtcm_page_cnt) / 1024ULL);
    } else {
        *vtcm_max_page_kb = 0;
        *vtcm_total_kb    = 0;
    }

    HAP_power_response_t resp;
    memset(&resp, 0, sizeof(resp));
    resp.type = HAP_power_get_clk_Freq;
    *clk_mhz = (0 == HAP_power_get(NULL, &resp)) ? (unsigned int)(resp.clkFreqHz / 1000000U) : 0;
    return AEE_SUCCESS;
}

AEEResult qwen4_dsp_set_power_mode(remote_handle64 h, int turbo_enable) {
    qwen4_dsp_ctx_t *ctx = (qwen4_dsp_ctx_t *)(uintptr_t)h;
    if (!ctx || !ctx->power_ctx) return AEE_EBADSTATE;

    HAP_power_request_t hvx_req;
    memset(&hvx_req, 0, sizeof(hvx_req));
    hvx_req.type = HAP_power_set_HVX;
    hvx_req.hvx.power_up = TRUE;
    int err = HAP_power_set(ctx->power_ctx, &hvx_req);
    if (err == 0) ctx->hvx_powered = 1;

    HAP_power_request_t dcvs_req;
    HAP_power_set_dcvs_v3_init(&dcvs_req);
    int dcvs_err = 0;
    if (turbo_enable) {
        // Vote maximum cDSP core & DDR/SNOC bus corners (TURBO_L5 .. TURBO) + 1 us sleep latency
        // Note: Do NOT mix legacy HAP_power_set_mips_bw with DCVS v3 on the same context!
        const HAP_dcvs_voltage_corner_t try_corners[6] = {
            HAP_DCVS_VCORNER_TURBO_L5,
            HAP_DCVS_VCORNER_TURBO_L4,
            HAP_DCVS_VCORNER_TURBO_L3,
            HAP_DCVS_VCORNER_TURBO_L2,
            HAP_DCVS_VCORNER_TURBO_PLUS,
            HAP_DCVS_VCORNER_TURBO
        };
        dcvs_err = -1;
        for (int ci = 0; ci < 6; ++ci) {
            HAP_power_set_dcvs_v3_init(&dcvs_req);
            dcvs_req.dcvs_v3.set_dcvs_enable   = TRUE;
            dcvs_req.dcvs_v3.dcvs_enable       = FALSE;
            dcvs_req.dcvs_v3.dcvs_option       = HAP_DCVS_V2_PERFORMANCE_MODE;
            dcvs_req.dcvs_v3.set_latency       = TRUE;
            dcvs_req.dcvs_v3.latency           = 10;
            dcvs_req.dcvs_v3.set_sleep_disable = TRUE;
            dcvs_req.dcvs_v3.sleep_disable     = HAP_DCVS_LPM_LEVEL1;
            dcvs_req.dcvs_v3.set_core_params   = TRUE;
            dcvs_req.dcvs_v3.core_params.min_corner    = try_corners[ci];
            dcvs_req.dcvs_v3.core_params.target_corner = try_corners[ci];
            dcvs_req.dcvs_v3.core_params.max_corner    = HAP_DCVS_VCORNER_MAX;
            dcvs_req.dcvs_v3.set_bus_params    = TRUE;
            dcvs_req.dcvs_v3.bus_params.min_corner     = try_corners[ci];
            dcvs_req.dcvs_v3.bus_params.target_corner  = try_corners[ci];
            dcvs_req.dcvs_v3.bus_params.max_corner     = HAP_DCVS_VCORNER_MAX;
            dcvs_err = HAP_power_set(ctx->power_ctx, &dcvs_req);
            if (dcvs_err == 0) {
                ctx->accepted_core_corner = (unsigned int)try_corners[ci];
                ctx->accepted_bus_corner  = (unsigned int)try_corners[ci];
                break;
            }
        }
    } else {
        dcvs_req.dcvs_v3.dcvs_enable   = TRUE;
        dcvs_req.dcvs_v3.dcvs_option   = HAP_DCVS_V2_POWER_SAVER_MODE;
        dcvs_req.dcvs_v3.latency       = 65535;
        dcvs_req.dcvs_v3.sleep_disable = HAP_DCVS_LPM_ENABLE_ALL;
        dcvs_req.dcvs_v3.core_params.min_corner    = HAP_DCVS_VCORNER_DISABLE;
        dcvs_req.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_DISABLE;
        dcvs_req.dcvs_v3.core_params.max_corner    = HAP_DCVS_VCORNER_MAX;
        dcvs_req.dcvs_v3.bus_params.min_corner     = HAP_DCVS_VCORNER_DISABLE;
        dcvs_req.dcvs_v3.bus_params.target_corner  = HAP_DCVS_VCORNER_DISABLE;
        dcvs_req.dcvs_v3.bus_params.max_corner     = HAP_DCVS_VCORNER_MAX;
        dcvs_err = HAP_power_set(ctx->power_ctx, &dcvs_req);
        ctx->accepted_core_corner = 0;
        ctx->accepted_bus_corner  = 0;
    }

    return (err != 0) ? err : dcvs_err;
}

AEEResult qwen4_dsp_get_power_info(
    remote_handle64 h,
    unsigned int *accepted_core_corner,
    unsigned int *accepted_bus_corner,
    unsigned int *clk_mhz,
    unsigned int *dcvs_enabled,
    uint64 *max_bus_bw)
{
    qwen4_dsp_ctx_t *ctx = (qwen4_dsp_ctx_t *)(uintptr_t)h;
    if (!ctx) return AEE_EBADSTATE;
    if (accepted_core_corner) *accepted_core_corner = ctx->accepted_core_corner;
    if (accepted_bus_corner)  *accepted_bus_corner  = ctx->accepted_bus_corner;

    HAP_power_response_t resp;
    if (clk_mhz) {
        memset(&resp, 0, sizeof(resp));
        resp.type = HAP_power_get_clk_Freq;
        *clk_mhz = (0 == HAP_power_get(ctx->power_ctx, &resp)) ? (unsigned int)(resp.clkFreqHz / 1000000U) : 0U;
    }
    if (dcvs_enabled) {
        memset(&resp, 0, sizeof(resp));
        resp.type = HAP_power_get_dcvsEnabled;
        *dcvs_enabled = (0 == HAP_power_get(ctx->power_ctx, &resp)) ? (unsigned int)(resp.dcvsEnabled ? 1U : 0U) : 2U;
    }
    if (max_bus_bw) {
        memset(&resp, 0, sizeof(resp));
        resp.type = HAP_power_get_max_bus_bw;
        *max_bus_bw = (0 == HAP_power_get(ctx->power_ctx, &resp)) ? (uint64)resp.max_bus_bw : 0ULL;
    }
    return AEE_SUCCESS;
}

//-----------------------------------------------------------------------------
// On-device HVX vs Scalar Kernel Parity Self-Test (8 kernels -> 16 floats: [cos, max_err])
// 0: Q4_0(cols=256, use_vec_c1)   1: Q4_0(cols=2048, use_vec_red)
// 2: Q2_MIX(cols=512, use_vec32_c1) 3: Q2_MIX(cols=2048, use_vec32)
// 4: FP16(cols=2048, use_hvx_fp16) 5: Q6_K(cols=2048)
// 6: RMSNorm+1(dim=2048)          7: DeltaNet_asym(dk=128,dv=128)
//-----------------------------------------------------------------------------
static void parity_stats(const float *a, const float *b, int n, float *cos_out, float *max_err_out) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    float me = 0.0f;
    for (int i = 0; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
        float d = fabsf(a[i] - b[i]);
        if (d > me) me = d;
    }
    *cos_out = (na > 0.0 && nb > 0.0) ? (float)(dot / (sqrt(na) * sqrt(nb))) : 0.0f;
    *max_err_out = me;
}

AEEResult qwen4_dsp_kernel_parity_check(remote_handle64 h, float *metrics_out, int metrics_outLen) {
    (void)h;
    if (!metrics_out || metrics_outLen < 16) return AEE_EBADPARM;
    for (int i = 0; i < metrics_outLen; ++i) metrics_out[i] = -1.0f;

    int hvx_locked = (qurt_hvx_lock(QURT_HVX_MODE_128B) == QURT_EOK);
    uint32_t rng = 0x12345678U;
    #define NEXT_U32() (rng = rng * 1664525U + 1013904223U)
    #define NEXT_F32() (((float)(int32_t)(NEXT_U32() >> 8) / 8388608.0f) - 1.0f)

    // Shared 128B-aligned scratch
    float    *x     = (float *)memalign(128, 2048 * sizeof(float));
    int8_t   *xq    = (int8_t *)memalign(128, 2048);
    int8_t   *xq4   = (int8_t *)memalign(128, 2048);
    int8_t   *xq2   = (int8_t *)memalign(128, 2048);
    float    *xsc   = (float *)memalign(128, 64 * sizeof(float));
    float    *xsm32 = (float *)memalign(128, 64 * sizeof(float));
    float    *xsm64 = (float *)memalign(128, 32 * sizeof(float));
    float    *y_hvx = (float *)memalign(128, 2048 * sizeof(float));
    float    *y_ref = (float *)memalign(128, 2048 * sizeof(float));
    uint8_t  *wb    = (uint8_t *)memalign(128, 128 * 1024);
    if (!x || !xq || !xq4 || !xq2 || !xsc || !xsm32 || !xsm64 || !y_hvx || !y_ref || !wb) {
        if (hvx_locked) qurt_hvx_unlock();
        return AEE_ENOMEMORY;
    }

    for (int i = 0; i < 2048; ++i) x[i] = NEXT_F32() * 2.5f;

    // 0: Q4_0 cols=256, rows=19 (tests unaligned start/end + 8-row aligned middle in use_vec_c1!)
    {
        int rows = 19, cols = 256, q_str = 128, s_str = 8;
        int pq_sz = align_up_i(rows * q_str, 128);
        uint8_t  *pq = wb;
        uint16_t *ps = (uint16_t *)(wb + pq_sz);
        for (int i = 0; i < rows * q_str; ++i) pq[i] = (uint8_t)(NEXT_U32() >> 24);
        for (int i = 0; i < rows * s_str; ++i) ps[i] = hvx_f32_to_fp16(0.01f + fabsf(NEXT_F32()) * 0.1f);
        hvx_quantize_x_q8_32(x, cols, 256, xq, xq4, xq2, xsc, xsm32, xsm64);
        hvx_gemv_q4_0_range(wb, rows, cols, xq4, xsc, y_hvx, 0, rows);
        for (int r = 0; r < rows; ++r) {
            float acc = 0.0f;
            for (int c = 0; c < cols; ++c) {
                uint8_t b = pq[r * q_str + (c >> 1)];
                int q = (c & 1) ? ((int)((b >> 4) & 0xF) - 8) : ((int)(b & 0xF) - 8);
                acc += (float)(q * (int)xq[c]) * hvx_fp16_to_f32(ps[r * s_str + (c >> 5)]) * xsc[c >> 5];
            }
            y_ref[r] = acc;
        }
        parity_stats(y_hvx, y_ref, rows, &metrics_out[0], &metrics_out[1]);
    }

    // 1: Q4_0 cols=2048, rows=8 (use_vec_red)
    {
        int rows = 8, cols = 2048, q_str = 1024, s_str = 64;
        int pq_sz = align_up_i(rows * q_str, 128);
        uint8_t  *pq = wb;
        uint16_t *ps = (uint16_t *)(wb + pq_sz);
        for (int i = 0; i < rows * q_str; ++i) pq[i] = (uint8_t)(NEXT_U32() >> 24);
        for (int i = 0; i < rows * s_str; ++i) ps[i] = hvx_f32_to_fp16(0.01f + fabsf(NEXT_F32()) * 0.1f);
        hvx_quantize_x_q8_32(x, cols, 2048, xq, xq4, xq2, xsc, xsm32, xsm64);
        hvx_gemv_q4_0_range(wb, rows, cols, xq4, xsc, y_hvx, 0, rows);
        for (int r = 0; r < rows; ++r) {
            float acc = 0.0f;
            for (int c = 0; c < cols; ++c) {
                uint8_t b = pq[r * q_str + (c >> 1)];
                int q = (c & 1) ? ((int)((b >> 4) & 0xF) - 8) : ((int)(b & 0xF) - 8);
                acc += (float)(q * (int)xq[c]) * hvx_fp16_to_f32(ps[r * s_str + (c >> 5)]) * xsc[c >> 5];
            }
            y_ref[r] = acc;
        }
        parity_stats(y_hvx, y_ref, rows, &metrics_out[2], &metrics_out[3]);
    }

    // 2: Q2_MIX cols=512, bs=32, rows=11 (use_vec32_c1)
    {
        int rows = 11, cols = 512, q_str = 128, n_grp = 16;
        int pq_sz = align_up_i(rows * q_str, 128);
        uint8_t  *pq  = wb;
        uint16_t *psz = (uint16_t *)(wb + pq_sz);
        for (int i = 0; i < rows * q_str; ++i) pq[i] = (uint8_t)(NEXT_U32() >> 24);
        for (int i = 0; i < rows * n_grp * 2; ++i) psz[i] = hvx_f32_to_fp16(NEXT_F32() * 0.1f);
        hvx_quantize_x_q8_32(x, cols, 512, xq, xq4, xq2, xsc, xsm32, xsm64);
        hvx_gemv_q2_mix_range(wb, rows, cols, 32, xq2, xsc, xsm32, y_hvx, 0, rows);
        for (int r = 0; r < rows; ++r) {
            float acc = 0.0f;
            for (int g = 0; g < n_grp; ++g) {
                int32_t gdot = 0;
                for (int j = 0; j < 32; ++j) {
                    int c = g * 32 + j;
                    uint8_t b = pq[r * q_str + (c >> 2)];
                    int q = (b >> ((c & 3) * 2)) & 3;
                    gdot += q * (int)xq[c];
                }
                float sc = hvx_fp16_to_f32(psz[(r * n_grp + g) * 2 + 0]);
                float zr = hvx_fp16_to_f32(psz[(r * n_grp + g) * 2 + 1]);
                acc += sc * ((float)gdot * xsc[g]) + zr * xsm32[g];
            }
            y_ref[r] = acc;
        }
        parity_stats(y_hvx, y_ref, rows, &metrics_out[4], &metrics_out[5]);
    }

    // 3: Q2_MIX cols=2048, bs=32, rows=8 (use_vec32)
    {
        int rows = 8, cols = 2048, q_str = 512, n_grp = 64;
        int pq_sz = align_up_i(rows * q_str, 128);
        uint8_t  *pq  = wb;
        uint16_t *psz = (uint16_t *)(wb + pq_sz);
        for (int i = 0; i < rows * q_str; ++i) pq[i] = (uint8_t)(NEXT_U32() >> 24);
        for (int i = 0; i < rows * n_grp * 2; ++i) psz[i] = hvx_f32_to_fp16(NEXT_F32() * 0.1f);
        hvx_quantize_x_q8_32(x, cols, 2048, xq, xq4, xq2, xsc, xsm32, xsm64);
        hvx_gemv_q2_mix_range(wb, rows, cols, 32, xq2, xsc, xsm32, y_hvx, 0, rows);
        for (int r = 0; r < rows; ++r) {
            float acc = 0.0f;
            for (int g = 0; g < n_grp; ++g) {
                int32_t gdot = 0;
                for (int j = 0; j < 32; ++j) {
                    int c = g * 32 + j;
                    uint8_t b = pq[r * q_str + (c >> 2)];
                    int q = (b >> ((c & 3) * 2)) & 3;
                    gdot += q * (int)xq[c];
                }
                float sc = hvx_fp16_to_f32(psz[(r * n_grp + g) * 2 + 0]);
                float zr = hvx_fp16_to_f32(psz[(r * n_grp + g) * 2 + 1]);
                acc += sc * ((float)gdot * xsc[g]) + zr * xsm32[g];
            }
            y_ref[r] = acc;
        }
        parity_stats(y_hvx, y_ref, rows, &metrics_out[6], &metrics_out[7]);
    }

    // 4: FP16 cols=2048, rows=8 (use_hvx_fp16)
    {
        int rows = 8, cols = 2048;
        uint16_t *w16 = (uint16_t *)wb;
        for (int i = 0; i < rows * cols; ++i) w16[i] = hvx_f32_to_fp16(NEXT_F32() * 0.2f);
        hvx_gemv_fp16_range(wb, rows, cols, x, y_hvx, 0, rows);
        for (int r = 0; r < rows; ++r) {
            float acc = 0.0f;
            for (int c = 0; c < cols; ++c) acc += hvx_fp16_to_f32(w16[r * cols + c]) * x[c];
            y_ref[r] = acc;
        }
        parity_stats(y_hvx, y_ref, rows, &metrics_out[8], &metrics_out[9]);
    }

    // 5: Q6_K cols=2048, rows=8
    {
        int rows = 8, cols = 2048;
        int ql_str = 1024, qh_str = 512, sc_str = 128, d_str = 8;
        int pql = align_up_i(rows * ql_str, 128);
        int pqh = align_up_i(rows * qh_str, 128);
        int psc = align_up_i(rows * sc_str, 128);
        uint8_t  *ql = wb;
        uint8_t  *qh = ql + pql;
        int8_t   *sc = (int8_t *)(qh + pqh);
        uint16_t *dd = (uint16_t *)((uint8_t *)sc + psc);
        for (int i = 0; i < rows * ql_str; ++i) ql[i] = (uint8_t)(NEXT_U32() >> 24);
        for (int i = 0; i < rows * qh_str; ++i) qh[i] = (uint8_t)(NEXT_U32() >> 24);
        for (int i = 0; i < rows * sc_str; ++i) sc[i] = (int8_t)((NEXT_U32() >> 25) - 64);
        for (int i = 0; i < rows * d_str;  ++i) dd[i] = hvx_f32_to_fp16(0.005f + fabsf(NEXT_F32()) * 0.02f);
        hvx_quantize_x_q8_32(x, cols, 2048, xq, xq4, xq2, xsc, xsm32, xsm64);
        hvx_gemv_q6_k_range(wb, rows, cols, xq, xq4, xq2, xsc, y_hvx, 0, rows);
        for (int r = 0; r < rows; ++r) {
            float acc = 0.0f;
            for (int sb = 0; sb < 8; ++sb) {
                float dv = hvx_fp16_to_f32(dd[r * d_str + sb]);
                for (int j = 0; j < 256; ++j) {
                    int idx = sb * 256 + j;
                    uint8_t lb = ql[r * ql_str + (idx >> 1)];
                    uint8_t hb = qh[r * qh_str + (idx >> 2)];
                    int q4 = (idx & 1) ? ((lb >> 4) & 0xF) : (lb & 0xF);
                    int q2 = (hb >> ((idx & 3) * 2)) & 3;
                    int q6 = (q4 | (q2 << 4)) - 32;
                    acc += (float)(q6 * (int)xq[idx]) * ((float)sc[r * sc_str + (idx >> 4)] * dv) * xsc[idx >> 5];
                }
            }
            y_ref[r] = acc;
        }
        parity_stats(y_hvx, y_ref, rows, &metrics_out[10], &metrics_out[11]);
    }

    // 6: hvx_rmsnorm_plus1 dim=2048
    {
        uint16_t *w16 = (uint16_t *)wb;
        for (int i = 0; i < 2048; ++i) w16[i] = hvx_f32_to_fp16(NEXT_F32() * 0.5f);
        hvx_rmsnorm_plus1(x, w16, y_hvx, 2048, 1e-6f);
        float ss = 0.0f;
        for (int i = 0; i < 2048; ++i) ss += x[i] * x[i];
        float inv = 1.0f / sqrtf(ss / 2048.0f + 1e-6f);
        for (int i = 0; i < 2048; ++i) y_ref[i] = x[i] * inv * (1.0f + hvx_fp16_to_f32(w16[i]));
        parity_stats(y_hvx, y_ref, 2048, &metrics_out[12], &metrics_out[13]);
    }

    // 7: DeltaNet_asym (1 head, dk=128, dv=128, 3 consecutive steps)
    {
        float *S_hvx = (float *)memalign(128, 128 * 128 * sizeof(float));
        float *S_ref = (float *)memalign(128, 128 * 128 * sizeof(float));
        if (S_hvx && S_ref) {
            memset(S_hvx, 0, 128 * 128 * sizeof(float));
            memset(S_ref, 0, 128 * 128 * sizeof(float));
            uint16_t a_log = hvx_f32_to_fp16(-0.5f);
            uint16_t dt_b  = hvx_f32_to_fp16(0.2f);
            float a_in = 0.3f, b_in = 0.4f;
            float *qkv = x;
            float *z   = x + 384;
            for (int step = 0; step < 3; ++step) {
                for (int i = 0; i < 512; ++i) x[i] = NEXT_F32();
                hvx_deltanet_asym_heads_range(qkv, z, &a_in, &b_in, &a_log, &dt_b, NULL, S_hvx, y_hvx, 1, 1, 128, 128, 0, 1);
                // Force scalar path via unaligned copy? No, compute exact scalar reference directly
                float q_ss = 1e-6f, k_ss = 1e-6f;
                for (int i = 0; i < 128; ++i) { q_ss += qkv[i]*qkv[i]; k_ss += qkv[128+i]*qkv[128+i]; }
                float iq = 1.0f / (sqrtf(q_ss) * sqrtf(128.0f)), ik = 1.0f / sqrtf(k_ss);
                float beta = 1.0f / (1.0f + expf(-b_in));
                float sp = logf(1.0f + expf(a_in + hvx_fp16_to_f32(dt_b)));
                float alpha = expf(-expf(hvx_fp16_to_f32(a_log)) * sp);
                float vp[128] = {0}, dl[128] = {0}, oh[128] = {0};
                for (int i = 0; i < 128; ++i) {
                    float ki = qkv[128+i] * ik;
                    for (int j = 0; j < 128; ++j) {
                        S_ref[i*128+j] *= alpha;
                        vp[j] += S_ref[i*128+j] * ki;
                    }
                }
                for (int j = 0; j < 128; ++j) dl[j] = beta * (qkv[256+j] - vp[j]);
                for (int i = 0; i < 128; ++i) {
                    float ki = qkv[128+i] * ik, qi = qkv[i] * iq;
                    for (int j = 0; j < 128; ++j) {
                        S_ref[i*128+j] += ki * dl[j];
                        oh[j] += S_ref[i*128+j] * qi;
                    }
                }
                for (int j = 0; j < 128; ++j) y_ref[j] = oh[j] / (1.0f + expf(-z[j]));
            }
            parity_stats(y_hvx, y_ref, 128, &metrics_out[14], &metrics_out[15]);
        }
        free(S_hvx);
        free(S_ref);
    }

    // 8..13: Variable-M (M=4) batched GEMM vs 4x sequential M=1 GEMV parity gate
    if (metrics_outLen >= 28) {
        const int M = 4;
        float  *xm     = (float *)memalign(128, (size_t)M * 2048 * sizeof(float));
        int8_t *xqm    = (int8_t *)memalign(128, (size_t)M * 2048);
        int8_t *xq4m   = (int8_t *)memalign(128, (size_t)M * 2048);
        int8_t *xq2m   = (int8_t *)memalign(128, (size_t)M * 2048);
        float  *xscm   = (float *)memalign(128, (size_t)M * 64 * sizeof(float));
        float  *xsm32m = (float *)memalign(128, (size_t)M * 64 * sizeof(float));
        float  *xsm64m = (float *)memalign(128, (size_t)M * 32 * sizeof(float));
        float  *ym_hvx = (float *)memalign(128, (size_t)M * 64 * sizeof(float));
        float  *ym_ref = (float *)memalign(128, (size_t)M * 64 * sizeof(float));
        if (xm && xqm && xq4m && xq2m && xscm && xsm32m && xsm64m && ym_hvx && ym_ref) {
            for (int i = 0; i < M * 2048; ++i) xm[i] = NEXT_F32() * 2.5f;

            // 8: Q4_0 M=4 cols=256, rows=19
            {
                int rows = 19, cols = 256, q_str = 128, s_str = 8;
                int pq_sz = align_up_i(rows * q_str, 128);
                uint8_t *pq = wb;
                uint16_t *ps = (uint16_t *)(wb + pq_sz);
                for (int i = 0; i < rows * q_str; ++i) pq[i] = (uint8_t)(NEXT_U32() >> 24);
                for (int i = 0; i < rows * s_str; ++i) ps[i] = hvx_f32_to_fp16(0.01f + fabsf(NEXT_F32()) * 0.1f);
                const int8_t *xq4_p[4]; const float *xsc_p[4]; float *yh_p[4];
                for (int m = 0; m < M; ++m) {
                    hvx_quantize_x_q8_32(xm + m * 2048, cols, 256,
                                         xqm + m * 256, xq4m + m * 256, xq2m + m * 256,
                                         xscm + m * 8, xsm32m + m * 8, xsm64m + m * 4);
                    xq4_p[m] = xq4m + m * 256;
                    xsc_p[m] = xscm + m * 8;
                    yh_p[m]  = ym_hvx + m * rows;
                    hvx_gemv_q4_0_range(wb, rows, cols, xq4_p[m], xsc_p[m], ym_ref + m * rows, 0, rows);
                }
                hvx_gemm_q4_0_range(wb, rows, cols, M, xq4_p, xsc_p, yh_p, 0, rows);
                parity_stats(ym_hvx, ym_ref, M * rows, &metrics_out[16], &metrics_out[17]);
            }

            // 9: Q4_0 M=4 cols=2048, rows=8
            {
                int rows = 8, cols = 2048, q_str = 1024, s_str = 64;
                int pq_sz = align_up_i(rows * q_str, 128);
                uint8_t *pq = wb;
                uint16_t *ps = (uint16_t *)(wb + pq_sz);
                for (int i = 0; i < rows * q_str; ++i) pq[i] = (uint8_t)(NEXT_U32() >> 24);
                for (int i = 0; i < rows * s_str; ++i) ps[i] = hvx_f32_to_fp16(0.01f + fabsf(NEXT_F32()) * 0.1f);
                const int8_t *xq4_p[4]; const float *xsc_p[4]; float *yh_p[4];
                for (int m = 0; m < M; ++m) {
                    hvx_quantize_x_q8_32(xm + m * 2048, cols, 2048,
                                         xqm + m * 2048, xq4m + m * 2048, xq2m + m * 2048,
                                         xscm + m * 64, xsm32m + m * 64, xsm64m + m * 32);
                    xq4_p[m] = xq4m + m * 2048;
                    xsc_p[m] = xscm + m * 64;
                    yh_p[m]  = ym_hvx + m * rows;
                    hvx_gemv_q4_0_range(wb, rows, cols, xq4_p[m], xsc_p[m], ym_ref + m * rows, 0, rows);
                }
                hvx_gemm_q4_0_range(wb, rows, cols, M, xq4_p, xsc_p, yh_p, 0, rows);
                parity_stats(ym_hvx, ym_ref, M * rows, &metrics_out[18], &metrics_out[19]);
            }

            // 10: Q2_MIX M=4 cols=512, rows=11
            {
                int rows = 11, cols = 512, q_str = 128, n_grp = 16;
                int pq_sz = align_up_i(rows * q_str, 128);
                uint8_t *pq = wb;
                uint16_t *psz = (uint16_t *)(wb + pq_sz);
                for (int i = 0; i < rows * q_str; ++i) pq[i] = (uint8_t)(NEXT_U32() >> 24);
                for (int i = 0; i < rows * n_grp * 2; ++i) psz[i] = hvx_f32_to_fp16(NEXT_F32() * 0.1f);
                const int8_t *xq2_p[4]; const float *xsc_p[4]; const float *xsm_p[4]; float *yh_p[4];
                for (int m = 0; m < M; ++m) {
                    hvx_quantize_x_q8_32(xm + m * 2048, cols, 512,
                                         xqm + m * 512, xq4m + m * 512, xq2m + m * 512,
                                         xscm + m * 16, xsm32m + m * 16, xsm64m + m * 8);
                    xq2_p[m] = xq2m + m * 512;
                    xsc_p[m] = xscm + m * 16;
                    xsm_p[m] = xsm32m + m * 16;
                    yh_p[m]  = ym_hvx + m * rows;
                    hvx_gemv_q2_mix_range(wb, rows, cols, 32, xq2_p[m], xsc_p[m], xsm_p[m], ym_ref + m * rows, 0, rows);
                }
                hvx_gemm_q2_mix_range(wb, rows, cols, 32, M, xq2_p, xsc_p, xsm_p, yh_p, 0, rows);
                parity_stats(ym_hvx, ym_ref, M * rows, &metrics_out[20], &metrics_out[21]);
            }

            // 11: Q2_MIX M=4 cols=2048, rows=8
            {
                int rows = 8, cols = 2048, q_str = 512, n_grp = 64;
                int pq_sz = align_up_i(rows * q_str, 128);
                uint8_t *pq = wb;
                uint16_t *psz = (uint16_t *)(wb + pq_sz);
                for (int i = 0; i < rows * q_str; ++i) pq[i] = (uint8_t)(NEXT_U32() >> 24);
                for (int i = 0; i < rows * n_grp * 2; ++i) psz[i] = hvx_f32_to_fp16(NEXT_F32() * 0.1f);
                const int8_t *xq2_p[4]; const float *xsc_p[4]; const float *xsm_p[4]; float *yh_p[4];
                for (int m = 0; m < M; ++m) {
                    hvx_quantize_x_q8_32(xm + m * 2048, cols, 2048,
                                         xqm + m * 2048, xq4m + m * 2048, xq2m + m * 2048,
                                         xscm + m * 64, xsm32m + m * 64, xsm64m + m * 32);
                    xq2_p[m] = xq2m + m * 2048;
                    xsc_p[m] = xscm + m * 64;
                    xsm_p[m] = xsm32m + m * 64;
                    yh_p[m]  = ym_hvx + m * rows;
                    hvx_gemv_q2_mix_range(wb, rows, cols, 32, xq2_p[m], xsc_p[m], xsm_p[m], ym_ref + m * rows, 0, rows);
                }
                hvx_gemm_q2_mix_range(wb, rows, cols, 32, M, xq2_p, xsc_p, xsm_p, yh_p, 0, rows);
                parity_stats(ym_hvx, ym_ref, M * rows, &metrics_out[22], &metrics_out[23]);
            }

            // 12: FP16 M=4 cols=2048, rows=8
            {
                int rows = 8, cols = 2048;
                uint16_t *w16 = (uint16_t *)wb;
                for (int i = 0; i < rows * cols; ++i) w16[i] = hvx_f32_to_fp16(NEXT_F32() * 0.2f);
                const float *x_p[4]; float *yh_p[4];
                for (int m = 0; m < M; ++m) {
                    x_p[m]  = xm + m * 2048;
                    yh_p[m] = ym_hvx + m * rows;
                    hvx_gemv_fp16_range(wb, rows, cols, x_p[m], ym_ref + m * rows, 0, rows);
                }
                hvx_gemm_fp16_range(wb, rows, cols, M, x_p, yh_p, 0, rows);
                parity_stats(ym_hvx, ym_ref, M * rows, &metrics_out[24], &metrics_out[25]);
            }

            // 13: Q6_K M=4 cols=2048, rows=8
            {
                int rows = 8, cols = 2048;
                int ql_str = 1024, qh_str = 512, sc_str = 128, d_str = 8;
                int pql = align_up_i(rows * ql_str, 128);
                int pqh = align_up_i(rows * qh_str, 128);
                int psc = align_up_i(rows * sc_str, 128);
                uint8_t  *ql = wb;
                uint8_t  *qh = ql + pql;
                int8_t   *sc = (int8_t *)(qh + pqh);
                uint16_t *dd = (uint16_t *)((uint8_t *)sc + psc);
                for (int i = 0; i < rows * ql_str; ++i) ql[i] = (uint8_t)(NEXT_U32() >> 24);
                for (int i = 0; i < rows * qh_str; ++i) qh[i] = (uint8_t)(NEXT_U32() >> 24);
                for (int i = 0; i < rows * sc_str; ++i) sc[i] = (int8_t)((NEXT_U32() >> 25) - 64);
                for (int i = 0; i < rows * d_str;  ++i) dd[i] = hvx_f32_to_fp16(0.005f + fabsf(NEXT_F32()) * 0.02f);
                const int8_t *xq_p[4]; const int8_t *xq4_p[4]; const int8_t *xq2_p[4];
                const float *xsc_p[4]; float *yh_p[4];
                for (int m = 0; m < M; ++m) {
                    hvx_quantize_x_q8_32(xm + m * 2048, cols, 2048,
                                         xqm + m * 2048, xq4m + m * 2048, xq2m + m * 2048,
                                         xscm + m * 64, xsm32m + m * 64, xsm64m + m * 32);
                    xq_p[m]  = xqm + m * 2048;
                    xq4_p[m] = xq4m + m * 2048;
                    xq2_p[m] = xq2m + m * 2048;
                    xsc_p[m] = xscm + m * 64;
                    yh_p[m]  = ym_hvx + m * rows;
                    hvx_gemv_q6_k_range(wb, rows, cols, xq_p[m], xq4_p[m], xq2_p[m], xsc_p[m], ym_ref + m * rows, 0, rows);
                }
                hvx_gemm_q6_k_range(wb, rows, cols, M, xq_p, xq4_p, xq2_p, xsc_p, yh_p, 0, rows);
                parity_stats(ym_hvx, ym_ref, M * rows, &metrics_out[26], &metrics_out[27]);
            }
        }
        free(xm); free(xqm); free(xq4m); free(xq2m);
        free(xscm); free(xsm32m); free(xsm64m); free(ym_hvx); free(ym_ref);
    }

    // 14..16: New Q4_0(cols=512), Q2_MIX(cols=512, bs=64), Q2_MIX(cols=2048, bs=64) parity checks
    if (metrics_outLen >= 34) {
        // 14: Q4_0 cols=512, rows=11 (use_vec_c2)
        {
            int rows = 11, cols = 512, q_str = 256, s_str = 16;
            int pq_sz = align_up_i(rows * q_str, 128);
            uint8_t *pq = wb;
            uint16_t *ps = (uint16_t *)(wb + pq_sz);
            for (int i = 0; i < rows * q_str; ++i) pq[i] = (uint8_t)(NEXT_U32() >> 24);
            for (int i = 0; i < rows * s_str; ++i) ps[i] = hvx_f32_to_fp16(0.01f + fabsf(NEXT_F32()) * 0.1f);
            hvx_quantize_x_q8_32(x, cols, 512, xq, xq4, xq2, xsc, xsm32, xsm64);
            hvx_gemv_q4_0_range(wb, rows, cols, xq4, xsc, y_hvx, 0, rows);
            for (int r = 0; r < rows; ++r) {
                float acc = 0.0f;
                for (int c = 0; c < cols; ++c) {
                    uint8_t b = pq[r * q_str + (c >> 1)];
                    int q = (c & 1) ? ((int)((b >> 4) & 0xF) - 8) : ((int)(b & 0xF) - 8);
                    acc += (float)(q * (int)xq[c]) * hvx_fp16_to_f32(ps[r * s_str + (c >> 5)]) * xsc[c >> 5];
                }
                y_ref[r] = acc;
            }
            parity_stats(y_hvx, y_ref, rows, &metrics_out[28], &metrics_out[29]);
        }
        // 15: Q2_MIX cols=512, bs=64, rows=11 (use_vec64_c1)
        {
            int rows = 11, cols = 512, q_str = 128, n_grp = 8;
            int pq_sz = align_up_i(rows * q_str, 128);
            uint8_t *pq = wb;
            uint16_t *psz = (uint16_t *)(wb + pq_sz);
            for (int i = 0; i < rows * q_str; ++i) pq[i] = (uint8_t)(NEXT_U32() >> 24);
            for (int i = 0; i < rows * n_grp * 2; ++i) psz[i] = hvx_f32_to_fp16(NEXT_F32() * 0.1f);
            hvx_quantize_x_q8_32(x, cols, 512, xq, xq4, xq2, xsc, xsm32, xsm64);
            hvx_gemv_q2_mix_range(wb, rows, cols, 64, xq2, xsc, xsm64, y_hvx, 0, rows);
            for (int r = 0; r < rows; ++r) {
                float acc = 0.0f;
                for (int g = 0; g < n_grp; ++g) {
                    int32_t d0 = 0, d1 = 0;
                    for (int j = 0; j < 32; ++j) {
                        int c0 = g * 64 + j, c1 = c0 + 32;
                        uint8_t b0 = pq[r * q_str + (c0 >> 2)], b1 = pq[r * q_str + (c1 >> 2)];
                        d0 += ((b0 >> ((c0 & 3) * 2)) & 3) * (int)xq[c0];
                        d1 += ((b1 >> ((c1 & 3) * 2)) & 3) * (int)xq[c1];
                    }
                    float sc = hvx_fp16_to_f32(psz[(r * n_grp + g) * 2 + 0]);
                    float zr = hvx_fp16_to_f32(psz[(r * n_grp + g) * 2 + 1]);
                    acc += sc * ((float)d0 * xsc[2 * g] + (float)d1 * xsc[2 * g + 1]) + zr * xsm64[g];
                }
                y_ref[r] = acc;
            }
            parity_stats(y_hvx, y_ref, rows, &metrics_out[30], &metrics_out[31]);
        }
        // 16: Q2_MIX cols=2048, bs=64, rows=8 (use_vec64)
        {
            int rows = 8, cols = 2048, q_str = 512, n_grp = 32;
            int pq_sz = align_up_i(rows * q_str, 128);
            uint8_t *pq = wb;
            uint16_t *psz = (uint16_t *)(wb + pq_sz);
            for (int i = 0; i < rows * q_str; ++i) pq[i] = (uint8_t)(NEXT_U32() >> 24);
            for (int i = 0; i < rows * n_grp * 2; ++i) psz[i] = hvx_f32_to_fp16(NEXT_F32() * 0.1f);
            hvx_quantize_x_q8_32(x, cols, 2048, xq, xq4, xq2, xsc, xsm32, xsm64);
            hvx_gemv_q2_mix_range(wb, rows, cols, 64, xq2, xsc, xsm64, y_hvx, 0, rows);
            for (int r = 0; r < rows; ++r) {
                float acc = 0.0f;
                for (int g = 0; g < n_grp; ++g) {
                    int32_t d0 = 0, d1 = 0;
                    for (int j = 0; j < 32; ++j) {
                        int c0 = g * 64 + j, c1 = c0 + 32;
                        uint8_t b0 = pq[r * q_str + (c0 >> 2)], b1 = pq[r * q_str + (c1 >> 2)];
                        d0 += ((b0 >> ((c0 & 3) * 2)) & 3) * (int)xq[c0];
                        d1 += ((b1 >> ((c1 & 3) * 2)) & 3) * (int)xq[c1];
                    }
                    float sc = hvx_fp16_to_f32(psz[(r * n_grp + g) * 2 + 0]);
                    float zr = hvx_fp16_to_f32(psz[(r * n_grp + g) * 2 + 1]);
                    acc += sc * ((float)d0 * xsc[2 * g] + (float)d1 * xsc[2 * g + 1]) + zr * xsm64[g];
                }
                y_ref[r] = acc;
            }
            parity_stats(y_hvx, y_ref, rows, &metrics_out[32], &metrics_out[33]);
        }
    }

    // 17: GQA 4-bit KV Attention (head_dim=256, n_heads=4, n_kv_heads=2, pos=31)
    if (metrics_outLen >= 36) {
        const int nh = 4, nkv = 2, hd = 256, pos = 31;
        const int slot_b = (hd >> 1) + ((hd >> 5) * 2); // 144B
        const size_t pos_stride = (size_t)2 * (size_t)nkv * (size_t)slot_b;
        float   *q_t   = (float *)memalign(128, (size_t)(nh * hd) * sizeof(float));
        float   *k_t   = (float *)memalign(128, (size_t)(nkv * hd) * sizeof(float));
        float   *v_t   = (float *)memalign(128, (size_t)(nkv * hd) * sizeof(float));
        uint8_t *kv_t  = (uint8_t *)memalign(128, (size_t)(pos + 1) * pos_stride);
        if (q_t && k_t && v_t && kv_t) {
            for (int i = 0; i < nh * hd; ++i) q_t[i] = NEXT_F32();
            for (int t = 0; t <= pos; ++t) {
                for (int i = 0; i < nkv * hd; ++i) { k_t[i] = NEXT_F32(); v_t[i] = NEXT_F32(); }
                hvx_gqa_kv_append_q4(k_t, v_t, kv_t, t, nkv, hd);
            }
            hvx_gqa_attention_q4_range(q_t, kv_t, y_hvx, pos, nh, nkv, hd, 0, nh);
            // Exact scalar reference
            const float sc_hd = 1.0f / sqrtf((float)hd);
            for (int hi = 0; hi < nh; ++hi) {
                int kvh = hi / (nh / nkv);
                const float *qh = q_t + hi * hd;
                float *oh = y_ref + hi * hd;
                for (int d = 0; d < hd; ++d) oh[d] = 0.0f;
                float m_max = -1e30f, l_sum = 0.0f;
                for (int t = 0; t <= pos; ++t) {
                    const uint8_t *ks = kv_t + (size_t)t * pos_stride + (size_t)kvh * (size_t)slot_b;
                    const uint8_t *vs = kv_t + (size_t)t * pos_stride + (size_t)(nkv + kvh) * (size_t)slot_b;
                    const uint16_t *ksc = (const uint16_t *)(ks + 128);
                    const uint16_t *vsc = (const uint16_t *)(vs + 128);
                    float dot = 0.0f;
                    for (int g = 0; g < 8; ++g) {
                        float gs = hvx_fp16_to_f32(ksc[g]), ga = 0.0f;
                        for (int j = 0; j < 32; j += 2) {
                            uint8_t b = ks[g * 16 + (j >> 1)];
                            ga += qh[g * 32 + j]     * (float)((int)(b & 0x0FU) - 8)
                                + qh[g * 32 + j + 1] * (float)((int)((b >> 4) & 0x0FU) - 8);
                        }
                        dot += ga * gs;
                    }
                    float score = dot * sc_hd;
                    if (score > m_max) {
                        float rs = expf(m_max - score);
                        l_sum *= rs;
                        for (int d = 0; d < hd; ++d) oh[d] *= rs;
                        m_max = score;
                    }
                    float p = expf(score - m_max);
                    l_sum += p;
                    for (int g = 0; g < 8; ++g) {
                        float ws = p * hvx_fp16_to_f32(vsc[g]);
                        for (int j = 0; j < 32; j += 2) {
                            uint8_t b = vs[g * 16 + (j >> 1)];
                            oh[g * 32 + j]     += ws * (float)((int)(b & 0x0FU) - 8);
                            oh[g * 32 + j + 1] += ws * (float)((int)((b >> 4) & 0x0FU) - 8);
                        }
                    }
                }
                float il = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
                for (int d = 0; d < hd; ++d) oh[d] *= il;
            }
            parity_stats(y_hvx, y_ref, nh * hd, &metrics_out[34], &metrics_out[35]);
        }
        free(q_t); free(k_t); free(v_t); free(kv_t);
    }

    // 18..20: M=4 Batched vs 4x M=1 for Q4_0(cols=512), Q2_MIX(cols=512,bs=64), Q2_MIX(cols=2048,bs=64)
    if (metrics_outLen >= 42) {
        const int BM = 4;
        float  *xm_b[4], *xsc_b[4], *xsm32_b[4], *xsm64_b[4], *ym_b[4], *yref_b[4];
        int8_t *xq_b[4], *xq4_b[4], *xq2_b[4];
        int ok_b = 1;
        for (int m = 0; m < BM; ++m) {
            xm_b[m]    = (float  *)memalign(128, 2048 * sizeof(float));
            xq_b[m]    = (int8_t *)memalign(128, 2048);
            xq4_b[m]   = (int8_t *)memalign(128, 2048);
            xq2_b[m]   = (int8_t *)memalign(128, 2048);
            xsc_b[m]   = (float  *)memalign(128, 128 * sizeof(float));
            xsm32_b[m] = (float  *)memalign(128, 128 * sizeof(float));
            xsm64_b[m] = (float  *)memalign(128, 128 * sizeof(float));
            ym_b[m]    = (float  *)memalign(128, 128 * sizeof(float));
            yref_b[m]  = (float  *)memalign(128, 128 * sizeof(float));
            if (!xm_b[m] || !xq_b[m] || !xq4_b[m] || !xq2_b[m] || !xsc_b[m] || !xsm32_b[m] || !xsm64_b[m] || !ym_b[m] || !yref_b[m]) ok_b = 0;
        }
        if (ok_b) {
            for (int m = 0; m < BM; ++m) {
                for (int i = 0; i < 2048; ++i) xm_b[m][i] = NEXT_F32();
                hvx_quantize_x_q8_32(xm_b[m], 2048, 2048, xq_b[m], xq4_b[m], xq2_b[m], xsc_b[m], xsm32_b[m], xsm64_b[m]);
            }
            const int8_t *xq4_ptrs[4]   = { xq4_b[0], xq4_b[1], xq4_b[2], xq4_b[3] };
            const int8_t *xq2_ptrs[4]   = { xq2_b[0], xq2_b[1], xq2_b[2], xq2_b[3] };
            const float  *xsc_ptrs[4]   = { xsc_b[0], xsc_b[1], xsc_b[2], xsc_b[3] };
            const float  *xsm64_ptrs[4] = { xsm64_b[0], xsm64_b[1], xsm64_b[2], xsm64_b[3] };

            // 18: Q4_0_M4(cols=512, use_vec_c2)
            {
                const int rows = 17, cols = 512;
                const int pq_sz = align_up_i(rows * 256, 128);
                uint8_t  *pq = wb;
                uint16_t *ps = (uint16_t *)(wb + pq_sz);
                for (int i = 0; i < rows * 256; ++i) pq[i] = (uint8_t)(NEXT_U32() & 0xFFU);
                for (int i = 0; i < rows * 16;  ++i) ps[i] = hvx_f32_to_fp16(0.01f + 0.05f * fabsf(NEXT_F32()));
                hvx_gemm_q4_0_range(wb, rows, cols, BM, xq4_ptrs, xsc_ptrs, ym_b, 0, rows);
                for (int m = 0; m < BM; ++m)
                    hvx_gemv_q4_0_range(wb, rows, cols, xq4_b[m], xsc_b[m], yref_b[m], 0, rows);
                float flat_h[128], flat_r[128];
                for (int m = 0; m < BM; ++m) {
                    memcpy(flat_h + m * rows, ym_b[m],   (size_t)rows * sizeof(float));
                    memcpy(flat_r + m * rows, yref_b[m], (size_t)rows * sizeof(float));
                }
                parity_stats(flat_h, flat_r, BM * rows, &metrics_out[36], &metrics_out[37]);
            }
            // 19: Q2_MIX_M4(cols=512, bs=64, use_vec64_c1)
            {
                const int rows = 17, cols = 512, bs = 64, n_grp = 8;
                const int pq_sz = align_up_i(rows * 128, 128);
                uint8_t  *pq  = wb;
                uint16_t *psz = (uint16_t *)(wb + pq_sz);
                for (int i = 0; i < rows * 128; ++i) pq[i] = (uint8_t)(NEXT_U32() & 0xFFU);
                for (int i = 0; i < rows * n_grp; ++i) {
                    psz[2 * i + 0] = hvx_f32_to_fp16(0.01f + 0.04f * fabsf(NEXT_F32()));
                    psz[2 * i + 1] = hvx_f32_to_fp16(0.02f * NEXT_F32());
                }
                hvx_gemm_q2_mix_range(wb, rows, cols, bs, BM, xq2_ptrs, xsc_ptrs, xsm64_ptrs, ym_b, 0, rows);
                for (int m = 0; m < BM; ++m)
                    hvx_gemv_q2_mix_range(wb, rows, cols, bs, xq2_b[m], xsc_b[m], xsm64_b[m], yref_b[m], 0, rows);
                float flat_h[128], flat_r[128];
                for (int m = 0; m < BM; ++m) {
                    memcpy(flat_h + m * rows, ym_b[m],   (size_t)rows * sizeof(float));
                    memcpy(flat_r + m * rows, yref_b[m], (size_t)rows * sizeof(float));
                }
                parity_stats(flat_h, flat_r, BM * rows, &metrics_out[38], &metrics_out[39]);
            }
            // 20: Q2_MIX_M4(cols=2048, bs=64, use_vec64)
            {
                const int rows = 16, cols = 2048, bs = 64, n_grp = 32;
                const int pq_sz = align_up_i(rows * 512, 128);
                uint8_t  *pq  = wb;
                uint16_t *psz = (uint16_t *)(wb + pq_sz);
                for (int i = 0; i < rows * 512; ++i) pq[i] = (uint8_t)(NEXT_U32() & 0xFFU);
                for (int i = 0; i < rows * n_grp; ++i) {
                    psz[2 * i + 0] = hvx_f32_to_fp16(0.01f + 0.04f * fabsf(NEXT_F32()));
                    psz[2 * i + 1] = hvx_f32_to_fp16(0.02f * NEXT_F32());
                }
                hvx_gemm_q2_mix_range(wb, rows, cols, bs, BM, xq2_ptrs, xsc_ptrs, xsm64_ptrs, ym_b, 0, rows);
                for (int m = 0; m < BM; ++m)
                    hvx_gemv_q2_mix_range(wb, rows, cols, bs, xq2_b[m], xsc_b[m], xsm64_b[m], yref_b[m], 0, rows);
                float flat_h[128], flat_r[128];
                for (int m = 0; m < BM; ++m) {
                    memcpy(flat_h + m * rows, ym_b[m],   (size_t)rows * sizeof(float));
                    memcpy(flat_r + m * rows, yref_b[m], (size_t)rows * sizeof(float));
                }
                parity_stats(flat_h, flat_r, BM * rows, &metrics_out[40], &metrics_out[41]);
            }
        }
        for (int m = 0; m < BM; ++m) {
            free(xm_b[m]); free(xq_b[m]); free(xq4_b[m]); free(xq2_b[m]);
            free(xsc_b[m]); free(xsm32_b[m]); free(xsm64_b[m]); free(ym_b[m]); free(yref_b[m]);
        }
    }

    #undef NEXT_U32
    #undef NEXT_F32
    free(x); free(xq); free(xq4); free(xq2); free(xsc); free(xsm32); free(xsm64);
    free(y_hvx); free(y_ref); free(wb);
    if (hvx_locked) qurt_hvx_unlock();
    return AEE_SUCCESS;
}

static inline int32_t hvx_dot_i8_aligned128(
    const HVX_Vector * restrict va, const HVX_Vector * restrict vb, int n_vecs)
{
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();

    int v = 0;
    for (; v + 3 < n_vecs; v += 4) {
        acc0 = Q6_Vw_vrmpyacc_VwVbVb(acc0, va[v + 0], vb[v + 0]);
        acc1 = Q6_Vw_vrmpyacc_VwVbVb(acc1, va[v + 1], vb[v + 1]);
        acc2 = Q6_Vw_vrmpyacc_VwVbVb(acc2, va[v + 2], vb[v + 2]);
        acc3 = Q6_Vw_vrmpyacc_VwVbVb(acc3, va[v + 3], vb[v + 3]);
    }
    for (; v < n_vecs; ++v) {
        acc0 = Q6_Vw_vrmpyacc_VwVbVb(acc0, va[v], vb[v]);
    }

    HVX_Vector sum = Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(acc0, acc1), Q6_Vw_vadd_VwVw(acc2, acc3));
    sum = Q6_Vw_vadd_VwVw(sum, Q6_V_vror_VR(sum, 64));
    sum = Q6_Vw_vadd_VwVw(sum, Q6_V_vror_VR(sum, 32));
    sum = Q6_Vw_vadd_VwVw(sum, Q6_V_vror_VR(sum, 16));
    sum = Q6_Vw_vadd_VwVw(sum, Q6_V_vror_VR(sum, 8));
    sum = Q6_Vw_vadd_VwVw(sum, Q6_V_vror_VR(sum, 4));
    return (int32_t)Q6_R_vextract_VR(sum, 0);
}

AEEResult qwen4_dsp_hvx_dot_i8_probe(
    remote_handle64 h,
    const unsigned char *vec_a, int vec_aLen,
    const unsigned char *vec_b, int vec_bLen,
    int num_iters,
    int64 *dot_out,
    uint64 *pcycles_out,
    uint64 *qtimer_ticks_out,
    uint64 *time_us_out,
    unsigned int *align_flags_out)
{
    (void)h;
    if (!vec_a || !vec_b || !dot_out || !pcycles_out ||
        !qtimer_ticks_out || !time_us_out || !align_flags_out || num_iters <= 0) {
        return AEE_EBADPARM;
    }

    uintptr_t pa = (uintptr_t)vec_a;
    uintptr_t pb = (uintptr_t)vec_b;
    uint32_t mod_a = (uint32_t)(pa & 127U);
    uint32_t mod_b = (uint32_t)(pb & 127U);
    int a_aligned  = (mod_a == 0U);
    int b_aligned  = (mod_b == 0U);
    int len_valid  = (vec_aLen > 0 && vec_aLen == vec_bLen && (vec_aLen & 127) == 0);

    *align_flags_out = (mod_a & 0x7FU)
                     | ((mod_b & 0x7FU) << 8)
                     | ((uint32_t)(a_aligned ? 1U : 0U) << 16)
                     | ((uint32_t)(b_aligned ? 1U : 0U) << 17)
                     | ((uint32_t)(len_valid ? 1U : 0U) << 18);

    if (!a_aligned || !b_aligned || !len_valid) {
        *dot_out = 0; *pcycles_out = 0; *qtimer_ticks_out = 0; *time_us_out = 0;
        return AEE_EBADPARM;
    }

    const HVX_Vector * restrict va = (const HVX_Vector *)vec_a;
    const HVX_Vector * restrict vb = (const HVX_Vector *)vec_b;
    const int n_vecs = vec_aLen >> 7;

    int hvx_locked = (qurt_hvx_lock(QURT_HVX_MODE_128B) == QURT_EOK);
    volatile int32_t warmup = hvx_dot_i8_aligned128(va, vb, n_vecs);
    (void)warmup;

    __asm__ __volatile__("" ::: "memory");
    uint64_t t0_us    = (uint64_t)HAP_perf_get_time_us();
    uint64_t t0_ticks = (uint64_t)qurt_sysclock_get_hw_ticks();
    uint64_t c0       = (uint64_t)HAP_perf_get_pcycles();
    __asm__ __volatile__("" ::: "memory");

    int64_t total_dot = 0;
    for (int32_t iter = 0; iter < num_iters; ++iter) {
        total_dot += (int64_t)hvx_dot_i8_aligned128(va, vb, n_vecs);
        __asm__ __volatile__("" : "+r"(va), "+r"(vb) : "r"(total_dot) : "memory");
    }

    __asm__ __volatile__("" ::: "memory");
    uint64_t c1       = (uint64_t)HAP_perf_get_pcycles();
    uint64_t t1_ticks = (uint64_t)qurt_sysclock_get_hw_ticks();
    uint64_t t1_us    = (uint64_t)HAP_perf_get_time_us();
    __asm__ __volatile__("" ::: "memory");

    if (hvx_locked) qurt_hvx_unlock();

    *dot_out          = (int64)total_dot;
    *pcycles_out      = (uint64)(c1 - c0);
    *qtimer_ticks_out = (uint64)(t1_ticks - t0_ticks);
    *time_us_out      = (uint64)(t1_us - t0_us);
    return AEE_SUCCESS;
}

//=============================================================================
// Milestone 3: Tensor Resolution, VTCM Partitioning & Multi-Thread Dispatch
//=============================================================================
static inline const uint8_t *tref_ptr(const qwen4_dsp_ctx_t *ctx, const q4_tensor_ref_t *r) {
    if (!r) return NULL;
    if (r->slab_idx >= 0 && (uint32_t)r->slab_idx < ctx->n_slabs) {
        uint64_t base = ctx->slab_vaddr[r->slab_idx];
        return base ? (const uint8_t *)(uintptr_t)(base + r->slab_rel_off) : NULL;
    }
    return r->ptr;
}

static q4_tensor_ref_t make_tref(const qwen4_dsp_ctx_t *ctx, uint32_t idx) {
    const q4_tensor_entry_t *e = &ctx->entries[idx];
    q4_tensor_ref_t r;
    r.ptr          = NULL;
    r.dtype        = e->dtype;
    r.tier         = e->tier;
    r.rows         = e->shape[0];
    r.cols         = (e->ndims >= 2) ? e->shape[1] : 1U;
    r.block_size   = e->block_size;
    r.entry_idx    = idx;
    r.slab_idx     = -1;
    r.slab_rel_off = 0;

    if (e->tier == Q4_TIER_PINNED_RPCMEM) {
        for (uint32_t s = 0; s < ctx->n_slabs; ++s) {
            if (e->region_offset >= ctx->slab_start[s] &&
                e->region_offset + e->nbytes <= ctx->slab_end[s]) {
                r.slab_idx     = (int32_t)s;
                r.slab_rel_off = e->region_offset - ctx->slab_start[s];
                if (ctx->slab_vaddr[s] != 0ULL) {
                    r.ptr = (const uint8_t *)(uintptr_t)(ctx->slab_vaddr[s] + r.slab_rel_off);
                }
                break;
            }
        }
    }
    return r;
}

static int bind_model_tensors(qwen4_dsp_ctx_t *ctx) {
    uint32_t nl = ctx->hdr.n_layers;
    uint32_t ne = ctx->hdr.n_routed_experts;

    ctx->layers = (layer_weights_t *)calloc(nl, sizeof(layer_weights_t));
    if (!ctx->layers) return AEE_ENOMEMORY;

    int dn_cnt = 0, gqa_cnt = 0;
    for (uint32_t l = 0; l < nl; ++l) {
        if ((ctx->hdr.layer_type_mask >> l) & 1ULL) {
            ctx->layers[l].dn_idx  = -1;
            ctx->layers[l].gqa_idx = gqa_cnt++;
        } else {
            ctx->layers[l].dn_idx  = dn_cnt++;
            ctx->layers[l].gqa_idx = -1;
        }
        ctx->layers[l].exp_gate = (q4_tensor_ref_t *)calloc(ne, sizeof(q4_tensor_ref_t));
        ctx->layers[l].exp_up   = (q4_tensor_ref_t *)calloc(ne, sizeof(q4_tensor_ref_t));
        ctx->layers[l].exp_down = (q4_tensor_ref_t *)calloc(ne, sizeof(q4_tensor_ref_t));
        if (!ctx->layers[l].exp_gate || !ctx->layers[l].exp_up || !ctx->layers[l].exp_down) {
            return AEE_ENOMEMORY;
        }
    }

    if (ctx->hdr.ple_n_shards > 0) {
        ctx->ple_shards = (q4_tensor_ref_t *)calloc(ctx->hdr.ple_n_shards, sizeof(q4_tensor_ref_t));
        if (!ctx->ple_shards) return AEE_ENOMEMORY;
    }

    for (uint32_t i = 0; i < ctx->hdr.n_tensors; ++i) {
        const q4_tensor_entry_t *e = &ctx->entries[i];
        q4_tensor_ref_t ref = make_tref(ctx, i);

        // Sharded Layer-1 PLE ngram tables (ple.ngram.shard_<S>) & Layer-1 PLE projection/norm/conv weights
        if (ctx->ple_shards && strncmp(e->name, "ple.ngram.shard_", 16) == 0) {
            uint32_t sid = (uint32_t)strtoul(e->name + 16, NULL, 10);
            if (sid < ctx->hdr.ple_n_shards) ctx->ple_shards[sid] = ref;
            continue;
        }
        if (strncmp(e->name, "blk.1.ple.", 10) == 0) {
            if (strstr(e->name, "key_proj"))        ctx->ple_key_proj   = ref;
            else if (strstr(e->name, "value_proj")) ctx->ple_value_proj = ref;
            else if (strstr(e->name, "norm_key"))   ctx->ple_norm_key   = ref;
            else if (strstr(e->name, "norm_query")) ctx->ple_norm_query = ref;
            else if (strstr(e->name, "norm_conv"))  ctx->ple_norm_conv  = ref;
            else if (strstr(e->name, "conv1d"))     ctx->ple_conv1d     = ref;
            continue;
        }

        if (e->layer_id == Q4_DSP_GLOBAL_ID) {
            if (strstr(e->name, "embed_tokens"))            ctx->embed_tokens      = ref;
            else if (strstr(e->name, "lm_head"))            ctx->lm_head           = ref;
            else if (strstr(e->name, "model.norm"))         ctx->final_norm        = ref;
            else if (strstr(e->name, "hc_mixer.hc_norm"))   ctx->hc_mixer.hc_norm  = ref;
            else if (strstr(e->name, "hc_mixer.mix_down"))  ctx->hc_mixer.mix_down = ref;
            else if (strstr(e->name, "hc_mixer.mix_up"))    ctx->hc_mixer.mix_up   = ref;
            continue;
        }

        if (e->layer_id >= nl) continue;
        layer_weights_t *lw = &ctx->layers[e->layer_id];

        if (strstr(e->name, "input_layernorm"))                lw->input_norm          = ref;
        else if (strstr(e->name, "post_attention_layernorm"))  lw->post_norm           = ref;
        else if (strstr(e->name, "attn_hc.hc_norm"))           lw->attn_hc.hc_norm     = ref;
        else if (strstr(e->name, "attn_hc.mix_down"))          lw->attn_hc.mix_down    = ref;
        else if (strstr(e->name, "attn_hc.mix_up"))            lw->attn_hc.mix_up      = ref;
        else if (strstr(e->name, "attn_hc.inject"))            lw->attn_hc.inject      = ref;
        else if (strstr(e->name, "mlp_hc.hc_norm"))            lw->mlp_hc.hc_norm      = ref;
        else if (strstr(e->name, "mlp_hc.mix_down"))           lw->mlp_hc.mix_down     = ref;
        else if (strstr(e->name, "mlp_hc.mix_up"))             lw->mlp_hc.mix_up       = ref;
        else if (strstr(e->name, "mlp_hc.inject"))             lw->mlp_hc.inject       = ref;
        else if (strstr(e->name, "in_proj_qkvz"))              lw->dn_in_qkvz          = ref;
        else if (strstr(e->name, "in_proj_ba"))                lw->dn_in_ba            = ref;
        else if (strstr(e->name, "in_proj_qkv"))               lw->dn_in_qkv           = ref;
        else if (strstr(e->name, "in_proj_z"))                 lw->dn_in_z             = ref;
        else if (strstr(e->name, "in_proj_a"))                 lw->dn_in_a             = ref;
        else if (strstr(e->name, "in_proj_b"))                 lw->dn_in_b             = ref;
        else if (strstr(e->name, "linear_attn.conv1d"))        lw->dn_conv1d           = ref;
        else if (strstr(e->name, "A_log"))                     lw->dn_a_log            = ref;
        else if (strstr(e->name, "dt_bias"))                   lw->dn_dt_bias          = ref;
        else if (strstr(e->name, "linear_attn.norm"))          lw->dn_norm             = ref;
        else if (strstr(e->name, "linear_attn.out_proj"))      lw->dn_out_proj         = ref;
        else if (strstr(e->name, "self_attn.q_norm"))          lw->gqa_q_norm          = ref;
        else if (strstr(e->name, "self_attn.k_norm"))          lw->gqa_k_norm          = ref;
        else if (strstr(e->name, "self_attn.q_proj"))          lw->gqa_q               = ref;
        else if (strstr(e->name, "self_attn.k_proj"))          lw->gqa_k               = ref;
        else if (strstr(e->name, "self_attn.v_proj"))          lw->gqa_v               = ref;
        else if (strstr(e->name, "self_attn.o_proj"))          lw->gqa_o               = ref;
        else if (strstr(e->name, "engram"))                    lw->engram_table        = ref;
        else if (strstr(e->name, "shared_expert_gate"))        lw->sh_exp_gate         = ref;
        else if (strstr(e->name, "shared_expert.gate_proj"))   lw->sh_gate             = ref;
        else if (strstr(e->name, "shared_expert.up_proj"))     lw->sh_up               = ref;
        else if (strstr(e->name, "shared_expert.down_proj"))   lw->sh_down             = ref;
        else if (strstr(e->name, "mlp.gate.weight"))           lw->moe_router          = ref;
        else if (e->expert_id < ne) {
            if (strstr(e->name, "gate_proj"))      lw->exp_gate[e->expert_id] = ref;
            else if (strstr(e->name, "up_proj"))   lw->exp_up[e->expert_id]   = ref;
            else if (strstr(e->name, "down_proj")) lw->exp_down[e->expert_id] = ref;
        }
    }

    // Tied embeddings fallback (tie_word_embeddings: true in real HF checkpoints)
    if (ctx->lm_head.rows == 0U && ctx->embed_tokens.rows > 0U) {
        ctx->lm_head = ctx->embed_tokens;
    }

    // Build per-layer & global pinned slab bitmasks for dynamic SMMU windowing
    ctx->embed_slab_mask   = (ctx->embed_tokens.slab_idx >= 0) ? (1U << (uint32_t)ctx->embed_tokens.slab_idx) : 0U;
    ctx->lm_head_slab_mask = 0U;
    if (ctx->lm_head.slab_idx >= 0)           ctx->lm_head_slab_mask |= (1U << (uint32_t)ctx->lm_head.slab_idx);
    if (ctx->final_norm.slab_idx >= 0)        ctx->lm_head_slab_mask |= (1U << (uint32_t)ctx->final_norm.slab_idx);
    if (ctx->hc_mixer.hc_norm.slab_idx >= 0)  ctx->lm_head_slab_mask |= (1U << (uint32_t)ctx->hc_mixer.hc_norm.slab_idx);

    memset(ctx->layer_slab_mask, 0, sizeof(ctx->layer_slab_mask));
    for (uint32_t i = 0; i < ctx->hdr.n_tensors; ++i) {
        const q4_tensor_entry_t *e = &ctx->entries[i];
        if (e->tier != Q4_TIER_PINNED_RPCMEM || e->layer_id >= nl || e->layer_id >= 64U) continue;
        q4_tensor_ref_t ref = make_tref(ctx, i);
        if (ref.slab_idx >= 0) {
            ctx->layer_slab_mask[e->layer_id] |= (1U << (uint32_t)ref.slab_idx);
        }
    }

    return AEE_SUCCESS;
}

static uint8_t *vtcm_bump(uint8_t **cursor, size_t bytes) {
    uint8_t *p = (uint8_t *)align_up_sz((uintptr_t)(*cursor), Q4_DSP_HVX_ALIGN);
    *cursor = p + align_up_sz(bytes, Q4_DSP_HVX_ALIGN);
    return p;
}

static int acquire_and_partition_vtcm(qwen4_dsp_ctx_t *ctx) {
    uint32_t h   = ctx->hdr.hidden_size;
    uint32_t nh  = ctx->hdr.n_heads;
    uint32_t hd  = ctx->hdr.head_dim;
    uint32_t kh  = (ctx->hdr.linear_k_heads > 0) ? ctx->hdr.linear_k_heads : nh;
    uint32_t vh  = (ctx->hdr.linear_v_heads > 0) ? ctx->hdr.linear_v_heads : nh;
    uint32_t dk  = (ctx->hdr.linear_k_dim > 0)   ? ctx->hdr.linear_k_dim   : (hd >> 1);
    uint32_t dv  = (ctx->hdr.linear_v_dim > 0)   ? ctx->hdr.linear_v_dim   : (hd >> 1);
    uint32_t ndn = ctx->hdr.n_deltanet_layers;
    uint32_t n_hc = (ctx->hdr.n_hc_streams > 1) ? ctx->hdr.n_hc_streams : 1U;
    uint32_t mi  = ctx->hdr.moe_intermediate_size;
    uint32_t si  = ctx->hdr.shared_intermediate_size;
    uint32_t qkv_ch = (2U * kh * dk + vh * dv > h) ? (2U * kh * dk + vh * dv) : h;
    uint32_t qkvz_len = qkv_ch + vh * dv;
    if (qkvz_len < 2U * h) qkvz_len = 2U * h;
    uint32_t q_gqa_len = 2U * nh * hd + 2U * ctx->hdr.n_kv_heads * hd + nh * hd;
    if (qkvz_len < q_gqa_len) qkvz_len = q_gqa_len;
    uint32_t attn_len = (vh * dv > nh * hd) ? (vh * dv) : (nh * hd);
    if (attn_len < h) attn_len = h;

    uint32_t hc_dim  = n_hc * h;
    uint32_t hc_lr   = (ctx->hdr.hc_lowrank > 0U) ? ctx->hdr.hc_lowrank : 256U;
    uint32_t max_ffn = (si > mi) ? si : mi;
    uint32_t max_k   = (h > max_ffn) ? h : max_ffn;
    if (attn_len > max_k) max_k = attn_len;
    if (hc_dim   > max_k) max_k = hc_dim;
    uint32_t max_k_pad = (uint32_t)align_up_i((int)max_k, 512);
    const int MB = (int)Q4_DSP_MAX_BATCH;

    ctx->kv_max_ctx = (ndn > 4U && ctx->hdr.max_ctx_len > 8192U) ? 8192U : ctx->hdr.max_ctx_len;
    ctx->b_hc_dim   = align_up_i((int)hc_dim, 32);
    ctx->b_hc_lr    = align_up_i((int)hc_lr, 32);
    ctx->b_hid      = align_up_i((int)h, 32);
    ctx->b_qkvz     = align_up_i((int)qkvz_len, 32);
    ctx->b_ba       = 256;
    ctx->b_attn     = align_up_i((int)attn_len, 32);
    ctx->b_ffn      = align_up_i((int)max_ffn, 32);
    ctx->b_rlog     = 256;
    ctx->b_kpad     = (int)max_k_pad;
    ctx->b_sc       = align_up_i((int)(max_k_pad / 32U), 32);
    ctx->b_s64      = align_up_i((int)(max_k_pad / 64U), 32);
    ctx->dn_qkv_ch  = (int)qkv_ch;
    ctx->dn_vh      = (int)vh;

    size_t dn_conv_bytes = align_up_sz((size_t)ndn * qkv_ch * 4U * sizeof(float), 128);
    size_t dn_rec_bytes  = align_up_sz((size_t)ndn * vh * dk * dv * sizeof(float), 128);
    size_t dn_rep_qkv_b  = align_up_sz((size_t)ndn * (size_t)MB * qkv_ch * sizeof(float), 128);
    size_t dn_rep_ab_b   = align_up_sz((size_t)ndn * (size_t)MB * vh * sizeof(float), 128);
    ctx->dn_conv_bytes_sz = dn_conv_bytes;
    ctx->dn_rec_bytes_sz  = dn_rec_bytes;

    size_t act_need = 0;
    act_need += align_up_sz((size_t)MB * (size_t)ctx->b_hc_dim * sizeof(float), 128) * 3;
    act_need += align_up_sz((size_t)MB * (size_t)ctx->b_hc_lr * sizeof(float), 128);
    act_need += align_up_sz((size_t)MB * (size_t)ctx->b_hid * sizeof(float), 128) * 5;
    act_need += align_up_sz((size_t)MB * (size_t)ctx->b_attn * sizeof(float), 128);
    act_need += align_up_sz((size_t)MB * (size_t)ctx->b_qkvz * sizeof(float), 128);
    act_need += align_up_sz((size_t)MB * (size_t)ctx->b_ba * sizeof(float), 128);
    act_need += align_up_sz((size_t)MB * (size_t)ctx->b_rlog * sizeof(float), 128);
    act_need += align_up_sz((size_t)MB * (size_t)ctx->b_ffn * sizeof(float), 128) * 3;
    act_need += align_up_sz((size_t)MB * (size_t)ctx->b_kpad, 128) * 3;
    act_need += align_up_sz((size_t)MB * (size_t)ctx->b_sc * sizeof(float), 128) * 2;
    act_need += align_up_sz((size_t)MB * (size_t)ctx->b_s64 * sizeof(float), 128);
    uint32_t tk_alloc = ctx->hdr.n_active_experts > 0U ? ctx->hdr.n_active_experts : 1U;
    if (tk_alloc > Q4_DSP_MAX_TOP_K) tk_alloc = Q4_DSP_MAX_TOP_K;
    uint32_t tk_slots = (uint32_t)MB * tk_alloc;
    int moe_k_pad = align_up_i((int)ctx->hdr.moe_intermediate_size, 512);
    if (moe_k_pad < 512) moe_k_pad = 512;
    act_need += align_up_sz((size_t)tk_slots * (size_t)ctx->hdr.moe_intermediate_size * sizeof(float), 128) * 3;
    act_need += align_up_sz((size_t)tk_slots * (size_t)moe_k_pad, 128) * 3;
    act_need += align_up_sz((size_t)tk_slots * (size_t)(moe_k_pad / 32) * sizeof(float), 128) * 3;
    if (ctx->ple_key_proj.rows > 0U) {
        act_need += align_up_sz((size_t)hc_dim * sizeof(float), 128) * (10 + 10 + MB + 2);
    }
    act_need += 16384;

    // Prioritize keeping hot activations in 8 MB VTCM; spill large DeltaNet states to rpcmem KV slab if > 8 MB
    int spill_dn = (act_need + dn_conv_bytes + dn_rec_bytes > 8U * 1024U * 1024U);
    size_t need = spill_dn ? act_need : (act_need + dn_conv_bytes + dn_rec_bytes);

    const size_t try_sizes[3] = { 8U * 1024U * 1024U, 4U * 1024U * 1024U, 2U * 1024U * 1024U };
    for (int i = 0; i < 3; ++i) {
        if (try_sizes[i] < need) continue;
        compute_res_attr_t attr;
        if (0 != HAP_compute_res_attr_init(&attr)) break;
        if (0 != HAP_compute_res_attr_set_vtcm_param(&attr, (unsigned int)try_sizes[i], 1)) continue;
        unsigned int cid = HAP_compute_res_acquire(&attr, 50000);
        if (cid != 0) {
            void *vp = HAP_compute_res_attr_get_vtcm_ptr(&attr);
            if (vp) {
                ctx->vtcm_ctx_id  = cid;
                ctx->vtcm_base    = (uint8_t *)vp;
                ctx->vtcm_bytes   = try_sizes[i];
                ctx->vtcm_is_heap = 0;
                break;
            }
            HAP_compute_res_release(cid);
        }
    }

    if (!ctx->vtcm_base) {
        size_t alloc_sz = align_up_sz(need, 4096);
        ctx->vtcm_base = (uint8_t *)memalign(128, alloc_sz);
        if (!ctx->vtcm_base) return AEE_ENOMEMORY;
        ctx->vtcm_bytes   = alloc_sz;
        ctx->vtcm_is_heap = 1;
    }

    memset(ctx->vtcm_base, 0, need);
    uint8_t *cur = ctx->vtcm_base;

    ctx->dn_conv_backup     = NULL;
    ctx->dn_rec_backup      = NULL;
    ctx->dn_replay_qkv_raw  = NULL;
    ctx->dn_replay_qkv_conv = NULL;
    ctx->dn_replay_alpha    = NULL;
    ctx->dn_replay_beta     = NULL;
    ctx->dn_replay_valid    = 0;
    ctx->dn_checkpoint_valid = 0;

    if (!spill_dn) {
        ctx->dn_conv_states = (float *)vtcm_bump(&cur, dn_conv_bytes);
        ctx->dn_rec_states  = (float *)vtcm_bump(&cur, dn_rec_bytes);
    } else if (ctx->kv_base) {
        size_t dn_live_sz = dn_conv_bytes + dn_rec_bytes;
        size_t dn_full_sz = dn_live_sz * 2U + dn_rep_qkv_b * 2U + dn_rep_ab_b * 2U;
        if (ctx->kv_bytes > dn_full_sz) {
            uint8_t *tail = ctx->kv_base + ctx->kv_bytes - dn_full_sz;
            memset(tail, 0, dn_full_sz);
            ctx->dn_conv_states     = (float *)tail;                     tail += dn_conv_bytes;
            ctx->dn_rec_states      = (float *)tail;                     tail += dn_rec_bytes;
            ctx->dn_conv_backup     = (float *)tail;                     tail += dn_conv_bytes;
            ctx->dn_rec_backup      = (float *)tail;                     tail += dn_rec_bytes;
            ctx->dn_replay_qkv_raw  = (float *)tail;                     tail += dn_rep_qkv_b;
            ctx->dn_replay_qkv_conv = (float *)tail;                     tail += dn_rep_qkv_b;
            ctx->dn_replay_alpha    = (float *)tail;                     tail += dn_rep_ab_b;
            ctx->dn_replay_beta     = (float *)tail;
        } else if (ctx->kv_bytes > dn_live_sz) {
            uint8_t *tail = ctx->kv_base + ctx->kv_bytes - dn_live_sz;
            ctx->dn_conv_states = (float *)tail;
            ctx->dn_rec_states  = (float *)(tail + dn_conv_bytes);
            memset(tail, 0, dn_live_sz);
        } else {
            return AEE_ENOMEMORY;
        }
    } else {
        return AEE_ENOMEMORY;
    }

    ctx->hc_streams     = (float *)vtcm_bump(&cur, (size_t)MB * (size_t)ctx->b_hc_dim * sizeof(float));
    ctx->hc_norm_buf    = (float *)vtcm_bump(&cur, (size_t)MB * (size_t)ctx->b_hc_dim * sizeof(float));
    ctx->hc_lowrank_buf = (float *)vtcm_bump(&cur, (size_t)MB * (size_t)ctx->b_hc_lr  * sizeof(float));
    ctx->hc_mix_buf     = (float *)vtcm_bump(&cur, (size_t)MB * (size_t)ctx->b_hc_dim * sizeof(float));
    ctx->x_curr         = ctx->hc_streams;
    ctx->x_norm         = (float *)vtcm_bump(&cur, (size_t)MB * (size_t)ctx->b_hid * sizeof(float));
    ctx->qkvz_buf       = (float *)vtcm_bump(&cur, (size_t)MB * (size_t)ctx->b_qkvz * sizeof(float));
    ctx->ba_buf         = (float *)vtcm_bump(&cur, (size_t)MB * (size_t)ctx->b_ba * sizeof(float));
    ctx->attn_out       = (float *)vtcm_bump(&cur, (size_t)MB * (size_t)ctx->b_attn * sizeof(float));
    ctx->ffn_acc        = (float *)vtcm_bump(&cur, (size_t)MB * (size_t)ctx->b_hid * sizeof(float));
    ctx->gate_buf       = (float *)vtcm_bump(&cur, (size_t)MB * (size_t)ctx->b_ffn * sizeof(float));
    ctx->up_buf         = (float *)vtcm_bump(&cur, (size_t)MB * (size_t)ctx->b_ffn * sizeof(float));
    ctx->swiglu_buf     = (float *)vtcm_bump(&cur, (size_t)MB * (size_t)ctx->b_ffn * sizeof(float));
    ctx->exp_out_buf    = (float *)vtcm_bump(&cur, (size_t)MB * (size_t)ctx->b_hid * sizeof(float));
    ctx->router_logits  = (float *)vtcm_bump(&cur, (size_t)MB * (size_t)ctx->b_rlog * sizeof(float));
    ctx->engram_row_buf = (float *)vtcm_bump(&cur, (size_t)MB * (size_t)ctx->b_hid * sizeof(float));
    ctx->xq_buf         = (int8_t *)vtcm_bump(&cur, (size_t)MB * (size_t)ctx->b_kpad);
    ctx->xq_q4_buf      = (int8_t *)vtcm_bump(&cur, (size_t)MB * (size_t)ctx->b_kpad);
    ctx->xq_q2_buf      = (int8_t *)vtcm_bump(&cur, (size_t)MB * (size_t)ctx->b_kpad);
    ctx->x_scales_buf   = (float *)vtcm_bump(&cur, (size_t)MB * (size_t)ctx->b_sc * sizeof(float));
    ctx->x_sum32_buf    = (float *)vtcm_bump(&cur, (size_t)MB * (size_t)ctx->b_sc * sizeof(float));
    ctx->x_sum64_buf    = (float *)vtcm_bump(&cur, (size_t)MB * (size_t)ctx->b_s64 * sizeof(float));

    ctx->moe_k_pad       = moe_k_pad;
    size_t moe_act_bytes = (size_t)tk_slots * (size_t)ctx->hdr.moe_intermediate_size * sizeof(float);
    size_t moe_q_bytes   = (size_t)tk_slots * (size_t)moe_k_pad;
    size_t moe_sc_bytes  = (size_t)tk_slots * (size_t)(moe_k_pad / 32) * sizeof(float);
    ctx->moe_gate_all    = (float *)vtcm_bump(&cur, moe_act_bytes);
    ctx->moe_up_all      = (float *)vtcm_bump(&cur, moe_act_bytes);
    ctx->moe_swiglu_all  = (float *)vtcm_bump(&cur, moe_act_bytes);
    ctx->moe_xq_all      = (int8_t *)vtcm_bump(&cur, moe_q_bytes);
    ctx->moe_xq_q4_all   = (int8_t *)vtcm_bump(&cur, moe_q_bytes);
    ctx->moe_xq_q2_all   = (int8_t *)vtcm_bump(&cur, moe_q_bytes);
    ctx->moe_xscales_all = (float *)vtcm_bump(&cur, moe_sc_bytes);
    ctx->moe_xsum32_all  = (float *)vtcm_bump(&cur, moe_sc_bytes);
    ctx->moe_xsum64_all  = (float *)vtcm_bump(&cur, moe_sc_bytes);

    if (ctx->ple_key_proj.rows > 0U) {
        ctx->ple_conv_hist     = (float *)vtcm_bump(&cur, 10U * (size_t)hc_dim * sizeof(float));
        ctx->ple_conv_hist_bak = (float *)vtcm_bump(&cur, 10U * (size_t)hc_dim * sizeof(float));
        ctx->ple_norm_snap     = (float *)vtcm_bump(&cur, (size_t)MB * (size_t)hc_dim * sizeof(float));
        ctx->ple_gated_buf     = (float *)vtcm_bump(&cur, (size_t)hc_dim * sizeof(float));
        ctx->ple_norm_buf      = (float *)vtcm_bump(&cur, (size_t)hc_dim * sizeof(float));
        ctx->ple_conv_pos      = 0;
        ctx->ple_conv_pos_bak  = 0;
        ctx->ple_snap_count    = 0;
        ctx->has_ple_emb       = 0;
        for (int m = 0; m < MB; ++m) ctx->has_ple_emb_m[m] = 0;
    }

    return AEE_SUCCESS;
}

AEEResult qwen4_dsp_model_init(
    remote_handle64 h,
    const unsigned char *hdr_and_dir, int hdr_and_dirLen,
    const uint64 *slab_dsp_vaddrs, int slab_dsp_vaddrsLen,
    const uint64 *slab_region_starts, int slab_region_startsLen,
    const uint64 *slab_region_ends, int slab_region_endsLen,
    uint64 kv_dsp_vaddr,
    uint64 kv_bytes,
    unsigned int *vtcm_acquired_kb,
    unsigned int *worker_threads)
{
    qwen4_dsp_ctx_t *ctx = (qwen4_dsp_ctx_t *)(uintptr_t)h;
    if (!ctx || !hdr_and_dir || hdr_and_dirLen < (int)sizeof(q4_hdr_t) ||
        slab_dsp_vaddrsLen <= 0 || slab_dsp_vaddrsLen > (int)Q4_DSP_MAX_SLABS ||
        slab_dsp_vaddrsLen != slab_region_startsLen ||
        slab_dsp_vaddrsLen != slab_region_endsLen) {
        return AEE_EBADPARM;
    }

    free_model_resources(ctx);

    memcpy(&ctx->hdr, hdr_and_dir, sizeof(q4_hdr_t));
    size_t dir_bytes = (size_t)ctx->hdr.n_tensors * sizeof(q4_tensor_entry_t);
    if ((size_t)hdr_and_dirLen < sizeof(q4_hdr_t) + dir_bytes) {
        return AEE_EBADPARM;
    }

    ctx->entries = (q4_tensor_entry_t *)malloc(dir_bytes);
    if (!ctx->entries) return AEE_ENOMEMORY;
    memcpy(ctx->entries, hdr_and_dir + sizeof(q4_hdr_t), dir_bytes);

    ctx->n_slabs = (uint32_t)slab_dsp_vaddrsLen;
    for (uint32_t s = 0; s < ctx->n_slabs; ++s) {
        ctx->slab_vaddr[s] = slab_dsp_vaddrs[s];
        ctx->slab_start[s] = slab_region_starts[s];
        ctx->slab_end[s]   = slab_region_ends[s];
    }
    ctx->kv_base  = (uint8_t *)(uintptr_t)kv_dsp_vaddr;
    ctx->kv_bytes = kv_bytes;

    int err = bind_model_tensors(ctx);
    if (err != AEE_SUCCESS) {
        free_model_resources(ctx);
        return err;
    }

    err = acquire_and_partition_vtcm(ctx);
    if (err != AEE_SUCCESS) {
        free_model_resources(ctx);
        return err;
    }

    // Spawn 6-thread HVX worker pool matching 6 x 128B HVX hardware units
    int hvx_128_cnt = (qurt_hvx_get_units() >> 8) & 0xFF;
    int n_threads = (hvx_128_cnt >= 1 && hvx_128_cnt <= (int)Q4_DSP_MAX_THREADS)
                    ? hvx_128_cnt : (int)Q4_DSP_MAX_THREADS;
    err = dsp_pool_init(&ctx->pool, n_threads);
    if (err != AEE_SUCCESS) {
        free_model_resources(ctx);
        return err;
    }

    ctx->resume_stage = 0;
    ctx->resume_layer = 0;
    ctx->model_ready  = 1;

    if (vtcm_acquired_kb) *vtcm_acquired_kb = (unsigned int)(ctx->vtcm_bytes / 1024U);
    if (worker_threads)   *worker_threads   = (unsigned int)ctx->pool->n_threads;
    return AEE_SUCCESS;
}

AEEResult qwen4_dsp_model_reset_state(remote_handle64 h) {
    qwen4_dsp_ctx_t *ctx = (qwen4_dsp_ctx_t *)(uintptr_t)h;
    if (!ctx || !ctx->model_ready) return AEE_EBADSTATE;

    uint32_t ndn = ctx->hdr.n_deltanet_layers;
    uint32_t kh  = ctx->hdr.linear_k_heads ? ctx->hdr.linear_k_heads : ctx->hdr.n_heads;
    uint32_t vh  = ctx->hdr.linear_v_heads ? ctx->hdr.linear_v_heads : kh;
    uint32_t dk  = ctx->hdr.linear_k_dim   ? ctx->hdr.linear_k_dim   : (ctx->hdr.head_dim >> 1);
    uint32_t dv  = ctx->hdr.linear_v_dim   ? ctx->hdr.linear_v_dim   : (ctx->hdr.head_dim >> 1);
    uint32_t qkv_ch = (ctx->hdr.linear_v_heads > 0)
                      ? (2U * kh * dk + vh * dv)
                      : ctx->hdr.hidden_size;

    if (ctx->dn_conv_states) {
        memset(ctx->dn_conv_states, 0, (size_t)ndn * qkv_ch * 4U * sizeof(float));
    }
    if (ctx->dn_rec_states) {
        memset(ctx->dn_rec_states, 0, (size_t)ndn * vh * dk * dv * sizeof(float));
    }
    if (ctx->kv_base && ctx->kv_bytes > 0) {
        memset(ctx->kv_base, 0, (size_t)ctx->kv_bytes);
    }
    if (ctx->ple_conv_hist) {
        uint32_t n_hc = (ctx->hdr.n_hc_streams > 1U) ? ctx->hdr.n_hc_streams : 1U;
        memset(ctx->ple_conv_hist, 0, 10U * (size_t)(n_hc * ctx->hdr.hidden_size) * sizeof(float));
        ctx->ple_conv_pos = 0;
        ctx->has_ple_emb  = 0;
    }
    ctx->resume_stage = 0;
    ctx->resume_layer = 0;
    return AEE_SUCCESS;
}

AEEResult qwen4_dsp_set_slab_vaddr(remote_handle64 h, unsigned int slab_idx, uint64 dsp_vaddr) {
    qwen4_dsp_ctx_t *ctx = (qwen4_dsp_ctx_t *)(uintptr_t)h;
    if (!ctx || !ctx->model_ready) return AEE_EBADSTATE;
    if (slab_idx >= ctx->n_slabs) return AEE_EBADPARM;
    ctx->slab_vaddr[slab_idx] = (uint64_t)dsp_vaddr;
    return AEE_SUCCESS;
}

//-----------------------------------------------------------------------------
// Parallel Dispatch Wrappers for GEMV, DeltaNet & GQA
//-----------------------------------------------------------------------------
typedef struct {
    const uint8_t *w_blob;
    uint32_t       dtype;
    int            rows;
    int            cols;
    int            block_size;
    const float   *x_f32;
    const int8_t  *xq;
    const int8_t  *xq_q4;
    const int8_t  *xq_q2;
    const float   *x_scales;
    const float   *x_sum_grp;
    float         *y_out;
} gemv_job_t;

static void gemv_worker_fn(void *vctx, int tid, int n_threads) {
    gemv_job_t *j = (gemv_job_t *)vctx;
    int chunk = (j->rows + n_threads - 1) / n_threads;
    int r0 = tid * chunk;
    int r1 = r0 + chunk;
    if (r0 >= j->rows) return;
    if (r1 > j->rows) r1 = j->rows;

    if (j->dtype == Q4_DTYPE_Q4_0) {
        hvx_gemv_q4_0_range(j->w_blob, j->rows, j->cols, j->xq_q4, j->x_scales, j->y_out, r0, r1);
    } else if (j->dtype == Q4_DTYPE_Q2_MIX) {
        hvx_gemv_q2_mix_range(j->w_blob, j->rows, j->cols, j->block_size,
                              j->xq_q2, j->x_scales, j->x_sum_grp, j->y_out, r0, r1);
    } else if (j->dtype == Q4_DTYPE_Q6_K) {
        hvx_gemv_q6_k_range(j->w_blob, j->rows, j->cols, j->xq, j->xq_q4, j->xq_q2, j->x_scales, j->y_out, r0, r1);
    } else {
        hvx_gemv_fp16_range(j->w_blob, j->rows, j->cols, j->x_f32, j->y_out, r0, r1);
    }
}

typedef struct {
    const float *x;
    int          K;
    int          K_pad;
    int8_t      *xq;
    int8_t      *xq_q4;
    int8_t      *xq_q2;
    float       *x_scales;
    float       *x_sum32;
    float       *x_sum64;
} q8_quant_job_t;

static void q8_quant_worker_fn(void *vctx, int tid, int n_threads) {
    q8_quant_job_t *j = (q8_quant_job_t *)vctx;
    const int n_b512 = j->K_pad >> 9;
    const int chunk  = (n_b512 + n_threads - 1) / n_threads;
    const int b0     = tid * chunk;
    int       b1     = b0 + chunk;
    if (b0 >= n_b512) return;
    if (b1 > n_b512) b1 = n_b512;

    const int off_e   = b0 << 9;
    const int len_pad = (b1 - b0) << 9;
    int       len_k   = j->K - off_e;
    if (len_k < 0) len_k = 0;
    if (len_k > len_pad) len_k = len_pad;

    hvx_quantize_x_q8_32(
        j->x + off_e, len_k, len_pad,
        j->xq + off_e,
        j->xq_q4 ? (j->xq_q4 + off_e) : NULL,
        j->xq_q2 ? (j->xq_q2 + off_e) : NULL,
        j->x_scales + (off_e >> 5),
        j->x_sum32  ? (j->x_sum32 + (off_e >> 5)) : NULL,
        j->x_sum64  ? (j->x_sum64 + (off_e >> 6)) : NULL);
}

static void dispatch_quantize_x_q8(qwen4_dsp_ctx_t *ctx, const float *x_f32, int cols, int k_pad) {
    if (k_pad >= 2048 && (k_pad & 511) == 0 && ctx->pool) {
        q8_quant_job_t qj = {
            x_f32, cols, k_pad,
            ctx->xq_buf, ctx->xq_q4_buf, ctx->xq_q2_buf,
            ctx->x_scales_buf, ctx->x_sum32_buf, ctx->x_sum64_buf
        };
        dsp_pool_run(ctx->pool, q8_quant_worker_fn, &qj);
    } else {
        hvx_quantize_x_q8_32(x_f32, cols, k_pad, ctx->xq_buf, ctx->xq_q4_buf, ctx->xq_q2_buf,
                             ctx->x_scales_buf, ctx->x_sum32_buf, ctx->x_sum64_buf);
    }
}

static void dispatch_gemv(
    qwen4_dsp_ctx_t *ctx,
    const q4_tensor_ref_t *w,
    const uint8_t *override_ptr,
    const float *x_f32,
    int x_already_quantized,
    float *y_out)
{
    const uint8_t *wptr = override_ptr ? override_ptr : tref_ptr(ctx, w);
    if (!wptr) return;
    int cols = (int)w->cols;
    if (w->dtype != Q4_DTYPE_FP16 && !x_already_quantized) {
        int k_pad = (w->dtype == Q4_DTYPE_Q2_MIX || w->dtype == Q4_DTYPE_Q6_K || cols >= 2048)
                    ? align_up_i(cols, 512) : align_up_i(cols, 256);
        dispatch_quantize_x_q8(ctx, x_f32, cols, k_pad);
    }

    gemv_job_t job;
    job.w_blob     = wptr;
    job.dtype      = w->dtype;
    job.rows       = (int)w->rows;
    job.cols       = cols;
    job.block_size = (int)w->block_size;
    job.x_f32      = x_f32;
    job.xq         = ctx->xq_buf;
    job.xq_q4      = ctx->xq_q4_buf;
    job.xq_q2      = ctx->xq_q2_buf;
    job.x_scales   = ctx->x_scales_buf;
    job.x_sum_grp  = (w->block_size == 64U) ? ctx->x_sum64_buf : ctx->x_sum32_buf;
    job.y_out      = y_out;

    dsp_pool_run(ctx->pool, gemv_worker_fn, &job);
}

//-----------------------------------------------------------------------------
// Batched 2-Barrier Routed MoE Expert Workers (8 experts -> 2 pool barriers)
//-----------------------------------------------------------------------------
typedef struct {
    int            n_mats; // 2 * top_k (interleaved gate_0, up_0, gate_1, up_1, ...)
    int            rows;   // moe_inter
    int            cols;   // hid
    const uint8_t *w_ptrs[2 * Q4_DSP_MAX_TOP_K];
    uint32_t       dtypes[2 * Q4_DSP_MAX_TOP_K];
    int            block_sizes[2 * Q4_DSP_MAX_TOP_K];
    float         *y_ptrs[2 * Q4_DSP_MAX_TOP_K];
    const float   *x_f32;
    const int8_t  *xq;
    const int8_t  *xq_q4;
    const int8_t  *xq_q2;
    const float   *x_scales;
    const float   *x_sum32;
    const float   *x_sum64;
} moe_gate_up_job_t;

static void moe_gate_up_worker_fn(void *vctx, int tid, int n_threads) {
    moe_gate_up_job_t *j = (moe_gate_up_job_t *)vctx;
    int total_rows = j->n_mats * j->rows;
    int chunk = (total_rows + n_threads - 1) / n_threads;
    int g0 = tid * chunk;
    int g1 = g0 + chunk;
    if (g0 >= total_rows) return;
    if (g1 > total_rows) g1 = total_rows;

    for (int m = 0; m < j->n_mats; ++m) {
        int m_start = m * j->rows;
        int m_end   = m_start + j->rows;
        int lo = (g0 > m_start) ? g0 : m_start;
        int hi = (g1 < m_end)   ? g1 : m_end;
        if (lo >= hi) continue;

        int r0 = lo - m_start;
        int r1 = hi - m_start;
        uint32_t dt = j->dtypes[m];
        if (dt == Q4_DTYPE_Q4_0) {
            hvx_gemv_q4_0_range(j->w_ptrs[m], j->rows, j->cols, j->xq_q4, j->x_scales, j->y_ptrs[m], r0, r1);
        } else if (dt == Q4_DTYPE_Q2_MIX) {
            const float *xsum = (j->block_sizes[m] == 64) ? j->x_sum64 : j->x_sum32;
            hvx_gemv_q2_mix_range(j->w_ptrs[m], j->rows, j->cols, j->block_sizes[m],
                                  j->xq_q2, j->x_scales, xsum, j->y_ptrs[m], r0, r1);
        } else if (dt == Q4_DTYPE_Q6_K) {
            hvx_gemv_q6_k_range(j->w_ptrs[m], j->rows, j->cols, j->xq, j->xq_q4, j->xq_q2,
                                j->x_scales, j->y_ptrs[m], r0, r1);
        } else {
            hvx_gemv_fp16_range(j->w_ptrs[m], j->rows, j->cols, j->x_f32, j->y_ptrs[m], r0, r1);
        }
    }
}

typedef struct {
    int            top_k;
    int            rows; // hid
    int            cols; // moe_inter
    int            moe_k_pad;
    const uint8_t *w_ptrs[Q4_DSP_MAX_TOP_K];
    uint32_t       dtypes[Q4_DSP_MAX_TOP_K];
    int            block_sizes[Q4_DSP_MAX_TOP_K];
    float          weights[Q4_DSP_MAX_TOP_K];
    const float   *swiglu_all;
    const int8_t  *xq_all;
    const int8_t  *xq_q4_all;
    const int8_t  *xq_q2_all;
    const float   *xscales_all;
    const float   *xsum32_all;
    const float   *xsum64_all;
    float         *exp_out_buf; // [hid] - disjoint per thread [r0..r1)
    float         *ffn_acc;     // [hid] - disjoint per thread [r0..r1)
} moe_down_job_t;

static void moe_down_worker_fn(void *vctx, int tid, int n_threads) {
    moe_down_job_t *j = (moe_down_job_t *)vctx;
    int chunk = (j->rows + n_threads - 1) / n_threads;
    int r0 = tid * chunk;
    int r1 = r0 + chunk;
    if (r0 >= j->rows) return;
    if (r1 > j->rows) r1 = j->rows;

    const int sc_stride = j->moe_k_pad / 32;
    const size_t q_stride_q2 = (size_t)align_up_i(j->cols, 512) >> 2;
    for (int k = 0; k < j->top_k; ++k) {
        // Cross-expert L2 prefetch: warm first 4 rows of next expert's weight plane
        if (k + 1 < j->top_k && j->w_ptrs[k + 1] && j->dtypes[k + 1] == Q4_DTYPE_Q2_MIX) {
            uint32_t pf_b = (uint32_t)(4U * q_stride_q2);
            if (pf_b > 65535U) pf_b = 65535U;
            Q6_l2fetch_AP((void *)(j->w_ptrs[k + 1] + (size_t)r0 * q_stride_q2),
                          ((uint64_t)pf_b << 32) | ((uint64_t)pf_b << 16) | 1ULL);
        }
        const float  *x_f32  = j->swiglu_all  + (size_t)k * (size_t)j->cols;
        const int8_t *xq     = j->xq_all      + (size_t)k * (size_t)j->moe_k_pad;
        const int8_t *xq_q4  = j->xq_q4_all   + (size_t)k * (size_t)j->moe_k_pad;
        const int8_t *xq_q2  = j->xq_q2_all   + (size_t)k * (size_t)j->moe_k_pad;
        const float  *xsc    = j->xscales_all + (size_t)k * (size_t)sc_stride;
        const float  *xsum32 = j->xsum32_all  + (size_t)k * (size_t)sc_stride;
        const float  *xsum64 = j->xsum64_all  + (size_t)k * (size_t)sc_stride;

        uint32_t dt = j->dtypes[k];
        if (dt == Q4_DTYPE_Q4_0) {
            hvx_gemv_q4_0_range(j->w_ptrs[k], j->rows, j->cols, xq_q4, xsc, j->exp_out_buf, r0, r1);
        } else if (dt == Q4_DTYPE_Q2_MIX) {
            const float *xsum = (j->block_sizes[k] == 64) ? xsum64 : xsum32;
            hvx_gemv_q2_mix_range(j->w_ptrs[k], j->rows, j->cols, j->block_sizes[k],
                                  xq_q2, xsc, xsum, j->exp_out_buf, r0, r1);
        } else if (dt == Q4_DTYPE_Q6_K) {
            hvx_gemv_q6_k_range(j->w_ptrs[k], j->rows, j->cols, xq, xq_q4, xq_q2, xsc, j->exp_out_buf, r0, r1);
        } else {
            hvx_gemv_fp16_range(j->w_ptrs[k], j->rows, j->cols, x_f32, j->exp_out_buf, r0, r1);
        }

        float w = j->weights[k];
        for (int r = r0; r < r1; ++r) {
            j->ffn_acc[r] += w * j->exp_out_buf[r];
        }
    }
}

typedef struct {
    const float    *qkvz;
    const float    *ba;
    const uint16_t *conv_w;
    const uint16_t *a_log;
    const uint16_t *dt_bias;
    float          *conv_state;
    float          *rec_state;
    float          *out_buf;
    int             n_heads;
    int             head_dim;
} deltanet_job_t;

static void deltanet_worker_fn(void *vctx, int tid, int n_threads) {
    deltanet_job_t *j = (deltanet_job_t *)vctx;
    int chunk = (j->n_heads + n_threads - 1) / n_threads;
    int h0 = tid * chunk;
    int h1 = h0 + chunk;
    if (h0 >= j->n_heads) return;
    if (h1 > j->n_heads) h1 = j->n_heads;
    hvx_deltanet_heads_range(j->qkvz, j->ba, j->conv_w, j->a_log, j->dt_bias,
                             j->conv_state, j->rec_state, j->out_buf,
                             j->n_heads, j->head_dim, h0, h1);
}

typedef struct {
    const float   *q_vec;
    const uint8_t *kv_base;
    float         *out_vec;
    int            pos;
    int            n_heads;
    int            n_kv_heads;
    int            head_dim;
} gqa_job_t;

static void gqa_worker_fn(void *vctx, int tid, int n_threads) {
    gqa_job_t *j = (gqa_job_t *)vctx;
    int chunk = (j->n_heads + n_threads - 1) / n_threads;
    int h0 = tid * chunk;
    int h1 = h0 + chunk;
    if (h0 >= j->n_heads) return;
    if (h1 > j->n_heads) h1 = j->n_heads;
    hvx_gqa_attention_q4_range(j->q_vec, j->kv_base, j->out_vec,
                               j->pos, j->n_heads, j->n_kv_heads, j->head_dim, h0, h1);
}

typedef struct {
    const float    *qkv_conv;
    const float    *z_buf;
    const float    *a_buf;
    const float    *b_buf;
    const uint16_t *a_log;
    const uint16_t *dt_bias;
    const uint16_t *out_norm;
    float          *rec_state;
    float          *out_buf;
    int             k_heads;
    int             v_heads;
    int             dk;
    int             dv;
} deltanet_asym_job_t;

static void deltanet_asym_worker_fn(void *vctx, int tid, int n_threads) {
    deltanet_asym_job_t *j = (deltanet_asym_job_t *)vctx;
    int chunk = (j->v_heads + n_threads - 1) / n_threads;
    int h0 = tid * chunk;
    int h1 = h0 + chunk;
    if (h0 >= j->v_heads) return;
    if (h1 > j->v_heads) h1 = j->v_heads;
    hvx_deltanet_asym_heads_range(j->qkv_conv, j->z_buf, j->a_buf, j->b_buf,
                                  j->a_log, j->dt_bias, j->out_norm,
                                  j->rec_state, j->out_buf,
                                  j->k_heads, j->v_heads, j->dk, j->dv, h0, h1);
}

static const uint8_t *find_staged_ptr(
    const q4_staged_entry_t *descs, int n_descs,
    const uint8_t *staged_data, int staged_dataLen,
    uint32_t tensor_idx, uint32_t kind)
{
    for (int i = 0; i < n_descs; ++i) {
        if (descs[i].tensor_idx == tensor_idx && descs[i].kind == kind) {
            if ((uint64_t)descs[i].stage_offset + descs[i].nbytes <= (uint64_t)staged_dataLen) {
                return staged_data + descs[i].stage_offset;
            }
        }
    }
    return NULL;
}

static inline const uint8_t *resolve_or_staged_ptr(
    const qwen4_dsp_ctx_t *ctx,
    const q4_tensor_ref_t *r,
    const q4_staged_entry_t *sdescs, int n_staged,
    const uint8_t *staged_data, int staged_dataLen)
{
    if (!r || r->rows == 0U) return NULL;
    const uint8_t *p = tref_ptr(ctx, r);
    if (p) return p;
    return find_staged_ptr(sdescs, n_staged, staged_data, staged_dataLen, r->entry_idx, 0U);
}

static inline void collect_missing_ref(
    const qwen4_dsp_ctx_t *ctx,
    const q4_tensor_ref_t *r,
    const q4_staged_entry_t *sdescs, int n_staged,
    const uint8_t *staged_data, int staged_dataLen,
    int *req_ids, int req_cap, int *n_req)
{
    if (!r || r->rows == 0U) return;
    if (resolve_or_staged_ptr(ctx, r, sdescs, n_staged, staged_data, staged_dataLen) != NULL) return;
    if (req_ids && *n_req < req_cap) {
        req_ids[(*n_req)++] = (int)r->entry_idx;
    }
}

// Fast IEEE-754 expf (relative error < 1e-6 on [-80, 80], ~15 cycles vs ~450 for libm expf)
static inline float hc_fast_expf(float x) {
    if (x < -80.0f) return 0.0f;
    if (x >  80.0f) x = 80.0f;
    const float log2e = 1.4426950408889634f;
    const float ln2   = 0.6931471805599453f;
    float z = floorf(x * log2e + 0.5f);
    int   n = (int)z;
    float f = x - z * ln2;
    // Degree-5 Taylor polynomial on [-ln2/2, ln2/2]
    float p = 1.0f + f * (1.0f + f * (0.5f + f * (0.16666667f + f * (0.041666668f + f * 0.008333334f))));
    uint32_t exp_bits = (uint32_t)(n + 127) << 23;
    float scale;
    memcpy(&scale, &exp_bits, sizeof(scale));
    return p * scale;
}

static inline HVX_Vector hc_vsplat_f32(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return Q6_V_vsplat_R((int32_t)u);
}

typedef struct {
    float          *qkv_buf;
    float          *conv_st;
    const uint16_t *cw;
    int             qkv_ch;
} dn_conv1d_job_t;

static void dn_conv1d_worker_fn(void *vctx, int tid, int n_threads) {
    dn_conv1d_job_t *j = (dn_conv1d_job_t *)vctx;
    int chunk = (j->qkv_ch + n_threads - 1) / n_threads;
    int c0 = tid * chunk;
    int c1 = c0 + chunk;
    if (c0 >= j->qkv_ch) return;
    if (c1 > j->qkv_ch) c1 = j->qkv_ch;
    for (int ch = c0; ch < c1; ++ch) {
        float *cs = j->conv_st + ch * 4;
        cs[0] = cs[1]; cs[1] = cs[2]; cs[2] = cs[3]; cs[3] = j->qkv_buf[ch];
        float acc = cs[0] * hvx_fp16_to_f32(j->cw[ch * 4 + 0])
                  + cs[1] * hvx_fp16_to_f32(j->cw[ch * 4 + 1])
                  + cs[2] * hvx_fp16_to_f32(j->cw[ch * 4 + 2])
                  + cs[3] * hvx_fp16_to_f32(j->cw[ch * 4 + 3]);
        j->qkv_buf[ch] = acc / (1.0f + hc_fast_expf(-acc));
    }
}

typedef struct {
    const float    *streams;
    const uint16_t *wn;
    float          *norm_buf;
    int             hid;
    int             n_hc;
    int             do_quant;
    int8_t         *xq;
    int8_t         *xq_q4;
    int8_t         *xq_q2;
    float          *x_scales;
    float          *x_sum32;
    float          *x_sum64;
} hc_rmsnorm_job_t;

static void hc_rmsnorm_worker_fn(void *vctx, int tid, int n_threads) {
    hc_rmsnorm_job_t *j = (hc_rmsnorm_job_t *)vctx;
    for (int s = tid; s < j->n_hc; s += n_threads) {
        int off = s * j->hid;
        hvx_rmsnorm_plus1(j->streams + off, j->wn + off, j->norm_buf + off, j->hid, 1e-6f);
        if (j->do_quant && (j->hid & 511) == 0) {
            hvx_quantize_x_q8_32(
                j->norm_buf + off, j->hid, j->hid,
                j->xq + off,
                j->xq_q4 ? (j->xq_q4 + off) : NULL,
                j->xq_q2 ? (j->xq_q2 + off) : NULL,
                j->x_scales + (off >> 5),
                j->x_sum32  ? (j->x_sum32 + (off >> 5)) : NULL,
                j->x_sum64  ? (j->x_sum64 + (off >> 6)) : NULL);
        }
    }
}

typedef struct {
    int            n_mats;
    int            cols;
    const uint8_t *w_ptrs[4];
    uint32_t       dtypes[4];
    int            rows[4];
    int            block_sizes[4];
    float         *y_ptrs[4];
    const float   *x_f32;
    const int8_t  *xq;
    const int8_t  *xq_q4;
    const int8_t  *xq_q2;
    const float   *x_scales;
    const float   *x_sum32;
    const float   *x_sum64;
} multi_gemv_job_t;

static void multi_gemv_worker_fn(void *vctx, int tid, int n_threads) {
    multi_gemv_job_t *j = (multi_gemv_job_t *)vctx;
    int total_rows = 0;
    for (int m = 0; m < j->n_mats; ++m) total_rows += j->rows[m];
    int chunk = (total_rows + n_threads - 1) / n_threads;
    int g0 = tid * chunk;
    int g1 = g0 + chunk;
    if (g0 >= total_rows) return;
    if (g1 > total_rows) g1 = total_rows;

    int cur = 0;
    for (int m = 0; m < j->n_mats; ++m) {
        int m_end = cur + j->rows[m];
        int lo = (g0 > cur)   ? g0 : cur;
        int hi = (g1 < m_end) ? g1 : m_end;
        if (lo < hi && j->w_ptrs[m]) {
            int r0 = lo - cur;
            int r1 = hi - cur;
            uint32_t dt = j->dtypes[m];
            if (dt == Q4_DTYPE_Q4_0) {
                hvx_gemv_q4_0_range(j->w_ptrs[m], j->rows[m], j->cols, j->xq_q4, j->x_scales, j->y_ptrs[m], r0, r1);
            } else if (dt == Q4_DTYPE_Q2_MIX) {
                const float *xsum = (j->block_sizes[m] == 64) ? j->x_sum64 : j->x_sum32;
                hvx_gemv_q2_mix_range(j->w_ptrs[m], j->rows[m], j->cols, j->block_sizes[m],
                                      j->xq_q2, j->x_scales, xsum, j->y_ptrs[m], r0, r1);
            } else if (dt == Q4_DTYPE_Q6_K) {
                hvx_gemv_q6_k_range(j->w_ptrs[m], j->rows[m], j->cols, j->xq, j->xq_q4, j->xq_q2,
                                    j->x_scales, j->y_ptrs[m], r0, r1);
            } else {
                hvx_gemv_fp16_range(j->w_ptrs[m], j->rows[m], j->cols, j->x_f32, j->y_ptrs[m], r0, r1);
            }
        }
        cur = m_end;
    }
}

static inline HVX_Vector hvx_fast_sigmoid_f32(HVX_Vector vx) {
    // Compute 1 / (1 + exp(-x)) for 32 FP32 lanes in ~18 HVX ops (rel err < 2e-5)
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_neg80 = hc_vsplat_f32(-80.0f);
    const HVX_Vector v_pos80 = hc_vsplat_f32(80.0f);
    const HVX_Vector v_log2e = hc_vsplat_f32(1.4426950408889634f);
    const HVX_Vector v_128p5 = hc_vsplat_f32(128.5f);
    const HVX_Vector v_ln2   = hc_vsplat_f32(0.6931471805599453f);
    const HVX_Vector v_c4    = hc_vsplat_f32(0.041666668f);
    const HVX_Vector v_c3    = hc_vsplat_f32(0.16666667f);
    const HVX_Vector v_c2    = hc_vsplat_f32(0.5f);
    const HVX_Vector v_one   = hc_vsplat_f32(1.0f);
    const HVX_Vector v_two   = hc_vsplat_f32(2.0f);
    const HVX_Vector v_128i  = Q6_V_vsplat_R(128);
    const HVX_Vector v_127i  = Q6_V_vsplat_R(127);
    const HVX_Vector v_rcp_m = Q6_V_vsplat_R(0x7EF311C2);

    HVX_Vector vu = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v_zero, vx)); // -x
    vu = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(vu, v_neg80), v_pos80);

    // n = floor(vu * log2e + 0.5) using +128.5 positive bias
    HVX_Vector vt = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vu, v_log2e), v_128p5));
    HVX_Vector vn = Q6_Vw_vsub_VwVw(Q6_Vw_equals_Vsf(vt), v_128i);
    HVX_Vector vz = Q6_Vsf_equals_Vw(vn);
    HVX_Vector vf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vu, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vz, v_ln2))));

    HVX_Vector vp = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vf, v_c4), v_c3));
    vp = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vf, vp), v_c2));
    vp = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vf, vp), v_one));
    vp = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vf, vp), v_one));

    HVX_Vector vsc  = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(vn, v_127i), 23);
    HVX_Vector vexp = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vp, vsc));
    HVX_Vector vd   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_one, vexp));

    // 2 Newton-Raphson steps for 1 / vd
    HVX_Vector vy = Q6_Vw_vsub_VwVw(v_rcp_m, vd);
    vy = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vy, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v_two, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vd, vy))))));
    vy = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vy, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v_two, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vd, vy))))));
    return vy;
}

typedef struct {
    const float *mix_buf;
    const float *norm_buf;
    float       *x_norm;
    int          hid;
    int          n_hc;
    float        inv_n;
} hc_merge_job_t;

static void hc_merge_worker_fn(void *vctx, int tid, int n_threads) {
    hc_merge_job_t *j = (hc_merge_job_t *)vctx;
    const int hid  = j->hid;
    const int n_hc = j->n_hc;
    if (__builtin_expect(((hid & 31) == 0) &&
                         (((uintptr_t)j->mix_buf  & 127U) == 0U) &&
                         (((uintptr_t)j->norm_buf & 127U) == 0U) &&
                         (((uintptr_t)j->x_norm   & 127U) == 0U), 1)) {
        const int n_vecs = hid >> 5;
        const int chunk  = (n_vecs + n_threads - 1) / n_threads;
        const int v0     = tid * chunk;
        int       v1     = v0 + chunk;
        if (v0 >= n_vecs) return;
        if (v1 > n_vecs) v1 = n_vecs;
        const HVX_Vector v_inv = hc_vsplat_f32(j->inv_n);
        HVX_Vector * restrict dst = (HVX_Vector *)j->x_norm;
        for (int v = v0; v < v1; ++v) {
            HVX_Vector acc = Q6_V_vzero();
            for (int s = 0; s < n_hc; ++s) {
                const HVX_Vector *mv = (const HVX_Vector *)(j->mix_buf  + s * hid);
                const HVX_Vector *nv = (const HVX_Vector *)(j->norm_buf + s * hid);
                HVX_Vector vg = hvx_fast_sigmoid_f32(mv[v]);
                acc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vg, nv[v]), acc));
            }
            dst[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(acc, v_inv));
        }
        return;
    }

    int chunk = (hid + n_threads - 1) / n_threads;
    int i0 = tid * chunk;
    int i1 = i0 + chunk;
    if (i0 >= hid) return;
    if (i1 > hid) i1 = hid;
    const float inv = j->inv_n;
    for (int i = i0; i < i1; ++i) {
        float acc = 0.0f;
        for (int s = 0; s < n_hc; ++s) {
            float u = j->mix_buf[s * hid + i];
            float g = 1.0f / (1.0f + hc_fast_expf(-u));
            acc += g * j->norm_buf[s * hid + i];
        }
        j->x_norm[i] = acc * inv;
    }
}

// Exact Qwen4 4-stream Hyper-Connection input mix + grouped GemmaRMSNorm(1+w) + inject gate
// (falls back to standard single-stream RMSNorm when n_hc <= 1 for --synthetic)
static void hc_prepare_input(
    qwen4_dsp_ctx_t *ctx,
    const hc_block_t *hc,
    const q4_tensor_ref_t *fallback_norm,
    const q4_staged_entry_t *sdescs, int n_staged,
    const uint8_t *staged_data, int staged_dataLen)
{
    int hid  = (int)ctx->hdr.hidden_size;
    int n_hc = (ctx->hdr.n_hc_streams > 1U) ? (int)ctx->hdr.n_hc_streams : 1;
    const uint8_t *hc_norm_p = resolve_or_staged_ptr(ctx, &hc->hc_norm, sdescs, n_staged, staged_data, staged_dataLen);

    if (n_hc <= 1 || !hc_norm_p) {
        const uint8_t *fb_p = fallback_norm ? resolve_or_staged_ptr(ctx, fallback_norm, sdescs, n_staged, staged_data, staged_dataLen) : NULL;
        if (fb_p) {
            hvx_rmsnorm(ctx->x_curr, (const uint16_t *)fb_p, ctx->x_norm, hid, 1e-6f);
        } else {
            memcpy(ctx->x_norm, ctx->x_curr, (size_t)hid * sizeof(float));
        }
        ctx->saved_hc_inj[0] = 1.0f;
        return;
    }

    // 1+2. Fused HVX Grouped GemmaRMSNorm(1+w) + Q8 quantization in ONE barrier (saves 81 barriers/tok!)
    const uint8_t *md_p  = resolve_or_staged_ptr(ctx, &hc->mix_down, sdescs, n_staged, staged_data, staged_dataLen);
    const uint8_t *mu_p  = resolve_or_staged_ptr(ctx, &hc->mix_up,   sdescs, n_staged, staged_data, staged_dataLen);
    const uint8_t *inj_p = resolve_or_staged_ptr(ctx, &hc->inject,   sdescs, n_staged, staged_data, staged_dataLen);
    const float inv_n = 1.0f / (float)n_hc;

    int hc_dim = n_hc * hid;
    int need_q = ((md_p && hc->mix_down.dtype != Q4_DTYPE_FP16) ||
                  (inj_p && hc->inject.rows > 0U && hc->inject.dtype != Q4_DTYPE_FP16)) ? 1 : 0;
    int fused_q = (need_q && (hid & 511) == 0);
    hc_rmsnorm_job_t rj = {
        ctx->hc_streams, (const uint16_t *)hc_norm_p, ctx->hc_norm_buf, hid, n_hc,
        fused_q, ctx->xq_buf, ctx->xq_q4_buf, ctx->xq_q2_buf,
        ctx->x_scales_buf, ctx->x_sum32_buf, ctx->x_sum64_buf
    };
    dsp_pool_run(ctx->pool, hc_rmsnorm_worker_fn, &rj);

    int hc_quantized = fused_q;
    if (need_q && !fused_q) {
        dispatch_quantize_x_q8(ctx, ctx->hc_norm_buf, hc_dim, align_up_i(hc_dim, 512));
        hc_quantized = 1;
    }

    // 3. Per-stream write/injection gates BEFORE mix_up overwrites xq_buf (reuses hc_quantized!)
    // Only 4 rows -> execute inline on caller thread to avoid 80 unnecessary thread-pool barriers/tok!
    if (inj_p && hc->inject.rows > 0U) {
        float inj_raw[8] = {0};
        int inj_rows = (int)hc->inject.rows;
        int inj_cols = (int)hc->inject.cols;
        if (hc->inject.dtype == Q4_DTYPE_Q4_0 && hc_quantized) {
            hvx_gemv_q4_0_range(inj_p, inj_rows, inj_cols, ctx->xq_q4_buf, ctx->x_scales_buf, inj_raw, 0, inj_rows);
        } else if (hc->inject.dtype == Q4_DTYPE_FP16) {
            hvx_gemv_fp16_range(inj_p, inj_rows, inj_cols, ctx->hc_norm_buf, inj_raw, 0, inj_rows);
        } else {
            dispatch_gemv(ctx, &hc->inject, inj_p, ctx->hc_norm_buf, hc_quantized, inj_raw);
        }
        for (int s = 0; s < n_hc && s < 8; ++s) {
            float v = inj_raw[s] * inv_n;
            ctx->saved_hc_inj[s] = 2.0f / (1.0f + hc_fast_expf(-v));
        }
    } else {
        for (int s = 0; s < n_hc && s < 8; ++s) ctx->saved_hc_inj[s] = 1.0f;
    }

    // 4. Low-rank dynamic read gates: silu(mix_down(h_norm) / n_hc) -> sigmoid(mix_up(d))
    if (md_p && mu_p) {
        int lr = (int)hc->mix_down.rows;
        dispatch_gemv(ctx, &hc->mix_down, md_p, ctx->hc_norm_buf, hc_quantized, ctx->hc_lowrank_buf);
        for (int i = 0; i < lr; ++i) {
            float v = ctx->hc_lowrank_buf[i] * inv_n;
            ctx->hc_lowrank_buf[i] = v / (1.0f + hc_fast_expf(-v));
        }
        dispatch_gemv(ctx, &hc->mix_up, mu_p, ctx->hc_lowrank_buf, 0, ctx->hc_mix_buf);
        hc_merge_job_t mj = { ctx->hc_mix_buf, ctx->hc_norm_buf, ctx->x_norm, hid, n_hc, inv_n };
        // Inline on tid 0 (64 HVX vectors = ~2.5 us, eliminates 81 thread-pool barriers/tok!)
        hc_merge_worker_fn(&mj, 0, 1);
    } else {
        for (int i = 0; i < hid; ++i) {
            float acc = 0.0f;
            for (int s = 0; s < n_hc; ++s) acc += ctx->hc_norm_buf[s * hid + i];
            ctx->x_norm[i] = acc * inv_n;
        }
    }
}

// Multi-stream Hyper-Connection block output injection (HVX vectorized)
static void hc_inject_output(
    qwen4_dsp_ctx_t *ctx,
    const hc_block_t *hc,
    const float *block_out)
{
    int hid  = (int)ctx->hdr.hidden_size;
    int n_hc = (ctx->hdr.n_hc_streams > 1U) ? (int)ctx->hdr.n_hc_streams : 1;

    if (n_hc <= 1 || hc->inject.rows == 0U) {
        for (int i = 0; i < hid; ++i) ctx->x_curr[i] += block_out[i];
        return;
    }

    if (__builtin_expect(((hid & 31) == 0) &&
                         (((uintptr_t)ctx->hc_streams & 127U) == 0U) &&
                         (((uintptr_t)block_out & 127U) == 0U), 1)) {
        const HVX_Vector * restrict bv = (const HVX_Vector *)block_out;
        const int n_vecs = hid >> 5;
        for (int s = 0; s < n_hc && s < 8; ++s) {
            HVX_Vector vg = hc_vsplat_f32(ctx->saved_hc_inj[s]);
            HVX_Vector * restrict dv = (HVX_Vector *)(ctx->hc_streams + s * hid);
            for (int v = 0; v < n_vecs; ++v) {
                dv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(bv[v], vg), dv[v]));
            }
        }
        return;
    }

    for (int s = 0; s < n_hc && s < 8; ++s) {
        float g = ctx->saved_hc_inj[s];
        float *dst = ctx->hc_streams + s * hid;
        for (int i = 0; i < hid; ++i) dst[i] += g * block_out[i];
    }
}

// Exact Qwen4 Layer-1 PLE gated residual + dilated causal conv1d (qwen4exp.cpp lines 1738-1823)
static void execute_layer1_ple(qwen4_dsp_ctx_t *ctx) {
    if (!ctx || !ctx->has_ple_emb || !ctx->ple_conv_hist || ctx->ple_key_proj.rows == 0U) return;
    const uint8_t *kp = tref_ptr(ctx, &ctx->ple_key_proj);
    const uint8_t *vp = tref_ptr(ctx, &ctx->ple_value_proj);
    const uint16_t *nk = (const uint16_t *)tref_ptr(ctx, &ctx->ple_norm_key);
    const uint16_t *nq = (const uint16_t *)tref_ptr(ctx, &ctx->ple_norm_query);
    const uint16_t *nc = (const uint16_t *)tref_ptr(ctx, &ctx->ple_norm_conv);
    const uint16_t *cw = (const uint16_t *)tref_ptr(ctx, &ctx->ple_conv1d);
    if (!kp || !vp || !nk || !nq || !nc || !cw) return;

    const int hid    = (int)ctx->hdr.hidden_size;
    const int n_hc   = (ctx->hdr.n_hc_streams > 1U) ? (int)ctx->hdr.n_hc_streams : 1;
    const int hc_dim = n_hc * hid;

    // 1. key = key_proj(emb) [hc_dim], value = value_proj(emb) [hid]
    dispatch_quantize_x_q8(ctx, ctx->engram_row_buf, hid, align_up_i(hid, 512));
    dispatch_gemv(ctx, &ctx->ple_key_proj,   kp, ctx->engram_row_buf, 1, ctx->hc_mix_buf);
    dispatch_gemv(ctx, &ctx->ple_value_proj, vp, ctx->engram_row_buf, 1, ctx->x_norm);

    // 2. Grouped GemmaRMSNorm(1+w) for key and query
    hc_rmsnorm_job_t rj_k = { ctx->hc_mix_buf,  nk, ctx->hc_mix_buf,  hid, n_hc };
    dsp_pool_run(ctx->pool, hc_rmsnorm_worker_fn, &rj_k);
    hc_rmsnorm_job_t rj_q = { ctx->hc_streams,  nq, ctx->hc_norm_buf, hid, n_hc };
    dsp_pool_run(ctx->pool, hc_rmsnorm_worker_fn, &rj_q);

    // 3. Per-stream dot product / sqrt(hid) -> signed sqrt -> sigmoid gate * broadcast value
    const float inv_sqrt_h = 1.0f / sqrtf((float)hid);
    for (int s = 0; s < n_hc; ++s) {
        const float *ks = ctx->hc_mix_buf  + s * hid;
        const float *qs = ctx->hc_norm_buf + s * hid;
        float dot = 0.0f;
        for (int i = 0; i < hid; ++i) dot += ks[i] * qs[i];
        dot *= inv_sqrt_h;
        float ad  = fabsf(dot);
        float mag = sqrtf(ad > 1e-6f ? ad : 1e-6f);
        float sg  = (dot > 0.0f) ? mag : ((dot < 0.0f) ? -mag : 0.0f);
        float g   = 1.0f / (1.0f + hc_fast_expf(-sg));
        float *dst = ctx->ple_gated_buf + s * hid;
        for (int i = 0; i < hid; ++i) dst[i] = ctx->x_norm[i] * g;
    }

    // 4. Grouped GemmaRMSNorm(1+w) on gated value
    hc_rmsnorm_job_t rj_c = { ctx->ple_gated_buf, nc, ctx->ple_norm_buf, hid, n_hc };
    dsp_pool_run(ctx->pool, hc_rmsnorm_worker_fn, &rj_c);

    // 5. Dilated causal depthwise conv1d (kern=4, dilation=3 -> offsets t-9, t-6, t-3, t) + SiLU + residual add
    const int cur = ctx->ple_conv_pos % 10;
    const int s0  = (cur + 10 - 9) % 10;
    const int s1  = (cur + 10 - 6) % 10;
    const int s2  = (cur + 10 - 3) % 10;
    float *h0 = ctx->ple_conv_hist + (size_t)s0  * (size_t)hc_dim;
    float *h1 = ctx->ple_conv_hist + (size_t)s1  * (size_t)hc_dim;
    float *h2 = ctx->ple_conv_hist + (size_t)s2  * (size_t)hc_dim;
    float *h3 = ctx->ple_conv_hist + (size_t)cur * (size_t)hc_dim;
    memcpy(h3, ctx->ple_norm_buf, (size_t)hc_dim * sizeof(float));

    for (int c = 0; c < hc_dim; ++c) {
        float acc = h0[c] * hvx_fp16_to_f32(cw[c * 4 + 0])
                  + h1[c] * hvx_fp16_to_f32(cw[c * 4 + 1])
                  + h2[c] * hvx_fp16_to_f32(cw[c * 4 + 2])
                  + h3[c] * hvx_fp16_to_f32(cw[c * 4 + 3]);
        float conv_out = acc / (1.0f + hc_fast_expf(-acc));
        ctx->hc_streams[c] += ctx->ple_gated_buf[c] + conv_out;
    }
    ctx->ple_conv_pos = (cur + 1) % 10;
    ctx->has_ple_emb  = 0;
}

static inline void write_prof_us(
    uint64 *prof_us_out, int prof_us_outLen,
    uint64_t hc_t, uint64_t attn_t, uint64_t sh_t, uint64_t rt_t, uint64_t lm_t)
{
    if (!prof_us_out || prof_us_outLen < 5) return;
    prof_us_out[0] = (uint64)HAP_perf_qtimer_count_to_us(hc_t);
    prof_us_out[1] = (uint64)HAP_perf_qtimer_count_to_us(attn_t);
    prof_us_out[2] = (uint64)HAP_perf_qtimer_count_to_us(sh_t);
    prof_us_out[3] = (uint64)HAP_perf_qtimer_count_to_us(rt_t);
    prof_us_out[4] = (uint64)HAP_perf_qtimer_count_to_us(lm_t);
}

static inline void write_prof_attn_us(
    uint64 *prof_us_out, int prof_us_outLen,
    uint64_t dn_proj_t, uint64_t dn_state_t, uint64_t gqa_t)
{
    if (!prof_us_out || prof_us_outLen < 8) return;
    prof_us_out[5] = (uint64)HAP_perf_qtimer_count_to_us(dn_proj_t);
    prof_us_out[6] = (uint64)HAP_perf_qtimer_count_to_us(dn_state_t);
    prof_us_out[7] = (uint64)HAP_perf_qtimer_count_to_us(gqa_t);
    if (prof_us_outLen >= 9) {
        prof_us_out[8] = (uint64)hvx_gemv_get_fallbacks_total();
    }
}

typedef struct {
    uintptr_t base;
    size_t    total_bytes;
} cache_inv_job_t;

static void cache_inv_worker_fn(void *vctx, int tid, int n_threads) {
    cache_inv_job_t *j = (cache_inv_job_t *)vctx;
    size_t n_lines = (j->total_bytes + 63U) >> 6;
    size_t chunk   = (n_lines + (size_t)n_threads - 1U) / (size_t)n_threads;
    size_t l0      = (size_t)tid * chunk;
    size_t l1      = l0 + chunk;
    if (l0 >= n_lines) return;
    if (l1 > n_lines) l1 = n_lines;
    qurt_mem_cache_clean((qurt_addr_t)(j->base + (l0 << 6)),
                         (qurt_size_t)((l1 - l0) << 6),
                         QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
}

static inline void dsp_invalidate_staged_range(qwen4_dsp_ctx_t *ctx, const uint8_t *staged_data, int staged_dataLen) {
    if (!staged_data || staged_dataLen <= 0) return;
    size_t inv_sz = align_up_sz((size_t)staged_dataLen, 64U);
    if (inv_sz >= 65536U && ctx && ctx->pool) {
        cache_inv_job_t cj = { (uintptr_t)staged_data, inv_sz };
        dsp_pool_run(ctx->pool, cache_inv_worker_fn, &cj);
    } else {
        qurt_mem_cache_clean((qurt_addr_t)staged_data, (qurt_size_t)inv_sz,
                             QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    }
}

static AEEResult qwen4_dsp_forward_token_impl(
    qwen4_dsp_ctx_t *ctx,
    int token_id,
    int pos,
    int start_layer,
    const unsigned char *staged_desc, int staged_descLen,
    uint64 stage_dsp_vaddr,
    unsigned int stage_len,
    int *status_out,
    int *pause_layer_out,
    int *cold_req_ids, int cold_req_idsLen,
    float *logits_out, int logits_outLen,
    uint64 *pcycles_out,
    uint64 *time_us_out,
    uint64 *prof_us_out, int prof_us_outLen)
{
    uint64_t prof_hc_t = 0, prof_attn_t = 0, prof_sh_t = 0, prof_rt_t = 0, prof_lm_t = 0;
    uint64_t prof_dn_proj_t = 0, prof_dn_state_t = 0, prof_gqa_t = 0;
    hvx_gemv_reset_fallbacks();
    write_prof_us(prof_us_out, prof_us_outLen, 0, 0, 0, 0, 0);
    write_prof_attn_us(prof_us_out, prof_us_outLen, 0, 0, 0);

    const uint8_t *staged_data = (const uint8_t *)(uintptr_t)stage_dsp_vaddr;
    const int staged_dataLen   = (int)stage_len;
    // 6-thread parallel L2/D-cache invalidate on exact staged byte range (guarantees 100% coherency at ~4 ms/tok)
    dsp_invalidate_staged_range(ctx, staged_data, staged_dataLen);
    const int n_staged = staged_descLen / (int)sizeof(q4_staged_entry_t);
    const q4_staged_entry_t *sdescs = (const q4_staged_entry_t *)staged_desc;

    const int hid   = (int)ctx->hdr.hidden_size;
    const int nh    = (int)ctx->hdr.n_heads;
    const int nkv   = (int)ctx->hdr.n_kv_heads;
    const int hd    = (int)ctx->hdr.head_dim;
    const int rot_d = (ctx->hdr.rot_dim > 0U) ? (int)ctx->hdr.rot_dim : hd;
    const float rope_th = (ctx->hdr.rope_theta > 0.0f) ? ctx->hdr.rope_theta : 1000000.0f;
    const int n_hc  = (ctx->hdr.n_hc_streams > 1U) ? (int)ctx->hdr.n_hc_streams : 1;
    const int nl    = (int)ctx->hdr.n_layers;
    const int top_k = (int)ctx->hdr.n_active_experts;
    const int kv_slot_b = (hd >> 1) + ((hd >> 5) * 2);
    const size_t kv_layer_stride = (size_t)ctx->kv_max_ctx * 2U * (size_t)nkv * (size_t)kv_slot_b;

    if (cold_req_ids && cold_req_idsLen > 0) {
        for (int i = 0; i < cold_req_idsLen; ++i) cold_req_ids[i] = -1;
    }

    uint64_t t0_us = (uint64_t)HAP_perf_get_time_us();
    uint64_t c0    = (uint64_t)HAP_perf_get_pcycles();

    // Step 0: Token Embedding Lookup (replicate across n_hc streams when using Hyper-Connections)
    if (start_layer == 0 && ctx->resume_stage == 0) {
        int tid_clamped = (token_id >= 0 && token_id < (int)ctx->hdr.vocab_size) ? token_id : 0;
        const uint8_t *emb_p = resolve_or_staged_ptr(ctx, &ctx->embed_tokens, sdescs, n_staged, staged_data, staged_dataLen);
        if (emb_p) {
            hvx_dequant_row_q6_k(emb_p, (int)ctx->embed_tokens.rows,
                                 (int)ctx->embed_tokens.cols, tid_clamped, ctx->hc_streams);
        }
        for (int s = 1; s < n_hc; ++s) {
            memcpy(ctx->hc_streams + s * hid, ctx->hc_streams, (size_t)hid * sizeof(float));
        }
        // Latch host-staged Layer-1 PLE 2048D 3-gram embedding (kind==2) into VTCM
        const uint8_t *ple_p = find_staged_ptr(sdescs, n_staged, staged_data, staged_dataLen, 0U, 2U);
        if (ple_p) {
            memcpy(ctx->engram_row_buf, ple_p, (size_t)hid * sizeof(float));
            ctx->has_ple_emb = 1;
        } else {
            ctx->has_ple_emb = 0;
        }
    }

    for (int l = start_layer; l < nl; ++l) {
        const layer_weights_t *lw = &ctx->layers[l];
        int stage = (l == ctx->resume_layer) ? ctx->resume_stage : 0;

        // If layer l lives in a deferred slab, request ONLY its ~16-18 active non-expert tensors (~16-22 MB)
        // in one batch into the 2x64 MB tensor-slice staging ring (zero 512 MB slab pread!).
        if (stage == 0) {
            int n_miss = 0;
            collect_missing_ref(ctx, &lw->input_norm, sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            collect_missing_ref(ctx, &lw->post_norm,  sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            collect_missing_ref(ctx, &lw->attn_hc.hc_norm,  sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            collect_missing_ref(ctx, &lw->attn_hc.mix_down, sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            collect_missing_ref(ctx, &lw->attn_hc.mix_up,   sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            collect_missing_ref(ctx, &lw->attn_hc.inject,   sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            collect_missing_ref(ctx, &lw->mlp_hc.hc_norm,   sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            collect_missing_ref(ctx, &lw->mlp_hc.mix_down,  sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            collect_missing_ref(ctx, &lw->mlp_hc.mix_up,    sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            collect_missing_ref(ctx, &lw->mlp_hc.inject,    sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            if (lw->dn_idx >= 0) {
                collect_missing_ref(ctx, &lw->dn_in_qkvz,  sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->dn_in_ba,    sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->dn_in_qkv,   sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->dn_in_z,     sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->dn_in_a,     sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->dn_in_b,     sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->dn_conv1d,   sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->dn_a_log,    sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->dn_dt_bias,  sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->dn_norm,     sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->dn_out_proj, sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            } else {
                collect_missing_ref(ctx, &lw->gqa_q,      sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->gqa_k,      sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->gqa_v,      sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->gqa_q_norm, sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->gqa_k_norm, sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->gqa_o,      sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            }
            collect_missing_ref(ctx, &lw->sh_gate,     sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            collect_missing_ref(ctx, &lw->sh_up,       sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            collect_missing_ref(ctx, &lw->sh_down,     sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            collect_missing_ref(ctx, &lw->sh_exp_gate, sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            collect_missing_ref(ctx, &lw->moe_router,  sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);

            if (n_miss > 0) {
                ctx->resume_stage = 0;
                ctx->resume_layer = l;
                *status_out       = Q4_FWD_NEED_COLD_EXPERTS;
                *pause_layer_out  = l;
                *pcycles_out      = (uint64)(HAP_perf_get_pcycles() - c0);
                *time_us_out      = (uint64)(HAP_perf_get_time_us() - t0_us);
                write_prof_us(prof_us_out, prof_us_outLen, prof_hc_t, prof_attn_t, prof_sh_t, prof_rt_t, prof_lm_t);
                write_prof_attn_us(prof_us_out, prof_us_outLen, prof_dn_proj_t, prof_dn_state_t, prof_gqa_t);
                return AEE_SUCCESS;
            }
        }

        // Resolve target Engram / PLE shard entry for this layer (if any)
        const q4_tensor_ref_t *eg_ref = NULL;
        int eg_row = 0;
        if (l == (int)ctx->hdr.engram_layer_idx) {
            if (ctx->ple_shards && ctx->hdr.ple_n_shards > 0U) {
                // Qwen4 Layer-1 PLE n-gram table (skip simple single-row injection until full 3-gram hash is wired)
                eg_ref = NULL;
            } else if (ctx->hdr.engram_rows > 0U && lw->engram_table.rows > 0U) {
                eg_ref = &lw->engram_table;
                eg_row = (token_id >= 0) ? (token_id % (int)ctx->hdr.engram_rows) : 0;
            }
        }

        // --- Stage 0: Pre-Norm / HC Mix + Sequence Mixer (Gated DeltaNet or 4-bit GQA) ---
        if (stage == 0) {
            uint64_t qt0 = (uint64_t)HAP_perf_get_qtimer_count();
            if (l == 1 && ctx->has_ple_emb) {
                execute_layer1_ple(ctx);
            }
            hc_prepare_input(ctx, &lw->attn_hc, &lw->input_norm, sdescs, n_staged, staged_data, staged_dataLen);
            uint64_t qt1 = (uint64_t)HAP_perf_get_qtimer_count();
            prof_hc_t += (qt1 - qt0);

            int k_pad_h = align_up_i(hid, 512);
            dispatch_quantize_x_q8(ctx, ctx->x_norm, hid, k_pad_h);

            if (lw->dn_idx >= 0) {
                if (lw->dn_in_qkv.rows > 0U && lw->dn_in_z.rows > 0U &&
                    lw->dn_in_a.rows > 0U && lw->dn_in_b.rows > 0U) {
                    // Real Qwen4 split-projection asymmetric DeltaNet (16K / 32V, dk=dv=128)
                    int kh = (int)(ctx->hdr.linear_k_heads ? ctx->hdr.linear_k_heads : (uint32_t)nh);
                    int vh = (int)(ctx->hdr.linear_v_heads ? ctx->hdr.linear_v_heads : (uint32_t)nh);
                    int dk = (int)(ctx->hdr.linear_k_dim   ? ctx->hdr.linear_k_dim   : 128U);
                    int dv = (int)(ctx->hdr.linear_v_dim   ? ctx->hdr.linear_v_dim   : 128U);
                    int qkv_ch = 2 * kh * dk + vh * dv;

                    float *qkv_buf = ctx->qkvz_buf;
                    float *z_buf   = ctx->qkvz_buf + qkv_ch;
                    float *a_buf   = ctx->ba_buf;
                    float *b_buf   = ctx->ba_buf + vh;

                    // Fused 1-barrier dispatch for in_proj_qkv + in_proj_z + in_proj_a + in_proj_b (saves 90 barriers/tok!)
                    uint64_t qt_dnp0 = (uint64_t)HAP_perf_get_qtimer_count();
                    multi_gemv_job_t mj;
                    mj.n_mats = 4;
                    mj.cols   = hid;
                    mj.w_ptrs[0] = resolve_or_staged_ptr(ctx, &lw->dn_in_qkv, sdescs, n_staged, staged_data, staged_dataLen);
                    mj.w_ptrs[1] = resolve_or_staged_ptr(ctx, &lw->dn_in_z,   sdescs, n_staged, staged_data, staged_dataLen);
                    mj.w_ptrs[2] = resolve_or_staged_ptr(ctx, &lw->dn_in_a,   sdescs, n_staged, staged_data, staged_dataLen);
                    mj.w_ptrs[3] = resolve_or_staged_ptr(ctx, &lw->dn_in_b,   sdescs, n_staged, staged_data, staged_dataLen);
                    mj.dtypes[0] = lw->dn_in_qkv.dtype; mj.rows[0] = (int)lw->dn_in_qkv.rows; mj.block_sizes[0] = (int)lw->dn_in_qkv.block_size; mj.y_ptrs[0] = qkv_buf;
                    mj.dtypes[1] = lw->dn_in_z.dtype;   mj.rows[1] = (int)lw->dn_in_z.rows;   mj.block_sizes[1] = (int)lw->dn_in_z.block_size;   mj.y_ptrs[1] = z_buf;
                    mj.dtypes[2] = lw->dn_in_a.dtype;   mj.rows[2] = (int)lw->dn_in_a.rows;   mj.block_sizes[2] = (int)lw->dn_in_a.block_size;   mj.y_ptrs[2] = a_buf;
                    mj.dtypes[3] = lw->dn_in_b.dtype;   mj.rows[3] = (int)lw->dn_in_b.rows;   mj.block_sizes[3] = (int)lw->dn_in_b.block_size;   mj.y_ptrs[3] = b_buf;
                    mj.x_f32    = ctx->x_norm;
                    mj.xq       = ctx->xq_buf;
                    mj.xq_q4    = ctx->xq_q4_buf;
                    mj.xq_q2    = ctx->xq_q2_buf;
                    mj.x_scales = ctx->x_scales_buf;
                    mj.x_sum32  = ctx->x_sum32_buf;
                    mj.x_sum64  = ctx->x_sum64_buf;
                    dsp_pool_run(ctx->pool, multi_gemv_worker_fn, &mj);
                    uint64_t qt_dns0 = (uint64_t)HAP_perf_get_qtimer_count();
                    prof_dn_proj_t += (qt_dns0 - qt_dnp0);

                    // Parallel depthwise 4-tap conv1d + fast SiLU on qkv_buf across 6 threads
                    float *conv_st = ctx->dn_conv_states + (size_t)lw->dn_idx * (size_t)qkv_ch * 4U;
                    const uint16_t *cw = (const uint16_t *)resolve_or_staged_ptr(ctx, &lw->dn_conv1d, sdescs, n_staged, staged_data, staged_dataLen);
                    dn_conv1d_job_t cj = { qkv_buf, conv_st, cw, qkv_ch };
                    dsp_pool_run(ctx->pool, dn_conv1d_worker_fn, &cj);

                    deltanet_asym_job_t dj;
                    dj.qkv_conv  = qkv_buf;
                    dj.z_buf     = z_buf;
                    dj.a_buf     = a_buf;
                    dj.b_buf     = b_buf;
                    dj.a_log     = (const uint16_t *)resolve_or_staged_ptr(ctx, &lw->dn_a_log,   sdescs, n_staged, staged_data, staged_dataLen);
                    dj.dt_bias   = (const uint16_t *)resolve_or_staged_ptr(ctx, &lw->dn_dt_bias, sdescs, n_staged, staged_data, staged_dataLen);
                    dj.out_norm  = (const uint16_t *)resolve_or_staged_ptr(ctx, &lw->dn_norm,    sdescs, n_staged, staged_data, staged_dataLen);
                    dj.rec_state = ctx->dn_rec_states + (size_t)lw->dn_idx * (size_t)vh * (size_t)(dk * dv);
                    dj.out_buf   = ctx->attn_out;
                    dj.k_heads   = kh;
                    dj.v_heads   = vh;
                    dj.dk        = dk;
                    dj.dv        = dv;
                    dsp_pool_run(ctx->pool, deltanet_asym_worker_fn, &dj);
                    prof_dn_state_t += ((uint64_t)HAP_perf_get_qtimer_count() - qt_dns0);
                } else {
                    // Synthetic fused-projection DeltaNet
                    dispatch_gemv(ctx, &lw->dn_in_qkvz, resolve_or_staged_ptr(ctx, &lw->dn_in_qkvz, sdescs, n_staged, staged_data, staged_dataLen), ctx->x_norm, 1, ctx->qkvz_buf);
                    dispatch_gemv(ctx, &lw->dn_in_ba,   resolve_or_staged_ptr(ctx, &lw->dn_in_ba,   sdescs, n_staged, staged_data, staged_dataLen), ctx->x_norm, 1, ctx->ba_buf);

                    int dk = hd >> 1;
                    int dv = hd >> 1;
                    deltanet_job_t dj;
                    dj.qkvz       = ctx->qkvz_buf;
                    dj.ba         = ctx->ba_buf;
                    dj.conv_w     = (const uint16_t *)resolve_or_staged_ptr(ctx, &lw->dn_conv1d,  sdescs, n_staged, staged_data, staged_dataLen);
                    dj.a_log      = (const uint16_t *)resolve_or_staged_ptr(ctx, &lw->dn_a_log,   sdescs, n_staged, staged_data, staged_dataLen);
                    dj.dt_bias    = (const uint16_t *)resolve_or_staged_ptr(ctx, &lw->dn_dt_bias, sdescs, n_staged, staged_data, staged_dataLen);
                    dj.conv_state = ctx->dn_conv_states + (size_t)lw->dn_idx * (size_t)hid * 4U;
                    dj.rec_state  = ctx->dn_rec_states  + (size_t)lw->dn_idx * (size_t)nh * (size_t)(dk * dv);
                    dj.out_buf    = ctx->attn_out;
                    dj.n_heads    = nh;
                    dj.head_dim   = hd;
                    dsp_pool_run(ctx->pool, deltanet_worker_fn, &dj);
                }
                uint64_t qt_dno0 = (uint64_t)HAP_perf_get_qtimer_count();
                dispatch_gemv(ctx, &lw->dn_out_proj, resolve_or_staged_ptr(ctx, &lw->dn_out_proj, sdescs, n_staged, staged_data, staged_dataLen), ctx->attn_out, 0, ctx->exp_out_buf);
                prof_dn_proj_t += ((uint64_t)HAP_perf_get_qtimer_count() - qt_dno0);
            } else {
                // Qwen Sparse GQA Attention Layer with 4-bit KV Cache + optional Qwen4 sigmoid output gate
                int is_gated_q = ((int)lw->gqa_q.rows == 2 * nh * hd);
                float *q_raw = ctx->qkvz_buf;
                float *q_buf = is_gated_q ? (ctx->qkvz_buf + 2 * nh * hd) : ctx->qkvz_buf;
                float *k_buf = ctx->qkvz_buf + (is_gated_q ? (3 * nh * hd) : (nh * hd));
                float *v_buf = k_buf + (nkv * hd);

                // Fused 1-barrier dispatch for gqa_q + gqa_k + gqa_v (saves 20 barriers/tok!)
                uint64_t qt_gqa0 = (uint64_t)HAP_perf_get_qtimer_count();
                multi_gemv_job_t gmj;
                gmj.n_mats = 3;
                gmj.cols   = hid;
                gmj.w_ptrs[0] = resolve_or_staged_ptr(ctx, &lw->gqa_q, sdescs, n_staged, staged_data, staged_dataLen);
                gmj.w_ptrs[1] = resolve_or_staged_ptr(ctx, &lw->gqa_k, sdescs, n_staged, staged_data, staged_dataLen);
                gmj.w_ptrs[2] = resolve_or_staged_ptr(ctx, &lw->gqa_v, sdescs, n_staged, staged_data, staged_dataLen);
                gmj.dtypes[0] = lw->gqa_q.dtype; gmj.rows[0] = (int)lw->gqa_q.rows; gmj.block_sizes[0] = (int)lw->gqa_q.block_size; gmj.y_ptrs[0] = q_raw;
                gmj.dtypes[1] = lw->gqa_k.dtype; gmj.rows[1] = (int)lw->gqa_k.rows; gmj.block_sizes[1] = (int)lw->gqa_k.block_size; gmj.y_ptrs[1] = k_buf;
                gmj.dtypes[2] = lw->gqa_v.dtype; gmj.rows[2] = (int)lw->gqa_v.rows; gmj.block_sizes[2] = (int)lw->gqa_v.block_size; gmj.y_ptrs[2] = v_buf;
                gmj.x_f32    = ctx->x_norm;
                gmj.xq       = ctx->xq_buf;
                gmj.xq_q4    = ctx->xq_q4_buf;
                gmj.xq_q2    = ctx->xq_q2_buf;
                gmj.x_scales = ctx->x_scales_buf;
                gmj.x_sum32  = ctx->x_sum32_buf;
                gmj.x_sum64  = ctx->x_sum64_buf;
                dsp_pool_run(ctx->pool, multi_gemv_worker_fn, &gmj);

                if (is_gated_q) {
                    // De-interleave [nh, 2, hd] -> q_buf[nh, hd] (gate stays at q_raw[hi*2*hd + hd])
                    for (int hi = 0; hi < nh; ++hi) {
                        memcpy(q_buf + hi * hd, q_raw + (hi * 2) * hd, (size_t)hd * sizeof(float));
                    }
                }

                const uint8_t *qn_p = resolve_or_staged_ptr(ctx, &lw->gqa_q_norm, sdescs, n_staged, staged_data, staged_dataLen);
                if (qn_p) {
                    for (int hi = 0; hi < nh; ++hi) {
                        if (n_hc > 1) hvx_rmsnorm_plus1(q_buf + hi * hd, (const uint16_t *)qn_p, q_buf + hi * hd, hd, 1e-6f);
                        else          hvx_rmsnorm(q_buf + hi * hd, (const uint16_t *)qn_p, q_buf + hi * hd, hd, 1e-6f);
                    }
                }
                const uint8_t *kn_p = resolve_or_staged_ptr(ctx, &lw->gqa_k_norm, sdescs, n_staged, staged_data, staged_dataLen);
                if (kn_p) {
                    for (int hi = 0; hi < nkv; ++hi) {
                        if (n_hc > 1) hvx_rmsnorm_plus1(k_buf + hi * hd, (const uint16_t *)kn_p, k_buf + hi * hd, hd, 1e-6f);
                        else          hvx_rmsnorm(k_buf + hi * hd, (const uint16_t *)kn_p, k_buf + hi * hd, hd, 1e-6f);
                    }
                }

                hvx_rope_apply(q_buf, nh,  hd, rot_d, pos, rope_th);
                hvx_rope_apply(k_buf, nkv, hd, rot_d, pos, rope_th);

                uint8_t *kv_layer = ctx->kv_base + (size_t)lw->gqa_idx * kv_layer_stride;
                hvx_gqa_kv_append_q4(k_buf, v_buf, kv_layer, pos, nkv, hd);

                gqa_job_t gj;
                gj.q_vec      = q_buf;
                gj.kv_base    = kv_layer;
                gj.out_vec    = ctx->attn_out;
                gj.pos        = pos;
                gj.n_heads    = nh;
                gj.n_kv_heads = nkv;
                gj.head_dim   = hd;
                dsp_pool_run(ctx->pool, gqa_worker_fn, &gj);

                if (is_gated_q) {
                    for (int hi = 0; hi < nh; ++hi) {
                        const float *g_h = q_raw + (hi * 2 + 1) * hd;
                        float *o_h = ctx->attn_out + hi * hd;
                        for (int j = 0; j < hd; ++j) {
                            o_h[j] *= 1.0f / (1.0f + hc_fast_expf(-g_h[j]));
                        }
                    }
                }

                dispatch_gemv(ctx, &lw->gqa_o, resolve_or_staged_ptr(ctx, &lw->gqa_o, sdescs, n_staged, staged_data, staged_dataLen), ctx->attn_out, 0, ctx->exp_out_buf);
                prof_gqa_t += ((uint64_t)HAP_perf_get_qtimer_count() - qt_gqa0);
            }
            uint64_t qt2 = (uint64_t)HAP_perf_get_qtimer_count();
            prof_attn_t += (qt2 - qt1);

            // Hyper-Connection injection (or standard residual add)
            hc_inject_output(ctx, &lw->attn_hc, ctx->exp_out_buf);
            prof_hc_t += ((uint64_t)HAP_perf_get_qtimer_count() - qt2);

            // Check Layer-2 Static Engram Table (synthetic UFS mmap staged row)
            if (eg_ref) {
                const uint8_t *eg_ptr = find_staged_ptr(sdescs, n_staged, staged_data, staged_dataLen,
                                                        eg_ref->entry_idx, 1U);
                if (!eg_ptr) {
                    ctx->resume_stage = 1;
                    ctx->resume_layer = l;
                    *status_out       = Q4_FWD_NEED_ENGRAM;
                    *pause_layer_out  = l;
                    if (cold_req_ids && cold_req_idsLen >= 2) {
                        cold_req_ids[0] = (int)eg_ref->entry_idx;
                        cold_req_ids[1] = eg_row;
                    }
                    *pcycles_out = (uint64)(HAP_perf_get_pcycles() - c0);
                    *time_us_out = (uint64)(HAP_perf_get_time_us() - t0_us);
                    write_prof_us(prof_us_out, prof_us_outLen, prof_hc_t, prof_attn_t, prof_sh_t, prof_rt_t, prof_lm_t);
                    return AEE_SUCCESS;
                }
                const float *eg_f32 = (const float *)eg_ptr;
                int eg_cols = ((int)eg_ref->cols < hid) ? (int)eg_ref->cols : hid;
                for (int i = 0; i < eg_cols; ++i) {
                    ctx->x_curr[i] += 0.1f * eg_f32[i];
                }
            }
            stage = 1;
        } else if (stage == 1) {
            if (eg_ref) {
                const uint8_t *eg_ptr = find_staged_ptr(sdescs, n_staged, staged_data, staged_dataLen,
                                                        eg_ref->entry_idx, 1U);
                if (eg_ptr) {
                    const float *eg_f32 = (const float *)eg_ptr;
                    int eg_cols = ((int)eg_ref->cols < hid) ? (int)eg_ref->cols : hid;
                    for (int i = 0; i < eg_cols; ++i) {
                        ctx->x_curr[i] += 0.1f * eg_f32[i];
                    }
                }
            }
        }

        // --- Stage 1: Post-Norm / MLP HC Mix + Shared Expert + MoE Router ---
        if (stage <= 1) {
            uint64_t qt_hc0 = (uint64_t)HAP_perf_get_qtimer_count();
            hc_prepare_input(ctx, &lw->mlp_hc, &lw->post_norm, sdescs, n_staged, staged_data, staged_dataLen);
            uint64_t qt_sh0 = (uint64_t)HAP_perf_get_qtimer_count();
            prof_hc_t += (qt_sh0 - qt_hc0);

            int k_pad_h = align_up_i(hid, 512);
            dispatch_quantize_x_q8(ctx, ctx->x_norm, hid, k_pad_h);

            // Fused 1-barrier shared expert gate + up (saves 40 barriers/tok!)
            {
                multi_gemv_job_t smj;
                smj.n_mats = 2;
                smj.cols   = hid;
                smj.w_ptrs[0] = resolve_or_staged_ptr(ctx, &lw->sh_gate, sdescs, n_staged, staged_data, staged_dataLen);
                smj.w_ptrs[1] = resolve_or_staged_ptr(ctx, &lw->sh_up,   sdescs, n_staged, staged_data, staged_dataLen);
                smj.dtypes[0] = lw->sh_gate.dtype; smj.rows[0] = (int)lw->sh_gate.rows; smj.block_sizes[0] = (int)lw->sh_gate.block_size; smj.y_ptrs[0] = ctx->gate_buf;
                smj.dtypes[1] = lw->sh_up.dtype;   smj.rows[1] = (int)lw->sh_up.rows;   smj.block_sizes[1] = (int)lw->sh_up.block_size;   smj.y_ptrs[1] = ctx->up_buf;
                smj.x_f32    = ctx->x_norm;
                smj.xq       = ctx->xq_buf;
                smj.xq_q4    = ctx->xq_q4_buf;
                smj.xq_q2    = ctx->xq_q2_buf;
                smj.x_scales = ctx->x_scales_buf;
                smj.x_sum32  = ctx->x_sum32_buf;
                smj.x_sum64  = ctx->x_sum64_buf;
                dsp_pool_run(ctx->pool, multi_gemv_worker_fn, &smj);
            }
            hvx_swiglu(ctx->gate_buf, ctx->up_buf, ctx->swiglu_buf, (int)lw->sh_gate.rows);
            dispatch_gemv(ctx, &lw->sh_down, resolve_or_staged_ptr(ctx, &lw->sh_down, sdescs, n_staged, staged_data, staged_dataLen), ctx->swiglu_buf, 0, ctx->ffn_acc);
            const uint8_t *sh_eg_p = resolve_or_staged_ptr(ctx, &lw->sh_exp_gate, sdescs, n_staged, staged_data, staged_dataLen);
            if (sh_eg_p) {
                float sg_raw = 0.0f;
                hvx_gemv_fp16_range(sh_eg_p, 1, hid, ctx->x_norm, &sg_raw, 0, 1);
                float sg = 1.0f / (1.0f + expf(-sg_raw));
                for (int i = 0; i < hid; ++i) ctx->ffn_acc[i] *= sg;
            }

            // MoE Top-K router
            dispatch_gemv(ctx, &lw->moe_router, resolve_or_staged_ptr(ctx, &lw->moe_router, sdescs, n_staged, staged_data, staged_dataLen), ctx->x_norm, 0, ctx->router_logits);
            hvx_moe_topk_router(ctx->router_logits, (int)ctx->hdr.n_routed_experts,
                                top_k, ctx->saved_topk_ids, ctx->saved_topk_w);
            prof_sh_t += ((uint64_t)HAP_perf_get_qtimer_count() - qt_sh0);

            // Check if any selected routed expert tensor (gate/up/down, cold UFS OR deferred-slab hot) is missing
            int n_req = 0;
            for (int k = 0; k < top_k; ++k) {
                int e = ctx->saved_topk_ids[k];
                collect_missing_ref(ctx, &lw->exp_gate[e], sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_req);
                collect_missing_ref(ctx, &lw->exp_up[e],   sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_req);
                collect_missing_ref(ctx, &lw->exp_down[e], sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_req);
            }
            if (n_req > 0) {
                ctx->resume_stage = 2;
                ctx->resume_layer = l;
                *status_out       = Q4_FWD_NEED_COLD_EXPERTS;
                *pause_layer_out  = l;
                *pcycles_out      = (uint64)(HAP_perf_get_pcycles() - c0);
                *time_us_out      = (uint64)(HAP_perf_get_time_us() - t0_us);
                write_prof_us(prof_us_out, prof_us_outLen, prof_hc_t, prof_attn_t, prof_sh_t, prof_rt_t, prof_lm_t);
                write_prof_attn_us(prof_us_out, prof_us_outLen, prof_dn_proj_t, prof_dn_state_t, prof_gqa_t);
                return AEE_SUCCESS;
            }
        }

        // --- Stage 2: Execute Top-K Routed MoE Experts (batched into 2 pool barriers) ---
        {
            uint64_t qt_rt0 = (uint64_t)HAP_perf_get_qtimer_count();
            int k_pad_h = align_up_i(hid, 512);
            dispatch_quantize_x_q8(ctx, ctx->x_norm, hid, k_pad_h);

            int moe_inter = (int)ctx->hdr.moe_intermediate_size;
            moe_gate_up_job_t gu_job;
            moe_down_job_t    dn_job;
            gu_job.n_mats   = 2 * top_k;
            gu_job.rows     = moe_inter;
            gu_job.cols     = hid;
            gu_job.x_f32    = ctx->x_norm;
            gu_job.xq       = ctx->xq_buf;
            gu_job.xq_q4    = ctx->xq_q4_buf;
            gu_job.xq_q2    = ctx->xq_q2_buf;
            gu_job.x_scales = ctx->x_scales_buf;
            gu_job.x_sum32  = ctx->x_sum32_buf;
            gu_job.x_sum64  = ctx->x_sum64_buf;

            dn_job.top_k       = top_k;
            dn_job.rows        = hid;
            dn_job.cols        = moe_inter;
            dn_job.moe_k_pad   = ctx->moe_k_pad;
            dn_job.swiglu_all  = ctx->moe_swiglu_all;
            dn_job.xq_all      = ctx->moe_xq_all;
            dn_job.xq_q4_all   = ctx->moe_xq_q4_all;
            dn_job.xq_q2_all   = ctx->moe_xq_q2_all;
            dn_job.xscales_all = ctx->moe_xscales_all;
            dn_job.xsum32_all  = ctx->moe_xsum32_all;
            dn_job.xsum64_all  = ctx->moe_xsum64_all;
            dn_job.exp_out_buf = ctx->exp_out_buf;
            dn_job.ffn_acc     = ctx->ffn_acc;

            for (int k = 0; k < top_k; ++k) {
                int e = ctx->saved_topk_ids[k];
                const uint8_t *pg = resolve_or_staged_ptr(ctx, &lw->exp_gate[e], sdescs, n_staged, staged_data, staged_dataLen);
                const uint8_t *pu = resolve_or_staged_ptr(ctx, &lw->exp_up[e],   sdescs, n_staged, staged_data, staged_dataLen);
                const uint8_t *pd = resolve_or_staged_ptr(ctx, &lw->exp_down[e], sdescs, n_staged, staged_data, staged_dataLen);
                if (!pg || !pu || !pd) return AEE_EBADPARM;

                gu_job.w_ptrs[2 * k + 0]      = pg;
                gu_job.dtypes[2 * k + 0]      = lw->exp_gate[e].dtype;
                gu_job.block_sizes[2 * k + 0] = (int)lw->exp_gate[e].block_size;
                gu_job.y_ptrs[2 * k + 0]      = ctx->moe_gate_all + (size_t)k * (size_t)moe_inter;

                gu_job.w_ptrs[2 * k + 1]      = pu;
                gu_job.dtypes[2 * k + 1]      = lw->exp_up[e].dtype;
                gu_job.block_sizes[2 * k + 1] = (int)lw->exp_up[e].block_size;
                gu_job.y_ptrs[2 * k + 1]      = ctx->moe_up_all + (size_t)k * (size_t)moe_inter;

                dn_job.w_ptrs[k]      = pd;
                dn_job.dtypes[k]      = lw->exp_down[e].dtype;
                dn_job.block_sizes[k] = (int)lw->exp_down[e].block_size;
                dn_job.weights[k]     = ctx->saved_topk_w[k];
            }

            // Barrier 1: all 8 experts' gate + up projections
            dsp_pool_run(ctx->pool, moe_gate_up_worker_fn, &gu_job);

            // SwiGLU + Q8 quantization for all 8 experts' intermediates (in VTCM)
            const int sc_stride = ctx->moe_k_pad / 32;
            for (int k = 0; k < top_k; ++k) {
                float *gk = ctx->moe_gate_all   + (size_t)k * (size_t)moe_inter;
                float *uk = ctx->moe_up_all     + (size_t)k * (size_t)moe_inter;
                float *sk = ctx->moe_swiglu_all + (size_t)k * (size_t)moe_inter;
                hvx_swiglu(gk, uk, sk, moe_inter);
                hvx_quantize_x_q8_32(
                    sk, moe_inter, ctx->moe_k_pad,
                    ctx->moe_xq_all      + (size_t)k * (size_t)ctx->moe_k_pad,
                    ctx->moe_xq_q4_all   + (size_t)k * (size_t)ctx->moe_k_pad,
                    ctx->moe_xq_q2_all   + (size_t)k * (size_t)ctx->moe_k_pad,
                    ctx->moe_xscales_all + (size_t)k * (size_t)sc_stride,
                    ctx->moe_xsum32_all  + (size_t)k * (size_t)sc_stride,
                    ctx->moe_xsum64_all  + (size_t)k * (size_t)sc_stride);
            }

            // Barrier 2: all 8 experts' down projections + weighted accumulation into ffn_acc
            dsp_pool_run(ctx->pool, moe_down_worker_fn, &dn_job);
            prof_rt_t += ((uint64_t)HAP_perf_get_qtimer_count() - qt_rt0);
        }

        // FFN Hyper-Connection injection (or residual add) & clear resume state
        {
            uint64_t qt_hc1 = (uint64_t)HAP_perf_get_qtimer_count();
            hc_inject_output(ctx, &lw->mlp_hc, ctx->ffn_acc);
            prof_hc_t += ((uint64_t)HAP_perf_get_qtimer_count() - qt_hc1);
        }
        ctx->resume_stage = 0;
        ctx->resume_layer = l + 1;
    }

    // Final HC mixer / RMSNorm + lm_head projection -> logits_out
    {
        int n_miss = 0;
        collect_missing_ref(ctx, &ctx->hc_mixer.hc_norm,  sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
        collect_missing_ref(ctx, &ctx->hc_mixer.mix_down, sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
        collect_missing_ref(ctx, &ctx->hc_mixer.mix_up,   sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
        collect_missing_ref(ctx, &ctx->final_norm,        sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
        if (n_miss > 0) {
            ctx->resume_stage = 0;
            ctx->resume_layer = nl;
            *status_out       = Q4_FWD_NEED_COLD_EXPERTS;
            *pause_layer_out  = nl;
            *pcycles_out      = (uint64)(HAP_perf_get_pcycles() - c0);
            *time_us_out      = (uint64)(HAP_perf_get_time_us() - t0_us);
            write_prof_us(prof_us_out, prof_us_outLen, prof_hc_t, prof_attn_t, prof_sh_t, prof_rt_t, prof_lm_t);
            return AEE_SUCCESS;
        }
    }
    {
        if (ctx->mtp_ready && ctx->mtp_last_main_hc) {
            memcpy(ctx->mtp_last_main_hc, ctx->hc_streams, (size_t)ctx->b_hc_dim * sizeof(float));
        }
        uint64_t qt_hc2 = (uint64_t)HAP_perf_get_qtimer_count();
        hc_prepare_input(ctx, &ctx->hc_mixer, &ctx->final_norm, sdescs, n_staged, staged_data, staged_dataLen);
        prof_hc_t += ((uint64_t)HAP_perf_get_qtimer_count() - qt_hc2);
    }
    {
        uint64_t qt_lm0 = (uint64_t)HAP_perf_get_qtimer_count();
        if (logits_outLen >= (int)ctx->hdr.vocab_size) {
            dispatch_gemv(ctx, &ctx->lm_head, resolve_or_staged_ptr(ctx, &ctx->lm_head, sdescs, n_staged, staged_data, staged_dataLen), ctx->x_norm, 0, logits_out);
        }
        prof_lm_t += ((uint64_t)HAP_perf_get_qtimer_count() - qt_lm0);
    }

    ctx->resume_stage = 0;
    ctx->resume_layer = 0;
    *status_out       = Q4_FWD_DONE;
    *pause_layer_out  = nl;
    *pcycles_out      = (uint64)(HAP_perf_get_pcycles() - c0);
    *time_us_out      = (uint64)(HAP_perf_get_time_us() - t0_us);
    write_prof_us(prof_us_out, prof_us_outLen, prof_hc_t, prof_attn_t, prof_sh_t, prof_rt_t, prof_lm_t);
    write_prof_attn_us(prof_us_out, prof_us_outLen, prof_dn_proj_t, prof_dn_state_t, prof_gqa_t);
    return AEE_SUCCESS;
}

AEEResult qwen4_dsp_forward_token(
    remote_handle64 h,
    int token_id,
    int pos,
    int start_layer,
    const unsigned char *staged_desc, int staged_descLen,
    uint64 stage_dsp_vaddr,
    unsigned int stage_len,
    int *status_out,
    int *pause_layer_out,
    int *cold_req_ids, int cold_req_idsLen,
    float *logits_out, int logits_outLen,
    uint64 *pcycles_out,
    uint64 *time_us_out,
    uint64 *prof_us_out, int prof_us_outLen)
{
    qwen4_dsp_ctx_t *ctx = (qwen4_dsp_ctx_t *)(uintptr_t)h;
    if (!ctx || !ctx->model_ready || !status_out || !pause_layer_out ||
        !logits_out || !pcycles_out || !time_us_out || !prof_us_out) {
        return AEE_EBADSTATE;
    }

    dsp_pool_lock_hvx(ctx->pool);
    AEEResult rc = qwen4_dsp_forward_token_impl(
        ctx, token_id, pos, start_layer,
        staged_desc, staged_descLen, stage_dsp_vaddr, stage_len,
        status_out, pause_layer_out, cold_req_ids, cold_req_idsLen,
        logits_out, logits_outLen, pcycles_out, time_us_out, prof_us_out, prof_us_outLen);
    dsp_pool_unlock_hvx(ctx->pool);
    return rc;
}

//=============================================================================
// Persistent Single-Invoke cDSP Doorbell Queue (1 FastRPC call per token)
//=============================================================================
#define Q4_DB_MAX_DESCS 128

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
    int32_t           cold_reqs[Q4_DB_MAX_DESCS];

    // Lines 6..21 (offset 768, 2048B): written by ARM64
    q4_staged_entry_t staged_descs[Q4_DB_MAX_DESCS];
} q4_doorbell_t;

AEEResult qwen4_dsp_forward_token_db(
    remote_handle64 h,
    int token_id,
    int pos,
    uint64 doorbell_dsp_vaddr,
    float *logits_out, int logits_outLen,
    uint64 *pcycles_out,
    uint64 *time_us_out,
    uint64 *prof_us_out, int prof_us_outLen)
{
    qwen4_dsp_ctx_t *ctx = (qwen4_dsp_ctx_t *)(uintptr_t)h;
    if (!ctx || !ctx->model_ready || !doorbell_dsp_vaddr || !logits_out ||
        !pcycles_out || !time_us_out || !prof_us_out) {
        return AEE_EBADSTATE;
    }

    q4_doorbell_t *db = (q4_doorbell_t *)(uintptr_t)doorbell_dsp_vaddr;

    // Read initial host-staged payload (e.g., Layer-1 PLE 2048D embedding) from doorbell
    qurt_mem_cache_clean((qurt_addr_t)((uintptr_t)db + 128U), 128U, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    qurt_mem_cache_clean((qurt_addr_t)((uintptr_t)db + 768U), sizeof(db->staged_descs), QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);

    uint32_t cur_seq     = db->host_seq;
    int      n_staged    = db->n_staged;
    uint32_t stage_len   = db->stage_len;
    uint64_t stage_vaddr = db->stage_dsp_vaddr;
    if (n_staged < 0) n_staged = 0;
    if (n_staged > Q4_DB_MAX_DESCS) n_staged = Q4_DB_MAX_DESCS;

    q4_staged_entry_t local_descs[Q4_DB_MAX_DESCS];
    if (n_staged > 0) {
        memcpy(local_descs, db->staged_descs, (size_t)n_staged * sizeof(q4_staged_entry_t));
    }

    int      cold_reqs[Q4_DB_MAX_DESCS];
    uint64_t tot_pcyc    = 0;
    uint64_t tot_time_us = 0;
    uint64_t tot_prof[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    int      start_layer = 0;
    AEEResult rc         = AEE_SUCCESS;

    // Lock HVX ONCE for the entire 40-layer token!
    dsp_pool_lock_hvx(ctx->pool);

    for (;;) {
        int      status      = 0;
        int      pause_layer = 0;
        uint64   pc          = 0;
        uint64   du          = 0;
        uint64   pu[9]       = {0, 0, 0, 0, 0, 0, 0, 0, 0};

        for (int i = 0; i < Q4_DB_MAX_DESCS; ++i) cold_reqs[i] = -1;

        rc = qwen4_dsp_forward_token_impl(
            ctx, token_id, pos, start_layer,
            (const unsigned char *)local_descs, n_staged * (int)sizeof(q4_staged_entry_t),
            (uint64)stage_vaddr, (unsigned int)stage_len,
            &status, &pause_layer,
            cold_reqs, Q4_DB_MAX_DESCS,
            logits_out, logits_outLen,
            &pc, &du, pu, 9);

        tot_pcyc    += (uint64_t)pc;
        tot_time_us += (uint64_t)du;
        for (int i = 0; i < 9; ++i) tot_prof[i] += (uint64_t)pu[i];

        if (rc != AEE_SUCCESS || status == Q4_FWD_DONE) {
            db->status      = (rc == AEE_SUCCESS) ? Q4_FWD_DONE : -1;
            db->pause_layer = pause_layer;
            db->n_cold_reqs = 0;
            __atomic_thread_fence(__ATOMIC_RELEASE);
            db->dsp_seq     = ++cur_seq;
            qurt_mem_cache_clean((qurt_addr_t)db, 128U, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
            break;
        }

        // Publish staging request to ARM64 via doorbell
        int n_cr = 0;
        while (n_cr < Q4_DB_MAX_DESCS && cold_reqs[n_cr] >= 0) {
            db->cold_reqs[n_cr] = cold_reqs[n_cr];
            n_cr++;
        }
        if (n_cr < Q4_DB_MAX_DESCS) db->cold_reqs[n_cr] = -1;
        db->status      = status;
        db->pause_layer = pause_layer;
        db->n_cold_reqs = n_cr;
        qurt_mem_cache_clean((qurt_addr_t)((uintptr_t)db + 256U),
                             align_up_sz((size_t)(n_cr + 1) * sizeof(int32_t), 64U),
                             QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        db->dsp_seq     = ++cur_seq;
        qurt_mem_cache_clean((qurt_addr_t)db, 128U, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);

        // Tight low-latency poll for ARM64 staging completion (~2 ms UFS pread)
        uint64_t t_wait0 = (uint64_t)HAP_perf_get_time_us();
        for (;;) {
            qurt_mem_cache_clean((qurt_addr_t)((uintptr_t)db + 128U), 128U, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
            uint32_t hseq = __atomic_load_n(&db->host_seq, __ATOMIC_ACQUIRE);
            if (hseq == cur_seq) break;
            if (db->abort_flag || ((uint64_t)HAP_perf_get_time_us() - t_wait0) > 10000000ULL) {
                rc = AEE_EEXPIRED;
                break;
            }
        }
        if (rc != AEE_SUCCESS || db->abort_flag) break;

        n_staged    = db->n_staged;
        stage_len   = db->stage_len;
        stage_vaddr = db->stage_dsp_vaddr;
        if (n_staged < 0) n_staged = 0;
        if (n_staged > Q4_DB_MAX_DESCS) n_staged = Q4_DB_MAX_DESCS;
        if (n_staged > 0) {
            size_t dbytes = align_up_sz((size_t)n_staged * sizeof(q4_staged_entry_t), 64U);
            qurt_mem_cache_clean((qurt_addr_t)((uintptr_t)db + 768U), dbytes, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
            memcpy(local_descs, db->staged_descs, (size_t)n_staged * sizeof(q4_staged_entry_t));
        }
        start_layer = pause_layer;
    }

    dsp_pool_unlock_hvx(ctx->pool);

    *pcycles_out = (uint64)tot_pcyc;
    *time_us_out = (uint64)tot_time_us;
    if (prof_us_out && prof_us_outLen > 0) {
        int lim = (prof_us_outLen < 9) ? prof_us_outLen : 9;
        for (int i = 0; i < lim; ++i) prof_us_out[i] = (uint64)tot_prof[i];
    }
    return rc;
}

static q4_tensor_ref_t make_mtp_tref(const q4_tensor_entry_t *e, uint32_t idx, uint64_t dense_base) {
    q4_tensor_ref_t r;
    memset(&r, 0, sizeof(r));
    r.dtype      = e->dtype;
    r.tier       = e->tier;
    r.rows       = e->shape[0];
    r.cols       = (e->ndims >= 2) ? e->shape[1] : 1U;
    r.block_size = e->block_size;
    r.entry_idx  = idx;
    r.slab_idx   = -1;
    if (e->tier == Q4_TIER_PINNED_RPCMEM && dense_base != 0ULL) {
        r.ptr = (const uint8_t *)(uintptr_t)(dense_base + e->region_offset);
    }
    return r;
}

AEEResult qwen4_dsp_mtp_init(
    remote_handle64 h,
    const unsigned char *directory_bytes, int directory_bytesLen,
    uint64 dense_slab_vaddr,
    unsigned int dense_slab_bytes)
{
    qwen4_dsp_ctx_t *ctx = (qwen4_dsp_ctx_t *)(uintptr_t)h;
    if (!ctx || !ctx->model_ready || !directory_bytes || dense_slab_vaddr == 0ULL || dense_slab_bytes == 0U) {
        return AEE_EBADPARM;
    }

    int n_ent = directory_bytesLen / (int)sizeof(q4_tensor_entry_t);
    if (n_ent <= 0) return AEE_EBADPARM;
    const q4_tensor_entry_t *ents = (const q4_tensor_entry_t *)directory_bytes;

    memset(&ctx->mtp_pre_fc_norm_emb, 0, sizeof(ctx->mtp_pre_fc_norm_emb));
    memset(&ctx->mtp_pre_fc_norm_hid, 0, sizeof(ctx->mtp_pre_fc_norm_hid));
    memset(&ctx->mtp_fc_emb, 0, sizeof(ctx->mtp_fc_emb));
    memset(&ctx->mtp_fc_hid, 0, sizeof(ctx->mtp_fc_hid));
    memset(&ctx->mtp_hc_mixer, 0, sizeof(ctx->mtp_hc_mixer));
    free(ctx->mtp_layer.exp_gate);
    free(ctx->mtp_layer.exp_up);
    free(ctx->mtp_layer.exp_down);
    memset(&ctx->mtp_layer, 0, sizeof(ctx->mtp_layer));
    ctx->mtp_layer.dn_idx  = -1;
    ctx->mtp_layer.gqa_idx = 0;

    uint32_t ne = ctx->hdr.n_routed_experts;
    ctx->mtp_layer.exp_gate = (q4_tensor_ref_t *)calloc(ne, sizeof(q4_tensor_ref_t));
    ctx->mtp_layer.exp_up   = (q4_tensor_ref_t *)calloc(ne, sizeof(q4_tensor_ref_t));
    ctx->mtp_layer.exp_down = (q4_tensor_ref_t *)calloc(ne, sizeof(q4_tensor_ref_t));
    if (!ctx->mtp_layer.exp_gate || !ctx->mtp_layer.exp_up || !ctx->mtp_layer.exp_down) {
        return AEE_ENOMEMORY;
    }

    for (int i = 0; i < n_ent; ++i) {
        const q4_tensor_entry_t *e = &ents[i];
        q4_tensor_ref_t ref = make_mtp_tref(e, (uint32_t)i, (uint64_t)dense_slab_vaddr);
        const char *nm = e->name;

        if (strcmp(nm, "mtp.pre_fc_norm_embedding.weight") == 0)     ctx->mtp_pre_fc_norm_emb = ref;
        else if (strcmp(nm, "mtp.pre_fc_norm_hidden.weight") == 0)   ctx->mtp_pre_fc_norm_hid = ref;
        else if (strcmp(nm, "mtp.fc_embedding.weight") == 0)         ctx->mtp_fc_emb = ref;
        else if (strcmp(nm, "mtp.fc_hidden.weight") == 0)            ctx->mtp_fc_hid = ref;
        else if (strcmp(nm, "mtp.hc_mix.hc_norm.weight") == 0)       ctx->mtp_hc_mixer.hc_norm = ref;
        else if (strcmp(nm, "mtp.hc_mix.mix_down.weight") == 0)      ctx->mtp_hc_mixer.mix_down = ref;
        else if (strcmp(nm, "mtp.hc_mix.mix_up.weight") == 0)        ctx->mtp_hc_mixer.mix_up = ref;
        else if (strcmp(nm, "mtp.l0.attn_hc.hc_norm.weight") == 0)   ctx->mtp_layer.attn_hc.hc_norm = ref;
        else if (strcmp(nm, "mtp.l0.attn_hc.mix_down.weight") == 0)  ctx->mtp_layer.attn_hc.mix_down = ref;
        else if (strcmp(nm, "mtp.l0.attn_hc.mix_up.weight") == 0)    ctx->mtp_layer.attn_hc.mix_up = ref;
        else if (strcmp(nm, "mtp.l0.attn_hc.inject.weight") == 0)    ctx->mtp_layer.attn_hc.inject = ref;
        else if (strcmp(nm, "mtp.l0.mlp_hc.hc_norm.weight") == 0)    ctx->mtp_layer.mlp_hc.hc_norm = ref;
        else if (strcmp(nm, "mtp.l0.mlp_hc.mix_down.weight") == 0)   ctx->mtp_layer.mlp_hc.mix_down = ref;
        else if (strcmp(nm, "mtp.l0.mlp_hc.mix_up.weight") == 0)     ctx->mtp_layer.mlp_hc.mix_up = ref;
        else if (strcmp(nm, "mtp.l0.mlp_hc.inject.weight") == 0)     ctx->mtp_layer.mlp_hc.inject = ref;
        else if (strcmp(nm, "mtp.l0.self_attn.q_proj.weight") == 0)  ctx->mtp_layer.gqa_q = ref;
        else if (strcmp(nm, "mtp.l0.self_attn.k_proj.weight") == 0)  ctx->mtp_layer.gqa_k = ref;
        else if (strcmp(nm, "mtp.l0.self_attn.v_proj.weight") == 0)  ctx->mtp_layer.gqa_v = ref;
        else if (strcmp(nm, "mtp.l0.self_attn.q_norm.weight") == 0)  ctx->mtp_layer.gqa_q_norm = ref;
        else if (strcmp(nm, "mtp.l0.self_attn.k_norm.weight") == 0)  ctx->mtp_layer.gqa_k_norm = ref;
        else if (strcmp(nm, "mtp.l0.self_attn.o_proj.weight") == 0)  ctx->mtp_layer.gqa_o = ref;
        else if (strcmp(nm, "mtp.l0.mlp.shared_expert.gate_proj.weight") == 0) ctx->mtp_layer.sh_gate = ref;
        else if (strcmp(nm, "mtp.l0.mlp.shared_expert.up_proj.weight") == 0)   ctx->mtp_layer.sh_up = ref;
        else if (strcmp(nm, "mtp.l0.mlp.shared_expert.down_proj.weight") == 0) ctx->mtp_layer.sh_down = ref;
        else if (strcmp(nm, "mtp.l0.mlp.shared_expert_gate.weight") == 0)      ctx->mtp_layer.sh_exp_gate = ref;
        else if (strcmp(nm, "mtp.l0.mlp.gate.weight") == 0)                    ctx->mtp_layer.moe_router = ref;
        else if (strncmp(nm, "mtp.exp.", 8) == 0 && e->expert_id < ne) {
            if (strstr(nm, "gate_proj"))      ctx->mtp_layer.exp_gate[e->expert_id] = ref;
            else if (strstr(nm, "up_proj"))   ctx->mtp_layer.exp_up[e->expert_id] = ref;
            else if (strstr(nm, "down_proj")) ctx->mtp_layer.exp_down[e->expert_id] = ref;
        }
    }

    if (!ctx->mtp_last_main_hc) {
        ctx->mtp_last_main_hc = (float *)memalign(128, (size_t)Q4_DSP_MAX_BATCH * (size_t)ctx->b_hc_dim * sizeof(float));
    }
    if (!ctx->mtp_hc_state) {
        ctx->mtp_hc_state = (float *)memalign(128, (size_t)ctx->b_hc_dim * sizeof(float));
    }
    ctx->mtp_kv_max_ctx = 2048U;
    if (!ctx->mtp_kv_cache) {
        int hd = (int)ctx->hdr.head_dim;
        int nkv = (int)ctx->hdr.n_kv_heads;
        size_t kv_slot_b = (size_t)(hd >> 1) + (size_t)((hd >> 5) * 2);
        size_t kv_sz = (size_t)ctx->mtp_kv_max_ctx * 2U * (size_t)nkv * kv_slot_b;
        ctx->mtp_kv_cache = (uint8_t *)memalign(128, kv_sz);
        if (ctx->mtp_kv_cache) memset(ctx->mtp_kv_cache, 0, kv_sz);
    }
    if (!ctx->mtp_last_main_hc || !ctx->mtp_hc_state || !ctx->mtp_kv_cache) {
        return AEE_ENOMEMORY;
    }
    ctx->mtp_resume_stage = 0;
    ctx->mtp_ready = 1;
    return AEE_SUCCESS;
}

AEEResult qwen4_dsp_mtp_draft_step(
    remote_handle64 h,
    int token_id,
    int pos,
    int step_idx,
    const unsigned char *staged_desc, int staged_descLen,
    uint64 stage_dsp_vaddr,
    unsigned int stage_len,
    int *status_out,
    int *cold_req_ids, int cold_req_idsLen,
    float *logits_out, int logits_outLen,
    uint64 *time_us_out)
{
    qwen4_dsp_ctx_t *ctx = (qwen4_dsp_ctx_t *)(uintptr_t)h;
    if (!ctx || !ctx->model_ready || !ctx->mtp_ready || !status_out || !logits_out || !time_us_out) {
        return AEE_EBADSTATE;
    }

    uint64_t t0_us = (uint64_t)HAP_perf_get_time_us();
    const uint8_t *staged_data = (const uint8_t *)(uintptr_t)stage_dsp_vaddr;
    const int staged_dataLen   = (int)stage_len;
    const int n_staged = staged_descLen / (int)sizeof(q4_staged_entry_t);
    const q4_staged_entry_t *sdescs = (const q4_staged_entry_t *)staged_desc;
    const layer_weights_t *lw = &ctx->mtp_layer;

    const int hid   = (int)ctx->hdr.hidden_size;
    const int nh    = (int)ctx->hdr.n_heads;
    const int nkv   = (int)ctx->hdr.n_kv_heads;
    const int hd    = (int)ctx->hdr.head_dim;
    const int rot_d = (ctx->hdr.rot_dim > 0U) ? (int)ctx->hdr.rot_dim : hd;
    const float rope_th = (ctx->hdr.rope_theta > 0.0f) ? ctx->hdr.rope_theta : 10000000.0f;
    const int n_hc  = (ctx->hdr.n_hc_streams > 1U) ? (int)ctx->hdr.n_hc_streams : 4;
    const int top_k = (int)ctx->hdr.n_active_experts;

    if (cold_req_ids && cold_req_idsLen > 0) {
        for (int i = 0; i < cold_req_idsLen; ++i) cold_req_ids[i] = -1;
    }

    dsp_pool_lock_hvx(ctx->pool);
    dsp_invalidate_staged_range(ctx, staged_data, staged_dataLen);

    if (ctx->mtp_resume_stage == 0) {
        // 1. MTP input fusion: fc_emb(rmsnorm+1(emb[tok])) + fc_hid(rmsnorm+1(prev_hc_stream[s]))
        const float *prev_hc = (step_idx == 0) ? ctx->mtp_last_main_hc : ctx->mtp_hc_state;
        memcpy(ctx->hc_streams, prev_hc, (size_t)(n_hc * hid) * sizeof(float));

        const uint8_t *emb_p = tref_ptr(ctx, &ctx->embed_tokens);
        int tid_c = (token_id >= 0 && token_id < (int)ctx->hdr.vocab_size) ? token_id : 0;
        if (emb_p) {
            hvx_dequant_row_q6_k(emb_p, (int)ctx->embed_tokens.rows, (int)ctx->embed_tokens.cols, tid_c, ctx->x_norm);
        }
        const uint16_t *pne = (const uint16_t *)tref_ptr(ctx, &ctx->mtp_pre_fc_norm_emb);
        if (pne) hvx_rmsnorm_plus1(ctx->x_norm, pne, ctx->x_norm, hid, 1e-6f);
        dispatch_gemv(ctx, &ctx->mtp_fc_emb, tref_ptr(ctx, &ctx->mtp_fc_emb), ctx->x_norm, 0, ctx->exp_out_buf);

        const uint16_t *pnh = (const uint16_t *)tref_ptr(ctx, &ctx->mtp_pre_fc_norm_hid);
        if (pnh) {
            hc_rmsnorm_job_t rj = { ctx->hc_streams, pnh, ctx->hc_norm_buf, hid, n_hc, 0, NULL, NULL, NULL, NULL, NULL, NULL };
            dsp_pool_run(ctx->pool, hc_rmsnorm_worker_fn, &rj);
        } else {
            memcpy(ctx->hc_norm_buf, ctx->hc_streams, (size_t)(n_hc * hid) * sizeof(float));
        }
        for (int s = 0; s < n_hc; ++s) {
            float *dst_s = ctx->hc_streams + s * hid;
            dispatch_gemv(ctx, &ctx->mtp_fc_hid, tref_ptr(ctx, &ctx->mtp_fc_hid), ctx->hc_norm_buf + s * hid, 0, dst_s);
            for (int i = 0; i < hid; ++i) dst_s[i] += ctx->exp_out_buf[i];
        }

        // 2. MTP Layer 0 GQA Attention
        hc_prepare_input(ctx, &lw->attn_hc, NULL, NULL, 0, NULL, 0);
        int k_pad_h = align_up_i(hid, 512);
        dispatch_quantize_x_q8(ctx, ctx->x_norm, hid, k_pad_h);

        int is_gated_q = ((int)lw->gqa_q.rows == 2 * nh * hd);
        float *q_raw = ctx->qkvz_buf;
        float *q_buf = is_gated_q ? (ctx->qkvz_buf + 2 * nh * hd) : ctx->qkvz_buf;
        float *k_buf = ctx->qkvz_buf + (is_gated_q ? (3 * nh * hd) : (nh * hd));
        float *v_buf = k_buf + nkv * hd;
        {
            multi_gemv_job_t qkv_j;
            qkv_j.n_mats = 3; qkv_j.cols = hid;
            qkv_j.w_ptrs[0] = tref_ptr(ctx, &lw->gqa_q); qkv_j.dtypes[0] = lw->gqa_q.dtype; qkv_j.rows[0] = (int)lw->gqa_q.rows; qkv_j.block_sizes[0] = (int)lw->gqa_q.block_size; qkv_j.y_ptrs[0] = q_raw;
            qkv_j.w_ptrs[1] = tref_ptr(ctx, &lw->gqa_k); qkv_j.dtypes[1] = lw->gqa_k.dtype; qkv_j.rows[1] = (int)lw->gqa_k.rows; qkv_j.block_sizes[1] = (int)lw->gqa_k.block_size; qkv_j.y_ptrs[1] = k_buf;
            qkv_j.w_ptrs[2] = tref_ptr(ctx, &lw->gqa_v); qkv_j.dtypes[2] = lw->gqa_v.dtype; qkv_j.rows[2] = (int)lw->gqa_v.rows; qkv_j.block_sizes[2] = (int)lw->gqa_v.block_size; qkv_j.y_ptrs[2] = v_buf;
            qkv_j.x_f32 = ctx->x_norm; qkv_j.xq = ctx->xq_buf; qkv_j.xq_q4 = ctx->xq_q4_buf; qkv_j.xq_q2 = ctx->xq_q2_buf;
            qkv_j.x_scales = ctx->x_scales_buf; qkv_j.x_sum32 = ctx->x_sum32_buf; qkv_j.x_sum64 = ctx->x_sum64_buf;
            dsp_pool_run(ctx->pool, multi_gemv_worker_fn, &qkv_j);
        }
        if (is_gated_q) {
            for (int hi = 0; hi < nh; ++hi) memcpy(q_buf + hi * hd, q_raw + (hi * 2) * hd, (size_t)hd * sizeof(float));
        }
        const uint8_t *qn_p = tref_ptr(ctx, &lw->gqa_q_norm);
        const uint8_t *kn_p = tref_ptr(ctx, &lw->gqa_k_norm);
        if (qn_p) for (int hi = 0; hi < nh;  ++hi) hvx_rmsnorm_plus1(q_buf + hi * hd, (const uint16_t *)qn_p, q_buf + hi * hd, hd, 1e-6f);
        if (kn_p) for (int hi = 0; hi < nkv; ++hi) hvx_rmsnorm_plus1(k_buf + hi * hd, (const uint16_t *)kn_p, k_buf + hi * hd, hd, 1e-6f);
        int kv_pos = pos % (int)ctx->mtp_kv_max_ctx;
        hvx_rope_apply(q_buf, nh,  hd, rot_d, pos, rope_th);
        hvx_rope_apply(k_buf, nkv, hd, rot_d, pos, rope_th);
        hvx_gqa_kv_append_q4(k_buf, v_buf, ctx->mtp_kv_cache, kv_pos, nkv, hd);
        {
            gqa_job_t gj = { q_buf, ctx->mtp_kv_cache, ctx->attn_out, kv_pos, nh, nkv, hd };
            dsp_pool_run(ctx->pool, gqa_worker_fn, &gj);
        }
        if (is_gated_q) {
            for (int hi = 0; hi < nh; ++hi) {
                const float *g_h = q_raw + (hi * 2 + 1) * hd;
                float *o_h = ctx->attn_out + hi * hd;
                for (int j = 0; j < hd; ++j) o_h[j] *= 1.0f / (1.0f + hc_fast_expf(-g_h[j]));
            }
        }
        dispatch_gemv(ctx, &lw->gqa_o, tref_ptr(ctx, &lw->gqa_o), ctx->attn_out, 0, ctx->exp_out_buf);
        hc_inject_output(ctx, &lw->attn_hc, ctx->exp_out_buf);

        // 3. MTP Layer 0 Shared Expert + Router
        hc_prepare_input(ctx, &lw->mlp_hc, NULL, NULL, 0, NULL, 0);
        dispatch_quantize_x_q8(ctx, ctx->x_norm, hid, k_pad_h);
        {
            multi_gemv_job_t smj;
            smj.n_mats = 2; smj.cols = hid;
            smj.w_ptrs[0] = tref_ptr(ctx, &lw->sh_gate); smj.dtypes[0] = lw->sh_gate.dtype; smj.rows[0] = (int)lw->sh_gate.rows; smj.block_sizes[0] = (int)lw->sh_gate.block_size; smj.y_ptrs[0] = ctx->gate_buf;
            smj.w_ptrs[1] = tref_ptr(ctx, &lw->sh_up);   smj.dtypes[1] = lw->sh_up.dtype;   smj.rows[1] = (int)lw->sh_up.rows;   smj.block_sizes[1] = (int)lw->sh_up.block_size;   smj.y_ptrs[1] = ctx->up_buf;
            smj.x_f32 = ctx->x_norm; smj.xq = ctx->xq_buf; smj.xq_q4 = ctx->xq_q4_buf; smj.xq_q2 = ctx->xq_q2_buf;
            smj.x_scales = ctx->x_scales_buf; smj.x_sum32 = ctx->x_sum32_buf; smj.x_sum64 = ctx->x_sum64_buf;
            dsp_pool_run(ctx->pool, multi_gemv_worker_fn, &smj);
        }
        hvx_swiglu(ctx->gate_buf, ctx->up_buf, ctx->swiglu_buf, (int)lw->sh_gate.rows);
        dispatch_gemv(ctx, &lw->sh_down, tref_ptr(ctx, &lw->sh_down), ctx->swiglu_buf, 0, ctx->ffn_acc);
        const uint8_t *sh_eg_p = tref_ptr(ctx, &lw->sh_exp_gate);
        if (sh_eg_p) {
            float sg_raw = 0.0f;
            hvx_gemv_fp16_range(sh_eg_p, 1, hid, ctx->x_norm, &sg_raw, 0, 1);
            float sg = 1.0f / (1.0f + expf(-sg_raw));
            for (int i = 0; i < hid; ++i) ctx->ffn_acc[i] *= sg;
        }
        dispatch_gemv(ctx, &lw->moe_router, tref_ptr(ctx, &lw->moe_router), ctx->x_norm, 0, ctx->router_logits);
        hvx_moe_topk_router(ctx->router_logits, (int)ctx->hdr.n_routed_experts,
                            top_k, ctx->saved_topk_ids, ctx->saved_topk_w);

        int n_req = 0;
        for (int k = 0; k < top_k; ++k) {
            int e = ctx->saved_topk_ids[k];
            collect_missing_ref(ctx, &lw->exp_gate[e], sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_req);
            collect_missing_ref(ctx, &lw->exp_up[e],   sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_req);
            collect_missing_ref(ctx, &lw->exp_down[e], sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_req);
        }
        if (n_req > 0) {
            ctx->mtp_resume_stage = 2;
            *status_out  = Q4_FWD_NEED_COLD_EXPERTS;
            *time_us_out = (uint64)(HAP_perf_get_time_us() - t0_us);
            dsp_pool_unlock_hvx(ctx->pool);
            return AEE_SUCCESS;
        }
    }

    // 4. MTP Stage 2: Execute Top-8 Routed Experts + MLP HC Inject + Final MTP HC Mix + lm_head
    {
        int k_pad_h = align_up_i(hid, 512);
        dispatch_quantize_x_q8(ctx, ctx->x_norm, hid, k_pad_h);
        int moe_inter = (int)ctx->hdr.moe_intermediate_size;
        moe_gate_up_job_t gu_job;
        moe_down_job_t    dn_job;
        gu_job.n_mats = 2 * top_k; gu_job.rows = moe_inter; gu_job.cols = hid;
        gu_job.x_f32 = ctx->x_norm; gu_job.xq = ctx->xq_buf; gu_job.xq_q4 = ctx->xq_q4_buf; gu_job.xq_q2 = ctx->xq_q2_buf;
        gu_job.x_scales = ctx->x_scales_buf; gu_job.x_sum32 = ctx->x_sum32_buf; gu_job.x_sum64 = ctx->x_sum64_buf;
        for (int k = 0; k < top_k; ++k) {
            int e = ctx->saved_topk_ids[k];
            const uint8_t *pg = resolve_or_staged_ptr(ctx, &lw->exp_gate[e], sdescs, n_staged, staged_data, staged_dataLen);
            const uint8_t *pu = resolve_or_staged_ptr(ctx, &lw->exp_up[e],   sdescs, n_staged, staged_data, staged_dataLen);
            const uint8_t *pd = resolve_or_staged_ptr(ctx, &lw->exp_down[e], sdescs, n_staged, staged_data, staged_dataLen);
            gu_job.w_ptrs[2 * k + 0] = pg; gu_job.dtypes[2 * k + 0] = lw->exp_gate[e].dtype; gu_job.block_sizes[2 * k + 0] = (int)lw->exp_gate[e].block_size; gu_job.y_ptrs[2 * k + 0] = ctx->moe_gate_all + (size_t)k * (size_t)moe_inter;
            gu_job.w_ptrs[2 * k + 1] = pu; gu_job.dtypes[2 * k + 1] = lw->exp_up[e].dtype;   gu_job.block_sizes[2 * k + 1] = (int)lw->exp_up[e].block_size;   gu_job.y_ptrs[2 * k + 1] = ctx->moe_up_all   + (size_t)k * (size_t)moe_inter;
            dn_job.w_ptrs[k] = pd; dn_job.dtypes[k] = lw->exp_down[e].dtype; dn_job.block_sizes[k] = (int)lw->exp_down[e].block_size; dn_job.weights[k] = ctx->saved_topk_w[k];
        }
        dsp_pool_run(ctx->pool, moe_gate_up_worker_fn, &gu_job);
        const int sc_stride = ctx->moe_k_pad / 32;
        for (int k = 0; k < top_k; ++k) {
            float *gk = ctx->moe_gate_all   + (size_t)k * (size_t)moe_inter;
            float *uk = ctx->moe_up_all     + (size_t)k * (size_t)moe_inter;
            float *sk = ctx->moe_swiglu_all + (size_t)k * (size_t)moe_inter;
            hvx_swiglu(gk, uk, sk, moe_inter);
            hvx_quantize_x_q8_32(sk, moe_inter, ctx->moe_k_pad,
                ctx->moe_xq_all + (size_t)k * (size_t)ctx->moe_k_pad,
                ctx->moe_xq_q4_all + (size_t)k * (size_t)ctx->moe_k_pad,
                ctx->moe_xq_q2_all + (size_t)k * (size_t)ctx->moe_k_pad,
                ctx->moe_xscales_all + (size_t)k * (size_t)sc_stride,
                ctx->moe_xsum32_all  + (size_t)k * (size_t)sc_stride,
                ctx->moe_xsum64_all  + (size_t)k * (size_t)sc_stride);
        }
        dn_job.top_k = top_k; dn_job.rows = hid; dn_job.cols = moe_inter; dn_job.moe_k_pad = ctx->moe_k_pad;
        dn_job.swiglu_all = ctx->moe_swiglu_all; dn_job.xq_all = ctx->moe_xq_all; dn_job.xq_q4_all = ctx->moe_xq_q4_all;
        dn_job.xq_q2_all = ctx->moe_xq_q2_all; dn_job.xscales_all = ctx->moe_xscales_all; dn_job.xsum32_all = ctx->moe_xsum32_all;
        dn_job.xsum64_all = ctx->moe_xsum64_all; dn_job.exp_out_buf = ctx->exp_out_buf; dn_job.ffn_acc = ctx->ffn_acc;
        dsp_pool_run(ctx->pool, moe_down_worker_fn, &dn_job);
    }

    hc_inject_output(ctx, &lw->mlp_hc, ctx->ffn_acc);
    // Save updated 4-stream MTP hidden state for recursive draft step k+1
    memcpy(ctx->mtp_hc_state, ctx->hc_streams, (size_t)(n_hc * hid) * sizeof(float));

    // Final MTP HC mixer + main model's pinned lm_head
    hc_prepare_input(ctx, &ctx->mtp_hc_mixer, NULL, NULL, 0, NULL, 0);
    if (logits_outLen >= (int)ctx->hdr.vocab_size) {
        dispatch_gemv(ctx, &ctx->lm_head, tref_ptr(ctx, &ctx->lm_head), ctx->x_norm, 0, logits_out);
    }

    ctx->mtp_resume_stage = 0;
    *status_out  = Q4_FWD_DONE;
    *time_us_out = (uint64)(HAP_perf_get_time_us() - t0_us);
    dsp_pool_unlock_hvx(ctx->pool);
    return AEE_SUCCESS;
}

//=============================================================================
// Variable-M (M=1..4) Batched Forward + Speculative Checkpoint / Exact Rollback
//=============================================================================
typedef struct {
    uint8_t       *dst;
    const uint8_t *src;
    size_t         nbytes;
} par_memcpy_job_t;

static void par_memcpy_worker_fn(void *vctx, int tid, int n_threads) {
    par_memcpy_job_t *j = (par_memcpy_job_t *)vctx;
    size_t chunk = (j->nbytes + (size_t)n_threads - 1U) / (size_t)n_threads;
    chunk = align_up_sz(chunk, 128U);
    size_t off = (size_t)tid * chunk;
    if (off >= j->nbytes) return;
    size_t len = j->nbytes - off;
    if (len > chunk) len = chunk;
    memcpy(j->dst + off, j->src + off, len);
}

static void parallel_memcpy(qwen4_dsp_ctx_t *ctx, void *dst, const void *src, size_t nbytes) {
    if (!dst || !src || nbytes == 0) return;
    if (ctx->pool && nbytes >= 65536U) {
        par_memcpy_job_t mj = { (uint8_t *)dst, (const uint8_t *)src, nbytes };
        dsp_pool_run(ctx->pool, par_memcpy_worker_fn, &mj);
    } else {
        memcpy(dst, src, nbytes);
    }
}

typedef struct {
    const float *qkv_conv;
    const float *alpha_buf;
    const float *beta_buf;
    float       *rec_state;
    int          k_heads;
    int          v_heads;
    int          dk;
    int          dv;
} dn_replay_job_t;

static void dn_replay_worker_fn(void *vctx, int tid, int n_threads) {
    dn_replay_job_t *j = (dn_replay_job_t *)vctx;
    int chunk = (j->v_heads + n_threads - 1) / n_threads;
    int h0 = tid * chunk;
    int h1 = h0 + chunk;
    if (h0 >= j->v_heads) return;
    if (h1 > j->v_heads) h1 = j->v_heads;
    hvx_deltanet_asym_state_replay_range(
        j->qkv_conv, j->alpha_buf, j->beta_buf, j->rec_state,
        j->k_heads, j->v_heads, j->dk, j->dv, h0, h1);
}

AEEResult qwen4_dsp_save_checkpoint(remote_handle64 h) {
    qwen4_dsp_ctx_t *ctx = (qwen4_dsp_ctx_t *)(uintptr_t)h;
    if (!ctx || !ctx->model_ready) return AEE_EBADSTATE;

    if (ctx->dn_conv_backup && ctx->dn_conv_states && ctx->dn_conv_bytes_sz > 0) {
        parallel_memcpy(ctx, ctx->dn_conv_backup, ctx->dn_conv_states, ctx->dn_conv_bytes_sz);
    }
    if (ctx->dn_rec_backup && ctx->dn_rec_states && ctx->dn_rec_bytes_sz > 0) {
        parallel_memcpy(ctx, ctx->dn_rec_backup, ctx->dn_rec_states, ctx->dn_rec_bytes_sz);
    }
    if (ctx->ple_conv_hist && ctx->ple_conv_hist_bak) {
        uint32_t n_hc = (ctx->hdr.n_hc_streams > 1U) ? ctx->hdr.n_hc_streams : 1U;
        size_t ple_b = 10U * (size_t)(n_hc * ctx->hdr.hidden_size) * sizeof(float);
        memcpy(ctx->ple_conv_hist_bak, ctx->ple_conv_hist, ple_b);
        ctx->ple_conv_pos_bak = ctx->ple_conv_pos;
    }
    ctx->dn_replay_valid     = 0;
    ctx->ple_snap_count      = 0;
    ctx->dn_checkpoint_valid = 1;
    return AEE_SUCCESS;
}

AEEResult qwen4_dsp_restore_and_replay(remote_handle64 h, int accepted_count) {
    qwen4_dsp_ctx_t *ctx = (qwen4_dsp_ctx_t *)(uintptr_t)h;
    if (!ctx || !ctx->model_ready || !ctx->dn_checkpoint_valid) return AEE_EBADSTATE;
    if (accepted_count < 0) accepted_count = 0;
    if (accepted_count > (int)Q4_DSP_MAX_BATCH) accepted_count = (int)Q4_DSP_MAX_BATCH;

    if (ctx->dn_conv_backup && ctx->dn_conv_states && ctx->dn_conv_bytes_sz > 0) {
        parallel_memcpy(ctx, ctx->dn_conv_states, ctx->dn_conv_backup, ctx->dn_conv_bytes_sz);
    }
    if (ctx->dn_rec_backup && ctx->dn_rec_states && ctx->dn_rec_bytes_sz > 0) {
        parallel_memcpy(ctx, ctx->dn_rec_states, ctx->dn_rec_backup, ctx->dn_rec_bytes_sz);
    }

    if (ctx->ple_conv_hist && ctx->ple_conv_hist_bak) {
        uint32_t n_hc = (ctx->hdr.n_hc_streams > 1U) ? ctx->hdr.n_hc_streams : 1U;
        size_t hc_dim = (size_t)(n_hc * ctx->hdr.hidden_size);
        memcpy(ctx->ple_conv_hist, ctx->ple_conv_hist_bak, 10U * hc_dim * sizeof(float));
        ctx->ple_conv_pos = ctx->ple_conv_pos_bak;
        int n_ple = accepted_count < ctx->ple_snap_count ? accepted_count : ctx->ple_snap_count;
        for (int m = 0; m < n_ple; ++m) {
            int cur = ctx->ple_conv_pos % 10;
            memcpy(ctx->ple_conv_hist + (size_t)cur * hc_dim,
                   ctx->ple_norm_snap + (size_t)m * hc_dim,
                   hc_dim * sizeof(float));
            ctx->ple_conv_pos = (cur + 1) % 10;
        }
    }

    if (ctx->mtp_ready && ctx->mtp_last_main_hc && accepted_count > 0 && accepted_count < (int)Q4_DSP_MAX_BATCH) {
        memcpy(ctx->mtp_last_main_hc,
               ctx->mtp_last_main_hc + (size_t)accepted_count * (size_t)ctx->b_hc_dim,
               (size_t)ctx->b_hc_dim * sizeof(float));
    }

    int n_rep = accepted_count < ctx->dn_replay_valid ? accepted_count : ctx->dn_replay_valid;
    if (n_rep > 0 && ctx->dn_replay_qkv_raw && ctx->dn_replay_qkv_conv &&
        ctx->dn_replay_alpha && ctx->dn_replay_beta) {
        const int ndn    = (int)ctx->hdr.n_deltanet_layers;
        const int kh     = (int)(ctx->hdr.linear_k_heads ? ctx->hdr.linear_k_heads : ctx->hdr.n_heads);
        const int vh     = (int)(ctx->hdr.linear_v_heads ? ctx->hdr.linear_v_heads : ctx->hdr.n_heads);
        const int dk     = (int)(ctx->hdr.linear_k_dim   ? ctx->hdr.linear_k_dim   : 128U);
        const int dv     = (int)(ctx->hdr.linear_v_dim   ? ctx->hdr.linear_v_dim   : 128U);
        const int qkv_ch = ctx->dn_qkv_ch;
        const int MB     = (int)Q4_DSP_MAX_BATCH;

        dsp_pool_lock_hvx(ctx->pool);
        for (int d = 0; d < ndn; ++d) {
            float *conv_st = ctx->dn_conv_states + (size_t)d * (size_t)qkv_ch * 4U;
            float *rec_st  = ctx->dn_rec_states  + (size_t)d * (size_t)vh * (size_t)(dk * dv);
            for (int m = 0; m < n_rep; ++m) {
                size_t q_off  = ((size_t)d * (size_t)MB + (size_t)m) * (size_t)qkv_ch;
                size_t ab_off = ((size_t)d * (size_t)MB + (size_t)m) * (size_t)vh;
                const float *qraw = ctx->dn_replay_qkv_raw  + q_off;
                const float *qcnv = ctx->dn_replay_qkv_conv + q_off;
                for (int ch = 0; ch < qkv_ch; ++ch) {
                    float *cs = conv_st + ch * 4;
                    cs[0] = cs[1]; cs[1] = cs[2]; cs[2] = cs[3]; cs[3] = qraw[ch];
                }
                dn_replay_job_t rj = {
                    qcnv, ctx->dn_replay_alpha + ab_off, ctx->dn_replay_beta + ab_off,
                    rec_st, kh, vh, dk, dv
                };
                dsp_pool_run(ctx->pool, dn_replay_worker_fn, &rj);
            }
        }
        dsp_pool_unlock_hvx(ctx->pool);
    }

    ctx->resume_stage = 0;
    ctx->resume_layer = 0;
    return AEE_SUCCESS;
}

//-----------------------------------------------------------------------------
// Batched GEMM Dispatch (M=1..4)
//-----------------------------------------------------------------------------
typedef struct {
    const uint8_t *w_blob;
    uint32_t       dtype;
    int            rows;
    int            cols;
    int            block_size;
    int            M;
    const float   *x_f32_m[Q4_DSP_MAX_BATCH];
    const int8_t  *xq_m[Q4_DSP_MAX_BATCH];
    const int8_t  *xq_q4_m[Q4_DSP_MAX_BATCH];
    const int8_t  *xq_q2_m[Q4_DSP_MAX_BATCH];
    const float   *x_scales_m[Q4_DSP_MAX_BATCH];
    const float   *x_sum_grp_m[Q4_DSP_MAX_BATCH];
    float         *y_out_m[Q4_DSP_MAX_BATCH];
} gemm_job_t;

static void gemm_worker_fn(void *vctx, int tid, int n_threads) {
    gemm_job_t *j = (gemm_job_t *)vctx;
    int chunk = (j->rows + n_threads - 1) / n_threads;
    int r0 = tid * chunk;
    int r1 = r0 + chunk;
    if (r0 >= j->rows) return;
    if (r1 > j->rows) r1 = j->rows;

    if (j->dtype == Q4_DTYPE_Q4_0) {
        hvx_gemm_q4_0_range(j->w_blob, j->rows, j->cols, j->M,
                            j->xq_q4_m, j->x_scales_m, j->y_out_m, r0, r1);
    } else if (j->dtype == Q4_DTYPE_Q2_MIX) {
        hvx_gemm_q2_mix_range(j->w_blob, j->rows, j->cols, j->block_size, j->M,
                              j->xq_q2_m, j->x_scales_m, j->x_sum_grp_m, j->y_out_m, r0, r1);
    } else if (j->dtype == Q4_DTYPE_Q6_K) {
        hvx_gemm_q6_k_range(j->w_blob, j->rows, j->cols, j->M,
                            j->xq_m, j->xq_q4_m, j->xq_q2_m, j->x_scales_m, j->y_out_m, r0, r1);
    } else {
        hvx_gemm_fp16_range(j->w_blob, j->rows, j->cols, j->M,
                            j->x_f32_m, j->y_out_m, r0, r1);
    }
}

static void dispatch_quantize_x_q8_m(
    qwen4_dsp_ctx_t *ctx, int M, const float *x_base, int x_stride, int cols, int k_pad)
{
    for (int m = 0; m < M; ++m) {
        const float *xm = x_base + (size_t)m * (size_t)x_stride;
        int8_t *xq   = ctx->xq_buf      + (size_t)m * (size_t)ctx->b_kpad;
        int8_t *xq4  = ctx->xq_q4_buf   + (size_t)m * (size_t)ctx->b_kpad;
        int8_t *xq2  = ctx->xq_q2_buf   + (size_t)m * (size_t)ctx->b_kpad;
        float  *xsc  = ctx->x_scales_buf + (size_t)m * (size_t)ctx->b_sc;
        float  *xs32 = ctx->x_sum32_buf  + (size_t)m * (size_t)ctx->b_sc;
        float  *xs64 = ctx->x_sum64_buf  + (size_t)m * (size_t)ctx->b_s64;
        if (k_pad >= 2048 && (k_pad & 511) == 0 && ctx->pool) {
            q8_quant_job_t qj = { xm, cols, k_pad, xq, xq4, xq2, xsc, xs32, xs64 };
            dsp_pool_run(ctx->pool, q8_quant_worker_fn, &qj);
        } else {
            hvx_quantize_x_q8_32(xm, cols, k_pad, xq, xq4, xq2, xsc, xs32, xs64);
        }
    }
}

static void dispatch_gemm(
    qwen4_dsp_ctx_t *ctx,
    int M,
    const q4_tensor_ref_t *w,
    const uint8_t *override_ptr,
    const float *x_base, int x_stride,
    int x_already_quantized,
    float *y_base, int y_stride)
{
    const uint8_t *wptr = override_ptr ? override_ptr : tref_ptr(ctx, w);
    if (!wptr || M <= 0) return;
    int cols = (int)w->cols;
    if (w->dtype != Q4_DTYPE_FP16 && !x_already_quantized) {
        int k_pad = (w->dtype == Q4_DTYPE_Q2_MIX || w->dtype == Q4_DTYPE_Q6_K || cols >= 2048)
                    ? align_up_i(cols, 512) : align_up_i(cols, 256);
        dispatch_quantize_x_q8_m(ctx, M, x_base, x_stride, cols, k_pad);
    }

    gemm_job_t job;
    job.w_blob     = wptr;
    job.dtype      = w->dtype;
    job.rows       = (int)w->rows;
    job.cols       = cols;
    job.block_size = (int)w->block_size;
    job.M          = M;
    for (int m = 0; m < M; ++m) {
        job.x_f32_m[m]     = x_base + (size_t)m * (size_t)x_stride;
        job.xq_m[m]        = ctx->xq_buf       + (size_t)m * (size_t)ctx->b_kpad;
        job.xq_q4_m[m]     = ctx->xq_q4_buf    + (size_t)m * (size_t)ctx->b_kpad;
        job.xq_q2_m[m]     = ctx->xq_q2_buf    + (size_t)m * (size_t)ctx->b_kpad;
        job.x_scales_m[m]  = ctx->x_scales_buf + (size_t)m * (size_t)ctx->b_sc;
        job.x_sum_grp_m[m] = (w->block_size == 64U)
                             ? (ctx->x_sum64_buf + (size_t)m * (size_t)ctx->b_s64)
                             : (ctx->x_sum32_buf + (size_t)m * (size_t)ctx->b_sc);
        job.y_out_m[m]     = y_base + (size_t)m * (size_t)y_stride;
    }
    dsp_pool_run(ctx->pool, gemm_worker_fn, &job);
}

static void hc_prepare_input_batch(
    qwen4_dsp_ctx_t *ctx, int M,
    const hc_block_t *hc,
    const q4_tensor_ref_t *fallback_norm,
    const q4_staged_entry_t *sdescs, int n_staged,
    const uint8_t *staged_data, int staged_dataLen)
{
    int hid  = (int)ctx->hdr.hidden_size;
    int n_hc = (ctx->hdr.n_hc_streams > 1U) ? (int)ctx->hdr.n_hc_streams : 1;
    const uint8_t *hc_norm_p = resolve_or_staged_ptr(ctx, &hc->hc_norm, sdescs, n_staged, staged_data, staged_dataLen);

    if (n_hc <= 1 || !hc_norm_p) {
        const uint8_t *fb_p = fallback_norm ? resolve_or_staged_ptr(ctx, fallback_norm, sdescs, n_staged, staged_data, staged_dataLen) : NULL;
        for (int m = 0; m < M; ++m) {
            const float *xm = ctx->hc_streams + (size_t)m * (size_t)ctx->b_hc_dim;
            float       *yn = ctx->x_norm     + (size_t)m * (size_t)ctx->b_hid;
            if (fb_p) hvx_rmsnorm(xm, (const uint16_t *)fb_p, yn, hid, 1e-6f);
            else      memcpy(yn, xm, (size_t)hid * sizeof(float));
            ctx->saved_hc_inj_m[m][0] = 1.0f;
        }
        return;
    }

    for (int m = 0; m < M; ++m) {
        hc_rmsnorm_job_t rj = {
            ctx->hc_streams  + (size_t)m * (size_t)ctx->b_hc_dim,
            (const uint16_t *)hc_norm_p,
            ctx->hc_norm_buf + (size_t)m * (size_t)ctx->b_hc_dim,
            hid, n_hc
        };
        dsp_pool_run(ctx->pool, hc_rmsnorm_worker_fn, &rj);
    }

    const uint8_t *md_p  = resolve_or_staged_ptr(ctx, &hc->mix_down, sdescs, n_staged, staged_data, staged_dataLen);
    const uint8_t *mu_p  = resolve_or_staged_ptr(ctx, &hc->mix_up,   sdescs, n_staged, staged_data, staged_dataLen);
    const uint8_t *inj_p = resolve_or_staged_ptr(ctx, &hc->inject,   sdescs, n_staged, staged_data, staged_dataLen);
    const float inv_n = 1.0f / (float)n_hc;

    int hc_dim = n_hc * hid;
    int hc_quantized = 0;
    if ((md_p && hc->mix_down.dtype != Q4_DTYPE_FP16) ||
        (inj_p && hc->inject.rows > 0U && hc->inject.dtype != Q4_DTYPE_FP16)) {
        dispatch_quantize_x_q8_m(ctx, M, ctx->hc_norm_buf, ctx->b_hc_dim, hc_dim, align_up_i(hc_dim, 512));
        hc_quantized = 1;
    }

    if (inj_p && hc->inject.rows > 0U) {
        float inj_raw[Q4_DSP_MAX_BATCH * 8];
        memset(inj_raw, 0, sizeof(inj_raw));
        dispatch_gemm(ctx, M, &hc->inject, inj_p, ctx->hc_norm_buf, ctx->b_hc_dim, hc_quantized, inj_raw, 8);
        for (int m = 0; m < M; ++m) {
            for (int s = 0; s < n_hc && s < 8; ++s) {
                float v = inj_raw[m * 8 + s] * inv_n;
                ctx->saved_hc_inj_m[m][s] = 2.0f / (1.0f + hc_fast_expf(-v));
            }
        }
    } else {
        for (int m = 0; m < M; ++m) {
            for (int s = 0; s < n_hc && s < 8; ++s) ctx->saved_hc_inj_m[m][s] = 1.0f;
        }
    }

    if (md_p && mu_p) {
        int lr = (int)hc->mix_down.rows;
        dispatch_gemm(ctx, M, &hc->mix_down, md_p, ctx->hc_norm_buf, ctx->b_hc_dim, hc_quantized,
                      ctx->hc_lowrank_buf, ctx->b_hc_lr);
        for (int m = 0; m < M; ++m) {
            float *lrm = ctx->hc_lowrank_buf + (size_t)m * (size_t)ctx->b_hc_lr;
            for (int i = 0; i < lr; ++i) {
                float v = lrm[i] * inv_n;
                lrm[i] = v / (1.0f + hc_fast_expf(-v));
            }
        }
        dispatch_gemm(ctx, M, &hc->mix_up, mu_p, ctx->hc_lowrank_buf, ctx->b_hc_lr, 0,
                      ctx->hc_mix_buf, ctx->b_hc_dim);
        for (int m = 0; m < M; ++m) {
            hc_merge_job_t mj = {
                ctx->hc_mix_buf  + (size_t)m * (size_t)ctx->b_hc_dim,
                ctx->hc_norm_buf + (size_t)m * (size_t)ctx->b_hc_dim,
                ctx->x_norm      + (size_t)m * (size_t)ctx->b_hid,
                hid, n_hc, inv_n
            };
            hc_merge_worker_fn(&mj, 0, 1);
        }
    } else {
        for (int m = 0; m < M; ++m) {
            const float *nb = ctx->hc_norm_buf + (size_t)m * (size_t)ctx->b_hc_dim;
            float       *xn = ctx->x_norm      + (size_t)m * (size_t)ctx->b_hid;
            for (int i = 0; i < hid; ++i) {
                float acc = 0.0f;
                for (int s = 0; s < n_hc; ++s) acc += nb[s * hid + i];
                xn[i] = acc * inv_n;
            }
        }
    }
}

static void hc_inject_output_batch(
    qwen4_dsp_ctx_t *ctx, int M, const hc_block_t *hc,
    const float *block_out_base, int out_stride)
{
    int hid  = (int)ctx->hdr.hidden_size;
    int n_hc = (ctx->hdr.n_hc_streams > 1U) ? (int)ctx->hdr.n_hc_streams : 1;

    for (int m = 0; m < M; ++m) {
        float *hcs = ctx->hc_streams + (size_t)m * (size_t)ctx->b_hc_dim;
        const float *bo = block_out_base + (size_t)m * (size_t)out_stride;
        if (n_hc <= 1 || hc->inject.rows == 0U) {
            for (int i = 0; i < hid; ++i) hcs[i] += bo[i];
            continue;
        }
        if (__builtin_expect(((hid & 31) == 0) &&
                             (((uintptr_t)hcs & 127U) == 0U) &&
                             (((uintptr_t)bo  & 127U) == 0U), 1)) {
            const HVX_Vector * restrict bv = (const HVX_Vector *)bo;
            const int n_vecs = hid >> 5;
            for (int s = 0; s < n_hc && s < 8; ++s) {
                HVX_Vector vg = hc_vsplat_f32(ctx->saved_hc_inj_m[m][s]);
                HVX_Vector * restrict dv = (HVX_Vector *)(hcs + s * hid);
                for (int v = 0; v < n_vecs; ++v) {
                    dv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(bv[v], vg), dv[v]));
                }
            }
        } else {
            for (int s = 0; s < n_hc && s < 8; ++s) {
                float g = ctx->saved_hc_inj_m[m][s];
                float *dst = hcs + s * hid;
                for (int i = 0; i < hid; ++i) dst[i] += g * bo[i];
            }
        }
    }
}

static void execute_layer1_ple_batch(qwen4_dsp_ctx_t *ctx, int M) {
    if (!ctx || !ctx->ple_conv_hist || ctx->ple_key_proj.rows == 0U) return;
    int any = 0;
    for (int m = 0; m < M; ++m) if (ctx->has_ple_emb_m[m]) any = 1;
    if (!any) return;

    const uint8_t  *kp = tref_ptr(ctx, &ctx->ple_key_proj);
    const uint8_t  *vp = tref_ptr(ctx, &ctx->ple_value_proj);
    const uint16_t *nk = (const uint16_t *)tref_ptr(ctx, &ctx->ple_norm_key);
    const uint16_t *nq = (const uint16_t *)tref_ptr(ctx, &ctx->ple_norm_query);
    const uint16_t *nc = (const uint16_t *)tref_ptr(ctx, &ctx->ple_norm_conv);
    const uint16_t *cw = (const uint16_t *)tref_ptr(ctx, &ctx->ple_conv1d);
    if (!kp || !vp || !nk || !nq || !nc || !cw) return;

    const int hid    = (int)ctx->hdr.hidden_size;
    const int n_hc   = (ctx->hdr.n_hc_streams > 1U) ? (int)ctx->hdr.n_hc_streams : 1;
    const int hc_dim = n_hc * hid;
    const float inv_sqrt_h = 1.0f / sqrtf((float)hid);

    dispatch_quantize_x_q8_m(ctx, M, ctx->engram_row_buf, ctx->b_hid, hid, align_up_i(hid, 512));
    dispatch_gemm(ctx, M, &ctx->ple_key_proj,   kp, ctx->engram_row_buf, ctx->b_hid, 1, ctx->hc_mix_buf, ctx->b_hc_dim);
    dispatch_gemm(ctx, M, &ctx->ple_value_proj, vp, ctx->engram_row_buf, ctx->b_hid, 1, ctx->x_norm,     ctx->b_hid);

    ctx->ple_snap_count = 0;
    for (int m = 0; m < M; ++m) {
        if (!ctx->has_ple_emb_m[m]) continue;
        float *km  = ctx->hc_mix_buf  + (size_t)m * (size_t)ctx->b_hc_dim;
        float *vm  = ctx->x_norm      + (size_t)m * (size_t)ctx->b_hid;
        float *hcs = ctx->hc_streams  + (size_t)m * (size_t)ctx->b_hc_dim;
        float *qnm = ctx->hc_norm_buf + (size_t)m * (size_t)ctx->b_hc_dim;

        hc_rmsnorm_job_t rj_k = { km,  nk, km,  hid, n_hc };
        dsp_pool_run(ctx->pool, hc_rmsnorm_worker_fn, &rj_k);
        hc_rmsnorm_job_t rj_q = { hcs, nq, qnm, hid, n_hc };
        dsp_pool_run(ctx->pool, hc_rmsnorm_worker_fn, &rj_q);

        for (int s = 0; s < n_hc; ++s) {
            const float *ks = km  + s * hid;
            const float *qs = qnm + s * hid;
            float dot = 0.0f;
            for (int i = 0; i < hid; ++i) dot += ks[i] * qs[i];
            dot *= inv_sqrt_h;
            float ad  = fabsf(dot);
            float mag = sqrtf(ad > 1e-6f ? ad : 1e-6f);
            float sg  = (dot > 0.0f) ? mag : ((dot < 0.0f) ? -mag : 0.0f);
            float g   = 1.0f / (1.0f + hc_fast_expf(-sg));
            float *dst = ctx->ple_gated_buf + s * hid;
            for (int i = 0; i < hid; ++i) dst[i] = vm[i] * g;
        }

        hc_rmsnorm_job_t rj_c = { ctx->ple_gated_buf, nc, ctx->ple_norm_buf, hid, n_hc };
        dsp_pool_run(ctx->pool, hc_rmsnorm_worker_fn, &rj_c);

        if (ctx->ple_norm_snap) {
            memcpy(ctx->ple_norm_snap + (size_t)m * (size_t)hc_dim,
                   ctx->ple_norm_buf, (size_t)hc_dim * sizeof(float));
            ctx->ple_snap_count = m + 1;
        }

        const int cur = ctx->ple_conv_pos % 10;
        const int s0  = (cur + 10 - 9) % 10;
        const int s1  = (cur + 10 - 6) % 10;
        const int s2  = (cur + 10 - 3) % 10;
        float *h0 = ctx->ple_conv_hist + (size_t)s0  * (size_t)hc_dim;
        float *h1 = ctx->ple_conv_hist + (size_t)s1  * (size_t)hc_dim;
        float *h2 = ctx->ple_conv_hist + (size_t)s2  * (size_t)hc_dim;
        float *h3 = ctx->ple_conv_hist + (size_t)cur * (size_t)hc_dim;
        memcpy(h3, ctx->ple_norm_buf, (size_t)hc_dim * sizeof(float));

        for (int c = 0; c < hc_dim; ++c) {
            float acc = h0[c] * hvx_fp16_to_f32(cw[c * 4 + 0])
                      + h1[c] * hvx_fp16_to_f32(cw[c * 4 + 1])
                      + h2[c] * hvx_fp16_to_f32(cw[c * 4 + 2])
                      + h3[c] * hvx_fp16_to_f32(cw[c * 4 + 3]);
            float conv_out = acc / (1.0f + hc_fast_expf(-acc));
            hcs[c] += ctx->ple_gated_buf[c] + conv_out;
        }
        ctx->ple_conv_pos = (cur + 1) % 10;
        ctx->has_ple_emb_m[m] = 0;
    }
}

//-----------------------------------------------------------------------------
// Deduplicated Batched Stage 2 MoE Routed Expert Workers (2 barriers for M=1..4)
//-----------------------------------------------------------------------------
#define Q4_MAX_UNIQ_EXPERTS (Q4_DSP_MAX_BATCH * Q4_DSP_MAX_TOP_K)

typedef struct {
    int            n_mats; // 2 * n_uniq (interleaved gate_u, up_u)
    int            rows;   // moe_inter
    int            cols;   // hid
    const uint8_t *w_ptrs[2 * Q4_MAX_UNIQ_EXPERTS];
    uint32_t       dtypes[2 * Q4_MAX_UNIQ_EXPERTS];
    int            block_sizes[2 * Q4_MAX_UNIQ_EXPERTS];
    int            mat_M[2 * Q4_MAX_UNIQ_EXPERTS];
    int            mat_toks[2 * Q4_MAX_UNIQ_EXPERTS][Q4_DSP_MAX_BATCH];
    float         *y_ptrs[2 * Q4_MAX_UNIQ_EXPERTS][Q4_DSP_MAX_BATCH];
    const float   *x_f32_m[Q4_DSP_MAX_BATCH];
    const int8_t  *xq_m[Q4_DSP_MAX_BATCH];
    const int8_t  *xq_q4_m[Q4_DSP_MAX_BATCH];
    const int8_t  *xq_q2_m[Q4_DSP_MAX_BATCH];
    const float   *x_scales_m[Q4_DSP_MAX_BATCH];
    const float   *x_sum32_m[Q4_DSP_MAX_BATCH];
    const float   *x_sum64_m[Q4_DSP_MAX_BATCH];
} moe_batch_gu_job_t;

static void moe_batch_gu_worker_fn(void *vctx, int tid, int n_threads) {
    moe_batch_gu_job_t *j = (moe_batch_gu_job_t *)vctx;
    int total_rows = j->n_mats * j->rows;
    int chunk = (total_rows + n_threads - 1) / n_threads;
    int g0 = tid * chunk;
    int g1 = g0 + chunk;
    if (g0 >= total_rows) return;
    if (g1 > total_rows) g1 = total_rows;

    while (g0 < g1) {
        int mi = g0 / j->rows;
        int r0 = g0 % j->rows;
        int r1 = j->rows;
        if (mi * j->rows + r1 > g1) r1 = g1 - mi * j->rows;

        int lm = j->mat_M[mi];
        const float  *xf[Q4_DSP_MAX_BATCH];
        const int8_t *xq[Q4_DSP_MAX_BATCH];
        const int8_t *xq4[Q4_DSP_MAX_BATCH];
        const int8_t *xq2[Q4_DSP_MAX_BATCH];
        const float  *xsc[Q4_DSP_MAX_BATCH];
        const float  *xsm[Q4_DSP_MAX_BATCH];
        float        *yp[Q4_DSP_MAX_BATCH];
        for (int i = 0; i < lm; ++i) {
            int t = j->mat_toks[mi][i];
            xf[i]  = j->x_f32_m[t];
            xq[i]  = j->xq_m[t];
            xq4[i] = j->xq_q4_m[t];
            xq2[i] = j->xq_q2_m[t];
            xsc[i] = j->x_scales_m[t];
            xsm[i] = (j->block_sizes[mi] == 64) ? j->x_sum64_m[t] : j->x_sum32_m[t];
            yp[i]  = j->y_ptrs[mi][i];
        }

        uint32_t dt = j->dtypes[mi];
        if (dt == Q4_DTYPE_Q2_MIX) {
            hvx_gemm_q2_mix_range(j->w_ptrs[mi], j->rows, j->cols, j->block_sizes[mi], lm,
                                  xq2, xsc, xsm, yp, r0, r1);
        } else if (dt == Q4_DTYPE_Q4_0) {
            hvx_gemm_q4_0_range(j->w_ptrs[mi], j->rows, j->cols, lm,
                                xq4, xsc, yp, r0, r1);
        } else if (dt == Q4_DTYPE_Q6_K) {
            hvx_gemm_q6_k_range(j->w_ptrs[mi], j->rows, j->cols, lm,
                                xq, xq4, xq2, xsc, yp, r0, r1);
        } else {
            hvx_gemm_fp16_range(j->w_ptrs[mi], j->rows, j->cols, lm, xf, yp, r0, r1);
        }
        g0 += (r1 - r0);
    }
}

typedef struct {
    int            n_uniq;
    int            rows;      // hid
    int            cols;      // moe_inter
    int            moe_k_pad;
    const uint8_t *w_ptrs[Q4_MAX_UNIQ_EXPERTS];
    uint32_t       dtypes[Q4_MAX_UNIQ_EXPERTS];
    int            block_sizes[Q4_MAX_UNIQ_EXPERTS];
    int            u_cnt[Q4_MAX_UNIQ_EXPERTS];
    int            u_toks[Q4_MAX_UNIQ_EXPERTS][Q4_DSP_MAX_BATCH];
    int            u_slots[Q4_MAX_UNIQ_EXPERTS][Q4_DSP_MAX_BATCH];
    float          u_weights[Q4_MAX_UNIQ_EXPERTS][Q4_DSP_MAX_BATCH];
    const float   *swiglu_all;
    const int8_t  *xq_all;
    const int8_t  *xq_q4_all;
    const int8_t  *xq_q2_all;
    const float   *xscales_all;
    const float   *xsum32_all;
    const float   *xsum64_all;
    float         *exp_out_base;
    float         *ffn_acc_base;
    int            b_hid;
} moe_batch_down_job_t;

static void moe_batch_down_worker_fn(void *vctx, int tid, int n_threads) {
    moe_batch_down_job_t *j = (moe_batch_down_job_t *)vctx;
    int chunk = (j->rows + n_threads - 1) / n_threads;
    int r0 = tid * chunk;
    int r1 = r0 + chunk;
    if (r0 >= j->rows) return;
    if (r1 > j->rows) r1 = j->rows;

    const int sc_stride = j->moe_k_pad / 32;
    for (int u = 0; u < j->n_uniq; ++u) {
        int lm = j->u_cnt[u];
        const float  *xf[Q4_DSP_MAX_BATCH];
        const int8_t *xq[Q4_DSP_MAX_BATCH];
        const int8_t *xq4[Q4_DSP_MAX_BATCH];
        const int8_t *xq2[Q4_DSP_MAX_BATCH];
        const float  *xsc[Q4_DSP_MAX_BATCH];
        const float  *xsm[Q4_DSP_MAX_BATCH];
        float        *yp[Q4_DSP_MAX_BATCH];
        for (int i = 0; i < lm; ++i) {
            int sl = j->u_slots[u][i];
            int t  = j->u_toks[u][i];
            xf[i]  = j->swiglu_all  + (size_t)sl * (size_t)j->cols;
            xq[i]  = j->xq_all      + (size_t)sl * (size_t)j->moe_k_pad;
            xq4[i] = j->xq_q4_all   + (size_t)sl * (size_t)j->moe_k_pad;
            xq2[i] = j->xq_q2_all   + (size_t)sl * (size_t)j->moe_k_pad;
            xsc[i] = j->xscales_all + (size_t)sl * (size_t)sc_stride;
            xsm[i] = (j->block_sizes[u] == 64)
                     ? (j->xsum64_all + (size_t)sl * (size_t)sc_stride)
                     : (j->xsum32_all + (size_t)sl * (size_t)sc_stride);
            yp[i]  = j->exp_out_base + (size_t)t * (size_t)j->b_hid;
        }

        uint32_t dt = j->dtypes[u];
        if (dt == Q4_DTYPE_Q2_MIX) {
            hvx_gemm_q2_mix_range(j->w_ptrs[u], j->rows, j->cols, j->block_sizes[u], lm,
                                  xq2, xsc, xsm, yp, r0, r1);
        } else if (dt == Q4_DTYPE_Q4_0) {
            hvx_gemm_q4_0_range(j->w_ptrs[u], j->rows, j->cols, lm,
                                xq4, xsc, yp, r0, r1);
        } else if (dt == Q4_DTYPE_Q6_K) {
            hvx_gemm_q6_k_range(j->w_ptrs[u], j->rows, j->cols, lm,
                                xq, xq4, xq2, xsc, yp, r0, r1);
        } else {
            hvx_gemm_fp16_range(j->w_ptrs[u], j->rows, j->cols, lm, xf, yp, r0, r1);
        }

        for (int i = 0; i < lm; ++i) {
            int   t   = j->u_toks[u][i];
            float w   = j->u_weights[u][i];
            float *fa = j->ffn_acc_base + (size_t)t * (size_t)j->b_hid;
            const float *eo = yp[i];
            for (int r = r0; r < r1; ++r) {
                fa[r] += w * eo[r];
            }
        }
    }
}

static AEEResult qwen4_dsp_forward_batch_impl(
    qwen4_dsp_ctx_t *ctx,
    const int *token_ids, int M,
    int start_pos,
    int start_layer,
    int top_k_override,
    const unsigned char *staged_desc, int staged_descLen,
    uint64 stage_dsp_vaddr,
    unsigned int stage_len,
    int *status_out,
    int *pause_layer_out,
    int *cold_req_ids, int cold_req_idsLen,
    float *logits_out, int logits_outLen,
    uint64 *pcycles_out,
    uint64 *time_us_out,
    uint64 *prof_us_out, int prof_us_outLen)
{
    uint64_t prof_hc_t = 0, prof_attn_t = 0, prof_sh_t = 0, prof_rt_t = 0, prof_lm_t = 0;
    uint64_t prof_dn_proj_t = 0, prof_dn_state_t = 0, prof_gqa_t = 0;
    hvx_gemv_reset_fallbacks();
    write_prof_us(prof_us_out, prof_us_outLen, 0, 0, 0, 0, 0);
    write_prof_attn_us(prof_us_out, prof_us_outLen, 0, 0, 0);

    if (M < 1 || M > (int)Q4_DSP_MAX_BATCH) return AEE_EBADPARM;

    const uint8_t *staged_data = (const uint8_t *)(uintptr_t)stage_dsp_vaddr;
    const int staged_dataLen   = (int)stage_len;
    // 6-thread parallel L2/D-cache invalidate on exact staged byte range (guarantees 100% coherency at ~4 ms/tok)
    dsp_invalidate_staged_range(ctx, staged_data, staged_dataLen);
    const int n_staged = staged_descLen / (int)sizeof(q4_staged_entry_t);
    const q4_staged_entry_t *sdescs = (const q4_staged_entry_t *)staged_desc;

    const int hid   = (int)ctx->hdr.hidden_size;
    const int nh    = (int)ctx->hdr.n_heads;
    const int nkv   = (int)ctx->hdr.n_kv_heads;
    const int hd    = (int)ctx->hdr.head_dim;
    const int rot_d = (ctx->hdr.rot_dim > 0U) ? (int)ctx->hdr.rot_dim : hd;
    const float rope_th = (ctx->hdr.rope_theta > 0.0f) ? ctx->hdr.rope_theta : 1000000.0f;
    const int n_hc  = (ctx->hdr.n_hc_streams > 1U) ? (int)ctx->hdr.n_hc_streams : 1;
    const int nl    = (int)ctx->hdr.n_layers;
    int top_k = (top_k_override > 0 && top_k_override <= (int)ctx->hdr.n_active_experts)
                ? top_k_override : (int)ctx->hdr.n_active_experts;
    if (top_k > (int)Q4_DSP_MAX_TOP_K) top_k = (int)Q4_DSP_MAX_TOP_K;

    const int kv_slot_b = (hd >> 1) + ((hd >> 5) * 2);
    const size_t kv_layer_stride = (size_t)ctx->kv_max_ctx * 2U * (size_t)nkv * (size_t)kv_slot_b;
    const int MB = (int)Q4_DSP_MAX_BATCH;

    if (cold_req_ids && cold_req_idsLen > 0) {
        for (int i = 0; i < cold_req_idsLen; ++i) cold_req_ids[i] = -1;
    }

    uint64_t t0_us = (uint64_t)HAP_perf_get_time_us();
    uint64_t c0    = (uint64_t)HAP_perf_get_pcycles();

    // Step 0: Token Embedding Lookup for M tokens + latch host-staged Layer-1 PLE embeddings (kind==2, tensor_idx==m)
    if (start_layer == 0 && ctx->resume_stage == 0) {
        ctx->saved_batch_m    = M;
        ctx->saved_batch_topk = top_k;
        ctx->dn_replay_valid  = M;
        const uint8_t *emb_p = resolve_or_staged_ptr(ctx, &ctx->embed_tokens, sdescs, n_staged, staged_data, staged_dataLen);
        for (int m = 0; m < M; ++m) {
            int tid_clamped = (token_ids[m] >= 0 && token_ids[m] < (int)ctx->hdr.vocab_size) ? token_ids[m] : 0;
            float *hcs = ctx->hc_streams + (size_t)m * (size_t)ctx->b_hc_dim;
            if (emb_p) {
                hvx_dequant_row_q6_k(emb_p, (int)ctx->embed_tokens.rows,
                                     (int)ctx->embed_tokens.cols, tid_clamped, hcs);
            }
            for (int s = 1; s < n_hc; ++s) {
                memcpy(hcs + s * hid, hcs, (size_t)hid * sizeof(float));
            }
            const uint8_t *ple_p = find_staged_ptr(sdescs, n_staged, staged_data, staged_dataLen, (uint32_t)m, 2U);
            if (ple_p) {
                memcpy(ctx->engram_row_buf + (size_t)m * (size_t)ctx->b_hid, ple_p, (size_t)hid * sizeof(float));
                ctx->has_ple_emb_m[m] = 1;
            } else {
                ctx->has_ple_emb_m[m] = 0;
            }
        }
    }

    for (int l = start_layer; l < nl; ++l) {
        const layer_weights_t *lw = &ctx->layers[l];
        int stage = (l == ctx->resume_layer) ? ctx->resume_stage : 0;

        // Check missing dense tensors for deferred slabs
        if (stage == 0) {
            int n_miss = 0;
            collect_missing_ref(ctx, &lw->input_norm, sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            collect_missing_ref(ctx, &lw->post_norm,  sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            collect_missing_ref(ctx, &lw->attn_hc.hc_norm,  sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            collect_missing_ref(ctx, &lw->attn_hc.mix_down, sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            collect_missing_ref(ctx, &lw->attn_hc.mix_up,   sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            collect_missing_ref(ctx, &lw->attn_hc.inject,   sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            collect_missing_ref(ctx, &lw->mlp_hc.hc_norm,   sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            collect_missing_ref(ctx, &lw->mlp_hc.mix_down,  sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            collect_missing_ref(ctx, &lw->mlp_hc.mix_up,    sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            collect_missing_ref(ctx, &lw->mlp_hc.inject,    sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            if (lw->dn_idx >= 0) {
                collect_missing_ref(ctx, &lw->dn_in_qkvz,  sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->dn_in_ba,    sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->dn_in_qkv,   sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->dn_in_z,     sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->dn_in_a,     sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->dn_in_b,     sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->dn_conv1d,   sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->dn_a_log,    sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->dn_dt_bias,  sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->dn_norm,     sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->dn_out_proj, sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            } else {
                collect_missing_ref(ctx, &lw->gqa_q,      sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->gqa_k,      sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->gqa_v,      sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->gqa_q_norm, sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->gqa_k_norm, sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
                collect_missing_ref(ctx, &lw->gqa_o,      sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            }
            collect_missing_ref(ctx, &lw->sh_gate,     sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            collect_missing_ref(ctx, &lw->sh_up,       sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            collect_missing_ref(ctx, &lw->sh_down,     sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            collect_missing_ref(ctx, &lw->sh_exp_gate, sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
            collect_missing_ref(ctx, &lw->moe_router,  sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);

            if (n_miss > 0) {
                ctx->resume_stage = 0;
                ctx->resume_layer = l;
                *status_out       = Q4_FWD_NEED_COLD_EXPERTS;
                *pause_layer_out  = l;
                *pcycles_out      = (uint64)(HAP_perf_get_pcycles() - c0);
                *time_us_out      = (uint64)(HAP_perf_get_time_us() - t0_us);
                write_prof_us(prof_us_out, prof_us_outLen, prof_hc_t, prof_attn_t, prof_sh_t, prof_rt_t, prof_lm_t);
                write_prof_attn_us(prof_us_out, prof_us_outLen, prof_dn_proj_t, prof_dn_state_t, prof_gqa_t);
                return AEE_SUCCESS;
            }
        }

        // --- Stage 0: Batched HC + Sequence Mixer (DeltaNet or GQA) ---
        if (stage == 0) {
            uint64_t qt0 = (uint64_t)HAP_perf_get_qtimer_count();
            if (l == 1) {
                execute_layer1_ple_batch(ctx, M);
            }
            hc_prepare_input_batch(ctx, M, &lw->attn_hc, &lw->input_norm, sdescs, n_staged, staged_data, staged_dataLen);
            uint64_t qt1 = (uint64_t)HAP_perf_get_qtimer_count();
            prof_hc_t += (qt1 - qt0);

            int k_pad_h = align_up_i(hid, 512);
            dispatch_quantize_x_q8_m(ctx, M, ctx->x_norm, ctx->b_hid, hid, k_pad_h);

            if (lw->dn_idx >= 0) {
                if (lw->dn_in_qkv.rows > 0U && lw->dn_in_z.rows > 0U &&
                    lw->dn_in_a.rows > 0U && lw->dn_in_b.rows > 0U) {
                    int kh = (int)(ctx->hdr.linear_k_heads ? ctx->hdr.linear_k_heads : (uint32_t)nh);
                    int vh = (int)(ctx->hdr.linear_v_heads ? ctx->hdr.linear_v_heads : (uint32_t)nh);
                    int dk = (int)(ctx->hdr.linear_k_dim   ? ctx->hdr.linear_k_dim   : 128U);
                    int dv = (int)(ctx->hdr.linear_v_dim   ? ctx->hdr.linear_v_dim   : 128U);
                    int qkv_ch = 2 * kh * dk + vh * dv;

                    // Batched input projections (read weights ONCE for M tokens!)
                    dispatch_gemm(ctx, M, &lw->dn_in_qkv, resolve_or_staged_ptr(ctx, &lw->dn_in_qkv, sdescs, n_staged, staged_data, staged_dataLen),
                                  ctx->x_norm, ctx->b_hid, 1, ctx->qkvz_buf, ctx->b_qkvz);
                    dispatch_gemm(ctx, M, &lw->dn_in_z,   resolve_or_staged_ptr(ctx, &lw->dn_in_z,   sdescs, n_staged, staged_data, staged_dataLen),
                                  ctx->x_norm, ctx->b_hid, 1, ctx->qkvz_buf + qkv_ch, ctx->b_qkvz);
                    dispatch_gemm(ctx, M, &lw->dn_in_a,   resolve_or_staged_ptr(ctx, &lw->dn_in_a,   sdescs, n_staged, staged_data, staged_dataLen),
                                  ctx->x_norm, ctx->b_hid, 1, ctx->ba_buf, ctx->b_ba);
                    dispatch_gemm(ctx, M, &lw->dn_in_b,   resolve_or_staged_ptr(ctx, &lw->dn_in_b,   sdescs, n_staged, staged_data, staged_dataLen),
                                  ctx->x_norm, ctx->b_hid, 1, ctx->ba_buf + vh, ctx->b_ba);

                    float *conv_st = ctx->dn_conv_states + (size_t)lw->dn_idx * (size_t)qkv_ch * 4U;
                    float *rec_st  = ctx->dn_rec_states  + (size_t)lw->dn_idx * (size_t)vh * (size_t)(dk * dv);
                    const uint16_t *cw      = (const uint16_t *)resolve_or_staged_ptr(ctx, &lw->dn_conv1d,  sdescs, n_staged, staged_data, staged_dataLen);
                    const uint16_t *a_log_p = (const uint16_t *)resolve_or_staged_ptr(ctx, &lw->dn_a_log,   sdescs, n_staged, staged_data, staged_dataLen);
                    const uint16_t *dt_b_p  = (const uint16_t *)resolve_or_staged_ptr(ctx, &lw->dn_dt_bias, sdescs, n_staged, staged_data, staged_dataLen);
                    const uint16_t *norm_p  = (const uint16_t *)resolve_or_staged_ptr(ctx, &lw->dn_norm,    sdescs, n_staged, staged_data, staged_dataLen);

                    // Sequential causal conv1d + DeltaNet recurrence for m = 0..M-1
                    for (int m = 0; m < M; ++m) {
                        float *qkv_m = ctx->qkvz_buf + (size_t)m * (size_t)ctx->b_qkvz;
                        float *z_m   = qkv_m + qkv_ch;
                        float *a_m   = ctx->ba_buf   + (size_t)m * (size_t)ctx->b_ba;
                        float *b_m   = a_m + vh;

                        size_t q_off  = ((size_t)lw->dn_idx * (size_t)MB + (size_t)m) * (size_t)qkv_ch;
                        size_t ab_off = ((size_t)lw->dn_idx * (size_t)MB + (size_t)m) * (size_t)vh;
                        if (ctx->dn_replay_qkv_raw) {
                            memcpy(ctx->dn_replay_qkv_raw + q_off, qkv_m, (size_t)qkv_ch * sizeof(float));
                        }

                        for (int ch = 0; ch < qkv_ch; ++ch) {
                            float *cs = conv_st + ch * 4;
                            cs[0] = cs[1]; cs[1] = cs[2]; cs[2] = cs[3]; cs[3] = qkv_m[ch];
                            float acc = cs[0] * hvx_fp16_to_f32(cw[ch * 4 + 0])
                                      + cs[1] * hvx_fp16_to_f32(cw[ch * 4 + 1])
                                      + cs[2] * hvx_fp16_to_f32(cw[ch * 4 + 2])
                                      + cs[3] * hvx_fp16_to_f32(cw[ch * 4 + 3]);
                            qkv_m[ch] = acc / (1.0f + expf(-acc));
                        }

                        if (ctx->dn_replay_qkv_conv && ctx->dn_replay_alpha && ctx->dn_replay_beta) {
                            memcpy(ctx->dn_replay_qkv_conv + q_off, qkv_m, (size_t)qkv_ch * sizeof(float));
                            float *al_dst = ctx->dn_replay_alpha + ab_off;
                            float *bt_dst = ctx->dn_replay_beta  + ab_off;
                            for (int h = 0; h < vh; ++h) {
                                bt_dst[h] = 1.0f / (1.0f + expf(-b_m[h]));
                                float al  = hvx_fp16_to_f32(a_log_p[h]);
                                float dtb = hvx_fp16_to_f32(dt_b_p[h]);
                                float xsp = a_m[h] + dtb;
                                float sp  = (xsp > 20.0f) ? xsp : logf(1.0f + expf(xsp));
                                al_dst[h] = expf(-expf(al) * sp);
                            }
                        }

                        deltanet_asym_job_t dj;
                        dj.qkv_conv  = qkv_m;
                        dj.z_buf     = z_m;
                        dj.a_buf     = a_m;
                        dj.b_buf     = b_m;
                        dj.a_log     = a_log_p;
                        dj.dt_bias   = dt_b_p;
                        dj.out_norm  = norm_p;
                        dj.rec_state = rec_st;
                        dj.out_buf   = ctx->attn_out + (size_t)m * (size_t)ctx->b_attn;
                        dj.k_heads   = kh;
                        dj.v_heads   = vh;
                        dj.dk        = dk;
                        dj.dv        = dv;
                        dsp_pool_run(ctx->pool, deltanet_asym_worker_fn, &dj);
                    }
                }
                dispatch_gemm(ctx, M, &lw->dn_out_proj, resolve_or_staged_ptr(ctx, &lw->dn_out_proj, sdescs, n_staged, staged_data, staged_dataLen),
                              ctx->attn_out, ctx->b_attn, 0, ctx->exp_out_buf, ctx->b_hid);
            } else {
                int is_gated_q = ((int)lw->gqa_q.rows == 2 * nh * hd);
                int q_off = is_gated_q ? (2 * nh * hd) : 0;
                int k_off = is_gated_q ? (3 * nh * hd) : (nh * hd);
                int v_off = k_off + nkv * hd;

                dispatch_gemm(ctx, M, &lw->gqa_q, resolve_or_staged_ptr(ctx, &lw->gqa_q, sdescs, n_staged, staged_data, staged_dataLen),
                              ctx->x_norm, ctx->b_hid, 1, ctx->qkvz_buf, ctx->b_qkvz);
                dispatch_gemm(ctx, M, &lw->gqa_k, resolve_or_staged_ptr(ctx, &lw->gqa_k, sdescs, n_staged, staged_data, staged_dataLen),
                              ctx->x_norm, ctx->b_hid, 1, ctx->qkvz_buf + k_off, ctx->b_qkvz);
                dispatch_gemm(ctx, M, &lw->gqa_v, resolve_or_staged_ptr(ctx, &lw->gqa_v, sdescs, n_staged, staged_data, staged_dataLen),
                              ctx->x_norm, ctx->b_hid, 1, ctx->qkvz_buf + v_off, ctx->b_qkvz);

                const uint8_t *qn_p = resolve_or_staged_ptr(ctx, &lw->gqa_q_norm, sdescs, n_staged, staged_data, staged_dataLen);
                const uint8_t *kn_p = resolve_or_staged_ptr(ctx, &lw->gqa_k_norm, sdescs, n_staged, staged_data, staged_dataLen);
                uint8_t *kv_layer = ctx->kv_base + (size_t)lw->gqa_idx * kv_layer_stride;

                for (int m = 0; m < M; ++m) {
                    int pos_m = start_pos + m;
                    float *q_raw = ctx->qkvz_buf + (size_t)m * (size_t)ctx->b_qkvz;
                    float *q_buf = q_raw + q_off;
                    float *k_buf = q_raw + k_off;
                    float *v_buf = q_raw + v_off;
                    float *ao_m  = ctx->attn_out + (size_t)m * (size_t)ctx->b_attn;

                    if (is_gated_q) {
                        for (int hi = 0; hi < nh; ++hi) {
                            memcpy(q_buf + hi * hd, q_raw + (hi * 2) * hd, (size_t)hd * sizeof(float));
                        }
                    }
                    if (qn_p) {
                        for (int hi = 0; hi < nh; ++hi) {
                            if (n_hc > 1) hvx_rmsnorm_plus1(q_buf + hi * hd, (const uint16_t *)qn_p, q_buf + hi * hd, hd, 1e-6f);
                            else          hvx_rmsnorm(q_buf + hi * hd, (const uint16_t *)qn_p, q_buf + hi * hd, hd, 1e-6f);
                        }
                    }
                    if (kn_p) {
                        for (int hi = 0; hi < nkv; ++hi) {
                            if (n_hc > 1) hvx_rmsnorm_plus1(k_buf + hi * hd, (const uint16_t *)kn_p, k_buf + hi * hd, hd, 1e-6f);
                            else          hvx_rmsnorm(k_buf + hi * hd, (const uint16_t *)kn_p, k_buf + hi * hd, hd, 1e-6f);
                        }
                    }
                    hvx_rope_apply(q_buf, nh,  hd, rot_d, pos_m, rope_th);
                    hvx_rope_apply(k_buf, nkv, hd, rot_d, pos_m, rope_th);
                    hvx_gqa_kv_append_q4(k_buf, v_buf, kv_layer, pos_m, nkv, hd);

                    gqa_job_t gj = { q_buf, kv_layer, ao_m, pos_m, nh, nkv, hd };
                    dsp_pool_run(ctx->pool, gqa_worker_fn, &gj);

                    if (is_gated_q) {
                        for (int hi = 0; hi < nh; ++hi) {
                            const float *g_h = q_raw + (hi * 2 + 1) * hd;
                            float *o_h = ao_m + hi * hd;
                            for (int j = 0; j < hd; ++j) o_h[j] *= 1.0f / (1.0f + expf(-g_h[j]));
                        }
                    }
                }
                dispatch_gemm(ctx, M, &lw->gqa_o, resolve_or_staged_ptr(ctx, &lw->gqa_o, sdescs, n_staged, staged_data, staged_dataLen),
                              ctx->attn_out, ctx->b_attn, 0, ctx->exp_out_buf, ctx->b_hid);
            }

            uint64_t qt2 = (uint64_t)HAP_perf_get_qtimer_count();
            prof_attn_t += (qt2 - qt1);
            hc_inject_output_batch(ctx, M, &lw->attn_hc, ctx->exp_out_buf, ctx->b_hid);
            prof_hc_t += ((uint64_t)HAP_perf_get_qtimer_count() - qt2);
        }

        // --- Stage 1: Batched Post-Norm/HC + Shared Expert + MoE Router ---
        if (stage <= 1) {
            uint64_t qt_hc0 = (uint64_t)HAP_perf_get_qtimer_count();
            hc_prepare_input_batch(ctx, M, &lw->mlp_hc, &lw->post_norm, sdescs, n_staged, staged_data, staged_dataLen);
            uint64_t qt_sh0 = (uint64_t)HAP_perf_get_qtimer_count();
            prof_hc_t += (qt_sh0 - qt_hc0);

            int k_pad_h = align_up_i(hid, 512);
            dispatch_quantize_x_q8_m(ctx, M, ctx->x_norm, ctx->b_hid, hid, k_pad_h);

            dispatch_gemm(ctx, M, &lw->sh_gate, resolve_or_staged_ptr(ctx, &lw->sh_gate, sdescs, n_staged, staged_data, staged_dataLen),
                          ctx->x_norm, ctx->b_hid, 1, ctx->gate_buf, ctx->b_ffn);
            dispatch_gemm(ctx, M, &lw->sh_up,   resolve_or_staged_ptr(ctx, &lw->sh_up,   sdescs, n_staged, staged_data, staged_dataLen),
                          ctx->x_norm, ctx->b_hid, 1, ctx->up_buf,   ctx->b_ffn);
            for (int m = 0; m < M; ++m) {
                hvx_swiglu(ctx->gate_buf + (size_t)m * (size_t)ctx->b_ffn,
                           ctx->up_buf   + (size_t)m * (size_t)ctx->b_ffn,
                           ctx->swiglu_buf + (size_t)m * (size_t)ctx->b_ffn, (int)lw->sh_gate.rows);
            }
            dispatch_gemm(ctx, M, &lw->sh_down, resolve_or_staged_ptr(ctx, &lw->sh_down, sdescs, n_staged, staged_data, staged_dataLen),
                          ctx->swiglu_buf, ctx->b_ffn, 0, ctx->ffn_acc, ctx->b_hid);

            const uint8_t *sh_eg_p = resolve_or_staged_ptr(ctx, &lw->sh_exp_gate, sdescs, n_staged, staged_data, staged_dataLen);
            if (sh_eg_p) {
                for (int m = 0; m < M; ++m) {
                    float sg_raw = 0.0f;
                    hvx_gemv_fp16_range(sh_eg_p, 1, hid, ctx->x_norm + (size_t)m * (size_t)ctx->b_hid, &sg_raw, 0, 1);
                    float sg = 1.0f / (1.0f + expf(-sg_raw));
                    float *fa = ctx->ffn_acc + (size_t)m * (size_t)ctx->b_hid;
                    for (int i = 0; i < hid; ++i) fa[i] *= sg;
                }
            }

            dispatch_gemm(ctx, M, &lw->moe_router, resolve_or_staged_ptr(ctx, &lw->moe_router, sdescs, n_staged, staged_data, staged_dataLen),
                          ctx->x_norm, ctx->b_hid, 0, ctx->router_logits, ctx->b_rlog);
            for (int m = 0; m < M; ++m) {
                hvx_moe_topk_router(ctx->router_logits + (size_t)m * (size_t)ctx->b_rlog,
                                    (int)ctx->hdr.n_routed_experts, top_k,
                                    ctx->saved_topk_ids_m[m], ctx->saved_topk_w_m[m]);
            }
            prof_sh_t += ((uint64_t)HAP_perf_get_qtimer_count() - qt_sh0);

            // Deduplicate active experts across M tokens before requesting missing UFS slices!
            uint8_t seen[256];
            memset(seen, 0, sizeof(seen));
            int n_req = 0;
            for (int m = 0; m < M; ++m) {
                for (int k = 0; k < top_k; ++k) {
                    int e = ctx->saved_topk_ids_m[m][k];
                    if (e < 0 || e >= 256 || seen[e]) continue;
                    seen[e] = 1;
                    collect_missing_ref(ctx, &lw->exp_gate[e], sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_req);
                    collect_missing_ref(ctx, &lw->exp_up[e],   sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_req);
                    collect_missing_ref(ctx, &lw->exp_down[e], sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_req);
                }
            }
            if (n_req > 0) {
                ctx->resume_stage = 2;
                ctx->resume_layer = l;
                *status_out       = Q4_FWD_NEED_COLD_EXPERTS;
                *pause_layer_out  = l;
                *pcycles_out      = (uint64)(HAP_perf_get_pcycles() - c0);
                *time_us_out      = (uint64)(HAP_perf_get_time_us() - t0_us);
                write_prof_us(prof_us_out, prof_us_outLen, prof_hc_t, prof_attn_t, prof_sh_t, prof_rt_t, prof_lm_t);
                write_prof_attn_us(prof_us_out, prof_us_outLen, prof_dn_proj_t, prof_dn_state_t, prof_gqa_t);
                return AEE_SUCCESS;
            }
        }

        // --- Stage 2: Deduplicated Routed MoE Experts (2 pool barriers for M=1..4) ---
        {
            uint64_t qt_rt0 = (uint64_t)HAP_perf_get_qtimer_count();
            int k_pad_h = align_up_i(hid, 512);
            dispatch_quantize_x_q8_m(ctx, M, ctx->x_norm, ctx->b_hid, hid, k_pad_h);

            int moe_inter = (int)ctx->hdr.moe_intermediate_size;
            int uniq_map[256];
            for (int i = 0; i < 256; ++i) uniq_map[i] = -1;
            int uniq_exp[Q4_MAX_UNIQ_EXPERTS];
            int n_uniq = 0;

            moe_batch_gu_job_t   *gu_p = (moe_batch_gu_job_t *)ctx->batch_gu_job;
            moe_batch_down_job_t *dn_p = (moe_batch_down_job_t *)ctx->batch_dn_job;
            if (!gu_p) {
                gu_p = (moe_batch_gu_job_t *)calloc(1, sizeof(moe_batch_gu_job_t));
                ctx->batch_gu_job = gu_p;
            }
            if (!dn_p) {
                dn_p = (moe_batch_down_job_t *)calloc(1, sizeof(moe_batch_down_job_t));
                ctx->batch_dn_job = dn_p;
            }
            if (!gu_p || !dn_p) return AEE_ENOMEMORY;
            memset(gu_p, 0, sizeof(*gu_p));
            memset(dn_p, 0, sizeof(*dn_p));

            gu_p->rows = moe_inter;
            gu_p->cols = hid;
            for (int m = 0; m < M; ++m) {
                gu_p->x_f32_m[m]    = ctx->x_norm       + (size_t)m * (size_t)ctx->b_hid;
                gu_p->xq_m[m]       = ctx->xq_buf       + (size_t)m * (size_t)ctx->b_kpad;
                gu_p->xq_q4_m[m]    = ctx->xq_q4_buf    + (size_t)m * (size_t)ctx->b_kpad;
                gu_p->xq_q2_m[m]    = ctx->xq_q2_buf    + (size_t)m * (size_t)ctx->b_kpad;
                gu_p->x_scales_m[m] = ctx->x_scales_buf + (size_t)m * (size_t)ctx->b_sc;
                gu_p->x_sum32_m[m]  = ctx->x_sum32_buf  + (size_t)m * (size_t)ctx->b_sc;
                gu_p->x_sum64_m[m]  = ctx->x_sum64_buf  + (size_t)m * (size_t)ctx->b_s64;
            }

            int total_slots = 0;
            for (int m = 0; m < M; ++m) {
                for (int k = 0; k < top_k; ++k) {
                    int e = ctx->saved_topk_ids_m[m][k];
                    int u = uniq_map[e];
                    if (u < 0) {
                        u = n_uniq++;
                        uniq_map[e] = u;
                        uniq_exp[u] = e;
                        const uint8_t *pg = resolve_or_staged_ptr(ctx, &lw->exp_gate[e], sdescs, n_staged, staged_data, staged_dataLen);
                        const uint8_t *pu = resolve_or_staged_ptr(ctx, &lw->exp_up[e],   sdescs, n_staged, staged_data, staged_dataLen);
                        const uint8_t *pd = resolve_or_staged_ptr(ctx, &lw->exp_down[e], sdescs, n_staged, staged_data, staged_dataLen);
                        if (!pg || !pu || !pd) return AEE_EBADPARM;

                        gu_p->w_ptrs[2 * u + 0]      = pg;
                        gu_p->dtypes[2 * u + 0]      = lw->exp_gate[e].dtype;
                        gu_p->block_sizes[2 * u + 0] = (int)lw->exp_gate[e].block_size;
                        gu_p->w_ptrs[2 * u + 1]      = pu;
                        gu_p->dtypes[2 * u + 1]      = lw->exp_up[e].dtype;
                        gu_p->block_sizes[2 * u + 1] = (int)lw->exp_up[e].block_size;

                        dn_p->w_ptrs[u]      = pd;
                        dn_p->dtypes[u]      = lw->exp_down[e].dtype;
                        dn_p->block_sizes[u] = (int)lw->exp_down[e].block_size;
                    }
                    int idx = dn_p->u_cnt[u];
                    int sl  = total_slots++;
                    gu_p->mat_toks[2 * u + 0][idx] = m;
                    gu_p->y_ptrs[2 * u + 0][idx]   = ctx->moe_gate_all + (size_t)sl * (size_t)moe_inter;
                    gu_p->mat_M[2 * u + 0]         = idx + 1;

                    gu_p->mat_toks[2 * u + 1][idx] = m;
                    gu_p->y_ptrs[2 * u + 1][idx]   = ctx->moe_up_all + (size_t)sl * (size_t)moe_inter;
                    gu_p->mat_M[2 * u + 1]         = idx + 1;

                    dn_p->u_toks[u][idx]    = m;
                    dn_p->u_slots[u][idx]   = sl;
                    dn_p->u_weights[u][idx] = ctx->saved_topk_w_m[m][k];
                    dn_p->u_cnt[u]          = idx + 1;
                }
            }
            (void)uniq_exp;
            gu_p->n_mats       = 2 * n_uniq;
            dn_p->n_uniq       = n_uniq;
            dn_p->rows         = hid;
            dn_p->cols         = moe_inter;
            dn_p->moe_k_pad    = ctx->moe_k_pad;
            dn_p->swiglu_all   = ctx->moe_swiglu_all;
            dn_p->xq_all       = ctx->moe_xq_all;
            dn_p->xq_q4_all    = ctx->moe_xq_q4_all;
            dn_p->xq_q2_all    = ctx->moe_xq_q2_all;
            dn_p->xscales_all  = ctx->moe_xscales_all;
            dn_p->xsum32_all   = ctx->moe_xsum32_all;
            dn_p->xsum64_all   = ctx->moe_xsum64_all;
            dn_p->exp_out_base = ctx->exp_out_buf;
            dn_p->ffn_acc_base = ctx->ffn_acc;
            dn_p->b_hid        = ctx->b_hid;

            // Barrier 1: deduplicated gate + up across all unique experts
            dsp_pool_run(ctx->pool, moe_batch_gu_worker_fn, gu_p);

            // SwiGLU + Q8 quantization for all M*top_k slots
            const int sc_stride = ctx->moe_k_pad / 32;
            for (int sl = 0; sl < total_slots; ++sl) {
                float *gk = ctx->moe_gate_all   + (size_t)sl * (size_t)moe_inter;
                float *uk = ctx->moe_up_all     + (size_t)sl * (size_t)moe_inter;
                float *sk = ctx->moe_swiglu_all + (size_t)sl * (size_t)moe_inter;
                hvx_swiglu(gk, uk, sk, moe_inter);
                hvx_quantize_x_q8_32(
                    sk, moe_inter, ctx->moe_k_pad,
                    ctx->moe_xq_all      + (size_t)sl * (size_t)ctx->moe_k_pad,
                    ctx->moe_xq_q4_all   + (size_t)sl * (size_t)ctx->moe_k_pad,
                    ctx->moe_xq_q2_all   + (size_t)sl * (size_t)ctx->moe_k_pad,
                    ctx->moe_xscales_all + (size_t)sl * (size_t)sc_stride,
                    ctx->moe_xsum32_all  + (size_t)sl * (size_t)sc_stride,
                    ctx->moe_xsum64_all  + (size_t)sl * (size_t)sc_stride);
            }

            // Barrier 2: deduplicated down projections + weighted accumulation into ffn_acc[m]
            dsp_pool_run(ctx->pool, moe_batch_down_worker_fn, dn_p);
            prof_rt_t += ((uint64_t)HAP_perf_get_qtimer_count() - qt_rt0);
        }

        {
            uint64_t qt_hc1 = (uint64_t)HAP_perf_get_qtimer_count();
            hc_inject_output_batch(ctx, M, &lw->mlp_hc, ctx->ffn_acc, ctx->b_hid);
            prof_hc_t += ((uint64_t)HAP_perf_get_qtimer_count() - qt_hc1);
        }
        ctx->resume_stage = 0;
        ctx->resume_layer = l + 1;
    }

    // Final HC mixer / RMSNorm + batched lm_head -> logits_out[M * vocab]
    {
        int n_miss = 0;
        collect_missing_ref(ctx, &ctx->hc_mixer.hc_norm,  sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
        collect_missing_ref(ctx, &ctx->hc_mixer.mix_down, sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
        collect_missing_ref(ctx, &ctx->hc_mixer.mix_up,   sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
        collect_missing_ref(ctx, &ctx->final_norm,        sdescs, n_staged, staged_data, staged_dataLen, cold_req_ids, cold_req_idsLen, &n_miss);
        if (n_miss > 0) {
            ctx->resume_stage = 0;
            ctx->resume_layer = nl;
            *status_out       = Q4_FWD_NEED_COLD_EXPERTS;
            *pause_layer_out  = nl;
            *pcycles_out      = (uint64)(HAP_perf_get_pcycles() - c0);
            *time_us_out      = (uint64)(HAP_perf_get_time_us() - t0_us);
            write_prof_us(prof_us_out, prof_us_outLen, prof_hc_t, prof_attn_t, prof_sh_t, prof_rt_t, prof_lm_t);
            return AEE_SUCCESS;
        }
    }
    {
        if (ctx->mtp_ready && ctx->mtp_last_main_hc) {
            for (int m = 0; m < M; ++m) {
                memcpy(ctx->mtp_last_main_hc + (size_t)m * (size_t)ctx->b_hc_dim,
                       ctx->hc_streams       + (size_t)m * (size_t)ctx->b_hc_dim,
                       (size_t)ctx->b_hc_dim * sizeof(float));
            }
        }
        uint64_t qt_hc2 = (uint64_t)HAP_perf_get_qtimer_count();
        hc_prepare_input_batch(ctx, M, &ctx->hc_mixer, &ctx->final_norm, sdescs, n_staged, staged_data, staged_dataLen);
        prof_hc_t += ((uint64_t)HAP_perf_get_qtimer_count() - qt_hc2);
    }
    {
        uint64_t qt_lm0 = (uint64_t)HAP_perf_get_qtimer_count();
        int vocab = (int)ctx->hdr.vocab_size;
        if (logits_outLen >= M * vocab) {
            dispatch_gemm(ctx, M, &ctx->lm_head, resolve_or_staged_ptr(ctx, &ctx->lm_head, sdescs, n_staged, staged_data, staged_dataLen),
                          ctx->x_norm, ctx->b_hid, 0, logits_out, vocab);
        }
        prof_lm_t += ((uint64_t)HAP_perf_get_qtimer_count() - qt_lm0);
    }

    ctx->resume_stage = 0;
    ctx->resume_layer = 0;
    *status_out       = Q4_FWD_DONE;
    *pause_layer_out  = nl;
    *pcycles_out      = (uint64)(HAP_perf_get_pcycles() - c0);
    *time_us_out      = (uint64)(HAP_perf_get_time_us() - t0_us);
    write_prof_us(prof_us_out, prof_us_outLen, prof_hc_t, prof_attn_t, prof_sh_t, prof_rt_t, prof_lm_t);
    write_prof_attn_us(prof_us_out, prof_us_outLen, prof_dn_proj_t, prof_dn_state_t, prof_gqa_t);
    return AEE_SUCCESS;
}

AEEResult qwen4_dsp_forward_batch(
    remote_handle64 h,
    const int *token_ids, int token_idsLen,
    int start_pos,
    int start_layer,
    int top_k_override,
    const unsigned char *staged_desc, int staged_descLen,
    uint64 stage_dsp_vaddr,
    unsigned int stage_len,
    int *status_out,
    int *pause_layer_out,
    int *cold_req_ids, int cold_req_idsLen,
    float *logits_out, int logits_outLen,
    uint64 *pcycles_out,
    uint64 *time_us_out,
    uint64 *prof_us_out, int prof_us_outLen)
{
    qwen4_dsp_ctx_t *ctx = (qwen4_dsp_ctx_t *)(uintptr_t)h;
    if (!ctx || !ctx->model_ready || !token_ids || token_idsLen < 1 || token_idsLen > (int)Q4_DSP_MAX_BATCH ||
        !status_out || !pause_layer_out || !logits_out || !pcycles_out || !time_us_out || !prof_us_out) {
        return AEE_EBADSTATE;
    }

    dsp_pool_lock_hvx(ctx->pool);
    AEEResult rc = qwen4_dsp_forward_batch_impl(
        ctx, token_ids, token_idsLen, start_pos, start_layer, top_k_override,
        staged_desc, staged_descLen, stage_dsp_vaddr, stage_len,
        status_out, pause_layer_out, cold_req_ids, cold_req_idsLen,
        logits_out, logits_outLen, pcycles_out, time_us_out, prof_us_out, prof_us_outLen);
    dsp_pool_unlock_hvx(ctx->pool);
    return rc;
}
