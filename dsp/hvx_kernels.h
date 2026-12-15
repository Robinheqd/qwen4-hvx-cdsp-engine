//=============================================================================
// hvx_kernels.h - Shared internal declarations for Hexagon v79 cDSP engine
//=============================================================================

#ifndef QWEN4_DSP_HVX_KERNELS_H
#define QWEN4_DSP_HVX_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_DSP_HVX_ALIGN       128U
#define Q4_DSP_MAX_SLABS       16U
#define Q4_DSP_MAX_THREADS     6U
#define Q4_DSP_MAX_LAYERS      64U
#define Q4_DSP_MAX_TOP_K       16U
#define Q4_DSP_MAX_STAGED      32U
#define Q4_DSP_MAX_BATCH       4U
#define Q4_DSP_CONV_K          4U
#define Q4_DSP_GLOBAL_ID       0xFFFFFFFFU

// Forward token status codes
#define Q4_FWD_DONE              0
#define Q4_FWD_NEED_COLD_EXPERTS 1
#define Q4_FWD_NEED_ENGRAM       2
#define Q4_FWD_NEED_SLABS        3

typedef enum {
    Q4_DTYPE_FP16   = 0,
    Q4_DTYPE_FP32   = 1,
    Q4_DTYPE_Q6_K   = 2,
    Q4_DTYPE_Q4_0   = 3,
    Q4_DTYPE_Q2_MIX = 4,
    Q4_DTYPE_INT8   = 5
} q4_dtype_t;

typedef enum {
    Q4_TIER_PINNED_RPCMEM        = 0,
    Q4_TIER_UFS_MMAP_COLD_EXPERT = 1,
    Q4_TIER_UFS_MMAP_ENGRAM      = 2
} q4_tier_t;

// Exact binary match with host/model_loader.h
typedef struct {
    char     magic[8];
    uint32_t version;
    uint32_t header_size;
    uint32_t header_crc32;
    uint32_t dir_crc32;

    uint32_t n_layers;
    uint32_t n_deltanet_layers;
    uint32_t n_gqa_layers;
    uint32_t hidden_size;
    uint32_t moe_intermediate_size;
    uint32_t shared_intermediate_size;
    uint32_t n_routed_experts;
    uint32_t n_active_experts;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t vocab_size;
    uint32_t engram_layer_idx;
    uint32_t engram_rows;
    uint32_t engram_dim;
    uint32_t max_ctx_len;

    uint64_t layer_type_mask;

    uint32_t n_tensors;
    uint32_t flags;

    uint64_t dir_offset;
    uint64_t pinned_region_offset;
    uint64_t pinned_region_bytes;
    uint64_t mmap_region_offset;
    uint64_t mmap_region_bytes;
    uint64_t file_total_bytes;

    uint32_t n_hc_streams;
    uint32_t hc_lowrank;
    uint32_t linear_k_heads;
    uint32_t linear_v_heads;
    uint32_t linear_k_dim;
    uint32_t linear_v_dim;
    uint32_t rot_dim;
    float    rope_theta;
    uint32_t ple_n_shards;

    uint8_t  reserved[68];
} q4_hdr_t;

typedef struct {
    char     name[64];
    uint32_t dtype;
    uint32_t tier;
    uint32_t layer_id;
    uint32_t expert_id;
    uint16_t ndims;
    uint16_t block_size;
    uint32_t shape[4];
    uint32_t data_crc32;
    uint64_t file_offset;
    uint64_t region_offset;
    uint64_t nbytes;
} q4_tensor_entry_t;

// Descriptor for cold UFS expert / Layer-2 Engram row staged by host into staged_data
typedef struct {
    uint32_t tensor_idx;    // Index into directory (or Q4_DSP_GLOBAL_ID if unused)
    uint32_t stage_offset;  // 128B-aligned offset within staged_data
    uint32_t nbytes;        // Byte length in staged_data
    uint32_t kind;          // 0 = full cold expert tensor, 1 = single engram row (already FP32 or Q4_0 row)
} q4_staged_entry_t;

_Static_assert(sizeof(q4_hdr_t) == 256, "q4_hdr_t must be 256 bytes");
_Static_assert(sizeof(q4_tensor_entry_t) == 128, "q4_tensor_entry_t must be 128 bytes");
_Static_assert(sizeof(q4_staged_entry_t) == 16, "q4_staged_entry_t must be 16 bytes");

// Resolved runtime tensor reference on cDSP
typedef struct {
    const uint8_t *ptr;
    uint32_t       dtype;
    uint32_t       tier;
    uint32_t       rows;
    uint32_t       cols;
    uint32_t       block_size;
    uint32_t       entry_idx;
    int32_t        slab_idx;
    uint64_t       slab_rel_off;
} q4_tensor_ref_t;

// Worker pool job callback
typedef void (*dsp_job_fn_t)(void *ctx, int tid, int n_threads);

struct dsp_worker_pool;
typedef struct dsp_worker_pool dsp_worker_pool_t;

int  dsp_pool_init(dsp_worker_pool_t **out_pool, int total_threads);
void dsp_pool_run(dsp_worker_pool_t *pool, dsp_job_fn_t fn, void *ctx);
void dsp_pool_destroy(dsp_worker_pool_t *pool);

//-----------------------------------------------------------------------------
// dsp/hvx_gemv.c - FP16 helpers, Q8 activation quantizer & HVX GEMV kernels
//-----------------------------------------------------------------------------
float    hvx_fp16_to_f32(uint16_t h);
uint16_t hvx_f32_to_fp16(float f);

// Dynamically quantizes x[0..K-1] into 128B-aligned int8 groups of 32 (linear + Q4/Q2 deinterleaved)
void hvx_quantize_x_q8_32(
    const float *x,
    int          K,
    int          K_pad,
    int8_t      *xq_out,
    int8_t      *xq_q4_out,
    int8_t      *xq_q2_out,
    float       *x_scales_out,
    float       *x_sum32_out,
    float       *x_sum64_out
);

// Row-range GEMV kernels (called per worker thread tid in [row_start, row_end))
void hvx_gemv_q4_0_range(
    const uint8_t *w_blob,
    int            rows,
    int            cols,
    const int8_t  *xq,
    const float   *x_scales,
    float         *y_out,
    int            row_start,
    int            row_end
);

void hvx_gemv_q2_mix_range(
    const uint8_t *w_blob,
    int            rows,
    int            cols,
    int            block_size,
    const int8_t  *xq,
    const float   *x_scales,
    const float   *x_sum_grp,
    float         *y_out,
    int            row_start,
    int            row_end
);

void hvx_gemv_q6_k_range(
    const uint8_t *w_blob,
    int            rows,
    int            cols,
    const int8_t  *xq,
    const int8_t  *xq_q4,
    const int8_t  *xq_q2,
    const float   *x_scales,
    float         *y_out,
    int            row_start,
    int            row_end
);

void hvx_gemv_fp16_range(
    const uint8_t *w_blob,
    int            rows,
    int            cols,
    const float   *x_f32,
    float         *y_out,
    int            row_start,
    int            row_end
);

// Variable-M (M=1..4) Batched HVX GEMM kernels (reads each weight row from DDR ONCE!)
void hvx_gemm_q4_0_range(
    const uint8_t *w_blob,
    int            rows,
    int            cols,
    int            M,
    const int8_t * const *xq_q4_m,
    const float  * const *x_scales_m,
    float        * const *y_out_m,
    int            row_start,
    int            row_end
);

void hvx_gemm_q2_mix_range(
    const uint8_t *w_blob,
    int            rows,
    int            cols,
    int            block_size,
    int            M,
    const int8_t * const *xq_q2_m,
    const float  * const *x_scales_m,
    const float  * const *x_sum_grp_m,
    float        * const *y_out_m,
    int            row_start,
    int            row_end
);

void hvx_gemm_q6_k_range(
    const uint8_t *w_blob,
    int            rows,
    int            cols,
    int            M,
    const int8_t * const *xq_m,
    const int8_t * const *xq_q4_m,
    const int8_t * const *xq_q2_m,
    const float  * const *x_scales_m,
    float        * const *y_out_m,
    int            row_start,
    int            row_end
);

void hvx_gemm_fp16_range(
    const uint8_t *w_blob,
    int            rows,
    int            cols,
    int            M,
    const float  * const *x_f32_m,
    float        * const *y_out_m,
    int            row_start,
    int            row_end
);

// Scalar fallback telemetry counters (0=Q4_0, 1=Q2_MIX, 2=Q6_K, 3=FP16)
void     hvx_gemv_reset_fallbacks(void);
uint32_t hvx_gemv_get_fallbacks_total(void);

// Single-row dequantization helpers (for embed_tokens Q6_K & Layer-2 Engram Q4_0)
void hvx_dequant_row_q6_k(
    const uint8_t *w_blob,
    int            rows,
    int            cols,
    int            row_idx,
    float         *out_f32
);

void hvx_dequant_row_q4_0(
    const uint8_t *w_blob,
    int            rows,
    int            cols,
    int            row_idx,
    float         *out_f32
);

//-----------------------------------------------------------------------------
// dsp/hvx_deltanet.c - Norms, RoPE, SwiGLU, Router, DeltaNet & 4-bit GQA
//-----------------------------------------------------------------------------
void hvx_rmsnorm(
    const float    *x,
    const uint16_t *w_fp16,
    float          *out,
    int             dim,
    float           eps
);

void hvx_rmsnorm_plus1(
    const float    *x,
    const uint16_t *w_fp16,
    float          *out,
    int             dim,
    float           eps
);

void hvx_rope_apply(
    float *vec,
    int    n_heads,
    int    head_dim,
    int    rot_dim,
    int    pos,
    float  theta
);

void hvx_swiglu(
    const float *gate,
    const float *up,
    float       *out,
    int          dim
);

void hvx_moe_topk_router(
    const float *router_logits,
    int          n_experts,
    int          top_k,
    int         *out_ids,
    float       *out_weights
);

// Per-head Gated DeltaNet recurrent delta-rule update (head-parallelizable)
void hvx_deltanet_heads_range(
    const float    *qkvz,          // [2 * hidden] = [q, k, v, z] each head_dim_dn
    const float    *ba,            // [2 * n_heads] = [beta_raw, alpha_raw]
    const uint16_t *conv_w_fp16,   // [hidden, 4] depthwise conv weights
    const uint16_t *a_log_fp16,    // [n_heads]
    const uint16_t *dt_bias_fp16,  // [n_heads]
    float          *conv_state,    // [hidden, 4] persistent ring buffer
    float          *rec_state,     // [n_heads, dk, dv] persistent state in VTCM
    float          *out_buf,       // [hidden] output before out_proj
    int             n_heads,
    int             head_dim,
    int             h_start,
    int             h_end
);

// Asymmetric Qwen4 split-projection DeltaNet update (e.g. k_heads=16, v_heads=32, k_dim=v_dim=128)
void hvx_deltanet_asym_heads_range(
    const float    *qkv_conv,      // [k_heads*dk*2 + v_heads*dv] after conv1d+SiLU
    const float    *z_buf,         // [v_heads*dv]
    const float    *a_buf,         // [v_heads]
    const float    *b_buf,         // [v_heads]
    const uint16_t *a_log_fp16,    // [v_heads]
    const uint16_t *dt_bias_fp16,  // [v_heads]
    const uint16_t *out_norm_fp16, // optional [dv] per-head RMSNorm
    float          *rec_state,     // [v_heads, dk, dv]
    float          *out_buf,       // [v_heads * dv]
    int             k_heads,
    int             v_heads,
    int             dk,
    int             dv,
    int             vh_start,
    int             vh_end
);

void hvx_deltanet_asym_state_replay_range(
    const float *qkv_conv,
    const float *alpha_buf,
    const float *beta_buf,
    float       *rec_state,
    int          k_heads,
    int          v_heads,
    int          dk,
    int          dv,
    int          vh_start,
    int          vh_end
);

// 4-bit Q4_0 KV cache append + online-softmax GQA attention (head-parallelizable)
void hvx_gqa_kv_append_q4(
    const float *k_vec,
    const float *v_vec,
    uint8_t     *kv_layer_base,    // [max_ctx, 2, n_kv_heads, kv_head_bytes]
    int          pos,
    int          n_kv_heads,
    int          head_dim
);

void hvx_gqa_attention_q4_range(
    const float   *q_vec,
    const uint8_t *kv_layer_base,
    float         *out_vec,
    int            pos,
    int            n_heads,
    int            n_kv_heads,
    int            head_dim,
    int            h_start,
    int            h_end
);

#ifdef __cplusplus
}
#endif

#endif // QWEN4_DSP_HVX_KERNELS_H
