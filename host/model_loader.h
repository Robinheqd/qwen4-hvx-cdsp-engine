//=============================================================================
// model_loader.h - .q4bin binary container & storage-tiered model loader
//=============================================================================

#ifndef QWEN4_MODEL_LOADER_H
#define QWEN4_MODEL_LOADER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4BIN_MAGIC           "Q4NPU01"
#define Q4BIN_VERSION         1U
#define Q4BIN_HEADER_SIZE     256U
#define Q4BIN_ENTRY_SIZE      128U
#define Q4BIN_HVX_ALIGN       128U
#define Q4BIN_PAGE_ALIGN      16384U
#define Q4BIN_GLOBAL_ID       0xFFFFFFFFU
#define Q4BIN_MAX_SLAB_BYTES  (512ULL * 1024ULL * 1024ULL)
#define Q4BIN_MAX_RSS_KB      (6800ULL * 1024ULL) // 6.8 GB ceiling per spec.md

// Header flags
#define Q4BIN_FLAG_SYNTHETIC  (1U << 0)
#define Q4BIN_FLAG_HAS_ENGRAM (1U << 1)
#define Q4BIN_FLAG_IMATRIX    (1U << 2)

typedef enum {
    Q4_DTYPE_FP16   = 0,
    Q4_DTYPE_FP32   = 1,
    Q4_DTYPE_Q6_K   = 2,
    Q4_DTYPE_Q4_0   = 3,
    Q4_DTYPE_Q2_MIX = 4,
    Q4_DTYPE_INT8   = 5
} q4bin_dtype_t;

typedef enum {
    Q4_TIER_PINNED_RPCMEM        = 0,
    Q4_TIER_UFS_MMAP_COLD_EXPERT = 1,
    Q4_TIER_UFS_MMAP_ENGRAM      = 2
} q4bin_tier_t;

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

    uint64_t layer_type_mask; // bit l: 0 = Gated DeltaNet, 1 = GQA Sparse Attention

    uint32_t n_tensors;
    uint32_t flags;

    uint64_t dir_offset;
    uint64_t pinned_region_offset;
    uint64_t pinned_region_bytes;
    uint64_t mmap_region_offset;
    uint64_t mmap_region_bytes;
    uint64_t file_total_bytes;

    // Extended Qwen4-35B-A3B fields (v1 backward-compatible in reserved area)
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
} q4bin_header_t;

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
} q4bin_tensor_entry_t;

_Static_assert(sizeof(q4bin_header_t) == 256, "q4bin_header_t must be 256 bytes");
_Static_assert(sizeof(q4bin_tensor_entry_t) == 128, "q4bin_tensor_entry_t must be 128 bytes");

typedef struct {
    void    *ptr;
    int      fd;
    size_t   bytes;
    uint64_t region_start;
    uint64_t region_end;
    uint64_t file_offset;
    uint8_t  is_pinned_in_ram;
} q4bin_slab_t;

#define Q4BIN_STATIC_DMABUF_BUDGET_BYTES (2600ULL * 1024ULL * 1024ULL)
#define Q4BIN_MEM_AVAIL_EVICT_MB         1600ULL

uint64_t model_read_mem_available_mb(void);

typedef struct {
    int                   fd;
    int                   fd_direct;
    q4bin_header_t        hdr;
    q4bin_tensor_entry_t *entries;
    void                **tensor_ptrs;
    int                  *tensor_fds;

    q4bin_slab_t         *slabs;
    uint32_t              n_slabs;

    void                 *mmap_base;
    size_t                mmap_bytes;

    // Open-addressed FNV-1a hash table (stores tensor index + 1; 0 = empty)
    uint32_t             *hash_table;
    uint32_t              hash_cap;
} q4bin_model_t;

int                           model_load(const char *path, int verify_crc, q4bin_model_t *out);
const q4bin_tensor_entry_t   *model_find_tensor(const q4bin_model_t *m, const char *name,
                                                void **out_ptr, int *out_fd);
void                          model_prefetch_tensor(const q4bin_model_t *m, uint32_t idx);
void                          model_release_cold_tensor(const q4bin_model_t *m, uint32_t idx);
int                           model_verify_all(const q4bin_model_t *m, int verify_crc);
void                          model_free(q4bin_model_t *m);
const char                   *q4bin_dtype_name(uint32_t dtype);
const char                   *q4bin_tier_name(uint32_t tier);

#ifdef __cplusplus
}
#endif

#endif // QWEN4_MODEL_LOADER_H
