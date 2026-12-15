//=============================================================================
// model_loader.c - .q4bin binary reader, rpcmem slab loader & UFS mmap manager
//=============================================================================

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "fastrpc_bridge.h"
#include "model_loader.h"

//-----------------------------------------------------------------------------
// IEEE 802.3 CRC32 (matches Python zlib.crc32)
//-----------------------------------------------------------------------------
static uint32_t g_crc32_table[256];
static int      g_crc32_ready = 0;

static void crc32_init_table(void) {
    if (g_crc32_ready) return;
    for (uint32_t i = 0; i < 256U; ++i) {
        uint32_t c = i;
        for (int b = 0; b < 8; ++b) {
            c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
        }
        g_crc32_table[i] = c;
    }
    g_crc32_ready = 1;
}

#if defined(__aarch64__)
__attribute__((target("crc")))
static uint32_t crc32_compute_hw(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t c = 0xFFFFFFFFU;
    while (len >= 8U && (((uintptr_t)p & 7U) != 0U)) {
        uint8_t b = *p++;
        __asm__ volatile("crc32b %w0, %w0, %w1" : "+r"(c) : "r"(b));
        len--;
    }
    const uint64_t *p64 = (const uint64_t *)p;
    while (len >= 8U) {
        uint64_t v = *p64++;
        __asm__ volatile("crc32x %w0, %w0, %x1" : "+r"(c) : "r"(v));
        len -= 8U;
    }
    p = (const uint8_t *)p64;
    while (len > 0U) {
        uint8_t b = *p++;
        __asm__ volatile("crc32b %w0, %w0, %w1" : "+r"(c) : "r"(b));
        len--;
    }
    return c ^ 0xFFFFFFFFU;
}
#endif

static uint32_t crc32_compute(const void *data, size_t len) {
#if defined(__aarch64__)
    return crc32_compute_hw(data, len);
#else
    crc32_init_table();
    const uint8_t *p = (const uint8_t *)data;
    uint32_t c = 0xFFFFFFFFU;
    for (size_t i = 0; i < len; ++i) {
        c = g_crc32_table[(c ^ p[i]) & 0xFFU] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFU;
#endif
}

static int pread_exact(int fd, void *buf, size_t len, uint64_t offset) {
    uint8_t *dst = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = pread(fd, dst + done, len - done, (off_t)(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) {
            return -2; // unexpected EOF
        }
        done += (size_t)n;
    }
    return 0;
}

static uint32_t fnv1a_32(const char *s) {
    uint32_t h = 2166136261U;
    for (; *s; ++s) {
        h ^= (uint8_t)*s;
        h *= 16777619U;
    }
    return h;
}

static int read_proc_mem_kb(uint64_t *out_rss_kb, uint64_t *out_vmsize_kb) {
    *out_rss_kb = 0;
    *out_vmsize_kb = 0;
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            *out_rss_kb = strtoull(line + 6, NULL, 10);
        } else if (strncmp(line, "VmSize:", 7) == 0) {
            *out_vmsize_kb = strtoull(line + 7, NULL, 10);
        }
    }
    fclose(f);
    return 0;
}

const char *q4bin_dtype_name(uint32_t dtype) {
    switch (dtype) {
        case Q4_DTYPE_FP16:   return "FP16";
        case Q4_DTYPE_FP32:   return "FP32";
        case Q4_DTYPE_Q6_K:   return "Q6_K";
        case Q4_DTYPE_Q4_0:   return "Q4_0";
        case Q4_DTYPE_Q2_MIX: return "Q2_MIX";
        case Q4_DTYPE_INT8:   return "INT8";
        default:              return "UNKNOWN";
    }
}

const char *q4bin_tier_name(uint32_t tier) {
    switch (tier) {
        case Q4_TIER_PINNED_RPCMEM:        return "PINNED_RPCMEM";
        case Q4_TIER_UFS_MMAP_COLD_EXPERT: return "UFS_MMAP_COLD";
        case Q4_TIER_UFS_MMAP_ENGRAM:      return "UFS_MMAP_ENGRAM";
        default:                           return "UNKNOWN";
    }
}

//-----------------------------------------------------------------------------
// Build open-addressed FNV-1a lookup table over tensor names
//-----------------------------------------------------------------------------
static int build_hash_table(q4bin_model_t *m) {
    uint32_t cap = 16U;
    while (cap < m->hdr.n_tensors * 2U) {
        cap <<= 1;
    }
    m->hash_table = (uint32_t *)calloc(cap, sizeof(uint32_t));
    if (!m->hash_table) return -1;
    m->hash_cap = cap;

    uint32_t mask = cap - 1U;
    for (uint32_t i = 0; i < m->hdr.n_tensors; ++i) {
        uint32_t slot = fnv1a_32(m->entries[i].name) & mask;
        while (m->hash_table[slot] != 0U) {
            slot = (slot + 1U) & mask;
        }
        m->hash_table[slot] = i + 1U;
    }
    return 0;
}

//-----------------------------------------------------------------------------
// Allocate <= 512 MB 128B-aligned rpcmem slabs for all pinned tensors
//-----------------------------------------------------------------------------
static int load_pinned_rpcmem_tensors(q4bin_model_t *m) {
    if (m->hdr.pinned_region_bytes == 0) {
        return 0;
    }

    // Pass 1: Partition pinned tensors into contiguous <= 512 MB slabs without splitting any tensor
    uint32_t max_slabs = (uint32_t)((m->hdr.pinned_region_bytes / Q4BIN_MAX_SLAB_BYTES) + 4U);
    if (max_slabs < 4U) max_slabs = 4U;

    q4bin_slab_t *slabs = (q4bin_slab_t *)calloc(max_slabs, sizeof(q4bin_slab_t));
    if (!slabs) return -1;

    uint32_t n_slabs = 0;
    uint64_t cur_start = 0;
    uint64_t cur_bytes = 0;
    int      has_open  = 0;

    for (uint32_t i = 0; i < m->hdr.n_tensors; ++i) {
        const q4bin_tensor_entry_t *e = &m->entries[i];
        if (e->tier != Q4_TIER_PINNED_RPCMEM) continue;

        if (!has_open) {
            cur_start = e->region_offset;
            cur_bytes = e->nbytes;
            has_open = 1;
        } else if ((e->region_offset + e->nbytes) - cur_start <= Q4BIN_MAX_SLAB_BYTES) {
            cur_bytes = (e->region_offset + e->nbytes) - cur_start;
        } else {
            if (n_slabs >= max_slabs) {
                max_slabs *= 2U;
                q4bin_slab_t *tmp = (q4bin_slab_t *)realloc(slabs, max_slabs * sizeof(q4bin_slab_t));
                if (!tmp) { free(slabs); return -1; }
                slabs = tmp;
            }
            slabs[n_slabs].region_start = cur_start;
            slabs[n_slabs].region_end   = cur_start + cur_bytes;
            slabs[n_slabs].bytes        = (size_t)cur_bytes;
            slabs[n_slabs].fd           = -1;
            n_slabs++;

            cur_start = e->region_offset;
            cur_bytes = e->nbytes;
        }
    }
    if (has_open) {
        if (n_slabs >= max_slabs) {
            max_slabs += 1U;
            q4bin_slab_t *tmp = (q4bin_slab_t *)realloc(slabs, max_slabs * sizeof(q4bin_slab_t));
            if (!tmp) { free(slabs); return -1; }
            slabs = tmp;
        }
        slabs[n_slabs].region_start = cur_start;
        slabs[n_slabs].region_end   = cur_start + cur_bytes;
        slabs[n_slabs].bytes        = (size_t)cur_bytes;
        slabs[n_slabs].fd           = -1;
        n_slabs++;
    }

    m->slabs   = slabs;
    m->n_slabs = n_slabs;

    // Pass 2: Allocate <= Q4BIN_STATIC_DMABUF_BUDGET_BYTES (~2.0 GB) via 128B-aligned rpcmem;
    //         defer remaining slabs to the reusable 2-slot rpcmem staging pool so total dmabuf_rss <= 3.2 GB.
    uint64_t pinned_ram_used = 0;
    for (uint32_t s = 0; s < n_slabs; ++s) {
        uint64_t file_off = m->hdr.pinned_region_offset + slabs[s].region_start;
        slabs[s].file_offset = file_off;

        if (pinned_ram_used + (uint64_t)slabs[s].bytes <= Q4BIN_STATIC_DMABUF_BUDGET_BYTES) {
            int slab_fd = -1;
            void *slab_ptr = fastrpc_alloc_aligned128(slabs[s].bytes, &slab_fd);
            if (!slab_ptr) {
                fprintf(stderr, "[loader] ERROR: rpcmem slab %u allocation (%zu B) failed\n",
                        s, slabs[s].bytes);
                return -2;
            }
            slabs[s].ptr = slab_ptr;
            slabs[s].fd  = slab_fd;
            slabs[s].is_pinned_in_ram = 1;
            pinned_ram_used += (uint64_t)slabs[s].bytes;

            if (pread_exact(m->fd, slab_ptr, slabs[s].bytes, file_off) != 0) {
                fprintf(stderr, "[loader] ERROR: pread slab %u (off=%" PRIu64 ", len=%zu) failed: %s\n",
                        s, file_off, slabs[s].bytes, strerror(errno));
                return -3;
            }
            posix_fadvise(m->fd, (off_t)file_off, (off_t)slabs[s].bytes, POSIX_FADV_DONTNEED);
            printf("[loader] Pinned rpcmem slab %u: %p (fd=%d, %.2f MB, mod128=%u)\n",
                   s, slab_ptr, slab_fd, (double)slabs[s].bytes / (1024.0 * 1024.0),
                   (unsigned)((uintptr_t)slab_ptr & 127U));
        } else {
            slabs[s].ptr = NULL;
            slabs[s].fd  = -1;
            slabs[s].is_pinned_in_ram = 0;
            printf("[loader] Deferred slab %u to UFS staging pool (off=0x%" PRIx64 ", %.2f MB)\n",
                   s, file_off, (double)slabs[s].bytes / (1024.0 * 1024.0));
        }
    }

    // Pass 3: Bind per-tensor pointers & verify 128B alignment
    uint32_t cur_slab = 0;
    for (uint32_t i = 0; i < m->hdr.n_tensors; ++i) {
        const q4bin_tensor_entry_t *e = &m->entries[i];
        if (e->tier != Q4_TIER_PINNED_RPCMEM) continue;

        while (cur_slab < n_slabs && e->region_offset >= slabs[cur_slab].region_end) {
            cur_slab++;
        }
        if (cur_slab >= n_slabs || e->region_offset < slabs[cur_slab].region_start) {
            fprintf(stderr, "[loader] ERROR: pinned tensor %s not covered by any slab\n", e->name);
            return -4;
        }

        if (slabs[cur_slab].is_pinned_in_ram) {
            uint64_t rel = e->region_offset - slabs[cur_slab].region_start;
            uint8_t *ptr = (uint8_t *)slabs[cur_slab].ptr + rel;
            if (((uintptr_t)ptr & 127U) != 0U) {
                fprintf(stderr, "[loader] ERROR: pinned tensor %s ptr %p not 128B aligned\n", e->name, (void *)ptr);
                return -5;
            }
            m->tensor_ptrs[i] = ptr;
            m->tensor_fds[i]  = slabs[cur_slab].fd;
        } else {
            if ((e->file_offset & 127ULL) != 0ULL) {
                fprintf(stderr, "[loader] ERROR: deferred tensor %s file_offset not 128B aligned\n", e->name);
                return -5;
            }
            m->tensor_ptrs[i] = NULL;
            m->tensor_fds[i]  = -1;
        }
    }

    return 0;
}

//-----------------------------------------------------------------------------
// mmap UFS 4.0 region (Layer-2 Engram table + cold tail MoE experts)
//-----------------------------------------------------------------------------
static int map_ufs_region(q4bin_model_t *m) {
    if (m->hdr.mmap_region_bytes == 0) {
        return 0;
    }

    long page_sz = sysconf(_SC_PAGESIZE);
    if (page_sz <= 0) page_sz = 4096;
    if ((m->hdr.mmap_region_offset % (uint64_t)page_sz) != 0ULL) {
        fprintf(stderr, "[loader] ERROR: mmap_region_offset %" PRIu64 " not aligned to page size %ld\n",
                m->hdr.mmap_region_offset, page_sz);
        return -1;
    }

    void *base = mmap(NULL, (size_t)m->hdr.mmap_region_bytes, PROT_READ, MAP_PRIVATE,
                      m->fd, (off_t)m->hdr.mmap_region_offset);
    if (base == MAP_FAILED) {
        fprintf(stderr, "[loader] ERROR: mmap(len=%" PRIu64 ", off=%" PRIu64 ") failed: %s\n",
                m->hdr.mmap_region_bytes, m->hdr.mmap_region_offset, strerror(errno));
        return -2;
    }

    // Disable sequential kernel readahead so sparse Engram/cold-expert hits don't bloat VmRSS
    madvise(base, (size_t)m->hdr.mmap_region_bytes, MADV_RANDOM);

    m->mmap_base  = base;
    m->mmap_bytes = (size_t)m->hdr.mmap_region_bytes;
    printf("[loader] Mapped UFS mmap region: %p (%.2f MB, off=0x%" PRIx64 ", mod128=%u, MADV_RANDOM)\n",
           base, (double)m->mmap_bytes / (1024.0 * 1024.0),
           m->hdr.mmap_region_offset, (unsigned)((uintptr_t)base & 127U));

    for (uint32_t i = 0; i < m->hdr.n_tensors; ++i) {
        const q4bin_tensor_entry_t *e = &m->entries[i];
        if (e->tier == Q4_TIER_PINNED_RPCMEM) continue;

        uint8_t *ptr = (uint8_t *)base + e->region_offset;
        if (((uintptr_t)ptr & 127U) != 0U) {
            fprintf(stderr, "[loader] ERROR: mmap tensor %s ptr %p not 128B aligned\n", e->name, (void *)ptr);
            return -3;
        }
        m->tensor_ptrs[i] = ptr;
        m->tensor_fds[i]  = -1;
    }

    return 0;
}

int model_load(const char *path, int verify_crc, q4bin_model_t *out) {
    if (!path || !out) return -1;
    memset(out, 0, sizeof(*out));
    out->fd = -1;
    out->fd_direct = -1;

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[loader] ERROR: open(\"%s\") failed: %s\n", path, strerror(errno));
        return -2;
    }
    out->fd = fd;
#ifdef O_DIRECT
    out->fd_direct = open(path, O_RDONLY | O_DIRECT);
#endif

    struct stat st;
    if (fstat(fd, &st) != 0 || (uint64_t)st.st_size < Q4BIN_HEADER_SIZE) {
        fprintf(stderr, "[loader] ERROR: invalid file size for \"%s\"\n", path);
        model_free(out);
        return -3;
    }

    if (pread_exact(fd, &out->hdr, sizeof(out->hdr), 0) != 0) {
        fprintf(stderr, "[loader] ERROR: failed to read 256B header\n");
        model_free(out);
        return -4;
    }

    if (memcmp(out->hdr.magic, Q4BIN_MAGIC, 8) != 0 ||
        out->hdr.version != Q4BIN_VERSION ||
        out->hdr.header_size != Q4BIN_HEADER_SIZE) {
        fprintf(stderr, "[loader] ERROR: bad .q4bin magic/version/header_size\n");
        model_free(out);
        return -5;
    }

    if (out->hdr.file_total_bytes != (uint64_t)st.st_size) {
        fprintf(stderr, "[loader] ERROR: file size mismatch (hdr=%" PRIu64 " actual=%" PRIu64 ")\n",
                out->hdr.file_total_bytes, (uint64_t)st.st_size);
        model_free(out);
        return -6;
    }

    // Verify header CRC32 (with header_crc32 field zeroed)
    q4bin_header_t hdr_copy = out->hdr;
    hdr_copy.header_crc32 = 0;
    uint32_t calc_hdr_crc = crc32_compute(&hdr_copy, sizeof(hdr_copy));
    if (calc_hdr_crc != out->hdr.header_crc32) {
        fprintf(stderr, "[loader] ERROR: header CRC32 mismatch (got 0x%08x expected 0x%08x)\n",
                calc_hdr_crc, out->hdr.header_crc32);
        model_free(out);
        return -7;
    }
    printf("[loader] Header verified: magic=%s v%u | layers=%u (DeltaNet=%u, GQA=%u) | experts=%u (active=%u) | tensors=%u | hdr_crc=0x%08x\n",
           out->hdr.magic, out->hdr.version, out->hdr.n_layers,
           out->hdr.n_deltanet_layers, out->hdr.n_gqa_layers,
           out->hdr.n_routed_experts, out->hdr.n_active_experts,
           out->hdr.n_tensors, out->hdr.header_crc32);

    // Read & verify tensor directory
    size_t dir_bytes = (size_t)out->hdr.n_tensors * sizeof(q4bin_tensor_entry_t);
    out->entries     = (q4bin_tensor_entry_t *)calloc(out->hdr.n_tensors, sizeof(q4bin_tensor_entry_t));
    out->tensor_ptrs = (void **)calloc(out->hdr.n_tensors, sizeof(void *));
    out->tensor_fds  = (int *)malloc((size_t)out->hdr.n_tensors * sizeof(int));
    if (!out->entries || !out->tensor_ptrs || !out->tensor_fds) {
        model_free(out);
        return -8;
    }
    for (uint32_t i = 0; i < out->hdr.n_tensors; ++i) out->tensor_fds[i] = -1;

    if (pread_exact(fd, out->entries, dir_bytes, out->hdr.dir_offset) != 0) {
        fprintf(stderr, "[loader] ERROR: failed to read tensor directory\n");
        model_free(out);
        return -9;
    }

    uint32_t calc_dir_crc = crc32_compute(out->entries, dir_bytes);
    if (calc_dir_crc != out->hdr.dir_crc32) {
        fprintf(stderr, "[loader] ERROR: directory CRC32 mismatch (got 0x%08x expected 0x%08x)\n",
                calc_dir_crc, out->hdr.dir_crc32);
        model_free(out);
        return -10;
    }
    printf("[loader] Directory verified: %u entries (%.1f KB, dir_crc=0x%08x)\n",
           out->hdr.n_tensors, (double)dir_bytes / 1024.0, out->hdr.dir_crc32);

    if (build_hash_table(out) != 0) {
        model_free(out);
        return -11;
    }

    if (load_pinned_rpcmem_tensors(out) != 0) {
        model_free(out);
        return -12;
    }

    if (map_ufs_region(out) != 0) {
        model_free(out);
        return -13;
    }

    if (verify_crc) {
        if (model_verify_all(out, 1) != 0) {
            model_free(out);
            return -14;
        }
    }

    return 0;
}

const q4bin_tensor_entry_t *model_find_tensor(
    const q4bin_model_t *m, const char *name, void **out_ptr, int *out_fd)
{
    if (!m || !name || !m->hash_table) return NULL;
    uint32_t mask = m->hash_cap - 1U;
    uint32_t slot = fnv1a_32(name) & mask;
    while (m->hash_table[slot] != 0U) {
        uint32_t idx = m->hash_table[slot] - 1U;
        if (strcmp(m->entries[idx].name, name) == 0) {
            if (out_ptr) *out_ptr = m->tensor_ptrs[idx];
            if (out_fd)  *out_fd  = m->tensor_fds[idx];
            return &m->entries[idx];
        }
        slot = (slot + 1U) & mask;
    }
    return NULL;
}

void model_prefetch_tensor(const q4bin_model_t *m, uint32_t idx) {
    if (!m || idx >= m->hdr.n_tensors) return;
    const q4bin_tensor_entry_t *e = &m->entries[idx];
    if (e->tier == Q4_TIER_PINNED_RPCMEM || !m->tensor_ptrs[idx]) return;

    long page_sz = sysconf(_SC_PAGESIZE);
    if (page_sz <= 0) page_sz = 4096;
    uintptr_t addr  = (uintptr_t)m->tensor_ptrs[idx];
    uintptr_t pbase = addr & ~((uintptr_t)page_sz - 1U);
    size_t    plen  = (size_t)((addr - pbase) + e->nbytes);
    madvise((void *)pbase, plen, MADV_WILLNEED);
}

uint64_t model_read_mem_available_mb(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 4096ULL;
    char line[256];
    uint64_t avail_kb = 4096ULL * 1024ULL;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "MemAvailable:", 13) == 0) {
            unsigned long long v = 0;
            if (sscanf(line + 13, "%llu", &v) == 1) avail_kb = (uint64_t)v;
            break;
        }
    }
    fclose(f);
    return avail_kb / 1024ULL;
}

void model_release_cold_tensor(const q4bin_model_t *m, uint32_t idx) {
    if (!m || idx >= m->hdr.n_tensors) return;
    if (model_read_mem_available_mb() >= Q4BIN_MEM_AVAIL_EVICT_MB) return;
    const q4bin_tensor_entry_t *e = &m->entries[idx];
    if (e->tier == Q4_TIER_PINNED_RPCMEM || !m->tensor_ptrs[idx]) return;

    long page_sz = sysconf(_SC_PAGESIZE);
    if (page_sz <= 0) page_sz = 4096;
    uintptr_t addr  = (uintptr_t)m->tensor_ptrs[idx];
    uintptr_t pbase = addr & ~((uintptr_t)page_sz - 1U);
    size_t    plen  = (size_t)((addr - pbase) + e->nbytes);
    madvise((void *)pbase, plen, MADV_DONTNEED);
    posix_fadvise(m->fd, (off_t)e->file_offset, (off_t)e->nbytes, POSIX_FADV_DONTNEED);
}

int model_verify_all(const q4bin_model_t *m, int verify_crc) {
    if (!m) return -1;

    uint32_t pinned_cnt = 0, cold_cnt = 0, engram_cnt = 0;
    uint32_t align_fail = 0, crc_fail = 0, lookup_fail = 0;

    for (uint32_t i = 0; i < m->hdr.n_tensors; ++i) {
        const q4bin_tensor_entry_t *e = &m->entries[i];
        void *ptr = m->tensor_ptrs[i];

        if (e->tier == Q4_TIER_PINNED_RPCMEM) pinned_cnt++;
        else if (e->tier == Q4_TIER_UFS_MMAP_COLD_EXPERT) cold_cnt++;
        else if (e->tier == Q4_TIER_UFS_MMAP_ENGRAM) engram_cnt++;

        if (!ptr || ((uintptr_t)ptr & 127U) != 0U) {
            fprintf(stderr, "[verify] FAIL align: tensor %s ptr=%p\n", e->name, ptr);
            align_fail++;
            continue;
        }

        // Verify O(1) hash table lookup consistency
        void *found_ptr = NULL;
        int   found_fd  = -1;
        const q4bin_tensor_entry_t *fe = model_find_tensor(m, e->name, &found_ptr, &found_fd);
        if (!fe || found_ptr != ptr) {
            fprintf(stderr, "[verify] FAIL hash lookup: tensor %s\n", e->name);
            lookup_fail++;
        }

        if (verify_crc) {
            if (e->tier != Q4_TIER_PINNED_RPCMEM) {
                model_prefetch_tensor(m, i);
            }
            uint32_t crc = crc32_compute(ptr, (size_t)e->nbytes);
            if (crc != e->data_crc32) {
                fprintf(stderr, "[verify] FAIL CRC32: tensor %s got=0x%08x exp=0x%08x\n",
                        e->name, crc, e->data_crc32);
                crc_fail++;
            }
            if (e->tier != Q4_TIER_PINNED_RPCMEM) {
                model_release_cold_tensor(m, i);
                posix_fadvise(m->fd, (off_t)e->file_offset, (off_t)e->nbytes, POSIX_FADV_DONTNEED);
            }
        }
    }

    uint64_t rss_kb = 0, vmsize_kb = 0;
    read_proc_mem_kb(&rss_kb, &vmsize_kb);
    int rss_ok = (rss_kb < Q4BIN_MAX_RSS_KB);

    printf("-----------------------------------------------------------------\n");
    printf("[verify] Tensors by Tier       : pinned=%u | cold_expert=%u | engram=%u (total=%u)\n",
           pinned_cnt, cold_cnt, engram_cnt, m->hdr.n_tensors);
    printf("[verify] 128B HVX Alignment    : %u/%u -> %s\n",
           m->hdr.n_tensors - align_fail, m->hdr.n_tensors,
           (align_fail == 0) ? "PASS 128B" : "FAIL");
    printf("[verify] Hash Table Lookup     : %u/%u -> %s\n",
           m->hdr.n_tensors - lookup_fail, m->hdr.n_tensors,
           (lookup_fail == 0) ? "PASS" : "FAIL");
    if (verify_crc) {
        printf("[verify] Tensor Data CRC32     : %u/%u -> %s\n",
               m->hdr.n_tensors - crc_fail, m->hdr.n_tensors,
               (crc_fail == 0) ? "PASS ALL CRC32" : "FAIL");
    }
    printf("[verify] Memory Footprint      : VmRSS=%.2f MB (limit < 6800.00 MB) | VmSize=%.2f MB -> %s\n",
           (double)rss_kb / 1024.0, (double)vmsize_kb / 1024.0,
           rss_ok ? "PASS RAM BUDGET" : "FAIL RAM BUDGET");
    printf("=================================================================\n");

    return (align_fail == 0 && lookup_fail == 0 && crc_fail == 0 && rss_ok) ? 0 : -1;
}

void model_free(q4bin_model_t *m) {
    if (!m) return;
    if (m->mmap_base && m->mmap_bytes > 0) {
        munmap(m->mmap_base, m->mmap_bytes);
        m->mmap_base  = NULL;
        m->mmap_bytes = 0;
    }
    if (m->slabs) {
        for (uint32_t s = 0; s < m->n_slabs; ++s) {
            if (m->slabs[s].ptr) {
                fastrpc_free(m->slabs[s].ptr);
            }
        }
        free(m->slabs);
        m->slabs   = NULL;
        m->n_slabs = 0;
    }
    free(m->hash_table);  m->hash_table  = NULL;
    free(m->tensor_fds);  m->tensor_fds  = NULL;
    free(m->tensor_ptrs); m->tensor_ptrs = NULL;
    free(m->entries);     m->entries     = NULL;
    if (m->fd >= 0) {
        close(m->fd);
        m->fd = -1;
    }
    if (m->fd_direct >= 0) {
        close(m->fd_direct);
        m->fd_direct = -1;
    }
}
