//=============================================================================
// fastrpc_bridge.c - Dynamic libcdsprpc.so loader, unsigned PD setup & rpcmem
//=============================================================================

#include <dlfcn.h>
#include <linux/dma-buf.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>

#include "AEEStdDef.h"
#include "AEEStdErr.h"
#include "remote.h"
#include "rpcmem.h"
#include "qwen4_dsp.h"
#include "fastrpc_bridge.h"

// Function pointer typedefs matching Qualcomm remote.h and rpcmem.h
typedef int  (*fn_remote_handle_open)(const char *, remote_handle *);
typedef int  (*fn_remote_handle_invoke)(remote_handle, uint32_t, remote_arg *);
typedef int  (*fn_remote_handle_close)(remote_handle);
typedef int  (*fn_remote_handle64_open)(const char *, remote_handle64 *);
typedef int  (*fn_remote_handle64_invoke)(remote_handle64, uint32_t, remote_arg *);
typedef int  (*fn_remote_handle64_close)(remote_handle64);
typedef int  (*fn_remote_handle_control)(uint32_t, void *, uint32_t);
typedef int  (*fn_remote_handle64_control)(remote_handle64, uint32_t, void *, uint32_t);
typedef int  (*fn_remote_session_control)(uint32_t, void *, uint32_t);
typedef void (*fn_remote_register_buf)(void *, int, int);
typedef void (*fn_remote_register_buf_attr)(void *, int, int, int);
typedef void (*fn_remote_register_buf_attr2)(void *, size_t, int, int);
typedef int  (*fn_fastrpc_mmap)(int, int, void *, int, size_t, enum fastrpc_map_flags);
typedef int  (*fn_fastrpc_munmap)(int, int, void *, size_t);
typedef int  (*fn_remote_mem_map)(int, int, int, uint64_t, size_t, uint64_t *);
typedef int  (*fn_remote_mem_unmap)(int, uint64_t, size_t);

typedef void  (*fn_rpcmem_init)(void);
typedef void  (*fn_rpcmem_deinit)(void);
typedef void *(*fn_rpcmem_alloc)(int, uint32, int);
typedef void *(*fn_rpcmem_alloc2)(int, uint32, size_t);
typedef void  (*fn_rpcmem_free)(void *);
typedef int   (*fn_rpcmem_to_fd)(void *);

typedef struct {
    void *dl_handle;
    remote_handle64 dsp_handle;
    int rpcmem_initialized;

    fn_remote_handle_open        p_handle_open;
    fn_remote_handle_invoke      p_handle_invoke;
    fn_remote_handle_close       p_handle_close;
    fn_remote_handle64_open      p_handle64_open;
    fn_remote_handle64_invoke    p_handle64_invoke;
    fn_remote_handle64_close     p_handle64_close;
    fn_remote_handle_control     p_handle_control;
    fn_remote_handle64_control   p_handle64_control;
    fn_remote_session_control    p_session_control;
    fn_remote_register_buf       p_register_buf;
    fn_remote_register_buf_attr  p_register_buf_attr;
    fn_remote_register_buf_attr2 p_register_buf_attr2;
    fn_fastrpc_mmap              p_fastrpc_mmap;
    fn_fastrpc_munmap            p_fastrpc_munmap;
    fn_remote_mem_map            p_remote_mem_map;
    fn_remote_mem_unmap          p_remote_mem_unmap;

    fn_rpcmem_init               p_rpcmem_init;
    fn_rpcmem_deinit             p_rpcmem_deinit;
    fn_rpcmem_alloc              p_rpcmem_alloc;
    fn_rpcmem_alloc2             p_rpcmem_alloc2;
    fn_rpcmem_free               p_rpcmem_free;
    fn_rpcmem_to_fd              p_rpcmem_to_fd;
} fastrpc_bridge_t;

static fastrpc_bridge_t g_rpc = { .dsp_handle = (remote_handle64)-1 };

//-----------------------------------------------------------------------------
// Exported C transport shims consumed by qaic-generated qwen4_dsp_stub.c
//-----------------------------------------------------------------------------
int remote_handle_open(const char *name, remote_handle *ph) {
    return g_rpc.p_handle_open ? g_rpc.p_handle_open(name, ph) : AEE_EUNSUPPORTED;
}
int remote_handle_invoke(remote_handle h, uint32_t dwScalars, remote_arg *pra) {
    return g_rpc.p_handle_invoke ? g_rpc.p_handle_invoke(h, dwScalars, pra) : AEE_EUNSUPPORTED;
}
int remote_handle_close(remote_handle h) {
    return g_rpc.p_handle_close ? g_rpc.p_handle_close(h) : AEE_EUNSUPPORTED;
}
int remote_handle64_open(const char *name, remote_handle64 *ph) {
    return g_rpc.p_handle64_open ? g_rpc.p_handle64_open(name, ph) : AEE_EUNSUPPORTED;
}
int remote_handle64_invoke(remote_handle64 h, uint32_t dwScalars, remote_arg *pra) {
    return g_rpc.p_handle64_invoke ? g_rpc.p_handle64_invoke(h, dwScalars, pra) : AEE_EUNSUPPORTED;
}
int remote_handle64_close(remote_handle64 h) {
    return g_rpc.p_handle64_close ? g_rpc.p_handle64_close(h) : AEE_EUNSUPPORTED;
}
int remote_handle_control(uint32_t req, void *data, uint32_t datalen) {
    return g_rpc.p_handle_control ? g_rpc.p_handle_control(req, data, datalen) : AEE_EUNSUPPORTED;
}
int remote_handle64_control(remote_handle64 h, uint32_t req, void *data, uint32_t datalen) {
    return g_rpc.p_handle64_control ? g_rpc.p_handle64_control(h, req, data, datalen) : AEE_EUNSUPPORTED;
}
int remote_session_control(uint32_t req, void *data, uint32_t datalen) {
    return g_rpc.p_session_control ? g_rpc.p_session_control(req, data, datalen) : AEE_EUNSUPPORTED;
}
void remote_register_buf(void *buf, int size, int fd) {
    if (g_rpc.p_register_buf) g_rpc.p_register_buf(buf, size, fd);
}
void remote_register_buf_attr(void *buf, int size, int fd, int attr) {
    if (g_rpc.p_register_buf_attr) g_rpc.p_register_buf_attr(buf, size, fd, attr);
}
void remote_register_buf_attr2(void *buf, size_t size, int fd, int attr) {
    if (g_rpc.p_register_buf_attr2) g_rpc.p_register_buf_attr2(buf, size, fd, attr);
}

static uint32_t query_cdsp_attr(uint32_t attr_id, int *out_err) {
    fastrpc_capability cap;
    memset(&cap, 0, sizeof(cap));
    cap.domain = CDSP_DOMAIN_ID;
    cap.attribute_ID = attr_id;
    int err = remote_handle_control(DSPRPC_GET_DSP_INFO, &cap, sizeof(cap));
    if (out_err) *out_err = err;
    return (err == AEE_SUCCESS) ? cap.capability : 0;
}

static int load_cdsprpc_library(void) {
    static const char *const kPaths[] = {
        "/vendor/lib64/libcdsprpc.so",
        "/system/vendor/lib64/libcdsprpc.so",
        "libcdsprpc.so"
    };

    for (size_t i = 0; i < sizeof(kPaths) / sizeof(kPaths[0]); ++i) {
        g_rpc.dl_handle = dlopen(kPaths[i], RTLD_NOW | RTLD_LOCAL);
        if (g_rpc.dl_handle) {
            printf("[bridge] Loaded %s\n", kPaths[i]);
            break;
        }
    }
    if (!g_rpc.dl_handle) {
        fprintf(stderr, "[bridge] ERROR: dlopen(libcdsprpc.so) failed: %s\n", dlerror());
        return -1;
    }

#define RESOLVE_REQ(field, sym)                                                    \
    do {                                                                           \
        *(void **)(&g_rpc.field) = dlsym(g_rpc.dl_handle, sym);                    \
        if (!g_rpc.field) {                                                        \
            fprintf(stderr, "[bridge] ERROR: missing symbol %s: %s\n",             \
                    sym, dlerror());                                               \
            return -2;                                                             \
        }                                                                          \
    } while (0)

#define RESOLVE_OPT(field, sym)                                                    \
    do {                                                                           \
        *(void **)(&g_rpc.field) = dlsym(g_rpc.dl_handle, sym);                    \
    } while (0)

    RESOLVE_REQ(p_handle64_open,    "remote_handle64_open");
    RESOLVE_REQ(p_handle64_invoke,  "remote_handle64_invoke");
    RESOLVE_REQ(p_handle64_close,   "remote_handle64_close");
    RESOLVE_REQ(p_session_control,  "remote_session_control");
    RESOLVE_REQ(p_rpcmem_alloc,     "rpcmem_alloc");
    RESOLVE_REQ(p_rpcmem_free,      "rpcmem_free");
    RESOLVE_REQ(p_rpcmem_to_fd,     "rpcmem_to_fd");

    RESOLVE_OPT(p_handle_open,        "remote_handle_open");
    RESOLVE_OPT(p_handle_invoke,      "remote_handle_invoke");
    RESOLVE_OPT(p_handle_close,       "remote_handle_close");
    RESOLVE_OPT(p_handle_control,     "remote_handle_control");
    RESOLVE_OPT(p_handle64_control,   "remote_handle64_control");
    RESOLVE_OPT(p_register_buf,       "remote_register_buf");
    RESOLVE_OPT(p_register_buf_attr,  "remote_register_buf_attr");
    RESOLVE_OPT(p_register_buf_attr2, "remote_register_buf_attr2");
    RESOLVE_OPT(p_fastrpc_mmap,       "fastrpc_mmap");
    RESOLVE_OPT(p_fastrpc_munmap,     "fastrpc_munmap");
    RESOLVE_OPT(p_remote_mem_map,     "remote_mem_map");
    RESOLVE_OPT(p_remote_mem_unmap,   "remote_mem_unmap");
    RESOLVE_OPT(p_rpcmem_init,        "rpcmem_init");
    RESOLVE_OPT(p_rpcmem_deinit,      "rpcmem_deinit");
    RESOLVE_OPT(p_rpcmem_alloc2,      "rpcmem_alloc2");

#undef RESOLVE_REQ
#undef RESOLVE_OPT
    return 0;
}

int fastrpc_bridge_init(const char *dsp_search_path) {
    if (load_cdsprpc_library() != 0) {
        return -1;
    }

    // 1. Pre-flight cDSP capability check via kernel FastRPC driver
    if (g_rpc.p_handle_control) {
        int e1 = 0, e2 = 0, e3 = 0, e4 = 0, e5 = 0, e6 = 0;
        uint32_t dom_sup  = query_cdsp_attr(DOMAIN_SUPPORT, &e1);
        uint32_t up_sup   = query_cdsp_attr(UNSIGNED_PD_SUPPORT, &e2);
        uint32_t arch_ver = query_cdsp_attr(ARCH_VER, &e3);
        uint32_t hvx_128b = query_cdsp_attr(HVX_SUPPORT_128B, &e4);
        uint32_t vtcm_pg  = query_cdsp_attr(VTCM_PAGE, &e5);
        uint32_t vtcm_cnt = query_cdsp_attr(VTCM_COUNT, &e6);
        printf("[bridge] Kernel cDSP info: domain=%u unsigned_pd=%u arch=0x%x hvx128=%u vtcm=%uKBx%u\n",
               dom_sup, up_sup, arch_ver, hvx_128b, vtcm_pg / 1024U, vtcm_cnt);
    }

    // 2. Request Unsigned Protection Domain on CDSP_DOMAIN_ID BEFORE open()
    struct remote_rpc_control_unsigned_module umod;
    memset(&umod, 0, sizeof(umod));
    umod.domain = CDSP_DOMAIN_ID;
    umod.enable = 1;
    int err = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &umod, sizeof(umod));
    if (err != AEE_SUCCESS) {
        fprintf(stderr, "[bridge] ERROR: DSPRPC_CONTROL_UNSIGNED_MODULE failed (0x%x)\n", err);
        return -2;
    }
    printf("[bridge] Unsigned PD enabled on CDSP_DOMAIN_ID (%d)\n", CDSP_DOMAIN_ID);

    // 3. Programmatically register DSP library search path (defense-in-depth)
    if (dsp_search_path && dsp_search_path[0] != '\0') {
        char path_buf[512];
        snprintf(path_buf, sizeof(path_buf), "%s", dsp_search_path);
        fastrpc_manage_dsp_lib_path path_req;
        memset(&path_req, 0, sizeof(path_req));
        path_req.effec_domain_id = CDSP_DOMAIN_ID;
        path_req.type            = FASTRPC_SET_PATH;
        path_req.path            = path_buf;
        path_req.pathlen         = (uint32_t)strlen(path_buf) + 1U;
        int path_err = remote_session_control(FASTRPC_MANAGE_DSP_LIBRARY_PATH, &path_req, sizeof(path_req));
        if (path_err == AEE_SUCCESS) {
            printf("[bridge] Registered DSP_LIBRARY_PATH via session control\n");
        }
    }

    // 4. Open multi-domain cDSP handle to libqwen4_dsp_skel.so
    char uri[256];
    snprintf(uri, sizeof(uri), "%s%s", qwen4_dsp_URI, CDSP_DOMAIN);
    err = qwen4_dsp_open(uri, &g_rpc.dsp_handle);
    if (err != AEE_SUCCESS) {
        fprintf(stderr, "[bridge] ERROR: qwen4_dsp_open(\"%s\") failed (0x%x)\n", uri, err);
        return -3;
    }
    printf("[bridge] Opened cDSP handle: 0x%llx (%s)\n",
           (unsigned long long)g_rpc.dsp_handle, uri);

    // 5. Enable PM QoS on the FastRPC handle for low-latency wakeups
    if (g_rpc.p_handle64_control) {
        struct remote_rpc_control_latency qos;
        memset(&qos, 0, sizeof(qos));
        qos.enable  = RPC_PM_QOS;
        qos.latency = 1;
        int qos_err = remote_handle64_control(g_rpc.dsp_handle, DSPRPC_CONTROL_LATENCY, &qos, sizeof(qos));
        if (qos_err == AEE_SUCCESS) {
            printf("[bridge] FastRPC PM QoS enabled (latency=1 us)\n");
        }
    }

    // 6. Initialize rpcmem allocator (safe no-op on modern libcdsprpc.so)
    if (g_rpc.p_rpcmem_init) {
        g_rpc.p_rpcmem_init();
        g_rpc.rpcmem_initialized = 1;
    }

    return 0;
}

remote_handle64 fastrpc_bridge_handle(void) {
    return g_rpc.dsp_handle;
}

void *fastrpc_alloc_aligned128(size_t bytes, int *out_fd) {
    if (bytes == 0 || !g_rpc.p_rpcmem_alloc) {
        return NULL;
    }
    size_t aligned = (bytes + 127U) & ~(size_t)127U;

    void *ptr = NULL;
    if (g_rpc.p_rpcmem_alloc2) {
        ptr = g_rpc.p_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, aligned);
    } else {
        ptr = g_rpc.p_rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)aligned);
    }
    if (!ptr) {
        fprintf(stderr, "[bridge] ERROR: rpcmem_alloc(%zu) failed\n", aligned);
        return NULL;
    }

    int fd = g_rpc.p_rpcmem_to_fd ? g_rpc.p_rpcmem_to_fd(ptr) : -1;
    if (fd < 0) {
        fprintf(stderr, "[bridge] ERROR: rpcmem_to_fd failed (%d)\n", fd);
        g_rpc.p_rpcmem_free(ptr);
        return NULL;
    }
    if (((uintptr_t)ptr & 127U) != 0U) {
        fprintf(stderr, "[bridge] ERROR: rpcmem ptr %p is not 128B aligned!\n", ptr);
        g_rpc.p_rpcmem_free(ptr);
        return NULL;
    }

    if (out_fd) *out_fd = fd;
    return ptr;
}

void *fastrpc_alloc_uncached(size_t bytes, int *out_fd) {
    if (bytes == 0 || !g_rpc.p_rpcmem_alloc) return NULL;
    size_t aligned = (bytes + 4095U) & ~(size_t)4095U;
    uint32_t flags = 0U; // RPCMEM_FLAG_UNCACHED = 0
    void *ptr = NULL;
    if (g_rpc.p_rpcmem_alloc2) {
        ptr = g_rpc.p_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, flags, aligned);
    } else {
        ptr = g_rpc.p_rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, flags, (int)aligned);
    }
    if (!ptr) return fastrpc_alloc_aligned128(aligned, out_fd);
    int fd = g_rpc.p_rpcmem_to_fd ? g_rpc.p_rpcmem_to_fd(ptr) : -1;
    if (fd < 0) {
        g_rpc.p_rpcmem_free(ptr);
        return NULL;
    }
    if (out_fd) *out_fd = fd;
    return ptr;
}

void fastrpc_free(void *ptr) {
    if (ptr && g_rpc.p_rpcmem_free) {
        g_rpc.p_rpcmem_free(ptr);
    }
}

int fastrpc_sync_dmabuf(int fd) {
    if (fd < 0) return -1;
    struct dma_buf_sync sync;
    sync.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE;
    return ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync);
}

int fastrpc_map_slab_static(int fd, void *ptr, size_t bytes, uint64_t *out_dsp_vaddr) {
    if (fd < 0 || !ptr || bytes == 0 || !out_dsp_vaddr) return -1;
    *out_dsp_vaddr = 0;

    if (!g_rpc.p_remote_mem_map) {
        fprintf(stderr, "[bridge] ERROR: remote_mem_map symbol unavailable in libcdsprpc.so\n");
        return -2;
    }
    uint64_t rvaddr = 0;
    int err = g_rpc.p_remote_mem_map(CDSP_DOMAIN_ID, fd, REMOTE_MAP_MEM_STATIC,
                                     (uint64_t)(uintptr_t)ptr, bytes, &rvaddr);
    if (err != AEE_SUCCESS) {
        fprintf(stderr, "[bridge] ERROR: remote_mem_map(fd=%d, bytes=%zu) failed (0x%x)\n",
                fd, bytes, err);
        return err;
    }
    *out_dsp_vaddr = rvaddr;
    return 0;
}

int fastrpc_unmap_slab_static(uint64_t dsp_vaddr, size_t bytes) {
    if (dsp_vaddr == 0 || bytes == 0 || !g_rpc.p_remote_mem_unmap) return 0;
    return g_rpc.p_remote_mem_unmap(CDSP_DOMAIN_ID, dsp_vaddr, bytes);
}

void fastrpc_bridge_shutdown(void) {
    if (g_rpc.dsp_handle != (remote_handle64)-1) {
        qwen4_dsp_close(g_rpc.dsp_handle);
        g_rpc.dsp_handle = (remote_handle64)-1;
    }
    if (g_rpc.rpcmem_initialized && g_rpc.p_rpcmem_deinit) {
        g_rpc.p_rpcmem_deinit();
        g_rpc.rpcmem_initialized = 0;
    }
    if (g_rpc.dl_handle) {
        dlclose(g_rpc.dl_handle);
        g_rpc.dl_handle = NULL;
    }
}
