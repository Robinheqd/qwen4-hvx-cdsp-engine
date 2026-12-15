//=============================================================================
// fastrpc_bridge.h - FastRPC dynamic loader, static SMMU map & rpcmem API
//=============================================================================

#ifndef QWEN4_FASTRPC_BRIDGE_H
#define QWEN4_FASTRPC_BRIDGE_H

#include <stddef.h>
#include <stdint.h>
#include "remote.h"

#ifdef __cplusplus
extern "C" {
#endif

int             fastrpc_bridge_init(const char *dsp_search_path);
remote_handle64 fastrpc_bridge_handle(void);
void           *fastrpc_alloc_aligned128(size_t bytes, int *out_fd);
void           *fastrpc_alloc_uncached(size_t bytes, int *out_fd);
void            fastrpc_free(void *ptr);
int             fastrpc_sync_dmabuf(int fd);
int             fastrpc_map_slab_static(int fd, void *ptr, size_t bytes, uint64_t *out_dsp_vaddr);
int             fastrpc_unmap_slab_static(uint64_t dsp_vaddr, size_t bytes);
void            fastrpc_bridge_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif // QWEN4_FASTRPC_BRIDGE_H
