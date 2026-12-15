//=============================================================================
// http_server.h - Zero-dependency POSIX HTTP/1.1 + SSE OpenAI API server
//=============================================================================

#ifndef QWEN4_HTTP_SERVER_H
#define QWEN4_HTTP_SERVER_H

#include "forward.h"
#include "tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char       *bind_host;  // default "127.0.0.1"
    int               port;       // default 8080
    int               max_ctx;    // default 16384
    const char       *model_id;   // default "qwen4-35b-a3b"
    q4_forward_ctx_t *fctx;
    q4_tokenizer_t   *tok;
} q4_server_cfg_t;

int http_server_run(const q4_server_cfg_t *cfg);

#ifdef __cplusplus
}
#endif

#endif // QWEN4_HTTP_SERVER_H
