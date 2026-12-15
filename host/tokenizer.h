//=============================================================================
// tokenizer.h - Zero-dependency HF tokenizer.json BPE, ChatML & stream parser
//=============================================================================

#ifndef QWEN4_TOKENIZER_H
#define QWEN4_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_MAX_SPECIAL_TOKENS 32

typedef struct {
    char *str;
    int   id;
} q4_special_tok_t;

typedef struct {
    int               is_fallback;
    int               vocab_size;
    char            **id_to_str;      // [vocab_size]
    uint32_t         *vocab_ht;       // FNV-1a open-addressed (stores id+1)
    uint32_t          vocab_ht_cap;

    // BPE merge ranks: key = ((uint64_t)id_a << 32) | id_b
    uint64_t         *merge_keys;
    uint32_t         *merge_ranks;
    uint32_t          merge_ht_cap;

    // Special token IDs
    int               id_eos;         // <|endoftext|>
    int               id_im_start;    // <|im_start|>
    int               id_im_end;      // <|im_end|>
    int               id_think_open;  // <think>
    int               id_think_close; // </think>
    int               id_tool_open;   // <tool_call>
    int               id_tool_close;  // </tool_call>

    q4_special_tok_t  specials[Q4_MAX_SPECIAL_TOKENS];
    int               n_specials;
} q4_tokenizer_t;

typedef struct {
    const char *role;         // "system", "user", "assistant", "tool"
    const char *content;      // text content (may be NULL)
    const char *tool_calls;   // optional raw JSON tool_calls for assistant
    const char *tool_call_id; // optional for tool role
} q4_chat_msg_t;

typedef enum {
    Q4_CHUNK_REASONING = 0,
    Q4_CHUNK_CONTENT   = 1,
    Q4_CHUNK_TOOL_CALL = 2
} q4_chunk_kind_t;

typedef void (*q4_stream_cb_t)(
    void           *user_ctx,
    q4_chunk_kind_t kind,
    const char     *text_or_name,
    size_t          len,
    const char     *tool_args_json,
    int             tool_index
);

typedef struct {
    int            state;           // 0=CONTENT, 1=THINK, 2=TOOL_CALL
    char           pending[64];
    size_t         pending_len;
    char          *tool_buf;
    size_t         tool_len;
    size_t         tool_cap;
    int            tool_count;
    q4_stream_cb_t cb;
    void          *user_ctx;
} q4_stream_parser_t;

int    tokenizer_load(q4_tokenizer_t *tok, const char *json_path, int fallback_vocab_size);
void   tokenizer_free(q4_tokenizer_t *tok);
int    tokenizer_encode(const q4_tokenizer_t *tok, const char *text, int *out_ids, int max_ids);
size_t tokenizer_decode_piece(const q4_tokenizer_t *tok, int id, char *out_buf, size_t out_cap);

// Formats Qwen4 ChatML prompt; returns malloc'd string (caller frees)
char  *tokenizer_format_chat(
    const q4_chat_msg_t *msgs,
    int                  n_msgs,
    const char          *tools_raw_json,
    const char          *reasoning_effort,
    int                 *out_think_budget,
    int                 *out_starts_in_think
);

void   stream_parser_init(q4_stream_parser_t *p, int start_in_think, q4_stream_cb_t cb, void *user_ctx);
void   stream_parser_feed(q4_stream_parser_t *p, const char *data, size_t len);
void   stream_parser_finish(q4_stream_parser_t *p);
void   stream_parser_free(q4_stream_parser_t *p);

// Deterministic unit self-test for split <think> & <tool_call> tag fragments
int    tokenizer_run_stream_self_test(void);

#ifdef __cplusplus
}
#endif

#endif // QWEN4_TOKENIZER_H
