//=============================================================================
// tokenizer.c - HF tokenizer.json BPE parser, fallback tokenizer, ChatML &
//               incremental <think>/<tool_call> streaming tag state machine
//=============================================================================

#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tokenizer.h"

//-----------------------------------------------------------------------------
// FNV-1a & String Buffer Helpers
//-----------------------------------------------------------------------------
static uint32_t fnv1a_str(const char *s, size_t len) {
    uint32_t h = 2166136261U;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint8_t)s[i];
        h *= 16777619U;
    }
    return h;
}

static uint64_t hash_u64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} strbuf_t;

static void sb_append(strbuf_t *sb, const char *s, size_t n) {
    if (n == 0) return;
    if (sb->len + n + 1 > sb->cap) {
        size_t nc = (sb->cap == 0) ? 1024 : sb->cap * 2;
        while (nc < sb->len + n + 1) nc *= 2;
        char *p = (char *)realloc(sb->data, nc);
        if (!p) return;
        sb->data = p;
        sb->cap  = nc;
    }
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
}

static void sb_append_str(strbuf_t *sb, const char *s) {
    if (s) sb_append(sb, s, strlen(s));
}

//-----------------------------------------------------------------------------
// GPT-2 / Qwen Byte-to-Unicode Mapping Table
//-----------------------------------------------------------------------------
static int      g_b2u_ready = 0;
static uint32_t g_byte_to_cp[256];
static int16_t  g_cp_to_byte[512];

static void init_byte_unicode_tables(void) {
    if (g_b2u_ready) return;
    for (int i = 0; i < 512; ++i) g_cp_to_byte[i] = -1;
    uint8_t direct[256];
    memset(direct, 0, sizeof(direct));
    for (int b = 33;  b <= 126; ++b) direct[b] = 1;
    for (int b = 161; b <= 172; ++b) direct[b] = 1;
    for (int b = 174; b <= 255; ++b) direct[b] = 1;

    uint32_t extra = 256;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? (uint32_t)b : extra++;
        g_byte_to_cp[b] = cp;
        if (cp < 512) g_cp_to_byte[cp] = (int16_t)b;
    }
    g_b2u_ready = 1;
}

static size_t cp_to_utf8(uint32_t cp, char out[4]) {
    if (cp < 0x80U) {
        out[0] = (char)cp;
        return 1;
    }
    if (cp < 0x800U) {
        out[0] = (char)(0xC0U | (cp >> 6));
        out[1] = (char)(0x80U | (cp & 0x3FU));
        return 2;
    }
    out[0] = (char)(0xE0U | (cp >> 12));
    out[1] = (char)(0x80U | ((cp >> 6) & 0x3FU));
    out[2] = (char)(0x80U | (cp & 0x3FU));
    return 3;
}

static size_t bpe_symbol_to_bytes(const char *sym, char *out, size_t cap) {
    init_byte_unicode_tables();
    size_t w = 0;
    const uint8_t *p = (const uint8_t *)sym;
    while (*p && w < cap) {
        uint32_t cp = 0;
        if (*p < 0x80U) {
            cp = *p++;
        } else if ((*p & 0xE0U) == 0xC0U && p[1]) {
            cp = ((uint32_t)(p[0] & 0x1FU) << 6) | (uint32_t)(p[1] & 0x3FU);
            p += 2;
        } else if ((*p & 0xF0U) == 0xE0U && p[1] && p[2]) {
            cp = ((uint32_t)(p[0] & 0x0FU) << 12) | ((uint32_t)(p[1] & 0x3FU) << 6) | (uint32_t)(p[2] & 0x3FU);
            p += 3;
        } else {
            out[w++] = (char)*p++;
            continue;
        }
        if (cp < 512U && g_cp_to_byte[cp] >= 0) {
            out[w++] = (char)g_cp_to_byte[cp];
        } else {
            char tmp[4];
            size_t n = cp_to_utf8(cp, tmp);
            for (size_t k = 0; k < n && w < cap; ++k) out[w++] = tmp[k];
        }
    }
    return w;
}

//-----------------------------------------------------------------------------
// Hash Table Insert / Lookup
//-----------------------------------------------------------------------------
static int vocab_find(const q4_tokenizer_t *tok, const char *s, size_t len) {
    if (!tok->vocab_ht || tok->vocab_ht_cap == 0) return -1;
    uint32_t mask = tok->vocab_ht_cap - 1U;
    uint32_t slot = fnv1a_str(s, len) & mask;
    while (tok->vocab_ht[slot] != 0U) {
        int id = (int)(tok->vocab_ht[slot] - 1U);
        const char *cand = tok->id_to_str[id];
        if (cand && strlen(cand) == len && memcmp(cand, s, len) == 0) {
            return id;
        }
        slot = (slot + 1U) & mask;
    }
    return -1;
}

static void vocab_put(q4_tokenizer_t *tok, int id, const char *s) {
    if (id < 0 || id >= tok->vocab_size) return;
    if (tok->id_to_str[id]) free(tok->id_to_str[id]);
    tok->id_to_str[id] = strdup(s);

    uint32_t mask = tok->vocab_ht_cap - 1U;
    uint32_t slot = fnv1a_str(s, strlen(s)) & mask;
    while (tok->vocab_ht[slot] != 0U) {
        int existing = (int)(tok->vocab_ht[slot] - 1U);
        if (existing == id) return;
        slot = (slot + 1U) & mask;
    }
    tok->vocab_ht[slot] = (uint32_t)(id + 1);
}

static void merge_put(q4_tokenizer_t *tok, int a, int b, uint32_t rank) {
    if (!tok->merge_keys || tok->merge_ht_cap == 0) return;
    uint64_t key  = (((uint64_t)(uint32_t)a) << 32) | (uint32_t)b;
    uint32_t mask = tok->merge_ht_cap - 1U;
    uint32_t slot = (uint32_t)(hash_u64(key) & mask);
    while (tok->merge_ranks[slot] != 0U) {
        if (tok->merge_keys[slot] == key) return;
        slot = (slot + 1U) & mask;
    }
    tok->merge_keys[slot]  = key;
    tok->merge_ranks[slot] = rank + 1U;
}

static uint32_t merge_find(const q4_tokenizer_t *tok, int a, int b) {
    if (!tok->merge_keys || tok->merge_ht_cap == 0) return 0xFFFFFFFFU;
    uint64_t key  = (((uint64_t)(uint32_t)a) << 32) | (uint32_t)b;
    uint32_t mask = tok->merge_ht_cap - 1U;
    uint32_t slot = (uint32_t)(hash_u64(key) & mask);
    while (tok->merge_ranks[slot] != 0U) {
        if (tok->merge_keys[slot] == key) return tok->merge_ranks[slot] - 1U;
        slot = (slot + 1U) & mask;
    }
    return 0xFFFFFFFFU;
}

static void register_special(q4_tokenizer_t *tok, const char *s, int id) {
    if (tok->n_specials < Q4_MAX_SPECIAL_TOKENS) {
        tok->specials[tok->n_specials].str = strdup(s);
        tok->specials[tok->n_specials].id  = id;
        tok->n_specials++;
    }
    if (strcmp(s, "<|endoftext|>") == 0) tok->id_eos         = id;
    else if (strcmp(s, "<|im_start|>") == 0) tok->id_im_start    = id;
    else if (strcmp(s, "<|im_end|>") == 0)   tok->id_im_end      = id;
    else if (strcmp(s, "<think>") == 0)      tok->id_think_open  = id;
    else if (strcmp(s, "</think>") == 0)     tok->id_think_close = id;
    else if (strcmp(s, "<tool_call>") == 0)  tok->id_tool_open   = id;
    else if (strcmp(s, "</tool_call>") == 0) tok->id_tool_close  = id;
}

//-----------------------------------------------------------------------------
// Minimal JSON String Scanner for HF tokenizer.json
//-----------------------------------------------------------------------------
static const char *skip_ws(const char *p) {
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    return p;
}

static int parse_json_string(const char **pp, char *out, size_t cap) {
    const char *p = skip_ws(*pp);
    if (*p != '"') return -1;
    ++p;
    size_t w = 0;
    while (*p && *p != '"') {
        if (*p == '\\') {
            ++p;
            char ch = *p++;
            if (ch == 'n') ch = '\n';
            else if (ch == 'r') ch = '\r';
            else if (ch == 't') ch = '\t';
            else if (ch == 'u') {
                unsigned int cp = 0;
                for (int k = 0; k < 4 && *p; ++k) {
                    char h = *p++;
                    cp <<= 4;
                    if (h >= '0' && h <= '9') cp |= (unsigned int)(h - '0');
                    else if (h >= 'a' && h <= 'f') cp |= (unsigned int)(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') cp |= (unsigned int)(h - 'A' + 10);
                }
                char u8[4];
                size_t n = cp_to_utf8(cp, u8);
                for (size_t k = 0; k < n && w + 1 < cap; ++k) out[w++] = u8[k];
                continue;
            }
            if (w + 1 < cap) out[w++] = ch;
        } else {
            if (w + 1 < cap) out[w++] = *p;
            ++p;
        }
    }
    if (*p != '"') return -1;
    out[w] = '\0';
    *pp = p + 1;
    return (int)w;
}

static int init_fallback_tokenizer(q4_tokenizer_t *tok, int vocab_size) {
    if (vocab_size < 512) vocab_size = 512;
    tok->is_fallback  = 1;
    tok->vocab_size   = vocab_size;
    tok->id_to_str    = (char **)calloc((size_t)vocab_size, sizeof(char *));
    tok->vocab_ht_cap = 16U;
    while (tok->vocab_ht_cap < (uint32_t)vocab_size * 2U) tok->vocab_ht_cap <<= 1;
    tok->vocab_ht = (uint32_t *)calloc(tok->vocab_ht_cap, sizeof(uint32_t));
    if (!tok->id_to_str || !tok->vocab_ht) return -1;

    for (int b = 0; b < 256; ++b) {
        char s[2] = { (char)b, '\0' };
        tok->id_to_str[b] = (char *)malloc(2);
        tok->id_to_str[b][0] = (char)b;
        tok->id_to_str[b][1] = '\0';
        (void)s;
    }

    static const char *const kSpec[] = {
        "<|endoftext|>", "<|im_start|>", "<|im_end|>",
        "<think>", "</think>", "<tool_call>", "</tool_call>"
    };
    for (int i = 0; i < 7; ++i) {
        int id = 256 + i;
        vocab_put(tok, id, kSpec[i]);
        register_special(tok, kSpec[i], id);
    }

    static const char *const kWords[] = {
        " the", " of", " and", " to", " in", " is", " for", " that",
        " with", " on", " as", " are", " be", " this", " by", " from",
        " Qwen", " NPU", " HVX", " Hexagon", " OK", " done", " tool", " result"
    };
    int n_words = (int)(sizeof(kWords) / sizeof(kWords[0]));
    for (int id = 263; id < vocab_size; ++id) {
        tok->id_to_str[id] = strdup(kWords[(id - 263) % n_words]);
    }
    return 0;
}

int tokenizer_load(q4_tokenizer_t *tok, const char *json_path, int fallback_vocab_size) {
    memset(tok, 0, sizeof(*tok));
    tok->id_eos         = -1;
    tok->id_im_start    = -1;
    tok->id_im_end      = -1;
    tok->id_think_open  = -1;
    tok->id_think_close = -1;
    tok->id_tool_open   = -1;
    tok->id_tool_close  = -1;

    init_byte_unicode_tables();

    if (!json_path || json_path[0] == '\0') {
        return init_fallback_tokenizer(tok, fallback_vocab_size);
    }

    FILE *f = fopen(json_path, "rb");
    if (!f) {
        printf("[tok]  %s not found; using built-in byte-level fallback tokenizer (vocab=%d)\n",
               json_path, fallback_vocab_size);
        return init_fallback_tokenizer(tok, fallback_vocab_size);
    }

    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsz <= 0) {
        fclose(f);
        return init_fallback_tokenizer(tok, fallback_vocab_size);
    }

    char *buf = (char *)malloc((size_t)fsz + 1U);
    if (!buf) { fclose(f); return -1; }
    size_t nr = fread(buf, 1, (size_t)fsz, f);
    buf[nr] = '\0';
    fclose(f);

    int cap_vocab = (fallback_vocab_size > 262144) ? fallback_vocab_size : 262144;
    tok->vocab_size   = cap_vocab;
    tok->id_to_str    = (char **)calloc((size_t)cap_vocab, sizeof(char *));
    tok->vocab_ht_cap = 524288U;
    tok->vocab_ht     = (uint32_t *)calloc(tok->vocab_ht_cap, sizeof(uint32_t));
    tok->merge_ht_cap = 524288U;
    tok->merge_keys   = (uint64_t *)calloc(tok->merge_ht_cap, sizeof(uint64_t));
    tok->merge_ranks  = (uint32_t *)calloc(tok->merge_ht_cap, sizeof(uint32_t));

    // 1. Parse "vocab": { "token": id, ... }
    const char *vp = strstr(buf, "\"vocab\"");
    int max_id = 0;
    if (vp) {
        vp = strchr(vp, '{');
        if (vp) {
            ++vp;
            char key[256];
            while (*vp) {
                vp = skip_ws(vp);
                if (*vp == '}') break;
                if (*vp == ',') { ++vp; continue; }
                if (parse_json_string(&vp, key, sizeof(key)) < 0) break;
                vp = skip_ws(vp);
                if (*vp == ':') ++vp;
                vp = skip_ws(vp);
                char *endp = NULL;
                int id = (int)strtol(vp, &endp, 10);
                vp = endp;
                if (id >= 0 && id < cap_vocab) {
                    vocab_put(tok, id, key);
                    if (id > max_id) max_id = id;
                }
            }
        }
    }

    // 2. Parse "added_tokens": [ { "id": N, "content": "..." }, ... ]
    const char *ap = strstr(buf, "\"added_tokens\"");
    if (ap) {
        ap = strchr(ap, '[');
        if (ap) {
            ++ap;
            while (*ap && *ap != ']') {
                const char *obj = strchr(ap, '{');
                const char *end_arr = strchr(ap, ']');
                if (!obj || (end_arr && obj > end_arr)) break;
                const char *obj_end = strchr(obj, '}');
                if (!obj_end) break;

                int tid = -1;
                char content[128] = {0};
                const char *idp = strstr(obj, "\"id\"");
                if (idp && idp < obj_end) {
                    const char *col = strchr(idp, ':');
                    if (col && col < obj_end) tid = (int)strtol(col + 1, NULL, 10);
                }
                const char *cp = strstr(obj, "\"content\"");
                if (cp && cp < obj_end) {
                    const char *col = strchr(cp, ':');
                    if (col && col < obj_end) {
                        const char *sp = col + 1;
                        parse_json_string(&sp, content, sizeof(content));
                    }
                }
                if (tid >= 0 && tid < cap_vocab && content[0] != '\0') {
                    vocab_put(tok, tid, content);
                    register_special(tok, content, tid);
                    if (tid > max_id) max_id = tid;
                }
                ap = obj_end + 1;
            }
        }
    }

    // 3. Parse "merges": [ "a b", ... ] or [ ["a", "b"], ... ]
    const char *mp = strstr(buf, "\"merges\"");
    uint32_t rank = 0;
    if (mp) {
        mp = strchr(mp, '[');
        if (mp) {
            ++mp;
            char s1[128], s2[128];
            while (*mp) {
                mp = skip_ws(mp);
                if (*mp == ']') break;
                if (*mp == ',') { ++mp; continue; }
                if (*mp == '"') {
                    char pair[256];
                    if (parse_json_string(&mp, pair, sizeof(pair)) < 0) break;
                    char *sp = strchr(pair, ' ');
                    if (sp) {
                        *sp = '\0';
                        int ia = vocab_find(tok, pair, strlen(pair));
                        int ib = vocab_find(tok, sp + 1, strlen(sp + 1));
                        if (ia >= 0 && ib >= 0) merge_put(tok, ia, ib, rank);
                    }
                    rank++;
                } else if (*mp == '[') {
                    ++mp;
                    if (parse_json_string(&mp, s1, sizeof(s1)) < 0) break;
                    mp = skip_ws(mp);
                    if (*mp == ',') ++mp;
                    if (parse_json_string(&mp, s2, sizeof(s2)) < 0) break;
                    mp = skip_ws(mp);
                    if (*mp == ']') ++mp;
                    int ia = vocab_find(tok, s1, strlen(s1));
                    int ib = vocab_find(tok, s2, strlen(s2));
                    if (ia >= 0 && ib >= 0) merge_put(tok, ia, ib, rank);
                    rank++;
                } else {
                    break;
                }
            }
        }
    }

    tok->vocab_size = max_id + 1;
    free(buf);
    printf("[tok]  Loaded HF tokenizer.json: vocab=%d merges=%u specials=%d\n",
           tok->vocab_size, rank, tok->n_specials);
    return 0;
}

void tokenizer_free(q4_tokenizer_t *tok) {
    if (!tok) return;
    if (tok->id_to_str) {
        for (int i = 0; i < tok->vocab_size; ++i) free(tok->id_to_str[i]);
        free(tok->id_to_str);
    }
    for (int i = 0; i < tok->n_specials; ++i) free(tok->specials[i].str);
    free(tok->vocab_ht);
    free(tok->merge_keys);
    free(tok->merge_ranks);
    memset(tok, 0, sizeof(*tok));
}

static int encode_bpe_segment(const q4_tokenizer_t *tok, const char *seg, size_t len,
                              int *out_ids, int max_ids)
{
    if (len == 0) return 0;
    if (tok->is_fallback) {
        int n = 0;
        for (size_t i = 0; i < len && n < max_ids; ++i) {
            out_ids[n++] = (int)(uint8_t)seg[i];
        }
        return n;
    }

    int *ids = (int *)malloc((len + 1) * sizeof(int));
    if (!ids) return 0;
    int n = 0;

    for (size_t i = 0; i < len; ++i) {
        char u8[4];
        size_t ul = cp_to_utf8(g_byte_to_cp[(uint8_t)seg[i]], u8);
        int id = vocab_find(tok, u8, ul);
        ids[n++] = (id >= 0) ? id : 0;
    }

    // Greedy BPE merge loop
    char merged[512];
    while (n >= 2) {
        uint32_t best_rank = 0xFFFFFFFFU;
        int best_idx = -1;
        for (int i = 0; i + 1 < n; ++i) {
            uint32_t r = merge_find(tok, ids[i], ids[i + 1]);
            if (r < best_rank) {
                best_rank = r;
                best_idx  = i;
            }
        }
        if (best_idx < 0) break;
        const char *sa = tok->id_to_str[ids[best_idx]];
        const char *sb = tok->id_to_str[ids[best_idx + 1]];
        if (!sa || !sb) break;
        size_t la = strlen(sa), lb = strlen(sb);
        if (la + lb >= sizeof(merged)) break;
        memcpy(merged, sa, la);
        memcpy(merged + la, sb, lb);
        int mid = vocab_find(tok, merged, la + lb);
        if (mid < 0) break;
        ids[best_idx] = mid;
        memmove(&ids[best_idx + 1], &ids[best_idx + 2], (size_t)(n - best_idx - 2) * sizeof(int));
        n--;
    }

    int out_n = (n < max_ids) ? n : max_ids;
    memcpy(out_ids, ids, (size_t)out_n * sizeof(int));
    free(ids);
    return out_n;
}

int tokenizer_encode(const q4_tokenizer_t *tok, const char *text, int *out_ids, int max_ids) {
    if (!tok || !text || !out_ids || max_ids <= 0) return 0;
    size_t len = strlen(text);
    size_t pos = 0;
    size_t seg_start = 0;
    int    n_out = 0;

    while (pos < len && n_out < max_ids) {
        int matched_id = -1;
        size_t matched_len = 0;
        for (int s = 0; s < tok->n_specials; ++s) {
            size_t sl = strlen(tok->specials[s].str);
            if (sl > matched_len && pos + sl <= len &&
                memcmp(text + pos, tok->specials[s].str, sl) == 0) {
                matched_id  = tok->specials[s].id;
                matched_len = sl;
            }
        }
        if (matched_id >= 0) {
            if (pos > seg_start) {
                n_out += encode_bpe_segment(tok, text + seg_start, pos - seg_start,
                                            out_ids + n_out, max_ids - n_out);
            }
            if (n_out < max_ids) out_ids[n_out++] = matched_id;
            pos += matched_len;
            seg_start = pos;
        } else {
            pos++;
        }
    }
    if (pos > seg_start && n_out < max_ids) {
        n_out += encode_bpe_segment(tok, text + seg_start, pos - seg_start,
                                    out_ids + n_out, max_ids - n_out);
    }
    return n_out;
}

size_t tokenizer_decode_piece(const q4_tokenizer_t *tok, int id, char *out_buf, size_t out_cap) {
    if (!tok || id < 0 || id >= tok->vocab_size || !out_buf || out_cap == 0) return 0;
    if (tok->is_fallback && id < 256) {
        if (id < 128) {
            out_buf[0] = (char)id;
            return 1;
        }
        char u8[4];
        size_t n = cp_to_utf8((uint32_t)id, u8);
        if (n > out_cap) n = out_cap;
        memcpy(out_buf, u8, n);
        return n;
    }
    const char *s = tok->id_to_str[id];
    if (!s) return 0;
    if (tok->is_fallback) {
        size_t n = strlen(s);
        if (n > out_cap) n = out_cap;
        memcpy(out_buf, s, n);
        return n;
    }
    // Check if special token (return literal text without byte-unicode unmapping)
    for (int i = 0; i < tok->n_specials; ++i) {
        if (tok->specials[i].id == id) {
            size_t n = strlen(s);
            if (n > out_cap) n = out_cap;
            memcpy(out_buf, s, n);
            return n;
        }
    }
    return bpe_symbol_to_bytes(s, out_buf, out_cap);
}

//-----------------------------------------------------------------------------
// Qwen4 ChatML + OpenAI Tools Formatter & reasoning_effort Budget
//-----------------------------------------------------------------------------
char *tokenizer_format_chat(
    const q4_chat_msg_t *msgs,
    int                  n_msgs,
    const char          *tools_raw_json,
    const char          *reasoning_effort,
    int                 *out_think_budget,
    int                 *out_starts_in_think)
{
    strbuf_t sb = {0};

    int think_budget = 1024;
    int starts_in_think = 1;
    if (reasoning_effort) {
        if (strcmp(reasoning_effort, "none") == 0) {
            think_budget = 0;
            starts_in_think = 0;
        } else if (strcmp(reasoning_effort, "low") == 0) {
            think_budget = 256;
        } else if (strcmp(reasoning_effort, "high") == 0) {
            think_budget = 4096;
        }
    }
    if (out_think_budget)    *out_think_budget    = think_budget;
    if (out_starts_in_think) *out_starts_in_think = starts_in_think;

    int has_system = (n_msgs > 0 && msgs[0].role && strcmp(msgs[0].role, "system") == 0);
    sb_append_str(&sb, "<|im_start|>system\n");
    if (has_system && msgs[0].content) {
        sb_append_str(&sb, msgs[0].content);
    } else {
        sb_append_str(&sb, "You are Qwen, a helpful AI coding and reasoning assistant.");
    }
    if (tools_raw_json && tools_raw_json[0] != '\0') {
        sb_append_str(&sb,
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n"
            "<tools>\n");
        sb_append_str(&sb, tools_raw_json);
        sb_append_str(&sb,
            "\n</tools>\n\nFor each function call, return a json object with function name and "
            "arguments within <tool_call></tool_call> XML tags:\n"
            "<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
    }
    sb_append_str(&sb, "<|im_end|>\n");

    for (int i = has_system ? 1 : 0; i < n_msgs; ++i) {
        const char *role = msgs[i].role ? msgs[i].role : "user";
        if (strcmp(role, "tool") == 0) {
            sb_append_str(&sb, "<|im_start|>user\n<tool_response>\n");
            if (msgs[i].content) sb_append_str(&sb, msgs[i].content);
            sb_append_str(&sb, "\n</tool_response><|im_end|>\n");
        } else {
            sb_append_str(&sb, "<|im_start|>");
            sb_append_str(&sb, role);
            sb_append_str(&sb, "\n");
            if (msgs[i].content) sb_append_str(&sb, msgs[i].content);
            sb_append_str(&sb, "<|im_end|>\n");
        }
    }

    sb_append_str(&sb, "<|im_start|>assistant\n");
    if (starts_in_think) {
        sb_append_str(&sb, "<think>\n");
    } else {
        sb_append_str(&sb, "<think>\n</think>\n");
    }

    return sb.data;
}

//-----------------------------------------------------------------------------
// Incremental Streaming Tag Parser (<think>...</think> & <tool_call>...</tool_call>)
//-----------------------------------------------------------------------------
enum {
    SP_CONTENT   = 0,
    SP_THINK     = 1,
    SP_TOOL_CALL = 2
};

static void sp_emit_tool_call(q4_stream_parser_t *p) {
    if (!p->tool_buf || p->tool_len == 0 || !p->cb) return;
    p->tool_buf[p->tool_len] = '\0';

    // Extract "name": "..." and "arguments": {...}
    char name[128] = "unknown_tool";
    const char *np = strstr(p->tool_buf, "\"name\"");
    if (np) {
        const char *col = strchr(np, ':');
        if (col) {
            const char *sp = col + 1;
            parse_json_string(&sp, name, sizeof(name));
        }
    }

    const char *args_start = "{}";
    char *args_copy = NULL;
    const char *ap = strstr(p->tool_buf, "\"arguments\"");
    if (ap) {
        const char *col = strchr(ap, ':');
        if (col) {
            const char *v = skip_ws(col + 1);
            if (*v == '{' || *v == '[') {
                char open_c = *v, close_c = (*v == '{') ? '}' : ']';
                int depth = 0, in_str = 0;
                const char *q = v;
                while (*q) {
                    if (*q == '"' && (q == v || q[-1] != '\\')) in_str = !in_str;
                    else if (!in_str) {
                        if (*q == open_c) depth++;
                        else if (*q == close_c) {
                            depth--;
                            if (depth == 0) { ++q; break; }
                        }
                    }
                    ++q;
                }
                size_t alen = (size_t)(q - v);
                args_copy = (char *)malloc(alen + 1);
                if (args_copy) {
                    memcpy(args_copy, v, alen);
                    args_copy[alen] = '\0';
                    args_start = args_copy;
                }
            }
        }
    }

    p->cb(p->user_ctx, Q4_CHUNK_TOOL_CALL, name, strlen(name), args_start, p->tool_count++);
    free(args_copy);
    p->tool_len = 0;
}

static void sp_append_tool(q4_stream_parser_t *p, const char *s, size_t n) {
    if (n == 0) return;
    if (p->tool_len + n + 1 > p->tool_cap) {
        size_t nc = (p->tool_cap == 0) ? 512 : p->tool_cap * 2;
        while (nc < p->tool_len + n + 1) nc *= 2;
        char *nb = (char *)realloc(p->tool_buf, nc);
        if (!nb) return;
        p->tool_buf = nb;
        p->tool_cap = nc;
    }
    memcpy(p->tool_buf + p->tool_len, s, n);
    p->tool_len += n;
}

static size_t max_tag_prefix_overlap(const char *s, size_t len, const char *tag) {
    size_t tlen = strlen(tag);
    size_t max_k = (len < tlen - 1) ? len : (tlen - 1);
    for (size_t k = max_k; k > 0; --k) {
        if (memcmp(s + len - k, tag, k) == 0) return k;
    }
    return 0;
}

static void sp_emit_text(q4_stream_parser_t *p, const char *s, size_t n) {
    if (n == 0) return;
    if (p->state == SP_TOOL_CALL) {
        sp_append_tool(p, s, n);
    } else if (p->cb) {
        q4_chunk_kind_t kind = (p->state == SP_THINK) ? Q4_CHUNK_REASONING : Q4_CHUNK_CONTENT;
        p->cb(p->user_ctx, kind, s, n, NULL, 0);
    }
}

void stream_parser_init(q4_stream_parser_t *p, int start_in_think, q4_stream_cb_t cb, void *user_ctx) {
    memset(p, 0, sizeof(*p));
    p->state    = start_in_think ? SP_THINK : SP_CONTENT;
    p->cb       = cb;
    p->user_ctx = user_ctx;
}

void stream_parser_feed(q4_stream_parser_t *p, const char *data, size_t len) {
    if (!p || !data || len == 0) return;

    size_t total = p->pending_len + len;
    char stack_buf[512];
    char *work = (total + 1 <= sizeof(stack_buf)) ? stack_buf : (char *)malloc(total + 1);
    if (!work) return;

    memcpy(work, p->pending, p->pending_len);
    memcpy(work + p->pending_len, data, len);
    work[total] = '\0';
    p->pending_len = 0;

    size_t pos = 0;
    while (pos < total) {
        const char *rem = work + pos;
        size_t rem_len  = total - pos;

        const char *target_tag = NULL;
        const char *alt_tag    = NULL;
        if (p->state == SP_THINK)          target_tag = "</think>";
        else if (p->state == SP_TOOL_CALL) target_tag = "</tool_call>";
        else {
            target_tag = "<tool_call>";
            alt_tag    = "<think>";
        }

        const char *hit1 = strstr(rem, target_tag);
        const char *hit2 = alt_tag ? strstr(rem, alt_tag) : NULL;
        const char *hit  = NULL;
        const char *hit_tag = NULL;
        if (hit1 && (!hit2 || hit1 <= hit2)) { hit = hit1; hit_tag = target_tag; }
        else if (hit2)                       { hit = hit2; hit_tag = alt_tag; }

        if (hit) {
            size_t before = (size_t)(hit - rem);
            sp_emit_text(p, rem, before);
            pos += before + strlen(hit_tag);

            if (strcmp(hit_tag, "</think>") == 0) {
                p->state = SP_CONTENT;
            } else if (strcmp(hit_tag, "<think>") == 0) {
                p->state = SP_THINK;
            } else if (strcmp(hit_tag, "<tool_call>") == 0) {
                p->state = SP_TOOL_CALL;
                p->tool_len = 0;
            } else if (strcmp(hit_tag, "</tool_call>") == 0) {
                sp_emit_tool_call(p);
                p->state = SP_CONTENT;
            }
        } else {
            size_t hold = max_tag_prefix_overlap(rem, rem_len, target_tag);
            if (alt_tag) {
                size_t hold2 = max_tag_prefix_overlap(rem, rem_len, alt_tag);
                if (hold2 > hold) hold = hold2;
            }
            size_t safe = rem_len - hold;
            sp_emit_text(p, rem, safe);
            if (hold > 0 && hold < sizeof(p->pending)) {
                memcpy(p->pending, rem + safe, hold);
                p->pending_len = hold;
            }
            pos = total;
        }
    }

    if (work != stack_buf) free(work);
}

void stream_parser_finish(q4_stream_parser_t *p) {
    if (!p) return;
    if (p->pending_len > 0) {
        sp_emit_text(p, p->pending, p->pending_len);
        p->pending_len = 0;
    }
    if (p->state == SP_TOOL_CALL && p->tool_len > 0) {
        sp_emit_tool_call(p);
    }
}

void stream_parser_free(q4_stream_parser_t *p) {
    if (!p) return;
    free(p->tool_buf);
    p->tool_buf = NULL;
    p->tool_len = 0;
    p->tool_cap = 0;
}

//-----------------------------------------------------------------------------
// Deterministic Unit Self-Test for Split <think> & <tool_call> Fragments
//-----------------------------------------------------------------------------
typedef struct {
    strbuf_t reasoning;
    strbuf_t content;
    char     tool_name[128];
    char     tool_args[256];
    int      tool_calls;
} test_acc_t;

static void test_stream_cb(
    void *vctx, q4_chunk_kind_t kind, const char *text, size_t len,
    const char *args_json, int tool_idx)
{
    (void)tool_idx;
    test_acc_t *a = (test_acc_t *)vctx;
    if (kind == Q4_CHUNK_REASONING) {
        sb_append(&a->reasoning, text, len);
    } else if (kind == Q4_CHUNK_CONTENT) {
        sb_append(&a->content, text, len);
    } else if (kind == Q4_CHUNK_TOOL_CALL) {
        snprintf(a->tool_name, sizeof(a->tool_name), "%.*s", (int)len, text);
        snprintf(a->tool_args, sizeof(a->tool_args), "%s", args_json ? args_json : "{}");
        a->tool_calls++;
    }
}

int tokenizer_run_stream_self_test(void) {
    static const char *const kFrags[] = {
        "Let me check ", "the spec.", "</th", "ink>",
        "Reading file now.", "<to", "ol_ca", "ll>\n",
        "{\"name\": \"read_", "file\", \"arguments\": {\"path\": \"spec.md\", \"lines\": 75}}",
        "\n</tool", "_call>"
    };
    test_acc_t acc;
    memset(&acc, 0, sizeof(acc));

    q4_stream_parser_t sp;
    stream_parser_init(&sp, 1 /* start_in_think */, test_stream_cb, &acc);
    for (size_t i = 0; i < sizeof(kFrags) / sizeof(kFrags[0]); ++i) {
        stream_parser_feed(&sp, kFrags[i], strlen(kFrags[i]));
    }
    stream_parser_finish(&sp);
    stream_parser_free(&sp);

    int ok_r = (acc.reasoning.data && strcmp(acc.reasoning.data, "Let me check the spec.") == 0);
    int ok_c = (acc.content.data && strcmp(acc.content.data, "Reading file now.") == 0);
    int ok_t = (acc.tool_calls == 1 &&
                strcmp(acc.tool_name, "read_file") == 0 &&
                strcmp(acc.tool_args, "{\"path\": \"spec.md\", \"lines\": 75}") == 0);

    printf("[test] Stream Parser Split-Tag Unit Test:\n");
    printf("[test]   reasoning : \"%s\" -> %s\n", acc.reasoning.data ? acc.reasoning.data : "", ok_r ? "PASS" : "FAIL");
    printf("[test]   content   : \"%s\" -> %s\n", acc.content.data ? acc.content.data : "", ok_c ? "PASS" : "FAIL");
    printf("[test]   tool_call : name=\"%s\" args=%s (count=%d) -> %s\n",
           acc.tool_name, acc.tool_args, acc.tool_calls, ok_t ? "PASS" : "FAIL");

    free(acc.reasoning.data);
    free(acc.content.data);
    return (ok_r && ok_c && ok_t) ? 0 : -1;
}
