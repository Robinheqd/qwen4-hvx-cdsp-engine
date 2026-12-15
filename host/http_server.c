//=============================================================================
// http_server.c - Zero-dependency POSIX HTTP/1.1 + SSE server for S25 Ultra
// Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions
//=============================================================================

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "http_server.h"

#define MAX_REQ_BYTES    (4U * 1024U * 1024U)
#define MAX_CHAT_MSGS    128
#define MAX_STOP_SEQS    8

static volatile sig_atomic_t g_stop_server = 0;

static void handle_sigint(int sig) {
    (void)sig;
    g_stop_server = 1;
}

static double now_monotonic_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t read_vmrss_kb(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    uint64_t rss = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            rss = strtoull(line + 6, NULL, 10);
            break;
        }
    }
    fclose(f);
    return rss;
}

//-----------------------------------------------------------------------------
// Socket I/O & JSON Escaping Helpers
//-----------------------------------------------------------------------------
static int send_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

static int send_http_chunk(int fd, const char *data, size_t len) {
    if (len == 0) return 0;
    char hdr[32];
    int hlen = snprintf(hdr, sizeof(hdr), "%zx\r\n", len);
    if (send_all(fd, hdr, (size_t)hlen) != 0) return -1;
    if (send_all(fd, data, len) != 0) return -1;
    return send_all(fd, "\r\n", 2);
}

static void send_json_response(int fd, int status_code, const char *status_text, const char *json) {
    size_t jlen = strlen(json);
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n",
        status_code, status_text, jlen);
    send_all(fd, hdr, (size_t)hlen);
    send_all(fd, json, jlen);
}

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} jbuf_t;

static void jb_append(jbuf_t *jb, const char *s, size_t n) {
    if (n == 0) return;
    if (jb->len + n + 1 > jb->cap) {
        size_t nc = (jb->cap == 0) ? 512 : jb->cap * 2;
        while (nc < jb->len + n + 1) nc *= 2;
        char *p = (char *)realloc(jb->data, nc);
        if (!p) return;
        jb->data = p;
        jb->cap  = nc;
    }
    memcpy(jb->data + jb->len, s, n);
    jb->len += n;
    jb->data[jb->len] = '\0';
}

static void jb_append_str(jbuf_t *jb, const char *s) {
    if (s) jb_append(jb, s, strlen(s));
}

static void jb_append_escaped(jbuf_t *jb, const char *s, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"')       jb_append(jb, "\\\"", 2);
        else if (c == '\\') jb_append(jb, "\\\\", 2);
        else if (c == '\n') jb_append(jb, "\\n", 2);
        else if (c == '\r') jb_append(jb, "\\r", 2);
        else if (c == '\t') jb_append(jb, "\\t", 2);
        else if (c < 0x20U) {
            char esc[8];
            snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)c);
            jb_append(jb, esc, 6);
        } else if (c < 0x80U) {
            jb_append(jb, (const char *)&c, 1);
        } else if ((c & 0xE0U) == 0xC0U && i + 1 < len && (((unsigned char)s[i + 1] & 0xC0U) == 0x80U)) {
            jb_append(jb, s + i, 2);
            i += 1;
        } else if ((c & 0xF0U) == 0xE0U && i + 2 < len &&
                   (((unsigned char)s[i + 1] & 0xC0U) == 0x80U) &&
                   (((unsigned char)s[i + 2] & 0xC0U) == 0x80U)) {
            jb_append(jb, s + i, 3);
            i += 2;
        } else if ((c & 0xF8U) == 0xF0U && i + 3 < len &&
                   (((unsigned char)s[i + 1] & 0xC0U) == 0x80U) &&
                   (((unsigned char)s[i + 2] & 0xC0U) == 0x80U) &&
                   (((unsigned char)s[i + 3] & 0xC0U) == 0x80U)) {
            jb_append(jb, s + i, 4);
            i += 3;
        } else {
            char esc[8];
            snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)c);
            jb_append(jb, esc, 6);
        }
    }
}

//-----------------------------------------------------------------------------
// Minimal JSON Request Parser for POST /v1/chat/completions
//-----------------------------------------------------------------------------
static const char *j_skip_ws(const char *p) {
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    return p;
}

static const char *j_skip_value(const char *p) {
    p = j_skip_ws(p);
    if (*p == '"') {
        ++p;
        while (*p && *p != '"') {
            if (*p == '\\' && p[1]) p += 2;
            else ++p;
        }
        return (*p == '"') ? (p + 1) : p;
    }
    if (*p == '{' || *p == '[') {
        char oc = *p, cc = (*p == '{') ? '}' : ']';
        int depth = 0, in_s = 0;
        while (*p) {
            if (*p == '"' && (p[-1] != '\\')) in_s = !in_s;
            else if (!in_s) {
                if (*p == oc) depth++;
                else if (*p == cc) {
                    depth--;
                    if (depth == 0) return p + 1;
                }
            }
            ++p;
        }
        return p;
    }
    while (*p && *p != ',' && *p != '}' && *p != ']' && !isspace((unsigned char)*p)) ++p;
    return p;
}

static char *j_parse_string_alloc(const char **pp) {
    const char *p = j_skip_ws(*pp);
    if (*p != '"') return NULL;
    ++p;
    jbuf_t jb = {0};
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) {
            ++p;
            char c = *p++;
            if (c == 'n') c = '\n';
            else if (c == 'r') c = '\r';
            else if (c == 't') c = '\t';
            jb_append(&jb, &c, 1);
        } else {
            jb_append(&jb, p, 1);
            ++p;
        }
    }
    if (*p == '"') ++p;
    *pp = p;
    if (!jb.data) return strdup("");
    return jb.data;
}

typedef struct {
    q4_chat_msg_t msgs[MAX_CHAT_MSGS];
    int           n_msgs;
    char         *tools_raw;
    char         *reasoning_effort;
    int           stream;
    int           max_tokens;
    float         temperature;
    float         top_p;
    int           top_k;
    float         rep_penalty;
    int           enable_thinking;
    int           thinking_budget;
    int           speculative;
    uint64_t      seed;
    char         *stop_seqs[MAX_STOP_SEQS];
    int           n_stops;
} chat_req_t;

static void chat_req_free(chat_req_t *r) {
    for (int i = 0; i < r->n_msgs; ++i) {
        free((void *)r->msgs[i].role);
        free((void *)r->msgs[i].content);
    }
    free(r->tools_raw);
    free(r->reasoning_effort);
    for (int i = 0; i < r->n_stops; ++i) free(r->stop_seqs[i]);
    memset(r, 0, sizeof(*r));
}

static int parse_chat_request(const char *body, chat_req_t *req) {
    memset(req, 0, sizeof(*req));
    req->max_tokens      = 256;
    req->temperature     = 0.0f;
    req->top_p           = 0.95f;
    req->top_k           = 40;
    req->rep_penalty     = 1.08f;
    req->enable_thinking = 1;
    req->thinking_budget = -1;
    req->speculative     = 0;
    req->seed            = (uint64_t)time(NULL) ^ 0x9E3779B97F4A7C15ULL;

    const char *p = j_skip_ws(body);
    if (*p != '{') return -1;
    ++p;

    while (*p) {
        p = j_skip_ws(p);
        if (*p == '}') break;
        if (*p == ',') { ++p; continue; }

        char *key = j_parse_string_alloc(&p);
        if (!key) break;
        p = j_skip_ws(p);
        if (*p == ':') ++p;
        p = j_skip_ws(p);

        if (strcmp(key, "stream") == 0) {
            req->stream = (strncmp(p, "true", 4) == 0) ? 1 : 0;
            p = j_skip_value(p);
        } else if (strcmp(key, "max_tokens") == 0 || strcmp(key, "max_completion_tokens") == 0) {
            req->max_tokens = (int)strtol(p, NULL, 10);
            if (req->max_tokens < 1) req->max_tokens = 1;
            p = j_skip_value(p);
        } else if (strcmp(key, "temperature") == 0) {
            req->temperature = strtof(p, NULL);
            p = j_skip_value(p);
        } else if (strcmp(key, "top_p") == 0) {
            req->top_p = strtof(p, NULL);
            p = j_skip_value(p);
        } else if (strcmp(key, "top_k") == 0) {
            req->top_k = (int)strtol(p, NULL, 10);
            p = j_skip_value(p);
        } else if (strcmp(key, "repetition_penalty") == 0) {
            req->rep_penalty = strtof(p, NULL);
            p = j_skip_value(p);
        } else if (strcmp(key, "enable_thinking") == 0) {
            req->enable_thinking = (strncmp(p, "false", 5) == 0 || *p == '0') ? 0 : 1;
            p = j_skip_value(p);
        } else if (strcmp(key, "thinking_budget") == 0) {
            req->thinking_budget = (int)strtol(p, NULL, 10);
            p = j_skip_value(p);
        } else if (strcmp(key, "speculative") == 0) {
            req->speculative = (strncmp(p, "false", 5) == 0 || *p == '0') ? 0 : 1;
            p = j_skip_value(p);
        } else if (strcmp(key, "seed") == 0) {
            req->seed = strtoull(p, NULL, 10);
            p = j_skip_value(p);
        } else if (strcmp(key, "reasoning_effort") == 0 && *p == '"') {
            free(req->reasoning_effort);
            req->reasoning_effort = j_parse_string_alloc(&p);
        } else if (strcmp(key, "tools") == 0 && *p == '[') {
            const char *end = j_skip_value(p);
            size_t tlen = (size_t)(end - p);
            free(req->tools_raw);
            req->tools_raw = (char *)malloc(tlen + 1);
            if (req->tools_raw) {
                memcpy(req->tools_raw, p, tlen);
                req->tools_raw[tlen] = '\0';
            }
            p = end;
        } else if (strcmp(key, "stop") == 0) {
            if (*p == '"' && req->n_stops < MAX_STOP_SEQS) {
                req->stop_seqs[req->n_stops++] = j_parse_string_alloc(&p);
            } else if (*p == '[') {
                ++p;
                while (*p) {
                    p = j_skip_ws(p);
                    if (*p == ']') { ++p; break; }
                    if (*p == ',') { ++p; continue; }
                    if (*p == '"' && req->n_stops < MAX_STOP_SEQS) {
                        req->stop_seqs[req->n_stops++] = j_parse_string_alloc(&p);
                    } else {
                        p = j_skip_value(p);
                    }
                }
            } else {
                p = j_skip_value(p);
            }
        } else if (strcmp(key, "messages") == 0 && *p == '[') {
            ++p;
            while (*p) {
                p = j_skip_ws(p);
                if (*p == ']') { ++p; break; }
                if (*p == ',') { ++p; continue; }
                if (*p == '{' && req->n_msgs < MAX_CHAT_MSGS) {
                    ++p;
                    char *role = NULL, *content = NULL;
                    while (*p) {
                        p = j_skip_ws(p);
                        if (*p == '}') { ++p; break; }
                        if (*p == ',') { ++p; continue; }
                        char *mk = j_parse_string_alloc(&p);
                        if (!mk) break;
                        p = j_skip_ws(p);
                        if (*p == ':') ++p;
                        p = j_skip_ws(p);
                        if (strcmp(mk, "role") == 0 && *p == '"') {
                            free(role); role = j_parse_string_alloc(&p);
                        } else if (strcmp(mk, "content") == 0 && *p == '"') {
                            free(content); content = j_parse_string_alloc(&p);
                        } else {
                            p = j_skip_value(p);
                        }
                        free(mk);
                    }
                    req->msgs[req->n_msgs].role    = role ? role : strdup("user");
                    req->msgs[req->n_msgs].content = content ? content : strdup("");
                    req->n_msgs++;
                } else {
                    p = j_skip_value(p);
                }
            }
        } else {
            p = j_skip_value(p);
        }
        free(key);
    }

    return (req->n_msgs > 0) ? 0 : -2;
}

//-----------------------------------------------------------------------------
// Sampling Pipeline (repetition_penalty + temperature + top_k + top_p)
//-----------------------------------------------------------------------------
static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = (*s == 0) ? 0x2545F4914F6CDD1DULL : *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

typedef struct {
    int   id;
    float val;
} tok_prob_t;

static int cmp_tok_prob_desc(const void *a, const void *b) {
    float va = ((const tok_prob_t *)a)->val;
    float vb = ((const tok_prob_t *)b)->val;
    return (vb > va) - (vb < va);
}

static int sample_next_token(
    float        *logits,
    int           vocab,
    const int    *recent_ids,
    int           n_recent,
    float         temperature,
    float         top_p,
    int           top_k,
    float         rep_penalty,
    uint64_t     *rng_state)
{
    if (rep_penalty > 1.0f && recent_ids && n_recent > 0) {
        int start = (n_recent > 64) ? (n_recent - 64) : 0;
        int seen[64];
        int n_seen = 0;
        for (int i = start; i < n_recent; ++i) {
            int id = recent_ids[i];
            if (id < 0 || id >= vocab) continue;
            // Deduplicate so each unique token in the window is penalized AT MOST ONCE
            int dup = 0;
            for (int j = 0; j < n_seen; ++j) {
                if (seen[j] == id) { dup = 1; break; }
            }
            if (dup) continue;
            seen[n_seen++] = id;
            if (logits[id] > 0.0f) logits[id] /= rep_penalty;
            else                   logits[id] *= rep_penalty;
        }
    }

    if (temperature <= 1e-5f) {
        return forward_argmax(logits, vocab);
    }

    int k = (top_k > 0 && top_k < vocab) ? top_k : 64;
    if (k > 256) k = 256;

    tok_prob_t top[256];
    int n_top = 0;
    float min_top = -1e30f;
    int min_idx = 0;

    for (int i = 0; i < vocab; ++i) {
        float v = logits[i] / temperature;
        if (n_top < k) {
            top[n_top].id  = i;
            top[n_top].val = v;
            if (n_top == 0 || v < min_top) { min_top = v; min_idx = n_top; }
            n_top++;
        } else if (v > min_top) {
            top[min_idx].id  = i;
            top[min_idx].val = v;
            min_top = top[0].val;
            min_idx = 0;
            for (int j = 1; j < n_top; ++j) {
                if (top[j].val < min_top) { min_top = top[j].val; min_idx = j; }
            }
        }
    }

    qsort(top, (size_t)n_top, sizeof(tok_prob_t), cmp_tok_prob_desc);

    float max_v = top[0].val;
    float sum_p = 0.0f;
    for (int i = 0; i < n_top; ++i) {
        top[i].val = expf(top[i].val - max_v);
        sum_p += top[i].val;
    }

    // Nucleus (top_p) truncation
    float cum = 0.0f;
    int cut = n_top;
    float thresh = top_p * sum_p;
    for (int i = 0; i < n_top; ++i) {
        cum += top[i].val;
        if (cum >= thresh) { cut = i + 1; break; }
    }

    double u = (double)(xorshift64(rng_state) >> 11) * (1.0 / 9007199254740992.0);
    float r = (float)(u * (double)cum);
    float acc = 0.0f;
    for (int i = 0; i < cut; ++i) {
        acc += top[i].val;
        if (acc >= r) return top[i].id;
    }
    return top[0].id;
}

static int build_filtered_dist(
    float *logits,
    int vocab,
    const int *recent_ids,
    int n_recent,
    float temperature,
    float top_p,
    int top_k,
    float rep_penalty,
    tok_prob_t *out_top)
{
    if (rep_penalty > 1.0001f && recent_ids && n_recent > 0) {
        int start = (n_recent > 64) ? (n_recent - 64) : 0;
        int seen[64];
        int n_seen = 0;
        for (int i = start; i < n_recent; ++i) {
            int id = recent_ids[i];
            if (id < 0 || id >= vocab) continue;
            int dup = 0;
            for (int j = 0; j < n_seen; ++j) {
                if (seen[j] == id) { dup = 1; break; }
            }
            if (dup) continue;
            seen[n_seen++] = id;
            if (logits[id] > 0.0f) logits[id] /= rep_penalty;
            else                   logits[id] *= rep_penalty;
        }
    }

    if (temperature <= 1e-5f) {
        out_top[0].id  = forward_argmax(logits, vocab);
        out_top[0].val = 1.0f;
        return 1;
    }

    int k = (top_k > 0 && top_k < vocab) ? top_k : 64;
    if (k > 256) k = 256;

    int n_top = 0;
    float min_top = -1e30f;
    int min_idx = 0;
    for (int i = 0; i < vocab; ++i) {
        float v = logits[i] / temperature;
        if (n_top < k) {
            out_top[n_top].id  = i;
            out_top[n_top].val = v;
            if (n_top == 0 || v < min_top) { min_top = v; min_idx = n_top; }
            n_top++;
        } else if (v > min_top) {
            out_top[min_idx].id  = i;
            out_top[min_idx].val = v;
            min_top = out_top[0].val;
            min_idx = 0;
            for (int j = 1; j < n_top; ++j) {
                if (out_top[j].val < min_top) { min_top = out_top[j].val; min_idx = j; }
            }
        }
    }

    qsort(out_top, (size_t)n_top, sizeof(tok_prob_t), cmp_tok_prob_desc);

    float max_v = out_top[0].val;
    float sum_p = 0.0f;
    for (int i = 0; i < n_top; ++i) {
        out_top[i].val = expf(out_top[i].val - max_v);
        sum_p += out_top[i].val;
    }

    float cum = 0.0f;
    int cut = n_top;
    float thresh = top_p * sum_p;
    for (int i = 0; i < n_top; ++i) {
        cum += out_top[i].val;
        if (cum >= thresh) { cut = i + 1; break; }
    }
    float inv_cum = (cum > 0.0f) ? (1.0f / cum) : 1.0f;
    for (int i = 0; i < cut; ++i) out_top[i].val *= inv_cum;
    return cut;
}

static inline float dist_prob_of(const tok_prob_t *dist, int n, int tok_id) {
    for (int i = 0; i < n; ++i) {
        if (dist[i].id == tok_id) return dist[i].val;
    }
    return 0.0f;
}

static int sample_from_dist(const tok_prob_t *dist, int n, uint64_t *rng_state) {
    if (n <= 1) return dist[0].id;
    double u = (double)(xorshift64(rng_state) >> 11) * (1.0 / 9007199254740992.0);
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) {
        acc += dist[i].val;
        if (acc >= (float)u) return dist[i].id;
    }
    return dist[0].id;
}

static int sample_residual_dist(
    const tok_prob_t *p_dist, int np,
    const tok_prob_t *q_dist, int nq,
    uint64_t *rng_state)
{
    tok_prob_t diff[256];
    float sum = 0.0f;
    int nd = 0;
    for (int i = 0; i < np; ++i) {
        float qp = dist_prob_of(q_dist, nq, p_dist[i].id);
        float d  = p_dist[i].val - qp;
        if (d > 0.0f) {
            diff[nd].id  = p_dist[i].id;
            diff[nd].val = d;
            sum += d;
            nd++;
        }
    }
    if (nd == 0 || sum <= 0.0f) return p_dist[0].id;
    float inv = 1.0f / sum;
    for (int i = 0; i < nd; ++i) diff[i].val *= inv;
    return sample_from_dist(diff, nd, rng_state);
}

// 0-ms host-side Suffix / N-Gram Prompt-Lookup Drafter (matches longest 4/3/2-gram in history)
static int ngram_lookup_draft(const int *history, int hist_len, int k_max, int *out_draft) {
    if (!history || hist_len < 3 || k_max <= 0) return 0;
    for (int n = 4; n >= 2; --n) {
        if (hist_len < n + 1) continue;
        // Search backward for most recent match of suffix history[hist_len - n .. hist_len - 1]
        for (int pos = hist_len - n - 1; pos >= 0; --pos) {
            int match = 1;
            for (int j = 0; j < n; ++j) {
                if (history[pos + j] != history[hist_len - n + j]) {
                    match = 0;
                    break;
                }
            }
            if (match) {
                int avail = hist_len - (pos + n);
                int k = (avail < k_max) ? avail : k_max;
                if (k > 0) {
                    for (int i = 0; i < k; ++i) out_draft[i] = history[pos + n + i];
                    return k;
                }
            }
        }
    }
    return 0;
}

//-----------------------------------------------------------------------------
// SSE & Buffered Generation Callbacks
//-----------------------------------------------------------------------------
typedef struct {
    int         client_fd;
    int         stream;
    const char *req_id;
    const char *model_id;
    long        created;
    int         has_tool_calls;

    // Non-streaming accumulators
    jbuf_t      reasoning;
    jbuf_t      content;
    jbuf_t      tool_calls_json;
} gen_sink_t;

static void gen_stream_cb(
    void *vctx, q4_chunk_kind_t kind, const char *text, size_t len,
    const char *tool_args_json, int tool_idx)
{
    gen_sink_t *s = (gen_sink_t *)vctx;
    if (kind == Q4_CHUNK_TOOL_CALL) {
        s->has_tool_calls = 1;
    }

    if (s->stream) {
        jbuf_t ev = {0};
        char prefix[256];
        snprintf(prefix, sizeof(prefix),
            "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
            "\"created\":%ld,\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{",
            s->req_id, s->created, s->model_id);
        jb_append_str(&ev, prefix);

        if (kind == Q4_CHUNK_REASONING) {
            jb_append_str(&ev, "\"reasoning_content\":\"");
            jb_append_escaped(&ev, text, len);
            jb_append_str(&ev, "\"");
        } else if (kind == Q4_CHUNK_CONTENT) {
            jb_append_str(&ev, "\"content\":\"");
            jb_append_escaped(&ev, text, len);
            jb_append_str(&ev, "\"");
        } else if (kind == Q4_CHUNK_TOOL_CALL) {
            char tc_hdr[256];
            snprintf(tc_hdr, sizeof(tc_hdr),
                "\"tool_calls\":[{\"index\":%d,\"id\":\"call_%d\",\"type\":\"function\","
                "\"function\":{\"name\":\"%.*s\",\"arguments\":\"",
                tool_idx, tool_idx, (int)len, text);
            jb_append_str(&ev, tc_hdr);
            jb_append_escaped(&ev, tool_args_json ? tool_args_json : "{}",
                              tool_args_json ? strlen(tool_args_json) : 2);
            jb_append_str(&ev, "\"}}]");
        }

        jb_append_str(&ev, "},\"finish_reason\":null}]}\n\n");
        send_http_chunk(s->client_fd, ev.data, ev.len);
        free(ev.data);
    } else {
        if (kind == Q4_CHUNK_REASONING) {
            jb_append(&s->reasoning, text, len);
        } else if (kind == Q4_CHUNK_CONTENT) {
            jb_append(&s->content, text, len);
        } else if (kind == Q4_CHUNK_TOOL_CALL) {
            if (s->tool_calls_json.len > 0) jb_append_str(&s->tool_calls_json, ",");
            char tc_hdr[256];
            snprintf(tc_hdr, sizeof(tc_hdr),
                "{\"id\":\"call_%d\",\"type\":\"function\",\"function\":{\"name\":\"%.*s\",\"arguments\":\"",
                tool_idx, (int)len, text);
            jb_append_str(&s->tool_calls_json, tc_hdr);
            jb_append_escaped(&s->tool_calls_json, tool_args_json ? tool_args_json : "{}",
                              tool_args_json ? strlen(tool_args_json) : 2);
            jb_append_str(&s->tool_calls_json, "\"}}");
        }
    }
}

//-----------------------------------------------------------------------------
// Prefix Cache & Chat Completions Handler
//-----------------------------------------------------------------------------
typedef struct {
    int *tokens;
    int  len;
    int  cap;
} prefix_cache_t;

static void handle_chat_completions(
    int client_fd,
    const char *body,
    const q4_server_cfg_t *cfg,
    prefix_cache_t *pcache,
    float *logits_buf)
{
    chat_req_t req;
    if (parse_chat_request(body, &req) != 0) {
        send_json_response(client_fd, 400, "Bad Request",
                           "{\"error\":{\"message\":\"Invalid chat/completions JSON\"}}");
        return;
    }

    int think_budget = 1024, starts_in_think = 1;
    const char *eff_arg = (!req.enable_thinking || req.thinking_budget == 0)
                          ? "none" : req.reasoning_effort;
    char *prompt_str = tokenizer_format_chat(req.msgs, req.n_msgs, req.tools_raw,
                                             eff_arg, &think_budget, &starts_in_think);
    if (req.thinking_budget > 0 && req.enable_thinking) {
        think_budget = req.thinking_budget;
    }
    if (!prompt_str) {
        chat_req_free(&req);
        send_json_response(client_fd, 500, "Internal Server Error",
                           "{\"error\":{\"message\":\"Failed to format chat prompt\"}}");
        return;
    }

    const int max_ctx = (cfg->max_ctx < (int)cfg->fctx->model->hdr.max_ctx_len)
                        ? cfg->max_ctx : (int)cfg->fctx->model->hdr.max_ctx_len;
    int *prompt_ids = (int *)malloc((size_t)max_ctx * sizeof(int));
    if (!prompt_ids) {
        free(prompt_str);
        chat_req_free(&req);
        send_json_response(client_fd, 500, "Internal Server Error", "{\"error\":\"oom\"}");
        return;
    }

    int n_prompt = tokenizer_encode(cfg->tok, prompt_str, prompt_ids, max_ctx - 2);
    free(prompt_str);
    if (n_prompt <= 0) {
        prompt_ids[0] = 1;
        n_prompt = 1;
    }

    // Prefix cache reuse: valid if new prompt strictly extends cached prefix
    int start_pos = 0;
    if (pcache->len > 0 && n_prompt >= pcache->len &&
        memcmp(prompt_ids, pcache->tokens, (size_t)pcache->len * sizeof(int)) == 0) {
        start_pos = pcache->len;
    } else {
        forward_reset(cfg->fctx);
        pcache->len = 0;
        start_pos   = 0;
    }

    // For streaming requests, flush HTTP 200 OK + SSE headers immediately before prefill
    char req_id[48];
    long created = (long)time(NULL);
    snprintf(req_id, sizeof(req_id), "chatcmpl-%ld", created);

    if (req.stream) {
        const char *sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "X-Accel-Buffering: no\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Transfer-Encoding: chunked\r\n"
            "Connection: close\r\n\r\n";
        send_all(client_fd, sse_hdr, strlen(sse_hdr));
        send_http_chunk(client_fd, ": connected\n\n", 13);
    }

    const int vocab = (int)cfg->fctx->model->hdr.vocab_size;
    int use_spec = (req.speculative && cfg->fctx->model->hdr.n_layers > 4U &&
                    cfg->fctx->model->hdr.n_active_experts >= 4U && req.max_tokens >= 2);

    double t_prefill0 = now_monotonic_s();
    // Use fast single-invoke doorbell M=1 prefill for both modes (faster than M=4 on 256-expert MoE
    // and initializes mtp_last_main_hc cleanly on the final prompt token)
    for (int p = start_pos; p < n_prompt; ++p) {
        if (forward_step(cfg->fctx, prompt_ids[p], p, logits_buf, NULL) != 0) {
            free(prompt_ids);
            chat_req_free(&req);
            if (!req.stream) {
                send_json_response(client_fd, 500, "Internal Server Error", "{\"error\":\"dsp_prefill_failed\"}");
            } else {
                send_http_chunk(client_fd, "data: [DONE]\n\n", 14);
                send_all(client_fd, "0\r\n\r\n", 5);
            }
            return;
        }
    }
    double prefill_s = now_monotonic_s() - t_prefill0;

    gen_sink_t sink;
    memset(&sink, 0, sizeof(sink));
    sink.client_fd = client_fd;
    sink.stream    = req.stream;
    sink.req_id    = req_id;
    sink.model_id  = cfg->model_id ? cfg->model_id : "qwen4-35b-a3b";
    sink.created   = created;

    q4_stream_parser_t sp;
    stream_parser_init(&sp, starts_in_think, gen_stream_cb, &sink);

    int *history = (int *)malloc((size_t)(n_prompt + req.max_tokens + 16) * sizeof(int));
    memcpy(history, prompt_ids, (size_t)n_prompt * sizeof(int));
    int total_pos = n_prompt;

    const char *finish_reason = "length";
    int n_gen = 0;
    int think_tokens = 0;
    double t_dec0 = now_monotonic_s();
    double sum_pread_us = 0.0, sum_sync_us = 0.0, sum_layers_us = 0.0, sum_lm_us = 0.0;
    double sum_hc_us = 0.0, sum_attn_us = 0.0, sum_sh_us = 0.0, sum_rt_us = 0.0;
    double sum_dn_p_us = 0.0, sum_dn_s_us = 0.0, sum_gqa_us = 0.0;
    double sum_rpc_us = 0.0;
    long   sum_lru_hits = 0, sum_lru_misses = 0;
    uint64_t sum_fallbacks = 0;
    int    stat_steps = 0;

    // Speculative decoding telemetry
    int    spec_draft_total = 0;
    int    spec_draft_acc   = 0;
    int    spec_rounds      = 0;
    double sum_draft_ms     = 0.0;
    double sum_verify_ms    = 0.0;
    double sum_rb_ms        = 0.0;

    if (!use_spec) {
        for (int step = 0; step < req.max_tokens && total_pos < max_ctx - 2; ++step) {
            int next_id = sample_next_token(logits_buf, vocab, history, total_pos,
                                            req.temperature, req.top_p, req.top_k,
                                            req.rep_penalty, &req.seed);

            if (sp.state == 1 && think_budget > 0 && think_tokens >= think_budget &&
                cfg->tok->id_think_close >= 0) {
                next_id = cfg->tok->id_think_close;
            }
            if (sp.state == 1) think_tokens++;

            if (next_id == cfg->tok->id_im_end || next_id == cfg->tok->id_eos) {
                finish_reason = sink.has_tool_calls ? "tool_calls" : "stop";
                break;
            }

            char piece[256];
            size_t plen = tokenizer_decode_piece(cfg->tok, next_id, piece, sizeof(piece));
            if (plen > 0) {
                stream_parser_feed(&sp, piece, plen);
            }

            history[total_pos] = next_id;
            n_gen++;

            q4_step_stats_t st;
            if (forward_step(cfg->fctx, next_id, total_pos, logits_buf, &st) != 0) {
                break;
            }
            sum_pread_us   += st.ufs_pread_us;
            sum_sync_us    += st.sync_cache_us;
            sum_layers_us  += (double)st.dsp_layers_us;
            sum_lm_us      += (double)st.dsp_lm_head_us;
            sum_hc_us      += (double)st.dsp_hc_us;
            sum_attn_us    += (double)st.dsp_attn_us;
            sum_dn_p_us    += (double)st.dsp_dn_proj_us;
            sum_dn_s_us    += (double)st.dsp_dn_state_us;
            sum_gqa_us     += (double)st.dsp_gqa_us;
            sum_sh_us      += (double)st.dsp_moe_shared_us;
            sum_rt_us      += (double)st.dsp_moe_routed_us;
            sum_rpc_us     += st.rpc_overhead_us;
            sum_lru_hits   += st.lru_hits;
            sum_lru_misses += st.lru_misses;
            sum_fallbacks  += st.dsp_scalar_fallbacks;
            stat_steps++;
            total_pos++;
        }
    } else {
        // Native 1-Layer MTP Drafter (mtp.q4bin, K=2 or K=3 via Q4_MTP_K) with 0-ms n-gram fallback
        int use_mtp = forward_has_mtp(cfg->fctx);
        int K_DRAFT = 2;
        const char *env_mk = getenv("Q4_MTP_K");
        if (env_mk && env_mk[0] != '\0') {
            int kv = atoi(env_mk);
            if (kv >= 1 && kv <= 3) K_DRAFT = kv;
        }
        if (!use_mtp) K_DRAFT = 3;
        int curr_tok = sample_next_token(logits_buf, vocab, history, total_pos,
                                         req.temperature, req.top_p, req.top_k,
                                         req.rep_penalty, &req.seed);
        if (sp.state == 1 && think_budget > 0 && think_tokens >= think_budget &&
            cfg->tok->id_think_close >= 0) {
            curr_tok = cfg->tok->id_think_close;
        }

        int stop_gen = 0;
        if (curr_tok == cfg->tok->id_im_end || curr_tok == cfg->tok->id_eos) {
            finish_reason = sink.has_tool_calls ? "tool_calls" : "stop";
            stop_gen = 1;
        } else {
            if (sp.state == 1) think_tokens++;
            char piece[256];
            size_t plen = tokenizer_decode_piece(cfg->tok, curr_tok, piece, sizeof(piece));
            if (plen > 0) stream_parser_feed(&sp, piece, plen);
            history[total_pos] = curr_tok;
            n_gen++;
        }

        while (!stop_gen && n_gen < req.max_tokens && total_pos < max_ctx - 5) {
            int rem = req.max_tokens - n_gen;
            int k_want = (rem > K_DRAFT) ? K_DRAFT : (rem - 1);
            if (k_want < 0) k_want = 0;

            int draft_toks[3];
            double t_dr0 = now_monotonic_s();
            int k_act = 0;
            if (k_want > 0) {
                if (use_mtp) {
                    int prev_t = curr_tok;
                    for (int d = 0; d < k_want; ++d) {
                        double dms = 0.0;
                        if (forward_mtp_draft(cfg->fctx, prev_t, total_pos + d, d, logits_buf, &dms) != 0) {
                            break;
                        }
                        int dt = sample_next_token(logits_buf, vocab, history, total_pos + d,
                                                   req.temperature, req.top_p, req.top_k,
                                                   req.rep_penalty, &req.seed);
                        draft_toks[d] = dt;
                        history[total_pos + 1 + d] = dt;
                        prev_t = dt;
                        k_act++;
                        if (dt == cfg->tok->id_im_end || dt == cfg->tok->id_eos) break;
                    }
                } else {
                    k_act = ngram_lookup_draft(history, total_pos + 1, k_want, draft_toks);
                    for (int d = 0; d < k_act; ++d) {
                        if (draft_toks[d] == cfg->tok->id_im_end || draft_toks[d] == cfg->tok->id_eos) {
                            k_act = d + 1;
                            break;
                        }
                    }
                }
            }
            sum_draft_ms += (now_monotonic_s() - t_dr0) * 1e3;

            if (k_act == 0) {
                // Fast M=1 fallback (no n-gram match -> zero checkpoint/rollback overhead!)
                q4_step_stats_t st;
                if (forward_step(cfg->fctx, curr_tok, total_pos, logits_buf, &st) != 0) break;
                total_pos++;
                sum_pread_us   += st.ufs_pread_us;
                sum_sync_us    += st.sync_cache_us;
                sum_layers_us  += (double)st.dsp_layers_us;
                sum_lm_us      += (double)st.dsp_lm_head_us;
                sum_hc_us      += (double)st.dsp_hc_us;
                sum_attn_us    += (double)st.dsp_attn_us;
                sum_sh_us      += (double)st.dsp_moe_shared_us;
                sum_rt_us      += (double)st.dsp_moe_routed_us;
                sum_rpc_us     += st.rpc_overhead_us;
                sum_lru_hits   += st.lru_hits;
                sum_lru_misses += st.lru_misses;
                stat_steps++;

                int next_id = sample_next_token(logits_buf, vocab, history, total_pos,
                                                req.temperature, req.top_p, req.top_k,
                                                req.rep_penalty, &req.seed);
                if (sp.state == 1 && think_budget > 0 && think_tokens >= think_budget &&
                    cfg->tok->id_think_close >= 0) {
                    next_id = cfg->tok->id_think_close;
                }
                if (next_id == cfg->tok->id_im_end || next_id == cfg->tok->id_eos) {
                    finish_reason = sink.has_tool_calls ? "tool_calls" : "stop";
                    stop_gen = 1;
                    break;
                }
                if (sp.state == 1) think_tokens++;
                char piece[256];
                size_t plen = tokenizer_decode_piece(cfg->tok, next_id, piece, sizeof(piece));
                if (plen > 0) stream_parser_feed(&sp, piece, plen);
                history[total_pos] = next_id;
                curr_tok = next_id;
                n_gen++;
                continue;
            }

            // N-gram hit! Verify [curr_tok, draft_toks[0..k_act-1]] in one batched pass
            spec_rounds++;
            double t_rb0 = now_monotonic_s();
            if (forward_save_checkpoint(cfg->fctx) != 0) break;
            sum_rb_ms += (now_monotonic_s() - t_rb0) * 1e3;

            int batch_in[4];
            batch_in[0] = curr_tok;
            for (int d = 0; d < k_act; ++d) {
                batch_in[d + 1] = draft_toks[d];
                history[total_pos + 1 + d] = draft_toks[d];
            }
            int M = k_act + 1;

            double t_vf0 = now_monotonic_s();
            q4_step_stats_t vst;
            if (forward_batch(cfg->fctx, batch_in, M, total_pos, 8, logits_buf, &vst) != 0) {
                break;
            }
            sum_verify_ms  += (now_monotonic_s() - t_vf0) * 1e3;
            sum_pread_us   += vst.ufs_pread_us;
            sum_sync_us    += vst.sync_cache_us;
            sum_layers_us  += (double)vst.dsp_layers_us;
            sum_lm_us      += (double)vst.dsp_lm_head_us;
            sum_hc_us      += (double)vst.dsp_hc_us;
            sum_attn_us    += (double)vst.dsp_attn_us;
            sum_sh_us      += (double)vst.dsp_moe_shared_us;
            sum_rt_us      += (double)vst.dsp_moe_routed_us;
            sum_rpc_us     += vst.rpc_overhead_us;
            sum_lru_hits   += vst.lru_hits;
            sum_lru_misses += vst.lru_misses;
            stat_steps++;

            // Exact speculative verification for deterministic n-gram draft q(dt) = 1.0
            int accepted = 0;
            int out_toks[4];
            int n_out = 0;
            int rejected = 0;
            spec_draft_total += k_act;

            for (int i = 0; i < k_act; ++i) {
                tok_prob_t p_dist[256];
                int p_len = build_filtered_dist(logits_buf + (size_t)i * (size_t)vocab,
                                                vocab, history, total_pos + 1 + i,
                                                req.temperature, req.top_p, req.top_k,
                                                req.rep_penalty, p_dist);
                int dt = draft_toks[i];
                float pp = dist_prob_of(p_dist, p_len, dt);
                double u = (double)(xorshift64(&req.seed) >> 11) * (1.0 / 9007199254740992.0);
                int acc_i = (req.temperature <= 1e-5f) ? (p_dist[0].id == dt)
                                                       : ((float)u <= pp);
                if (acc_i) {
                    out_toks[n_out++] = dt;
                    accepted++;
                    spec_draft_acc++;
                } else {
                    tok_prob_t q_one[1] = {{ dt, 1.0f }};
                    int corr = (req.temperature <= 1e-5f)
                               ? p_dist[0].id
                               : sample_residual_dist(p_dist, p_len, q_one, 1, &req.seed);
                    out_toks[n_out++] = corr;
                    rejected = 1;
                    break;
                }
            }

            if (!rejected) {
                tok_prob_t b_dist[256];
                int b_len = build_filtered_dist(logits_buf + (size_t)k_act * (size_t)vocab,
                                                vocab, history, total_pos + 1 + k_act,
                                                req.temperature, req.top_p, req.top_k,
                                                req.rep_penalty, b_dist);
                out_toks[n_out++] = sample_from_dist(b_dist, b_len, &req.seed);
            }

            int keep_states = accepted + 1;
            if (keep_states < M) {
                double t_rb2 = now_monotonic_s();
                if (forward_restore_and_replay(cfg->fctx, keep_states) != 0) break;
                sum_rb_ms += (now_monotonic_s() - t_rb2) * 1e3;
            }
            total_pos += keep_states;

            for (int i = 0; i < n_out && n_gen < req.max_tokens; ++i) {
                int tid = out_toks[i];
                if (sp.state == 1 && think_budget > 0 && think_tokens >= think_budget &&
                    cfg->tok->id_think_close >= 0) {
                    tid = cfg->tok->id_think_close;
                }
                if (tid == cfg->tok->id_im_end || tid == cfg->tok->id_eos) {
                    finish_reason = sink.has_tool_calls ? "tool_calls" : "stop";
                    stop_gen = 1;
                    break;
                }
                if (sp.state == 1) think_tokens++;
                char piece[256];
                size_t plen = tokenizer_decode_piece(cfg->tok, tid, piece, sizeof(piece));
                if (plen > 0) stream_parser_feed(&sp, piece, plen);
                history[total_pos - keep_states + 1 + i] = tid;
                curr_tok = tid;
                n_gen++;
            }
        }
    }

    stream_parser_finish(&sp);
    stream_parser_free(&sp);
    if (sink.has_tool_calls) finish_reason = "tool_calls";

    double dec_s = now_monotonic_s() - t_dec0;
    double dec_tps = (dec_s > 0.0 && n_gen > 0) ? ((double)n_gen / dec_s) : 0.0;
    double pre_tps = (prefill_s > 0.0 && (n_prompt - start_pos) > 0)
                     ? ((double)(n_prompt - start_pos) / prefill_s) : 0.0;
    double accept_pct = (spec_draft_total > 0)
                        ? (100.0 * (double)spec_draft_acc / (double)spec_draft_total) : 0.0;

    // Update prefix cache
    if (total_pos <= pcache->cap) {
        memcpy(pcache->tokens, history, (size_t)total_pos * sizeof(int));
        pcache->len = total_pos;
    }

    if (req.stream) {
        char tail[640];
        int tlen = snprintf(tail, sizeof(tail),
            "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,"
            "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
            "\"prefill_tok_s\":%.2f,\"decode_tok_s\":%.2f,\"speculative\":%s,\"accept_rate\":%.1f}}\n\n"
            "data: [DONE]\n\n",
            req_id, created, sink.model_id, finish_reason,
            n_prompt, n_gen, n_prompt + n_gen, pre_tps, dec_tps,
            use_spec ? "true" : "false", accept_pct);
        send_http_chunk(client_fd, tail, (size_t)tlen);
        send_all(client_fd, "0\r\n\r\n", 5);
    } else {
        jbuf_t resp = {0};
        char hdr_j[256];
        snprintf(hdr_j, sizeof(hdr_j),
            "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"",
            req_id, created, sink.model_id);
        jb_append_str(&resp, hdr_j);
        if (sink.content.data) jb_append_escaped(&resp, sink.content.data, sink.content.len);
        jb_append_str(&resp, "\"");
        if (sink.reasoning.data && sink.reasoning.len > 0) {
            jb_append_str(&resp, ",\"reasoning_content\":\"");
            jb_append_escaped(&resp, sink.reasoning.data, sink.reasoning.len);
            jb_append_str(&resp, "\"");
        }
        if (sink.tool_calls_json.data && sink.tool_calls_json.len > 0) {
            jb_append_str(&resp, ",\"tool_calls\":[");
            jb_append(&resp, sink.tool_calls_json.data, sink.tool_calls_json.len);
            jb_append_str(&resp, "]");
        }
        char end_j[448];
        snprintf(end_j, sizeof(end_j),
            "},\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%d,"
            "\"completion_tokens\":%d,\"total_tokens\":%d,\"prefill_tok_s\":%.2f,"
            "\"decode_tok_s\":%.2f,\"speculative\":%s,\"accept_rate\":%.1f}}",
            finish_reason, n_prompt, n_gen, n_prompt + n_gen, pre_tps, dec_tps,
            use_spec ? "true" : "false", accept_pct);
        jb_append_str(&resp, end_j);
        send_json_response(client_fd, 200, "OK", resp.data);
        free(resp.data);
    }

    double d_inv = (stat_steps > 0) ? (1e-3 / (double)stat_steps) : 0.0;
    double lru_tot = (double)(sum_lru_hits + sum_lru_misses);
    double lru_pct = (lru_tot > 0.0) ? (100.0 * (double)sum_lru_hits / lru_tot) : 0.0;
    if (use_spec) {
        double r_inv = (spec_rounds > 0) ? (1.0 / (double)spec_rounds) : 0.0;
        printf("[http] POST /v1/chat/completions stream=%d spec=1 prompt=%d(cached=%d) gen=%d finish=%s %.2f tok/s | "
               "accept=%.1f%%(%d/%d) rounds=%d draft=%.1fms/r verify=%.1fms/r rb=%.1fms/r | "
               "verify_ms: pread=%.1f sync=%.1f rpc=%.1f layers=%.1f [hc=%.1f attn=%.1f moe_sh=%.1f moe_rt=%.1f] lm_head=%.1f\n",
               req.stream, n_prompt, start_pos, n_gen, finish_reason, dec_tps,
               accept_pct, spec_draft_acc, spec_draft_total, spec_rounds,
               sum_draft_ms * r_inv, sum_verify_ms * r_inv, sum_rb_ms * r_inv,
               sum_pread_us * d_inv, sum_sync_us * d_inv, sum_rpc_us * d_inv, sum_layers_us * d_inv,
               sum_hc_us * d_inv, sum_attn_us * d_inv, sum_sh_us * d_inv, sum_rt_us * d_inv,
               sum_lm_us * d_inv);
    } else {
        printf("[http] POST /v1/chat/completions stream=%d spec=0 prompt=%d(cached=%d) gen=%d finish=%s %.2f tok/s | "
               "ms/tok: pread=%.1f(lru=%.1f%%) sync=%.1f rpc=%.1f layers=%.1f [hc=%.1f attn=%.1f(dn_p=%.1f dn_s=%.1f gqa=%.1f) moe_sh=%.1f moe_rt=%.1f] lm_head=%.1f fallbacks=%llu\n",
               req.stream, n_prompt, start_pos, n_gen, finish_reason, dec_tps,
               sum_pread_us * d_inv, lru_pct, sum_sync_us * d_inv, sum_rpc_us * d_inv, sum_layers_us * d_inv,
               sum_hc_us * d_inv, sum_attn_us * d_inv,
               sum_dn_p_us * d_inv, sum_dn_s_us * d_inv, sum_gqa_us * d_inv,
               sum_sh_us * d_inv, sum_rt_us * d_inv,
               sum_lm_us * d_inv, (unsigned long long)sum_fallbacks);
        if (sum_fallbacks > 0) {
            printf("[http] WARN: %llu HVX scalar GEMV fallback calls detected during generation!\n",
                   (unsigned long long)sum_fallbacks);
        }
    }
    fflush(stdout);

    free(sink.reasoning.data);
    free(sink.content.data);
    free(sink.tool_calls_json.data);
    free(history);
    free(prompt_ids);
    chat_req_free(&req);
}

//-----------------------------------------------------------------------------
// HTTP Request Reader & Main Accept Loop
//-----------------------------------------------------------------------------
static char *read_http_request(int fd, size_t *out_hdr_len, size_t *out_total_len) {
    size_t cap = 8192;
    size_t len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) return NULL;

    size_t hdr_end = 0;
    size_t content_len = 0;
    int have_hdr = 0;

    while (len < MAX_REQ_BYTES) {
        if (len + 4096 >= cap) {
            cap *= 2;
            if (cap > MAX_REQ_BYTES + 1) cap = MAX_REQ_BYTES + 1;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); return NULL; }
            buf = nb;
        }
        ssize_t n = recv(fd, buf + len, cap - len - 1, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        len += (size_t)n;
        buf[len] = '\0';

        if (!have_hdr) {
            char *eoh = strstr(buf, "\r\n\r\n");
            if (eoh) {
                have_hdr = 1;
                hdr_end  = (size_t)(eoh - buf) + 4;
                // Case-insensitive Content-Length search
                for (char *p = buf; p < eoh; ++p) {
                    if (strncasecmp(p, "Content-Length:", 15) == 0) {
                        content_len = (size_t)strtoull(p + 15, NULL, 10);
                        break;
                    }
                }
            }
        }
        if (have_hdr && len >= hdr_end + content_len) {
            break;
        }
    }

    if (!have_hdr) {
        free(buf);
        return NULL;
    }
    *out_hdr_len   = hdr_end;
    *out_total_len = len;
    return buf;
}

int http_server_run(const q4_server_cfg_t *cfg) {
    if (!cfg || !cfg->fctx || !cfg->tok) return -1;

    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT,  handle_sigint);
    signal(SIGTERM, handle_sigint);

    int srv_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (srv_fd < 0) {
        perror("[http] socket");
        return -1;
    }

    int opt = 1;
    setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t)cfg->port);
    const char *bind_ip = (cfg->bind_host && cfg->bind_host[0]) ? cfg->bind_host : "127.0.0.1";
    inet_pton(AF_INET, bind_ip, &addr.sin_addr);

    if (bind(srv_fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        perror("[http] bind");
        close(srv_fd);
        return -2;
    }
    if (listen(srv_fd, 16) < 0) {
        perror("[http] listen");
        close(srv_fd);
        return -3;
    }

    const int vocab = (int)cfg->fctx->model->hdr.vocab_size;
    float *logits_buf = (float *)malloc(4U * (size_t)vocab * sizeof(float));
    prefix_cache_t pcache;
    pcache.cap    = cfg->max_ctx + 16;
    pcache.len    = 0;
    pcache.tokens = (int *)malloc((size_t)pcache.cap * sizeof(int));

    printf("=================================================================\n");
    printf("[http] Qwen4 NPU Server listening on http://%s:%d/v1\n", bind_ip, cfg->port);
    printf("[http] Endpoints: GET /health | GET /v1/models | POST /v1/chat/completions\n");
    printf("=================================================================\n");
    fflush(stdout);

    while (!g_stop_server) {
        struct sockaddr_in cli;
        socklen_t clen = sizeof(cli);
        int cfd = accept(srv_fd, (struct sockaddr *)&cli, &clen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        int nodelay = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        size_t hdr_len = 0, total_len = 0;
        char *req_buf = read_http_request(cfd, &hdr_len, &total_len);
        if (req_buf) {
            char method[16] = {0}, path[256] = {0};
            sscanf(req_buf, "%15s %255s", method, path);

            if (strcmp(method, "OPTIONS") == 0) {
                const char *cors =
                    "HTTP/1.1 204 No Content\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                    "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                    "Connection: close\r\n\r\n";
                send_all(cfd, cors, strlen(cors));
            } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
                char j[256];
                snprintf(j, sizeof(j),
                    "{\"status\":\"ok\",\"model\":\"%s\",\"vtcm_kb\":%u,"
                    "\"hvx_threads\":%u,\"vmrss_mb\":%.2f}",
                    cfg->model_id ? cfg->model_id : "qwen4-35b-a3b",
                    cfg->fctx->vtcm_acquired_kb,
                    cfg->fctx->worker_threads,
                    (double)read_vmrss_kb() / 1024.0);
                send_json_response(cfd, 200, "OK", j);
            } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/models") == 0) {
                char j[384];
                snprintf(j, sizeof(j),
                    "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\","
                    "\"created\":%ld,\"owned_by\":\"qwen4-npu-engine\"}]}",
                    cfg->model_id ? cfg->model_id : "qwen4-35b-a3b", (long)time(NULL));
                send_json_response(cfd, 200, "OK", j);
            } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/chat/completions") == 0) {
                handle_chat_completions(cfd, req_buf + hdr_len, cfg, &pcache, logits_buf);
            } else {
                send_json_response(cfd, 404, "Not Found", "{\"error\":\"not_found\"}");
            }
            free(req_buf);
        }
        close(cfd);
    }

    free(pcache.tokens);
    free(logits_buf);
    close(srv_fd);
    printf("[http] Server stopped cleanly.\n");
    return 0;
}
