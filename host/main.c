//=============================================================================
// main.c - Bare-metal Qwen4 NPU Engine host CLI (Milestone 1: HVX v79 Probe)
//=============================================================================

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "AEEStdDef.h"
#include "AEEStdErr.h"
#include "remote.h"
#include "qwen4_dsp.h"
#include "fastrpc_bridge.h"
#include "model_loader.h"
#include "forward.h"
#include "tokenizer.h"
#include "http_server.h"

static double monotonic_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

// Deterministic xorshift32 fill in [-64, 63] so 262KB int8 dot-product never overflows int32
static void fill_deterministic_i8(int8_t *buf, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        buf[i] = (int8_t)((int32_t)(s & 0x7FU) - 64);
    }
}

static int64_t ref_dot_i8_cpu(const int8_t *a, const int8_t *b, size_t n) {
    int64_t acc = 0;
    for (size_t i = 0; i < n; ++i) {
        acc += (int64_t)a[i] * (int64_t)b[i];
    }
    return acc;
}

static void print_usage(const char *prog) {
    printf("Usage: %s [options]\n"
           "  --probe                 Run Milestone 1 FastRPC + HVX v79 probe (default)\n"
           "  --size <bytes>          Vector size in bytes, multiple of 128 (default: 262144)\n"
           "  --iters <N>             Benchmark iterations on cDSP (default: 1000)\n"
           "  --verify-model <path>   Run Milestone 2 .q4bin loader & memory verification\n"
           "  --verify-crc            Verify IEEE 802.3 CRC32 for all tensors\n"
           "  --model <path>          Path to .q4bin model weights\n"
           "  --tokenizer <path>      Path to Hugging Face tokenizer.json (optional)\n"
           "  --forward-verify        Run Milestone 3 multi-token forward pass verification\n"
           "  --dump-logits <path>    Dump FP32 logits from --forward-verify to binary file\n"
           "  --bench-tokens <N>      Run N-token autoregressive decode benchmark\n"
           "  --serve                 Run Milestone 4 OpenAI-compatible HTTP/SSE server\n"
           "  --host <ip>             Bind address for --serve (default: 127.0.0.1)\n"
           "  --port <port>           HTTP server port (default: 8080)\n"
           "  --ctx <tokens>          Context window limit (default: 16384)\n"
           "  --threads <N>           HVX worker thread hint (default: 6)\n"
           "  --test-parser           Run split-tag <think>/<tool_call> parser unit test\n",
           prog);
}

static uint64_t read_self_vmrss_kb(void) {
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

int main(int argc, char **argv) {
    int run_probe = 1;
    const char *verify_model_path = NULL;
    const char *model_path        = NULL;
    const char *tokenizer_path    = NULL;
    const char *dump_logits_path  = NULL;
    const char *bind_host         = "127.0.0.1";
    int verify_crc     = 0;
    int forward_verify = 0;
    int bench_tokens   = 0;
    int serve_mode     = 0;
    int test_parser    = 0;
    int port           = 8080;
    int ctx_limit      = 16384;
    size_t vec_bytes   = 262144;
    int32_t num_iters  = 1000;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--probe") == 0) {
            run_probe = 1;
        } else if (strcmp(argv[i], "--verify-model") == 0 && i + 1 < argc) {
            verify_model_path = argv[++i];
            run_probe = 0;
        } else if (strcmp(argv[i], "--verify-crc") == 0) {
            verify_crc = 1;
        } else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) {
            tokenizer_path = argv[++i];
        } else if (strcmp(argv[i], "--forward-verify") == 0) {
            forward_verify = 1;
            run_probe = 0;
        } else if (strcmp(argv[i], "--dump-logits") == 0 && i + 1 < argc) {
            dump_logits_path = argv[++i];
        } else if (strcmp(argv[i], "--bench-tokens") == 0 && i + 1 < argc) {
            bench_tokens = (int)strtol(argv[++i], NULL, 10);
            run_probe = 0;
        } else if (strcmp(argv[i], "--serve") == 0) {
            serve_mode = 1;
            run_probe = 0;
        } else if (strcmp(argv[i], "--test-parser") == 0) {
            test_parser = 1;
            run_probe = 0;
        } else if (strcmp(argv[i], "--parity-audit") == 0) {
            if (fastrpc_bridge_init("/data/local/tmp/qwen4_engine") != 0) return 1;
            float metrics[42] = {0};
            int err = qwen4_dsp_kernel_parity_check(fastrpc_bridge_handle(), metrics, 42);
            const char *names[21] = {
                "Q4_0(cols=256, use_vec_c1)",
                "Q4_0(cols=2048, use_vec_red)",
                "Q2_MIX(cols=512, use_vec32_c1)",
                "Q2_MIX(cols=2048, use_vec32)",
                "FP16(cols=2048, use_hvx_fp16)",
                "Q6_K(cols=2048)",
                "RMSNorm+1(dim=2048)",
                "DeltaNet_asym(dk=128,dv=128)",
                "Q4_0_M4(cols=256) vs 4xM1",
                "Q4_0_M4(cols=2048) vs 4xM1",
                "Q2_MIX_M4(cols=512) vs 4xM1",
                "Q2_MIX_M4(cols=2048) vs 4xM1",
                "FP16_M4(cols=2048) vs 4xM1",
                "Q6_K_M4(cols=2048) vs 4xM1",
                "Q4_0(cols=512, use_vec_c2)",
                "Q2_MIX(cols=512, bs=64, vec64)",
                "Q2_MIX(cols=2048, bs=64, vec64)",
                "GQA_Q4(hd=256, pos=31)",
                "Q4_0_M4(cols=512) vs 4xM1",
                "Q2_MIX_M4(cols=512,bs=64)vsM1",
                "Q2_MIX_M4(cols=2048,bs=64)vsM1"
            };
            printf("================ HVX Kernel Parity Audit (err=0x%x) ================\n", err);
            int all_ok = (err == 0);
            for (int k = 0; k < 21; ++k) {
                float thr = ((k >= 8 && k < 14) || k >= 17) ? 0.999999f : 0.9999f;
                int ok = (metrics[2 * k] >= thr);
                if (!ok) all_ok = 0;
                printf("  [%s] %-32s cos=%.6f max_err=%.6e\n",
                       ok ? "PASS" : "FAIL", names[k], metrics[2 * k], metrics[2 * k + 1]);
            }
            printf("====================================================================\n");
            fastrpc_bridge_shutdown();
            return all_ok ? 0 : 1;
        } else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) {
            bind_host = argv[++i];
        } else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            port = (int)strtol(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) {
            ctx_limit = (int)strtol(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            ++i; // Auto-matched to 6 x 128B HVX units on cDSP
        } else if (strcmp(argv[i], "--size") == 0 && i + 1 < argc) {
            vec_bytes = (size_t)strtoull(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            num_iters = (int32_t)strtol(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    if (test_parser) {
        return (tokenizer_run_stream_self_test() == 0) ? 0 : 1;
    }

    if (serve_mode) {
        if (!model_path) {
            fprintf(stderr, "[main] ERROR: --model <path> is required for --serve\n");
            return 1;
        }
        const char *dsp_path = getenv("DSP_LIBRARY_PATH");
        if (!dsp_path) {
            dsp_path = "/data/local/tmp/qwen4_engine;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp";
        }
        if (fastrpc_bridge_init(dsp_path) != 0) return 1;

        q4bin_model_t model;
        if (model_load(model_path, 0, &model) != 0) {
            fastrpc_bridge_shutdown();
            return 1;
        }

        q4_forward_ctx_t fctx;
        if (forward_init(&model, &fctx) != 0) {
            model_free(&model);
            fastrpc_bridge_shutdown();
            return 1;
        }

        q4_tokenizer_t tok;
        const char *tok_file = tokenizer_path ? tokenizer_path : "/data/local/tmp/qwen4_engine/tokenizer.json";
        if (tokenizer_load(&tok, tok_file, (int)model.hdr.vocab_size) != 0) {
            forward_free(&fctx);
            model_free(&model);
            fastrpc_bridge_shutdown();
            return 1;
        }
        if (tok.vocab_size > (int)model.hdr.vocab_size) {
            printf("[main] WARN: tokenizer vocab (%d) > model vocab (%u); switching to byte-level fallback\n",
                   tok.vocab_size, model.hdr.vocab_size);
            tokenizer_free(&tok);
            if (tokenizer_load(&tok, NULL, (int)model.hdr.vocab_size) != 0) {
                forward_free(&fctx);
                model_free(&model);
                fastrpc_bridge_shutdown();
                return 1;
            }
        }

        q4_server_cfg_t scfg;
        scfg.bind_host = bind_host;
        scfg.port      = port;
        scfg.max_ctx   = ctx_limit;
        scfg.model_id  = "qwen4-35b-a3b";
        scfg.fctx      = &fctx;
        scfg.tok       = &tok;

        int rc = http_server_run(&scfg);
        tokenizer_free(&tok);
        forward_free(&fctx);
        model_free(&model);
        fastrpc_bridge_shutdown();
        return (rc == 0) ? 0 : 1;
    }

    if (forward_verify || bench_tokens > 0) {
        if (!model_path) {
            fprintf(stderr, "[main] ERROR: --model <path> is required for Milestone 3 forward/bench\n");
            return 1;
        }
        printf("=================================================================\n");
        printf(" Qwen4 NPU Engine - Milestone 3: HVX v79 Forward Pass & Benchmark\n");
        printf("=================================================================\n");

        const char *dsp_path = getenv("DSP_LIBRARY_PATH");
        if (!dsp_path) {
            dsp_path = "/data/local/tmp/qwen4_engine;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp";
        }
        if (fastrpc_bridge_init(dsp_path) != 0) {
            return 1;
        }

        q4bin_model_t model;
        if (model_load(model_path, 0, &model) != 0) {
            fastrpc_bridge_shutdown();
            return 1;
        }

        q4_forward_ctx_t fctx;
        if (forward_init(&model, &fctx) != 0) {
            model_free(&model);
            fastrpc_bridge_shutdown();
            return 1;
        }

        const int vocab = (int)model.hdr.vocab_size;
        float *logits = (float *)malloc((size_t)vocab * sizeof(float));
        if (!logits) {
            forward_free(&fctx);
            model_free(&model);
            fastrpc_bridge_shutdown();
            return 1;
        }

        int rc = 0;

        // Part A: Deterministic 4-token prompt verification
        if (forward_verify) {
            static const int kPrompt[4] = { 1, 42, 137, 512 };
            forward_reset(&fctx);

            FILE *fdump = NULL;
            if (dump_logits_path) {
                fdump = fopen(dump_logits_path, "wb");
                if (!fdump) {
                    fprintf(stderr, "[main] ERROR: cannot open %s for writing\n", dump_logits_path);
                    rc = 1;
                }
            }

            if (rc == 0) {
                for (int step = 0; step < 4; ++step) {
                    q4_step_stats_t st;
                    if (forward_step(&fctx, kPrompt[step], step, logits, &st) != 0) {
                        rc = 1;
                        break;
                    }
                    int top1 = forward_argmax(logits, vocab);
                    printf("[m3]   Step %d (tok=%3d): top1=%4d (%.4f) | rpcs=%d cold=%d engram=%d | dsp=%.2f ms wall=%.2f ms\n",
                           step, kPrompt[step], top1, logits[top1],
                           st.rpc_calls, st.cold_expert_stages, st.engram_stages,
                           (double)st.dsp_time_us * 1e-3, st.host_wall_us * 1e-3);
                    if (fdump) {
                        fwrite(logits, sizeof(float), (size_t)vocab, fdump);
                    }
                }
            }
            if (fdump) {
                fclose(fdump);
                printf("[m3]   Dumped 4 x %d FP32 logits to %s\n", vocab, dump_logits_path);
            }
        }

        // Part B: Autoregressive decode throughput benchmark
        if (rc == 0 && bench_tokens > 0) {
            forward_reset(&fctx);
            int cur_tok = 1;
            double   total_wall_us = 0.0;
            uint64_t total_dsp_us  = 0;
            uint64_t total_pcycles = 0;
            int      total_rpcs    = 0;
            int      total_cold    = 0;
            int      total_engram  = 0;

            for (int t = 0; t < bench_tokens; ++t) {
                q4_step_stats_t st;
                if (forward_step(&fctx, cur_tok, t, logits, &st) != 0) {
                    rc = 1;
                    break;
                }
                cur_tok = forward_argmax(logits, vocab);
                total_wall_us += st.host_wall_us;
                total_dsp_us  += st.dsp_time_us;
                total_pcycles += st.dsp_pcycles;
                total_rpcs    += st.rpc_calls;
                total_cold    += st.cold_expert_stages;
                total_engram  += st.engram_stages;
            }

            if (rc == 0) {
                double ms_per_tok = (total_wall_us * 1e-3) / (double)bench_tokens;
                double dsp_ms_tok = ((double)total_dsp_us * 1e-3) / (double)bench_tokens;
                double tok_per_s  = 1000.0 / ms_per_tok;
                uint64_t rss_kb   = read_self_vmrss_kb();
                printf("-----------------------------------------------------------------\n");
                printf("[bench] Decoded %d tokens on Hexagon v79 (%u HVX threads, %u KB VTCM)\n",
                       bench_tokens, fctx.worker_threads, fctx.vtcm_acquired_kb);
                printf("[bench] Wall Latency    : %.2f ms/tok -> %.2f tok/s\n", ms_per_tok, tok_per_s);
                printf("[bench] Pure cDSP Time  : %.2f ms/tok (%.2f M pcycles/tok)\n",
                       dsp_ms_tok, ((double)total_pcycles / (double)bench_tokens) / 1e6);
                printf("[bench] Staging Totals  : rpcs=%d | cold_experts=%d | engram=%d\n",
                       total_rpcs, total_cold, total_engram);
                printf("[bench] VmRSS           : %.2f MB (limit < 6800.00 MB) -> %s\n",
                       (double)rss_kb / 1024.0, (rss_kb < Q4BIN_MAX_RSS_KB) ? "PASS" : "FAIL");
                printf("=================================================================\n");
                if (rss_kb >= Q4BIN_MAX_RSS_KB) rc = 1;
            }
        }

        free(logits);
        forward_free(&fctx);
        model_free(&model);
        fastrpc_bridge_shutdown();
        return rc;
    }

    if (verify_model_path) {
        printf("=================================================================\n");
        printf(" Qwen4 NPU Engine - Milestone 2: .q4bin Model Loader Verification\n");
        printf("=================================================================\n");
        const char *dsp_path = getenv("DSP_LIBRARY_PATH");
        if (!dsp_path) {
            dsp_path = "/data/local/tmp/qwen4_engine;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp";
        }
        if (fastrpc_bridge_init(dsp_path) != 0) {
            fprintf(stderr, "[main] FATAL: FastRPC bridge initialization failed.\n");
            return 1;
        }
        q4bin_model_t model;
        int rc = model_load(verify_model_path, verify_crc, &model);
        if (rc == 0 && !verify_crc) {
            rc = model_verify_all(&model, 0);
        }
        model_free(&model);
        fastrpc_bridge_shutdown();
        return (rc == 0) ? 0 : 1;
    }

    if (!run_probe) {
        return 0;
    }

    if (vec_bytes == 0 || (vec_bytes & 127U) != 0U || num_iters <= 0) {
        fprintf(stderr, "[main] ERROR: --size must be >0 and multiple of 128; --iters > 0\n");
        return 1;
    }

    printf("=================================================================\n");
    printf(" Qwen4 NPU Engine - Milestone 1: FastRPC + Hexagon v79 HVX Probe\n");
    printf("=================================================================\n");

    const char *dsp_path = getenv("DSP_LIBRARY_PATH");
    if (!dsp_path) {
        dsp_path = "/data/local/tmp/qwen4_engine;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp";
    }

    if (fastrpc_bridge_init(dsp_path) != 0) {
        fprintf(stderr, "[main] FATAL: FastRPC bridge initialization failed.\n");
        return 1;
    }

    remote_handle64 h = fastrpc_bridge_handle();
    int exit_code = 0;
    int8_t *vec_a = NULL;
    int8_t *vec_b = NULL;

    // 1. Vote Turbo cDSP + HVX power before querying clock & running probe
    int err = qwen4_dsp_set_power_mode(h, 1);
    printf("[dsp]  set_power_mode(turbo=1): 0x%x (%s)\n",
           err, (err == AEE_SUCCESS) ? "OK" : "WARN");

    // 2. Query cDSP runtime capabilities
    unsigned int arch_ver = 0, hvx_units = 0, vtcm_total_kb = 0, vtcm_max_page_kb = 0, clk_mhz = 0;
    err = qwen4_dsp_get_caps(h, &arch_ver, &hvx_units, &vtcm_total_kb, &vtcm_max_page_kb, &clk_mhz);
    if (err != AEE_SUCCESS) {
        fprintf(stderr, "[main] ERROR: qwen4_dsp_get_caps failed (0x%x)\n", err);
        exit_code = 2;
        goto cleanup;
    }
    printf("[dsp]  cDSP Caps: arch=v%u | hvx_units=0x%08x (%u x 128B) | VTCM=%u KB (max_page=%u KB) | clk=%u MHz\n",
           arch_ver, hvx_units, (hvx_units >> 8) & 0xFFU, vtcm_total_kb, vtcm_max_page_kb, clk_mhz);

    // 3. Allocate 128B-aligned zero-copy rpcmem buffers
    int fd_a = -1, fd_b = -1;
    vec_a = (int8_t *)fastrpc_alloc_aligned128(vec_bytes, &fd_a);
    vec_b = (int8_t *)fastrpc_alloc_aligned128(vec_bytes, &fd_b);
    if (!vec_a || !vec_b) {
        fprintf(stderr, "[main] ERROR: rpcmem allocation failed\n");
        exit_code = 3;
        goto cleanup;
    }
    printf("[mem]  rpcmem A=%p (fd=%d, mod128=%u) | B=%p (fd=%d, mod128=%u) | size=%zu B\n",
           (void *)vec_a, fd_a, (unsigned)((uintptr_t)vec_a & 127U),
           (void *)vec_b, fd_b, (unsigned)((uintptr_t)vec_b & 127U),
           vec_bytes);

    // 4. Populate deterministic int8 vectors & compute ARM64 reference dot product
    fill_deterministic_i8(vec_a, vec_bytes, 0x13579BDFU);
    fill_deterministic_i8(vec_b, vec_bytes, 0x2468ACE1U);

    double cpu_t0 = monotonic_us();
    int64_t ref_single = ref_dot_i8_cpu(vec_a, vec_b, vec_bytes);
    double cpu_us = monotonic_us() - cpu_t0;
    int64_t ref_total = ref_single * (int64_t)num_iters;

    // 5. Execute HVX v79 dot-product probe on cDSP
    int64  dsp_dot_total = 0;
    uint64 pcycles = 0, qtimer_ticks = 0, dsp_time_us = 0;
    unsigned int align_flags = 0;

    double rpc_t0 = monotonic_us();
    err = qwen4_dsp_hvx_dot_i8_probe(
        h,
        (const unsigned char *)vec_a, (int)vec_bytes,
        (const unsigned char *)vec_b, (int)vec_bytes,
        (int)num_iters,
        &dsp_dot_total,
        &pcycles,
        &qtimer_ticks,
        &dsp_time_us,
        &align_flags);
    double rpc_rtt_us = monotonic_us() - rpc_t0;

    if (err != AEE_SUCCESS) {
        fprintf(stderr, "[main] ERROR: qwen4_dsp_hvx_dot_i8_probe failed (0x%x, align_flags=0x%08x)\n",
                err, align_flags);
        exit_code = 4;
        goto cleanup;
    }

    // 6. Verify alignment & bit-exact result
    int align_ok = (align_flags == 0x00070000U);
    int math_ok  = (dsp_dot_total == ref_total);

    double qtimer_us  = (double)qtimer_ticks * (10.0 / 192.0);
    double total_macs = (double)vec_bytes * (double)num_iters;
    double total_gb   = (2.0 * (double)vec_bytes * (double)num_iters) / 1e9;
    double eff_ghz    = (qtimer_us > 0.0) ? ((double)pcycles / (qtimer_us * 1e3)) : 0.0;
    double macs_pcyc  = (pcycles > 0)     ? (total_macs / (double)pcycles) : 0.0;
    double bw_gbs     = (qtimer_us > 0.0) ? (total_gb / (qtimer_us * 1e-6)) : 0.0;
    double ipc_ovh_us = rpc_rtt_us - qtimer_us;

    printf("-----------------------------------------------------------------\n");
    printf("[verify] cDSP SMMU Align Flags : 0x%08x (modA=%u modB=%u -> %s)\n",
           align_flags, align_flags & 0x7FU, (align_flags >> 8) & 0x7FU,
           align_ok ? "PASS 128B" : "FAIL");
    printf("[verify] Dot Product (total)   : DSP=%lld | CPU_REF=%lld -> %s\n",
           (long long)dsp_dot_total, (long long)ref_total,
           math_ok ? "PASS BIT-EXACT" : "FAIL MISMATCH");
    printf("[perf]   Workload              : %zu B x %d iters = %.2f M int8 MACs\n",
           vec_bytes, num_iters, total_macs / 1e6);
    printf("[perf]   cDSP pcycles          : %llu (%.2f MACs/pcycle)\n",
           (unsigned long long)pcycles, macs_pcyc);
    printf("[perf]   cDSP QTimer (19.2MHz) : %llu ticks (%.2f us | HAP_time=%llu us)\n",
           (unsigned long long)qtimer_ticks, qtimer_us, (unsigned long long)dsp_time_us);
    printf("[perf]   Effective cDSP Clock  : %.3f GHz\n", eff_ghz);
    printf("[perf]   Effective HVX BW      : %.2f GB/s (single HVX thread)\n", bw_gbs);
    printf("[perf]   FastRPC Round-Trip    : %.2f us (IPC+warmup overhead ~%.2f us)\n",
           rpc_rtt_us, ipc_ovh_us);
    printf("[perf]   ARM64 CPU 1-pass ref  : %.2f us\n", cpu_us);
    printf("=================================================================\n");

    if (!align_ok || !math_ok) {
        exit_code = 5;
    }

cleanup:
    // Release turbo vote cleanly
    qwen4_dsp_set_power_mode(h, 0);
    fastrpc_free(vec_a);
    fastrpc_free(vec_b);
    fastrpc_bridge_shutdown();
    return exit_code;
}
