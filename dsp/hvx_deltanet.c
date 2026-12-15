//=============================================================================
// hvx_deltanet.c - RMSNorm, RoPE, SwiGLU, MoE Router, Gated DeltaNet & 4b GQA
//=============================================================================

#include <math.h>
#include <stdint.h>
#include <string.h>

#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>

#include "hvx_kernels.h"

static inline void dn_l2fetch_1d(const void *addr, uint32_t bytes) {
    if (bytes == 0U) return;
    if (bytes > 65535U) bytes = 65535U;
    uint64_t param = ((uint64_t)bytes << 32) | ((uint64_t)bytes << 16) | 1ULL;
    Q6_l2fetch_AP((void *)addr, param);
}

static inline HVX_Vector dn_vsplat_f32(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return Q6_V_vsplat_R((int32_t)u);
}

static inline float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

static inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float softplus_f32(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return logf(1.0f + expf(x));
}

void hvx_rmsnorm(
    const float    *x,
    const uint16_t *w_fp16,
    float          *out,
    int             dim,
    float           eps)
{
    float ss = 0.0f;
    for (int i = 0; i < dim; ++i) {
        ss += x[i] * x[i];
    }
    float inv_rms = 1.0f / sqrtf(ss / (float)dim + eps);
    for (int i = 0; i < dim; ++i) {
        out[i] = x[i] * inv_rms * hvx_fp16_to_f32(w_fp16[i]);
    }
}

static inline float dn_hsum_f32(HVX_Vector v) {
    v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v, Q6_V_vror_VR(v, 64)));
    v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v, Q6_V_vror_VR(v, 32)));
    v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v, Q6_V_vror_VR(v, 16)));
    v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v, Q6_V_vror_VR(v, 8)));
    v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v, Q6_V_vror_VR(v, 4)));
    int32_t bits = Q6_R_vextract_VR(v, 0);
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

void hvx_rmsnorm_plus1(
    const float    *x,
    const uint16_t *w_fp16,
    float          *out,
    int             dim,
    float           eps)
{
    if (__builtin_expect(((dim & 63) == 0) &&
                         (((uintptr_t)x & 127U) == 0U) &&
                         (((uintptr_t)w_fp16 & 127U) == 0U) &&
                         (((uintptr_t)out & 127U) == 0U), 1)) {
        const HVX_Vector * restrict xv = (const HVX_Vector *)x;
        const HVX_Vector * restrict wv = (const HVX_Vector *)w_fp16;
        HVX_Vector * restrict ov       = (HVX_Vector *)out;
        const int n_b64 = dim >> 6;

        HVX_Vector vss0 = Q6_V_vzero();
        HVX_Vector vss1 = Q6_V_vzero();
        for (int b = 0; b < n_b64; ++b) {
            HVX_Vector x0 = xv[2 * b + 0];
            HVX_Vector x1 = xv[2 * b + 1];
            vss0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x0, x0), vss0));
            vss1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x1, x1), vss1));
        }
        float ss = dn_hsum_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vss0, vss1)));
        float inv_rms = 1.0f / sqrtf(ss / (float)dim + eps);

        HVX_Vector v_inv = dn_vsplat_f32(inv_rms);
        HVX_Vector v_one = dn_vsplat_f32(1.0f);
        for (int b = 0; b < n_b64; ++b) {
            HVX_VectorPair wp_eo = Q6_Wsf_vcvt_Vhf(wv[b]);
            HVX_VectorPair wp    = Q6_W_vshuff_VVR(Q6_V_hi_W(wp_eo), Q6_V_lo_W(wp_eo), -4);
            HVX_Vector w0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(wp), v_one));
            HVX_Vector w1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_V_hi_W(wp), v_one));
            HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xv[2 * b + 0], v_inv));
            HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xv[2 * b + 1], v_inv));
            ov[2 * b + 0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, w0));
            ov[2 * b + 1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1, w1));
        }
        return;
    }

    float ss = 0.0f;
    for (int i = 0; i < dim; ++i) {
        ss += x[i] * x[i];
    }
    float inv_rms = 1.0f / sqrtf(ss / (float)dim + eps);
    for (int i = 0; i < dim; ++i) {
        out[i] = x[i] * inv_rms * (1.0f + hvx_fp16_to_f32(w_fp16[i]));
    }
}

void hvx_rope_apply(
    float *vec,
    int    n_heads,
    int    head_dim,
    int    rot_dim,
    int    pos,
    float  theta)
{
    int half = rot_dim >> 1;
    for (int h = 0; h < n_heads; ++h) {
        float *vh = vec + h * head_dim;
        for (int i = 0; i < half; ++i) {
            float freq  = 1.0f / powf(theta, (2.0f * (float)i) / (float)rot_dim);
            float angle = (float)pos * freq;
            float c = cosf(angle);
            float s = sinf(angle);
            float x0 = vh[i];
            float x1 = vh[i + half];
            vh[i]        = x0 * c - x1 * s;
            vh[i + half] = x0 * s + x1 * c;
        }
    }
}

void hvx_swiglu(
    const float *gate,
    const float *up,
    float       *out,
    int          dim)
{
    for (int i = 0; i < dim; ++i) {
        out[i] = silu_f32(gate[i]) * up[i];
    }
}

void hvx_moe_topk_router(
    const float *router_logits,
    int          n_experts,
    int          top_k,
    int         *out_ids,
    float       *out_weights)
{
    // Numerically stable softmax
    float max_v = router_logits[0];
    for (int i = 1; i < n_experts; ++i) {
        if (router_logits[i] > max_v) max_v = router_logits[i];
    }

    float probs[256];
    int   n_cap = (n_experts <= 256) ? n_experts : 256;
    float sum_e = 0.0f;
    for (int i = 0; i < n_cap; ++i) {
        float e = expf(router_logits[i] - max_v);
        probs[i] = e;
        sum_e += e;
    }
    float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    for (int i = 0; i < n_cap; ++i) {
        probs[i] *= inv_sum;
    }

    // Select top_k experts without mutating original order
    uint8_t used[256];
    memset(used, 0, (size_t)n_cap);

    float w_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        int   best_i = 0;
        float best_p = -1.0f;
        for (int i = 0; i < n_cap; ++i) {
            if (!used[i] && probs[i] > best_p) {
                best_p = probs[i];
                best_i = i;
            }
        }
        used[best_i]   = 1;
        out_ids[k]     = best_i;
        out_weights[k] = best_p;
        w_sum += best_p;
    }
    if (w_sum > 0.0f) {
        float inv_w = 1.0f / w_sum;
        for (int k = 0; k < top_k; ++k) {
            out_weights[k] *= inv_w;
        }
    }
}

//-----------------------------------------------------------------------------
// Gated DeltaNet Recurrent Delta-Rule Update (Head-Parallel in VTCM)
// Layout per head (head_dim = D, dk = dv = D/2):
//   qkvz[0..hidden-1]       -> 4-tap depthwise conv1d + SiLU -> [q_h (dk), k_h (dk)]
//   qkvz[hidden..2*hidden-1]-> [v_h (dv), z_h (dv)]
//   ba[0..2*n_heads-1]      -> [beta_raw_h, alpha_raw_h]
//   State S_h[dk, dv]:
//     v_pred = S_h^T @ k_h
//     S_h    = alpha_h * S_h + beta_h * outer(k_h, v_h - v_pred)
//     o_h    = (S_h^T @ q_h) * silu(z_h)
//   Output per head [D]: [o_h (dv), v_h * silu(z_h) (dv)]
//-----------------------------------------------------------------------------
void hvx_deltanet_heads_range(
    const float    *qkvz,
    const float    *ba,
    const uint16_t *conv_w_fp16,
    const uint16_t *a_log_fp16,
    const uint16_t *dt_bias_fp16,
    float          *conv_state,
    float          *rec_state,
    float          *out_buf,
    int             n_heads,
    int             head_dim,
    int             h_start,
    int             h_end)
{
    const int hidden = n_heads * head_dim;
    const int dk     = head_dim >> 1;
    const int dv     = head_dim >> 1;

    for (int h = h_start; h < h_end; ++h) {
        const int base = h * head_dim;

        // 1. Causal 4-tap depthwise conv1d + SiLU on qkvz[base .. base+D-1]
        float u_h[256];
        for (int c = 0; c < head_dim; ++c) {
            int ch = base + c;
            float *cs = conv_state + ch * 4;
            const uint16_t *cw = conv_w_fp16 + ch * 4;

            cs[0] = cs[1];
            cs[1] = cs[2];
            cs[2] = cs[3];
            cs[3] = qkvz[ch];

            float acc = cs[0] * hvx_fp16_to_f32(cw[0])
                      + cs[1] * hvx_fp16_to_f32(cw[1])
                      + cs[2] * hvx_fp16_to_f32(cw[2])
                      + cs[3] * hvx_fp16_to_f32(cw[3]);
            u_h[c] = silu_f32(acc);
        }

        // 2. L2-normalize q_h and k_h
        float q_h[128], k_h[128];
        float q_ss = 1e-6f, k_ss = 1e-6f;
        for (int i = 0; i < dk; ++i) {
            q_ss += u_h[i] * u_h[i];
            k_ss += u_h[dk + i] * u_h[dk + i];
        }
        float inv_q = 1.0f / sqrtf(q_ss);
        float inv_k = 1.0f / sqrtf(k_ss);
        for (int i = 0; i < dk; ++i) {
            q_h[i] = u_h[i] * inv_q;
            k_h[i] = u_h[dk + i] * inv_k;
        }

        const float *v_h = qkvz + hidden + base;
        const float *z_h = qkvz + hidden + base + dv;

        // 3. Decay alpha_h and delta learning rate beta_h
        float beta_h  = sigmoid_f32(ba[2 * h + 0]);
        float a_log   = hvx_fp16_to_f32(a_log_fp16[h]);
        float dt_bias = hvx_fp16_to_f32(dt_bias_fp16[h]);
        float g_val   = -expf(a_log) * softplus_f32(ba[2 * h + 1] + dt_bias);
        float alpha_h = expf(g_val);

        float *S = rec_state + (size_t)h * (size_t)(dk * dv);

        // 4. v_pred = S^T @ k_h
        float v_pred[128];
        for (int j = 0; j < dv; ++j) v_pred[j] = 0.0f;
        for (int i = 0; i < dk; ++i) {
            float ki = k_h[i];
            const float *Si = S + i * dv;
            for (int j = 0; j < dv; ++j) {
                v_pred[j] += Si[j] * ki;
            }
        }

        // 5. Delta update: S = alpha * S + beta * k_h (v_h - v_pred)^T, and readout o_h = S^T @ q_h
        float delta[128];
        for (int j = 0; j < dv; ++j) {
            delta[j] = beta_h * (v_h[j] - v_pred[j]);
        }

        float o_h[128];
        for (int j = 0; j < dv; ++j) o_h[j] = 0.0f;
        for (int i = 0; i < dk; ++i) {
            float ki = k_h[i];
            float qi = q_h[i];
            float *Si = S + i * dv;
            for (int j = 0; j < dv; ++j) {
                float s_new = alpha_h * Si[j] + ki * delta[j];
                Si[j] = s_new;
                o_h[j] += s_new * qi;
            }
        }

        // 6. Output gating with SiLU(z_h)
        float *oh_out = out_buf + base;
        for (int j = 0; j < dv; ++j) {
            float gz = silu_f32(z_h[j]);
            oh_out[j]      = o_h[j] * gz;
            oh_out[dv + j] = v_h[j] * gz;
        }
    }
}

//-----------------------------------------------------------------------------
// Asymmetric Qwen4 Split-Projection DeltaNet (k_heads=16, v_heads=32, dk=dv=128)
//-----------------------------------------------------------------------------
void hvx_deltanet_asym_heads_range(
    const float    *qkv_conv,
    const float    *z_buf,
    const float    *a_buf,
    const float    *b_buf,
    const uint16_t *a_log_fp16,
    const uint16_t *dt_bias_fp16,
    const uint16_t *out_norm_fp16,
    float          *rec_state,
    float          *out_buf,
    int             k_heads,
    int             v_heads,
    int             dk,
    int             dv,
    int             vh_start,
    int             vh_end)
{
    const int k_dim_total = k_heads * dk;
    const int ratio       = (k_heads > 0) ? (v_heads / k_heads) : 1;

    for (int vh = vh_start; vh < vh_end; ++vh) {
        int kh = (ratio > 0) ? (vh / ratio) : 0;
        const float *q_raw = qkv_conv + kh * dk;
        const float *k_raw = qkv_conv + k_dim_total + kh * dk;
        const float *v_h   = qkv_conv + 2 * k_dim_total + vh * dv;
        const float *z_h   = z_buf + vh * dv;

        float q_h[256], k_h[256];
        float q_ss = 1e-6f, k_ss = 1e-6f;
        for (int i = 0; i < dk; ++i) {
            q_ss += q_raw[i] * q_raw[i];
            k_ss += k_raw[i] * k_raw[i];
        }
        float inv_q = 1.0f / (sqrtf(q_ss) * sqrtf((float)dk));
        float inv_k = 1.0f / sqrtf(k_ss);
        for (int i = 0; i < dk; ++i) {
            q_h[i] = q_raw[i] * inv_q;
            k_h[i] = k_raw[i] * inv_k;
        }

        float beta_h  = sigmoid_f32(b_buf[vh]);
        float a_log   = hvx_fp16_to_f32(a_log_fp16[vh]);
        float dt_bias = hvx_fp16_to_f32(dt_bias_fp16[vh]);
        float alpha_h = expf(-expf(a_log) * softplus_f32(a_buf[vh] + dt_bias));

        float *S = rec_state + (size_t)vh * (size_t)(dk * dv);

        float v_pred[256] __attribute__((aligned(128)));
        float delta[256]  __attribute__((aligned(128)));
        float o_h[256]    __attribute__((aligned(128)));

        if (__builtin_expect(dv == 128 && (((uintptr_t)S & 127U) == 0U), 1)) {
            // HVX FP32 fast path: dv=128 = 4 x 128B HVX vectors per row of S
            // Pass 1 is READ-ONLY on S (saves 61.4 MB/tok of DDR writes; S stays warm in 2 MB L2 for Pass 2!)
            const HVX_Vector v_alpha = dn_vsplat_f32(alpha_h);
            HVX_Vector vp0 = Q6_V_vzero();
            HVX_Vector vp1 = Q6_V_vzero();
            HVX_Vector vp2 = Q6_V_vzero();
            HVX_Vector vp3 = Q6_V_vzero();

            int pf0 = (dk < 4) ? dk : 4;
            dn_l2fetch_1d(S, (uint32_t)(pf0 * 512));

            for (int i = 0; i < dk; ++i) {
                if (i + 4 < dk) {
                    dn_l2fetch_1d(S + (size_t)(i + 4) * 128U, 512U);
                }
                HVX_Vector v_ki = dn_vsplat_f32(k_h[i]);
                const HVX_Vector *Sv = (const HVX_Vector *)(S + (size_t)i * 128U);

                vp0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Sv[0], v_ki), vp0));
                vp1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Sv[1], v_ki), vp1));
                vp2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Sv[2], v_ki), vp2));
                vp3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Sv[3], v_ki), vp3));
            }

            ((HVX_Vector *)v_pred)[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vp0, v_alpha));
            ((HVX_Vector *)v_pred)[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vp1, v_alpha));
            ((HVX_Vector *)v_pred)[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vp2, v_alpha));
            ((HVX_Vector *)v_pred)[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vp3, v_alpha));

            for (int j = 0; j < 128; ++j) {
                delta[j] = beta_h * (v_h[j] - v_pred[j]);
            }

            HVX_Vector d0 = ((const HVX_Vector *)delta)[0];
            HVX_Vector d1 = ((const HVX_Vector *)delta)[1];
            HVX_Vector d2 = ((const HVX_Vector *)delta)[2];
            HVX_Vector d3 = ((const HVX_Vector *)delta)[3];

            HVX_Vector vo0 = Q6_V_vzero();
            HVX_Vector vo1 = Q6_V_vzero();
            HVX_Vector vo2 = Q6_V_vzero();
            HVX_Vector vo3 = Q6_V_vzero();

            dn_l2fetch_1d(S, (uint32_t)(pf0 * 512));

            for (int i = 0; i < dk; ++i) {
                if (i + 4 < dk) {
                    dn_l2fetch_1d(S + (size_t)(i + 4) * 128U, 512U);
                }
                HVX_Vector v_ki = dn_vsplat_f32(k_h[i]);
                HVX_Vector v_qi = dn_vsplat_f32(q_h[i]);
                HVX_Vector *Sv  = (HVX_Vector *)(S + (size_t)i * 128U);

                HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Sv[0], v_alpha), Q6_Vqf32_vmpy_VsfVsf(d0, v_ki)));
                HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Sv[1], v_alpha), Q6_Vqf32_vmpy_VsfVsf(d1, v_ki)));
                HVX_Vector s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Sv[2], v_alpha), Q6_Vqf32_vmpy_VsfVsf(d2, v_ki)));
                HVX_Vector s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Sv[3], v_alpha), Q6_Vqf32_vmpy_VsfVsf(d3, v_ki)));
                Sv[0] = s0; Sv[1] = s1; Sv[2] = s2; Sv[3] = s3;

                vo0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(s0, v_qi), vo0));
                vo1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(s1, v_qi), vo1));
                vo2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(s2, v_qi), vo2));
                vo3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(s3, v_qi), vo3));
            }

            ((HVX_Vector *)o_h)[0] = vo0;
            ((HVX_Vector *)o_h)[1] = vo1;
            ((HVX_Vector *)o_h)[2] = vo2;
            ((HVX_Vector *)o_h)[3] = vo3;

            // Cross-head L2 prefetch: warm first 8 rows (4 KB) of next head's recurrent state S
            if (vh + 1 < vh_end) {
                dn_l2fetch_1d(rec_state + (size_t)(vh + 1) * (size_t)(dk * dv), 4096U);
            }
        } else {
            for (int j = 0; j < dv; ++j) v_pred[j] = 0.0f;
            for (int i = 0; i < dk; ++i) {
                float ki = k_h[i];
                float *Si = S + i * dv;
                for (int j = 0; j < dv; ++j) {
                    float sd = alpha_h * Si[j];
                    Si[j] = sd;
                    v_pred[j] += sd * ki;
                }
            }

            for (int j = 0; j < dv; ++j) delta[j] = beta_h * (v_h[j] - v_pred[j]);

            for (int j = 0; j < dv; ++j) o_h[j] = 0.0f;
            for (int i = 0; i < dk; ++i) {
                float ki = k_h[i];
                float qi = q_h[i];
                float *Si = S + i * dv;
                for (int j = 0; j < dv; ++j) {
                    float s_new = Si[j] + ki * delta[j];
                    Si[j] = s_new;
                    o_h[j] += s_new * qi;
                }
            }
        }

        float *oh_out = out_buf + vh * dv;
        if (out_norm_fp16) {
            hvx_rmsnorm(o_h, out_norm_fp16, oh_out, dv, 1e-6f);
            for (int j = 0; j < dv; ++j) {
                float x = -z_h[j];
                float ex = (x < -80.0f) ? 0.0f : (x > 80.0f ? 5.54e34f : 0.0f);
                if (x >= -80.0f && x <= 80.0f) {
                    float z = floorf(x * 1.4426950408889634f + 0.5f);
                    float f = x - z * 0.6931471805599453f;
                    float p = 1.0f + f * (1.0f + f * (0.5f + f * (0.16666667f + f * (0.041666668f + f * 0.008333334f))));
                    uint32_t eb = (uint32_t)((int)z + 127) << 23;
                    float sc; memcpy(&sc, &eb, 4);
                    ex = p * sc;
                }
                oh_out[j] *= 1.0f / (1.0f + ex);
            }
        } else {
            for (int j = 0; j < dv; ++j) {
                float x = -z_h[j];
                float ex = (x < -80.0f) ? 0.0f : (x > 80.0f ? 5.54e34f : 0.0f);
                if (x >= -80.0f && x <= 80.0f) {
                    float z = floorf(x * 1.4426950408889634f + 0.5f);
                    float f = x - z * 0.6931471805599453f;
                    float p = 1.0f + f * (1.0f + f * (0.5f + f * (0.16666667f + f * (0.041666668f + f * 0.008333334f))));
                    uint32_t eb = (uint32_t)((int)z + 127) << 23;
                    float sc; memcpy(&sc, &eb, 4);
                    ex = p * sc;
                }
                oh_out[j] = o_h[j] / (1.0f + ex);
            }
        }
    }
}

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
    int          vh_end)
{
    const int k_dim_total = k_heads * dk;
    const int ratio       = (k_heads > 0) ? (v_heads / k_heads) : 1;

    for (int vh = vh_start; vh < vh_end; ++vh) {
        int kh = (ratio > 0) ? (vh / ratio) : 0;
        const float *k_raw = qkv_conv + k_dim_total + kh * dk;
        const float *v_h   = qkv_conv + 2 * k_dim_total + vh * dv;

        float k_h[256];
        float k_ss = 1e-6f;
        for (int i = 0; i < dk; ++i) k_ss += k_raw[i] * k_raw[i];
        float inv_k = 1.0f / sqrtf(k_ss);
        for (int i = 0; i < dk; ++i) k_h[i] = k_raw[i] * inv_k;

        float alpha_h = alpha_buf[vh];
        float beta_h  = beta_buf[vh];
        float *S = rec_state + (size_t)vh * (size_t)(dk * dv);

        float v_pred[256] __attribute__((aligned(128)));
        float delta[256]  __attribute__((aligned(128)));

        if (__builtin_expect(dv == 128 && (((uintptr_t)S & 127U) == 0U), 1)) {
            const HVX_Vector v_alpha = dn_vsplat_f32(alpha_h);
            HVX_Vector vp0 = Q6_V_vzero(), vp1 = Q6_V_vzero(), vp2 = Q6_V_vzero(), vp3 = Q6_V_vzero();
            int pf0 = (dk < 4) ? dk : 4;
            dn_l2fetch_1d(S, (uint32_t)(pf0 * 512));

            for (int i = 0; i < dk; ++i) {
                if (i + 4 < dk) dn_l2fetch_1d(S + (size_t)(i + 4) * 128U, 512U);
                HVX_Vector v_ki = dn_vsplat_f32(k_h[i]);
                HVX_Vector *Sv  = (HVX_Vector *)(S + (size_t)i * 128U);
                HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Sv[0], v_alpha));
                HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Sv[1], v_alpha));
                HVX_Vector s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Sv[2], v_alpha));
                HVX_Vector s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Sv[3], v_alpha));
                Sv[0] = s0; Sv[1] = s1; Sv[2] = s2; Sv[3] = s3;
                vp0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(s0, v_ki), vp0));
                vp1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(s1, v_ki), vp1));
                vp2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(s2, v_ki), vp2));
                vp3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(s3, v_ki), vp3));
            }
            ((HVX_Vector *)v_pred)[0] = vp0;
            ((HVX_Vector *)v_pred)[1] = vp1;
            ((HVX_Vector *)v_pred)[2] = vp2;
            ((HVX_Vector *)v_pred)[3] = vp3;

            for (int j = 0; j < 128; ++j) delta[j] = beta_h * (v_h[j] - v_pred[j]);
            HVX_Vector d0 = ((const HVX_Vector *)delta)[0];
            HVX_Vector d1 = ((const HVX_Vector *)delta)[1];
            HVX_Vector d2 = ((const HVX_Vector *)delta)[2];
            HVX_Vector d3 = ((const HVX_Vector *)delta)[3];

            dn_l2fetch_1d(S, (uint32_t)(pf0 * 512));
            for (int i = 0; i < dk; ++i) {
                if (i + 4 < dk) dn_l2fetch_1d(S + (size_t)(i + 4) * 128U, 512U);
                HVX_Vector v_ki = dn_vsplat_f32(k_h[i]);
                HVX_Vector *Sv  = (HVX_Vector *)(S + (size_t)i * 128U);
                Sv[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(d0, v_ki), Sv[0]));
                Sv[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(d1, v_ki), Sv[1]));
                Sv[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(d2, v_ki), Sv[2]));
                Sv[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(d3, v_ki), Sv[3]));
            }
        } else {
            for (int j = 0; j < dv; ++j) v_pred[j] = 0.0f;
            for (int i = 0; i < dk; ++i) {
                float ki = k_h[i];
                float *Si = S + i * dv;
                for (int j = 0; j < dv; ++j) {
                    float sd = Si[j] * alpha_h;
                    Si[j] = sd;
                    v_pred[j] += sd * ki;
                }
            }
            for (int j = 0; j < dv; ++j) delta[j] = beta_h * (v_h[j] - v_pred[j]);
            for (int i = 0; i < dk; ++i) {
                float ki = k_h[i];
                float *Si = S + i * dv;
                for (int j = 0; j < dv; ++j) Si[j] += ki * delta[j];
            }
        }
    }
}

//-----------------------------------------------------------------------------
// 4-Bit Quantized GQA KV Cache (Q4_0 group-32 per head)
// Per head slot: [head_dim/2 bytes nibbles | (head_dim/32) x fp16 scales]
//-----------------------------------------------------------------------------
static inline int kv_head_slot_bytes(int head_dim) {
    return (head_dim >> 1) + ((head_dim >> 5) * 2);
}

static void quantize_kv_head_q4(const float *src, uint8_t *dst, int head_dim) {
    int n_g = head_dim >> 5;
    uint8_t  *q_out = dst;
    uint16_t *s_out = (uint16_t *)(dst + (head_dim >> 1));

    for (int g = 0; g < n_g; ++g) {
        const float *xg = src + (g << 5);
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float av = fabsf(xg[j]);
            if (av > amax) amax = av;
        }
        uint16_t s16 = hvx_f32_to_fp16(amax > 0.0f ? (amax / 7.0f) : 0.0f);
        float    sf  = hvx_fp16_to_f32(s16);
        float    inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
        s_out[g] = s16;

        uint8_t *qg = q_out + (g << 4);
        for (int j = 0; j < 32; j += 2) {
            int q0 = (int)lrintf(xg[j] * inv);
            int q1 = (int)lrintf(xg[j + 1] * inv);
            if (q0 < -8) q0 = -8; else if (q0 > 7) q0 = 7;
            if (q1 < -8) q1 = -8; else if (q1 > 7) q1 = 7;
            qg[j >> 1] = (uint8_t)(((q0 + 8) & 0x0F) | (((q1 + 8) & 0x0F) << 4));
        }
    }
}

static float dot_f32_q4_head(const float *q, const uint8_t *k_q4, int head_dim) {
    int n_g = head_dim >> 5;
    const uint16_t *s_in = (const uint16_t *)(k_q4 + (head_dim >> 1));
    float total = 0.0f;
    for (int g = 0; g < n_g; ++g) {
        float sc = hvx_fp16_to_f32(s_in[g]);
        const uint8_t *kg = k_q4 + (g << 4);
        const float   *qg = q + (g << 5);
        float gacc = 0.0f;
        for (int j = 0; j < 32; j += 2) {
            uint8_t b = kg[j >> 1];
            gacc += qg[j]     * (float)((int)(b & 0x0FU) - 8)
                  + qg[j + 1] * (float)((int)((b >> 4) & 0x0FU) - 8);
        }
        total += gacc * sc;
    }
    return total;
}

static void axpy_q4_head(float *acc, const uint8_t *v_q4, float weight, int head_dim) {
    int n_g = head_dim >> 5;
    const uint16_t *s_in = (const uint16_t *)(v_q4 + (head_dim >> 1));
    for (int g = 0; g < n_g; ++g) {
        float ws = weight * hvx_fp16_to_f32(s_in[g]);
        const uint8_t *vg = v_q4 + (g << 4);
        float         *ag = acc + (g << 5);
        for (int j = 0; j < 32; j += 2) {
            uint8_t b = vg[j >> 1];
            ag[j]     += ws * (float)((int)(b & 0x0FU) - 8);
            ag[j + 1] += ws * (float)((int)((b >> 4) & 0x0FU) - 8);
        }
    }
}

void hvx_gqa_kv_append_q4(
    const float *k_vec,
    const float *v_vec,
    uint8_t     *kv_layer_base,
    int          pos,
    int          n_kv_heads,
    int          head_dim)
{
    const int slot_b = kv_head_slot_bytes(head_dim);
    const size_t pos_stride = (size_t)2 * (size_t)n_kv_heads * (size_t)slot_b;
    uint8_t *k_base = kv_layer_base + (size_t)pos * pos_stride;
    uint8_t *v_base = k_base + (size_t)n_kv_heads * (size_t)slot_b;

    for (int kvh = 0; kvh < n_kv_heads; ++kvh) {
        quantize_kv_head_q4(k_vec + kvh * head_dim, k_base + kvh * slot_b, head_dim);
        quantize_kv_head_q4(v_vec + kvh * head_dim, v_base + kvh * slot_b, head_dim);
    }
}

static inline float dn_fast_expf(float x) {
    if (x < -80.0f) return 0.0f;
    if (x >  80.0f) x = 80.0f;
    float z = floorf(x * 1.4426950408889634f + 0.5f);
    float f = x - z * 0.6931471805599453f;
    float p = 1.0f + f * (1.0f + f * (0.5f + f * (0.16666667f + f * (0.041666668f + f * 0.008333334f))));
    uint32_t eb = (uint32_t)((int)z + 127) << 23;
    float sc;
    memcpy(&sc, &eb, 4);
    return p * sc;
}

static inline HVX_Vector dn_vload_unaligned(const void *p) {
    HVX_Vector v;
    memcpy(&v, p, 128);
    return v;
}

static inline void hvx_unpack_q4_256_to_8f32(
    const uint8_t *slot_q4, HVX_Vector v_0f, HVX_Vector v_8, HVX_Vector out[8])
{
    HVX_Vector vp  = dn_vload_unaligned(slot_q4);
    HVX_Vector vlo = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vp, v_0f), v_8);
    HVX_Vector vhi = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f), v_8);
    // Interleave even/odd bytes -> [0..127] in lo, [128..255] in hi
    HVX_VectorPair b_ord = Q6_W_vshuff_VVR(vhi, vlo, -1);

    // First 128 bytes -> out[0..3]
    HVX_VectorPair h0_eo = Q6_Wh_vsxt_Vb(Q6_V_lo_W(b_ord));
    HVX_VectorPair h0    = Q6_W_vshuff_VVR(Q6_V_hi_W(h0_eo), Q6_V_lo_W(h0_eo), -2);
    HVX_VectorPair w0_eo = Q6_Ww_vsxt_Vh(Q6_V_lo_W(h0));
    HVX_VectorPair w0    = Q6_W_vshuff_VVR(Q6_V_hi_W(w0_eo), Q6_V_lo_W(w0_eo), -4);
    HVX_VectorPair w1_eo = Q6_Ww_vsxt_Vh(Q6_V_hi_W(h0));
    HVX_VectorPair w1    = Q6_W_vshuff_VVR(Q6_V_hi_W(w1_eo), Q6_V_lo_W(w1_eo), -4);
    out[0] = Q6_Vsf_equals_Vw(Q6_V_lo_W(w0));
    out[1] = Q6_Vsf_equals_Vw(Q6_V_hi_W(w0));
    out[2] = Q6_Vsf_equals_Vw(Q6_V_lo_W(w1));
    out[3] = Q6_Vsf_equals_Vw(Q6_V_hi_W(w1));

    // Next 128 bytes -> out[4..7]
    HVX_VectorPair h1_eo = Q6_Wh_vsxt_Vb(Q6_V_hi_W(b_ord));
    HVX_VectorPair h1    = Q6_W_vshuff_VVR(Q6_V_hi_W(h1_eo), Q6_V_lo_W(h1_eo), -2);
    HVX_VectorPair w2_eo = Q6_Ww_vsxt_Vh(Q6_V_lo_W(h1));
    HVX_VectorPair w2    = Q6_W_vshuff_VVR(Q6_V_hi_W(w2_eo), Q6_V_lo_W(w2_eo), -4);
    HVX_VectorPair w3_eo = Q6_Ww_vsxt_Vh(Q6_V_hi_W(h1));
    HVX_VectorPair w3    = Q6_W_vshuff_VVR(Q6_V_hi_W(w3_eo), Q6_V_lo_W(w3_eo), -4);
    out[4] = Q6_Vsf_equals_Vw(Q6_V_lo_W(w2));
    out[5] = Q6_Vsf_equals_Vw(Q6_V_hi_W(w2));
    out[6] = Q6_Vsf_equals_Vw(Q6_V_lo_W(w3));
    out[7] = Q6_Vsf_equals_Vw(Q6_V_hi_W(w3));
}

void hvx_gqa_attention_q4_range(
    const float   *q_vec,
    const uint8_t *kv_layer_base,
    float         *out_vec,
    int            pos,
    int            n_heads,
    int            n_kv_heads,
    int            head_dim,
    int            h_start,
    int            h_end)
{
    const int slot_b = kv_head_slot_bytes(head_dim);
    const size_t pos_stride = (size_t)2 * (size_t)n_kv_heads * (size_t)slot_b;
    const int group_ratio = n_heads / n_kv_heads;
    const float scale = 1.0f / sqrtf((float)head_dim);

    if (__builtin_expect(head_dim == 256, 1)) {
        const HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0F);
        const HVX_Vector v_8  = Q6_Vb_vsplat_R(8);

        for (int h = h_start; h < h_end; ++h) {
            const int kvh = h / group_ratio;
            const float *qh = q_vec + h * 256;
            float *oh = out_vec + h * 256;

            HVX_Vector vq[8], vo[8];
            for (int g = 0; g < 8; ++g) {
                vq[g] = dn_vload_unaligned(qh + g * 32);
                vo[g] = Q6_V_vzero();
            }

            float m_max = -1e30f;
            float l_sum = 0.0f;

            for (int t = 0; t <= pos; ++t) {
                if (t + 4 <= pos) {
                    const uint8_t *pf_k = kv_layer_base + (size_t)(t + 4) * pos_stride + (size_t)kvh * (size_t)slot_b;
                    const uint8_t *pf_v = kv_layer_base + (size_t)(t + 4) * pos_stride + (size_t)(n_kv_heads + kvh) * (size_t)slot_b;
                    dn_l2fetch_1d(pf_k, (uint32_t)slot_b);
                    dn_l2fetch_1d(pf_v, (uint32_t)slot_b);
                }
                const uint8_t *k_slot = kv_layer_base + (size_t)t * pos_stride + (size_t)kvh * (size_t)slot_b;
                const uint8_t *v_slot = kv_layer_base + (size_t)t * pos_stride + (size_t)(n_kv_heads + kvh) * (size_t)slot_b;

                // Pure-HVX Q . K_q4 (256 dims = 8 groups of 32)
                HVX_Vector vk[8];
                hvx_unpack_q4_256_to_8f32(k_slot, v_0f, v_8, vk);
                const uint16_t *ks = (const uint16_t *)(k_slot + 128);
                HVX_Vector v_dot = Q6_V_vzero();
                for (int g = 0; g < 8; ++g) {
                    HVX_Vector vsc = dn_vsplat_f32(hvx_fp16_to_f32(ks[g]));
                    HVX_Vector vks = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vk[g], vsc));
                    v_dot = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vq[g], vks), v_dot));
                }
                float score = dn_hsum_f32(v_dot) * scale;

                if (score > m_max) {
                    float rescale = dn_fast_expf(m_max - score);
                    l_sum *= rescale;
                    HVX_Vector vr = dn_vsplat_f32(rescale);
                    for (int g = 0; g < 8; ++g) {
                        vo[g] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vo[g], vr));
                    }
                    m_max = score;
                }
                float p = dn_fast_expf(score - m_max);
                l_sum += p;

                // Pure-HVX O += p * V_q4 (256 dims = 8 groups of 32)
                HVX_Vector vv[8];
                hvx_unpack_q4_256_to_8f32(v_slot, v_0f, v_8, vv);
                const uint16_t *vs = (const uint16_t *)(v_slot + 128);
                for (int g = 0; g < 8; ++g) {
                    HVX_Vector vws = dn_vsplat_f32(p * hvx_fp16_to_f32(vs[g]));
                    vo[g] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vv[g], vws), vo[g]));
                }
            }

            float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            HVX_Vector vil = dn_vsplat_f32(inv_l);
            for (int g = 0; g < 8; ++g) {
                HVX_Vector vout = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vo[g], vil));
                memcpy(oh + g * 32, &vout, 128);
            }
        }
        return;
    }

    for (int h = h_start; h < h_end; ++h) {
        const int kvh = h / group_ratio;
        const float *qh = q_vec + h * head_dim;
        float *oh = out_vec + h * head_dim;
        for (int d = 0; d < head_dim; ++d) oh[d] = 0.0f;

        // Online softmax over t = 0..pos (FlashDecoding)
        float m_max = -1e30f;
        float l_sum = 0.0f;

        for (int t = 0; t <= pos; ++t) {
            const uint8_t *k_slot = kv_layer_base + (size_t)t * pos_stride + (size_t)kvh * (size_t)slot_b;
            const uint8_t *v_slot = kv_layer_base + (size_t)t * pos_stride
                                  + (size_t)(n_kv_heads + kvh) * (size_t)slot_b;

            float score = dot_f32_q4_head(qh, k_slot, head_dim) * scale;
            if (score > m_max) {
                float rescale = dn_fast_expf(m_max - score);
                l_sum *= rescale;
                for (int d = 0; d < head_dim; ++d) oh[d] *= rescale;
                m_max = score;
            }
            float p = dn_fast_expf(score - m_max);
            l_sum += p;
            axpy_q4_head(oh, v_slot, p, head_dim);
        }

        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        for (int d = 0; d < head_dim; ++d) oh[d] *= inv_l;
    }
}
