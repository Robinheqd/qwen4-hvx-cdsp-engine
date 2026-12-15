//=============================================================================
// hvx_gemv.c - Hexagon v79 128B HVX fused dequantize + dot-product GEMV kernels
// Formats: Q4_0 (group-32), Q2_MIX (group-32/64 + fp16 zero), Q6_K, FP16
//=============================================================================

#include <math.h>
#include <stdint.h>
#include <string.h>

#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>

#include "hvx_kernels.h"

static inline int align_up_int(int n, int a) {
    return (n + a - 1) & ~(a - 1);
}

static uint32_t g_hvx_scalar_fallbacks[4] = {0, 0, 0, 0};

void hvx_gemv_reset_fallbacks(void) {
    for (int i = 0; i < 4; ++i) __atomic_store_n(&g_hvx_scalar_fallbacks[i], 0U, __ATOMIC_RELAXED);
}

uint32_t hvx_gemv_get_fallbacks_total(void) {
    return __atomic_load_n(&g_hvx_scalar_fallbacks[0], __ATOMIC_RELAXED)
         + __atomic_load_n(&g_hvx_scalar_fallbacks[1], __ATOMIC_RELAXED)
         + __atomic_load_n(&g_hvx_scalar_fallbacks[2], __ATOMIC_RELAXED)
         + __atomic_load_n(&g_hvx_scalar_fallbacks[3], __ATOMIC_RELAXED);
}

static inline void hvx_l2fetch_1d(const void *addr, uint32_t bytes) {
    if (bytes == 0U) return;
    if (bytes > 65535U) bytes = 65535U;
    uint64_t param = ((uint64_t)bytes << 32) | ((uint64_t)bytes << 16) | 1ULL;
    Q6_l2fetch_AP((void *)addr, param);
}

// In-register 32-lane HVX FP32 horizontal sum (zero stack spill)
static inline float hvx_hsum_f32(HVX_Vector v) {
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

// Fast inline IEEE 754 binary16 -> binary32 (normal/zero fast path)
static inline float fast_fp16_to_f32(uint16_t h) {
    uint32_t exp = (h >> 10) & 0x1FU;
    if (__builtin_expect(exp != 0U && exp != 31U, 1)) {
        uint32_t bits = (((uint32_t)h & 0x8000U) << 16)
                      | ((exp + 112U) << 23)
                      | (((uint32_t)h & 0x03FFU) << 13);
        float f;
        memcpy(&f, &bits, sizeof(f));
        return f;
    }
    if ((h & 0x7FFFU) == 0U) {
        uint32_t bits = ((uint32_t)h & 0x8000U) << 16;
        float f;
        memcpy(&f, &bits, sizeof(f));
        return f;
    }
    return hvx_fp16_to_f32(h);
}

// IEEE 754 binary16 -> binary32 conversion
float hvx_fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000U) << 16;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x03FFU;
    uint32_t bits;

    if (exp == 0U) {
        if (mant == 0U) {
            bits = sign;
        } else {
            exp = 127U - 14U;
            while ((mant & 0x0400U) == 0U) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFU;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31U) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + (127U - 15U)) << 23) | (mant << 13);
    }

    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

uint16_t hvx_f32_to_fp16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000U;
    int32_t  exp  = (int32_t)((bits >> 23) & 0xFFU) - 127 + 15;
    uint32_t mant = (bits >> 13) & 0x03FFU;

    if (exp <= 0) {
        return (uint16_t)sign;
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00U);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

//-----------------------------------------------------------------------------
// Dynamic Q8 activation quantization (group-32) + group sums for Q2_MIX zero
//-----------------------------------------------------------------------------
void hvx_quantize_x_q8_32(
    const float *x,
    int          K,
    int          K_pad,
    int8_t      *xq_out,
    int8_t      *xq_q4_out,
    int8_t      *xq_q2_out,
    float       *x_scales_out,
    float       *x_sum32_out,
    float       *x_sum64_out)
{
    int n_g32 = K_pad >> 5;
    for (int g = 0; g < n_g32; ++g) {
        int base = g << 5;
        float amax = 0.0f;
        float gsum = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float v = (base + j < K) ? x[base + j] : 0.0f;
            float av = fabsf(v);
            if (av > amax) amax = av;
            gsum += v;
        }
        float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        x_scales_out[g] = sc;
        if (x_sum32_out) x_sum32_out[g] = gsum;

        for (int j = 0; j < 32; ++j) {
            float v = (base + j < K) ? x[base + j] : 0.0f;
            int q = (int)lrintf(v * inv_sc);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            xq_out[base + j] = (int8_t)q;
        }
    }

    if (x_sum64_out && x_sum32_out) {
        int n_g64 = K_pad >> 6;
        for (int g = 0; g < n_g64; ++g) {
            x_sum64_out[g] = x_sum32_out[2 * g] + x_sum32_out[2 * g + 1];
        }
    }

    // Pre-deinterleave for Q4_0 (per 256-elem chunk: 128 even, 128 odd)
    if (xq_q4_out) {
        int n_c256 = K_pad >> 8;
        for (int c = 0; c < n_c256; ++c) {
            const int8_t *src = xq_out + (c << 8);
            int8_t *dst_e = xq_q4_out + (c << 8);
            int8_t *dst_o = dst_e + 128;
            for (int j = 0; j < 128; ++j) {
                dst_e[j] = src[2 * j + 0];
                dst_o[j] = src[2 * j + 1];
            }
        }
    }

    // Pre-deinterleave for Q2_MIX (per 512-elem chunk: 4 x 128B mod-4 planes)
    if (xq_q2_out) {
        int n_c512 = K_pad >> 9;
        for (int c = 0; c < n_c512; ++c) {
            const int8_t *src = xq_out + (c << 9);
            int8_t *d0 = xq_q2_out + (c << 9);
            int8_t *d1 = d0 + 128;
            int8_t *d2 = d0 + 256;
            int8_t *d3 = d0 + 384;
            for (int j = 0; j < 128; ++j) {
                d0[j] = src[4 * j + 0];
                d1[j] = src[4 * j + 1];
                d2[j] = src[4 * j + 2];
                d3[j] = src[4 * j + 3];
            }
        }
    }
}

//-----------------------------------------------------------------------------
// HVX Q4_0 GEMV (group-32, split-plane 128B aligned, zero weight shuffles)
//-----------------------------------------------------------------------------
void hvx_gemv_q4_0_range(
    const uint8_t *w_blob,
    int            rows,
    int            cols,
    const int8_t  *xq_q4,
    const float   *x_scales,
    float         *y_out,
    int            row_start,
    int            row_end)
{
    const int k_pad      = align_up_int(cols, 256);
    const int q_stride   = k_pad >> 1; // multiple of 128B
    const int s_stride   = k_pad >> 5; // fp16 scales per row
    const int plane_q_sz = align_up_int(rows * q_stride, 128);

    const uint8_t  *plane_q = w_blob;
    const uint16_t *plane_s = (const uint16_t *)(w_blob + plane_q_sz);

    const HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_8  = Q6_Vb_vsplat_R(8);
    const int n_chunks256 = k_pad >> 8;
    const int use_vec_red = ((n_chunks256 & 7) == 0) && ((s_stride & 63) == 0);
    const int use_vec_c1  = (n_chunks256 == 1) && (s_stride == 8) && (((uintptr_t)plane_s & 127U) == 0U);
    const int use_vec_c2  = (n_chunks256 == 2) && (s_stride == 16) && (((uintptr_t)plane_s & 127U) == 0U);

    int32_t lane_buf[32] __attribute__((aligned(128)));

    // Prime L2 cache for first 4 rows
    if (row_start < row_end) {
        int pf_rows = (row_end - row_start < 4) ? (row_end - row_start) : 4;
        hvx_l2fetch_1d(plane_q + (size_t)row_start * (size_t)q_stride, (uint32_t)(pf_rows * q_stride));
        hvx_l2fetch_1d(plane_s + (size_t)row_start * (size_t)s_stride, (uint32_t)(pf_rows * s_stride * 2));
    }

    // Fast path for cols==256 (e.g., Hyper-Connections mix_up [8192, 256]):
    // Process 8 rows per 128B scale load (zero stack spills, zero scalar FP16 conversions!)
    if (__builtin_expect(use_vec_c1, 0)) {
        float xs_rep[32] __attribute__((aligned(128)));
        for (int i = 0; i < 8; ++i) {
            xs_rep[i] = xs_rep[8 + i] = xs_rep[16 + i] = xs_rep[24 + i] = x_scales[i];
        }
        const HVX_Vector v_xs = *(const HVX_Vector *)xs_rep;
        const HVX_Vector * restrict xv = (const HVX_Vector *)xq_q4;
        const HVX_Vector xv0 = xv[0];
        const HVX_Vector xv1 = xv[1];

        int r = row_start;
        // Align r up to multiple of 8 so plane_s + r*8 is 128B aligned
        while (r < row_end && (r & 7) != 0) {
            const HVX_Vector * restrict wq = (const HVX_Vector *)(plane_q + (size_t)r * 128U);
            const uint16_t   * restrict ws = plane_s + (size_t)r * 8U;
            HVX_Vector vp     = wq[0];
            HVX_Vector v_even = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vp, v_0f), v_8);
            HVX_Vector v_odd  = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f), v_8);
            HVX_Vector dot_v  = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(v_even, xv0), v_odd, xv1);
            *(HVX_Vector *)lane_buf = dot_v;
            float acc = 0.0f;
            for (int g = 0; g < 8; ++g) {
                int32_t gdot = lane_buf[4 * g + 0] + lane_buf[4 * g + 1]
                             + lane_buf[4 * g + 2] + lane_buf[4 * g + 3];
                acc += (float)gdot * fast_fp16_to_f32(ws[g]) * x_scales[g];
            }
            y_out[r++] = acc;
        }
        for (; r + 7 < row_end; r += 8) {
            if (r + 16 < row_end) {
                hvx_l2fetch_1d(plane_q + (size_t)(r + 8) * 128U, 1024U);
                hvx_l2fetch_1d(plane_s + (size_t)(r + 8) * 8U, 128U);
            }
            const HVX_Vector * restrict wq = (const HVX_Vector *)(plane_q + (size_t)r * 128U);
            const HVX_Vector * restrict ws_v = (const HVX_Vector *)(plane_s + (size_t)r * 8U);
            HVX_VectorPair sp_eo  = Q6_Wsf_vcvt_Vhf(ws_v[0]);
            HVX_VectorPair sp_ord = Q6_W_vshuff_VVR(Q6_V_hi_W(sp_eo), Q6_V_lo_W(sp_eo), -4);
            HVX_Vector v_ws[2]    = { Q6_V_lo_W(sp_ord), Q6_V_hi_W(sp_ord) };

            for (int half = 0; half < 2; ++half) {
                HVX_Vector d4[4];
                for (int i = 0; i < 4; ++i) {
                    HVX_Vector vp     = wq[half * 4 + i];
                    HVX_Vector v_even = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vp, v_0f), v_8);
                    HVX_Vector v_odd  = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f), v_8);
                    HVX_Vector dv     = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(v_even, xv0), v_odd, xv1);
                    HVX_Vector d2     = Q6_Vw_vadd_VwVw(dv, Q6_V_vror_VR(dv, 4));
                    d4[i]             = Q6_Vw_vadd_VwVw(d2, Q6_V_vror_VR(d2, 8));
                }
                HVX_Vector a01  = Q6_V_lo_W(Q6_W_vdeal_VVR(d4[1], d4[0], -4));
                HVX_Vector a23  = Q6_V_lo_W(Q6_W_vdeal_VVR(d4[3], d4[2], -4));
                HVX_Vector gd   = Q6_Vsf_equals_Vw(Q6_V_lo_W(Q6_W_vdeal_VVR(a23, a01, -4)));
                HVX_Vector sc   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_ws[half], v_xs));
                HVX_Vector pr   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(gd, sc));
                // Reduce each 8-lane row group in registers -> lanes 0, 8, 16, 24
                pr = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(pr, Q6_V_vror_VR(pr, 4)));
                pr = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(pr, Q6_V_vror_VR(pr, 8)));
                pr = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(pr, Q6_V_vror_VR(pr, 16)));
                int32_t b0 = Q6_R_vextract_VR(pr, 0);
                int32_t b1 = Q6_R_vextract_VR(pr, 32);
                int32_t b2 = Q6_R_vextract_VR(pr, 64);
                int32_t b3 = Q6_R_vextract_VR(pr, 96);
                memcpy(&y_out[r + half * 4 + 0], &b0, 4);
                memcpy(&y_out[r + half * 4 + 1], &b1, 4);
                memcpy(&y_out[r + half * 4 + 2], &b2, 4);
                memcpy(&y_out[r + half * 4 + 3], &b3, 4);
            }
        }
        for (; r < row_end; ++r) {
            const HVX_Vector * restrict wq = (const HVX_Vector *)(plane_q + (size_t)r * 128U);
            const uint16_t   * restrict ws = plane_s + (size_t)r * 8U;
            HVX_Vector vp     = wq[0];
            HVX_Vector v_even = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vp, v_0f), v_8);
            HVX_Vector v_odd  = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f), v_8);
            HVX_Vector dot_v  = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(v_even, xv0), v_odd, xv1);
            *(HVX_Vector *)lane_buf = dot_v;
            float acc = 0.0f;
            for (int g = 0; g < 8; ++g) {
                int32_t gdot = lane_buf[4 * g + 0] + lane_buf[4 * g + 1]
                             + lane_buf[4 * g + 2] + lane_buf[4 * g + 3];
                acc += (float)gdot * fast_fp16_to_f32(ws[g]) * x_scales[g];
            }
            y_out[r] = acc;
        }
        return;
    }

    // Fast path for cols==512 (e.g., shared_expert.down_proj & L0/1/38/39 experts down_proj [2048, 512]):
    // Process 4 rows per 128B scale load (zero stack spills, zero scalar FP16 conversions!)
    if (__builtin_expect(use_vec_c2, 0)) {
        float xs_rep[32] __attribute__((aligned(128)));
        for (int i = 0; i < 16; ++i) xs_rep[i] = xs_rep[16 + i] = x_scales[i];
        const HVX_Vector v_xs = *(const HVX_Vector *)xs_rep;
        const HVX_Vector * restrict xv = (const HVX_Vector *)xq_q4;
        const HVX_Vector xv0 = xv[0], xv1 = xv[1], xv2 = xv[2], xv3 = xv[3];

        int r = row_start;
        while (r < row_end && (r & 3) != 0) {
            const HVX_Vector * restrict wq = (const HVX_Vector *)(plane_q + (size_t)r * 256U);
            const uint16_t   * restrict ws = plane_s + (size_t)r * 16U;
            float acc = 0.0f;
            for (int c = 0; c < 2; ++c) {
                HVX_Vector vp     = wq[c];
                HVX_Vector v_even = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vp, v_0f), v_8);
                HVX_Vector v_odd  = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f), v_8);
                HVX_Vector dot_v  = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(v_even, xv[2 * c + 0]), v_odd, xv[2 * c + 1]);
                *(HVX_Vector *)lane_buf = dot_v;
                int gb = c << 3;
                for (int g = 0; g < 8; ++g) {
                    int32_t gdot = lane_buf[4 * g + 0] + lane_buf[4 * g + 1]
                                 + lane_buf[4 * g + 2] + lane_buf[4 * g + 3];
                    acc += (float)gdot * fast_fp16_to_f32(ws[gb + g]) * x_scales[gb + g];
                }
            }
            y_out[r++] = acc;
        }
        for (; r + 3 < row_end; r += 4) {
            if (r + 8 < row_end) {
                hvx_l2fetch_1d(plane_q + (size_t)(r + 4) * 256U, 1024U);
                hvx_l2fetch_1d(plane_s + (size_t)(r + 4) * 16U,  128U);
            }
            const HVX_Vector * restrict wq   = (const HVX_Vector *)(plane_q + (size_t)r * 256U);
            const HVX_Vector * restrict ws_v = (const HVX_Vector *)(plane_s + (size_t)r * 16U);
            HVX_VectorPair sp_eo  = Q6_Wsf_vcvt_Vhf(ws_v[0]);
            HVX_VectorPair sp_ord = Q6_W_vshuff_VVR(Q6_V_hi_W(sp_eo), Q6_V_lo_W(sp_eo), -4);
            HVX_Vector v_ws[2]    = { Q6_V_lo_W(sp_ord), Q6_V_hi_W(sp_ord) };

            for (int half = 0; half < 2; ++half) {
                HVX_Vector d4[4];
                for (int ri = 0; ri < 2; ++ri) {
                    HVX_Vector vp0 = wq[(half * 2 + ri) * 2 + 0];
                    HVX_Vector dv0 = Q6_Vw_vrmpyacc_VwVbVb(
                        Q6_Vw_vrmpy_VbVb(Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vp0, v_0f), v_8), xv0),
                        Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp0, 4), v_0f), v_8), xv1);
                    HVX_Vector d20 = Q6_Vw_vadd_VwVw(dv0, Q6_V_vror_VR(dv0, 4));
                    d4[ri * 2 + 0] = Q6_Vw_vadd_VwVw(d20, Q6_V_vror_VR(d20, 8));

                    HVX_Vector vp1 = wq[(half * 2 + ri) * 2 + 1];
                    HVX_Vector dv1 = Q6_Vw_vrmpyacc_VwVbVb(
                        Q6_Vw_vrmpy_VbVb(Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vp1, v_0f), v_8), xv2),
                        Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp1, 4), v_0f), v_8), xv3);
                    HVX_Vector d21 = Q6_Vw_vadd_VwVw(dv1, Q6_V_vror_VR(dv1, 4));
                    d4[ri * 2 + 1] = Q6_Vw_vadd_VwVw(d21, Q6_V_vror_VR(d21, 8));
                }
                HVX_Vector a01 = Q6_V_lo_W(Q6_W_vdeal_VVR(d4[1], d4[0], -4));
                HVX_Vector a23 = Q6_V_lo_W(Q6_W_vdeal_VVR(d4[3], d4[2], -4));
                HVX_Vector gd  = Q6_Vsf_equals_Vw(Q6_V_lo_W(Q6_W_vdeal_VVR(a23, a01, -4)));
                HVX_Vector sc  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_ws[half], v_xs));
                HVX_Vector pr  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(gd, sc));
                // Reduce two 16-lane row halves in registers -> lanes 0 and 16
                pr = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(pr, Q6_V_vror_VR(pr, 4)));
                pr = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(pr, Q6_V_vror_VR(pr, 8)));
                pr = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(pr, Q6_V_vror_VR(pr, 16)));
                pr = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(pr, Q6_V_vror_VR(pr, 32)));
                int32_t b0 = Q6_R_vextract_VR(pr, 0);
                int32_t b1 = Q6_R_vextract_VR(pr, 64);
                memcpy(&y_out[r + half * 2 + 0], &b0, 4);
                memcpy(&y_out[r + half * 2 + 1], &b1, 4);
            }
        }
        for (; r < row_end; ++r) {
            const HVX_Vector * restrict wq = (const HVX_Vector *)(plane_q + (size_t)r * 256U);
            const uint16_t   * restrict ws = plane_s + (size_t)r * 16U;
            float acc = 0.0f;
            for (int c = 0; c < 2; ++c) {
                HVX_Vector vp     = wq[c];
                HVX_Vector v_even = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vp, v_0f), v_8);
                HVX_Vector v_odd  = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f), v_8);
                HVX_Vector dot_v  = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(v_even, xv[2 * c + 0]), v_odd, xv[2 * c + 1]);
                *(HVX_Vector *)lane_buf = dot_v;
                int gb = c << 3;
                for (int g = 0; g < 8; ++g) {
                    int32_t gdot = lane_buf[4 * g + 0] + lane_buf[4 * g + 1]
                                 + lane_buf[4 * g + 2] + lane_buf[4 * g + 3];
                    acc += (float)gdot * fast_fp16_to_f32(ws[gb + g]) * x_scales[gb + g];
                }
            }
            y_out[r] = acc;
        }
        return;
    }

    for (int r = row_start; r < row_end; ++r) {
        if (r + 4 < row_end) {
            hvx_l2fetch_1d(plane_q + (size_t)(r + 4) * (size_t)q_stride, (uint32_t)q_stride);
            hvx_l2fetch_1d(plane_s + (size_t)(r + 4) * (size_t)s_stride, (uint32_t)(s_stride * 2));
        }
        const HVX_Vector * restrict wq = (const HVX_Vector *)(plane_q + (size_t)r * (size_t)q_stride);
        const uint16_t   * restrict ws = plane_s + (size_t)r * (size_t)s_stride;
        const HVX_Vector * restrict xv = (const HVX_Vector *)xq_q4;

        if (__builtin_expect(use_vec_red, 1)) {
            // Zero-spill HVX reduction: 8 chunks (2048 weights = 64 groups = 128B FP16 scales) per iter
            const HVX_Vector * restrict ws_v = (const HVX_Vector *)ws;
            const HVX_Vector * restrict xs_v = (const HVX_Vector *)x_scales;
            HVX_Vector v_acc = Q6_V_vzero();
            const int n_b2048 = n_chunks256 >> 3;

            for (int b = 0; b < n_b2048; ++b) {
                int cb = b << 3;
                // Convert 64 FP16 scales -> 2 x 32 FP32 scales in order [0..31], [32..63]
                HVX_VectorPair sp_eo = Q6_Wsf_vcvt_Vhf(ws_v[b]);
                HVX_VectorPair sp_ord = Q6_W_vshuff_VVR(Q6_V_hi_W(sp_eo), Q6_V_lo_W(sp_eo), -4);
                HVX_Vector v_ws0 = Q6_V_lo_W(sp_ord);
                HVX_Vector v_ws1 = Q6_V_hi_W(sp_ord);

                // First 4 chunks -> 32 group sums
                HVX_Vector d4[4];
                for (int i = 0; i < 4; ++i) {
                    int c = cb + i;
                    HVX_Vector vp     = wq[c];
                    HVX_Vector v_even = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vp, v_0f), v_8);
                    HVX_Vector v_odd  = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f), v_8);
                    HVX_Vector dv     = Q6_Vw_vrmpy_VbVb(v_even, xv[2 * c + 0]);
                    dv                = Q6_Vw_vrmpyacc_VwVbVb(dv, v_odd, xv[2 * c + 1]);
                    HVX_Vector d2     = Q6_Vw_vadd_VwVw(dv, Q6_V_vror_VR(dv, 4));
                    d4[i]             = Q6_Vw_vadd_VwVw(d2, Q6_V_vror_VR(d2, 8));
                }
                HVX_Vector a01   = Q6_V_lo_W(Q6_W_vdeal_VVR(d4[1], d4[0], -4));
                HVX_Vector a23   = Q6_V_lo_W(Q6_W_vdeal_VVR(d4[3], d4[2], -4));
                HVX_Vector gd0   = Q6_Vsf_equals_Vw(Q6_V_lo_W(Q6_W_vdeal_VVR(a23, a01, -4)));
                HVX_Vector sc0   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_ws0, xs_v[2 * b + 0]));
                v_acc            = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(gd0, sc0), v_acc));

                // Next 4 chunks -> 32 group sums
                for (int i = 0; i < 4; ++i) {
                    int c = cb + 4 + i;
                    HVX_Vector vp     = wq[c];
                    HVX_Vector v_even = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vp, v_0f), v_8);
                    HVX_Vector v_odd  = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f), v_8);
                    HVX_Vector dv     = Q6_Vw_vrmpy_VbVb(v_even, xv[2 * c + 0]);
                    dv                = Q6_Vw_vrmpyacc_VwVbVb(dv, v_odd, xv[2 * c + 1]);
                    HVX_Vector d2     = Q6_Vw_vadd_VwVw(dv, Q6_V_vror_VR(dv, 4));
                    d4[i]             = Q6_Vw_vadd_VwVw(d2, Q6_V_vror_VR(d2, 8));
                }
                HVX_Vector b01   = Q6_V_lo_W(Q6_W_vdeal_VVR(d4[1], d4[0], -4));
                HVX_Vector b23   = Q6_V_lo_W(Q6_W_vdeal_VVR(d4[3], d4[2], -4));
                HVX_Vector gd1   = Q6_Vsf_equals_Vw(Q6_V_lo_W(Q6_W_vdeal_VVR(b23, b01, -4)));
                HVX_Vector sc1   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_ws1, xs_v[2 * b + 1]));
                v_acc            = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(gd1, sc1), v_acc));
            }
            y_out[r] = hvx_hsum_f32(v_acc);
            continue;
        }

        if (r == row_start) __atomic_fetch_add(&g_hvx_scalar_fallbacks[0], 1U, __ATOMIC_RELAXED);
        float acc = 0.0f;
        for (int c = 0; c < n_chunks256; ++c) {
            HVX_Vector vp     = wq[c]; // 128B = 256 packed 4-bit weights
            HVX_Vector v_even = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vp, v_0f), v_8);
            HVX_Vector v_odd  = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f), v_8);

            HVX_Vector dot_v = Q6_Vw_vrmpy_VbVb(v_even, xv[2 * c + 0]);
            dot_v            = Q6_Vw_vrmpyacc_VwVbVb(dot_v, v_odd, xv[2 * c + 1]);
            *(HVX_Vector *)lane_buf = dot_v;

            int g_base = c << 3; // 8 groups of 32 -> 4 int32 lanes per group
            for (int g = 0; g < 8; ++g) {
                int32_t gdot = lane_buf[4 * g + 0] + lane_buf[4 * g + 1]
                             + lane_buf[4 * g + 2] + lane_buf[4 * g + 3];
                acc += (float)gdot * fast_fp16_to_f32(ws[g_base + g]) * x_scales[g_base + g];
            }
        }
        y_out[r] = acc;
    }
}

//-----------------------------------------------------------------------------
// HVX Q2_MIX GEMV (2-bit asymmetric, group-32/64, zero weight shuffles)
//-----------------------------------------------------------------------------
void hvx_gemv_q2_mix_range(
    const uint8_t *w_blob,
    int            rows,
    int            cols,
    int            block_size,
    const int8_t  *xq_q2,
    const float   *x_scales,
    const float   *x_sum_grp,
    float         *y_out,
    int            row_start,
    int            row_end)
{
    const int k_pad      = align_up_int(cols, 512);
    const int q_stride   = k_pad >> 2; // multiple of 128B
    const int n_grp      = k_pad / block_size;
    const int plane_q_sz = align_up_int(rows * q_stride, 128);

    const uint8_t  *plane_q  = w_blob;
    const uint16_t *plane_sz = (const uint16_t *)(w_blob + plane_q_sz);

    const HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    const int n_chunks512 = k_pad >> 9;
    const int use_vec32    = (block_size == 32) && ((n_chunks512 & 1) == 0) && ((n_grp & 31) == 0);
    const int use_vec32_c1 = (block_size == 32) && (n_chunks512 == 1) && (n_grp == 16)
                          && (((uintptr_t)plane_sz & 127U) == 0U);
    const int use_vec64    = (block_size == 64) && ((n_chunks512 & 3) == 0) && ((n_grp & 31) == 0)
                          && (((uintptr_t)plane_sz & 127U) == 0U);
    const int use_vec64_c1 = (block_size == 64) && (n_chunks512 == 1) && (n_grp == 8)
                          && (((uintptr_t)plane_sz & 127U) == 0U);

    int32_t lane_buf[32] __attribute__((aligned(128)));

    if (row_start < row_end) {
        int pf_rows = (row_end - row_start < 4) ? (row_end - row_start) : 4;
        hvx_l2fetch_1d(plane_q + (size_t)row_start * (size_t)q_stride, (uint32_t)(pf_rows * q_stride));
        hvx_l2fetch_1d(plane_sz + (size_t)row_start * (size_t)(n_grp * 2), (uint32_t)(pf_rows * n_grp * 4));
    }

    // Fast path for cols==512, block_size==32 (MoE routed experts down_proj [2048, 512]):
    // Process 2 rows per 128B [sc,zr] load (zero stack spills, zero scalar FP16 conversions!)
    if (__builtin_expect(use_vec32_c1, 0)) {
        float xs_rep[32]  __attribute__((aligned(128)));
        float xsm_rep[32] __attribute__((aligned(128)));
        for (int i = 0; i < 16; ++i) {
            xs_rep[i]  = xs_rep[16 + i]  = x_scales[i];
            xsm_rep[i] = xsm_rep[16 + i] = x_sum_grp[i];
        }
        const HVX_Vector v_xs  = *(const HVX_Vector *)xs_rep;
        const HVX_Vector v_xsm = *(const HVX_Vector *)xsm_rep;
        const HVX_Vector * restrict xv = (const HVX_Vector *)xq_q2;
        const HVX_Vector xv0 = xv[0], xv1 = xv[1], xv2 = xv[2], xv3 = xv[3];

        int r = row_start;
        // Align r to even so plane_sz + r*32 is 128B aligned
        if (r < row_end && (r & 1) != 0) {
            const HVX_Vector * restrict wq  = (const HVX_Vector *)(plane_q + (size_t)r * 128U);
            const uint16_t   * restrict wsz = plane_sz + (size_t)r * 32U;
            HVX_Vector vp = wq[0];
            HVX_Vector d  = Q6_Vw_vrmpy_VubVb(Q6_V_vand_VV(vp, v_03), xv0);
            d = Q6_Vw_vrmpyacc_VwVubVb(d, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 2), v_03), xv1);
            d = Q6_Vw_vrmpyacc_VwVubVb(d, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_03), xv2);
            d = Q6_Vw_vrmpyacc_VwVubVb(d, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 6), v_03), xv3);
            *(HVX_Vector *)lane_buf = d;
            float acc = 0.0f;
            for (int g = 0; g < 16; ++g) {
                int32_t gdot = lane_buf[2 * g + 0] + lane_buf[2 * g + 1];
                acc += fast_fp16_to_f32(wsz[2 * g + 0]) * ((float)gdot * x_scales[g])
                     + fast_fp16_to_f32(wsz[2 * g + 1]) * x_sum_grp[g];
            }
            y_out[r++] = acc;
        }
        for (; r + 1 < row_end; r += 2) {
            if (r + 6 < row_end) {
                hvx_l2fetch_1d(plane_q  + (size_t)(r + 4) * 128U, 256U);
                hvx_l2fetch_1d(plane_sz + (size_t)(r + 4) * 32U,  128U);
            }
            const HVX_Vector * restrict wq    = (const HVX_Vector *)(plane_q + (size_t)r * 128U);
            const HVX_Vector * restrict wsz_v = (const HVX_Vector *)(plane_sz + (size_t)r * 32U);

            HVX_Vector vp0 = wq[0];
            HVX_Vector d0  = Q6_Vw_vrmpy_VubVb(Q6_V_vand_VV(vp0, v_03), xv0);
            d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp0, 2), v_03), xv1);
            d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp0, 4), v_03), xv2);
            d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp0, 6), v_03), xv3);
            HVX_Vector p0  = Q6_Vw_vadd_VwVw(d0, Q6_V_vror_VR(d0, 4));

            HVX_Vector vp1 = wq[1];
            HVX_Vector d1  = Q6_Vw_vrmpy_VubVb(Q6_V_vand_VV(vp1, v_03), xv0);
            d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp1, 2), v_03), xv1);
            d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp1, 4), v_03), xv2);
            d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp1, 6), v_03), xv3);
            HVX_Vector p1  = Q6_Vw_vadd_VwVw(d1, Q6_V_vror_VR(d1, 4));

            HVX_Vector gd   = Q6_Vsf_equals_Vw(Q6_V_lo_W(Q6_W_vdeal_VVR(p1, p0, -4)));
            HVX_VectorPair sz = Q6_Wsf_vcvt_Vhf(wsz_v[0]);
            HVX_Vector v_sc = Q6_V_lo_W(sz);
            HVX_Vector v_zr = Q6_V_hi_W(sz);

            HVX_Vector v_sc_xs = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sc, v_xs));
            HVX_Vector t1      = Q6_Vqf32_vmpy_VsfVsf(gd, v_sc_xs);
            HVX_Vector t2      = Q6_Vqf32_vmpy_VsfVsf(v_zr, v_xsm);
            HVX_Vector tot     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(t1, t2));
            // Reduce two 16-lane halves in registers -> lane 0 (row r) and lane 16 (row r+1)
            tot = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(tot, Q6_V_vror_VR(tot, 4)));
            tot = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(tot, Q6_V_vror_VR(tot, 8)));
            tot = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(tot, Q6_V_vror_VR(tot, 16)));
            tot = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(tot, Q6_V_vror_VR(tot, 32)));
            int32_t b0 = Q6_R_vextract_VR(tot, 0);
            int32_t b1 = Q6_R_vextract_VR(tot, 64);
            memcpy(&y_out[r + 0], &b0, 4);
            memcpy(&y_out[r + 1], &b1, 4);
        }
        if (r < row_end) {
            const HVX_Vector * restrict wq  = (const HVX_Vector *)(plane_q + (size_t)r * 128U);
            const uint16_t   * restrict wsz = plane_sz + (size_t)r * 32U;
            HVX_Vector vp = wq[0];
            HVX_Vector d  = Q6_Vw_vrmpy_VubVb(Q6_V_vand_VV(vp, v_03), xv0);
            d = Q6_Vw_vrmpyacc_VwVubVb(d, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 2), v_03), xv1);
            d = Q6_Vw_vrmpyacc_VwVubVb(d, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_03), xv2);
            d = Q6_Vw_vrmpyacc_VwVubVb(d, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 6), v_03), xv3);
            *(HVX_Vector *)lane_buf = d;
            float acc = 0.0f;
            for (int g = 0; g < 16; ++g) {
                int32_t gdot = lane_buf[2 * g + 0] + lane_buf[2 * g + 1];
                acc += fast_fp16_to_f32(wsz[2 * g + 0]) * ((float)gdot * x_scales[g])
                     + fast_fp16_to_f32(wsz[2 * g + 1]) * x_sum_grp[g];
            }
            y_out[r] = acc;
        }
        return;
    }

    // Fast path for cols==512, block_size==64 (6,912 cold routed experts down_proj [2048, 512]):
    // Process 4 rows per 128B [sc,zr] load (zero stack spills, zero scalar FP16 conversions!)
    if (__builtin_expect(use_vec64_c1, 0)) {
        float xs_rep[32]  __attribute__((aligned(128)));
        float xsm_rep[32] __attribute__((aligned(128)));
        for (int i = 0; i < 16; ++i) xs_rep[i] = xs_rep[16 + i] = x_scales[i];
        for (int i = 0; i < 8;  ++i) xsm_rep[i] = xsm_rep[8 + i] = xsm_rep[16 + i] = xsm_rep[24 + i] = x_sum_grp[i];
        const HVX_Vector v_xs  = *(const HVX_Vector *)xs_rep;
        const HVX_Vector v_xsm = *(const HVX_Vector *)xsm_rep;
        const HVX_Vector * restrict xv = (const HVX_Vector *)xq_q2;
        const HVX_Vector xv0 = xv[0], xv1 = xv[1], xv2 = xv[2], xv3 = xv[3];

        int r = row_start;
        while (r < row_end && (r & 3) != 0) {
            const HVX_Vector * restrict wq  = (const HVX_Vector *)(plane_q + (size_t)r * 128U);
            const uint16_t   * restrict wsz = plane_sz + (size_t)r * 16U;
            HVX_Vector vp = wq[0];
            HVX_Vector d  = Q6_Vw_vrmpy_VubVb(Q6_V_vand_VV(vp, v_03), xv0);
            d = Q6_Vw_vrmpyacc_VwVubVb(d, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 2), v_03), xv1);
            d = Q6_Vw_vrmpyacc_VwVubVb(d, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_03), xv2);
            d = Q6_Vw_vrmpyacc_VwVubVb(d, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 6), v_03), xv3);
            *(HVX_Vector *)lane_buf = d;
            float acc = 0.0f;
            for (int g = 0; g < 8; ++g) {
                int32_t d0 = lane_buf[4 * g + 0] + lane_buf[4 * g + 1];
                int32_t d1 = lane_buf[4 * g + 2] + lane_buf[4 * g + 3];
                acc += fast_fp16_to_f32(wsz[2 * g + 0]) * ((float)d0 * x_scales[2 * g] + (float)d1 * x_scales[2 * g + 1])
                     + fast_fp16_to_f32(wsz[2 * g + 1]) * x_sum_grp[g];
            }
            y_out[r++] = acc;
        }
        for (; r + 3 < row_end; r += 4) {
            if (r + 8 < row_end) {
                hvx_l2fetch_1d(plane_q  + (size_t)(r + 4) * 128U, 512U);
                hvx_l2fetch_1d(plane_sz + (size_t)(r + 4) * 16U,  128U);
            }
            const HVX_Vector * restrict wq    = (const HVX_Vector *)(plane_q + (size_t)r * 128U);
            const HVX_Vector * restrict wsz_v = (const HVX_Vector *)(plane_sz + (size_t)r * 16U);

            HVX_Vector p_rows[4];
            for (int i = 0; i < 4; ++i) {
                HVX_Vector vp = wq[i];
                HVX_Vector d  = Q6_Vw_vrmpy_VubVb(Q6_V_vand_VV(vp, v_03), xv0);
                d = Q6_Vw_vrmpyacc_VwVubVb(d, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 2), v_03), xv1);
                d = Q6_Vw_vrmpyacc_VwVubVb(d, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_03), xv2);
                d = Q6_Vw_vrmpyacc_VwVubVb(d, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 6), v_03), xv3);
                p_rows[i] = Q6_Vw_vadd_VwVw(d, Q6_V_vror_VR(d, 4));
            }
            HVX_Vector gd01 = Q6_Vsf_equals_Vw(Q6_V_lo_W(Q6_W_vdeal_VVR(p_rows[1], p_rows[0], -4)));
            HVX_Vector gd23 = Q6_Vsf_equals_Vw(Q6_V_lo_W(Q6_W_vdeal_VVR(p_rows[3], p_rows[2], -4)));
            HVX_Vector s01  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(gd01, v_xs));
            HVX_Vector s23  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(gd23, v_xs));
            HVX_Vector a01  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s01, Q6_V_vror_VR(s01, 4)));
            HVX_Vector a23  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s23, Q6_V_vror_VR(s23, 4)));
            HVX_Vector v_g64 = Q6_V_lo_W(Q6_W_vdeal_VVR(a23, a01, -4));

            HVX_VectorPair sz = Q6_Wsf_vcvt_Vhf(wsz_v[0]);
            HVX_Vector t1  = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(sz), v_g64);
            HVX_Vector t2  = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(sz), v_xsm);
            HVX_Vector tot = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(t1, t2));
            // Reduce four 8-lane row groups in registers -> lanes 0, 8, 16, 24
            tot = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(tot, Q6_V_vror_VR(tot, 4)));
            tot = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(tot, Q6_V_vror_VR(tot, 8)));
            tot = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(tot, Q6_V_vror_VR(tot, 16)));
            int32_t b0 = Q6_R_vextract_VR(tot, 0);
            int32_t b1 = Q6_R_vextract_VR(tot, 32);
            int32_t b2 = Q6_R_vextract_VR(tot, 64);
            int32_t b3 = Q6_R_vextract_VR(tot, 96);
            memcpy(&y_out[r + 0], &b0, 4);
            memcpy(&y_out[r + 1], &b1, 4);
            memcpy(&y_out[r + 2], &b2, 4);
            memcpy(&y_out[r + 3], &b3, 4);
        }
        for (; r < row_end; ++r) {
            const HVX_Vector * restrict wq  = (const HVX_Vector *)(plane_q + (size_t)r * 128U);
            const uint16_t   * restrict wsz = plane_sz + (size_t)r * 16U;
            HVX_Vector vp = wq[0];
            HVX_Vector d  = Q6_Vw_vrmpy_VubVb(Q6_V_vand_VV(vp, v_03), xv0);
            d = Q6_Vw_vrmpyacc_VwVubVb(d, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 2), v_03), xv1);
            d = Q6_Vw_vrmpyacc_VwVubVb(d, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_03), xv2);
            d = Q6_Vw_vrmpyacc_VwVubVb(d, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 6), v_03), xv3);
            *(HVX_Vector *)lane_buf = d;
            float acc = 0.0f;
            for (int g = 0; g < 8; ++g) {
                int32_t d0 = lane_buf[4 * g + 0] + lane_buf[4 * g + 1];
                int32_t d1 = lane_buf[4 * g + 2] + lane_buf[4 * g + 3];
                acc += fast_fp16_to_f32(wsz[2 * g + 0]) * ((float)d0 * x_scales[2 * g] + (float)d1 * x_scales[2 * g + 1])
                     + fast_fp16_to_f32(wsz[2 * g + 1]) * x_sum_grp[g];
            }
            y_out[r] = acc;
        }
        return;
    }

    // Fast path for cols==2048 (multiple of 2048), block_size==64 (13,824 cold routed experts gate/up_proj):
    // 1 single 128B [sc,zr] load per 2048 cols (zero stack spills, zero scalar FP16 conversions!)
    if (__builtin_expect(use_vec64, 1)) {
        const HVX_Vector * restrict xv    = (const HVX_Vector *)xq_q2;
        const HVX_Vector * restrict xs_v  = (const HVX_Vector *)x_scales;
        const HVX_Vector * restrict xsm_v = (const HVX_Vector *)x_sum_grp;
        const int n_b2048 = n_chunks512 >> 2;

        for (int r = row_start; r < row_end; ++r) {
            if (r + 4 < row_end) {
                hvx_l2fetch_1d(plane_q  + (size_t)(r + 4) * (size_t)q_stride, (uint32_t)q_stride);
                hvx_l2fetch_1d(plane_sz + (size_t)(r + 4) * (size_t)(n_grp * 2), (uint32_t)(n_grp * 4));
            }
            const HVX_Vector * restrict wq    = (const HVX_Vector *)(plane_q  + (size_t)r * (size_t)q_stride);
            const HVX_Vector * restrict wsz_v = (const HVX_Vector *)(plane_sz + (size_t)r * (size_t)(n_grp * 2));
            HVX_Vector v_acc = Q6_V_vzero();

            for (int b = 0; b < n_b2048; ++b) {
                int c0 = b << 2;
                HVX_Vector p_c[4];
                for (int i = 0; i < 4; ++i) {
                    int c = c0 + i;
                    HVX_Vector vp = wq[c];
                    HVX_Vector d  = Q6_Vw_vrmpy_VubVb(Q6_V_vand_VV(vp, v_03), xv[4 * c + 0]);
                    d = Q6_Vw_vrmpyacc_VwVubVb(d, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 2), v_03), xv[4 * c + 1]);
                    d = Q6_Vw_vrmpyacc_VwVubVb(d, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_03), xv[4 * c + 2]);
                    d = Q6_Vw_vrmpyacc_VwVubVb(d, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 6), v_03), xv[4 * c + 3]);
                    p_c[i] = Q6_Vw_vadd_VwVw(d, Q6_V_vror_VR(d, 4));
                }
                HVX_Vector gd01 = Q6_Vsf_equals_Vw(Q6_V_lo_W(Q6_W_vdeal_VVR(p_c[1], p_c[0], -4)));
                HVX_Vector gd23 = Q6_Vsf_equals_Vw(Q6_V_lo_W(Q6_W_vdeal_VVR(p_c[3], p_c[2], -4)));
                HVX_Vector s01  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(gd01, xs_v[2 * b + 0]));
                HVX_Vector s23  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(gd23, xs_v[2 * b + 1]));
                HVX_Vector a01  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s01, Q6_V_vror_VR(s01, 4)));
                HVX_Vector a23  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s23, Q6_V_vror_VR(s23, 4)));
                HVX_Vector v_g64 = Q6_V_lo_W(Q6_W_vdeal_VVR(a23, a01, -4));

                HVX_VectorPair sz = Q6_Wsf_vcvt_Vhf(wsz_v[b]);
                HVX_Vector t1  = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(sz), v_g64);
                HVX_Vector t2  = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(sz), xsm_v[b]);
                HVX_Vector sum = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(t1, t2));
                v_acc = (n_b2048 == 1) ? sum : Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_acc, sum));
            }
            y_out[r] = hvx_hsum_f32(v_acc);
        }
        return;
    }

    for (int r = row_start; r < row_end; ++r) {
        if (r + 4 < row_end) {
            hvx_l2fetch_1d(plane_q + (size_t)(r + 4) * (size_t)q_stride, (uint32_t)q_stride);
            hvx_l2fetch_1d(plane_sz + (size_t)(r + 4) * (size_t)(n_grp * 2), (uint32_t)(n_grp * 4));
        }
        const HVX_Vector * restrict wq  = (const HVX_Vector *)(plane_q + (size_t)r * (size_t)q_stride);
        const uint16_t   * restrict wsz = plane_sz + (size_t)r * (size_t)(n_grp * 2);
        const HVX_Vector * restrict xv  = (const HVX_Vector *)xq_q2;

        if (__builtin_expect(use_vec32, 1)) {
            // Zero-spill HVX reduction: 2 chunks (1024 weights = 32 groups = 128B [sc,zr] FP16 pairs)
            // Q6_Wsf_vcvt_Vhf deinterleaves [sc_0, zr_0, ...] directly into lo=scales[0..31], hi=zeros[0..31]!
            const HVX_Vector * restrict wsz_v = (const HVX_Vector *)wsz;
            const HVX_Vector * restrict xs_v  = (const HVX_Vector *)x_scales;
            const HVX_Vector * restrict xsm_v = (const HVX_Vector *)x_sum_grp;
            HVX_Vector v_acc = Q6_V_vzero();
            const int n_b1024 = n_chunks512 >> 1;

            for (int b = 0; b < n_b1024; ++b) {
                int c0 = b << 1;
                int c1 = c0 + 1;

                HVX_Vector vp0 = wq[c0];
                HVX_Vector d0  = Q6_Vw_vrmpy_VubVb(Q6_V_vand_VV(vp0, v_03), xv[4 * c0 + 0]);
                d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp0, 2), v_03), xv[4 * c0 + 1]);
                d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp0, 4), v_03), xv[4 * c0 + 2]);
                d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp0, 6), v_03), xv[4 * c0 + 3]);
                HVX_Vector p0  = Q6_Vw_vadd_VwVw(d0, Q6_V_vror_VR(d0, 4));

                HVX_Vector vp1 = wq[c1];
                HVX_Vector d1  = Q6_Vw_vrmpy_VubVb(Q6_V_vand_VV(vp1, v_03), xv[4 * c1 + 0]);
                d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp1, 2), v_03), xv[4 * c1 + 1]);
                d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp1, 4), v_03), xv[4 * c1 + 2]);
                d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp1, 6), v_03), xv[4 * c1 + 3]);
                HVX_Vector p1  = Q6_Vw_vadd_VwVw(d1, Q6_V_vror_VR(d1, 4));

                HVX_Vector gd  = Q6_Vsf_equals_Vw(Q6_V_lo_W(Q6_W_vdeal_VVR(p1, p0, -4)));
                HVX_VectorPair sz = Q6_Wsf_vcvt_Vhf(wsz_v[b]);
                HVX_Vector v_sc = Q6_V_lo_W(sz);
                HVX_Vector v_zr = Q6_V_hi_W(sz);

                HVX_Vector v_sc_xs = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sc, xs_v[b]));
                HVX_Vector t1      = Q6_Vqf32_vmpy_VsfVsf(gd, v_sc_xs);
                HVX_Vector t2      = Q6_Vqf32_vmpy_VsfVsf(v_zr, xsm_v[b]);
                HVX_Vector sum     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(t1, t2));
                v_acc              = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_acc, sum));
            }
            y_out[r] = hvx_hsum_f32(v_acc);
            continue;
        }

        if (r == row_start) __atomic_fetch_add(&g_hvx_scalar_fallbacks[1], 1U, __ATOMIC_RELAXED);
        float acc = 0.0f;
        for (int c = 0; c < n_chunks512; ++c) {
            HVX_Vector vp = wq[c]; // 128B = 512 packed 2-bit unsigned codes
            HVX_Vector q0 = Q6_V_vand_VV(vp, v_03);
            HVX_Vector q1 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 2), v_03);
            HVX_Vector q2 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_03);
            HVX_Vector q3 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 6), v_03);

            HVX_Vector dot_v = Q6_Vw_vrmpy_VubVb(q0, xv[4 * c + 0]);
            dot_v = Q6_Vw_vrmpyacc_VwVubVb(dot_v, q1, xv[4 * c + 1]);
            dot_v = Q6_Vw_vrmpyacc_VwVubVb(dot_v, q2, xv[4 * c + 2]);
            dot_v = Q6_Vw_vrmpyacc_VwVubVb(dot_v, q3, xv[4 * c + 3]);
            *(HVX_Vector *)lane_buf = dot_v;

            int g32_base = c << 4; // 16 groups of 32 -> 2 int32 lanes per group
            if (block_size == 32) {
                for (int g = 0; g < 16; ++g) {
                    int gi = g32_base + g;
                    int32_t gdot = lane_buf[2 * g + 0] + lane_buf[2 * g + 1];
                    float sc = fast_fp16_to_f32(wsz[2 * gi + 0]);
                    float zr = fast_fp16_to_f32(wsz[2 * gi + 1]);
                    acc += sc * ((float)gdot * x_scales[gi]) + zr * x_sum_grp[gi];
                }
            } else {
                // block_size == 64 -> 8 groups of 64 -> 4 int32 lanes per group
                for (int g = 0; g < 8; ++g) {
                    int g32_0 = g32_base + 2 * g;
                    int g32_1 = g32_0 + 1;
                    int gi64  = g32_0 >> 1;
                    int32_t d0 = lane_buf[4 * g + 0] + lane_buf[4 * g + 1];
                    int32_t d1 = lane_buf[4 * g + 2] + lane_buf[4 * g + 3];
                    float sc = fast_fp16_to_f32(wsz[2 * gi64 + 0]);
                    float zr = fast_fp16_to_f32(wsz[2 * gi64 + 1]);
                    acc += sc * ((float)d0 * x_scales[g32_0] + (float)d1 * x_scales[g32_1])
                         + zr * x_sum_grp[gi64];
                }
            }
        }
        y_out[r] = acc;
    }
}

//-----------------------------------------------------------------------------
// HVX Q6_K GEMV (6-bit symmetric, super-block 256, sub-block 16)
// Zero-scalar linearity: q6 = (ql_nibble - 32) + 16 * qh_2bit
//-----------------------------------------------------------------------------
void hvx_gemv_q6_k_range(
    const uint8_t *w_blob,
    int            rows,
    int            cols,
    const int8_t  *xq,
    const int8_t  *xq_q4,
    const int8_t  *xq_q2,
    const float   *x_scales,
    float         *y_out,
    int            row_start,
    int            row_end)
{
    const int k_pad      = align_up_int(cols, 256);
    const int ql_stride  = k_pad >> 1;
    const int qh_stride  = k_pad >> 2;
    const int sc_stride  = k_pad >> 4;
    const int d_stride   = k_pad >> 8;

    const int p_ql_sz = align_up_int(rows * ql_stride, 128);
    const int p_qh_sz = align_up_int(rows * qh_stride, 128);
    const int p_sc_sz = align_up_int(rows * sc_stride, 128);

    const uint8_t  *plane_ql = w_blob;
    const uint8_t  *plane_qh = plane_ql + p_ql_sz;
    const int8_t   *plane_sc = (const int8_t *)(plane_qh + p_qh_sz);
    const uint16_t *plane_d  = (const uint16_t *)((const uint8_t *)plane_sc + p_sc_sz);

    const int n_sb        = k_pad >> 8;
    const int n_pairs     = n_sb >> 1; // pairs of 2 superblocks (512 weights)
    const int qh_aligned  = ((qh_stride & 127) == 0);

    const HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_32 = Q6_Vb_vsplat_R(32);

    const int use_vec_q6 = (xq_q4 && xq_q2 && (n_sb == 8 || n_sb == 16) && ((sc_stride & 127) == 0) && qh_aligned && (((uintptr_t)plane_sc & 127U) == 0U));

    if (__builtin_expect(use_vec_q6, 1)) {
        const int n_blk2048 = n_sb >> 3; // 1 for cols=2048, 2 for cols=4096
        HVX_Vector v_xsc[8];
        float xsc_tmp[32] __attribute__((aligned(128)));
        for (int p = 0; p < n_blk2048 * 4; ++p) {
            int g0 = p << 4;
            for (int i = 0; i < 16; ++i) {
                xsc_tmp[2 * i + 0] = x_scales[g0 + i];
                xsc_tmp[2 * i + 1] = x_scales[g0 + i];
            }
            v_xsc[p] = *(const HVX_Vector *)xsc_tmp;
        }

        const HVX_VectorPred q_lo16 = Q6_Q_vsetq_R(64);
        const HVX_Vector * restrict xv_q4 = (const HVX_Vector *)xq_q4;
        const HVX_Vector * restrict xv_q2 = (const HVX_Vector *)xq_q2;

        if (row_start < row_end) {
            int pf_rows = (row_end - row_start < 4) ? (row_end - row_start) : 4;
            hvx_l2fetch_1d(plane_ql + (size_t)row_start * (size_t)ql_stride, (uint32_t)(pf_rows * ql_stride));
            hvx_l2fetch_1d(plane_qh + (size_t)row_start * (size_t)qh_stride, (uint32_t)(pf_rows * qh_stride));
            hvx_l2fetch_1d(plane_sc + (size_t)row_start * (size_t)sc_stride, (uint32_t)(pf_rows * sc_stride));
            hvx_l2fetch_1d(plane_d  + (size_t)row_start * (size_t)d_stride,  (uint32_t)(pf_rows * d_stride * 2));
        }

        for (int r = row_start; r < row_end; ++r) {
            if (r + 4 < row_end) {
                hvx_l2fetch_1d(plane_ql + (size_t)(r + 4) * (size_t)ql_stride, (uint32_t)ql_stride);
                hvx_l2fetch_1d(plane_qh + (size_t)(r + 4) * (size_t)qh_stride, (uint32_t)qh_stride);
                hvx_l2fetch_1d(plane_sc + (size_t)(r + 4) * (size_t)sc_stride, (uint32_t)sc_stride);
                hvx_l2fetch_1d(plane_d  + (size_t)(r + 4) * (size_t)d_stride,  (uint32_t)(d_stride * 2));
            }
            const HVX_Vector * restrict ql_v = (const HVX_Vector *)(plane_ql + (size_t)r * (size_t)ql_stride);
            const HVX_Vector * restrict qh_v = (const HVX_Vector *)(plane_qh + (size_t)r * (size_t)qh_stride);
            const HVX_Vector * restrict sc_v = (const HVX_Vector *)(plane_sc + (size_t)r * (size_t)sc_stride);
            const uint16_t   * restrict d_row = plane_d + (size_t)r * (size_t)d_stride;

            HVX_Vector v_acc = Q6_V_vzero();
            for (int bk = 0; bk < n_blk2048; ++bk) {
                HVX_VectorPair sh_eo  = Q6_Wh_vsxt_Vb(sc_v[bk]);
                HVX_VectorPair sh_ord = Q6_W_vshuff_VVR(Q6_V_hi_W(sh_eo), Q6_V_lo_W(sh_eo), -2);
                HVX_VectorPair sw0_eo = Q6_Ww_vsxt_Vh(Q6_V_lo_W(sh_ord));
                HVX_VectorPair sw0    = Q6_W_vshuff_VVR(Q6_V_hi_W(sw0_eo), Q6_V_lo_W(sw0_eo), -4);
                HVX_VectorPair sw1_eo = Q6_Ww_vsxt_Vh(Q6_V_hi_W(sh_ord));
                HVX_VectorPair sw1    = Q6_W_vshuff_VVR(Q6_V_hi_W(sw1_eo), Q6_V_lo_W(sw1_eo), -4);
                HVX_Vector v_sc_f[4]  = {
                    Q6_Vsf_equals_Vw(Q6_V_lo_W(sw0)), Q6_Vsf_equals_Vw(Q6_V_hi_W(sw0)),
                    Q6_Vsf_equals_Vw(Q6_V_lo_W(sw1)), Q6_Vsf_equals_Vw(Q6_V_hi_W(sw1))
                };

                for (int lp = 0; lp < 4; ++lp) {
                    int p   = bk * 4 + lp;
                    int sb0 = p << 1;
                    int sb1 = sb0 + 1;

                    HVX_Vector vql0 = ql_v[sb0];
                    HVX_Vector dql0 = Q6_Vw_vrmpyacc_VwVbVb(
                        Q6_Vw_vrmpy_VbVb(Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vql0, v_0f), v_32), xv_q4[2 * sb0 + 0]),
                        Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vql0, 4), v_0f), v_32), xv_q4[2 * sb0 + 1]);

                    HVX_Vector vql1 = ql_v[sb1];
                    HVX_Vector dql1 = Q6_Vw_vrmpyacc_VwVbVb(
                        Q6_Vw_vrmpy_VbVb(Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vql1, v_0f), v_32), xv_q4[2 * sb1 + 0]),
                        Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vql1, 4), v_0f), v_32), xv_q4[2 * sb1 + 1]);

                    HVX_Vector vqh = qh_v[p];
                    HVX_Vector dqh = Q6_Vw_vrmpy_VubVb(Q6_V_vand_VV(vqh, v_03), xv_q2[4 * p + 0]);
                    dqh = Q6_Vw_vrmpyacc_VwVubVb(dqh, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vqh, 2), v_03), xv_q2[4 * p + 1]);
                    dqh = Q6_Vw_vrmpyacc_VwVubVb(dqh, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vqh, 4), v_03), xv_q2[4 * p + 2]);
                    dqh = Q6_Vw_vrmpyacc_VwVubVb(dqh, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vqh, 6), v_03), xv_q2[4 * p + 3]);

                    HVX_Vector p0      = Q6_Vw_vadd_VwVw(dql0, Q6_V_vror_VR(dql0, 4));
                    HVX_Vector p1      = Q6_Vw_vadd_VwVw(dql1, Q6_V_vror_VR(dql1, 4));
                    HVX_Vector ql_pair = Q6_V_lo_W(Q6_W_vdeal_VVR(p1, p0, -4));
                    HVX_Vector sdot_f  = Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(ql_pair, Q6_Vw_vasl_VwR(dqh, 4)));

                    float d0 = fast_fp16_to_f32(d_row[sb0]);
                    float d1 = fast_fp16_to_f32(d_row[sb1]);
                    uint32_t d0u, d1u;
                    memcpy(&d0u, &d0, 4);
                    memcpy(&d1u, &d1, 4);
                    HVX_Vector v_d     = Q6_V_vmux_QVV(q_lo16, Q6_V_vsplat_R((int32_t)d0u), Q6_V_vsplat_R((int32_t)d1u));
                    HVX_Vector v_sc_d  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sc_f[lp], v_d));
                    HVX_Vector v_sc_ef = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sc_d, v_xsc[p]));
                    v_acc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sdot_f, v_sc_ef), v_acc));
                }
            }
            y_out[r] = hvx_hsum_f32(v_acc);
        }
        return;
    }

    __atomic_fetch_add(&g_hvx_scalar_fallbacks[2], 1U, __ATOMIC_RELAXED);
    int32_t lane_ql0[32] __attribute__((aligned(128)));
    int32_t lane_ql1[32] __attribute__((aligned(128)));
    int32_t lane_qh[32]  __attribute__((aligned(128)));
    uint8_t qh_tmp[128]  __attribute__((aligned(128)));
    int8_t  w_unpacked[256] __attribute__((aligned(128)));

    // Prime L2 cache for first 4 rows
    if (row_start < row_end) {
        int pf_rows = (row_end - row_start < 4) ? (row_end - row_start) : 4;
        hvx_l2fetch_1d(plane_ql + (size_t)row_start * (size_t)ql_stride, (uint32_t)(pf_rows * ql_stride));
        hvx_l2fetch_1d(plane_qh + (size_t)row_start * (size_t)qh_stride, (uint32_t)(pf_rows * qh_stride));
        hvx_l2fetch_1d(plane_sc + (size_t)row_start * (size_t)sc_stride, (uint32_t)(pf_rows * sc_stride));
        hvx_l2fetch_1d(plane_d  + (size_t)row_start * (size_t)d_stride,  (uint32_t)(pf_rows * d_stride * 2));
    }

    for (int r = row_start; r < row_end; ++r) {
        if (r + 4 < row_end) {
            hvx_l2fetch_1d(plane_ql + (size_t)(r + 4) * (size_t)ql_stride, (uint32_t)ql_stride);
            hvx_l2fetch_1d(plane_qh + (size_t)(r + 4) * (size_t)qh_stride, (uint32_t)qh_stride);
            hvx_l2fetch_1d(plane_sc + (size_t)(r + 4) * (size_t)sc_stride, (uint32_t)sc_stride);
            hvx_l2fetch_1d(plane_d  + (size_t)(r + 4) * (size_t)d_stride,  (uint32_t)(d_stride * 2));
        }

        const uint8_t  *ql_row = plane_ql + (size_t)r * (size_t)ql_stride;
        const uint8_t  *qh_row = plane_qh + (size_t)r * (size_t)qh_stride;
        const int8_t   *sc_row = plane_sc + (size_t)r * (size_t)sc_stride;
        const uint16_t *d_row  = plane_d  + (size_t)r * (size_t)d_stride;

        const HVX_Vector * restrict ql_v  = (const HVX_Vector *)ql_row;
        const HVX_Vector * restrict xv_q4 = (const HVX_Vector *)xq_q4;
        const HVX_Vector * restrict xv_q2 = (const HVX_Vector *)xq_q2;

        float acc = 0.0f;

        if (xq_q4 && xq_q2 && n_pairs > 0) {
            for (int p = 0; p < n_pairs; ++p) {
                int sb0 = p << 1;
                int sb1 = sb0 + 1;

                // Low 4-bit nibbles (minus 32) for sb0 and sb1 via Q4_0-style vrmpy
                HVX_Vector vql0 = ql_v[sb0];
                HVX_Vector l0_e = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vql0, v_0f), v_32);
                HVX_Vector l0_o = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vql0, 4), v_0f), v_32);
                HVX_Vector dql0 = Q6_Vw_vrmpy_VbVb(l0_e, xv_q4[2 * sb0 + 0]);
                dql0            = Q6_Vw_vrmpyacc_VwVbVb(dql0, l0_o, xv_q4[2 * sb0 + 1]);
                *(HVX_Vector *)lane_ql0 = dql0;

                HVX_Vector vql1 = ql_v[sb1];
                HVX_Vector l1_e = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vql1, v_0f), v_32);
                HVX_Vector l1_o = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vql1, 4), v_0f), v_32);
                HVX_Vector dql1 = Q6_Vw_vrmpy_VbVb(l1_e, xv_q4[2 * sb1 + 0]);
                dql1            = Q6_Vw_vrmpyacc_VwVbVb(dql1, l1_o, xv_q4[2 * sb1 + 1]);
                *(HVX_Vector *)lane_ql1 = dql1;

                // High 2-bit plane (128B = 512 weights across sb0 & sb1) via Q2_MIX-style vrmpy
                HVX_Vector vqh;
                if (__builtin_expect(qh_aligned, 1)) {
                    vqh = ((const HVX_Vector *)qh_row)[p];
                } else {
                    memcpy(qh_tmp, qh_row + (p << 7), 128);
                    vqh = *(const HVX_Vector *)qh_tmp;
                }
                HVX_Vector h0 = Q6_V_vand_VV(vqh, v_03);
                HVX_Vector h1 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vqh, 2), v_03);
                HVX_Vector h2 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vqh, 4), v_03);
                HVX_Vector h3 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vqh, 6), v_03);

                HVX_Vector dqh = Q6_Vw_vrmpy_VubVb(h0, xv_q2[4 * p + 0]);
                dqh = Q6_Vw_vrmpyacc_VwVubVb(dqh, h1, xv_q2[4 * p + 1]);
                dqh = Q6_Vw_vrmpyacc_VwVubVb(dqh, h2, xv_q2[4 * p + 2]);
                dqh = Q6_Vw_vrmpyacc_VwVubVb(dqh, h3, xv_q2[4 * p + 3]);
                *(HVX_Vector *)lane_qh = dqh;

                // Accumulate 16 sub-blocks of sb0
                float d0 = fast_fp16_to_f32(d_row[sb0]);
                const int8_t *sc0 = sc_row + (sb0 << 4);
                int g32_0 = sb0 << 3;
                float sb0_acc = 0.0f;
                for (int s = 0; s < 16; ++s) {
                    int32_t sdot = (lane_ql0[2 * s] + lane_ql0[2 * s + 1]) + (lane_qh[s] << 4);
                    sb0_acc += (float)sdot * (float)sc0[s] * x_scales[g32_0 + (s >> 1)];
                }
                acc += sb0_acc * d0;

                // Accumulate 16 sub-blocks of sb1
                float d1 = fast_fp16_to_f32(d_row[sb1]);
                const int8_t *sc1 = sc_row + (sb1 << 4);
                int g32_1 = sb1 << 3;
                float sb1_acc = 0.0f;
                for (int s = 0; s < 16; ++s) {
                    int32_t sdot = (lane_ql1[2 * s] + lane_ql1[2 * s + 1]) + (lane_qh[16 + s] << 4);
                    sb1_acc += (float)sdot * (float)sc1[s] * x_scales[g32_1 + (s >> 1)];
                }
                acc += sb1_acc * d1;
            }
        }

        // Tail superblock (only when n_sb is odd or xq_q4/xq_q2 unavailable)
        int sb_start = (xq_q4 && xq_q2) ? (n_pairs << 1) : 0;
        const HVX_Vector * restrict xv = (const HVX_Vector *)xq;
        for (int sb = sb_start; sb < n_sb; ++sb) {
            const uint8_t *ql = ql_row + (sb << 7);
            const uint8_t *qh = qh_row + (sb << 6);

            for (int j = 0; j < 64; ++j) {
                uint8_t hb = qh[j];
                uint8_t l0 = ql[2 * j + 0];
                uint8_t l1 = ql[2 * j + 1];
                w_unpacked[4 * j + 0] = (int8_t)(((l0 & 0x0FU)       | (((hb >> 0) & 3U) << 4)) - 32);
                w_unpacked[4 * j + 1] = (int8_t)((((l0 >> 4) & 0x0FU) | (((hb >> 2) & 3U) << 4)) - 32);
                w_unpacked[4 * j + 2] = (int8_t)(((l1 & 0x0FU)       | (((hb >> 4) & 3U) << 4)) - 32);
                w_unpacked[4 * j + 3] = (int8_t)((((l1 >> 4) & 0x0FU) | (((hb >> 6) & 3U) << 4)) - 32);
            }

            float d_val = fast_fp16_to_f32(d_row[sb]);
            const int8_t *sc = sc_row + (sb << 4);
            int g32_base = sb << 3;

            HVX_Vector d_lo = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)&w_unpacked[0], xv[2 * sb + 0]);
            *(HVX_Vector *)lane_ql0 = d_lo;
            for (int s = 0; s < 8; ++s) {
                int32_t sdot = lane_ql0[4 * s + 0] + lane_ql0[4 * s + 1]
                             + lane_ql0[4 * s + 2] + lane_ql0[4 * s + 3];
                acc += (float)sdot * ((float)sc[s] * d_val) * x_scales[g32_base + (s >> 1)];
            }

            HVX_Vector d_hi = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)&w_unpacked[128], xv[2 * sb + 1]);
            *(HVX_Vector *)lane_ql0 = d_hi;
            for (int s = 0; s < 8; ++s) {
                int32_t sdot = lane_ql0[4 * s + 0] + lane_ql0[4 * s + 1]
                             + lane_ql0[4 * s + 2] + lane_ql0[4 * s + 3];
                acc += (float)sdot * ((float)sc[8 + s] * d_val) * x_scales[g32_base + 4 + (s >> 1)];
            }
        }
        y_out[r] = acc;
    }
}

//-----------------------------------------------------------------------------
// HVX FP16 GEMV (for Hyper-Connections mix_down/mix_up/inject & MoE routers)
//-----------------------------------------------------------------------------
void hvx_gemv_fp16_range(
    const uint8_t *w_blob,
    int            rows,
    int            cols,
    const float   *x_f32,
    float         *y_out,
    int            row_start,
    int            row_end)
{
    (void)rows;
    const uint16_t *w16 = (const uint16_t *)w_blob;
    const int use_hvx_fp16 = ((cols & 63) == 0)
                          && (((uintptr_t)w16 & 127U) == 0U)
                          && (((uintptr_t)x_f32 & 127U) == 0U);
    if (row_start < row_end) {
        int pf_rows = (row_end - row_start < 2) ? (row_end - row_start) : 2;
        hvx_l2fetch_1d(w16 + (size_t)row_start * (size_t)cols, (uint32_t)(pf_rows * cols * 2));
    }
    for (int r = row_start; r < row_end; ++r) {
        if (r + 2 < row_end) {
            hvx_l2fetch_1d(w16 + (size_t)(r + 2) * (size_t)cols, (uint32_t)(cols * 2));
        }
        const uint16_t *wr = w16 + (size_t)r * (size_t)cols;
        if (__builtin_expect(use_hvx_fp16, 1)) {
            const HVX_Vector * restrict wr_v = (const HVX_Vector *)wr;
            const HVX_Vector * restrict x_v  = (const HVX_Vector *)x_f32;
            const int n_b64 = cols >> 6;
            HVX_Vector acc0 = Q6_V_vzero();
            HVX_Vector acc1 = Q6_V_vzero();
            for (int b = 0; b < n_b64; ++b) {
                HVX_VectorPair wp_eo = Q6_Wsf_vcvt_Vhf(wr_v[b]);
                HVX_VectorPair wp    = Q6_W_vshuff_VVR(Q6_V_hi_W(wp_eo), Q6_V_lo_W(wp_eo), -4);
                acc0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(wp), x_v[2 * b + 0]), acc0));
                acc1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(wp), x_v[2 * b + 1]), acc1));
            }
            y_out[r] = hvx_hsum_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(acc0, acc1)));
            continue;
        }
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        int c = 0;
        for (; c + 3 < cols; c += 4) {
            acc0 += fast_fp16_to_f32(wr[c + 0]) * x_f32[c + 0];
            acc1 += fast_fp16_to_f32(wr[c + 1]) * x_f32[c + 1];
            acc2 += fast_fp16_to_f32(wr[c + 2]) * x_f32[c + 2];
            acc3 += fast_fp16_to_f32(wr[c + 3]) * x_f32[c + 3];
        }
        float acc = (acc0 + acc1) + (acc2 + acc3);
        for (; c < cols; ++c) {
            acc += fast_fp16_to_f32(wr[c]) * x_f32[c];
        }
        y_out[r] = acc;
    }
}

//-----------------------------------------------------------------------------
// Single-row dequantizers (embed_tokens Q6_K and Layer-2 Engram Q4_0)
//-----------------------------------------------------------------------------
void hvx_dequant_row_q6_k(
    const uint8_t *w_blob,
    int            rows,
    int            cols,
    int            row_idx,
    float         *out_f32)
{
    const int k_pad      = align_up_int(cols, 256);
    const int ql_stride  = k_pad >> 1;
    const int qh_stride  = k_pad >> 2;
    const int sc_stride  = k_pad >> 4;
    const int d_stride   = k_pad >> 8;

    const int p_ql_sz = align_up_int(rows * ql_stride, 128);
    const int p_qh_sz = align_up_int(rows * qh_stride, 128);
    const int p_sc_sz = align_up_int(rows * sc_stride, 128);

    const uint8_t  *ql_row = w_blob + (size_t)row_idx * (size_t)ql_stride;
    const uint8_t  *qh_row = w_blob + p_ql_sz + (size_t)row_idx * (size_t)qh_stride;
    const int8_t   *sc_row = (const int8_t *)(w_blob + p_ql_sz + p_qh_sz) + (size_t)row_idx * (size_t)sc_stride;
    const uint16_t *d_row  = (const uint16_t *)(w_blob + p_ql_sz + p_qh_sz + p_sc_sz) + (size_t)row_idx * (size_t)d_stride;

    const int n_sb = k_pad >> 8;
    for (int sb = 0; sb < n_sb; ++sb) {
        float d_val = hvx_fp16_to_f32(d_row[sb]);
        const uint8_t *ql = ql_row + (sb << 7);
        const uint8_t *qh = qh_row + (sb << 6);
        const int8_t  *sc = sc_row + (sb << 4);
        int base = sb << 8;

        for (int j = 0; j < 64; ++j) {
            uint8_t hb = qh[j];
            uint8_t l0 = ql[2 * j + 0];
            uint8_t l1 = ql[2 * j + 1];
            int q[4];
            q[0] = (int)((l0 & 0x0FU)       | (((hb >> 0) & 3U) << 4)) - 32;
            q[1] = (int)(((l0 >> 4) & 0x0FU) | (((hb >> 2) & 3U) << 4)) - 32;
            q[2] = (int)((l1 & 0x0FU)       | (((hb >> 4) & 3U) << 4)) - 32;
            q[3] = (int)(((l1 >> 4) & 0x0FU) | (((hb >> 6) & 3U) << 4)) - 32;
            for (int t = 0; t < 4; ++t) {
                int idx = base + 4 * j + t;
                if (idx < cols) {
                    int s_idx = (4 * j + t) >> 4;
                    out_f32[idx] = (float)q[t] * ((float)sc[s_idx] * d_val);
                }
            }
        }
    }
}

void hvx_dequant_row_q4_0(
    const uint8_t *w_blob,
    int            rows,
    int            cols,
    int            row_idx,
    float         *out_f32)
{
    const int k_pad      = align_up_int(cols, 256);
    const int q_stride   = k_pad >> 1;
    const int s_stride   = k_pad >> 5;
    const int plane_q_sz = align_up_int(rows * q_stride, 128);

    const uint8_t  *q_row = w_blob + (size_t)row_idx * (size_t)q_stride;
    const uint16_t *s_row = (const uint16_t *)(w_blob + plane_q_sz) + (size_t)row_idx * (size_t)s_stride;

    for (int i = 0; i < cols; i += 2) {
        uint8_t b  = q_row[i >> 1];
        float   sc = hvx_fp16_to_f32(s_row[i >> 5]);
        out_f32[i] = (float)((int)(b & 0x0FU) - 8) * sc;
        if (i + 1 < cols) {
            out_f32[i + 1] = (float)((int)((b >> 4) & 0x0FU) - 8) * sc;
        }
    }
}

//=============================================================================
// Variable-M (M=1..4) Batched HVX GEMM Kernels (single DDR weight load per row)
//=============================================================================
void hvx_gemm_q4_0_range(
    const uint8_t *w_blob,
    int            rows,
    int            cols,
    int            M,
    const int8_t * const *xq_q4_m,
    const float  * const *x_scales_m,
    float        * const *y_out_m,
    int            row_start,
    int            row_end)
{
    if (M <= 1) {
        hvx_gemv_q4_0_range(w_blob, rows, cols, xq_q4_m[0], x_scales_m[0], y_out_m[0], row_start, row_end);
        return;
    }

    const int k_pad      = align_up_int(cols, 256);
    const int q_stride   = k_pad >> 1;
    const int s_stride   = k_pad >> 5;
    const int plane_q_sz = align_up_int(rows * q_stride, 128);

    const uint8_t  *plane_q = w_blob;
    const uint16_t *plane_s = (const uint16_t *)(w_blob + plane_q_sz);

    const HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_8  = Q6_Vb_vsplat_R(8);
    const int n_chunks256 = k_pad >> 8;
    const int use_vec_red = ((n_chunks256 & 7) == 0) && ((s_stride & 63) == 0);
    const int use_vec_c1  = (n_chunks256 == 1) && (s_stride == 8) && (((uintptr_t)plane_s & 127U) == 0U);
    const int use_vec_c2  = (n_chunks256 == 2) && (s_stride == 16) && (((uintptr_t)plane_s & 127U) == 0U);

    int32_t lane_buf[32] __attribute__((aligned(128)));

    if (row_start < row_end) {
        int pf_rows = (row_end - row_start < 4) ? (row_end - row_start) : 4;
        hvx_l2fetch_1d(plane_q + (size_t)row_start * (size_t)q_stride, (uint32_t)(pf_rows * q_stride));
        hvx_l2fetch_1d(plane_s + (size_t)row_start * (size_t)s_stride, (uint32_t)(pf_rows * s_stride * 2));
    }

    // Fast path for cols==256 (mix_up [8192, 256]): 8 rows x M tokens per 128B scale load
    if (__builtin_expect(use_vec_c1, 0)) {
        HVX_Vector v_xs[Q4_DSP_MAX_BATCH];
        HVX_Vector xv0[Q4_DSP_MAX_BATCH], xv1[Q4_DSP_MAX_BATCH];
        float xs_rep[32] __attribute__((aligned(128)));
        for (int m = 0; m < M; ++m) {
            for (int i = 0; i < 8; ++i) {
                xs_rep[i] = xs_rep[8 + i] = xs_rep[16 + i] = xs_rep[24 + i] = x_scales_m[m][i];
            }
            v_xs[m] = *(const HVX_Vector *)xs_rep;
            const HVX_Vector *xv = (const HVX_Vector *)xq_q4_m[m];
            xv0[m] = xv[0];
            xv1[m] = xv[1];
        }

        int r = row_start;
        while (r < row_end && (r & 7) != 0) {
            const HVX_Vector * restrict wq = (const HVX_Vector *)(plane_q + (size_t)r * 128U);
            const uint16_t   * restrict ws = plane_s + (size_t)r * 8U;
            HVX_Vector vp     = wq[0];
            HVX_Vector v_even = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vp, v_0f), v_8);
            HVX_Vector v_odd  = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f), v_8);
            float wsf[8];
            for (int g = 0; g < 8; ++g) wsf[g] = fast_fp16_to_f32(ws[g]);
            for (int m = 0; m < M; ++m) {
                HVX_Vector dot_v = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(v_even, xv0[m]), v_odd, xv1[m]);
                *(HVX_Vector *)lane_buf = dot_v;
                float acc = 0.0f;
                for (int g = 0; g < 8; ++g) {
                    int32_t gdot = lane_buf[4 * g + 0] + lane_buf[4 * g + 1]
                                 + lane_buf[4 * g + 2] + lane_buf[4 * g + 3];
                    acc += (float)gdot * wsf[g] * x_scales_m[m][g];
                }
                y_out_m[m][r] = acc;
            }
            r++;
        }
        for (; r + 7 < row_end; r += 8) {
            if (r + 16 < row_end) {
                hvx_l2fetch_1d(plane_q + (size_t)(r + 8) * 128U, 1024U);
                hvx_l2fetch_1d(plane_s + (size_t)(r + 8) * 8U, 128U);
            }
            const HVX_Vector * restrict wq   = (const HVX_Vector *)(plane_q + (size_t)r * 128U);
            const HVX_Vector * restrict ws_v = (const HVX_Vector *)(plane_s + (size_t)r * 8U);
            HVX_VectorPair sp_eo  = Q6_Wsf_vcvt_Vhf(ws_v[0]);
            HVX_VectorPair sp_ord = Q6_W_vshuff_VVR(Q6_V_hi_W(sp_eo), Q6_V_lo_W(sp_eo), -4);
            HVX_Vector v_ws[2]    = { Q6_V_lo_W(sp_ord), Q6_V_hi_W(sp_ord) };

            for (int half = 0; half < 2; ++half) {
                HVX_Vector ve[4], vo[4];
                for (int i = 0; i < 4; ++i) {
                    HVX_Vector vp = wq[half * 4 + i];
                    ve[i] = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vp, v_0f), v_8);
                    vo[i] = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f), v_8);
                }
                for (int m = 0; m < M; ++m) {
                    HVX_Vector d4[4];
                    for (int i = 0; i < 4; ++i) {
                        HVX_Vector dv = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(ve[i], xv0[m]), vo[i], xv1[m]);
                        HVX_Vector d2 = Q6_Vw_vadd_VwVw(dv, Q6_V_vror_VR(dv, 4));
                        d4[i]         = Q6_Vw_vadd_VwVw(d2, Q6_V_vror_VR(d2, 8));
                    }
                    HVX_Vector a01 = Q6_V_lo_W(Q6_W_vdeal_VVR(d4[1], d4[0], -4));
                    HVX_Vector a23 = Q6_V_lo_W(Q6_W_vdeal_VVR(d4[3], d4[2], -4));
                    HVX_Vector gd  = Q6_Vsf_equals_Vw(Q6_V_lo_W(Q6_W_vdeal_VVR(a23, a01, -4)));
                    HVX_Vector sc  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_ws[half], v_xs[m]));
                    HVX_Vector pr  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(gd, sc));
                    pr = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(pr, Q6_V_vror_VR(pr, 4)));
                    pr = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(pr, Q6_V_vror_VR(pr, 8)));
                    pr = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(pr, Q6_V_vror_VR(pr, 16)));
                    int32_t b0 = Q6_R_vextract_VR(pr, 0);
                    int32_t b1 = Q6_R_vextract_VR(pr, 32);
                    int32_t b2 = Q6_R_vextract_VR(pr, 64);
                    int32_t b3 = Q6_R_vextract_VR(pr, 96);
                    memcpy(&y_out_m[m][r + half * 4 + 0], &b0, 4);
                    memcpy(&y_out_m[m][r + half * 4 + 1], &b1, 4);
                    memcpy(&y_out_m[m][r + half * 4 + 2], &b2, 4);
                    memcpy(&y_out_m[m][r + half * 4 + 3], &b3, 4);
                }
            }
        }
        for (; r < row_end; ++r) {
            const HVX_Vector * restrict wq = (const HVX_Vector *)(plane_q + (size_t)r * 128U);
            const uint16_t   * restrict ws = plane_s + (size_t)r * 8U;
            HVX_Vector vp     = wq[0];
            HVX_Vector v_even = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vp, v_0f), v_8);
            HVX_Vector v_odd  = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f), v_8);
            float wsf[8];
            for (int g = 0; g < 8; ++g) wsf[g] = fast_fp16_to_f32(ws[g]);
            for (int m = 0; m < M; ++m) {
                HVX_Vector dot_v = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(v_even, xv0[m]), v_odd, xv1[m]);
                *(HVX_Vector *)lane_buf = dot_v;
                float acc = 0.0f;
                for (int g = 0; g < 8; ++g) {
                    int32_t gdot = lane_buf[4 * g + 0] + lane_buf[4 * g + 1]
                                 + lane_buf[4 * g + 2] + lane_buf[4 * g + 3];
                    acc += (float)gdot * wsf[g] * x_scales_m[m][g];
                }
                y_out_m[m][r] = acc;
            }
        }
        return;
    }

    // Fast path for cols==512 (shared_expert.down_proj & L0/1/38/39 experts down_proj [2048, 512]):
    // Process 4 rows x M tokens per 128B scale load (single DDR weight load per row!)
    if (__builtin_expect(use_vec_c2, 0)) {
        HVX_Vector v_xs[Q4_DSP_MAX_BATCH];
        HVX_Vector xv0[Q4_DSP_MAX_BATCH], xv1[Q4_DSP_MAX_BATCH], xv2[Q4_DSP_MAX_BATCH], xv3[Q4_DSP_MAX_BATCH];
        float xs_rep[32] __attribute__((aligned(128)));
        for (int m = 0; m < M; ++m) {
            for (int i = 0; i < 16; ++i) xs_rep[i] = xs_rep[16 + i] = x_scales_m[m][i];
            v_xs[m] = *(const HVX_Vector *)xs_rep;
            const HVX_Vector *xv = (const HVX_Vector *)xq_q4_m[m];
            xv0[m] = xv[0]; xv1[m] = xv[1]; xv2[m] = xv[2]; xv3[m] = xv[3];
        }

        int r = row_start;
        while (r < row_end && (r & 3) != 0) {
            for (int m = 0; m < M; ++m) {
                hvx_gemv_q4_0_range(w_blob, rows, cols, xq_q4_m[m], x_scales_m[m], y_out_m[m], r, r + 1);
            }
            r++;
        }
        for (; r + 3 < row_end; r += 4) {
            if (r + 8 < row_end) {
                hvx_l2fetch_1d(plane_q + (size_t)(r + 4) * 256U, 1024U);
                hvx_l2fetch_1d(plane_s + (size_t)(r + 4) * 16U,  128U);
            }
            const HVX_Vector * restrict wq   = (const HVX_Vector *)(plane_q + (size_t)r * 256U);
            const HVX_Vector * restrict ws_v = (const HVX_Vector *)(plane_s + (size_t)r * 16U);
            HVX_VectorPair sp_eo  = Q6_Wsf_vcvt_Vhf(ws_v[0]);
            HVX_VectorPair sp_ord = Q6_W_vshuff_VVR(Q6_V_hi_W(sp_eo), Q6_V_lo_W(sp_eo), -4);
            HVX_Vector v_ws[2]    = { Q6_V_lo_W(sp_ord), Q6_V_hi_W(sp_ord) };

            for (int half = 0; half < 2; ++half) {
                HVX_Vector ve[4], vo[4];
                for (int i = 0; i < 4; ++i) {
                    HVX_Vector vp = wq[half * 4 + i];
                    ve[i] = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vp, v_0f), v_8);
                    vo[i] = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f), v_8);
                }
                for (int m = 0; m < M; ++m) {
                    HVX_Vector d4[4];
                    for (int i = 0; i < 4; ++i) {
                        HVX_Vector xa = (i & 1) ? xv2[m] : xv0[m];
                        HVX_Vector xb = (i & 1) ? xv3[m] : xv1[m];
                        HVX_Vector dv = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(ve[i], xa), vo[i], xb);
                        HVX_Vector d2 = Q6_Vw_vadd_VwVw(dv, Q6_V_vror_VR(dv, 4));
                        d4[i]         = Q6_Vw_vadd_VwVw(d2, Q6_V_vror_VR(d2, 8));
                    }
                    HVX_Vector a01 = Q6_V_lo_W(Q6_W_vdeal_VVR(d4[1], d4[0], -4));
                    HVX_Vector a23 = Q6_V_lo_W(Q6_W_vdeal_VVR(d4[3], d4[2], -4));
                    HVX_Vector gd  = Q6_Vsf_equals_Vw(Q6_V_lo_W(Q6_W_vdeal_VVR(a23, a01, -4)));
                    HVX_Vector sc  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_ws[half], v_xs[m]));
                    HVX_Vector pr  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(gd, sc));
                    pr = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(pr, Q6_V_vror_VR(pr, 4)));
                    pr = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(pr, Q6_V_vror_VR(pr, 8)));
                    pr = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(pr, Q6_V_vror_VR(pr, 16)));
                    pr = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(pr, Q6_V_vror_VR(pr, 32)));
                    int32_t b0 = Q6_R_vextract_VR(pr, 0);
                    int32_t b1 = Q6_R_vextract_VR(pr, 64);
                    memcpy(&y_out_m[m][r + half * 2 + 0], &b0, 4);
                    memcpy(&y_out_m[m][r + half * 2 + 1], &b1, 4);
                }
            }
        }
        for (; r < row_end; ++r) {
            for (int m = 0; m < M; ++m) {
                hvx_gemv_q4_0_range(w_blob, rows, cols, xq_q4_m[m], x_scales_m[m], y_out_m[m], r, r + 1);
            }
        }
        return;
    }

    for (int r = row_start; r < row_end; ++r) {
        if (r + 4 < row_end) {
            hvx_l2fetch_1d(plane_q + (size_t)(r + 4) * (size_t)q_stride, (uint32_t)q_stride);
            hvx_l2fetch_1d(plane_s + (size_t)(r + 4) * (size_t)s_stride, (uint32_t)(s_stride * 2));
        }
        const HVX_Vector * restrict wq = (const HVX_Vector *)(plane_q + (size_t)r * (size_t)q_stride);
        const uint16_t   * restrict ws = plane_s + (size_t)r * (size_t)s_stride;

        if (__builtin_expect(use_vec_red, 1)) {
            const HVX_Vector * restrict ws_v = (const HVX_Vector *)ws;
            HVX_Vector v_acc[Q4_DSP_MAX_BATCH];
            for (int m = 0; m < M; ++m) v_acc[m] = Q6_V_vzero();
            const int n_b2048 = n_chunks256 >> 3;

            for (int b = 0; b < n_b2048; ++b) {
                int cb = b << 3;
                HVX_VectorPair sp_eo  = Q6_Wsf_vcvt_Vhf(ws_v[b]);
                HVX_VectorPair sp_ord = Q6_W_vshuff_VVR(Q6_V_hi_W(sp_eo), Q6_V_lo_W(sp_eo), -4);
                HVX_Vector v_ws[2]    = { Q6_V_lo_W(sp_ord), Q6_V_hi_W(sp_ord) };

                for (int half = 0; half < 2; ++half) {
                    HVX_Vector ve[4], vo[4];
                    for (int i = 0; i < 4; ++i) {
                        HVX_Vector vp = wq[cb + half * 4 + i];
                        ve[i] = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vp, v_0f), v_8);
                        vo[i] = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f), v_8);
                    }
                    for (int m = 0; m < M; ++m) {
                        const HVX_Vector *xv = (const HVX_Vector *)xq_q4_m[m];
                        const HVX_Vector *xs = (const HVX_Vector *)x_scales_m[m];
                        HVX_Vector d4[4];
                        for (int i = 0; i < 4; ++i) {
                            int c = cb + half * 4 + i;
                            HVX_Vector dv = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(ve[i], xv[2 * c + 0]), vo[i], xv[2 * c + 1]);
                            HVX_Vector d2 = Q6_Vw_vadd_VwVw(dv, Q6_V_vror_VR(dv, 4));
                            d4[i]         = Q6_Vw_vadd_VwVw(d2, Q6_V_vror_VR(d2, 8));
                        }
                        HVX_Vector a01 = Q6_V_lo_W(Q6_W_vdeal_VVR(d4[1], d4[0], -4));
                        HVX_Vector a23 = Q6_V_lo_W(Q6_W_vdeal_VVR(d4[3], d4[2], -4));
                        HVX_Vector gd  = Q6_Vsf_equals_Vw(Q6_V_lo_W(Q6_W_vdeal_VVR(a23, a01, -4)));
                        HVX_Vector sc  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_ws[half], xs[2 * b + half]));
                        v_acc[m]       = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(gd, sc), v_acc[m]));
                    }
                }
            }
            for (int m = 0; m < M; ++m) y_out_m[m][r] = hvx_hsum_f32(v_acc[m]);
            continue;
        }

        float acc[Q4_DSP_MAX_BATCH] = {0};
        for (int c = 0; c < n_chunks256; ++c) {
            HVX_Vector vp     = wq[c];
            HVX_Vector v_even = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vp, v_0f), v_8);
            HVX_Vector v_odd  = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f), v_8);
            int g_base = c << 3;
            float wsf[8];
            for (int g = 0; g < 8; ++g) wsf[g] = fast_fp16_to_f32(ws[g_base + g]);
            for (int m = 0; m < M; ++m) {
                const HVX_Vector *xv = (const HVX_Vector *)xq_q4_m[m];
                HVX_Vector dot_v = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(v_even, xv[2 * c + 0]), v_odd, xv[2 * c + 1]);
                *(HVX_Vector *)lane_buf = dot_v;
                for (int g = 0; g < 8; ++g) {
                    int32_t gdot = lane_buf[4 * g + 0] + lane_buf[4 * g + 1]
                                 + lane_buf[4 * g + 2] + lane_buf[4 * g + 3];
                    acc[m] += (float)gdot * wsf[g] * x_scales_m[m][g_base + g];
                }
            }
        }
        for (int m = 0; m < M; ++m) y_out_m[m][r] = acc[m];
    }
}

void hvx_gemm_q2_mix_range(
    const uint8_t *w_blob,
    int            rows,
    int            cols,
    int            block_size,
    int            M,
    const int8_t * const *xq_q2_m,
    const float  * const *x_scales_m,
    const float  * const *x_sum_grp_m,
    float        * const *y_out_m,
    int            row_start,
    int            row_end)
{
    if (M <= 1) {
        hvx_gemv_q2_mix_range(w_blob, rows, cols, block_size,
                              xq_q2_m[0], x_scales_m[0], x_sum_grp_m[0], y_out_m[0], row_start, row_end);
        return;
    }

    const int k_pad      = align_up_int(cols, 512);
    const int q_stride   = k_pad >> 2;
    const int n_grp      = k_pad / block_size;
    const int plane_q_sz = align_up_int(rows * q_stride, 128);

    const uint8_t  *plane_q  = w_blob;
    const uint16_t *plane_sz = (const uint16_t *)(w_blob + plane_q_sz);

    const HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    const int n_chunks512  = k_pad >> 9;
    const int use_vec32    = (block_size == 32) && ((n_chunks512 & 1) == 0) && ((n_grp & 31) == 0);
    const int use_vec32_c1 = (block_size == 32) && (n_chunks512 == 1) && (n_grp == 16)
                          && (((uintptr_t)plane_sz & 127U) == 0U);
    const int use_vec64    = (block_size == 64) && ((n_chunks512 & 3) == 0) && ((n_grp & 31) == 0)
                          && (((uintptr_t)plane_sz & 127U) == 0U);
    const int use_vec64_c1 = (block_size == 64) && (n_chunks512 == 1) && (n_grp == 8)
                          && (((uintptr_t)plane_sz & 127U) == 0U);

    if (row_start < row_end) {
        int pf_rows = (row_end - row_start < 4) ? (row_end - row_start) : 4;
        hvx_l2fetch_1d(plane_q  + (size_t)row_start * (size_t)q_stride, (uint32_t)(pf_rows * q_stride));
        hvx_l2fetch_1d(plane_sz + (size_t)row_start * (size_t)(n_grp * 2), (uint32_t)(pf_rows * n_grp * 4));
    }

    // Fast path for cols==512 (down_proj [2048, 512]): 2 rows x M tokens per 128B [sc,zr] load
    if (__builtin_expect(use_vec32_c1, 0)) {
        HVX_Vector v_xs[Q4_DSP_MAX_BATCH], v_xsm[Q4_DSP_MAX_BATCH];
        HVX_Vector xv0[Q4_DSP_MAX_BATCH], xv1[Q4_DSP_MAX_BATCH], xv2[Q4_DSP_MAX_BATCH], xv3[Q4_DSP_MAX_BATCH];
        float xs_rep[32] __attribute__((aligned(128)));
        float xsm_rep[32] __attribute__((aligned(128)));
        for (int m = 0; m < M; ++m) {
            for (int i = 0; i < 16; ++i) {
                xs_rep[i]  = xs_rep[16 + i]  = x_scales_m[m][i];
                xsm_rep[i] = xsm_rep[16 + i] = x_sum_grp_m[m][i];
            }
            v_xs[m]  = *(const HVX_Vector *)xs_rep;
            v_xsm[m] = *(const HVX_Vector *)xsm_rep;
            const HVX_Vector *xv = (const HVX_Vector *)xq_q2_m[m];
            xv0[m] = xv[0]; xv1[m] = xv[1]; xv2[m] = xv[2]; xv3[m] = xv[3];
        }

        int r = row_start;
        if (r < row_end && (r & 1) != 0) {
            for (int m = 0; m < M; ++m) {
                hvx_gemv_q2_mix_range(w_blob, rows, cols, block_size,
                                      xq_q2_m[m], x_scales_m[m], x_sum_grp_m[m], y_out_m[m], r, r + 1);
            }
            r++;
        }
        for (; r + 1 < row_end; r += 2) {
            if (r + 6 < row_end) {
                hvx_l2fetch_1d(plane_q  + (size_t)(r + 4) * 128U, 256U);
                hvx_l2fetch_1d(plane_sz + (size_t)(r + 4) * 32U,  128U);
            }
            const HVX_Vector * restrict wq    = (const HVX_Vector *)(plane_q + (size_t)r * 128U);
            const HVX_Vector * restrict wsz_v = (const HVX_Vector *)(plane_sz + (size_t)r * 32U);

            HVX_Vector vp0 = wq[0];
            HVX_Vector q00 = Q6_V_vand_VV(vp0, v_03);
            HVX_Vector q01 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp0, 2), v_03);
            HVX_Vector q02 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp0, 4), v_03);
            HVX_Vector q03 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp0, 6), v_03);

            HVX_Vector p0_m[Q4_DSP_MAX_BATCH];
            for (int m = 0; m < M; ++m) {
                HVX_Vector d0 = Q6_Vw_vrmpy_VubVb(q00, xv0[m]);
                d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, q01, xv1[m]);
                d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, q02, xv2[m]);
                d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, q03, xv3[m]);
                p0_m[m] = Q6_Vw_vadd_VwVw(d0, Q6_V_vror_VR(d0, 4));
            }

            HVX_Vector vp1 = wq[1];
            HVX_Vector q10 = Q6_V_vand_VV(vp1, v_03);
            HVX_Vector q11 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp1, 2), v_03);
            HVX_Vector q12 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp1, 4), v_03);
            HVX_Vector q13 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp1, 6), v_03);

            HVX_VectorPair sz = Q6_Wsf_vcvt_Vhf(wsz_v[0]);
            HVX_Vector v_sc = Q6_V_lo_W(sz);
            HVX_Vector v_zr = Q6_V_hi_W(sz);

            for (int m = 0; m < M; ++m) {
                HVX_Vector d1 = Q6_Vw_vrmpy_VubVb(q10, xv0[m]);
                d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, q11, xv1[m]);
                d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, q12, xv2[m]);
                d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, q13, xv3[m]);
                HVX_Vector p1 = Q6_Vw_vadd_VwVw(d1, Q6_V_vror_VR(d1, 4));

                HVX_Vector gd      = Q6_Vsf_equals_Vw(Q6_V_lo_W(Q6_W_vdeal_VVR(p1, p0_m[m], -4)));
                HVX_Vector v_sc_xs = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sc, v_xs[m]));
                HVX_Vector t1      = Q6_Vqf32_vmpy_VsfVsf(gd, v_sc_xs);
                HVX_Vector t2      = Q6_Vqf32_vmpy_VsfVsf(v_zr, v_xsm[m]);
                HVX_Vector tot     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(t1, t2));
                tot = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(tot, Q6_V_vror_VR(tot, 4)));
                tot = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(tot, Q6_V_vror_VR(tot, 8)));
                tot = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(tot, Q6_V_vror_VR(tot, 16)));
                tot = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(tot, Q6_V_vror_VR(tot, 32)));
                int32_t b0 = Q6_R_vextract_VR(tot, 0);
                int32_t b1 = Q6_R_vextract_VR(tot, 64);
                memcpy(&y_out_m[m][r + 0], &b0, 4);
                memcpy(&y_out_m[m][r + 1], &b1, 4);
            }
        }
        if (r < row_end) {
            for (int m = 0; m < M; ++m) {
                hvx_gemv_q2_mix_range(w_blob, rows, cols, block_size,
                                      xq_q2_m[m], x_scales_m[m], x_sum_grp_m[m], y_out_m[m], r, r + 1);
            }
        }
        return;
    }

    if (__builtin_expect(use_vec32, 1)) {
        const int n_b1024 = n_chunks512 >> 1;
        for (int r = row_start; r < row_end; ++r) {
            if (r + 4 < row_end) {
                hvx_l2fetch_1d(plane_q  + (size_t)(r + 4) * (size_t)q_stride, (uint32_t)q_stride);
                hvx_l2fetch_1d(plane_sz + (size_t)(r + 4) * (size_t)(n_grp * 2), (uint32_t)(n_grp * 4));
            }
            const HVX_Vector * restrict wq    = (const HVX_Vector *)(plane_q + (size_t)r * (size_t)q_stride);
            const HVX_Vector * restrict wsz_v = (const HVX_Vector *)(plane_sz + (size_t)r * (size_t)(n_grp * 2));
            HVX_Vector v_acc[Q4_DSP_MAX_BATCH];
            for (int m = 0; m < M; ++m) v_acc[m] = Q6_V_vzero();

            for (int b = 0; b < n_b1024; ++b) {
                int c0 = b << 1;
                int c1 = c0 + 1;

                HVX_Vector vp0 = wq[c0];
                HVX_Vector q00 = Q6_V_vand_VV(vp0, v_03);
                HVX_Vector q01 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp0, 2), v_03);
                HVX_Vector q02 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp0, 4), v_03);
                HVX_Vector q03 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp0, 6), v_03);

                HVX_Vector p0_m[Q4_DSP_MAX_BATCH];
                for (int m = 0; m < M; ++m) {
                    const HVX_Vector *xv = (const HVX_Vector *)xq_q2_m[m];
                    HVX_Vector d0 = Q6_Vw_vrmpy_VubVb(q00, xv[4 * c0 + 0]);
                    d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, q01, xv[4 * c0 + 1]);
                    d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, q02, xv[4 * c0 + 2]);
                    d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, q03, xv[4 * c0 + 3]);
                    p0_m[m] = Q6_Vw_vadd_VwVw(d0, Q6_V_vror_VR(d0, 4));
                }

                HVX_Vector vp1 = wq[c1];
                HVX_Vector q10 = Q6_V_vand_VV(vp1, v_03);
                HVX_Vector q11 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp1, 2), v_03);
                HVX_Vector q12 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp1, 4), v_03);
                HVX_Vector q13 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp1, 6), v_03);

                HVX_VectorPair sz = Q6_Wsf_vcvt_Vhf(wsz_v[b]);
                HVX_Vector v_sc = Q6_V_lo_W(sz);
                HVX_Vector v_zr = Q6_V_hi_W(sz);

                for (int m = 0; m < M; ++m) {
                    const HVX_Vector *xv  = (const HVX_Vector *)xq_q2_m[m];
                    const HVX_Vector *xs  = (const HVX_Vector *)x_scales_m[m];
                    const HVX_Vector *xsm = (const HVX_Vector *)x_sum_grp_m[m];

                    HVX_Vector d1 = Q6_Vw_vrmpy_VubVb(q10, xv[4 * c1 + 0]);
                    d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, q11, xv[4 * c1 + 1]);
                    d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, q12, xv[4 * c1 + 2]);
                    d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, q13, xv[4 * c1 + 3]);
                    HVX_Vector p1 = Q6_Vw_vadd_VwVw(d1, Q6_V_vror_VR(d1, 4));

                    HVX_Vector gd      = Q6_Vsf_equals_Vw(Q6_V_lo_W(Q6_W_vdeal_VVR(p1, p0_m[m], -4)));
                    HVX_Vector v_sc_xs = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sc, xs[b]));
                    HVX_Vector t1      = Q6_Vqf32_vmpy_VsfVsf(gd, v_sc_xs);
                    HVX_Vector t2      = Q6_Vqf32_vmpy_VsfVsf(v_zr, xsm[b]);
                    HVX_Vector sum     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(t1, t2));
                    v_acc[m]           = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_acc[m], sum));
                }
            }
            for (int m = 0; m < M; ++m) y_out_m[m][r] = hvx_hsum_f32(v_acc[m]);
        }
        return;
    }

    // Fast path for cols==512, block_size==64 (cold routed experts down_proj [2048, 512]):
    // Process 4 rows x M tokens per 128B [sc,zr] load
    if (__builtin_expect(use_vec64_c1, 0)) {
        HVX_Vector v_xs[Q4_DSP_MAX_BATCH], v_xsm[Q4_DSP_MAX_BATCH];
        HVX_Vector xv0[Q4_DSP_MAX_BATCH], xv1[Q4_DSP_MAX_BATCH], xv2[Q4_DSP_MAX_BATCH], xv3[Q4_DSP_MAX_BATCH];
        float xs_rep[32]  __attribute__((aligned(128)));
        float xsm_rep[32] __attribute__((aligned(128)));
        for (int m = 0; m < M; ++m) {
            for (int i = 0; i < 16; ++i) xs_rep[i] = xs_rep[16 + i] = x_scales_m[m][i];
            for (int i = 0; i < 8;  ++i) xsm_rep[i] = xsm_rep[8 + i] = xsm_rep[16 + i] = xsm_rep[24 + i] = x_sum_grp_m[m][i];
            v_xs[m]  = *(const HVX_Vector *)xs_rep;
            v_xsm[m] = *(const HVX_Vector *)xsm_rep;
            const HVX_Vector *xv = (const HVX_Vector *)xq_q2_m[m];
            xv0[m] = xv[0]; xv1[m] = xv[1]; xv2[m] = xv[2]; xv3[m] = xv[3];
        }

        int r = row_start;
        while (r < row_end && (r & 3) != 0) {
            for (int m = 0; m < M; ++m) {
                hvx_gemv_q2_mix_range(w_blob, rows, cols, block_size,
                                      xq_q2_m[m], x_scales_m[m], x_sum_grp_m[m], y_out_m[m], r, r + 1);
            }
            r++;
        }
        for (; r + 3 < row_end; r += 4) {
            if (r + 8 < row_end) {
                hvx_l2fetch_1d(plane_q  + (size_t)(r + 4) * 128U, 512U);
                hvx_l2fetch_1d(plane_sz + (size_t)(r + 4) * 16U,  128U);
            }
            const HVX_Vector * restrict wq    = (const HVX_Vector *)(plane_q + (size_t)r * 128U);
            const HVX_Vector * restrict wsz_v = (const HVX_Vector *)(plane_sz + (size_t)r * 16U);

            HVX_Vector p_rows[Q4_DSP_MAX_BATCH][4];
            for (int i = 0; i < 4; ++i) {
                HVX_Vector vp = wq[i];
                HVX_Vector q0 = Q6_V_vand_VV(vp, v_03);
                HVX_Vector q1 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 2), v_03);
                HVX_Vector q2 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_03);
                HVX_Vector q3 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 6), v_03);
                for (int m = 0; m < M; ++m) {
                    HVX_Vector d = Q6_Vw_vrmpy_VubVb(q0, xv0[m]);
                    d = Q6_Vw_vrmpyacc_VwVubVb(d, q1, xv1[m]);
                    d = Q6_Vw_vrmpyacc_VwVubVb(d, q2, xv2[m]);
                    d = Q6_Vw_vrmpyacc_VwVubVb(d, q3, xv3[m]);
                    p_rows[m][i] = Q6_Vw_vadd_VwVw(d, Q6_V_vror_VR(d, 4));
                }
            }

            HVX_VectorPair sz = Q6_Wsf_vcvt_Vhf(wsz_v[0]);
            HVX_Vector v_sc = Q6_V_lo_W(sz);
            HVX_Vector v_zr = Q6_V_hi_W(sz);

            for (int m = 0; m < M; ++m) {
                HVX_Vector gd01  = Q6_Vsf_equals_Vw(Q6_V_lo_W(Q6_W_vdeal_VVR(p_rows[m][1], p_rows[m][0], -4)));
                HVX_Vector gd23  = Q6_Vsf_equals_Vw(Q6_V_lo_W(Q6_W_vdeal_VVR(p_rows[m][3], p_rows[m][2], -4)));
                HVX_Vector s01   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(gd01, v_xs[m]));
                HVX_Vector s23   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(gd23, v_xs[m]));
                HVX_Vector a01   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s01, Q6_V_vror_VR(s01, 4)));
                HVX_Vector a23   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s23, Q6_V_vror_VR(s23, 4)));
                HVX_Vector v_g64 = Q6_V_lo_W(Q6_W_vdeal_VVR(a23, a01, -4));

                HVX_Vector t1  = Q6_Vqf32_vmpy_VsfVsf(v_sc, v_g64);
                HVX_Vector t2  = Q6_Vqf32_vmpy_VsfVsf(v_zr, v_xsm[m]);
                HVX_Vector tot = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(t1, t2));
                tot = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(tot, Q6_V_vror_VR(tot, 4)));
                tot = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(tot, Q6_V_vror_VR(tot, 8)));
                tot = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(tot, Q6_V_vror_VR(tot, 16)));
                int32_t b0 = Q6_R_vextract_VR(tot, 0);
                int32_t b1 = Q6_R_vextract_VR(tot, 32);
                int32_t b2 = Q6_R_vextract_VR(tot, 64);
                int32_t b3 = Q6_R_vextract_VR(tot, 96);
                memcpy(&y_out_m[m][r + 0], &b0, 4);
                memcpy(&y_out_m[m][r + 1], &b1, 4);
                memcpy(&y_out_m[m][r + 2], &b2, 4);
                memcpy(&y_out_m[m][r + 3], &b3, 4);
            }
        }
        for (; r < row_end; ++r) {
            for (int m = 0; m < M; ++m) {
                hvx_gemv_q2_mix_range(w_blob, rows, cols, block_size,
                                      xq_q2_m[m], x_scales_m[m], x_sum_grp_m[m], y_out_m[m], r, r + 1);
            }
        }
        return;
    }

    // Fast path for cols==2048 (multiple of 2048), block_size==64 (cold routed experts gate/up_proj):
    // 1 single 128B [sc,zr] load per 2048 cols across M tokens
    if (__builtin_expect(use_vec64, 1)) {
        const int n_b2048 = n_chunks512 >> 2;
        for (int r = row_start; r < row_end; ++r) {
            if (r + 4 < row_end) {
                hvx_l2fetch_1d(plane_q  + (size_t)(r + 4) * (size_t)q_stride, (uint32_t)q_stride);
                hvx_l2fetch_1d(plane_sz + (size_t)(r + 4) * (size_t)(n_grp * 2), (uint32_t)(n_grp * 4));
            }
            const HVX_Vector * restrict wq    = (const HVX_Vector *)(plane_q  + (size_t)r * (size_t)q_stride);
            const HVX_Vector * restrict wsz_v = (const HVX_Vector *)(plane_sz + (size_t)r * (size_t)(n_grp * 2));
            HVX_Vector v_acc[Q4_DSP_MAX_BATCH];
            for (int m = 0; m < M; ++m) v_acc[m] = Q6_V_vzero();

            for (int b = 0; b < n_b2048; ++b) {
                int c0 = b << 2;
                HVX_Vector p_c[Q4_DSP_MAX_BATCH][4];
                for (int i = 0; i < 4; ++i) {
                    int c = c0 + i;
                    HVX_Vector vp = wq[c];
                    HVX_Vector q0 = Q6_V_vand_VV(vp, v_03);
                    HVX_Vector q1 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 2), v_03);
                    HVX_Vector q2 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_03);
                    HVX_Vector q3 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 6), v_03);
                    for (int m = 0; m < M; ++m) {
                        const HVX_Vector *xv = (const HVX_Vector *)xq_q2_m[m];
                        HVX_Vector d = Q6_Vw_vrmpy_VubVb(q0, xv[4 * c + 0]);
                        d = Q6_Vw_vrmpyacc_VwVubVb(d, q1, xv[4 * c + 1]);
                        d = Q6_Vw_vrmpyacc_VwVubVb(d, q2, xv[4 * c + 2]);
                        d = Q6_Vw_vrmpyacc_VwVubVb(d, q3, xv[4 * c + 3]);
                        p_c[m][i] = Q6_Vw_vadd_VwVw(d, Q6_V_vror_VR(d, 4));
                    }
                }
                HVX_VectorPair sz = Q6_Wsf_vcvt_Vhf(wsz_v[b]);
                HVX_Vector v_sc = Q6_V_lo_W(sz);
                HVX_Vector v_zr = Q6_V_hi_W(sz);

                for (int m = 0; m < M; ++m) {
                    const HVX_Vector *xs_v  = (const HVX_Vector *)x_scales_m[m];
                    const HVX_Vector *xsm_v = (const HVX_Vector *)x_sum_grp_m[m];
                    HVX_Vector gd01  = Q6_Vsf_equals_Vw(Q6_V_lo_W(Q6_W_vdeal_VVR(p_c[m][1], p_c[m][0], -4)));
                    HVX_Vector gd23  = Q6_Vsf_equals_Vw(Q6_V_lo_W(Q6_W_vdeal_VVR(p_c[m][3], p_c[m][2], -4)));
                    HVX_Vector s01   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(gd01, xs_v[2 * b + 0]));
                    HVX_Vector s23   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(gd23, xs_v[2 * b + 1]));
                    HVX_Vector a01   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s01, Q6_V_vror_VR(s01, 4)));
                    HVX_Vector a23   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s23, Q6_V_vror_VR(s23, 4)));
                    HVX_Vector v_g64 = Q6_V_lo_W(Q6_W_vdeal_VVR(a23, a01, -4));

                    HVX_Vector t1  = Q6_Vqf32_vmpy_VsfVsf(v_sc, v_g64);
                    HVX_Vector t2  = Q6_Vqf32_vmpy_VsfVsf(v_zr, xsm_v[b]);
                    HVX_Vector sum = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(t1, t2));
                    v_acc[m] = (n_b2048 == 1) ? sum : Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_acc[m], sum));
                }
            }
            for (int m = 0; m < M; ++m) y_out_m[m][r] = hvx_hsum_f32(v_acc[m]);
        }
        return;
    }

    for (int m = 0; m < M; ++m) {
        hvx_gemv_q2_mix_range(w_blob, rows, cols, block_size,
                              xq_q2_m[m], x_scales_m[m], x_sum_grp_m[m], y_out_m[m], row_start, row_end);
    }
}

void hvx_gemm_q6_k_range(
    const uint8_t *w_blob,
    int            rows,
    int            cols,
    int            M,
    const int8_t * const *xq_m,
    const int8_t * const *xq_q4_m,
    const int8_t * const *xq_q2_m,
    const float  * const *x_scales_m,
    float        * const *y_out_m,
    int            row_start,
    int            row_end)
{
    if (M <= 1) {
        hvx_gemv_q6_k_range(w_blob, rows, cols, xq_m[0], xq_q4_m[0], xq_q2_m[0], x_scales_m[0], y_out_m[0], row_start, row_end);
        return;
    }

    const int k_pad     = align_up_int(cols, 256);
    const int ql_stride = k_pad >> 1;
    const int qh_stride = k_pad >> 2;
    const int sc_stride = k_pad >> 4;
    const int d_stride  = k_pad >> 8;

    const int p_ql_sz = align_up_int(rows * ql_stride, 128);
    const int p_qh_sz = align_up_int(rows * qh_stride, 128);
    const int p_sc_sz = align_up_int(rows * sc_stride, 128);

    const uint8_t  *plane_ql = w_blob;
    const uint8_t  *plane_qh = plane_ql + p_ql_sz;
    const int8_t   *plane_sc = (const int8_t *)(plane_qh + p_qh_sz);
    const uint16_t *plane_d  = (const uint16_t *)((const uint8_t *)plane_sc + p_sc_sz);

    const int n_sb       = k_pad >> 8;
    const int n_pairs    = n_sb >> 1;
    const int qh_aligned = ((qh_stride & 127) == 0);

    if ((n_sb & 1) != 0 || !xq_q4_m[0] || !xq_q2_m[0]) {
        for (int m = 0; m < M; ++m) {
            hvx_gemv_q6_k_range(w_blob, rows, cols, xq_m[m], xq_q4_m[m], xq_q2_m[m], x_scales_m[m], y_out_m[m], row_start, row_end);
        }
        return;
    }

    const HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_32 = Q6_Vb_vsplat_R(32);

    const int use_vec_q6m = (n_sb == 8 && sc_stride == 128 && qh_aligned && (((uintptr_t)plane_sc & 127U) == 0U));

    if (__builtin_expect(use_vec_q6m, 1)) {
        // Pre-duplicate x_scales[m][0..63] -> [M][4] HVX vectors (each scale repeated x2 for sub-blocks of 16)
        HVX_Vector v_xsc_m[Q4_DSP_MAX_BATCH][4];
        float xsc_tmp[32] __attribute__((aligned(128)));
        for (int m = 0; m < M; ++m) {
            for (int p = 0; p < 4; ++p) {
                int g0 = p << 4;
                for (int i = 0; i < 16; ++i) {
                    xsc_tmp[2 * i + 0] = x_scales_m[m][g0 + i];
                    xsc_tmp[2 * i + 1] = x_scales_m[m][g0 + i];
                }
                v_xsc_m[m][p] = *(const HVX_Vector *)xsc_tmp;
            }
        }

        const HVX_VectorPred q_lo16 = Q6_Q_vsetq_R(64);

        if (row_start < row_end) {
            int pf_rows = (row_end - row_start < 4) ? (row_end - row_start) : 4;
            hvx_l2fetch_1d(plane_ql + (size_t)row_start * (size_t)ql_stride, (uint32_t)(pf_rows * ql_stride));
            hvx_l2fetch_1d(plane_qh + (size_t)row_start * (size_t)qh_stride, (uint32_t)(pf_rows * qh_stride));
            hvx_l2fetch_1d(plane_sc + (size_t)row_start * (size_t)sc_stride, (uint32_t)(pf_rows * sc_stride));
            hvx_l2fetch_1d(plane_d  + (size_t)row_start * (size_t)d_stride,  (uint32_t)(pf_rows * d_stride * 2));
        }

        for (int r = row_start; r < row_end; ++r) {
            if (r + 4 < row_end) {
                hvx_l2fetch_1d(plane_ql + (size_t)(r + 4) * (size_t)ql_stride, (uint32_t)ql_stride);
                hvx_l2fetch_1d(plane_qh + (size_t)(r + 4) * (size_t)qh_stride, (uint32_t)qh_stride);
                hvx_l2fetch_1d(plane_sc + (size_t)(r + 4) * (size_t)sc_stride, (uint32_t)sc_stride);
                hvx_l2fetch_1d(plane_d  + (size_t)(r + 4) * (size_t)d_stride,  (uint32_t)(d_stride * 2));
            }
            const HVX_Vector * restrict ql_v  = (const HVX_Vector *)(plane_ql + (size_t)r * (size_t)ql_stride);
            const HVX_Vector * restrict qh_v  = (const HVX_Vector *)(plane_qh + (size_t)r * (size_t)qh_stride);
            const HVX_Vector * restrict sc_v  = (const HVX_Vector *)(plane_sc + (size_t)r * (size_t)sc_stride);
            const uint16_t   * restrict d_row = plane_d + (size_t)r * (size_t)d_stride;

            HVX_VectorPair sh_eo  = Q6_Wh_vsxt_Vb(sc_v[0]);
            HVX_VectorPair sh_ord = Q6_W_vshuff_VVR(Q6_V_hi_W(sh_eo), Q6_V_lo_W(sh_eo), -2);
            HVX_VectorPair sw0_eo = Q6_Ww_vsxt_Vh(Q6_V_lo_W(sh_ord));
            HVX_VectorPair sw0    = Q6_W_vshuff_VVR(Q6_V_hi_W(sw0_eo), Q6_V_lo_W(sw0_eo), -4);
            HVX_VectorPair sw1_eo = Q6_Ww_vsxt_Vh(Q6_V_hi_W(sh_ord));
            HVX_VectorPair sw1    = Q6_W_vshuff_VVR(Q6_V_hi_W(sw1_eo), Q6_V_lo_W(sw1_eo), -4);
            HVX_Vector v_sc_f[4]  = {
                Q6_Vsf_equals_Vw(Q6_V_lo_W(sw0)), Q6_Vsf_equals_Vw(Q6_V_hi_W(sw0)),
                Q6_Vsf_equals_Vw(Q6_V_lo_W(sw1)), Q6_Vsf_equals_Vw(Q6_V_hi_W(sw1))
            };

            HVX_Vector v_acc[Q4_DSP_MAX_BATCH];
            for (int m = 0; m < M; ++m) v_acc[m] = Q6_V_vzero();

            for (int p = 0; p < 4; ++p) {
                int sb0 = p << 1;
                int sb1 = sb0 + 1;

                // Sequential weight unpack across sb0, sb1, qh -> keeps live HVX regs <= 18 (zero spills!)
                HVX_Vector p0_m[Q4_DSP_MAX_BATCH];
                {
                    HVX_Vector vql0 = ql_v[sb0];
                    HVX_Vector l0_e = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vql0, v_0f), v_32);
                    HVX_Vector l0_o = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vql0, 4), v_0f), v_32);
                    for (int m = 0; m < M; ++m) {
                        const HVX_Vector *xv_q4 = (const HVX_Vector *)xq_q4_m[m];
                        HVX_Vector dql0 = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(l0_e, xv_q4[2 * sb0 + 0]),
                                                                l0_o, xv_q4[2 * sb0 + 1]);
                        p0_m[m] = Q6_Vw_vadd_VwVw(dql0, Q6_V_vror_VR(dql0, 4));
                    }
                }
                HVX_Vector ql_pair_m[Q4_DSP_MAX_BATCH];
                {
                    HVX_Vector vql1 = ql_v[sb1];
                    HVX_Vector l1_e = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vql1, v_0f), v_32);
                    HVX_Vector l1_o = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vql1, 4), v_0f), v_32);
                    for (int m = 0; m < M; ++m) {
                        const HVX_Vector *xv_q4 = (const HVX_Vector *)xq_q4_m[m];
                        HVX_Vector dql1 = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(l1_e, xv_q4[2 * sb1 + 0]),
                                                                l1_o, xv_q4[2 * sb1 + 1]);
                        HVX_Vector p1 = Q6_Vw_vadd_VwVw(dql1, Q6_V_vror_VR(dql1, 4));
                        ql_pair_m[m]  = Q6_V_lo_W(Q6_W_vdeal_VVR(p1, p0_m[m], -4));
                    }
                }

                float d0 = fast_fp16_to_f32(d_row[sb0]);
                float d1 = fast_fp16_to_f32(d_row[sb1]);
                uint32_t d0u, d1u;
                memcpy(&d0u, &d0, 4);
                memcpy(&d1u, &d1, 4);
                HVX_Vector v_d    = Q6_V_vmux_QVV(q_lo16, Q6_V_vsplat_R((int32_t)d0u), Q6_V_vsplat_R((int32_t)d1u));
                HVX_Vector v_sc_d = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sc_f[p], v_d));

                HVX_Vector vqh = qh_v[p];
                HVX_Vector h0  = Q6_V_vand_VV(vqh, v_03);
                HVX_Vector h1  = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vqh, 2), v_03);
                HVX_Vector h2  = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vqh, 4), v_03);
                HVX_Vector h3  = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vqh, 6), v_03);
                for (int m = 0; m < M; ++m) {
                    const HVX_Vector *xv_q2 = (const HVX_Vector *)xq_q2_m[m];
                    HVX_Vector dqh = Q6_Vw_vrmpy_VubVb(h0, xv_q2[4 * p + 0]);
                    dqh = Q6_Vw_vrmpyacc_VwVubVb(dqh, h1, xv_q2[4 * p + 1]);
                    dqh = Q6_Vw_vrmpyacc_VwVubVb(dqh, h2, xv_q2[4 * p + 2]);
                    dqh = Q6_Vw_vrmpyacc_VwVubVb(dqh, h3, xv_q2[4 * p + 3]);
                    HVX_Vector sdot_f  = Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(ql_pair_m[m], Q6_Vw_vasl_VwR(dqh, 4)));
                    HVX_Vector v_sc_ef = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sc_d, v_xsc_m[m][p]));
                    v_acc[m] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sdot_f, v_sc_ef), v_acc[m]));
                }
            }
            for (int m = 0; m < M; ++m) y_out_m[m][r] = hvx_hsum_f32(v_acc[m]);
        }
        return;
    }

    __atomic_fetch_add(&g_hvx_scalar_fallbacks[2], 1U, __ATOMIC_RELAXED);
    int32_t lane_ql0[32] __attribute__((aligned(128)));
    int32_t lane_ql1[32] __attribute__((aligned(128)));
    int32_t lane_qh[32]  __attribute__((aligned(128)));
    uint8_t qh_tmp[128]  __attribute__((aligned(128)));

    if (row_start < row_end) {
        int pf_rows = (row_end - row_start < 4) ? (row_end - row_start) : 4;
        hvx_l2fetch_1d(plane_ql + (size_t)row_start * (size_t)ql_stride, (uint32_t)(pf_rows * ql_stride));
        hvx_l2fetch_1d(plane_qh + (size_t)row_start * (size_t)qh_stride, (uint32_t)(pf_rows * qh_stride));
        hvx_l2fetch_1d(plane_sc + (size_t)row_start * (size_t)sc_stride, (uint32_t)(pf_rows * sc_stride));
        hvx_l2fetch_1d(plane_d  + (size_t)row_start * (size_t)d_stride,  (uint32_t)(pf_rows * d_stride * 2));
    }

    for (int r = row_start; r < row_end; ++r) {
        if (r + 4 < row_end) {
            hvx_l2fetch_1d(plane_ql + (size_t)(r + 4) * (size_t)ql_stride, (uint32_t)ql_stride);
            hvx_l2fetch_1d(plane_qh + (size_t)(r + 4) * (size_t)qh_stride, (uint32_t)qh_stride);
            hvx_l2fetch_1d(plane_sc + (size_t)(r + 4) * (size_t)sc_stride, (uint32_t)sc_stride);
            hvx_l2fetch_1d(plane_d  + (size_t)(r + 4) * (size_t)d_stride,  (uint32_t)(d_stride * 2));
        }

        const uint8_t  *ql_row = plane_ql + (size_t)r * (size_t)ql_stride;
        const uint8_t  *qh_row = plane_qh + (size_t)r * (size_t)qh_stride;
        const int8_t   *sc_row = plane_sc + (size_t)r * (size_t)sc_stride;
        const uint16_t *d_row  = plane_d  + (size_t)r * (size_t)d_stride;
        const HVX_Vector * restrict ql_v = (const HVX_Vector *)ql_row;

        float acc[Q4_DSP_MAX_BATCH] = {0};

        for (int p = 0; p < n_pairs; ++p) {
            int sb0 = p << 1;
            int sb1 = sb0 + 1;

            // Unpack weights ONCE per pair for all M tokens!
            HVX_Vector vql0 = ql_v[sb0];
            HVX_Vector l0_e = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vql0, v_0f), v_32);
            HVX_Vector l0_o = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vql0, 4), v_0f), v_32);

            HVX_Vector vql1 = ql_v[sb1];
            HVX_Vector l1_e = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vql1, v_0f), v_32);
            HVX_Vector l1_o = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vql1, 4), v_0f), v_32);

            HVX_Vector vqh;
            if (__builtin_expect(qh_aligned, 1)) {
                vqh = ((const HVX_Vector *)qh_row)[p];
            } else {
                memcpy(qh_tmp, qh_row + (p << 7), 128);
                vqh = *(const HVX_Vector *)qh_tmp;
            }
            HVX_Vector h0 = Q6_V_vand_VV(vqh, v_03);
            HVX_Vector h1 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vqh, 2), v_03);
            HVX_Vector h2 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vqh, 4), v_03);
            HVX_Vector h3 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vqh, 6), v_03);

            float d0 = fast_fp16_to_f32(d_row[sb0]);
            float d1 = fast_fp16_to_f32(d_row[sb1]);
            const int8_t *sc0 = sc_row + (sb0 << 4);
            const int8_t *sc1 = sc_row + (sb1 << 4);
            int g32_0 = sb0 << 3;
            int g32_1 = sb1 << 3;

            for (int m = 0; m < M; ++m) {
                const HVX_Vector *xv_q4 = (const HVX_Vector *)xq_q4_m[m];
                const HVX_Vector *xv_q2 = (const HVX_Vector *)xq_q2_m[m];
                const float      *xsc   = x_scales_m[m];

                HVX_Vector dql0 = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(l0_e, xv_q4[2 * sb0 + 0]), l0_o, xv_q4[2 * sb0 + 1]);
                HVX_Vector dql1 = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(l1_e, xv_q4[2 * sb1 + 0]), l1_o, xv_q4[2 * sb1 + 1]);
                HVX_Vector dqh  = Q6_Vw_vrmpy_VubVb(h0, xv_q2[4 * p + 0]);
                dqh = Q6_Vw_vrmpyacc_VwVubVb(dqh, h1, xv_q2[4 * p + 1]);
                dqh = Q6_Vw_vrmpyacc_VwVubVb(dqh, h2, xv_q2[4 * p + 2]);
                dqh = Q6_Vw_vrmpyacc_VwVubVb(dqh, h3, xv_q2[4 * p + 3]);

                *(HVX_Vector *)lane_ql0 = dql0;
                *(HVX_Vector *)lane_ql1 = dql1;
                *(HVX_Vector *)lane_qh  = dqh;

                float sb0_acc = 0.0f;
                for (int s = 0; s < 16; ++s) {
                    int32_t sdot = (lane_ql0[2 * s] + lane_ql0[2 * s + 1]) + (lane_qh[s] << 4);
                    sb0_acc += (float)sdot * (float)sc0[s] * xsc[g32_0 + (s >> 1)];
                }
                float sb1_acc = 0.0f;
                for (int s = 0; s < 16; ++s) {
                    int32_t sdot = (lane_ql1[2 * s] + lane_ql1[2 * s + 1]) + (lane_qh[16 + s] << 4);
                    sb1_acc += (float)sdot * (float)sc1[s] * xsc[g32_1 + (s >> 1)];
                }
                acc[m] += sb0_acc * d0 + sb1_acc * d1;
            }
        }
        for (int m = 0; m < M; ++m) y_out_m[m][r] = acc[m];
    }
}

void hvx_gemm_fp16_range(
    const uint8_t *w_blob,
    int            rows,
    int            cols,
    int            M,
    const float  * const *x_f32_m,
    float        * const *y_out_m,
    int            row_start,
    int            row_end)
{
    if (M <= 1) {
        hvx_gemv_fp16_range(w_blob, rows, cols, x_f32_m[0], y_out_m[0], row_start, row_end);
        return;
    }

    const uint16_t *w16 = (const uint16_t *)w_blob;
    int aligned_x = (((uintptr_t)w16 & 127U) == 0U) && ((cols & 63) == 0);
    for (int m = 0; m < M; ++m) {
        if (((uintptr_t)x_f32_m[m] & 127U) != 0U) aligned_x = 0;
    }

    if (row_start < row_end) {
        int pf_rows = (row_end - row_start < 2) ? (row_end - row_start) : 2;
        hvx_l2fetch_1d(w16 + (size_t)row_start * (size_t)cols, (uint32_t)(pf_rows * cols * 2));
    }

    for (int r = row_start; r < row_end; ++r) {
        if (r + 2 < row_end) {
            hvx_l2fetch_1d(w16 + (size_t)(r + 2) * (size_t)cols, (uint32_t)(cols * 2));
        }
        const uint16_t *wr = w16 + (size_t)r * (size_t)cols;
        if (__builtin_expect(aligned_x, 1)) {
            const HVX_Vector * restrict wr_v = (const HVX_Vector *)wr;
            const int n_b64 = cols >> 6;
            HVX_Vector acc0[Q4_DSP_MAX_BATCH], acc1[Q4_DSP_MAX_BATCH];
            for (int m = 0; m < M; ++m) {
                acc0[m] = Q6_V_vzero();
                acc1[m] = Q6_V_vzero();
            }
            for (int b = 0; b < n_b64; ++b) {
                HVX_VectorPair wp_eo = Q6_Wsf_vcvt_Vhf(wr_v[b]);
                HVX_VectorPair wp    = Q6_W_vshuff_VVR(Q6_V_hi_W(wp_eo), Q6_V_lo_W(wp_eo), -4);
                HVX_Vector wlo = Q6_V_lo_W(wp);
                HVX_Vector whi = Q6_V_hi_W(wp);
                for (int m = 0; m < M; ++m) {
                    const HVX_Vector *xv = (const HVX_Vector *)x_f32_m[m];
                    acc0[m] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(wlo, xv[2 * b + 0]), acc0[m]));
                    acc1[m] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(whi, xv[2 * b + 1]), acc1[m]));
                }
            }
            for (int m = 0; m < M; ++m) {
                y_out_m[m][r] = hvx_hsum_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(acc0[m], acc1[m])));
            }
            continue;
        }
        for (int m = 0; m < M; ++m) {
            hvx_gemv_fp16_range(w_blob, rows, cols, x_f32_m[m], y_out_m[m], r, r + 1);
        }
    }
}
