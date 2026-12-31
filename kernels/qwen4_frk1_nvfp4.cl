// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Native Intel Xe2 (bmg_g21 / bmg_g31) OpenCL kernels for Frank (FRK1) Qwen4 MoE:
//   - MODE_N_NVFP4 (E2M1 nibbles + UE4M3 / 16 block scales + s_global)
//   - FP8_ROW      (E4M3 bytes + FP32 per-row scales, e.g. Layer 0 protected experts)

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#include "xe2_common.h"

inline ushort frk_f32_to_bf16(float f) {
    return intel_convert_bfloat16_as_ushort(f);
}

inline float frk_e4m3_scale(uint code) {
    // Returns scale * 2^-8 (exact bit-rebias to fp16 -> float, matches inkling2_ops.cl)
    ushort bits = (ushort)(((code & 0x7Fu) << 7) | ((code & 0x80u) << 8));
    return convert_float(as_half(bits));
}

inline uint4 frk_e2m1_pairs(uint x) {
    return (uint4)(((x << 9) & 0x0E000E00u) | ((x << 12) & 0x80008000u),
                   ((x << 5) & 0x0E000E00u) | ((x << 8) & 0x80008000u),
                   ((x << 1) & 0x0E000E00u) | ((x << 4) & 0x80008000u),
                   ((x >> 3) & 0x0E000E00u) | ( x       & 0x80008000u));
}

inline float16 frk_e2m1_dec16(uint2 pk) {
    uint4 p0 = frk_e2m1_pairs(pk.x), p1 = frk_e2m1_pairs(pk.y);
    return (float16)(convert_float2(as_half2(p0.x)), convert_float2(as_half2(p0.y)),
                     convert_float2(as_half2(p0.z)), convert_float2(as_half2(p0.w)),
                     convert_float2(as_half2(p1.x)), convert_float2(as_half2(p1.y)),
                     convert_float2(as_half2(p1.z)), convert_float2(as_half2(p1.w)));
}

inline float frk_e2m1_dot16(uint2 pk, float8 xa, float8 xb) {
    float16 w = frk_e2m1_dec16(pk);
    float d0 = w.s0 * xa.s0, d1 = w.s1 * xa.s4;
    d0 = fma(w.s2, xa.s1, d0); d1 = fma(w.s3, xa.s5, d1);
    d0 = fma(w.s4, xa.s2, d0); d1 = fma(w.s5, xa.s6, d1);
    d0 = fma(w.s6, xa.s3, d0); d1 = fma(w.s7, xa.s7, d1);
    d0 = fma(w.s8, xb.s0, d0); d1 = fma(w.s9, xb.s4, d1);
    d0 = fma(w.sa, xb.s1, d0); d1 = fma(w.sb, xb.s5, d1);
    d0 = fma(w.sc, xb.s2, d0); d1 = fma(w.sd, xb.s6, d1);
    d0 = fma(w.se, xb.s3, d0); d1 = fma(w.sf, xb.s7, d1);
    return d0 + d1;
}

inline float8 frk_unpack_bf16_8(uint4 v) {
    uint8 u = (uint8)(
        (v.x & 0xFFFFu) << 16, v.x & 0xFFFF0000u,
        (v.y & 0xFFFFu) << 16, v.y & 0xFFFF0000u,
        (v.z & 0xFFFFu) << 16, v.z & 0xFFFF0000u,
        (v.w & 0xFFFFu) << 16, v.w & 0xFFFF0000u);
    return as_float8(u);
}

inline float frk_dot8(float8 a, float8 b) {
    float8 p = a * b;
    return ((p.s0 + p.s1) + (p.s2 + p.s3)) + ((p.s4 + p.s5) + (p.s6 + p.s7));
}

inline float frk_silu(float x) {
    return x / (1.0f + exp(-x));
}

// ============================================================================
// 1. NVFP4 MoE W13 (stacked [gate (0..I-1); up (I..2I-1)]) + SiLU*up
// Grid: ((I + 3) / 4, M * top_k, 1), local = (64, 1, 1)
// s_global_scaled = s_global * 4194304.0f (2^22)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void q4_frk1_nvfp4_w13_swiglu(
    __global const ushort* X,
    __global const int*    ids,
    __global const uchar*  W13,
    __global const uchar*  S13,
    const float            s_global_scaled,
    __global ushort*       Act,
    const int              inter_size,
    const int              K,
    const int              top_k
) {
    int wg_j  = get_group_id(0);
    int route = get_group_id(1);
    int lid   = get_local_id(0);
    int sg    = lid >> 4;
    int lane  = lid & 15;
    int j     = wg_j * 4 + sg;
    if (j >= inter_size) return;

    int expert = ids[route];
    int tok    = route / top_k;
    int n_rows = inter_size * 2;
    long g_row = (long)expert * (long)n_rows + (long)j;
    long u_row = g_row + (long)inter_size;
    long half_k = (long)(K >> 1);
    long n_grp  = (long)(K >> 4);

    __global const uint2* wg_ptr = (__global const uint2*)(W13 + g_row * half_k);
    __global const uint2* wu_ptr = (__global const uint2*)(W13 + u_row * half_k);
    __global const uchar* sg_ptr = S13 + g_row * n_grp;
    __global const uchar* su_ptr = S13 + u_row * n_grp;
    __global const uint4* x_ptr  = (__global const uint4*)(X + (long)tok * (long)K);

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (int g0 = 0; g0 < (int)n_grp; g0 += 16) {
        int g = g0 + lane;
        if (g < (int)n_grp) {
            uint2 pg = wg_ptr[g], pu = wu_ptr[g];
            uint scg = (uint)sg_ptr[g], scu = (uint)su_ptr[g];
            float8 xa = frk_unpack_bf16_8(x_ptr[g * 2]);
            float8 xb = frk_unpack_bf16_8(x_ptr[g * 2 + 1]);
            acc_g = fma(frk_e2m1_dot16(pg, xa, xb), frk_e4m3_scale(scg), acc_g);
            acc_u = fma(frk_e2m1_dot16(pu, xa, xb), frk_e4m3_scale(scu), acc_u);
        }
    }

    float gv = sub_group_reduce_add(acc_g) * s_global_scaled;
    float uv = sub_group_reduce_add(acc_u) * s_global_scaled;
    if (lane == 0) {
        Act[(long)route * (long)inter_size + (long)j] = frk_f32_to_bf16(frk_silu(gv) * uv);
    }
}

// ============================================================================
// 2. NVFP4 MoE W2 (down_proj) -> [M * top_k, H] BF16 (d_exp_out_)
// Grid: ((H + 3) / 4, M * top_k, 1), local = (64, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void q4_frk1_nvfp4_w2(
    __global const ushort* Act,
    __global const int*    ids,
    __global const uchar*  W2,
    __global const uchar*  S2,
    const float            s_global_scaled,
    __global ushort*       Out,
    const int              H,
    const int              inter_size
) {
    int wg_j  = get_group_id(0);
    int route = get_group_id(1);
    int lid   = get_local_id(0);
    int sg    = lid >> 4;
    int lane  = lid & 15;
    int j     = wg_j * 4 + sg;
    if (j >= H) return;

    int expert  = ids[route];
    long row    = (long)expert * (long)H + (long)j;
    long half_k = (long)(inter_size >> 1);
    long n_grp  = (long)(inter_size >> 4);

    __global const uint2* w_ptr = (__global const uint2*)(W2 + row * half_k);
    __global const uchar* s_ptr = S2 + row * n_grp;
    __global const uint4* a_ptr = (__global const uint4*)(Act + (long)route * (long)inter_size);

    float acc = 0.0f;
    for (int g0 = 0; g0 < (int)n_grp; g0 += 16) {
        int g = g0 + lane;
        if (g < (int)n_grp) {
            uint2 pw = w_ptr[g];
            uint sc  = (uint)s_ptr[g];
            float8 xa = frk_unpack_bf16_8(a_ptr[g * 2]);
            float8 xb = frk_unpack_bf16_8(a_ptr[g * 2 + 1]);
            acc = fma(frk_e2m1_dot16(pw, xa, xb), frk_e4m3_scale(sc), acc);
        }
    }

    float val = sub_group_reduce_add(acc) * s_global_scaled;
    if (lane == 0) {
        Out[(long)route * (long)H + (long)j] = frk_f32_to_bf16(val);
    }
}

// ============================================================================
// 3. FP8-Row MoE W13 (Layer 0 protected experts) + SiLU*up
// W13: [E, 2*I, K] E4M3 uchar, S13: [E, 2*I] float
// Grid: ((I + 3) / 4, M * top_k, 1), local = (64, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void q4_frk1_fp8_w13_swiglu(
    __global const ushort* X,
    __global const int*    ids,
    __global const uchar*  W13,
    __global const float*  S13,
    __global ushort*       Act,
    const int              inter_size,
    const int              K,
    const int              top_k
) {
    int wg_j  = get_group_id(0);
    int route = get_group_id(1);
    int lid   = get_local_id(0);
    int sg    = lid >> 4;
    int lane  = lid & 15;
    int j     = wg_j * 4 + sg;
    if (j >= inter_size) return;

    int expert = ids[route];
    int tok    = route / top_k;
    int n_rows = inter_size * 2;
    long g_row = (long)expert * (long)n_rows + (long)j;
    long u_row = g_row + (long)inter_size;
    int n_blk8 = K >> 3;

    __global const uint2* wg_ptr = (__global const uint2*)(W13 + g_row * (long)K);
    __global const uint2* wu_ptr = (__global const uint2*)(W13 + u_row * (long)K);
    __global const uint4* x_ptr  = (__global const uint4*)(X + (long)tok * (long)K);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int b0 = 0; b0 < n_blk8; b0 += 16) {
        int b = b0 + lane;
        if (b < n_blk8) {
            uint2 pg = wg_ptr[b], pu = wu_ptr[b];
            float8 xv = frk_unpack_bf16_8(x_ptr[b]);
            float8 wg = convert_float8(xe2_e4m3_u32x2_to_h8(pg.x, pg.y));
            float8 wu = convert_float8(xe2_e4m3_u32x2_to_h8(pu.x, pu.y));
            acc_g += frk_dot8(wg, xv);
            acc_u += frk_dot8(wu, xv);
        }
    }

    float gv = sub_group_reduce_add(acc_g) * (S13[g_row] * 256.0f);
    float uv = sub_group_reduce_add(acc_u) * (S13[u_row] * 256.0f);
    if (lane == 0) {
        Act[(long)route * (long)inter_size + (long)j] = frk_f32_to_bf16(frk_silu(gv) * uv);
    }
}

// ============================================================================
// 4. FP8-Row MoE W2 (Layer 0 protected down_proj) -> [M * top_k, H] BF16
// Grid: ((H + 3) / 4, M * top_k, 1), local = (64, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void q4_frk1_fp8_w2(
    __global const ushort* Act,
    __global const int*    ids,
    __global const uchar*  W2,
    __global const float*  S2,
    __global ushort*       Out,
    const int              H,
    const int              inter_size
) {
    int wg_j  = get_group_id(0);
    int route = get_group_id(1);
    int lid   = get_local_id(0);
    int sg    = lid >> 4;
    int lane  = lid & 15;
    int j     = wg_j * 4 + sg;
    if (j >= H) return;

    int expert = ids[route];
    long row   = (long)expert * (long)H + (long)j;
    int n_blk8 = inter_size >> 3;

    __global const uint2* w_ptr = (__global const uint2*)(W2 + row * (long)inter_size);
    __global const uint4* a_ptr = (__global const uint4*)(Act + (long)route * (long)inter_size);

    float acc = 0.0f;
    for (int b0 = 0; b0 < n_blk8; b0 += 16) {
        int b = b0 + lane;
        if (b < n_blk8) {
            uint2 pw = w_ptr[b];
            float8 av = frk_unpack_bf16_8(a_ptr[b]);
            float8 wv = convert_float8(xe2_e4m3_u32x2_to_h8(pw.x, pw.y));
            acc += frk_dot8(wv, av);
        }
    }

    float val = sub_group_reduce_add(acc) * (S2[row] * 256.0f);
    if (lane == 0) {
        Out[(long)route * (long)H + (long)j] = frk_f32_to_bf16(val);
    }
}
