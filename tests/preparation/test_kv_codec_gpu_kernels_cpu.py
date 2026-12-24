# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU verification suite for ``ignition/preparation/kv_codec_gpu.cu``.

Validates:
1. All 21 exported driver-API kernel entry points and NVVM ELF-global guards.
2. Multi-architecture ``nvcc --cubin`` compilation (``sm_80``..``sm_121a``) with
   zero warnings, zero spills, zero ELF OBJECT globals, and SM120a 128-bit SASS.
3. Off-card C++17 ASan/UBSan bit-exact differential parity against the canonical
   GKV1/v2 predictor, 4-lane packer, byte shuffle, page split, IEEE 802.3 CRC32,
   and 32-way static rANS algorithms.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

try:
    import pytest as _pytest
except ImportError:
    _pytest = None


def _skip(reason: str) -> None:
    if _pytest is not None:
        _pytest.skip(reason)
    raise unittest.SkipTest(reason)


REPO_ROOT = Path(__file__).resolve().parents[2]
KV_CODEC_CU = REPO_ROOT / "ignition" / "preparation" / "kv_codec_gpu.cu"

EXPECTED_KERNELS = (
    "kv_predict_f32_128_enc",
    "kv_predict_f32_128_dec",
    "kv_pack_4lane_gpu",
    "kv_unpack_4lane_gpu",
    "kv_byte_shuffle_gpu",
    "kv_page_split_gpu",
    "kv_copy_batch_gpu",
    "kv_copy_batch_rel_gpu",
    "kv_copy_batch_rel_strided_gpu",
    "kv_transform_batch_gpu",
    "kv_crc32_batch_gpu",
    "kv_crc32_stage1_gpu",
    "kv_crc32_finish_gpu",
    "kv_rans32_encode_gpu",
    "kv_rans32_encode_batch_gpu",
    "kv_rans32_decode_gpu",
    "kv_rans32_decode_batch_gpu",
    "kv_build_packet_plan_gpu",
    "kv_compact_packet_gpu",
    "kv_build_packet_plan_batch_gpu",
    "kv_compact_packet_batch_gpu",
)

TARGET_ARCHS = (
    "sm_80",
    "sm_89",
    "sm_90a",
    "sm_100a",
    "sm_103a",
    "sm_120a",
    "sm_121a",
)

_ORACLE_CPP = r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using U = uint32_t;
using B = uint8_t;

static constexpr int MAT_ELEMS = 16384;
static constexpr int PIVOTS = 64;
static constexpr int MAX_LANE_U32S = 3968;
static constexpr int LANE_STRIDE = MAX_LANE_U32S + 2;
static constexpr U RAW_FLAG = 1u << 31;
static constexpr int RANS_LANES = 32;
static constexpr int RANS_PROB_BITS = 12;
static constexpr int RANS_PROB_SCALE = 1 << RANS_PROB_BITS;
static constexpr U RANS_L = 1u << 16;
static constexpr int RANS_HDR_RESERVE = 640;
static constexpr int RANS_LANE_CAP_U16 = 1152;
static constexpr int RANS_LANE_CAP_BYTES = RANS_LANE_CAP_U16 * 2;
static constexpr int RANS_SLOT_STRIDE = RANS_HDR_RESERVE + RANS_LANES * RANS_LANE_CAP_BYTES;
static constexpr U GKV1_MAGIC = 0x31564B47u;
static constexpr U GKV1_VERSION = 2u;
static constexpr int HEADER_BYTES = 24;

static inline U float_as_uint(float f) { U u; std::memcpy(&u, &f, 4); return u; }
static inline float uint_as_float(U u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline unsigned clz32(U x) { return x ? (unsigned)__builtin_clz(x) : 32u; }
static inline U umulhi(U a, U b) { return (U)(((uint64_t)a * (uint64_t)b) >> 32); }
static inline U funnelshift_rc(U lo, U hi, U shift) {
    U s = std::min(shift, 32u);
    if (s == 0u) return lo;
    if (s == 32u) return hi;
    return (lo >> s) | (hi << (32u - s));
}
static inline U byte_perm(U x, U y, U sel) {
    B bytes[8];
    for (int i = 0; i < 4; ++i) bytes[i] = (B)((x >> (i * 8)) & 0xFFu);
    for (int i = 0; i < 4; ++i) bytes[4 + i] = (B)((y >> (i * 8)) & 0xFFu);
    U out = 0u;
    for (int i = 0; i < 4; ++i) {
        U idx = (sel >> (i * 4)) & 7u;
        out |= (U)bytes[idx] << (i * 8);
    }
    return out;
}

static inline int swiz(int i, int j) { return i * 128 + (j ^ (i & 31)); }
static inline U bounded_u(U w) { U e = (w >> 23) & 255u; return (e >= 77u && e <= 177u) ? w : 0u; }
static inline U order_u(U w) { return w ^ ((0u - (w >> 31)) | 0x80000000u); }
static inline U residual_u(U w, U p) { U d = order_u(w) - order_u(p); return (d << 1) ^ (0u - (d >> 31)); }
static inline U restore_u(U z, U p) { U b = order_u(p) + ((z >> 1) ^ (0u - (z & 1u))); return b ^ (((b >> 31) - 1u) | 0x80000000u); }
static inline uint16_t load_u16_le(const B *p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }
static inline void store_u16_le(B *p, uint16_t v) { p[0] = (B)(v & 0xFFu); p[1] = (B)(v >> 8); }
static inline U load_u32_le(const B *p) { return (U)p[0] | ((U)p[1] << 8) | ((U)p[2] << 16) | ((U)p[3] << 24); }
static inline void store_u32_le(B *p, U v) { p[0]=(B)(v&0xFFu); p[1]=(B)((v>>8)&0xFFu); p[2]=(B)((v>>16)&0xFFu); p[3]=(B)((v>>24)&0xFFu); }

struct FastDivU32 { U d, m, sh; };
static inline void prep_div_u32(U d, U &m_out, U &sh_out) {
    if (d <= 1u) { m_out = 0u; sh_out = 0u; return; }
    U l = 32u - clz32(d - 1u);
    uint64_t num = ((1ull << l) - (uint64_t)d) << 32;
    m_out = (U)(num / (uint64_t)d) + 1u;
    sh_out = l;
}
static inline U div_u32_fast(U x, U m, U sh) {
    if (sh == 0u) return x;
    U t = umulhi(x, m);
    return (t + ((x - t) >> 1)) >> (sh - 1u);
}
static inline FastDivU32 make_fast_div_u32(U d) {
    FastDivU32 fd{d, 0u, 0u};
    if (d <= 1u) { fd.m = 0u; fd.sh = 0u; }
    else if (d > 0x80000000u) { fd.m = 0u; fd.sh = 32u; }
    else prep_div_u32(d, fd.m, fd.sh);
    return fd;
}
static inline U fast_div_u32(U x, const FastDivU32 &fd) {
    if (fd.sh == 0u) return x;
    if (fd.sh == 32u) return (x >= fd.d) ? 1u : 0u;
    U t = umulhi(x, fd.m);
    return (t + ((x - t) >> 1)) >> (fd.sh - 1u);
}

static void test_fast_div() {
    std::mt19937 rng(42);
    for (U d = 1u; d <= 4096u; ++d) {
        FastDivU32 fd = make_fast_div_u32(d);
        U xs[] = {0u, 1u, d - 1u, d, d + 1u, 2u * d - 1u, 2u * d, 0x7FFFFFFFu, 0xFFFFFFFFu};
        for (U x : xs) {
            assert(fast_div_u32(x, fd) == x / d);
            if (d <= 4095u) {
                U m, sh;
                prep_div_u32(d, m, sh);
                assert(div_u32_fast(x, m, sh) == x / d);
            }
        }
    }
    U edge_ds[] = {1u, 2u, 3u, 4u, 7u, 15u, 16u, 20u, 32u, 255u, 256u, 4095u, 4096u, 65535u, 65536u,
                   0x7FFFFFFFu, 0x80000000u, 0x80000001u, 0xFFFFFFFEu, 0xFFFFFFFFu};
    for (U d : edge_ds) {
        FastDivU32 fd = make_fast_div_u32(d);
        for (int t = 0; t < 1000; ++t) {
            U x = (t == 0) ? 0u : (t == 1) ? 0xFFFFFFFFu : (t == 2) ? d : (t == 3) ? d - 1u : rng();
            assert(fast_div_u32(x, fd) == x / d);
        }
    }
    for (int t = 0; t < 20000; ++t) {
        U d = rng();
        if (d == 0u) d = 1u;
        FastDivU32 fd = make_fast_div_u32(d);
        U x = rng();
        assert(fast_div_u32(x, fd) == x / d);
    }
}

static void copy_span_sim(B *dst, const B *src, size_t len, U bdim) {
    if (len == 0) return;
    if ((((uintptr_t)dst | (uintptr_t)src) & 15u) == 0u) {
        size_t n16 = len >> 4;
        for (U tid = 0; tid < bdim; ++tid) {
            for (size_t i = tid; i < n16; i += bdim) std::memcpy(dst + i * 16, src + i * 16, 16);
            for (size_t i = (n16 << 4) + tid; i < len; i += bdim) dst[i] = src[i];
        }
        return;
    }
    if ((((uintptr_t)dst | (uintptr_t)src) & 3u) == 0u) {
        size_t nw = len >> 2;
        for (U tid = 0; tid < bdim; ++tid) {
            for (size_t i = tid; i < nw; i += bdim) std::memcpy(dst + i * 4, src + i * 4, 4);
            for (size_t i = (nw << 2) + tid; i < len; i += bdim) dst[i] = src[i];
        }
        return;
    }
    if (len < 16u) {
        for (U tid = 0; tid < bdim; ++tid)
            for (size_t i = tid; i < len; i += bdim) dst[i] = src[i];
        return;
    }
    U lead = (4u - (U)((uintptr_t)dst & 3u)) & 3u;
    U src_off = (U)((uintptr_t)(src + lead) & 3u);
    if (src_off == 0u) {
        for (U tid = 0; tid < bdim; ++tid)
            for (U i = tid; i < lead; i += bdim) dst[i] = src[i];
        B *da = dst + lead;
        const B *sa = src + lead;
        size_t rem = len - lead, nw = rem >> 2;
        for (U tid = 0; tid < bdim; ++tid) {
            for (size_t i = tid; i < nw; i += bdim) std::memcpy(da + i * 4, sa + i * 4, 4);
            for (size_t i = (nw << 2) + tid; i < rem; i += bdim) da[i] = sa[i];
        }
        return;
    }
    if (lead < src_off) lead += 4u;
    for (U tid = 0; tid < bdim; ++tid)
        for (U i = tid; i < lead; i += bdim) dst[i] = src[i];
    size_t min_need = (size_t)lead + 8u - (size_t)src_off;
    size_t nw = (len >= min_need) ? ((len - (size_t)lead + (size_t)src_off - 4u) >> 2) : 0u;
    U *dw = reinterpret_cast<U *>(dst + lead);
    const U *sw = reinterpret_cast<const U *>(src + lead - src_off);
    U shift_bits = src_off << 3;
    for (U tid = 0; tid < bdim; ++tid) {
        for (size_t i = tid; i < nw; i += bdim) {
            U lo, hi;
            std::memcpy(&lo, sw + i, 4);
            std::memcpy(&hi, sw + i + 1, 4);
            U val = funnelshift_rc(lo, hi, shift_bits);
            std::memcpy(dw + i, &val, 4);
        }
        size_t tail = (size_t)lead + (nw << 2);
        for (size_t i = tail + tid; i < len; i += bdim) dst[i] = src[i];
    }
}

static void fill_byte_sim(B *dst, B sym, size_t len, U bdim) {
    if (len < 32u) {
        for (U tid = 0; tid < bdim; ++tid)
            for (size_t i = tid; i < len; i += bdim) dst[i] = sym;
        return;
    }
    U lead = (16u - (U)((uintptr_t)dst & 15u)) & 15u;
    for (U tid = 0; tid < bdim; ++tid)
        for (U i = tid; i < lead; i += bdim) dst[i] = sym;
    B *aligned = dst + lead;
    size_t rem = len - lead, n16 = rem >> 4;
    B pat[16];
    std::memset(pat, sym, 16);
    for (U tid = 0; tid < bdim; ++tid) {
        for (size_t i = tid; i < n16; i += bdim) std::memcpy(aligned + i * 16, pat, 16);
        for (size_t i = (n16 << 4) + tid; i < rem; i += bdim) aligned[i] = sym;
    }
}

static void test_copy_and_fill() {
    std::mt19937 rng(123);
    const size_t lens[] = {0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 18, 19, 20, 23, 24, 31, 32, 33, 63, 64, 65, 129, 257, 1025};
    const U bdims[] = {1, 32, 128, 256};
    for (size_t len : lens) {
        for (U sa = 0; sa < 16; sa += (len > 100 ? 3 : 1)) {
            for (U da = 0; da < 16; da += (len > 100 ? 3 : 1)) {
                B *src_raw = new B[len + sa + 1];
                B *dst_raw = new B[len + da + 1];
                B *src = src_raw + sa;
                B *dst = dst_raw + da;
                for (size_t i = 0; i < len; ++i) {
                    B v = (B)(rng() & 0xFFu);
                    src[i] = v;
                    dst[i] = (B)(~v);
                }
                U bdim = bdims[(sa + da + len) % 4];
                copy_span_sim(dst, src, len, bdim);
                for (size_t i = 0; i < len; ++i) assert(dst[i] == src[i]);
                B sym = (B)(rng() & 0xFFu);
                fill_byte_sim(dst, sym, len, bdim);
                for (size_t i = 0; i < len; ++i) assert(dst[i] == sym);
                delete[] src_raw;
                delete[] dst_raw;
            }
        }
    }
}

template <bool Decode>
static void predict_ref(U *raw, U *z) {
    std::vector<float> p(MAT_ELEMS, 0.0f);
    std::array<float, 128> v_sh{}, u_sh{};
    std::array<uint8_t, 128> done_sh{};
    for (int k = 0; k < PIVOTS; ++k) {
        int32_t bm = -1, bi = 0;
        for (int j = 0; j < 128; ++j) {
            int32_t my_mag = -1;
            if (!done_sh[j]) {
                U pred = bounded_u(float_as_uint(p[swiz(k, j)]));
                U w;
                if constexpr (Decode) { w = restore_u(z[k * 128 + j], pred); raw[j * 128 + k] = w; }
                else { w = raw[j * 128 + k]; z[k * 128 + j] = residual_u(w, pred); }
                U obs = bounded_u(w);
                float diff = uint_as_float(obs) - uint_as_float(pred);
                U dv = bounded_u(float_as_uint(diff));
                v_sh[j] = uint_as_float(dv);
                my_mag = (int32_t)(dv & 0x7fffffffu);
            } else {
                v_sh[j] = 0.0f;
            }
            if (my_mag > bm || (my_mag == bm && j < bi)) { bm = my_mag; bi = j; }
        }
        int c = bi;
        float pv = v_sh[c];
        U pb = float_as_uint(pv);
        done_sh[c] = 1;
        for (int j = k + 1; j < 128; ++j) {
            U pred = bounded_u(float_as_uint(p[swiz(j, c)]));
            U w;
            if constexpr (Decode) { w = restore_u(z[j * 128 + c], pred); raw[c * 128 + j] = w; }
            else { w = raw[c * 128 + j]; z[j * 128 + c] = residual_u(w, pred); }
            U obs = bounded_u(w);
            float diff = uint_as_float(obs) - uint_as_float(pred);
            U delta = bounded_u(float_as_uint(diff));
            u_sh[j] = pb ? uint_as_float(bounded_u(float_as_uint(uint_as_float(delta) / pv))) : 0.0f;
        }
        for (int j = 0; j < 128; ++j) {
            if (!done_sh[j]) {
                float vj = v_sh[j];
                for (int i = k + 1; i < 128; ++i) {
                    int idx = swiz(i, j);
                    p[idx] = std::fmaf(u_sh[i], vj, p[idx]);
                }
            }
        }
    }
    for (int j = 0; j < 128; ++j) {
        if (!done_sh[j]) {
            for (int i = PIVOTS; i < 128; ++i) {
                U pred = bounded_u(float_as_uint(p[swiz(i, j)]));
                if constexpr (Decode) raw[j * 128 + i] = restore_u(z[i * 128 + j], pred);
                else z[i * 128 + j] = residual_u(raw[j * 128 + i], pred);
            }
        }
    }
}

template <bool Decode>
static void predict_opt(U *raw, U *z) {
    std::vector<U> p_u(MAT_ELEMS, 0u);
    std::array<float, 128> v_sh{}, u_sh{};
    std::array<uint8_t, 128> done_k_sh;
    done_k_sh.fill(255u);
    std::array<bool, 256> is_done{};
    std::array<int32_t, 4> warp_mag{}, warp_idx{};
    std::array<U, 4> warp_val_bits{};

    for (int k = 0; k < PIVOTS; ++k) {
        if constexpr (!Decode) {
            if (k >= 8 && (k & 7) == 0) {
                for (int tid = 0; tid < 256; ++tid) {
                    int col = tid >> 1, r4 = (tid & 1) << 2;
                    for (int t = 0; t < 4; ++t) p_u[swiz(r4 + t, col)] = raw[col * 128 + k + r4 + t];
                }
            }
        }
        for (int w = 0; w < 4; ++w) { warp_mag[w] = -2; warp_idx[w] = 128; warp_val_bits[w] = 0u; }
        for (int j = 0; j < 128; ++j) {
            int32_t my_mag = -1;
            U my_dv = 0u;
            if (!is_done[j]) {
                U pred = bounded_u(p_u[swiz(k, j)]);
                U w;
                if constexpr (Decode) {
                    w = restore_u(z[k * 128 + j], pred);
                    if (k < 8) raw[j * 128 + k] = w;
                    else p_u[swiz(k & 7, j)] = w;
                } else {
                    w = (k < 8) ? raw[j * 128 + k] : p_u[swiz(k & 7, j)];
                    z[k * 128 + j] = residual_u(w, pred);
                }
                U obs = bounded_u(w);
                float diff = uint_as_float(obs) - uint_as_float(pred);
                U dv = bounded_u(float_as_uint(diff));
                v_sh[j] = uint_as_float(dv);
                my_dv = dv;
                my_mag = (int32_t)(dv & 0x7fffffffu);
            } else {
                v_sh[j] = 0.0f;
            }
            int wid = j >> 5;
            if (my_mag > warp_mag[wid] || (my_mag == warp_mag[wid] && j < warp_idx[wid])) {
                warp_mag[wid] = my_mag; warp_idx[wid] = j; warp_val_bits[wid] = my_dv;
            }
        }
        int32_t bm = warp_mag[0], bi = warp_idx[0];
        U pb = warp_val_bits[0];
        for (int wi = 1; wi < 4; ++wi) {
            if (warp_mag[wi] > bm || (warp_mag[wi] == bm && warp_idx[wi] < bi)) {
                bm = warp_mag[wi]; bi = warp_idx[wi]; pb = warp_val_bits[wi];
            }
        }
        int c = bi;
        float pv = uint_as_float(pb);
        is_done[c] = true;
        is_done[c + 128] = true;
        if constexpr (Decode) done_k_sh[c] = (uint8_t)k;

        for (int j = k + 1; j < 128; ++j) {
            U pred = bounded_u(p_u[swiz(j, c)]);
            U w;
            if constexpr (Decode) { w = restore_u(z[j * 128 + c], pred); raw[c * 128 + j] = w; }
            else { w = raw[c * 128 + j]; z[j * 128 + c] = residual_u(w, pred); }
            if (pb != 0u) {
                U obs = bounded_u(w);
                float diff = uint_as_float(obs) - uint_as_float(pred);
                U delta = bounded_u(float_as_uint(diff));
                u_sh[j] = uint_as_float(bounded_u(float_as_uint(uint_as_float(delta) / pv)));
            }
        }
        if (pb != 0u) {
            for (int tid = 0; tid < 256; ++tid) {
                int j = tid & 127, half = tid >> 7;
                if (!is_done[tid]) {
                    float vj = v_sh[j];
                    for (int i = k + 1 + half; i < 128; i += 2) {
                        int idx = swiz(i, j);
                        p_u[idx] = float_as_uint(std::fmaf(u_sh[i], vj, uint_as_float(p_u[idx])));
                    }
                }
            }
        }
        if constexpr (Decode) {
            if (k >= 8 && (k & 7) == 7) {
                int k0 = k - 7;
                for (int tid = 0; tid < 256; ++tid) {
                    int col = tid >> 1, r4 = (tid & 1) << 2;
                    int dk = (int)done_k_sh[col], row_start = k0 + r4;
                    if (dk >= row_start + 3) {
                        for (int t = 0; t < 4; ++t) raw[col * 128 + row_start + t] = p_u[swiz(r4 + t, col)];
                    } else if (dk >= row_start) {
                        for (int t = 0; t <= dk - row_start; ++t) raw[col * 128 + row_start + t] = p_u[swiz(r4 + t, col)];
                    }
                }
            }
        }
    }

    if constexpr (!Decode) {
        for (int tid = 0; tid < 256; ++tid) {
            int col0 = tid >> 4, r4 = (tid & 15) << 2;
            for (int col = col0; col < 128; col += 16)
                for (int t = 0; t < 4; ++t) p_u[swiz(r4 + t, col)] = raw[col * 128 + PIVOTS + r4 + t];
        }
        for (int tid = 0; tid < 256; ++tid) {
            int j = tid & 127, half = tid >> 7;
            if (!is_done[tid]) {
                for (int i = PIVOTS + half; i < 128; i += 2) {
                    U pred = bounded_u(p_u[swiz(i, j)]);
                    z[i * 128 + j] = residual_u(p_u[swiz(i - PIVOTS, j)], pred);
                }
            }
        }
    } else {
        for (int tid = 0; tid < 256; ++tid) {
            int j = tid & 127, half = tid >> 7;
            if (!is_done[tid]) {
                for (int i = PIVOTS + half; i < 128; i += 2) {
                    U pred = bounded_u(p_u[swiz(i, j)]);
                    p_u[swiz(i - PIVOTS, j)] = restore_u(z[i * 128 + j], pred);
                }
            }
        }
        for (int tid = 0; tid < 256; ++tid) {
            int col0 = tid >> 4, r4 = (tid & 15) << 2;
            for (int col = col0; col < 128; col += 16)
                if (done_k_sh[col] == 255u)
                    for (int t = 0; t < 4; ++t) raw[col * 128 + PIVOTS + r4 + t] = p_u[swiz(r4 + t, col)];
        }
    }
}

static void test_predict() {
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int mode = 0; mode < 8; ++mode) {
        std::vector<U> raw(MAT_ELEMS, 0u);
        if (mode == 0) {
            for (int i = 0; i < MAT_ELEMS; ++i) raw[i] = float_as_uint(nd(rng));
        } else if (mode == 2) {
            std::vector<float> A(128 * 5), Bm(5 * 128);
            for (float &x : A) x = nd(rng);
            for (float &x : Bm) x = nd(rng);
            for (int r = 0; r < 128; ++r)
                for (int c = 0; c < 128; ++c) {
                    float s = 0.0f;
                    for (int k = 0; k < 5; ++k) s += A[r * 5 + k] * Bm[k * 128 + c];
                    raw[c * 128 + r] = float_as_uint(s);
                }
        } else if (mode == 3) {
            const U special[] = {0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u,
                                 (76u << 23), (77u << 23), (177u << 23) | 0x7fffffu, (178u << 23),
                                 0x7f800000u, 0xff800000u, 0x7fc01234u, 0xffc0abcdu, float_as_uint(1.0f), float_as_uint(-1.0f)};
            for (int i = 0; i < MAT_ELEMS; ++i) raw[i] = special[rng() % (sizeof(special) / 4)];
        } else if (mode == 4) {
            for (int i = 0; i < MAT_ELEMS; ++i) raw[i] = float_as_uint((i & 1) ? -2.5f : 2.5f);
        } else if (mode == 5) {
            for (int c = 10; c < 40; ++c)
                for (int r = 8; r < 64; ++r)
                    raw[c * 128 + r] = float_as_uint(nd(rng));
        } else if (mode == 6) {
            std::vector<float> A(128 * 64), Bm(64 * 128);
            for (float &x : A) x = nd(rng) * 0.25f;
            for (float &x : Bm) x = nd(rng) * 0.25f;
            for (int r = 0; r < 128; ++r)
                for (int c = 0; c < 128; ++c) {
                    float s = 0.0f;
                    for (int k = 0; k < 64; ++k) s += A[r * 64 + k] * Bm[k * 128 + c];
                    raw[c * 128 + r] = float_as_uint(s);
                }
        } else if (mode == 7) {
            for (int i = 0; i < MAT_ELEMS; ++i) raw[i] = float_as_uint((float)((int)(rng() % 7) - 3));
        }
        std::vector<U> z_ref(MAT_ELEMS, 0xDEADu), z_opt(MAT_ELEMS, 0xBEEFu);
        predict_ref<false>(raw.data(), z_ref.data());
        predict_opt<false>(raw.data(), z_opt.data());
        assert(z_ref == z_opt);
        std::vector<U> dec_ref(MAT_ELEMS, 0xCAFEu), dec_opt(MAT_ELEMS, 0xFACEu);
        predict_ref<true>(dec_ref.data(), z_ref.data());
        predict_opt<true>(dec_opt.data(), z_opt.data());
        assert(dec_ref == raw);
        assert(dec_opt == raw);
    }
}

static void pack_4lane_ref(const U *z, B *w_out, U *low_pad, uint16_t *lane_u32s) {
    for (int l = 0; l < 4; ++l) {
        U *dst = low_pad + l * LANE_STRIDE, *p = dst;
        uint64_t acc = 0; unsigned bits = 0;
        for (int i = l; i < MAT_ELEMS; i += 4) {
            U v = z[i];
            unsigned w = v ? (32u - clz32(v)) : 0u;
            w_out[i] = (B)w;
            unsigned low = w - (w != 0u);
            acc |= (uint64_t)(v & ((1u << low) - 1u)) << bits;
            bits += low;
            if (bits >= 32u) { *p++ = (U)acc; acc >>= 32; bits -= 32u; }
        }
        if (bits) *p++ = (U)acc;
        lane_u32s[l] = (uint16_t)(p - dst);
    }
}

static void pack_4lane_opt(const U *z, B *w_out, U *low_pad, uint16_t *lane_u32s) {
    uint64_t acc[4] = {}; unsigned bits[4] = {};
    U *p[4]; for (int l = 0; l < 4; ++l) p[l] = low_pad + l * LANE_STRIDE;
    U *w_out_u32 = reinterpret_cast<U *>(w_out);
    for (int i = 0; i < MAT_ELEMS; i += 16) {
        U packed_my[4];
        for (int l = 0; l < 4; ++l) {
            U ws[4];
            for (int t = 0; t < 4; ++t) {
                U v = z[i + t * 4 + l];
                unsigned w = v ? (32u - clz32(v)) : 0u;
                unsigned low = w - (w != 0u);
                acc[l] |= (uint64_t)(v & ((1u << low) - 1u)) << bits[l];
                bits[l] += low;
                if (bits[l] >= 32u) { *p[l]++ = (U)acc[l]; acc[l] >>= 32; bits[l] -= 32u; }
                ws[t] = w;
            }
            packed_my[l] = ws[0] | (ws[1] << 8) | (ws[2] << 16) | (ws[3] << 24);
        }
        U a[4];
        for (int l = 0; l < 4; ++l) {
            U p1 = packed_my[l ^ 1];
            a[l] = (l & 1) ? byte_perm(p1, packed_my[l], 0x7362u)
                           : byte_perm(packed_my[l], p1, 0x5140u);
        }
        for (int l = 0; l < 4; ++l) {
            U q = a[l ^ 2];
            U row_val = (l & 2) ? byte_perm(q, a[l], 0x7632u)
                                : byte_perm(a[l], q, 0x5410u);
            int row_off = ((l & 1) << 1) | (l >> 1);
            w_out_u32[(i >> 2) + row_off] = row_val;
        }
    }
    for (int l = 0; l < 4; ++l) {
        if (bits[l]) *p[l]++ = (U)acc[l];
        lane_u32s[l] = (uint16_t)(p[l] - (low_pad + l * LANE_STRIDE));
    }
}

static U unpack_4lane_ref(U *z, const B *w_in, const B *low_compact, const U *lane_offs, const uint16_t *lane_u32s) {
    U err = 0u;
    for (int l = 0; l < 4; ++l) {
        size_t nwords = lane_u32s[l];
        if (nwords > (size_t)MAX_LANE_U32S) { err |= 1u; continue; }
        const B *src_b = low_compact + lane_offs[l];
        size_t total_bits = nwords * 32u, bit = 0;
        bool bad = false;
        for (int i = l; i < MAT_ELEMS; i += 4) {
            unsigned w = w_in[i];
            if (w > 32u) { err |= 1u; bad = true; break; }
            if (w == 0u) { z[i] = 0u; continue; }
            unsigned low = w - 1u;
            if (bit + low > total_bits) { err |= 1u; bad = true; break; }
            size_t wi = bit >> 5;
            uint64_t q = (wi < nwords) ? (uint64_t)load_u32_le(src_b + wi * 4u) : 0ull;
            if (wi + 1 < nwords) q |= ((uint64_t)load_u32_le(src_b + (wi + 1) * 4u)) << 32;
            U hi = 1u << low;
            z[i] = hi | ((U)(q >> (bit & 31u)) & (hi - 1u));
            bit += low;
        }
        if (bad) continue;
        if (((bit + 31u) >> 5) != nwords) { err |= 1u; continue; }
        unsigned rem = (unsigned)(bit & 31u);
        if (rem != 0u && nwords > 0u && (load_u32_le(src_b + (nwords - 1) * 4u) >> rem) != 0u) err |= 1u;
    }
    return err;
}

static U unpack_4lane_opt(U *z, const B *w_in, const B *low_compact, const U *lane_offs, const uint16_t *lane_u32s) {
    U err = 0u;
    struct LaneState {
        const B *src_b; U align; const U *src_u; const U *src_unaligned_u;
        U shift_bits, prev_u; size_t nwords, next_wi; uint64_t buf; unsigned avail; bool bad;
        U read_next() {
            size_t wi = next_wi++;
            if (align == 0u) { U v; std::memcpy(&v, src_u + wi, 4); return v; }
            if (wi == 0u) {
                if (nwords >= 2u) std::memcpy(&prev_u, src_unaligned_u, 4);
                return load_u32_le(src_b);
            }
            if (wi + 1u < nwords) {
                U cur_u; std::memcpy(&cur_u, src_unaligned_u + wi, 4);
                U out = funnelshift_rc(prev_u, cur_u, shift_bits);
                prev_u = cur_u;
                return out;
            }
            return load_u32_le(src_b + wi * 4u);
        }
        void decode_elem(U *z_out, int idx, unsigned w) {
            if (bad) return;
            if (w > 32u) { bad = true; return; }
            if (w == 0u) { z_out[idx] = 0u; return; }
            unsigned low = w - 1u;
            if (avail < low) {
                if (next_wi >= nwords) { bad = true; return; }
                buf |= (uint64_t)read_next() << avail;
                avail += 32u;
            }
            U hi = 1u << low;
            z_out[idx] = hi | ((U)buf & (hi - 1u));
            buf >>= low;
            avail -= low;
        }
    } st[4];
    for (int l = 0; l < 4; ++l) {
        st[l].nwords = lane_u32s[l];
        st[l].src_b = low_compact + lane_offs[l];
        st[l].align = (U)((uintptr_t)st[l].src_b & 3u);
        st[l].src_u = (st[l].align == 0u) ? reinterpret_cast<const U *>(st[l].src_b) : nullptr;
        st[l].src_unaligned_u = (st[l].align != 0u) ? reinterpret_cast<const U *>(st[l].src_b + (4u - st[l].align)) : nullptr;
        st[l].shift_bits = st[l].align << 3;
        st[l].prev_u = 0u; st[l].next_wi = 0; st[l].buf = 0ull; st[l].avail = 0u;
        st[l].bad = (st[l].nwords > (size_t)MAX_LANE_U32S);
    }
    const U *w_in_u32 = reinterpret_cast<const U *>(w_in);
    for (int i = 0; i < MAT_ELEMS; i += 16) {
        U row_val[4], a[4];
        for (int l = 0; l < 4; ++l) row_val[l] = w_in_u32[(i >> 2) + (((l & 1) << 1) | (l >> 1))];
        for (int l = 0; l < 4; ++l) {
            U q = row_val[l ^ 2];
            a[l] = (l & 2) ? byte_perm(q, row_val[l], 0x7632u) : byte_perm(row_val[l], q, 0x5410u);
        }
        for (int l = 0; l < 4; ++l) {
            U p1 = a[l ^ 1];
            U packed_my = (l & 1) ? byte_perm(p1, a[l], 0x7531u) : byte_perm(a[l], p1, 0x6420u);
            st[l].decode_elem(z, i + l, packed_my & 0xFFu);
            st[l].decode_elem(z, i + 4 + l, (packed_my >> 8) & 0xFFu);
            st[l].decode_elem(z, i + 8 + l, (packed_my >> 16) & 0xFFu);
            st[l].decode_elem(z, i + 12 + l, packed_my >> 24);
        }
    }
    for (int l = 0; l < 4; ++l)
        if (st[l].bad || st[l].next_wi != st[l].nwords || st[l].buf != 0ull) err |= 1u;
    return err;
}

static void test_pack_unpack_4lane() {
    std::mt19937 rng(999);
    for (int tc = 0; tc < 10; ++tc) {
        std::vector<U> z(MAT_ELEMS, 0u);
        if (tc == 1) std::fill(z.begin(), z.end(), 1u);
        else if (tc == 2) std::fill(z.begin(), z.end(), 0xFFFFFFFFu);
        else if (tc == 3) { z[0] = 3u; z[4] = 0x80000001u; }
        else if (tc >= 4) {
            for (int i = 0; i < MAT_ELEMS; ++i) {
                unsigned bits = rng() % 33u;
                z[i] = (bits == 0) ? 0u : ((1u << (bits - 1u)) | (rng() & ((1u << (bits - 1u)) - 1u)));
            }
        }
        std::vector<B> w_ref(MAT_ELEMS), w_opt(MAT_ELEMS);
        std::vector<U> lp_ref(4 * LANE_STRIDE, 0u), lp_opt(4 * LANE_STRIDE, 0u);
        uint16_t lu_ref[4], lu_opt[4];
        pack_4lane_ref(z.data(), w_ref.data(), lp_ref.data(), lu_ref);
        pack_4lane_opt(z.data(), w_opt.data(), lp_opt.data(), lu_opt);
        assert(w_ref == w_opt);
        for (int l = 0; l < 4; ++l) {
            assert(lu_ref[l] == lu_opt[l]);
            for (int k = 0; k < lu_ref[l]; ++k) assert(lp_ref[l * LANE_STRIDE + k] == lp_opt[l * LANE_STRIDE + k]);
        }
        U offs[4]; size_t tot = 0;
        for (int l = 0; l < 4; ++l) { offs[l] = (U)tot; tot += (size_t)lu_opt[l] * 4u; }
        for (U align = 0; align < 4u; ++align) {
            B *raw_buf = new B[tot + align + 1];
            B *compact = raw_buf + align;
            for (int l = 0; l < 4; ++l)
                for (U k = 0; k < lu_opt[l]; ++k)
                    store_u32_le(compact + offs[l] + k * 4u, lp_opt[l * LANE_STRIDE + k]);
            std::vector<U> z_ref_out(MAT_ELEMS, 0xAAAAu), z_opt_out(MAT_ELEMS, 0xBBBBu);
            assert(unpack_4lane_ref(z_ref_out.data(), w_opt.data(), compact, offs, lu_opt) == 0u);
            assert(unpack_4lane_opt(z_opt_out.data(), w_opt.data(), compact, offs, lu_opt) == 0u);
            assert(z_opt_out == z && z_ref_out == z);
            if (tc == 5 && align == 1) {
                std::vector<B> bad_w = w_opt; bad_w[7] = 33;
                assert(unpack_4lane_ref(z_ref_out.data(), bad_w.data(), compact, offs, lu_opt) == 1u);
                assert(unpack_4lane_opt(z_opt_out.data(), bad_w.data(), compact, offs, lu_opt) == 1u);
                uint16_t bad_lu[4]; std::memcpy(bad_lu, lu_opt, sizeof(bad_lu)); bad_lu[2] = MAX_LANE_U32S + 1;
                assert(unpack_4lane_opt(z_opt_out.data(), w_opt.data(), compact, offs, bad_lu) == 1u);
                if (lu_opt[1] > 1) {
                    std::memcpy(bad_lu, lu_opt, sizeof(bad_lu)); bad_lu[1] -= 1;
                    assert(unpack_4lane_opt(z_opt_out.data(), w_opt.data(), compact, offs, bad_lu) == 1u);
                }
            }
            delete[] raw_buf;
        }
    }
}

static U crc32_byte_entry_cpu(U b) {
    U c = b;
    for (int i = 0; i < 8; ++i) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    return c;
}
static U gf2_matrix_times_cpu(const U *mat, U vec) {
    U sum = 0u;
    for (int i = 0; i < 32; ++i) sum ^= ((vec >> i) & 1u) ? mat[i] : 0u;
    return sum;
}
static U crc32_ref_cpu(const B *data, size_t len) {
    U c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) c = crc32_byte_entry_cpu((c ^ data[i]) & 0xFFu) ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}
static U crc32_combine_cpu(const U gf2_pow[][32], int levels, U crc1, U crc2, uint64_t len2) {
    int bit = 0;
    while (len2 && bit < levels) {
        if (len2 & 1ull) crc1 = gf2_matrix_times_cpu(gf2_pow[bit], crc1);
        len2 >>= 1; bit++;
    }
    return crc1 ^ crc2;
}

static void test_crc32() {
    U crc_tab[4][256];
    for (int t = 0; t < 256; ++t) crc_tab[0][t] = crc32_byte_entry_cpu((U)t);
    for (int t = 0; t < 256; ++t) {
        U t1 = crc_tab[0][crc_tab[0][t] & 0xFFu] ^ (crc_tab[0][t] >> 8);
        crc_tab[1][t] = t1;
        U t2 = crc_tab[0][t1 & 0xFFu] ^ (t1 >> 8);
        crc_tab[2][t] = t2;
        crc_tab[3][t] = crc_tab[0][t2 & 0xFFu] ^ (t2 >> 8);
    }
    U gf2_pow[64][32];
    for (int tid = 0; tid < 32; ++tid) gf2_pow[0][tid] = (tid < 8) ? crc32_byte_entry_cpu(1u << tid) : (1u << (tid - 8));
    for (int k = 1; k < 64; ++k)
        for (int tid = 0; tid < 32; ++tid)
            gf2_pow[k][tid] = gf2_matrix_times_cpu(gf2_pow[k - 1], gf2_pow[k - 1][tid]);

    for (int col = 0; col < 16; ++col) {
        int banks[32] = {};
        for (int tid = 0; tid < 32; ++tid) banks[((tid << 4) | (col ^ ((tid >> 1) & 15))) & 31]++;
        for (int b : banks) assert(b == 1);
    }
    for (int col = 0; col < 32; ++col) {
        int banks[32] = {};
        for (int tid = 0; tid < 32; ++tid) banks[((tid << 5) | (col ^ (tid & 31))) & 31]++;
        for (int b : banks) assert(b == 1);
    }

    std::mt19937 rng(555);
    const size_t lens[] = {0, 1, 3, 4, 15, 16, 63, 64, 128, 256, 16383, 16384, 16385, 32768, 49153, 65537};
    for (size_t len : lens) {
        std::vector<B> buf(len);
        for (B &b : buf) b = (B)(rng() & 0xFFu);
        U expected = crc32_ref_cpu(buf.data(), len);
        U blk_crc = 0u;
        size_t off = 0;
        std::array<U, 4096> tile_w{};
        while (off + 16384 <= len) {
            for (int i = 0; i < 4096; ++i)
                tile_w[((i >> 4) << 4) | ((i & 15) ^ (((i >> 4) >> 1) & 15))] = load_u32_le(buf.data() + off + i * 4);
            U sh_crc[8] = {};
            for (int wid = 0; wid < 8; ++wid) {
                U lc[32];
                for (int lane = 0; lane < 32; ++lane) {
                    int tid = wid * 32 + lane;
                    U c = 0xFFFFFFFFu;
                    for (int col = 0; col < 16; ++col) {
                        U x = c ^ tile_w[(tid << 4) | (col ^ ((tid >> 1) & 15))];
                        c = crc_tab[3][x & 0xFFu] ^ crc_tab[2][(x >> 8) & 0xFFu] ^ crc_tab[1][(x >> 16) & 0xFFu] ^ crc_tab[0][x >> 24];
                    }
                    lc[lane] = c ^ 0xFFFFFFFFu;
                }
                for (int lvl = 0; lvl < 5; ++lvl) {
                    int s = 1 << lvl; U nxt[32];
                    for (int lane = 0; lane < 32; ++lane) nxt[lane] = gf2_matrix_times_cpu(gf2_pow[6 + lvl], lc[lane]) ^ lc[std::min(31, lane + s)];
                    std::memcpy(lc, nxt, sizeof(lc));
                }
                sh_crc[wid] = lc[0];
            }
            for (int lvl = 0; lvl < 3; ++lvl) {
                int s = 1 << lvl; U nxt[8];
                for (int l = 0; l < 8; ++l) nxt[l] = gf2_matrix_times_cpu(gf2_pow[11 + lvl], sh_crc[l]) ^ sh_crc[std::min(7, l + s)];
                std::memcpy(sh_crc, nxt, sizeof(sh_crc));
            }
            blk_crc = gf2_matrix_times_cpu(gf2_pow[14], blk_crc) ^ sh_crc[0];
            off += 16384;
        }
        size_t rem = len - off;
        if (rem > 0) {
            U sh_crc[8] = {}; uint64_t sh_len[8] = {};
            for (int wid = 0; wid < 8; ++wid) {
                U lc[32]; uint64_t ll[32];
                for (int lane = 0; lane < 32; ++lane) {
                    int tid = wid * 32 + lane;
                    uint64_t ts = (rem * (uint64_t)tid) >> 8, te = (rem * (uint64_t)(tid + 1)) >> 8;
                    U c = 0xFFFFFFFFu;
                    for (uint64_t i = ts; i < te; ++i) c = crc_tab[0][(c ^ buf[off + i]) & 0xFFu] ^ (c >> 8);
                    lc[lane] = c ^ 0xFFFFFFFFu; ll[lane] = te - ts;
                }
                for (int s = 1; s < 32; s <<= 1)
                    for (int lane = 0; lane < 32; lane += 2 * s) {
                        lc[lane] = crc32_combine_cpu(gf2_pow, 15, lc[lane], lc[lane + s], ll[lane + s]);
                        ll[lane] += ll[lane + s];
                    }
                sh_crc[wid] = lc[0]; sh_len[wid] = ll[0];
            }
            for (int s = 1; s < 8; s <<= 1)
                for (int l = 0; l < 8; l += 2 * s) {
                    sh_crc[l] = crc32_combine_cpu(gf2_pow, 15, sh_crc[l], sh_crc[l + s], sh_len[l + s]);
                    sh_len[l] += sh_len[l + s];
                }
            blk_crc = crc32_combine_cpu(gf2_pow, 15, blk_crc, sh_crc[0], rem);
        }
        assert(blk_crc == expected);
    }
}

static void hamilton_ref(const U hist[256], size_t raw_sz, int active, int max_sym, U freq_out[256]) {
    U f[256] = {}, rem[256] = {}, init_sum = 0u;
    for (int s = 0; s < 256; ++s) {
        if (hist[s] > 0u) {
            uint64_t prod = (uint64_t)hist[s] * (uint64_t)(RANS_PROB_SCALE - active);
            f[s] = 1u + (U)(prod / (uint64_t)raw_sz);
            rem[s] = (U)(prod % (uint64_t)raw_sz);
        }
        init_sum += f[s];
    }
    U left = (U)RANS_PROB_SCALE - init_sum;
    if (left > 0u) {
        bool elig[256];
        for (int s = 0; s < 256; ++s) elig[s] = (hist[s] > 0u && f[s] < 4095u);
        U lo = 0u, hi = (U)raw_sz;
        while (lo < hi) {
            U mid = (lo + hi) >> 1, cnt = 0u;
            for (int s = 0; s < 256; ++s) if (elig[s] && rem[s] >= mid) cnt++;
            if (cnt > left) lo = mid + 1u; else hi = mid;
        }
        U ge_rank = 0u, ge_tot = 0u;
        for (int s = 0; s < 256; ++s) if (elig[s] && rem[s] >= lo) ge_tot++;
        for (int s = 0; s < 256; ++s) if (elig[s] && rem[s] >= lo) { if (ge_rank < left) f[s]++; ge_rank++; }
        left = (ge_tot >= left) ? 0u : (left - ge_tot);
        if (left > 0u && lo > 0u) {
            U tie = lo - 1u, eq_rank = 0u, eq_tot = 0u;
            for (int s = 0; s < 256; ++s) if (elig[s] && rem[s] == tie) eq_tot++;
            for (int s = 0; s < 256; ++s) if (elig[s] && rem[s] == tie) { if (eq_rank < left) f[s]++; eq_rank++; }
            left = (eq_tot >= left) ? 0u : (left - eq_tot);
        }
        if (left > 0u) f[max_sym] += left;
    }
    std::memcpy(freq_out, f, 256 * sizeof(U));
}

static void hamilton_opt_radix(const U hist[256], size_t raw_sz, int active, int max_sym, U freq_out[256]) {
    U f[256] = {}, rem[256] = {}, init_sum = 0u;
    for (int s = 0; s < 256; ++s) {
        if (hist[s] > 0u) {
            uint64_t prod = (uint64_t)hist[s] * (uint64_t)(RANS_PROB_SCALE - active);
            f[s] = 1u + (U)(prod / (uint64_t)raw_sz);
            rem[s] = (U)(prod % (uint64_t)raw_sz);
        }
        init_sum += f[s];
    }
    U left = (U)RANS_PROB_SCALE - init_sum;
    if (left > 0u) {
        bool elig[256];
        for (int s = 0; s < 256; ++s) elig[s] = (hist[s] > 0u && f[s] < 4095u);
        U rem_left = left;
        int top_shift = (raw_sz <= 65536u) ? 12 : ((31 - (int)clz32((U)(raw_sz - 1u))) & ~3);
        for (int shift = top_shift; shift >= 0; shift -= 4) {
            U buck[16] = {};
            for (int s = 0; s < 256; ++s) if (elig[s]) buck[(rem[s] >> shift) & 15u]++;
            U gt_cnt = 0u; int pivot_d = -1;
            for (int d = 15; d >= 0; --d) {
                if (pivot_d < 0) {
                    if (gt_cnt + buck[d] > rem_left) pivot_d = d;
                    else gt_cnt += buck[d];
                }
            }
            if (pivot_d < 0) {
                for (int s = 0; s < 256; ++s) if (elig[s]) { f[s]++; elig[s] = false; }
                rem_left -= gt_cnt;
                break;
            }
            for (int s = 0; s < 256; ++s) if (elig[s]) {
                int nib = (int)((rem[s] >> shift) & 15u);
                if (nib > pivot_d) { f[s]++; elig[s] = false; }
                else if (nib < pivot_d) elig[s] = false;
            }
            rem_left -= gt_cnt;
            if (rem_left == 0u) break;
        }
        if (rem_left > 0u) {
            U eq_tot = 0u, rank = 0u;
            for (int s = 0; s < 256; ++s) if (elig[s]) eq_tot++;
            for (int s = 0; s < 256; ++s) if (elig[s]) { if (rank < rem_left) f[s]++; rank++; }
            rem_left = (eq_tot >= rem_left) ? 0u : (rem_left - eq_tot);
            if (rem_left > 0u) f[max_sym] += rem_left;
        }
    }
    std::memcpy(freq_out, f, 256 * sizeof(U));
}

static U rans32_encode_sim(const B *src, size_t raw_sz, B *slot, bool use_opt) {
    if (raw_sz == 0) return RAW_FLAG;
    U hist[256] = {};
    for (size_t i = 0; i < raw_sz; ++i) hist[src[i]]++;
    int active = 0, only_sym = 0, max_sym = 0; U best_h = 0u;
    for (int s = 0; s < 256; ++s) {
        if (hist[s] > 0u) { active++; only_sym = s; }
        if (hist[s] > best_h) { best_h = hist[s]; max_sym = s; }
    }
    if (active == 1 && raw_sz > 2) { slot[0] = 1u; slot[1] = (B)only_sym; return 2u; }
    if (active <= 1 || raw_sz <= 256) { std::memcpy(slot, src, raw_sz); return RAW_FLAG | (U)raw_sz; }
    int mode = (active <= 150) ? 2 : 3;
    U freq[256], cdf[256], rcp_m[256] = {}, rcp_sh[256] = {};
    if (use_opt) hamilton_opt_radix(hist, raw_sz, active, max_sym, freq);
    else hamilton_ref(hist, raw_sz, active, max_sym, freq);
    U sum = 0u;
    for (int s = 0; s < 256; ++s) { cdf[s] = sum; sum += freq[s]; if (freq[s] > 0u) prep_div_u32(freq[s], rcp_m[s], rcp_sh[s]); }
    assert(sum == RANS_PROB_SCALE);
    B hdr[RANS_HDR_RESERVE] = {};
    int tbl_bytes = 0;
    if (mode == 2) {
        hdr[0] = 2u; hdr[1] = (B)(active - 1);
        U af[152]; int k = 0;
        for (int s = 0; s < 256; ++s) if (freq[s] > 0u) { hdr[2 + k] = (B)s; af[k++] = freq[s]; }
        int pairs = active >> 1;
        for (int i = 0; i < pairs; ++i) {
            U a = af[i * 2], b = af[i * 2 + 1]; int pos = 2 + active + i * 3;
            hdr[pos] = (B)(a & 0xFFu);
            hdr[pos + 1] = (B)(((a >> 8) & 0x0Fu) | ((b & 0x0Fu) << 4));
            hdr[pos + 2] = (B)((b >> 4) & 0xFFu);
        }
        int pos = 2 + active + pairs * 3;
        if (active & 1) { U a = af[active - 1]; hdr[pos++] = (B)(a & 0xFFu); hdr[pos++] = (B)((a >> 8) & 0x0Fu); }
        tbl_bytes = pos;
    } else {
        hdr[0] = 3u;
        for (int i = 0; i < 128; ++i) {
            U a = freq[i * 2], b = freq[i * 2 + 1]; int pos = 1 + i * 3;
            hdr[pos] = (B)(a & 0xFFu);
            hdr[pos + 1] = (B)(((a >> 8) & 0x0Fu) | ((b & 0x0Fu) << 4));
            hdr[pos + 2] = (B)((b >> 4) & 0xFFu);
        }
        tbl_bytes = 385;
    }
    uint16_t wbuf[64][RANS_LANES];
    U states[RANS_LANES]; uint16_t lane_words[RANS_LANES]; bool ovf = false;
    for (int l = 0; l < RANS_LANES; ++l) {
        int cnt = (raw_sz > (size_t)l) ? (int)((raw_sz - 1 - (size_t)l) / 32 + 1) : 0;
        B *lane_end = slot + RANS_HDR_RESERVE + (size_t)(l + 1) * RANS_LANE_CAP_BYTES;
        U x = RANS_L; int nwords = 0, bcnt = 0;
        for (int k = cnt - 1; k >= 0; --k) {
            B s = src[(size_t)k * 32 + (size_t)l]; U sf = freq[s], sc = cdf[s];
            if (x >= (sf << 20)) {
                if (nwords >= RANS_LANE_CAP_U16) { ovf = true; break; }
                wbuf[63 - bcnt][l] = (uint16_t)(x & 0xFFFFu); bcnt++; nwords++;
                if (bcnt == 64) {
                    B *dst_w = lane_end - (size_t)nwords * 2;
                    for (int j = 0; j < 64; ++j) store_u16_le(dst_w + j * 2, wbuf[j][l]);
                    bcnt = 0;
                }
                x >>= 16;
            }
            U q = div_u32_fast(x, rcp_m[s], rcp_sh[s]);
            x = (q << RANS_PROB_BITS) + (x - q * sf) + sc;
        }
        if (!ovf && bcnt > 0) {
            B *dst_w = lane_end - (size_t)nwords * 2;
            for (int j = 0; j < bcnt; ++j) store_u16_le(dst_w + j * 2, wbuf[64 - bcnt + j][l]);
        }
        states[l] = x; lane_words[l] = (uint16_t)nwords;
    }
    int hdr_len = tbl_bytes + RANS_LANES * 6; U tot_pay = 0u, offs[RANS_LANES];
    for (int l = 0; l < RANS_LANES; ++l) {
        offs[l] = tot_pay; tot_pay += (U)lane_words[l] * 2u;
        store_u32_le(hdr + tbl_bytes + l * 4, states[l]);
        store_u16_le(hdr + tbl_bytes + RANS_LANES * 4 + l * 2, lane_words[l]);
    }
    int tot = hdr_len + (int)tot_pay;
    if (ovf || (size_t)tot >= raw_sz) { std::memcpy(slot, src, raw_sz); return RAW_FLAG | (U)raw_sz; }
    std::memcpy(slot, hdr, hdr_len);
    for (int l = 0; l < RANS_LANES; ++l) {
        int len_l = (int)lane_words[l] * 2;
        if (len_l > 0) {
            B tmp[RANS_LANE_CAP_BYTES];
            std::memcpy(tmp, slot + RANS_HDR_RESERVE + (size_t)(l + 1) * RANS_LANE_CAP_BYTES - len_l, len_l);
            std::memcpy(slot + hdr_len + offs[l], tmp, len_l);
        }
    }
    return (U)tot;
}

static U rans32_decode_opt_sim(const B *in, U word, B *dst, size_t raw_sz) {
    bool is_raw = (word & RAW_FLAG) != 0u;
    size_t pkt_len = (size_t)(word & ~RAW_FLAG);
    if (is_raw) {
        if (pkt_len != raw_sz) return 1u;
        if (raw_sz > 0) std::memcpy(dst, in, raw_sz);
        return 0u;
    }
    if (pkt_len < 2) return 1u;
    B mode = in[0];
    if (mode == 1u) { if (pkt_len != 2) return 1u; fill_byte_sim(dst, in[1], raw_sz, 256); return 0u; }
    U freq[256] = {}; size_t tbl_len = 0;
    if (mode == 2u) {
        int k = (int)in[1] + 1; size_t fbytes = ((size_t)k * 12 + 7) / 8; tbl_len = 2 + (size_t)k + fbytes;
        if (k < 2 || k > 150 || pkt_len < tbl_len + (size_t)(RANS_LANES * 6)) return 1u;
        if ((k & 1) != 0 && (in[2 + k + ((size_t)(k >> 1)) * 3 + 1] & 0xF0u) != 0u) return 1u;
        const B *syms = in + 2, *fp = in + 2 + k;
        for (int t = 0; t < k; ++t) {
            int s = (int)syms[t]; if (t > 0 && s <= (int)syms[t - 1]) return 1u;
            size_t bi = ((size_t)(t >> 1)) * 3;
            U f = ((t & 1) == 0) ? ((U)fp[bi] | (((U)fp[bi + 1] & 0x0Fu) << 8)) : (((U)fp[bi + 1] >> 4) | ((U)fp[bi + 2] << 4));
            if (f == 0u || f > 4095u) return 1u;
            freq[s] = f;
        }
    } else if (mode == 3u) {
        tbl_len = 1 + 384; if (pkt_len < tbl_len + (size_t)(RANS_LANES * 6)) return 1u;
        const B *fp = in + 1;
        for (int t = 0; t < 128; ++t) {
            size_t bi = (size_t)t * 3;
            freq[t * 2] = (U)fp[bi] | (((U)fp[bi + 1] & 0x0Fu) << 8);
            freq[t * 2 + 1] = ((U)fp[bi + 1] >> 4) | ((U)fp[bi + 2] << 4);
        }
    } else return 1u;

    U states[RANS_LANES], lane_offs[RANS_LANES]; uint16_t lane_words[RANS_LANES]; U off_b = 0u;
    for (int l = 0; l < RANS_LANES; ++l) {
        U st = load_u32_le(in + tbl_len + l * 4); if (st < RANS_L) return 1u; states[l] = st;
        uint16_t nw = load_u16_le(in + tbl_len + RANS_LANES * 4 + l * 2);
        lane_words[l] = nw; lane_offs[l] = off_b; off_b += (U)nw * 2u;
    }
    size_t pay_off = tbl_len + RANS_LANES * 6;
    if (pay_off + off_b != pkt_len) return 1u;

    U total_sum = 0u, total_active = 0u; uint16_t act_end[256]; U act_entry[256];
    for (int s = 0; s < 256; ++s) {
        U f = freq[s];
        if (f > 0u) { act_end[total_active] = (uint16_t)(total_sum + f); act_entry[total_active] = (U)s | (f << 8) | (total_sum << 20); total_active++; }
        total_sum += f;
    }
    if (total_sum != RANS_PROB_SCALE || total_active < 2u) return 1u;

    U lut[RANS_PROB_SCALE];
    for (U tid = 0; tid < 256u; ++tid) {
        U base_slot = tid * 16u; int lo = 0, hi = (int)total_active - 1;
        while (lo < hi) { int mid = (lo + hi) >> 1; if ((U)act_end[mid] <= base_slot) lo = mid + 1; else hi = mid; }
        U cur_end = act_end[lo], cur_entry = act_entry[lo];
        for (U o = 0; o < 16u; ++o) {
            U slot = base_slot + o;
            if (slot >= cur_end) { lo++; cur_end = act_end[lo]; cur_entry = act_entry[lo]; }
            lut[slot] = cur_entry;
        }
    }
    for (int l = 0; l < RANS_LANES; ++l) {
        int cnt = (raw_sz > (size_t)l) ? (int)((raw_sz - 1 - (size_t)l) / 32 + 1) : 0;
        U x = states[l]; int nw = (int)lane_words[l], wpos = 0; const B *lp = in + pay_off + lane_offs[l];
        for (int k = 0; k < cnt; ++k) {
            U slot = x & 4095u, entry = lut[slot];
            dst[(size_t)k * 32 + (size_t)l] = (B)(entry & 0xFFu);
            x = ((entry >> 8) & 0xFFFu) * (x >> RANS_PROB_BITS) + (slot - (entry >> 20));
            if (x < RANS_L) {
                if (wpos >= nw) return 1u;
                x = (x << 16) | (U)load_u16_le(lp + (size_t)wpos * 2); wpos++;
            }
        }
        if (x != RANS_L || wpos != nw) return 1u;
    }
    return 0u;
}

static void test_rans32() {
    std::mt19937 rng(2026);
    std::vector<B> slot_ref(RANS_SLOT_STRIDE), slot_opt(RANS_SLOT_STRIDE);
    for (int tc = 0; tc < 400; ++tc) {
        U hist[256] = {}; size_t raw_sz = 0;
        if (tc == 0) { hist[7] = 65000; hist[42] = 1; }
        else if (tc == 1) { for (int s = 0; s < 256; ++s) hist[s] = 256; }
        else if (tc == 2) { for (int s = 0; s < 150; ++s) hist[s] = 300; }
        else if (tc == 3) { hist[200] = 65534; hist[201] = 2; }
        else if (tc == 4) { for (int s = 0; s < 256; ++s) hist[s] = 1000u + (rng() % 5000u); }
        else {
            int n_act = 2 + (int)(rng() % 255);
            for (int k = 0; k < n_act; ++k) hist[rng() % 256] += (tc % 5 == 0) ? (1u << (rng() % 14)) : (1u + (rng() % 300u));
        }
        int active = 0, max_sym = 0; U best_h = 0u;
        for (int s = 0; s < 256; ++s) { raw_sz += hist[s]; if (hist[s] > 0u) active++; if (hist[s] > best_h) { best_h = hist[s]; max_sym = s; } }
        if (active < 2 || raw_sz <= 256) continue;
        U f_ref[256], f_opt[256];
        hamilton_ref(hist, raw_sz, active, max_sym, f_ref);
        hamilton_opt_radix(hist, raw_sz, active, max_sym, f_opt);
        assert(std::memcmp(f_ref, f_opt, sizeof(f_ref)) == 0);
    }
    for (int tc = 0; tc < 12; ++tc) {
        size_t sz = (tc == 0) ? 0 : (tc == 1) ? 2 : (tc == 2) ? 256 : (tc == 3) ? 1000 : (tc == 4) ? 65536 : (500 + (rng() % 65000));
        std::vector<B> src(sz);
        if (tc == 3) std::fill(src.begin(), src.end(), 0x5Au);
        else if (tc == 4) { for (size_t i = 0; i < sz; ++i) src[i] = (rng() % 100 < 92) ? 0x3Fu : (B)(0x3Bu + (rng() % 10)); }
        else if (tc == 5) { for (size_t i = 0; i < sz; ++i) src[i] = (B)((rng() % 15) * 11); }
        else if (tc == 6) { for (size_t i = 0; i < sz; ++i) src[i] = (B)(rng() % 150); }
        else if (tc == 7) { for (size_t i = 0; i < sz; ++i) src[i] = (rng() % 4 == 0) ? (B)(rng() % 200) : (B)(rng() % 8); }
        else if (tc == 8) { for (size_t i = 0; i < sz; ++i) src[i] = (B)(rng() & 0xFFu); }
        else { for (size_t i = 0; i < sz; ++i) src[i] = (B)((rng() % 32) ^ ((rng() % 10 == 0) ? (rng() % 256) : 0)); }
        std::fill(slot_ref.begin(), slot_ref.end(), 0u);
        std::fill(slot_opt.begin(), slot_opt.end(), 0u);
        U w_ref = rans32_encode_sim(src.data(), sz, slot_ref.data(), false);
        U w_opt = rans32_encode_sim(src.data(), sz, slot_opt.data(), true);
        assert(w_ref == w_opt);
        size_t pkt_len = w_opt & ~RAW_FLAG;
        if (pkt_len > 0) assert(std::memcmp(slot_ref.data(), slot_opt.data(), pkt_len) == 0);
        std::vector<B> dec(sz, 0xCC);
        assert(rans32_decode_opt_sim(slot_opt.data(), w_opt, dec.data(), sz) == 0u);
        assert(dec == src);
    }
    std::vector<B> out(1024);
    B bad_mode[4] = {9u, 0u, 0u, 0u};
    assert(rans32_decode_opt_sim(bad_mode, 4u, out.data(), 1024) == 1u);
    B bad_rle[3] = {1u, 0x42u, 0u};
    assert(rans32_decode_opt_sim(bad_rle, 3u, out.data(), 1024) == 1u);
    B bad_raw[4] = {0u};
    assert(rans32_decode_opt_sim(bad_raw, RAW_FLAG | 4u, out.data(), 1024) == 1u);
    std::vector<B> bad_sparse(2 + 3 + 5 + 192, 0u);
    bad_sparse[0] = 2u; bad_sparse[1] = 2u; bad_sparse[2] = 10u; bad_sparse[3] = 10u; bad_sparse[4] = 20u;
    assert(rans32_decode_opt_sim(bad_sparse.data(), (U)bad_sparse.size(), out.data(), 1024) == 1u);
    std::vector<B> bad_pad(2 + 3 + 5 + 192, 0u);
    bad_pad[0] = 2u; bad_pad[1] = 2u; bad_pad[2] = 1u; bad_pad[3] = 2u; bad_pad[4] = 3u; bad_pad[2 + 3 + 4] = 0xF0u;
    assert(rans32_decode_opt_sim(bad_pad.data(), (U)bad_pad.size(), out.data(), 1024) == 1u);
    std::vector<B> bad_dense(1 + 384 + 192, 0u);
    bad_dense[0] = 3u;
    for (int l = 0; l < 32; ++l) store_u32_le(bad_dense.data() + 385 + l * 4, RANS_L);
    assert(rans32_decode_opt_sim(bad_dense.data(), (U)bad_dense.size(), out.data(), 1024) == 1u);
}

static void byte_shuffle_ref(B *dst, const B *src, size_t n, U width, int decode) {
    size_t elems = n / width;
    for (size_t idx = 0; idx < n; ++idx) {
        if (!decode) {
            size_t i = idx / width, lane = idx % width;
            dst[lane * elems + i] = src[idx];
        } else {
            size_t lane = idx / elems, i = idx % elems;
            dst[i * width + lane] = src[idx];
        }
    }
}

static void byte_shuffle_gpu_opt_sim(B *dst, const B *src, size_t n, U width, int decode) {
    for (size_t idx = 0; idx < n; ++idx) {
        if (width == 2u) {
            size_t elems = n >> 1;
            if (!decode) {
                dst[(idx & 1u) * elems + (idx >> 1)] = src[idx];
            } else {
                size_t lane = (idx >= elems) ? 1u : 0u;
                size_t i = idx - (lane ? elems : 0u);
                dst[(i << 1) + lane] = src[idx];
            }
        } else if (width == 4u) {
            size_t elems = n >> 2;
            if (!decode) {
                dst[(idx & 3u) * elems + (idx >> 2)] = src[idx];
            } else {
                size_t half = elems << 1;
                size_t lane = 0u, i = idx;
                if (i >= half) { i -= half; lane = 2u; }
                if (i >= elems) { i -= elems; lane += 1u; }
                dst[(i << 2) + lane] = src[idx];
            }
        } else {
            U n32 = (U)n, idx32 = (U)idx, elems32 = n32 / width;
            if (!decode) {
                U i = idx32 / width, lane = idx32 - i * width;
                dst[(size_t)lane * (size_t)elems32 + (size_t)i] = src[idx32];
            } else {
                U lane = idx32 / elems32, i = idx32 - lane * elems32;
                dst[(size_t)i * (size_t)width + (size_t)lane] = src[idx32];
            }
        }
    }
}

static void byte_shuffle_w2_cta_sim(B *dst, const B *src, size_t len, int decode, U bdim) {
    size_t elems = len >> 1;
    if (!decode) {
        if ((((uintptr_t)src | (uintptr_t)dst | (uintptr_t)(dst + elems)) & 3u) == 0u) {
            U n4 = (U)(elems >> 2);
            for (U tid = 0; tid < bdim; ++tid) {
                for (U i = tid; i < n4; i += bdim) {
                    U w0 = load_u32_le(src + (size_t)i * 8u);
                    U w1 = load_u32_le(src + (size_t)i * 8u + 4u);
                    store_u32_le(dst + (size_t)i * 4u, byte_perm(w0, w1, 0x6420u));
                    store_u32_le(dst + elems + (size_t)i * 4u, byte_perm(w0, w1, 0x7531u));
                }
                for (size_t i = ((size_t)n4 << 2) + (size_t)tid; i < elems; i += bdim) {
                    dst[i] = src[i * 2u];
                    dst[elems + i] = src[i * 2u + 1u];
                }
            }
        } else {
            for (size_t i = 0; i < elems; ++i) {
                dst[i] = src[i * 2u];
                dst[elems + i] = src[i * 2u + 1u];
            }
        }
    } else {
        if ((((uintptr_t)src | (uintptr_t)(src + elems) | (uintptr_t)dst) & 3u) == 0u) {
            U n4 = (U)(elems >> 2);
            for (U tid = 0; tid < bdim; ++tid) {
                for (U i = tid; i < n4; i += bdim) {
                    U ev = load_u32_le(src + (size_t)i * 4u);
                    U od = load_u32_le(src + elems + (size_t)i * 4u);
                    store_u32_le(dst + (size_t)i * 8u, byte_perm(ev, od, 0x5140u));
                    store_u32_le(dst + (size_t)i * 8u + 4u, byte_perm(ev, od, 0x7362u));
                }
                for (size_t i = ((size_t)n4 << 2) + (size_t)tid; i < elems; i += bdim) {
                    dst[i * 2u] = src[i];
                    dst[i * 2u + 1u] = src[elems + i];
                }
            }
        } else {
            for (size_t i = 0; i < elems; ++i) {
                dst[i * 2u] = src[i];
                dst[i * 2u + 1u] = src[elems + i];
            }
        }
    }
}

static void test_byte_shuffle() {
    std::mt19937 rng(777);
    const U widths[] = {1u, 2u, 3u, 4u, 8u};
    const size_t elem_counts[] = {0, 1, 2, 3, 4, 5, 7, 16, 17, 63, 64, 257, 1024, 1029};
    for (U w : widths) {
        for (size_t elems : elem_counts) {
            size_t n = elems * w;
            std::vector<B> src(n + 16), enc_ref(n + 16), enc_opt(n + 16), dec_ref(n + 16), dec_opt(n + 16);
            for (size_t i = 0; i < src.size(); ++i) src[i] = (B)(rng() & 0xFFu);
            for (size_t off : {size_t(0), size_t(1), size_t(4)}) {
                byte_shuffle_ref(enc_ref.data() + off, src.data() + off, n, w, 0);
                byte_shuffle_gpu_opt_sim(enc_opt.data() + off, src.data() + off, n, w, 0);
                assert(std::memcmp(enc_ref.data() + off, enc_opt.data() + off, n) == 0);
                byte_shuffle_ref(dec_ref.data() + off, enc_ref.data() + off, n, w, 1);
                byte_shuffle_gpu_opt_sim(dec_opt.data() + off, enc_opt.data() + off, n, w, 1);
                assert(std::memcmp(dec_ref.data() + off, dec_opt.data() + off, n) == 0);
                assert(std::memcmp(dec_opt.data() + off, src.data() + off, n) == 0);
                if (w == 2u) {
                    std::fill(enc_opt.begin(), enc_opt.end(), 0xAA);
                    std::fill(dec_opt.begin(), dec_opt.end(), 0x55);
                    byte_shuffle_w2_cta_sim(enc_opt.data() + off, src.data() + off, n, 0, 256u);
                    assert(std::memcmp(enc_ref.data() + off, enc_opt.data() + off, n) == 0);
                    byte_shuffle_w2_cta_sim(dec_opt.data() + off, enc_opt.data() + off, n, 1, 256u);
                    assert(std::memcmp(dec_opt.data() + off, src.data() + off, n) == 0);
                }
            }
        }
    }
}

static void page_split_ref(
    B *dst, const B *src, size_t n, size_t block, size_t rows, size_t cols, size_t stride,
    U scale_w, int planar, int decode
) {
    size_t nval = rows * cols;
    size_t sc_row = (block - nval) / rows;
    size_t ns = block - nval;
    size_t s_elems = scale_w > 0 ? (ns / scale_w) : 0;
    for (size_t idx = 0; idx < n; ++idx) {
        size_t b = idx / block, off = idx % block;
        const B *sb = src + b * block;
        B *db = dst + b * block;
        if (!decode) {
            if (planar || sc_row == 0) {
                if (off < nval || scale_w <= 1) db[off] = sb[off];
                else {
                    size_t si = off - nval;
                    db[nval + (si % scale_w) * s_elems + (si / scale_w)] = sb[off];
                }
            } else {
                size_t r = off / stride, c = off % stride;
                if (c < cols) db[r * cols + c] = sb[off];
                else {
                    size_t si = r * sc_row + (c - cols);
                    if (scale_w > 1) db[nval + (si % scale_w) * s_elems + (si / scale_w)] = sb[off];
                    else db[nval + si] = sb[off];
                }
            }
        } else {
            if (planar || sc_row == 0) {
                if (off < nval || scale_w <= 1) db[off] = sb[off];
                else {
                    size_t si = off - nval;
                    db[nval + (si % s_elems) * scale_w + (si / s_elems)] = sb[off];
                }
            } else {
                if (off < nval) {
                    size_t r = off / cols, c = off % cols;
                    db[r * stride + c] = sb[off];
                } else {
                    size_t si = off - nval;
                    size_t flat_s = (scale_w > 1) ? ((si % s_elems) * scale_w + (si / s_elems)) : si;
                    size_t r = flat_s / sc_row, sc = flat_s % sc_row;
                    db[r * stride + cols + sc] = sb[off];
                }
            }
        }
    }
}

static void page_split_gpu_opt_sim(
    B *dst, const B *src, size_t n, size_t block, size_t rows, size_t cols, size_t stride,
    U scale_w, int planar, int decode
) {
    U blk32 = (U)block, rows32 = (U)rows, cols32 = (U)cols, stride32 = (U)stride;
    U nval = rows32 * cols32, ns = blk32 - nval, sc_row = ns / rows32;
    U s_elems = scale_w > 0u ? (ns / scale_w) : 0u;
    for (U idx32 = 0u; idx32 < (U)n; ++idx32) {
        U b = idx32 / blk32, off = idx32 - b * blk32;
        const B *sb = src + (size_t)b * blk32;
        B *db = dst + (size_t)b * blk32;
        if (!decode) {
            if (planar || sc_row == 0u) {
                if (off < nval || scale_w <= 1u) db[off] = sb[off];
                else {
                    U si = off - nval, i = si / scale_w, lane = si - i * scale_w;
                    db[nval + lane * s_elems + i] = sb[off];
                }
            } else {
                U r = off / stride32, c = off - r * stride32;
                if (c < cols32) db[r * cols32 + c] = sb[off];
                else {
                    U si = r * sc_row + (c - cols32);
                    if (scale_w > 1u) {
                        U i = si / scale_w, lane = si - i * scale_w;
                        db[nval + lane * s_elems + i] = sb[off];
                    } else db[nval + si] = sb[off];
                }
            }
        } else {
            if (planar || sc_row == 0u) {
                if (off < nval || scale_w <= 1u) db[off] = sb[off];
                else {
                    U si = off - nval, lane = si / s_elems, i = si - lane * s_elems;
                    db[nval + i * scale_w + lane] = sb[off];
                }
            } else {
                if (off < nval) {
                    U r = off / cols32, c = off - r * cols32;
                    db[r * stride32 + c] = sb[off];
                } else {
                    U si = off - nval, flat_s = si;
                    if (scale_w > 1u) {
                        U lane = si / s_elems, i = si - lane * s_elems;
                        flat_s = i * scale_w + lane;
                    }
                    U r = flat_s / sc_row, sc = flat_s - r * sc_row;
                    db[r * stride32 + cols32 + sc] = sb[off];
                }
            }
        }
    }
}

struct KvTransformDescSim {
    uint64_t offset, length;
    U kind, block, rows, cols, stride, scale_w, planar;
};

static void transform_batch_opt_sim(
    B *dst_base, const B *src_base, const KvTransformDescSim *descs,
    int num_descs, size_t page_stride, int batch, int decode
) {
    const U bdim = 256u;
    for (int p = 0; p < batch; ++p) {
        for (int d = 0; d < num_descs; ++d) {
            KvTransformDescSim desc = descs[d];
            size_t base_off = (size_t)p * page_stride + (size_t)desc.offset;
            B *dst = dst_base + base_off;
            const B *src = src_base + base_off;
            size_t len = (size_t)desc.length;
            if (desc.kind == 0u) {
                copy_span_sim(dst, src, len, bdim);
            } else if (desc.kind == 1u) {
                byte_shuffle_w2_cta_sim(dst, src, len, decode, bdim);
            } else {
                U len32 = (U)len, blk = desc.block, rows = desc.rows, cols = desc.cols;
                U stride = desc.stride, scale_w = desc.scale_w;
                int planar = (int)desc.planar;
                U nval = rows * cols, ns = blk - nval, sc_row = ns / rows;
                U s_elems = scale_w > 0u ? (ns / scale_w) : 0u;
                if ((planar || sc_row == 0u) && (len32 % blk) == 0u) {
                    U nblocks = len32 / blk;
                    if (scale_w <= 1u) { copy_span_sim(dst, src, len, bdim); continue; }
                    FastDivU32 div_sw = make_fast_div_u32(scale_w);
                    FastDivU32 div_se = make_fast_div_u32(s_elems > 0u ? s_elems : 1u);
                    for (U b = 0u; b < nblocks; ++b) {
                        const B *sb = src + (size_t)b * blk;
                        B *db = dst + (size_t)b * blk;
                        copy_span_sim(db, sb, nval, bdim);
                        if (scale_w == 2u) {
                            byte_shuffle_w2_cta_sim(db + nval, sb + nval, ns, decode, bdim);
                        } else if (!decode) {
                            for (U si = 0u; si < ns; ++si) {
                                U i = fast_div_u32(si, div_sw), lane = si - i * scale_w;
                                db[nval + lane * s_elems + i] = sb[nval + si];
                            }
                        } else {
                            for (U si = 0u; si < ns; ++si) {
                                U lane = fast_div_u32(si, div_se), i = si - lane * s_elems;
                                db[nval + i * scale_w + lane] = sb[nval + si];
                            }
                        }
                    }
                    continue;
                }
                FastDivU32 div_block = make_fast_div_u32(blk);
                if (!decode) {
                    if (planar || sc_row == 0u) {
                        FastDivU32 div_sw = make_fast_div_u32(scale_w > 0u ? scale_w : 1u);
                        for (U idx = 0u; idx < len32; ++idx) {
                            U b = fast_div_u32(idx, div_block), off = idx - b * blk;
                            const B *sb = src + (size_t)b * blk; B *db = dst + (size_t)b * blk;
                            if (off < nval || scale_w <= 1u) db[off] = sb[off];
                            else {
                                U si = off - nval, i = fast_div_u32(si, div_sw), lane = si - i * scale_w;
                                db[nval + lane * s_elems + i] = sb[off];
                            }
                        }
                    } else {
                        FastDivU32 div_stride = make_fast_div_u32(stride > 0u ? stride : 1u);
                        FastDivU32 div_sw = make_fast_div_u32(scale_w > 0u ? scale_w : 1u);
                        for (U idx = 0u; idx < len32; ++idx) {
                            U b = fast_div_u32(idx, div_block), off = idx - b * blk;
                            const B *sb = src + (size_t)b * blk; B *db = dst + (size_t)b * blk;
                            U r = fast_div_u32(off, div_stride), c = off - r * stride;
                            if (c < cols) db[r * cols + c] = sb[off];
                            else {
                                U si = r * sc_row + (c - cols);
                                if (scale_w > 1u) {
                                    U i = fast_div_u32(si, div_sw), lane = si - i * scale_w;
                                    db[nval + lane * s_elems + i] = sb[off];
                                } else db[nval + si] = sb[off];
                            }
                        }
                    }
                } else {
                    if (planar || sc_row == 0u) {
                        FastDivU32 div_se = make_fast_div_u32(s_elems > 0u ? s_elems : 1u);
                        for (U idx = 0u; idx < len32; ++idx) {
                            U b = fast_div_u32(idx, div_block), off = idx - b * blk;
                            const B *sb = src + (size_t)b * blk; B *db = dst + (size_t)b * blk;
                            if (off < nval || scale_w <= 1u) db[off] = sb[off];
                            else {
                                U si = off - nval, lane = fast_div_u32(si, div_se), i = si - lane * s_elems;
                                db[nval + i * scale_w + lane] = sb[off];
                            }
                        }
                    } else {
                        FastDivU32 div_cols = make_fast_div_u32(cols > 0u ? cols : 1u);
                        FastDivU32 div_se = make_fast_div_u32(s_elems > 0u ? s_elems : 1u);
                        FastDivU32 div_scr = make_fast_div_u32(sc_row > 0u ? sc_row : 1u);
                        for (U idx = 0u; idx < len32; ++idx) {
                            U b = fast_div_u32(idx, div_block), off = idx - b * blk;
                            const B *sb = src + (size_t)b * blk; B *db = dst + (size_t)b * blk;
                            if (off < nval) {
                                U r = fast_div_u32(off, div_cols), c = off - r * cols;
                                db[r * stride + c] = sb[off];
                            } else {
                                U si = off - nval, flat_s = si;
                                if (scale_w > 1u) {
                                    U lane = fast_div_u32(si, div_se), i = si - lane * s_elems;
                                    flat_s = i * scale_w + lane;
                                }
                                U r = fast_div_u32(flat_s, div_scr), sc = flat_s - r * sc_row;
                                db[r * stride + cols + sc] = sb[off];
                            }
                        }
                    }
                }
            }
        }
    }
}

static void test_page_split_and_transform_batch() {
    std::mt19937 rng(888);
    struct Cfg { U rows, cols, sc_row, scale_w, planar, nblocks; };
    const Cfg cfgs[] = {
        {16, 64, 8, 2, 1, 3},
        {16, 64, 12, 4, 1, 2},
        {16, 64, 0, 1, 1, 2},
        {16, 64, 8, 1, 0, 3},
        {16, 64, 8, 2, 0, 3},
        {12, 37, 12, 4, 0, 2},
        {8, 33, 6, 3, 1, 2},
    };
    for (const auto &c : cfgs) {
        U stride = c.cols + c.sc_row;
        U block = c.rows * stride;
        size_t n = (size_t)block * c.nblocks;
        std::vector<B> src(n), enc_ref(n), enc_opt(n), dec_ref(n), dec_opt(n);
        for (B &v : src) v = (B)(rng() & 0xFFu);
        page_split_ref(enc_ref.data(), src.data(), n, block, c.rows, c.cols, stride, c.scale_w, c.planar, 0);
        page_split_gpu_opt_sim(enc_opt.data(), src.data(), n, block, c.rows, c.cols, stride, c.scale_w, c.planar, 0);
        assert(enc_ref == enc_opt);
        page_split_ref(dec_ref.data(), enc_ref.data(), n, block, c.rows, c.cols, stride, c.scale_w, c.planar, 1);
        page_split_gpu_opt_sim(dec_opt.data(), enc_opt.data(), n, block, c.rows, c.cols, stride, c.scale_w, c.planar, 1);
        assert(dec_ref == dec_opt);
        assert(dec_opt == src);
    }

    // Multi-page fused kv_transform_batch_gpu parity across all 3 descriptor kinds.
    const std::vector<KvTransformDescSim> descs = {
        {0, 137, 0, 0, 0, 0, 0, 0, 0},                        // kind=0 Bytes
        {137, 258, 1, 0, 0, 0, 0, 0, 0},                      // kind=1 ByteShuffle(w=2), unaligned start
        {396, 16 * 72 * 2, 2, 16 * 72, 16, 64, 72, 2, 1},     // kind=2 PageSplit planar scale_w=2
        {396 + 2304, 16 * 76 * 2, 2, 16 * 76, 16, 64, 76, 4, 1}, // kind=2 PageSplit planar scale_w=4
        {396 + 2304 + 2432, 16 * 72 * 2, 2, 16 * 72, 16, 64, 72, 2, 0}, // kind=2 non-planar scale_w=2
        {396 + 2304 + 2432 + 2304, 16 * 64 * 2, 2, 16 * 64, 16, 64, 64, 1, 1}, // kind=2 zero-scale
    };
    const size_t page_stride = 396 + 2304 + 2432 + 2304 + 2048 + 32;
    const int batch = 5;
    std::vector<B> src(page_stride * batch), enc_ref(page_stride * batch, 0xCC), enc_opt(page_stride * batch, 0xCC);
    std::vector<B> dec_opt(page_stride * batch, 0x33);
    for (B &v : src) v = (B)(rng() & 0xFFu);
    for (int p = 0; p < batch; ++p) {
        for (const auto &d : descs) {
            size_t off = (size_t)p * page_stride + (size_t)d.offset;
            if (d.kind == 0u) std::memcpy(enc_ref.data() + off, src.data() + off, (size_t)d.length);
            else if (d.kind == 1u) byte_shuffle_ref(enc_ref.data() + off, src.data() + off, (size_t)d.length, 2u, 0);
            else page_split_ref(enc_ref.data() + off, src.data() + off, (size_t)d.length, d.block, d.rows, d.cols, d.stride, d.scale_w, (int)d.planar, 0);
        }
    }
    transform_batch_opt_sim(enc_opt.data(), src.data(), descs.data(), (int)descs.size(), page_stride, batch, 0);
    assert(enc_ref == enc_opt);
    transform_batch_opt_sim(dec_opt.data(), enc_opt.data(), descs.data(), (int)descs.size(), page_stride, batch, 1);
    for (int p = 0; p < batch; ++p) {
        for (const auto &d : descs) {
            size_t off = (size_t)p * page_stride + (size_t)d.offset;
            assert(std::memcmp(dec_opt.data() + off, src.data() + off, (size_t)d.length) == 0);
        }
    }
}

static void test_packet_plan_and_compact() {
    std::mt19937 rng(999);
    // 1. Single-page plan + compact (aligned & unaligned d_pkt, compressible & incompressible).
    for (int align_off : {0, 1, 3}) {
        for (bool compressible : {true, false}) {
            const U num_chunks = 5u, num_mats = 3u, orig_bytes = compressible ? 8192u : 256u;
            std::vector<U> chunk_words(num_chunks);
            std::vector<B> slot_out((size_t)num_chunks * RANS_SLOT_STRIDE, 0u);
            for (U c = 0; c < num_chunks; ++c) {
                U len = 100u + (rng() % 200u);
                chunk_words[c] = ((c & 1u) ? RAW_FLAG : 0u) | len;
                for (U j = 0; j < len; ++j) slot_out[(size_t)c * RANS_SLOT_STRIDE + j] = (B)(rng() & 0xFFu);
            }
            std::vector<uint16_t> lane_u32s(num_mats * 4u);
            std::vector<U> low_padded((size_t)num_mats * 4u * LANE_STRIDE, 0u);
            for (U l = 0; l < num_mats * 4u; ++l) {
                lane_u32s[l] = (uint16_t)(rng() % 32u);
                for (U j = 0; j < lane_u32s[l]; ++j) low_padded[(size_t)l * LANE_STRIDE + j] = rng();
            }
            std::vector<U> chunk_offs(num_chunks, 0u), lane_offs(num_mats * 4u, 0u);
            std::vector<B> pkt_buf(16384 + 16, 0xEE), ref_buf(16384 + 16, 0xEE);
            B *d_pkt = pkt_buf.data() + align_off;
            B *r_pkt = ref_buf.data() + align_off;

            uint64_t total_lanes = (uint64_t)num_mats * 4ull;
            uint64_t meta = (uint64_t)HEADER_BYTES + (uint64_t)num_chunks * 4ull + total_lanes * 2ull;
            uint64_t pos = meta;
            for (U i = 0; i < num_chunks; ++i) { chunk_offs[i] = (U)pos; pos += (uint64_t)(chunk_words[i] & ~RAW_FLAG); }
            uint64_t low_base = pos, low_bytes = 0ull;
            for (uint64_t i = 0; i < total_lanes; ++i) { lane_offs[i] = (U)low_bytes; low_bytes += (uint64_t)lane_u32s[i] * 4ull; }
            uint64_t total_pkt = low_base + low_bytes;
            U low_base_out = (total_pkt < (uint64_t)orig_bytes) ? (U)low_base : 0u;

            if (total_pkt < (uint64_t)orig_bytes) {
                // Optimized aligned/unaligned header write + compact
                if ((((uintptr_t)d_pkt) & 3u) == 0u) {
                    U hdr[6] = {GKV1_MAGIC, GKV1_VERSION, orig_bytes, num_chunks, num_mats, (U)low_bytes};
                    std::memcpy(d_pkt, hdr, 24);
                    std::memcpy(d_pkt + HEADER_BYTES, chunk_words.data(), (size_t)num_chunks * 4u);
                    std::memcpy(d_pkt + HEADER_BYTES + (size_t)num_chunks * 4u, lane_u32s.data(), (size_t)total_lanes * 2u);
                } else {
                    store_u32_le(d_pkt + 0, GKV1_MAGIC); store_u32_le(d_pkt + 4, GKV1_VERSION);
                    store_u32_le(d_pkt + 8, orig_bytes); store_u32_le(d_pkt + 12, num_chunks);
                    store_u32_le(d_pkt + 16, num_mats); store_u32_le(d_pkt + 20, (U)low_bytes);
                    size_t dir_end = (size_t)HEADER_BYTES + (size_t)num_chunks * 4u;
                    for (U i = 0; i < num_chunks; ++i) store_u32_le(d_pkt + HEADER_BYTES + (size_t)i * 4u, chunk_words[i]);
                    for (uint64_t i = 0; i < total_lanes; ++i) store_u16_le(d_pkt + dir_end + (size_t)i * 2u, lane_u32s[i]);
                }
                for (U c = 0; c < num_chunks; ++c) {
                    copy_span_sim(d_pkt + chunk_offs[c], slot_out.data() + (size_t)c * RANS_SLOT_STRIDE, chunk_words[c] & ~RAW_FLAG, 128u);
                }
                for (U l = 0; l < num_mats * 4u; ++l) {
                    if (lane_u32s[l] > 0u) {
                        copy_span_sim(d_pkt + low_base_out + lane_offs[l], reinterpret_cast<const B *>(low_padded.data() + (size_t)l * LANE_STRIDE), (size_t)lane_u32s[l] * 4u, 128u);
                    }
                }
                // Scalar LE reference
                store_u32_le(r_pkt + 0, GKV1_MAGIC); store_u32_le(r_pkt + 4, GKV1_VERSION);
                store_u32_le(r_pkt + 8, orig_bytes); store_u32_le(r_pkt + 12, num_chunks);
                store_u32_le(r_pkt + 16, num_mats); store_u32_le(r_pkt + 20, (U)low_bytes);
                size_t rp = HEADER_BYTES;
                for (U i = 0; i < num_chunks; ++i) { store_u32_le(r_pkt + rp, chunk_words[i]); rp += 4; }
                for (uint64_t i = 0; i < total_lanes; ++i) { store_u16_le(r_pkt + rp, lane_u32s[i]); rp += 2; }
                for (U c = 0; c < num_chunks; ++c) {
                    U len = chunk_words[c] & ~RAW_FLAG;
                    std::memcpy(r_pkt + rp, slot_out.data() + (size_t)c * RANS_SLOT_STRIDE, len); rp += len;
                }
                for (U l = 0; l < num_mats * 4u; ++l) {
                    size_t nb = (size_t)lane_u32s[l] * 4u;
                    if (nb > 0) std::memcpy(r_pkt + rp, reinterpret_cast<const B *>(low_padded.data() + (size_t)l * LANE_STRIDE), nb);
                    rp += nb;
                }
                assert(rp == total_pkt);
                assert(std::memcmp(d_pkt, r_pkt, (size_t)total_pkt) == 0);
            } else {
                assert(low_base_out == 0u);
                assert(pkt_buf == ref_buf);
            }
        }
    }

    // 2. Multi-page batched plan + compact with batch=130 (> blockDim.x=64 striding) mixing compressible/incompressible.
    const int batch = 130;
    const U orig_bytes = 513u, num_chunks = 3u;
    std::vector<U> chunk_words((size_t)batch * num_chunks);
    std::vector<U> chunk_offs((size_t)batch * num_chunks, 0u);
    std::vector<B> slot_out((size_t)batch * num_chunks * RANS_SLOT_STRIDE, 0u);
    std::vector<B> raw_buf((size_t)batch * orig_bytes);
    for (B &v : raw_buf) v = (B)(rng() & 0xFFu);
    for (int p = 0; p < batch; ++p) {
        bool comp = (p % 3 != 0);
        for (U c = 0; c < num_chunks; ++c) {
            U len = comp ? (40u + (rng() % 60u)) : 200u;
            chunk_words[(size_t)p * num_chunks + c] = len;
            for (U j = 0; j < len; ++j) slot_out[((size_t)p * num_chunks + c) * RANS_SLOT_STRIDE + j] = (B)(rng() & 0xFFu);
        }
    }
    std::vector<uint64_t> total_pkt_arr(batch), pkt_out_offs(batch);
    uint64_t meta = (uint64_t)HEADER_BYTES + (uint64_t)num_chunks * 4ull;
    for (int tid = 0; tid < 64; ++tid) {
        for (int p = tid; p < batch; p += 64) {
            uint64_t pos = meta;
            for (U c = 0; c < num_chunks; ++c) {
                U len = chunk_words[(size_t)p * num_chunks + c] & ~RAW_FLAG;
                chunk_offs[(size_t)p * num_chunks + c] = (U)pos;
                pos += len;
            }
            total_pkt_arr[p] = pos;
        }
    }
    uint64_t batch_pos = 0ull;
    for (int i = 0; i < batch; ++i) {
        pkt_out_offs[i] = batch_pos;
        batch_pos += (total_pkt_arr[i] < orig_bytes) ? total_pkt_arr[i] : orig_bytes;
    }
    std::vector<B> d_pkt(batch_pos, 0xDD), ref_pkt(batch_pos, 0xDD);
    for (int p = 0; p < batch; ++p) {
        if (total_pkt_arr[p] < orig_bytes) {
            B *hdr = d_pkt.data() + pkt_out_offs[p];
            store_u32_le(hdr + 0, GKV1_MAGIC); store_u32_le(hdr + 4, GKV1_VERSION);
            store_u32_le(hdr + 8, orig_bytes); store_u32_le(hdr + 12, num_chunks);
            store_u32_le(hdr + 16, 0u); store_u32_le(hdr + 20, 0u);
            for (U c = 0; c < num_chunks; ++c) store_u32_le(hdr + HEADER_BYTES + (size_t)c * 4u, chunk_words[(size_t)p * num_chunks + c]);
        }
    }
    for (U bid = 0; bid < (U)batch * num_chunks; ++bid) {
        U p = bid / num_chunks, c = bid - p * num_chunks;
        if (total_pkt_arr[p] < orig_bytes) {
            copy_span_sim(d_pkt.data() + pkt_out_offs[p] + chunk_offs[bid], slot_out.data() + (size_t)bid * RANS_SLOT_STRIDE, chunk_words[bid] & ~RAW_FLAG, 128u);
        } else {
            size_t st = ((size_t)orig_bytes * c) / num_chunks;
            size_t en = ((size_t)orig_bytes * (c + 1u)) / num_chunks;
            if (en > st) copy_span_sim(d_pkt.data() + pkt_out_offs[p] + st, raw_buf.data() + (size_t)p * orig_bytes + st, en - st, 128u);
        }
    }
    // Reference sequential packing
    size_t rpos = 0;
    for (int p = 0; p < batch; ++p) {
        assert(rpos == pkt_out_offs[p]);
        if (total_pkt_arr[p] < orig_bytes) {
            B *hdr = ref_pkt.data() + rpos;
            store_u32_le(hdr + 0, GKV1_MAGIC); store_u32_le(hdr + 4, GKV1_VERSION);
            store_u32_le(hdr + 8, orig_bytes); store_u32_le(hdr + 12, num_chunks);
            store_u32_le(hdr + 16, 0u); store_u32_le(hdr + 20, 0u);
            size_t cp = HEADER_BYTES;
            for (U c = 0; c < num_chunks; ++c) { store_u32_le(hdr + cp, chunk_words[(size_t)p * num_chunks + c]); cp += 4; }
            for (U c = 0; c < num_chunks; ++c) {
                U len = chunk_words[(size_t)p * num_chunks + c] & ~RAW_FLAG;
                std::memcpy(hdr + cp, slot_out.data() + ((size_t)p * num_chunks + c) * RANS_SLOT_STRIDE, len);
                cp += len;
            }
            assert(cp == total_pkt_arr[p]);
            rpos += cp;
        } else {
            std::memcpy(ref_pkt.data() + rpos, raw_buf.data() + (size_t)p * orig_bytes, orig_bytes);
            rpos += orig_bytes;
        }
    }
    assert(rpos == batch_pos);
    assert(d_pkt == ref_pkt);
}

// Models the 8-warp CTA shared-memory protocol of `kv_rans32_encode_cta` with an
// epoch-based cross-warp WAR/RAW hazard detector across `rad_buck[8][16]` and `warp_tmp_sh[3][8]`.
static void verify_rans32_cta_sync_case(const U hist[256], size_t raw_sz) {
    struct SyncSlot {
        U val = 0u;
        int write_epoch = -1;
        int writer_warp = -1;
        int read_epoch = -1;
        unsigned reader_warps = 0u;
        bool atomic_epoch = false;
    };
    auto write_slot = [](SyncSlot &s, U v, int wid, int epoch) {
        // WAR hazard: another warp read this slot in the current barrier epoch.
        assert(!(s.read_epoch == epoch && (s.reader_warps & ~(1u << wid)) != 0u));
        // WAW hazard: another warp wrote this slot non-atomically in the same epoch.
        assert(!(s.write_epoch == epoch && !s.atomic_epoch && s.writer_warp != wid));
        s.val = v;
        s.write_epoch = epoch;
        s.writer_warp = wid;
        s.atomic_epoch = false;
    };
    auto atomic_inc_slot = [](SyncSlot &s, int wid, int epoch) {
        assert(!(s.read_epoch == epoch && (s.reader_warps & ~(1u << wid)) != 0u));
        assert(!(s.write_epoch == epoch && !s.atomic_epoch));
        s.val += 1u;
        s.write_epoch = epoch;
        s.writer_warp = wid;
        s.atomic_epoch = true;
    };
    auto read_slot = [](SyncSlot &s, int wid, int epoch) -> U {
        // RAW hazard: another warp wrote this slot in the current barrier epoch without a barrier.
        assert(!(s.write_epoch == epoch && (s.atomic_epoch || s.writer_warp != wid)));
        if (s.read_epoch != epoch) {
            s.read_epoch = epoch;
            s.reader_warps = 0u;
        }
        s.reader_warps |= (1u << wid);
        return s.val;
    };

    int active = 0, max_sym = 0; U best_h = 0u;
    for (int s = 0; s < 256; ++s) {
        if (hist[s] > 0u) active++;
        if (hist[s] > best_h) { best_h = hist[s]; max_sym = s; }
    }
    assert(active >= 2 && raw_sz > 256);

    SyncSlot rad_buck[8][16];
    SyncSlot warp_tmp[3][8];
    int epoch = 0;

    U f[256] = {}, rem[256] = {};
    for (int tid = 0; tid < 256; ++tid) {
        if (hist[tid] > 0u) {
            uint64_t prod = (uint64_t)hist[tid] * (uint64_t)(RANS_PROB_SCALE - active);
            f[tid] = 1u + (U)(prod / (uint64_t)raw_sz);
            rem[tid] = (U)(prod % (uint64_t)raw_sz);
        }
    }
    for (int wid = 0; wid < 8; ++wid) {
        U wf = 0u;
        for (int l = 0; l < 32; ++l) wf += f[wid * 32 + l];
        write_slot(warp_tmp[1][wid], wf, wid, epoch);
    }
    for (int tid = 0; tid < 128; ++tid) {
        write_slot(rad_buck[tid >> 4][tid & 15], 0u, tid >> 5, epoch);
    }
    epoch++; // __syncthreads() after init_sum warp reductions + rad_buck pre-zero

    U left_per_warp[8] = {};
    for (int wid = 0; wid < 8; ++wid) {
        U init_sum = 0u;
        for (int w = 0; w < 8; ++w) init_sum += read_slot(warp_tmp[1][w], wid, epoch);
        left_per_warp[wid] = (U)RANS_PROB_SCALE - init_sum;
        assert(left_per_warp[wid] == left_per_warp[0]);
    }
    U left = left_per_warp[0];
    if (left > 0u) {
        bool elig[256];
        for (int tid = 0; tid < 256; ++tid) elig[tid] = (hist[tid] > 0u && f[tid] < 4095u);
        U rem_left = left;
        int top_shift = (raw_sz <= 65536u) ? 12
                      : ((raw_sz <= 0xFFFFFFFFull) ? ((31 - (int)clz32((U)(raw_sz - 1u))) & ~3) : 28);
        for (int shift = top_shift; shift >= 0; shift -= 4) {
            int step = shift >> 2;
            assert(step >= 0 && step < 8);
            for (int tid = 0; tid < 256; ++tid) {
                if (elig[tid]) atomic_inc_slot(rad_buck[step][(rem[tid] >> shift) & 15u], tid >> 5, epoch);
            }
            epoch++; // __syncthreads() after bucket atomicAdd

            U gt_cnt = 0u;
            int pivot_d = -1;
            for (int wid = 0; wid < 8; ++wid) {
                U w_gt = 0u; int w_piv = -1;
                for (int d = 15; d >= 0; --d) {
                    U c = read_slot(rad_buck[step][d], wid, epoch);
                    if (w_piv < 0) {
                        if (w_gt + c > rem_left) w_piv = d;
                        else w_gt += c;
                    }
                }
                if (wid == 0) { gt_cnt = w_gt; pivot_d = w_piv; }
                else { assert(w_gt == gt_cnt && w_piv == pivot_d); }
            }
            if (pivot_d < 0) {
                for (int tid = 0; tid < 256; ++tid) if (elig[tid]) { f[tid]++; elig[tid] = false; }
                rem_left -= gt_cnt;
                break;
            }
            for (int tid = 0; tid < 256; ++tid) if (elig[tid]) {
                int nib = (int)((rem[tid] >> shift) & 15u);
                if (nib > pivot_d) { f[tid]++; elig[tid] = false; }
                else if (nib < pivot_d) elig[tid] = false;
            }
            rem_left -= gt_cnt;
            if (rem_left == 0u) break;
            // Notice: NO extra barrier before next iteration writes rad_buck[step - 1]
            // — detector asserts that rad_buck[step - 1] has no readers in `epoch`!
        }
        if (rem_left > 0u) {
            for (int wid = 0; wid < 8; ++wid) {
                U eq_cnt = 0u;
                for (int l = 0; l < 32; ++l) if (elig[wid * 32 + l]) eq_cnt++;
                write_slot(warp_tmp[0][wid], eq_cnt, wid, epoch);
            }
            epoch++; // __syncthreads()
            for (int wid = 0; wid < 8; ++wid) {
                U eq_base = 0u, eq_total = 0u;
                for (int w = 0; w < 8; ++w) {
                    U wt = read_slot(warp_tmp[0][w], wid, epoch);
                    if (w < wid) eq_base += wt;
                    eq_total += wt;
                }
                U seen = 0u;
                for (int l = 0; l < 32; ++l) {
                    int tid = wid * 32 + l;
                    if (elig[tid]) {
                        if (eq_base + seen < rem_left) f[tid]++;
                        seen++;
                    }
                }
                if (wid == 7) {
                    U rem_after = (eq_total >= rem_left) ? 0u : (rem_left - eq_total);
                    if (rem_after > 0u) f[max_sym] += rem_after;
                }
            }
        }
    }

    // Notice: when left == 0, `epoch` has NOT incremented since `warp_tmp[1]` was read!
    // Writing `warp_tmp[2]` instead of `warp_tmp[1]` must trigger ZERO WAR hazards.
    U scan[256] = {};
    for (int wid = 0; wid < 8; ++wid) {
        U acc = 0u;
        for (int l = 0; l < 32; ++l) { acc += f[wid * 32 + l]; scan[wid * 32 + l] = acc; }
        write_slot(warp_tmp[2][wid], acc, wid, epoch);
    }
    epoch++; // __syncthreads()
    U cdf[256] = {};
    for (int wid = 0; wid < 8; ++wid) {
        U base = 0u;
        for (int w = 0; w < 8; ++w) {
            U ws = read_slot(warp_tmp[2][w], wid, epoch);
            if (w < wid) base += ws;
        }
        for (int l = 0; l < 32; ++l) cdf[wid * 32 + l] = base + scan[wid * 32 + l] - f[wid * 32 + l];
    }

    U f_ref[256] = {};
    hamilton_ref(hist, raw_sz, active, max_sym, f_ref);
    assert(std::memcmp(f, f_ref, sizeof(f)) == 0);
    U sum = 0u;
    for (int s = 0; s < 256; ++s) { assert(cdf[s] == sum); sum += f[s]; }
    assert(sum == (U)RANS_PROB_SCALE);
}

static void test_rans32_cta_warp_sync_race_detector() {
    // Case 1 (review regression): exact-multiple chunk with left == 0 (2 symbols: 1 and 4093, raw_sz = 4094).
    {
        U hist[256] = {};
        hist[10] = 1u;
        hist[200] = 4093u;
        verify_rans32_cta_sync_case(hist, 4094u);
    }
    // Case 2: uniform 256 symbols with left == 0 (raw_sz = 4096 * 16).
    {
        U hist[256] = {};
        for (int s = 0; s < 256; ++s) hist[s] = 256u;
        verify_rans32_cta_sync_case(hist, 65536u);
    }
    // Case 3: large raw_sz > 65536 exercising 5+ radix passes (steps 4..0) and 7+ passes (steps 6..0).
    {
        U hist[256] = {};
        for (int s = 0; s < 120; ++s) hist[s] = 1000u + (U)(s * 37);
        size_t tot = 0; for (U v : hist) tot += v;
        verify_rans32_cta_sync_case(hist, tot);
    }
    {
        U hist[256] = {};
        for (int s = 0; s < 64; ++s) hist[s] = 1000000u + (U)(s * 9973);
        size_t tot = 0; for (U v : hist) tot += v;
        verify_rans32_cta_sync_case(hist, tot);
    }
    // Case 4: randomized multi-step and tie-breaking stress across 200 histograms.
    std::mt19937 rng(4910);
    for (int tc = 0; tc < 200; ++tc) {
        U hist[256] = {}; size_t raw_sz = 0;
        int n_act = 2 + (int)(rng() % 255);
        for (int k = 0; k < n_act; ++k) hist[rng() % 256] += 1u + (rng() % 500u);
        int active = 0;
        for (int s = 0; s < 256; ++s) { raw_sz += hist[s]; if (hist[s] > 0u) active++; }
        if (active >= 2 && raw_sz > 256) verify_rans32_cta_sync_case(hist, raw_sz);
    }
}

int main() {
    test_fast_div();
    test_copy_and_fill();
    test_predict();
    test_pack_unpack_4lane();
    test_byte_shuffle();
    test_page_split_and_transform_batch();
    test_packet_plan_and_compact();
    test_crc32();
    test_rans32();
    test_rans32_cta_warp_sync_race_detector();
    return 0;
}
"""


def test_kv_codec_gpu_source_exports_all_21_kernels() -> None:
    text = KV_CODEC_CU.read_text(encoding="utf-8")
    for kernel in EXPECTED_KERNELS:
        assert re.search(rf"__global__\s+void\s+{re.escape(kernel)}\s*\(", text), (
            f"missing __global__ kernel export: {kernel}"
        )
    assert 'asm("" : "+r"(mask));' in text, "CRC table synthesis guard must stay intact"
    for forbidden in ("EMBER_", "FLARE_", "IGNITION_", "B12X_"):
        assert forbidden not in text, (
            f"unexpected runtime env var reference in CUDA source: {forbidden}"
        )


def test_kv_codec_gpu_multiarch_cubin_zero_spills_zero_elf_globals() -> None:
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        _skip("nvcc is not installed on this host")
    readelf = shutil.which("readelf")
    if readelf is None:
        _skip("readelf is not installed on this host")
    cuobjdump = shutil.which("cuobjdump")
    if cuobjdump is None:
        _skip("cuobjdump is not installed on this host")

    with tempfile.TemporaryDirectory(prefix="kv_codec_cubin_audit_") as tmp_dir:
        tmp = Path(tmp_dir)
        for arch in TARGET_ARCHS:
            cubin = tmp / f"kv_codec_{arch}.cubin"
            proc = subprocess.run(
                [
                    nvcc,
                    "-O3",
                    "--cubin",
                    f"-arch={arch}",
                    "-Werror",
                    "all-warnings",
                    "-Xptxas",
                    "-v,-Werror",
                    "-o",
                    str(cubin),
                    str(KV_CODEC_CU),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            combined = proc.stdout + proc.stderr
            spill_lines = [
                line.strip()
                for line in combined.splitlines()
                if "spill stores" in line
                and "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
                not in line
            ]
            assert spill_lines == [], f"{arch} reported register spills: {spill_lines}"

            elf = subprocess.run(
                [readelf, "-sW", str(cubin)],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            globals_defined = [
                line
                for line in elf.splitlines()
                if len(line.split()) >= 8
                and line.split()[3] == "OBJECT"
                and line.split()[6] != "UND"
            ]
            assert globals_defined == [], (
                f"{arch} cubin declared ELF globals: {globals_defined}"
            )

            if arch == "sm_120a":
                sass = subprocess.run(
                    [cuobjdump, "--dump-sass", str(cubin)],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
                for kernel in EXPECTED_KERNELS:
                    assert f"Function : {kernel}" in sass, (
                        f"missing SASS entry for {kernel}"
                    )
                assert "LDG.E.128" in sass, (
                    "expected 128-bit coalesced LDG.E.128 in SM120a SASS"
                )
                assert "STG.E.128" in sass, (
                    "expected 128-bit coalesced STG.E.128 in SM120a SASS"
                )


def test_kv_codec_gpu_cpp17_asan_ubsan_differential_oracle() -> None:
    gxx = shutil.which("g++")
    if gxx is None:
        _skip("g++ is not installed on this host")
    with tempfile.TemporaryDirectory(prefix="kv_codec_oracle_") as tmp_dir:
        tmp = Path(tmp_dir)
        src = tmp / "oracle.cpp"
        exe = tmp / "oracle"
        src.write_text(_ORACLE_CPP, encoding="utf-8")
        subprocess.run(
            [
                gxx,
                "-O2",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsanitize=address,undefined",
                "-fno-sanitize-recover=all",
                "-fno-omit-frame-pointer",
                "-o",
                str(exe),
                str(src),
                "-lm",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    tests = (
        test_kv_codec_gpu_source_exports_all_21_kernels,
        test_kv_codec_gpu_multiarch_cubin_zero_spills_zero_elf_globals,
        test_kv_codec_gpu_cpp17_asan_ubsan_differential_oracle,
    )
    passed = 0
    skipped = 0
    for fn in tests:
        try:
            fn()
            passed += 1
        except unittest.SkipTest as exc:
            skipped += 1
            print(f"SKIP {fn.__name__}: {exc}")
    print(
        f"test_kv_codec_gpu_kernels_cpu: {passed}/{len(tests)} PASSED ({skipped} SKIPPED)"
    )
