// SPDX-License-Identifier: Apache-2.0
//
// Pure-CUDA GPU kernels for lossless GKV1/v2 KV-cache checkpoint packets (VRAM <-> DRAM):
// - Pure CUDA driver-API cubin with zero external runtime libraries beyond libcuda.so.1.
// - Bit-exact 64-pivot low-rank float32 predictor for 128x128 recurrent state matrices
//   (256-thread swizzled 64 KiB shared memory, 1 CTA per matrix, IEEE-754 parity with cpu.cpp)
// - 4-lane aligned-u32 branchless residual low-bit pack/unpack with bounds & zero-pad validation
// - Byte-lane shuffle (width 2, 4, 20, 32) and compound page value/scale split-shuffle
// - 32-way warp-interleaved 12-bit static rANS entropy coder (64 KiB chunks, RLE + sparse/dense tables)
// - Parallel GF(2)-combined Slicing-by-4 IEEE 802.3 CRC32 (bit-exact with crc32fast)
// - On-GPU packet header/directory assembly and chunk/lane compaction (eliminates intermediate host syncs)
//
// Compiled by Ignition at model core export via `nvcc --cubin` for the target SM architecture,
// embedded as a standalone cubin module in the exported core, and loaded lazily via `cuModuleLoadData`
// only when `--lossless-kv-compression gpu` is enabled (honors `CUDA_DISABLE_JIT=1`).

#include <stdint.h>
#include <stddef.h>

using U = uint32_t;
using B = uint8_t;

static constexpr int MAT_ELEMS = 16384;
static constexpr int PIVOTS = 64;
static constexpr int MAX_LANE_U32S = 3968;
static constexpr int LANE_STRIDE = MAX_LANE_U32S + 2;

static constexpr U GKV1_MAGIC = 0x31564B47u; // "GKV1" LE
static constexpr U GKV1_VERSION = 2u;
static constexpr U RAW_FLAG = 1u << 31;
static constexpr int HEADER_BYTES = 24;

static constexpr int RANS_LANES = 32;
static constexpr int RANS_PROB_BITS = 12;
static constexpr int RANS_PROB_SCALE = 1 << RANS_PROB_BITS; // 4096
static constexpr U RANS_L = 1u << 16;                       // 65536
static constexpr int RANS_HDR_RESERVE = 640;
static constexpr int RANS_LANE_CAP_U16 = 1152;              // 2304 B/lane (>112.5% of 2 KiB lane)
static constexpr int RANS_LANE_CAP_BYTES = RANS_LANE_CAP_U16 * 2;
static constexpr int RANS_SLOT_STRIDE = RANS_HDR_RESERVE + RANS_LANES * RANS_LANE_CAP_BYTES; // 74368 B

static constexpr int CRC_BLOCKS = 256;
static_assert(CRC_BLOCKS == 256, "CRC32 stage1/finish assume 256 blocks");

__device__ __forceinline__ int swiz(int i, int j) {
    return i * 128 + (j ^ (i & 31));
}
__device__ __forceinline__ U bounded_u(U w) {
    U e = (w >> 23) & 255u;
    return (e >= 77u && e <= 177u) ? w : 0u;
}
__device__ __forceinline__ U order_u(U w) {
    return w ^ ((0u - (w >> 31)) | 0x80000000u);
}
__device__ __forceinline__ U residual_u(U w, U p) {
    U d = order_u(w) - order_u(p);
    return (d << 1) ^ (0u - (d >> 31));
}
__device__ __forceinline__ U restore_u(U z, U p) {
    U b = order_u(p) + ((z >> 1) ^ (0u - (z & 1u)));
    return b ^ (((b >> 31) - 1u) | 0x80000000u);
}

static __device__ __forceinline__ uint16_t load_u16_le(const B *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}
static __device__ __forceinline__ void store_u16_le(B *p, uint16_t v) {
    p[0] = (B)(v & 0xFFu);
    p[1] = (B)(v >> 8);
}
static __device__ __forceinline__ U load_u32_le(const B *p) {
    return (U)p[0] | ((U)p[1] << 8) | ((U)p[2] << 16) | ((U)p[3] << 24);
}
static __device__ __forceinline__ void store_u32_le(B *p, U v) {
    p[0] = (B)(v & 0xFFu);
    p[1] = (B)((v >> 8) & 0xFFu);
    p[2] = (B)((v >> 16) & 0xFFu);
    p[3] = (B)((v >> 24) & 0xFFu);
}

// Exact Alverson/Granlund-Montgomery unsigned 32-bit division for d in [1, 2^32 - 1].
struct FastDivU32 {
    U d;
    U m;
    U sh;
};

static __device__ __forceinline__ void prep_div_u32(U d, U &m_out, U &sh_out) {
    if (d <= 1u) {
        m_out = 0u;
        sh_out = 0u;
        return;
    }
    U l = 32u - (U)__clz(d - 1u); // 2^(l-1) < d <= 2^l, l in [1, 31]
    uint64_t num = ((1ull << l) - (uint64_t)d) << 32;
    m_out = (U)(num / (uint64_t)d) + 1u;
    sh_out = l;
}

static __device__ __forceinline__ U div_u32_fast(U x, U m, U sh) {
    if (sh == 0u) return x;
    U t = __umulhi(x, m);
    return (t + ((x - t) >> 1)) >> (sh - 1u);
}

static __device__ __forceinline__ FastDivU32 make_fast_div_u32(U d) {
    FastDivU32 fd;
    fd.d = d;
    if (d <= 1u) {
        fd.m = 0u;
        fd.sh = 0u;
    } else if (d > 0x80000000u) {
        fd.m = 0u;
        fd.sh = 32u;
    } else {
        prep_div_u32(d, fd.m, fd.sh);
    }
    return fd;
}

static __device__ __forceinline__ U fast_div_u32(U x, const FastDivU32 &fd) {
    if (fd.sh == 0u) return x;
    if (fd.sh == 32u) return (x >= fd.d) ? 1u : 0u;
    U t = __umulhi(x, fd.m);
    return (t + ((x - t) >> 1)) >> (fd.sh - 1u);
}

template <U FixedBlock = 0u>
static __device__ __forceinline__ void copy_span_cta(B *dst, const B *src, size_t len) {
    if (len == 0) return;
    U tid = threadIdx.x;
    U bdim = (FixedBlock > 0u) ? FixedBlock : blockDim.x;
    if ((((uintptr_t)dst | (uintptr_t)src) & 15u) == 0u) {
        size_t n16 = len >> 4;
        uint4 *d4 = reinterpret_cast<uint4 *>(dst);
        const uint4 *s4 = reinterpret_cast<const uint4 *>(src);
        #pragma unroll 1
        for (size_t i = tid; i < n16; i += bdim) {
            d4[i] = s4[i];
        }
        size_t tail = n16 << 4;
        #pragma unroll 1
        for (size_t i = tail + tid; i < len; i += bdim) {
            dst[i] = src[i];
        }
        return;
    }
    if ((((uintptr_t)dst | (uintptr_t)src) & 3u) == 0u) {
        size_t nw = len >> 2;
        U *dw = reinterpret_cast<U *>(dst);
        const U *sw = reinterpret_cast<const U *>(src);
        #pragma unroll 1
        for (size_t i = tid; i < nw; i += bdim) {
            dw[i] = sw[i];
        }
        size_t tail = nw << 2;
        #pragma unroll 1
        for (size_t i = tail + tid; i < len; i += bdim) {
            dst[i] = src[i];
        }
        return;
    }
    if (len < 16u) {
        #pragma unroll 1
        for (U i = tid; i < (U)len; i += bdim) {
            dst[i] = src[i];
        }
        return;
    }
    U lead = (4u - (U)((uintptr_t)dst & 3u)) & 3u;
    U src_off = (U)((uintptr_t)(src + lead) & 3u);
    if (src_off == 0u) {
        #pragma unroll 1
        for (U i = tid; i < lead; i += bdim) {
            dst[i] = src[i];
        }
        B *da = dst + lead;
        const B *sa = src + lead;
        size_t rem = len - (size_t)lead;
        size_t nw = rem >> 2;
        U *dw = reinterpret_cast<U *>(da);
        const U *sw = reinterpret_cast<const U *>(sa);
        #pragma unroll 1
        for (size_t i = tid; i < nw; i += bdim) {
            dw[i] = sw[i];
        }
        size_t tail = nw << 2;
        #pragma unroll 1
        for (size_t i = tail + tid; i < rem; i += bdim) {
            da[i] = sa[i];
        }
        return;
    }
    if (lead < src_off) {
        lead += 4u;
    }
    #pragma unroll 1
    for (U i = tid; i < lead; i += bdim) {
        dst[i] = src[i];
    }
    size_t min_need = (size_t)lead + 8u - (size_t)src_off;
    size_t nw = (len >= min_need) ? ((len - (size_t)lead + (size_t)src_off - 4u) >> 2) : 0u;
    U *dw = reinterpret_cast<U *>(dst + lead);
    const U *sw = reinterpret_cast<const U *>(src + lead - src_off);
    U shift_bits = src_off << 3;
    #pragma unroll 1
    for (size_t i = tid; i < nw; i += bdim) {
        dw[i] = __funnelshift_rc(sw[i], sw[i + 1u], shift_bits);
    }
    size_t tail = (size_t)lead + (nw << 2);
    #pragma unroll 1
    for (size_t i = tail + tid; i < len; i += bdim) {
        dst[i] = src[i];
    }
}

template <U FixedBlock = 0u>
static __device__ __forceinline__ void fill_byte_cta(B *dst, B sym, size_t len) {
    U tid = threadIdx.x;
    U bdim = (FixedBlock > 0u) ? FixedBlock : blockDim.x;
    if (len < 32u) {
        #pragma unroll 1
        for (U i = tid; i < (U)len; i += bdim) {
            dst[i] = sym;
        }
        return;
    }
    U lead = (16u - (U)((uintptr_t)dst & 15u)) & 15u;
    #pragma unroll 1
    for (U i = tid; i < lead; i += bdim) {
        dst[i] = sym;
    }
    B *aligned = dst + lead;
    size_t rem = len - (size_t)lead;
    U w = (U)sym * 0x01010101u;
    uint4 v4 = make_uint4(w, w, w, w);
    size_t n16 = rem >> 4;
    uint4 *d4 = reinterpret_cast<uint4 *>(aligned);
    #pragma unroll 1
    for (size_t i = tid; i < n16; i += bdim) {
        d4[i] = v4;
    }
    size_t tail = n16 << 4;
    #pragma unroll 1
    for (size_t i = tail + tid; i < rem; i += bdim) {
        aligned[i] = sym;
    }
}

// =========================================================================
// 1. 64-pivot low-rank float32 128x128 matrix predictor & 4-lane bit-packer
// =========================================================================

template <bool Decode>
__device__ __forceinline__ void predict_f32_128_impl(
    B *raw_base,
    const uint64_t *mat_offs,
    U *z_mats,
    int num_mats
) {
    int m = blockIdx.x;
    if (m >= num_mats) return;
    int tid = threadIdx.x; // 0..255
    int j = tid & 127;
    int half = tid >> 7;

    extern __shared__ float p[]; // 128 * 128 floats = 65536 B
    U *p_u = reinterpret_cast<U *>(p);
    __shared__ float v_sh[128];
    __shared__ float u_sh[128];
    __shared__ uint8_t done_k_sh[128];
    __shared__ int32_t warp_mag[4];
    __shared__ int32_t warp_idx[4];
    __shared__ U warp_val_bits[4];

    U *raw = reinterpret_cast<U *>(raw_base + mat_offs[m]);
    U *z = z_mats + (size_t)m * MAT_ELEMS;
    bool raw_align16 = (((uintptr_t)raw & 15u) == 0u);

    uint4 *p4 = reinterpret_cast<uint4 *>(p);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll 4
    for (int idx4 = tid; idx4 < 4096; idx4 += 256) {
        p4[idx4] = zero4;
    }
    bool is_done = false;
    if constexpr (Decode) {
        if (half == 0) done_k_sh[j] = 255u;
    }
    __syncthreads();

    for (int k = 0; k < PIVOTS; ++k) {
        // Stage 8-row slices of `raw` coalesced into the retired top 8 rows of `p` for k >= 8.
        if constexpr (!Decode) {
            if (k >= 8 && (k & 7) == 0) {
                int col = tid >> 1;
                int r4 = (tid & 1) << 2;
                const U *rp = raw + col * 128 + k + r4;
                if (raw_align16) {
                    uint4 vals = *reinterpret_cast<const uint4 *>(rp);
                    p_u[swiz(r4 + 0, col)] = vals.x;
                    p_u[swiz(r4 + 1, col)] = vals.y;
                    p_u[swiz(r4 + 2, col)] = vals.z;
                    p_u[swiz(r4 + 3, col)] = vals.w;
                } else {
                    p_u[swiz(r4 + 0, col)] = rp[0];
                    p_u[swiz(r4 + 1, col)] = rp[1];
                    p_u[swiz(r4 + 2, col)] = rp[2];
                    p_u[swiz(r4 + 3, col)] = rp[3];
                }
                __syncthreads();
            }
        }

        if (half == 0) {
            int32_t my_mag = -1;
            U my_dv = 0u;
            if (!is_done) {
                U pred = bounded_u(__float_as_uint(p[swiz(k, j)]));
                U w;
                if constexpr (Decode) {
                    w = restore_u(z[k * 128 + j], pred);
                    if (k < 8) {
                        raw[j * 128 + k] = w;
                    } else {
                        p_u[swiz(k & 7, j)] = w;
                    }
                } else {
                    w = (k < 8) ? raw[j * 128 + k] : p_u[swiz(k & 7, j)];
                    z[k * 128 + j] = residual_u(w, pred);
                }
                U obs = bounded_u(w);
                float diff = __fsub_rn(__uint_as_float(obs), __uint_as_float(pred));
                U dv = bounded_u(__float_as_uint(diff));
                v_sh[j] = __uint_as_float(dv);
                my_dv = dv;
                my_mag = (int32_t)(dv & 0x7fffffffu);
            } else {
                v_sh[j] = 0.0f;
            }
            int32_t best_m = my_mag, best_i = j;
            U best_v = my_dv;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                int32_t om = __shfl_down_sync(0xffffffffu, best_m, off);
                int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
                U ov = __shfl_down_sync(0xffffffffu, best_v, off);
                if (om > best_m || (om == best_m && oi < best_i)) {
                    best_m = om;
                    best_i = oi;
                    best_v = ov;
                }
            }
            if ((j & 31) == 0) {
                warp_mag[j >> 5] = best_m;
                warp_idx[j >> 5] = best_i;
                warp_val_bits[j >> 5] = best_v;
            }
        }
        __syncthreads();

        int32_t bm = warp_mag[0], bi = warp_idx[0];
        U pb = warp_val_bits[0];
        #pragma unroll
        for (int w_i = 1; w_i < 4; ++w_i) {
            int32_t wm = warp_mag[w_i];
            int32_t wi = warp_idx[w_i];
            U wv = warp_val_bits[w_i];
            if (wm > bm || (wm == bm && wi < bi)) {
                bm = wm;
                bi = wi;
                pb = wv;
            }
        }
        int c = bi;
        float pv = __uint_as_float(pb);
        if (j == c) {
            is_done = true;
            if constexpr (Decode) {
                if (half == 0) done_k_sh[c] = (uint8_t)k;
            }
        }

        if (half == 0 && j > k) {
            U pred = bounded_u(__float_as_uint(p[swiz(j, c)]));
            U w;
            if constexpr (Decode) {
                w = restore_u(z[j * 128 + c], pred);
                raw[c * 128 + j] = w;
            } else {
                w = raw[c * 128 + j];
                z[j * 128 + c] = residual_u(w, pred);
            }
            if (pb != 0u) {
                U obs = bounded_u(w);
                float diff = __fsub_rn(__uint_as_float(obs), __uint_as_float(pred));
                U delta = bounded_u(__float_as_uint(diff));
                u_sh[j] = __uint_as_float(bounded_u(__float_as_uint(__fdiv_rn(__uint_as_float(delta), pv))));
            }
        }

        if (pb != 0u) {
            __syncthreads();
            if (!is_done) {
                float vj = v_sh[j];
                #pragma unroll 4
                for (int i = k + 1 + half; i < 128; i += 2) {
                    int idx = swiz(i, j);
                    p[idx] = __fmaf_rn(u_sh[i], vj, p[idx]);
                }
            }
        }
        __syncthreads();

        if constexpr (Decode) {
            if (k >= 8 && (k & 7) == 7) {
                int k0 = k - 7;
                int col = tid >> 1;
                int r4 = (tid & 1) << 2;
                int dk = (int)done_k_sh[col];
                int row_start = k0 + r4;
                if (dk >= row_start + 3) {
                    U *rp = raw + col * 128 + row_start;
                    U v0 = p_u[swiz(r4 + 0, col)];
                    U v1 = p_u[swiz(r4 + 1, col)];
                    U v2 = p_u[swiz(r4 + 2, col)];
                    U v3 = p_u[swiz(r4 + 3, col)];
                    if (raw_align16) {
                        *reinterpret_cast<uint4 *>(rp) = make_uint4(v0, v1, v2, v3);
                    } else {
                        rp[0] = v0;
                        rp[1] = v1;
                        rp[2] = v2;
                        rp[3] = v3;
                    }
                } else if (dk >= row_start) {
                    U *rp = raw + col * 128 + row_start;
                    int lim = dk - row_start;
                    for (int t = 0; t <= lim; ++t) {
                        rp[t] = p_u[swiz(r4 + t, col)];
                    }
                }
                __syncthreads();
            }
        }
    }

    // Coalesced 32 KiB tail (rows 64..127) staged through the retired top 64 rows of `p`.
    if constexpr (!Decode) {
        int col0 = tid >> 4;
        int r4 = (tid & 15) << 2;
        for (int col = col0; col < 128; col += 16) {
            const U *rp = raw + col * 128 + PIVOTS + r4;
            if (raw_align16) {
                uint4 vals = *reinterpret_cast<const uint4 *>(rp);
                p_u[swiz(r4 + 0, col)] = vals.x;
                p_u[swiz(r4 + 1, col)] = vals.y;
                p_u[swiz(r4 + 2, col)] = vals.z;
                p_u[swiz(r4 + 3, col)] = vals.w;
            } else {
                p_u[swiz(r4 + 0, col)] = rp[0];
                p_u[swiz(r4 + 1, col)] = rp[1];
                p_u[swiz(r4 + 2, col)] = rp[2];
                p_u[swiz(r4 + 3, col)] = rp[3];
            }
        }
        __syncthreads();
        if (!is_done) {
            #pragma unroll 4
            for (int i = PIVOTS + half; i < 128; i += 2) {
                U pred = bounded_u(__float_as_uint(p[swiz(i, j)]));
                z[i * 128 + j] = residual_u(p_u[swiz(i - PIVOTS, j)], pred);
            }
        }
    } else {
        if (!is_done) {
            #pragma unroll 4
            for (int i = PIVOTS + half; i < 128; i += 2) {
                U pred = bounded_u(__float_as_uint(p[swiz(i, j)]));
                p_u[swiz(i - PIVOTS, j)] = restore_u(z[i * 128 + j], pred);
            }
        }
        __syncthreads();
        int col0 = tid >> 4;
        int r4 = (tid & 15) << 2;
        for (int col = col0; col < 128; col += 16) {
            if (done_k_sh[col] == 255u) {
                U *rp = raw + col * 128 + PIVOTS + r4;
                U v0 = p_u[swiz(r4 + 0, col)];
                U v1 = p_u[swiz(r4 + 1, col)];
                U v2 = p_u[swiz(r4 + 2, col)];
                U v3 = p_u[swiz(r4 + 3, col)];
                if (raw_align16) {
                    *reinterpret_cast<uint4 *>(rp) = make_uint4(v0, v1, v2, v3);
                } else {
                    rp[0] = v0;
                    rp[1] = v1;
                    rp[2] = v2;
                    rp[3] = v3;
                }
            }
        }
    }
}

// =========================================================================
// 2. Parallel IEEE 802.3 CRC32 helpers (Slicing-by-4 + GF(2) combine, bit-exact)
// =========================================================================

// Compute IEEE 802.3 CRC32 lookup entries and GF(2) byte-shift matrices M(2^k)
// in shared memory so the standalone cubin declares zero ELF global/constant symbols.
static __device__ __forceinline__ U crc32_byte_entry(U b) {
    U c = b;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        U mask = 0u - (c & 1u);
        // Prevent NVVM/LLVM CRC table synthesis (CUDA 13+) from emitting
        // .nv.global.init `_$_crctable` symbols into this standalone cubin.
        asm("" : "+r"(mask));
        c = (c >> 1) ^ (0xEDB88320u & mask);
    }
    return c;
}

static __device__ __forceinline__ U gf2_matrix_times(const U *mat, U vec) {
    U sum = 0u;
    #pragma unroll 4
    for (int i = 0; i < 32; ++i) {
        sum ^= ((vec >> i) & 1u) ? mat[i] : 0u;
    }
    return sum;
}

static __device__ __forceinline__ void init_gf2_pow_sh(U gf2_pow[][32], int levels, int tid) {
    if (tid < 32) {
        gf2_pow[0][tid] = (tid < 8) ? crc32_byte_entry(1u << tid) : (1u << (tid - 8));
        __syncwarp();
        for (int k = 1; k < levels; ++k) {
            gf2_pow[k][tid] = gf2_matrix_times(gf2_pow[k - 1], gf2_pow[k - 1][tid]);
            __syncwarp();
        }
    }
}

static __device__ __forceinline__ U crc32_combine_dev(
    const U gf2_pow[][32], int levels, U crc1, U crc2, uint64_t len2
) {
    int bit = 0;
    while (len2 && bit < levels) {
        if (len2 & 1ull) crc1 = gf2_matrix_times(gf2_pow[bit], crc1);
        len2 >>= 1;
        bit++;
    }
    return crc1 ^ crc2;
}

static __device__ __forceinline__ U crc32_slice4_step(const U crc_tab[4][256], U c, U w) {
    U x = c ^ w;
    return crc_tab[3][x & 0xFFu]
         ^ crc_tab[2][(x >> 8) & 0xFFu]
         ^ crc_tab[1][(x >> 16) & 0xFFu]
         ^ crc_tab[0][x >> 24];
}

static __device__ __forceinline__ int crc_batch_swiz(int row, int col) {
    return (row << 4) | (col ^ ((row >> 1) & 15));
}

static __device__ __forceinline__ int crc_stage1_swiz(int row, int col) {
    return (row << 5) | (col ^ (row & 31));
}

extern "C" {

__global__ void kv_predict_f32_128_enc(
    const B *raw_base,
    const uint64_t *mat_offs,
    U *z_mats,
    int num_mats
) {
    predict_f32_128_impl<false>(const_cast<B *>(raw_base), mat_offs, z_mats, num_mats);
}

__global__ void kv_predict_f32_128_dec(
    B *raw_base,
    const uint64_t *mat_offs,
    const U *z_mats,
    int num_mats,
    const U *err_flag
) {
    if (*err_flag != 0u) return;
    predict_f32_128_impl<true>(raw_base, mat_offs, const_cast<U *>(z_mats), num_mats);
}

__global__ void kv_pack_4lane_gpu(
    const U *z_mats,
    B *widths_out,
    U *low_padded_out,
    uint16_t *lane_u32s_out,
    int num_mats
) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int m = gid >> 2;
    int l = gid & 3;
    if (m >= num_mats) return;

    const U *z = z_mats + (size_t)m * MAT_ELEMS;
    B *w_out = widths_out + (size_t)m * MAT_ELEMS;
    U *dst = low_padded_out + ((size_t)m * 4 + l) * LANE_STRIDE;

    uint64_t acc = 0;
    unsigned bits = 0;
    U *p = dst;
    bool dst_align8 = (((uintptr_t)dst & 7u) == 0u);
    U buf_lo = 0u;
    bool has_lo = false;

    auto emit_word = [&](U word) {
        if (dst_align8) {
            if (!has_lo) {
                buf_lo = word;
                has_lo = true;
            } else {
                *reinterpret_cast<uint2 *>(p) = make_uint2(buf_lo, word);
                p += 2;
                has_lo = false;
            }
        } else {
            *p++ = word;
        }
    };

    auto push_val = [&](U v) -> unsigned {
        unsigned w = v ? (32u - __clz(v)) : 0u;
        unsigned low = w - (w != 0u);
        acc |= (uint64_t)(v & ((1u << low) - 1u)) << bits;
        bits += low;
        if (bits >= 32u) {
            emit_word((U)acc);
            acc >>= 32;
            bits -= 32u;
        }
        return w;
    };

    bool quad_ok = (blockDim.x >= 4u && ((blockDim.x & 3u) == 0u) && (((uintptr_t)w_out & 3u) == 0u));
    if (quad_ok) {
        unsigned active_mask = __activemask();
        U *w_out_u32 = reinterpret_cast<U *>(w_out);
        int row_off = ((l & 1) << 1) | (l >> 1);
        for (int i = 0; i < MAT_ELEMS; i += 16) {
            unsigned w0 = push_val(z[i + l]);
            unsigned w1 = push_val(z[i + 4 + l]);
            unsigned w2 = push_val(z[i + 8 + l]);
            unsigned w3 = push_val(z[i + 12 + l]);
            U packed_my = w0 | (w1 << 8) | (w2 << 16) | (w3 << 24);
            U p1 = __shfl_xor_sync(active_mask, packed_my, 1);
            U a = (l & 1) ? __byte_perm(p1, packed_my, 0x7362u)
                          : __byte_perm(packed_my, p1, 0x5140u);
            U q = __shfl_xor_sync(active_mask, a, 2);
            U row_val = (l & 2) ? __byte_perm(q, a, 0x7632u)
                                : __byte_perm(a, q, 0x5410u);
            w_out_u32[(i >> 2) + row_off] = row_val;
        }
    } else {
        for (int i = l; i < MAT_ELEMS; i += 4) {
            w_out[i] = (B)push_val(z[i]);
        }
    }

    if (bits) emit_word((U)acc);
    if (has_lo) *p++ = buf_lo;
    lane_u32s_out[m * 4 + l] = (uint16_t)(p - dst);
}

// Bounds-checked 4-lane unpack directly from the compacted low-bit byte buffer.
// Sets *err_flag = 1 if any width > 32, bit count disagrees with lane_u32s, or trailing pad bits are non-zero.
__global__ void kv_unpack_4lane_gpu(
    U *z_mats,
    const B *widths_in,
    const B *low_compact_in,
    const U *lane_byte_offsets,
    const uint16_t *lane_u32s_in,
    int num_mats,
    U *err_flag
) {
    if (*err_flag != 0u) return;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int m = gid >> 2;
    int l = gid & 3;
    if (m >= num_mats) return;

    int lane_id = m * 4 + l;
    size_t nwords = lane_u32s_in[lane_id];
    const B *src_b = low_compact_in + lane_byte_offsets[lane_id];
    U align = (U)((uintptr_t)src_b & 3u);
    const U *src_u = (align == 0u) ? reinterpret_cast<const U *>(src_b) : nullptr;
    const U *src_unaligned_u = (align != 0u) ? reinterpret_cast<const U *>(src_b + (4u - align)) : nullptr;
    U shift_bits = align << 3;
    U prev_u = 0u;
    size_t next_wi = 0;

    auto read_next_word = [&]() -> U {
        size_t wi = next_wi++;
        if (align == 0u) {
            return src_u[wi];
        }
        if (wi == 0u) {
            if (nwords >= 2u) {
                prev_u = src_unaligned_u[0];
            }
            return load_u32_le(src_b);
        }
        if (wi + 1u < nwords) {
            U cur_u = src_unaligned_u[wi];
            U out = __funnelshift_rc(prev_u, cur_u, shift_bits);
            prev_u = cur_u;
            return out;
        }
        return load_u32_le(src_b + wi * 4u);
    };

    U *z = z_mats + (size_t)m * MAT_ELEMS;
    const B *w_in = widths_in + (size_t)m * MAT_ELEMS;

    uint64_t buf = 0ull;
    unsigned avail = 0u;
    bool bad = (nwords > (size_t)MAX_LANE_U32S);

    auto decode_elem = [&](int idx, unsigned w) {
        if (bad) return;
        if (w > 32u) {
            bad = true;
            return;
        }
        if (w == 0u) {
            z[idx] = 0u;
            return;
        }
        unsigned low = w - 1u;
        if (avail < low) {
            if (next_wi >= nwords) {
                bad = true;
                return;
            }
            buf |= (uint64_t)read_next_word() << avail;
            avail += 32u;
        }
        U hi = 1u << low;
        z[idx] = hi | ((U)buf & (hi - 1u));
        buf >>= low;
        avail -= low;
    };

    bool quad_ok = (blockDim.x >= 4u && ((blockDim.x & 3u) == 0u) && (((uintptr_t)w_in & 3u) == 0u));
    if (quad_ok) {
        unsigned active_mask = __activemask();
        const U *w_in_u32 = reinterpret_cast<const U *>(w_in);
        int row_off = ((l & 1) << 1) | (l >> 1);
        for (int i = 0; i < MAT_ELEMS; i += 16) {
            U row_val = w_in_u32[(i >> 2) + row_off];
            // Inverse 4x4 byte transpose: each lane receives (w[i+l], w[i+4+l], w[i+8+l], w[i+12+l]).
            U q = __shfl_xor_sync(active_mask, row_val, 2);
            U a = (l & 2) ? __byte_perm(q, row_val, 0x7632u)
                          : __byte_perm(row_val, q, 0x5410u);
            U p1 = __shfl_xor_sync(active_mask, a, 1);
            U packed_my = (l & 1) ? __byte_perm(p1, a, 0x7531u)
                                  : __byte_perm(a, p1, 0x6420u);
            decode_elem(i + l, packed_my & 0xFFu);
            decode_elem(i + 4 + l, (packed_my >> 8) & 0xFFu);
            decode_elem(i + 8 + l, (packed_my >> 16) & 0xFFu);
            decode_elem(i + 12 + l, packed_my >> 24);
        }
    } else {
        for (int i = l; i < MAT_ELEMS; i += 4) {
            decode_elem(i, w_in[i]);
            if (bad) break;
        }
    }

    if (bad || next_wi != nwords || buf != 0ull) {
        atomicOr(err_flag, 1u);
    }
}

static __device__ __forceinline__ void byte_shuffle_w2_cta(B *dst, const B *src, size_t len, int decode) {
    U tid = threadIdx.x;
    U bdim = blockDim.x;
    size_t elems = len >> 1;
    if (!decode) {
        if ((((uintptr_t)src | (uintptr_t)dst | (uintptr_t)(dst + elems)) & 3u) == 0u && elems <= 0xFFFFFFFFull) {
            U n4 = (U)(elems >> 2);
            const U *sw = reinterpret_cast<const U *>(src);
            U *d_ev = reinterpret_cast<U *>(dst);
            U *d_od = reinterpret_cast<U *>(dst + elems);
            for (U i = tid; i < n4; i += bdim) {
                U w0 = sw[i * 2u];
                U w1 = sw[i * 2u + 1u];
                d_ev[i] = __byte_perm(w0, w1, 0x6420u);
                d_od[i] = __byte_perm(w0, w1, 0x7531u);
            }
            for (size_t i = ((size_t)n4 << 2) + (size_t)tid; i < elems; i += bdim) {
                dst[i] = src[i * 2u];
                dst[elems + i] = src[i * 2u + 1u];
            }
        } else {
            for (size_t i = tid; i < elems; i += bdim) {
                dst[i] = src[i * 2u];
                dst[elems + i] = src[i * 2u + 1u];
            }
        }
    } else {
        if ((((uintptr_t)src | (uintptr_t)(src + elems) | (uintptr_t)dst) & 3u) == 0u && elems <= 0xFFFFFFFFull) {
            U n4 = (U)(elems >> 2);
            const U *s_ev = reinterpret_cast<const U *>(src);
            const U *s_od = reinterpret_cast<const U *>(src + elems);
            U *dw = reinterpret_cast<U *>(dst);
            for (U i = tid; i < n4; i += bdim) {
                U ev = s_ev[i];
                U od = s_od[i];
                dw[i * 2u] = __byte_perm(ev, od, 0x5140u);
                dw[i * 2u + 1u] = __byte_perm(ev, od, 0x7362u);
            }
            for (size_t i = ((size_t)n4 << 2) + (size_t)tid; i < elems; i += bdim) {
                dst[i * 2u] = src[i];
                dst[i * 2u + 1u] = src[elems + i];
            }
        } else {
            for (size_t i = tid; i < elems; i += bdim) {
                dst[i * 2u] = src[i];
                dst[i * 2u + 1u] = src[elems + i];
            }
        }
    }
}

static __device__ __forceinline__ void byte_shuffle_elem(
    B *dst, const B *src, size_t idx, size_t elems, U width, int decode
) {
    if (!decode) {
        size_t i = idx / width, lane = idx % width;
        dst[lane * elems + i] = src[idx];
    } else {
        size_t lane = idx / elems, i = idx % elems;
        dst[i * width + lane] = src[idx];
    }
}

static __device__ __forceinline__ void page_split_elem(
    B *dst,
    const B *src,
    size_t idx,
    size_t block,
    size_t rows,
    size_t cols,
    size_t stride,
    U scale_w,
    int planar,
    int decode
) {
    size_t b = idx / block;
    size_t off = idx % block;
    size_t nval = rows * cols;
    size_t sc_row = (block - nval) / rows;
    size_t ns = block - nval;
    size_t s_elems = scale_w > 0 ? (ns / scale_w) : 0;
    const B *sb = src + b * block;
    B *db = dst + b * block;
    if (!decode) {
        if (planar || sc_row == 0) {
            if (off < nval) {
                db[off] = sb[off];
            } else if (scale_w > 1) {
                size_t si = off - nval;
                size_t i = si / scale_w, lane = si % scale_w;
                db[nval + lane * s_elems + i] = sb[off];
            } else {
                db[off] = sb[off];
            }
        } else {
            size_t r = off / stride, c = off % stride;
            if (c < cols) {
                db[r * cols + c] = sb[off];
            } else {
                size_t si = r * sc_row + (c - cols);
                if (scale_w > 1) {
                    size_t i = si / scale_w, lane = si % scale_w;
                    db[nval + lane * s_elems + i] = sb[off];
                } else {
                    db[nval + si] = sb[off];
                }
            }
        }
    } else {
        if (planar || sc_row == 0) {
            if (off < nval) {
                db[off] = sb[off];
            } else if (scale_w > 1) {
                size_t si = off - nval;
                size_t lane = si / s_elems, i = si % s_elems;
                db[nval + i * scale_w + lane] = sb[off];
            } else {
                db[off] = sb[off];
            }
        } else {
            if (off < nval) {
                size_t r = off / cols, c = off % cols;
                db[r * stride + c] = sb[off];
            } else {
                size_t si = off - nval;
                size_t flat_s = si;
                if (scale_w > 1) {
                    size_t lane = si / s_elems, i = si % s_elems;
                    flat_s = i * scale_w + lane;
                }
                size_t r = flat_s / sc_row, sc = flat_s % sc_row;
                db[r * stride + cols + sc] = sb[off];
            }
        }
    }
}

__global__ void kv_byte_shuffle_gpu(B *dst, const B *src, size_t n, U width, int decode) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    if (width == 2u) {
        size_t elems = n >> 1;
        if (!decode) {
            dst[(idx & 1u) * elems + (idx >> 1)] = src[idx];
        } else {
            size_t lane = (idx >= elems) ? 1u : 0u;
            size_t i = idx - (lane ? elems : 0u);
            dst[(i << 1) + lane] = src[idx];
        }
        return;
    }
    if (width == 4u) {
        size_t elems = n >> 2;
        if (!decode) {
            dst[(idx & 3u) * elems + (idx >> 2)] = src[idx];
        } else {
            size_t half = elems << 1;
            size_t lane = 0u;
            size_t i = idx;
            if (i >= half) {
                i -= half;
                lane = 2u;
            }
            if (i >= elems) {
                i -= elems;
                lane += 1u;
            }
            dst[(i << 2) + lane] = src[idx];
        }
        return;
    }
    if (n <= 0xFFFFFFFFull) {
        U n32 = (U)n;
        U idx32 = (U)idx;
        U elems32 = n32 / width;
        if (!decode) {
            U i = idx32 / width;
            U lane = idx32 - i * width;
            dst[(size_t)lane * (size_t)elems32 + (size_t)i] = src[idx32];
        } else {
            U lane = idx32 / elems32;
            U i = idx32 - lane * elems32;
            dst[(size_t)i * (size_t)width + (size_t)lane] = src[idx32];
        }
        return;
    }
    byte_shuffle_elem(dst, src, idx, n / width, width, decode);
}

__global__ void kv_page_split_gpu(
    B *dst,
    const B *src,
    size_t n,
    size_t block,
    size_t rows,
    size_t cols,
    size_t stride,
    U scale_w,
    int planar,
    int decode
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    if (n <= 0xFFFFFFFFull && block <= 0xFFFFFFFFull) {
        U idx32 = (U)idx;
        U blk32 = (U)block;
        U rows32 = (U)rows;
        U cols32 = (U)cols;
        U stride32 = (U)stride;
        U b = idx32 / blk32;
        U off = idx32 - b * blk32;
        U nval = rows32 * cols32;
        U ns = blk32 - nval;
        U sc_row = ns / rows32;
        U s_elems = scale_w > 0u ? (ns / scale_w) : 0u;
        const B *sb = src + (size_t)b * (size_t)blk32;
        B *db = dst + (size_t)b * (size_t)blk32;
        if (!decode) {
            if (planar || sc_row == 0u) {
                if (off < nval || scale_w <= 1u) {
                    db[off] = sb[off];
                } else {
                    U si = off - nval;
                    U i = si / scale_w;
                    U lane = si - i * scale_w;
                    db[nval + lane * s_elems + i] = sb[off];
                }
            } else {
                U r = off / stride32;
                U c = off - r * stride32;
                if (c < cols32) {
                    db[r * cols32 + c] = sb[off];
                } else {
                    U si = r * sc_row + (c - cols32);
                    if (scale_w > 1u) {
                        U i = si / scale_w;
                        U lane = si - i * scale_w;
                        db[nval + lane * s_elems + i] = sb[off];
                    } else {
                        db[nval + si] = sb[off];
                    }
                }
            }
        } else {
            if (planar || sc_row == 0u) {
                if (off < nval || scale_w <= 1u) {
                    db[off] = sb[off];
                } else {
                    U si = off - nval;
                    U lane = si / s_elems;
                    U i = si - lane * s_elems;
                    db[nval + i * scale_w + lane] = sb[off];
                }
            } else {
                if (off < nval) {
                    U r = off / cols32;
                    U c = off - r * cols32;
                    db[r * stride32 + c] = sb[off];
                } else {
                    U si = off - nval;
                    U flat_s = si;
                    if (scale_w > 1u) {
                        U lane = si / s_elems;
                        U i = si - lane * s_elems;
                        flat_s = i * scale_w + lane;
                    }
                    U r = flat_s / sc_row;
                    U sc = flat_s - r * sc_row;
                    db[r * stride32 + cols32 + sc] = sb[off];
                }
            }
        }
        return;
    }
    page_split_elem(dst, src, idx, block, rows, cols, stride, scale_w, planar, decode);
}

struct KvTransformDesc {
    uint64_t offset;
    uint64_t length;
    U kind; // 0 = Bytes, 1 = ByteShuffle(width=2), 2 = PageSplit
    U block;
    U rows;
    U cols;
    U stride;
    U scale_w;
    U planar;
    U pad;
};

// Batched device-to-device copy across arbitrary absolute device addresses (multi-plane span gather/scatter).
__global__ void kv_copy_batch_gpu(
    const uint64_t *dst_ptrs,
    const uint64_t *src_ptrs,
    const uint64_t *lens,
    int n
) {
    int idx = blockIdx.x;
    if (idx >= n) return;
    copy_span_cta(
        reinterpret_cast<B *>(dst_ptrs[idx]),
        reinterpret_cast<const B *>(src_ptrs[idx]),
        (size_t)lens[idx]
    );
}

// Batched device-to-device copy using pre-uploaded static offsets relative to `dst_base` and `src_base`.
__global__ void kv_copy_batch_rel_gpu(
    B *dst_base,
    const B *src_base,
    const uint64_t *dst_offs,
    const uint64_t *src_offs,
    const uint64_t *lens,
    int n
) {
    int idx = blockIdx.x;
    if (idx >= n) return;
    copy_span_cta(dst_base + dst_offs[idx], src_base + src_offs[idx], (size_t)lens[idx]);
}

// Multi-page strided relative batch copy (`grid = n_ops * batch`, `block = 128`).
__global__ void kv_copy_batch_rel_strided_gpu(
    B *dst_base,
    const B *src_base,
    const uint64_t *dst_offs,
    const uint64_t *src_offs,
    const uint64_t *lens,
    int n_ops,
    size_t dst_page_stride,
    size_t src_page_stride,
    int batch
) {
    int bid = blockIdx.x;
    int p = bid / n_ops;
    int op = bid - p * n_ops;
    if (p >= batch) return;
    copy_span_cta(
        dst_base + (size_t)p * dst_page_stride + dst_offs[op],
        src_base + (size_t)p * src_page_stride + src_offs[op],
        (size_t)lens[op]
    );
}

// Multi-page fused non-matrix transform (`grid = num_descs * batch`, `block = 256`).
__global__ void kv_transform_batch_gpu(
    B *dst_base,
    const B *src_base,
    const KvTransformDesc *descs,
    int num_descs,
    size_t page_stride,
    int batch,
    int decode
) {
    int bid = blockIdx.x;
    int p = bid / num_descs;
    int d = bid - p * num_descs;
    if (p >= batch) return;
    KvTransformDesc desc = descs[d];
    size_t base_off = (size_t)p * page_stride + (size_t)desc.offset;
    B *dst = dst_base + base_off;
    const B *src = src_base + base_off;
    size_t len = (size_t)desc.length;
    if (desc.kind == 0u) {
        copy_span_cta(dst, src, len);
    } else if (desc.kind == 1u) {
        byte_shuffle_w2_cta(dst, src, len, decode);
    } else if (len <= 0xFFFFFFFFull && desc.block > 0u && desc.rows > 0u) {
        U len32 = (U)len;
        U blk = desc.block;
        U rows = desc.rows;
        U cols = desc.cols;
        U stride = desc.stride;
        U scale_w = desc.scale_w;
        int planar = (int)desc.planar;
        U nval = rows * cols;
        U ns = blk - nval;
        U sc_row = ns / rows;
        U s_elems = scale_w > 0u ? (ns / scale_w) : 0u;
        U tid = threadIdx.x;
        U bdim = blockDim.x;

        // Planar or zero-scale-per-row blocks can copy values directly in 128-bit chunks.
        if ((planar || sc_row == 0u) && (len32 % blk) == 0u) {
            U nblocks = len32 / blk;
            if (scale_w <= 1u) {
                copy_span_cta(dst, src, len);
                return;
            }
            FastDivU32 div_sw = make_fast_div_u32(scale_w);
            FastDivU32 div_se = make_fast_div_u32(s_elems > 0u ? s_elems : 1u);
            for (U b = 0u; b < nblocks; ++b) {
                const B *sb = src + (size_t)b * (size_t)blk;
                B *db = dst + (size_t)b * (size_t)blk;
                copy_span_cta(db, sb, (size_t)nval);
                if (scale_w == 2u) {
                    byte_shuffle_w2_cta(db + nval, sb + nval, (size_t)ns, decode);
                } else if (!decode) {
                    for (U si = tid; si < ns; si += bdim) {
                        U i = fast_div_u32(si, div_sw);
                        U lane = si - i * scale_w;
                        db[nval + lane * s_elems + i] = sb[nval + si];
                    }
                } else {
                    for (U si = tid; si < ns; si += bdim) {
                        U lane = fast_div_u32(si, div_se);
                        U i = si - lane * s_elems;
                        db[nval + i * scale_w + lane] = sb[nval + si];
                    }
                }
            }
            return;
        }

        // General 32-bit fast-divided PageSplit path with only active-branch divisors live.
        FastDivU32 div_block = make_fast_div_u32(blk);
        if (!decode) {
            if (planar || sc_row == 0u) {
                FastDivU32 div_sw = make_fast_div_u32(scale_w > 0u ? scale_w : 1u);
                #pragma unroll 1
                for (U idx = tid; idx < len32; idx += bdim) {
                    U b = fast_div_u32(idx, div_block);
                    U off = idx - b * blk;
                    const B *sb = src + (size_t)b * (size_t)blk;
                    B *db = dst + (size_t)b * (size_t)blk;
                    if (off < nval || scale_w <= 1u) {
                        db[off] = sb[off];
                    } else {
                        U si = off - nval;
                        U i = fast_div_u32(si, div_sw);
                        U lane = si - i * scale_w;
                        db[nval + lane * s_elems + i] = sb[off];
                    }
                }
            } else {
                FastDivU32 div_stride = make_fast_div_u32(stride > 0u ? stride : 1u);
                FastDivU32 div_sw = make_fast_div_u32(scale_w > 0u ? scale_w : 1u);
                #pragma unroll 1
                for (U idx = tid; idx < len32; idx += bdim) {
                    U b = fast_div_u32(idx, div_block);
                    U off = idx - b * blk;
                    const B *sb = src + (size_t)b * (size_t)blk;
                    B *db = dst + (size_t)b * (size_t)blk;
                    U r = fast_div_u32(off, div_stride);
                    U c = off - r * stride;
                    if (c < cols) {
                        db[r * cols + c] = sb[off];
                    } else {
                        U si = r * sc_row + (c - cols);
                        if (scale_w > 1u) {
                            U i = fast_div_u32(si, div_sw);
                            U lane = si - i * scale_w;
                            db[nval + lane * s_elems + i] = sb[off];
                        } else {
                            db[nval + si] = sb[off];
                        }
                    }
                }
            }
        } else {
            if (planar || sc_row == 0u) {
                FastDivU32 div_se = make_fast_div_u32(s_elems > 0u ? s_elems : 1u);
                #pragma unroll 1
                for (U idx = tid; idx < len32; idx += bdim) {
                    U b = fast_div_u32(idx, div_block);
                    U off = idx - b * blk;
                    const B *sb = src + (size_t)b * (size_t)blk;
                    B *db = dst + (size_t)b * (size_t)blk;
                    if (off < nval || scale_w <= 1u) {
                        db[off] = sb[off];
                    } else {
                        U si = off - nval;
                        U lane = fast_div_u32(si, div_se);
                        U i = si - lane * s_elems;
                        db[nval + i * scale_w + lane] = sb[off];
                    }
                }
            } else {
                FastDivU32 div_cols = make_fast_div_u32(cols > 0u ? cols : 1u);
                FastDivU32 div_se = make_fast_div_u32(s_elems > 0u ? s_elems : 1u);
                FastDivU32 div_scr = make_fast_div_u32(sc_row > 0u ? sc_row : 1u);
                #pragma unroll 1
                for (U idx = tid; idx < len32; idx += bdim) {
                    U b = fast_div_u32(idx, div_block);
                    U off = idx - b * blk;
                    const B *sb = src + (size_t)b * (size_t)blk;
                    B *db = dst + (size_t)b * (size_t)blk;
                    if (off < nval) {
                        U r = fast_div_u32(off, div_cols);
                        U c = off - r * cols;
                        db[r * stride + c] = sb[off];
                    } else {
                        U si = off - nval;
                        U flat_s = si;
                        if (scale_w > 1u) {
                            U lane = fast_div_u32(si, div_se);
                            U i = si - lane * s_elems;
                            flat_s = i * scale_w + lane;
                        }
                        U r = fast_div_u32(flat_s, div_scr);
                        U sc = flat_s - r * sc_row;
                        db[r * stride + cols + sc] = sb[off];
                    }
                }
            }
        }
    } else {
        for (size_t idx = threadIdx.x; idx < len; idx += blockDim.x) {
            page_split_elem(
                dst,
                src,
                idx,
                (size_t)desc.block,
                (size_t)desc.rows,
                (size_t)desc.cols,
                (size_t)desc.stride,
                desc.scale_w,
                (int)desc.planar,
                decode
            );
        }
    }
}

// Single-launch batched IEEE 802.3 CRC32 (`grid = batch`, `block = 256`, 1 CTA per page).
__global__ void kv_crc32_batch_gpu(
    const B *base,
    const uint64_t *offsets,
    const uint64_t *lens,
    uint64_t fixed_stride,
    uint64_t fixed_len,
    uint64_t max_len,
    U *crc_out,
    int batch
) {
    int p = blockIdx.x;
    if (p >= batch) return;
    int tid = threadIdx.x; // 0..255
    int lane = tid & 31;
    int wid = tid >> 5;

    const B *data = base + (offsets ? offsets[p] : (uint64_t)p * fixed_stride);
    uint64_t len = lens ? lens[p] : fixed_len;
    if (len == 0ull || (max_len > 0ull && len >= max_len)) {
        if (tid == 0) crc_out[p] = 0u;
        return;
    }

    __shared__ union {
        U words[4096];
        B bytes[16384];
    } tile_sh;
    __shared__ U crc_tab[4][256];
    __shared__ U gf2_pow[15][32];
    __shared__ U sh_crc[8];
    __shared__ uint64_t sh_len[8];

    U t0 = crc32_byte_entry((U)tid);
    crc_tab[0][tid] = t0;
    init_gf2_pow_sh(gf2_pow, 15, tid);
    __syncthreads();
    U t1 = crc_tab[0][t0 & 0xFFu] ^ (t0 >> 8);
    crc_tab[1][tid] = t1;
    U t2 = crc_tab[0][t1 & 0xFFu] ^ (t1 >> 8);
    crc_tab[2][tid] = t2;
    U t3 = crc_tab[0][t2 & 0xFFu] ^ (t2 >> 8);
    crc_tab[3][tid] = t3;
    __syncthreads();

    U blk_crc = 0u;
    uint64_t off = 0ull;
    while (off + 16384ull <= len) {
        const B *src = data + off;
        if ((((uintptr_t)src) & 15u) == 0u) {
            const uint4 *s4 = reinterpret_cast<const uint4 *>(src);
            #pragma unroll 4
            for (int step = 0; step < 4; ++step) {
                int idx4 = tid + step * 256;
                uint4 v = s4[idx4];
                int w_idx = idx4 << 2;
                int row = w_idx >> 4;
                int col0 = w_idx & 15;
                tile_sh.words[crc_batch_swiz(row, col0 + 0)] = v.x;
                tile_sh.words[crc_batch_swiz(row, col0 + 1)] = v.y;
                tile_sh.words[crc_batch_swiz(row, col0 + 2)] = v.z;
                tile_sh.words[crc_batch_swiz(row, col0 + 3)] = v.w;
            }
        } else if ((((uintptr_t)src) & 3u) == 0u) {
            const U *sw = reinterpret_cast<const U *>(src);
            for (int i = tid; i < 4096; i += 256) {
                tile_sh.words[crc_batch_swiz(i >> 4, i & 15)] = sw[i];
            }
        } else {
            for (int i = tid; i < 4096; i += 256) {
                tile_sh.words[crc_batch_swiz(i >> 4, i & 15)] = load_u32_le(src + (size_t)i * 4u);
            }
        }
        __syncthreads();

        U c = 0xFFFFFFFFu;
        #pragma unroll 4
        for (int col = 0; col < 16; ++col) {
            U w = tile_sh.words[crc_batch_swiz(tid, col)];
            c = crc32_slice4_step(crc_tab, c, w);
        }
        U c_res = c ^ 0xFFFFFFFFu;
        for (int lvl = 0; lvl < 5; ++lvl) {
            U peer = __shfl_down_sync(0xFFFFFFFFu, c_res, 1 << lvl);
            c_res = gf2_matrix_times(gf2_pow[6 + lvl], c_res) ^ peer;
        }
        if (lane == 0) sh_crc[wid] = c_res;
        __syncthreads();

        if (tid < 8) {
            U wc = sh_crc[tid];
            for (int lvl = 0; lvl < 3; ++lvl) {
                U peer = __shfl_down_sync(0xFFu, wc, 1 << lvl);
                wc = gf2_matrix_times(gf2_pow[11 + lvl], wc) ^ peer;
            }
            if (tid == 0) {
                blk_crc = gf2_matrix_times(gf2_pow[14], blk_crc) ^ wc;
            }
        }
        __syncthreads();
        off += 16384ull;
    }

    uint64_t rem = len - off;
    if (rem > 0ull) {
        const B *src = data + off;
        if ((((uintptr_t)src) & 3u) == 0u) {
            U nw = (U)(rem >> 2);
            const U *sw = reinterpret_cast<const U *>(src);
            #pragma unroll 1
            for (U i = (U)tid; i < nw; i += 256u) tile_sh.words[i] = sw[i];
            #pragma unroll 1
            for (U i = (nw << 2) + (U)tid; i < (U)rem; i += 256u) tile_sh.bytes[i] = src[i];
        } else {
            #pragma unroll 1
            for (U i = (U)tid; i < (U)rem; i += 256u) tile_sh.bytes[i] = src[i];
        }
        __syncthreads();

        uint64_t t_start = (rem * (uint64_t)tid) >> 8;
        uint64_t t_end = (rem * (uint64_t)(tid + 1)) >> 8;
        U c = 0xFFFFFFFFu;
        for (uint64_t i = t_start; i < t_end; ++i) {
            c = crc_tab[0][(c ^ tile_sh.bytes[i]) & 0xFFu] ^ (c >> 8);
        }
        U c_res = c ^ 0xFFFFFFFFu;
        uint64_t my_len = t_end - t_start;
        for (int stride = 1; stride < 32; stride <<= 1) {
            U c2 = __shfl_down_sync(0xFFFFFFFFu, c_res, stride);
            uint64_t l2 = __shfl_down_sync(0xFFFFFFFFu, my_len, stride);
            if ((lane & (2 * stride - 1)) == 0) {
                c_res = crc32_combine_dev(gf2_pow, 15, c_res, c2, l2);
                my_len += l2;
            }
        }
        if (lane == 0) {
            sh_crc[wid] = c_res;
            sh_len[wid] = my_len;
        }
        __syncthreads();

        if (tid < 8) {
            U wc = sh_crc[tid];
            uint64_t wl = sh_len[tid];
            for (int stride = 1; stride < 8; stride <<= 1) {
                U c2 = __shfl_down_sync(0xFFu, wc, stride);
                uint64_t l2 = __shfl_down_sync(0xFFu, wl, stride);
                if ((tid & (2 * stride - 1)) == 0) {
                    wc = crc32_combine_dev(gf2_pow, 15, wc, c2, l2);
                    wl += l2;
                }
            }
            if (tid == 0) {
                blk_crc = crc32_combine_dev(gf2_pow, 15, blk_crc, wc, rem);
            }
        }
    }

    if (tid == 0) {
        crc_out[p] = blk_crc;
    }
}

// =========================================================================
// 3. Pure-CUDA Parallel IEEE 802.3 CRC32 (256 CTAs x 128 threads, coalesced 16 KiB tiles)
// =========================================================================

// If `len_ptr != nullptr`, reads length from `*len_ptr`; when `max_len > 0 && len >= max_len`,
// skips work (used to elide stored_crc when packet fell back to Literal).
__global__ void kv_crc32_stage1_gpu(
    const B *data,
    const uint64_t *len_ptr,
    uint64_t fixed_len,
    uint64_t max_len,
    U *partials,
    uint64_t *part_lens
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 0..127
    int lane = tid & 31;
    int wid = tid >> 5;
    uint64_t len = len_ptr ? *len_ptr : fixed_len;
    if (len == 0ull || (max_len > 0ull && len >= max_len)) {
        if (tid == 0) {
            partials[b] = 0u;
            part_lens[b] = 0ull;
        }
        return;
    }

    __shared__ union {
        U words[4096];
        B bytes[16384];
    } tile_sh;
    __shared__ U crc_tab[4][256];
    __shared__ U gf2_pow[15][32];
    __shared__ U sh_crc[4];
    __shared__ uint64_t sh_len[4];

    U t0_a = crc32_byte_entry((U)tid);
    U t0_b = crc32_byte_entry((U)(tid + 128));
    crc_tab[0][tid] = t0_a;
    crc_tab[0][tid + 128] = t0_b;
    init_gf2_pow_sh(gf2_pow, 15, tid);
    __syncthreads();
    U t1_a = crc_tab[0][t0_a & 0xFFu] ^ (t0_a >> 8);
    U t1_b = crc_tab[0][t0_b & 0xFFu] ^ (t0_b >> 8);
    crc_tab[1][tid] = t1_a;
    crc_tab[1][tid + 128] = t1_b;
    U t2_a = crc_tab[0][t1_a & 0xFFu] ^ (t1_a >> 8);
    U t2_b = crc_tab[0][t1_b & 0xFFu] ^ (t1_b >> 8);
    crc_tab[2][tid] = t2_a;
    crc_tab[2][tid + 128] = t2_b;
    crc_tab[3][tid] = crc_tab[0][t2_a & 0xFFu] ^ (t2_a >> 8);
    crc_tab[3][tid + 128] = crc_tab[0][t2_b & 0xFFu] ^ (t2_b >> 8);
    __syncthreads();

    uint64_t blk_start = (len * (uint64_t)b) >> 8;
    uint64_t blk_end = (len * (uint64_t)(b + 1)) >> 8;
    uint64_t blk_len = blk_end - blk_start;

    U blk_crc = 0u;
    uint64_t off = blk_start;

    // Fast path: 16 KiB coalesced tiles with swizzled Slicing-by-4 & warp-shuffle GF(2) reduction.
    while (off + 16384ull <= blk_end) {
        const B *src = data + off;
        if ((((uintptr_t)src) & 15u) == 0u) {
            const uint4 *s4 = reinterpret_cast<const uint4 *>(src);
            #pragma unroll 4
            for (int step = 0; step < 8; ++step) {
                int idx4 = tid + step * 128;
                uint4 v = s4[idx4];
                int w_idx = idx4 << 2;
                int row = w_idx >> 5;
                int col0 = w_idx & 31;
                tile_sh.words[crc_stage1_swiz(row, col0 + 0)] = v.x;
                tile_sh.words[crc_stage1_swiz(row, col0 + 1)] = v.y;
                tile_sh.words[crc_stage1_swiz(row, col0 + 2)] = v.z;
                tile_sh.words[crc_stage1_swiz(row, col0 + 3)] = v.w;
            }
        } else if ((((uintptr_t)src) & 3u) == 0u) {
            const U *sw = reinterpret_cast<const U *>(src);
            for (int i = tid; i < 4096; i += 128) {
                tile_sh.words[crc_stage1_swiz(i >> 5, i & 31)] = sw[i];
            }
        } else {
            for (int i = tid; i < 4096; i += 128) {
                tile_sh.words[crc_stage1_swiz(i >> 5, i & 31)] = load_u32_le(src + (size_t)i * 4u);
            }
        }
        __syncthreads();

        U c = 0xFFFFFFFFu;
        #pragma unroll 4
        for (int col = 0; col < 32; ++col) {
            U w = tile_sh.words[crc_stage1_swiz(tid, col)];
            c = crc32_slice4_step(crc_tab, c, w);
        }
        U c_res = c ^ 0xFFFFFFFFu;
        for (int lvl = 0; lvl < 5; ++lvl) {
            U peer = __shfl_down_sync(0xFFFFFFFFu, c_res, 1 << lvl);
            c_res = gf2_matrix_times(gf2_pow[7 + lvl], c_res) ^ peer;
        }
        if (lane == 0) sh_crc[wid] = c_res;
        __syncthreads();

        if (tid < 4) {
            U wc = sh_crc[tid];
            for (int lvl = 0; lvl < 2; ++lvl) {
                U peer = __shfl_down_sync(0xFu, wc, 1 << lvl);
                wc = gf2_matrix_times(gf2_pow[12 + lvl], wc) ^ peer;
            }
            if (tid == 0) {
                blk_crc = gf2_matrix_times(gf2_pow[14], blk_crc) ^ wc;
            }
        }
        __syncthreads();
        off += 16384ull;
    }

    // Trailing partial tile (< 16 KiB).
    uint64_t rem = blk_end - off;
    if (rem > 0ull) {
        const B *src = data + off;
        if ((((uintptr_t)src) & 3u) == 0u) {
            U nw = (U)(rem >> 2);
            const U *sw = reinterpret_cast<const U *>(src);
            #pragma unroll 1
            for (U i = (U)tid; i < nw; i += 128u) tile_sh.words[i] = sw[i];
            #pragma unroll 1
            for (U i = (nw << 2) + (U)tid; i < (U)rem; i += 128u) tile_sh.bytes[i] = src[i];
        } else {
            #pragma unroll 1
            for (U i = (U)tid; i < (U)rem; i += 128u) tile_sh.bytes[i] = src[i];
        }
        __syncthreads();

        uint64_t t_start = (rem * (uint64_t)tid) >> 7;
        uint64_t t_end = (rem * (uint64_t)(tid + 1)) >> 7;
        U c = 0xFFFFFFFFu;
        for (uint64_t i = t_start; i < t_end; ++i) {
            c = crc_tab[0][(c ^ tile_sh.bytes[i]) & 0xFFu] ^ (c >> 8);
        }
        U c_res = c ^ 0xFFFFFFFFu;
        uint64_t my_len = t_end - t_start;
        for (int stride = 1; stride < 32; stride <<= 1) {
            U c2 = __shfl_down_sync(0xFFFFFFFFu, c_res, stride);
            uint64_t l2 = __shfl_down_sync(0xFFFFFFFFu, my_len, stride);
            if ((lane & (2 * stride - 1)) == 0) {
                c_res = crc32_combine_dev(gf2_pow, 15, c_res, c2, l2);
                my_len += l2;
            }
        }
        if (lane == 0) {
            sh_crc[wid] = c_res;
            sh_len[wid] = my_len;
        }
        __syncthreads();

        if (tid < 4) {
            U wc = sh_crc[tid];
            uint64_t wl = sh_len[tid];
            for (int stride = 1; stride < 4; stride <<= 1) {
                U c2 = __shfl_down_sync(0xFu, wc, stride);
                uint64_t l2 = __shfl_down_sync(0xFu, wl, stride);
                if ((tid & (2 * stride - 1)) == 0) {
                    wc = crc32_combine_dev(gf2_pow, 15, wc, c2, l2);
                    wl += l2;
                }
            }
            if (tid == 0) {
                blk_crc = crc32_combine_dev(gf2_pow, 15, blk_crc, wc, rem);
            }
        }
    }

    if (tid == 0) {
        partials[b] = blk_crc;
        part_lens[b] = blk_len;
    }
}

__global__ void kv_crc32_finish_gpu(
    const U *partials,
    const uint64_t *part_lens,
    U *crc_out
) {
    int tid = threadIdx.x; // 0..255
    int lane = tid & 31;
    int wid = tid >> 5;
    __shared__ U gf2_pow[64][32];
    __shared__ U sh_crc[8];
    __shared__ uint64_t sh_len[8];
    init_gf2_pow_sh(gf2_pow, 64, tid);
    U c_res = partials[tid];
    uint64_t my_len = part_lens[tid];
    __syncthreads();

    for (int stride = 1; stride < 32; stride <<= 1) {
        U c2 = __shfl_down_sync(0xFFFFFFFFu, c_res, stride);
        uint64_t l2 = __shfl_down_sync(0xFFFFFFFFu, my_len, stride);
        if ((lane & (2 * stride - 1)) == 0) {
            c_res = crc32_combine_dev(gf2_pow, 64, c_res, c2, l2);
            my_len += l2;
        }
    }
    if (lane == 0) {
        sh_crc[wid] = c_res;
        sh_len[wid] = my_len;
    }
    __syncthreads();

    if (tid < 8) {
        U wc = sh_crc[tid];
        uint64_t wl = sh_len[tid];
        for (int stride = 1; stride < 8; stride <<= 1) {
            U c2 = __shfl_down_sync(0xFFu, wc, stride);
            uint64_t l2 = __shfl_down_sync(0xFFu, wl, stride);
            if ((tid & (2 * stride - 1)) == 0) {
                wc = crc32_combine_dev(gf2_pow, 64, wc, c2, l2);
                wl += l2;
            }
        }
        if (tid == 0) {
            *crc_out = wc;
        }
    }
}

// =========================================================================
// 4. Pure-CUDA 32-way Interleaved 12-bit Static rANS (64 KiB chunks)
// =========================================================================

static __device__ __forceinline__ void rans32_encode_chunk_impl(
    const B *src,
    size_t raw_sz,
    B *slot,
    U *chunk_word_out
) {
    int tid = threadIdx.x; // 0..255
    if (raw_sz == 0) {
        if (tid == 0) *chunk_word_out = RAW_FLAG;
        return;
    }

    __shared__ union {
        U hist4[4][256];
        U rad_buck[8][16];
        uint16_t wbuf[64][RANS_LANES];
        B lane_tmp[4][RANS_LANE_CAP_BYTES];
    } scratch_sh;
    __shared__ uint2 enc_tbl_sh[256]; // .x = rcp_m, .y = freq | (cdf << 12) | (rcp_sh << 24)
    __shared__ U warp_tmp_sh[3][8];
    __shared__ U warp_max_h_sh[8];
    __shared__ int warp_max_s_sh[8];
    __shared__ int warp_only_sh[8];
    __shared__ U active_freqs_sh[152];
    __shared__ B hdr_sh[RANS_HDR_RESERVE];
    __shared__ uint16_t lane_words_sh[RANS_LANES];
    __shared__ U lane_dst_offs_sh[RANS_LANES];
    __shared__ int active_sh;
    __shared__ int max_sym_sh;
    __shared__ int mode_sh;      // 0 = raw fallback, 1 = RLE, 2/3 = rANS
    __shared__ int tbl_bytes_sh;
    __shared__ int total_len_sh;

    scratch_sh.hist4[0][tid] = 0u;
    scratch_sh.hist4[1][tid] = 0u;
    scratch_sh.hist4[2][tid] = 0u;
    scratch_sh.hist4[3][tid] = 0u;
    __syncthreads();

    int bank = tid & 3;
    U *hbank = scratch_sh.hist4[bank];
    if ((((uintptr_t)src) & 15u) == 0u && raw_sz <= 0xFFFFFFFFull) {
        U n16 = (U)(raw_sz >> 4);
        const uint4 *s4 = reinterpret_cast<const uint4 *>(src);
        for (U i = (U)tid; i < n16; i += 256u) {
            uint4 v = s4[i];
            atomicAdd(&hbank[v.x & 0xFFu], 1u);
            atomicAdd(&hbank[(v.x >> 8) & 0xFFu], 1u);
            atomicAdd(&hbank[(v.x >> 16) & 0xFFu], 1u);
            atomicAdd(&hbank[v.x >> 24], 1u);
            atomicAdd(&hbank[v.y & 0xFFu], 1u);
            atomicAdd(&hbank[(v.y >> 8) & 0xFFu], 1u);
            atomicAdd(&hbank[(v.y >> 16) & 0xFFu], 1u);
            atomicAdd(&hbank[v.y >> 24], 1u);
            atomicAdd(&hbank[v.z & 0xFFu], 1u);
            atomicAdd(&hbank[(v.z >> 8) & 0xFFu], 1u);
            atomicAdd(&hbank[(v.z >> 16) & 0xFFu], 1u);
            atomicAdd(&hbank[v.z >> 24], 1u);
            atomicAdd(&hbank[v.w & 0xFFu], 1u);
            atomicAdd(&hbank[(v.w >> 8) & 0xFFu], 1u);
            atomicAdd(&hbank[(v.w >> 16) & 0xFFu], 1u);
            atomicAdd(&hbank[v.w >> 24], 1u);
        }
        for (size_t i = ((size_t)n16 << 4) + (size_t)tid; i < raw_sz; i += 256) {
            atomicAdd(&hbank[src[i]], 1u);
        }
    } else if ((((uintptr_t)src) & 3u) == 0u && raw_sz <= 0xFFFFFFFFull) {
        U nw = (U)(raw_sz >> 2);
        const U *sw = reinterpret_cast<const U *>(src);
        for (U i = (U)tid; i < nw; i += 256u) {
            U v = sw[i];
            atomicAdd(&hbank[v & 0xFFu], 1u);
            atomicAdd(&hbank[(v >> 8) & 0xFFu], 1u);
            atomicAdd(&hbank[(v >> 16) & 0xFFu], 1u);
            atomicAdd(&hbank[v >> 24], 1u);
        }
        for (size_t i = ((size_t)nw << 2) + (size_t)tid; i < raw_sz; i += 256) {
            atomicAdd(&hbank[src[i]], 1u);
        }
    } else {
        for (size_t i = tid; i < raw_sz; i += 256) {
            atomicAdd(&hbank[src[i]], 1u);
        }
    }
    __syncthreads();

    U h = scratch_sh.hist4[0][tid] + scratch_sh.hist4[1][tid]
        + scratch_sh.hist4[2][tid] + scratch_sh.hist4[3][tid];

    int wid = tid >> 5;
    int lane = tid & 31;
    unsigned lane_lt_mask = (1u << lane) - 1u;

    // 1. Warp/CTA-parallel active count, only_sym, and deterministic max_sym (lowest symbol wins ties).
    unsigned nz_mask = __ballot_sync(0xFFFFFFFFu, h > 0u);
    U mh = h;
    int ms = tid;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        U oh = __shfl_down_sync(0xFFFFFFFFu, mh, off);
        int os = __shfl_down_sync(0xFFFFFFFFu, ms, off);
        if (oh > mh || (oh == mh && os < ms)) {
            mh = oh;
            ms = os;
        }
    }
    if (lane == 0) {
        warp_tmp_sh[0][wid] = (U)__popc(nz_mask);
        warp_only_sh[wid] = (nz_mask != 0u) ? (wid * 32 + (31 - __clz(nz_mask))) : -1;
        warp_max_h_sh[wid] = mh;
        warp_max_s_sh[wid] = ms;
    }
    __syncthreads();

    if (tid == 0) {
        int active = 0;
        int only_sym = 0;
        U best_h = 0u;
        int best_s = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            active += (int)warp_tmp_sh[0][w];
            if (warp_only_sh[w] >= 0) only_sym = warp_only_sh[w];
            if (warp_max_h_sh[w] > best_h || (warp_max_h_sh[w] == best_h && warp_max_s_sh[w] < best_s)) {
                best_h = warp_max_h_sh[w];
                best_s = warp_max_s_sh[w];
            }
        }
        active_sh = active;
        max_sym_sh = best_s;
        if (active == 1 && raw_sz > 2) {
            slot[0] = 1u;
            slot[1] = (B)only_sym;
            *chunk_word_out = 2u;
            mode_sh = 1;
        } else if (active <= 1 || raw_sz <= 256) {
            mode_sh = 0;
        } else {
            mode_sh = (active <= 150) ? 2 : 3;
        }
    }
    __syncthreads();

    if (mode_sh == 1) return;
    if (mode_sh == 0) {
        copy_span_cta<256u>(slot, src, raw_sz);
        if (tid == 0) *chunk_word_out = RAW_FLAG | (U)raw_sz;
        return;
    }

    // 2. Parallel largest-remainder (Hamilton) normalization via 4-bit radix select.
    int active = active_sh;
    U f = 0u;
    U rem = 0u;
    if (h > 0u) {
        uint64_t budget = (uint64_t)(RANS_PROB_SCALE - active);
        uint64_t prod = (uint64_t)h * budget;
        f = 1u + (U)(prod / (uint64_t)raw_sz);
        rem = (U)(prod % (uint64_t)raw_sz);
    }

    U wf = f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wf += __shfl_down_sync(0xFFFFFFFFu, wf, off);
    }
    if (lane == 0) warp_tmp_sh[1][wid] = wf;
    // Pre-zero all 8 per-nibble radix bucket rows before the barrier so every
    // radix pass writes to its own write-once row with zero cross-warp WAR hazard.
    if (tid < 128) scratch_sh.rad_buck[tid >> 4][tid & 15] = 0u;
    __syncthreads();

    U init_sum = warp_tmp_sh[1][0] + warp_tmp_sh[1][1] + warp_tmp_sh[1][2] + warp_tmp_sh[1][3]
               + warp_tmp_sh[1][4] + warp_tmp_sh[1][5] + warp_tmp_sh[1][6] + warp_tmp_sh[1][7];
    U left = (U)RANS_PROB_SCALE - init_sum;

    if (left > 0u) {
        bool elig = (h > 0u && f < 4095u);
        U rem_left = left;
        int top_shift = (raw_sz <= 65536u) ? 12
                      : ((raw_sz <= 0xFFFFFFFFull) ? ((31 - __clz((U)(raw_sz - 1u))) & ~3) : 28);
        for (int shift = top_shift; shift >= 0; shift -= 4) {
            int step = shift >> 2;
            U nib = (rem >> shift) & 15u;
            if (elig) {
                atomicAdd(&scratch_sh.rad_buck[step][nib], 1u);
            }
            __syncthreads();

            U gt_cnt = 0u;
            int pivot_d = -1;
            #pragma unroll
            for (int d = 15; d >= 0; --d) {
                U c = scratch_sh.rad_buck[step][d];
                if (pivot_d < 0) {
                    if (gt_cnt + c > rem_left) {
                        pivot_d = d;
                    } else {
                        gt_cnt += c;
                    }
                }
            }
            if (pivot_d < 0) {
                if (elig) {
                    f++;
                    elig = false;
                }
                rem_left -= gt_cnt;
                break;
            }
            if (elig) {
                if ((int)nib > pivot_d) {
                    f++;
                    elig = false;
                } else if ((int)nib < pivot_d) {
                    elig = false;
                }
            }
            rem_left -= gt_cnt;
            if (rem_left == 0u) break;
        }

        if (rem_left > 0u) {
            unsigned eq_m = __ballot_sync(0xFFFFFFFFu, elig);
            if (lane == 0) warp_tmp_sh[0][wid] = (U)__popc(eq_m);
            __syncthreads();
            U eq_base = 0u;
            U eq_total = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                U wt = warp_tmp_sh[0][w];
                if (w < wid) eq_base += wt;
                eq_total += wt;
            }
            if (elig) {
                U rank = eq_base + (U)__popc(eq_m & lane_lt_mask);
                if (rank < rem_left) f++;
            }
            rem_left = (eq_total >= rem_left) ? 0u : (rem_left - eq_total);
            if (rem_left > 0u && tid == max_sym_sh) {
                f += rem_left;
            }
        }
    }

    // 3. Parallel 256-element exclusive prefix sum for CDF + packed encode table.
    U scan = f;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        U prev = __shfl_up_sync(0xFFFFFFFFu, scan, off);
        if (lane >= off) scan += prev;
    }
    // Use dedicated warp_tmp_sh[2] slot so fast warps cannot race with slow
    // warps still reading warp_tmp_sh[1] (init_sum) when left == 0 skips radix.
    if (lane == 31) warp_tmp_sh[2][wid] = scan;
    __syncthreads();
    U cdf_base = 0u;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < wid) cdf_base += warp_tmp_sh[2][w];
    }
    U my_cdf = cdf_base + scan - f;
    U rcp_m = 0u;
    U rcp_sh = 0u;
    if (f > 0u) {
        prep_div_u32(f, rcp_m, rcp_sh);
    }
    enc_tbl_sh[tid] = make_uint2(rcp_m, f | (my_cdf << 12) | (rcp_sh << 24));

    // 4. Parallel frequency-table header serialization into `hdr_sh`.
    if (mode_sh == 2) {
        unsigned act_m = __ballot_sync(0xFFFFFFFFu, f > 0u);
        if (lane == 0) warp_tmp_sh[0][wid] = (U)__popc(act_m);
        __syncthreads();
        U act_base = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < wid) act_base += warp_tmp_sh[0][w];
        }
        if (f > 0u) {
            U k = act_base + (U)__popc(act_m & lane_lt_mask);
            hdr_sh[2 + k] = (B)tid;
            active_freqs_sh[k] = f;
        }
        __syncthreads();
        int pairs = active >> 1;
        if (tid < pairs) {
            U a = active_freqs_sh[tid * 2];
            U b = active_freqs_sh[tid * 2 + 1];
            int pos = 2 + active + tid * 3;
            hdr_sh[pos] = (B)(a & 0xFFu);
            hdr_sh[pos + 1] = (B)(((a >> 8) & 0x0Fu) | ((b & 0x0Fu) << 4));
            hdr_sh[pos + 2] = (B)((b >> 4) & 0xFFu);
        }
        if (tid == 0) {
            hdr_sh[0] = 2u;
            hdr_sh[1] = (B)(active - 1);
            int pos = 2 + active + pairs * 3;
            if (active & 1) {
                U a = active_freqs_sh[active - 1];
                hdr_sh[pos++] = (B)(a & 0xFFu);
                hdr_sh[pos++] = (B)((a >> 8) & 0x0Fu);
            }
            tbl_bytes_sh = pos;
        }
    } else {
        __syncthreads();
        if (tid < 128) {
            U a = enc_tbl_sh[tid * 2].y & 0xFFFu;
            U b = enc_tbl_sh[tid * 2 + 1].y & 0xFFFu;
            int pos = 1 + tid * 3;
            hdr_sh[pos] = (B)(a & 0xFFu);
            hdr_sh[pos + 1] = (B)(((a >> 8) & 0x0Fu) | ((b & 0x0Fu) << 4));
            hdr_sh[pos + 2] = (B)((b >> 4) & 0xFFu);
        }
        if (tid == 0) {
            hdr_sh[0] = 3u;
            tbl_bytes_sh = 385;
        }
    }
    __syncthreads();

    // Warp 0 encodes all 32 interleaved stride-32 lanes in lockstep (single LDS.64 + bank-free wbuf + STG.128 flush).
    if (tid < RANS_LANES) {
        int l = tid;
        int cnt = (raw_sz > (size_t)l) ? (int)((raw_sz - 1 - (size_t)l) / 32 + 1) : 0;
        uint16_t *lane_end_u16 = reinterpret_cast<uint16_t *>(
            slot + RANS_HDR_RESERVE + (size_t)(l + 1) * RANS_LANE_CAP_BYTES
        );
        bool end_align16 = (((uintptr_t)lane_end_u16 & 15u) == 0u);
        U x = RANS_L;
        int nwords = 0;
        int bcnt = 0;
        int ovf = 0;
        for (int k = cnt - 1; k >= 0; --k) {
            B s = src[(size_t)k * 32 + (size_t)l];
            uint2 tbl = enc_tbl_sh[s];
            U meta = tbl.y;
            U sym_f = meta & 0xFFFu;
            U sym_c = (meta >> 12) & 0xFFFu;
            U sym_sh = meta >> 24;
            U x_max = sym_f << 20;
            if (x >= x_max) {
                if (nwords >= RANS_LANE_CAP_U16) {
                    ovf = 1;
                    break;
                }
                scratch_sh.wbuf[63 - bcnt][l] = (uint16_t)(x & 0xFFFFu);
                bcnt++;
                nwords++;
                if (bcnt == 64) {
                    uint16_t *dst_w = lane_end_u16 - nwords;
                    if (end_align16) {
                        uint4 *dst4 = reinterpret_cast<uint4 *>(dst_w);
                        #pragma unroll 4
                        for (int j = 0; j < 8; ++j) {
                            int b0 = j << 3;
                            U p0 = (U)scratch_sh.wbuf[b0 + 0][l] | ((U)scratch_sh.wbuf[b0 + 1][l] << 16);
                            U p1 = (U)scratch_sh.wbuf[b0 + 2][l] | ((U)scratch_sh.wbuf[b0 + 3][l] << 16);
                            U p2 = (U)scratch_sh.wbuf[b0 + 4][l] | ((U)scratch_sh.wbuf[b0 + 5][l] << 16);
                            U p3 = (U)scratch_sh.wbuf[b0 + 6][l] | ((U)scratch_sh.wbuf[b0 + 7][l] << 16);
                            dst4[j] = make_uint4(p0, p1, p2, p3);
                        }
                    } else {
                        #pragma unroll 8
                        for (int j = 0; j < 64; ++j) dst_w[j] = scratch_sh.wbuf[j][l];
                    }
                    bcnt = 0;
                }
                x >>= 16;
            }
            U q = div_u32_fast(x, tbl.x, sym_sh);
            U r = x - q * sym_f;
            x = (q << RANS_PROB_BITS) + r + sym_c;
        }
        if (!ovf && bcnt > 0) {
            uint16_t *dst_w = lane_end_u16 - nwords;
            int base_j = 64 - bcnt;
            for (int j = 0; j < bcnt; ++j) dst_w[j] = scratch_sh.wbuf[base_j + j][l];
        }
        lane_words_sh[l] = (uint16_t)nwords;
        unsigned any_ovf = __any_sync(0xFFFFFFFFu, ovf != 0);

        // Compute lane offsets and serialize lane headers in the same warp without an extra CTA barrier.
        U len_b = (U)nwords * 2u;
        U scan_b = len_b;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            U prev = __shfl_up_sync(0xFFFFFFFFu, scan_b, off);
            if (l >= off) scan_b += prev;
        }
        lane_dst_offs_sh[l] = scan_b - len_b;
        int hdr_len = tbl_bytes_sh + RANS_LANES * 6;
        store_u32_le(hdr_sh + tbl_bytes_sh + l * 4, x);
        store_u16_le(hdr_sh + tbl_bytes_sh + RANS_LANES * 4 + l * 2, (uint16_t)nwords);
        if (l == 31) {
            int tot = hdr_len + (int)scan_b;
            total_len_sh = (any_ovf || (size_t)tot >= raw_sz) ? -1 : tot;
        }
    }
    __syncthreads();

    if (total_len_sh < 0) {
        copy_span_cta<256u>(slot, src, raw_sz);
        if (tid == 0) *chunk_word_out = RAW_FLAG | (U)raw_sz;
        return;
    }

    int hdr_len = tbl_bytes_sh + RANS_LANES * 6;
    for (int i = tid; i < hdr_len; i += 256) {
        slot[i] = hdr_sh[i];
    }
    // 4-lane-parallel compaction (2 warps = 64 threads per lane, 8 iterations = 16 barriers,
    // aliased with hist4/wbuf to keep total CTA shared memory compact for high occupancy).
    // Safe because hdr_len <= 577 < RANS_HDR_RESERVE (640), so dst of group g never overlaps src of > g.
    int sub_lane = tid & 63;
    int grp_lane = tid >> 6; // 0..3
    for (int g = 0; g < 8; ++g) {
        int l = g * 4 + grp_lane;
        int nw_l = (int)lane_words_sh[l];
        int len_l = nw_l * 2;
        if (len_l > 0) {
            const B *src_l = slot + RANS_HDR_RESERVE + (size_t)(l + 1) * RANS_LANE_CAP_BYTES - len_l;
            B *tmp = scratch_sh.lane_tmp[grp_lane];
            if ((((uintptr_t)src_l) & 3u) == 0u) {
                int n32 = len_l >> 2;
                const U *su = reinterpret_cast<const U *>(src_l);
                U *tu = reinterpret_cast<U *>(tmp);
                for (int i = sub_lane; i < n32; i += 64) tu[i] = su[i];
                if (len_l & 2) {
                    if (sub_lane == 0) {
                        *reinterpret_cast<uint16_t *>(tmp + (n32 << 2)) =
                            *reinterpret_cast<const uint16_t *>(src_l + (n32 << 2));
                    }
                }
            } else {
                const uint16_t *s16 = reinterpret_cast<const uint16_t *>(src_l);
                uint16_t *t16 = reinterpret_cast<uint16_t *>(tmp);
                for (int i = sub_lane; i < nw_l; i += 64) t16[i] = s16[i];
            }
        }
        __syncthreads();
        if (len_l > 0) {
            B *dst_l = slot + hdr_len + lane_dst_offs_sh[l];
            const B *tmp = scratch_sh.lane_tmp[grp_lane];
            if ((((uintptr_t)dst_l) & 3u) == 0u) {
                int n32 = len_l >> 2;
                U *du = reinterpret_cast<U *>(dst_l);
                const U *tu = reinterpret_cast<const U *>(tmp);
                for (int i = sub_lane; i < n32; i += 64) du[i] = tu[i];
                if (len_l & 2) {
                    if (sub_lane == 0) {
                        *reinterpret_cast<uint16_t *>(dst_l + (n32 << 2)) =
                            *reinterpret_cast<const uint16_t *>(tmp + (n32 << 2));
                    }
                }
            } else if ((((uintptr_t)dst_l) & 1u) == 0u) {
                uint16_t *d16 = reinterpret_cast<uint16_t *>(dst_l);
                const uint16_t *t16 = reinterpret_cast<const uint16_t *>(tmp);
                for (int i = sub_lane; i < nw_l; i += 64) d16[i] = t16[i];
            } else {
                for (int i = sub_lane; i < len_l; i += 64) dst_l[i] = tmp[i];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        *chunk_word_out = (U)total_len_sh;
    }
}

// Encodes each chunk `cid` from `ans_in + chunk_offs[cid]` (length `chunk_sizes[cid]`) into
// `slot_out + cid * RANS_SLOT_STRIDE`.
__global__ void kv_rans32_encode_gpu(
    const B *ans_in,
    const uint64_t *chunk_offs,
    const uint64_t *chunk_sizes,
    B *slot_out,
    U *chunk_words,
    int num_chunks
) {
    int cid = blockIdx.x;
    if (cid >= num_chunks) return;
    rans32_encode_chunk_impl(
        ans_in + chunk_offs[cid],
        (size_t)chunk_sizes[cid],
        slot_out + (size_t)cid * (size_t)RANS_SLOT_STRIDE,
        chunk_words + cid
    );
}

// Multi-page batched 32-way rANS encode (`grid = num_chunks_per_page * batch`, `block = 256`).
__global__ void kv_rans32_encode_batch_gpu(
    const B *ans_in,
    const uint64_t *chunk_offs,
    const uint64_t *chunk_sizes,
    B *slot_out,
    U *chunk_words,
    int num_chunks_per_page,
    size_t ans_page_stride,
    int batch
) {
    int bid = blockIdx.x;
    int p = bid / num_chunks_per_page;
    int c = bid - p * num_chunks_per_page;
    if (p >= batch) return;
    rans32_encode_chunk_impl(
        ans_in + (size_t)p * ans_page_stride + chunk_offs[c],
        (size_t)chunk_sizes[c],
        slot_out + (size_t)bid * (size_t)RANS_SLOT_STRIDE,
        chunk_words + bid
    );
}

static __device__ __forceinline__ void rans32_decode_chunk_impl(
    const B *in,
    U word,
    B *dst,
    size_t raw_sz,
    U *err_flag
) {
    int tid = threadIdx.x; // 0..255
    int lane = tid & 31;
    int wid = tid >> 5;
    unsigned lane_lt_mask = (1u << lane) - 1u;

    bool is_raw = (word & RAW_FLAG) != 0u;
    size_t pkt_len = (size_t)(word & ~RAW_FLAG);

    if (is_raw) {
        if (pkt_len != raw_sz) {
            if (tid == 0) atomicOr(err_flag, 1u);
            return;
        }
        copy_span_cta<256u>(dst, in, raw_sz);
        return;
    }

    __shared__ union {
        U freq_sh[256];
        struct {
            U act_entry_sh[256];
            uint16_t act_end_sh[256];
        } act;
    } tbl_sh;
    __shared__ U lut_sh[RANS_PROB_SCALE]; // 16 KiB: sym | (freq << 8) | (cdf << 20)
    __shared__ U warp_sum_sh[8];
    __shared__ U warp_act_sh[8];
    __shared__ U states_sh[RANS_LANES];
    __shared__ uint16_t lane_words_sh[RANS_LANES];
    __shared__ U lane_offs_sh[RANS_LANES];
    __shared__ int dec_mode_sh; // -1 = err, 1 = RLE, 2 = sparse rANS, 3 = dense rANS
    __shared__ int sparse_k_sh;
    __shared__ int bad_sh;
    __shared__ B rle_sym_sh;
    __shared__ U tbl_len_sh;
    __shared__ U payload_off_sh;

    tbl_sh.freq_sh[tid] = 0u;
    if (tid == 0) {
        dec_mode_sh = -1;
        bad_sh = 0;
        if (pkt_len >= 2) {
            B mode = in[0];
            if (mode == 1u) {
                if (pkt_len == 2) {
                    rle_sym_sh = in[1];
                    dec_mode_sh = 1;
                }
            } else if (mode == 2u) {
                int k = (int)in[1] + 1;
                size_t fbytes = ((size_t)k * 12 + 7) / 8;
                size_t tbl_len = 2 + (size_t)k + fbytes;
                if (k >= 2 && k <= 150 && pkt_len >= tbl_len + (size_t)(RANS_LANES * 6)) {
                    bool pad_ok = true;
                    if ((k & 1) != 0) {
                        size_t last_bi = ((size_t)(k >> 1)) * 3 + 1;
                        if ((in[2 + k + last_bi] & 0xF0u) != 0u) pad_ok = false;
                    }
                    if (pad_ok) {
                        sparse_k_sh = k;
                        tbl_len_sh = (U)tbl_len;
                        dec_mode_sh = 2;
                    }
                }
            } else if (mode == 3u) {
                size_t tbl_len = 1 + 384;
                if (pkt_len >= tbl_len + (size_t)(RANS_LANES * 6)) {
                    tbl_len_sh = (U)tbl_len;
                    dec_mode_sh = 3;
                }
            }
        }
    }
    __syncthreads();

    int dmode = dec_mode_sh;
    if (dmode < 0) {
        if (tid == 0) atomicOr(err_flag, 1u);
        return;
    }
    if (dmode == 1) {
        fill_byte_cta<256u>(dst, rle_sym_sh, raw_sz);
        return;
    }

    // Parallel frequency decode (threads 0..149 / 0..127) overlapped with lane header parse (Warp 7).
    bool local_bad = false;
    if (dmode == 2) {
        int k = sparse_k_sh;
        if (tid < k) {
            const B *syms = in + 2;
            const B *fp = in + 2 + k;
            int s = (int)syms[tid];
            if (tid > 0 && s <= (int)syms[tid - 1]) {
                local_bad = true;
            }
            size_t bi = ((size_t)(tid >> 1)) * 3;
            U f = ((tid & 1) == 0)
                ? ((U)fp[bi] | (((U)fp[bi + 1] & 0x0Fu) << 8))
                : (((U)fp[bi + 1] >> 4) | ((U)fp[bi + 2] << 4));
            if (f == 0u || f > 4095u) {
                local_bad = true;
            } else if (!local_bad) {
                tbl_sh.freq_sh[s] = f;
            }
        }
    } else {
        if (tid < 128) {
            const B *fp = in + 1;
            size_t bi = (size_t)tid * 3;
            U a = (U)fp[bi] | (((U)fp[bi + 1] & 0x0Fu) << 8);
            U b = ((U)fp[bi + 1] >> 4) | ((U)fp[bi + 2] << 4);
            tbl_sh.freq_sh[tid * 2] = a;
            tbl_sh.freq_sh[tid * 2 + 1] = b;
        }
    }

    if (tid >= 224) {
        int l = tid - 224;
        size_t p_base = (size_t)tbl_len_sh;
        U st = load_u32_le(in + p_base + (size_t)l * 4u);
        if (st < RANS_L) local_bad = true;
        states_sh[l] = st;
        uint16_t nw = load_u16_le(in + p_base + (size_t)(RANS_LANES * 4) + (size_t)l * 2u);
        lane_words_sh[l] = nw;
        U len_b = (U)nw * 2u;
        U scan_b = len_b;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            U prev = __shfl_up_sync(0xFFFFFFFFu, scan_b, off);
            if (l >= off) scan_b += prev;
        }
        lane_offs_sh[l] = scan_b - len_b;
        if (l == 31) {
            size_t pay_off = p_base + (size_t)(RANS_LANES * 6);
            if (pay_off + (size_t)scan_b != pkt_len) local_bad = true;
            payload_off_sh = (U)pay_off;
        }
    }

    if (__any_sync(0xFFFFFFFFu, local_bad)) {
        if (lane == 0) bad_sh = 1;
    }
    __syncthreads();

    if (bad_sh != 0) {
        if (tid == 0) atomicOr(err_flag, 1u);
        return;
    }

    // Parallel 256-thread CDF prefix sum and active symbol compaction.
    U f = tbl_sh.freq_sh[tid];
    U scan = f;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        U prev = __shfl_up_sync(0xFFFFFFFFu, scan, off);
        if (lane >= off) scan += prev;
    }
    unsigned act_m = __ballot_sync(0xFFFFFFFFu, f > 0u);
    if (lane == 31) warp_sum_sh[wid] = scan;
    if (lane == 0) warp_act_sh[wid] = (U)__popc(act_m);
    __syncthreads();

    U cdf_base = 0u;
    U total_sum = 0u;
    U act_base = 0u;
    U total_active = 0u;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        U ws = warp_sum_sh[w];
        U wa = warp_act_sh[w];
        if (w < wid) {
            cdf_base += ws;
            act_base += wa;
        }
        total_sum += ws;
        total_active += wa;
    }
    if (total_sum != (U)RANS_PROB_SCALE || total_active < 2u) {
        if (tid == 0) atomicOr(err_flag, 1u);
        return;
    }

    // Compact active symbol descriptors into aliased `tbl_sh.act` after all reads of `freq_sh` completed.
    if (f > 0u) {
        U c = cdf_base + scan - f;
        U k = act_base + (U)__popc(act_m & lane_lt_mask);
        tbl_sh.act.act_end_sh[k] = (uint16_t)(c + f);
        tbl_sh.act.act_entry_sh[k] = (U)tid | (f << 8) | (c << 20);
    }
    __syncthreads();

    // Load-balanced 4096-entry LUT build: every thread fills exactly 16 contiguous slots.
    {
        U base_slot = (U)tid * 16u;
        int lo = 0;
        int hi = (int)total_active - 1;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if ((U)tbl_sh.act.act_end_sh[mid] <= base_slot) lo = mid + 1;
            else hi = mid;
        }
        U cur_end = (U)tbl_sh.act.act_end_sh[lo];
        U cur_entry = tbl_sh.act.act_entry_sh[lo];
        #pragma unroll 4
        for (U off = 0u; off < 16u; ++off) {
            U slot = base_slot + off;
            if (slot >= cur_end) {
                lo++;
                cur_end = (U)tbl_sh.act.act_end_sh[lo];
                cur_entry = tbl_sh.act.act_entry_sh[lo];
            }
            lut_sh[slot] = cur_entry;
        }
    }
    __syncthreads();

    // Warp 0 decodes all 32 interleaved lanes in lockstep (coalesced writes + warp-uniform 16-bit loads).
    if (tid < RANS_LANES) {
        int l = tid;
        int cnt = (raw_sz > (size_t)l) ? (int)((raw_sz - 1 - (size_t)l) / 32 + 1) : 0;
        U x = states_sh[l];
        int nw = (int)lane_words_sh[l];
        const B *pay_base = in + payload_off_sh;
        const B *lp = pay_base + lane_offs_sh[l];
        int wpos = 0;
        int bad = 0;
        // `lane_offs_sh[l]` is always even, so 2-byte alignment of `lp` is uniform across Warp 0.
        if ((((uintptr_t)pay_base) & 1u) == 0u) {
            const uint16_t *lp16 = reinterpret_cast<const uint16_t *>(lp);
            for (int k = 0; k < cnt; ++k) {
                U slot = x & 4095u;
                U entry = lut_sh[slot];
                dst[(size_t)k * 32 + (size_t)l] = (B)(entry & 0xFFu);
                U sym_f = (entry >> 8) & 0xFFFu;
                U sym_c = entry >> 20;
                x = sym_f * (x >> RANS_PROB_BITS) + (slot - sym_c);
                if (x < RANS_L) {
                    if (wpos >= nw) {
                        bad = 1;
                        break;
                    }
                    x = (x << 16) | (U)lp16[wpos++];
                }
            }
        } else {
            for (int k = 0; k < cnt; ++k) {
                U slot = x & 4095u;
                U entry = lut_sh[slot];
                dst[(size_t)k * 32 + (size_t)l] = (B)(entry & 0xFFu);
                U sym_f = (entry >> 8) & 0xFFFu;
                U sym_c = entry >> 20;
                x = sym_f * (x >> RANS_PROB_BITS) + (slot - sym_c);
                if (x < RANS_L) {
                    if (wpos >= nw) {
                        bad = 1;
                        break;
                    }
                    x = (x << 16) | (U)load_u16_le(lp + (size_t)wpos * 2);
                    wpos++;
                }
            }
        }
        if (bad || x != RANS_L || wpos != nw) {
            atomicOr(err_flag, 1u);
        }
    }
}

// Decodes all chunks directly from `d_pkt` into `ans_out` (handles RAW_FLAG, RLE, and RANS32).
__global__ void kv_rans32_decode_gpu(
    const B *d_pkt,
    const U *chunk_pkt_offs,
    const U *chunk_words,
    const uint64_t *ans_offs,
    const uint64_t *chunk_raw_sizes,
    B *ans_out,
    int num_chunks,
    U *err_flag
) {
    int cid = blockIdx.x;
    if (cid >= num_chunks) return;
    rans32_decode_chunk_impl(
        d_pkt + (size_t)chunk_pkt_offs[cid],
        chunk_words[cid],
        ans_out + (size_t)ans_offs[cid],
        (size_t)chunk_raw_sizes[cid],
        err_flag
    );
}

// Multi-page batched 32-way rANS decode (`grid = num_chunks_per_page * batch`, `block = 256`).
__global__ void kv_rans32_decode_batch_gpu(
    const B *d_pkt,
    const uint64_t *pkt_base_offs,
    const U *chunk_pkt_offs,
    const U *chunk_words,
    const uint64_t *ans_offs,
    const uint64_t *chunk_raw_sizes,
    B *ans_out,
    int num_chunks_per_page,
    size_t ans_page_stride,
    int batch,
    U *err_flag
) {
    int bid = blockIdx.x;
    int p = bid / num_chunks_per_page;
    int c = bid - p * num_chunks_per_page;
    if (p >= batch) return;
    rans32_decode_chunk_impl(
        d_pkt + (size_t)pkt_base_offs[p] + (size_t)chunk_pkt_offs[bid],
        chunk_words[bid],
        ans_out + (size_t)p * ans_page_stride + (size_t)ans_offs[c],
        (size_t)chunk_raw_sizes[c],
        err_flag
    );
}

// =========================================================================
// 5. On-GPU GKV1/v2 packet header/directory assembly & compaction
// =========================================================================

// Single-thread plan builder: computes chunk offsets, low-bit lane offsets, total packet size,
// and writes the complete GKV1/v2 header + chunk dir + lane table directly into `d_pkt`.
__global__ void kv_build_packet_plan_gpu(
    B *d_pkt,
    const U *chunk_words,
    U *chunk_pkt_offs,
    const uint16_t *lane_u32s,
    U *lane_byte_offs,
    uint64_t *total_pkt_out,
    U *low_base_out,
    U orig_bytes,
    U num_chunks,
    U num_mats
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint64_t total_lanes = (uint64_t)num_mats * 4ull;
    uint64_t meta = (uint64_t)HEADER_BYTES + (uint64_t)num_chunks * 4ull + total_lanes * 2ull;

    uint64_t pos = meta;
    for (U i = 0; i < num_chunks; ++i) {
        U w = chunk_words[i];
        U len = w & ~RAW_FLAG;
        chunk_pkt_offs[i] = (U)pos;
        pos += (uint64_t)len;
    }
    uint64_t low_base = pos;
    uint64_t low_bytes = 0ull;
    for (uint64_t i = 0; i < total_lanes; ++i) {
        lane_byte_offs[i] = (U)low_bytes;
        low_bytes += (uint64_t)lane_u32s[i] * 4ull;
    }
    uint64_t total_pkt = low_base + low_bytes;
    *total_pkt_out = total_pkt;
    *low_base_out = (total_pkt < (uint64_t)orig_bytes) ? (U)low_base : 0u;

    if (total_pkt >= (uint64_t)orig_bytes) return;

    if ((((uintptr_t)d_pkt) & 3u) == 0u) {
        U *hdr32 = reinterpret_cast<U *>(d_pkt);
        hdr32[0] = GKV1_MAGIC;
        hdr32[1] = GKV1_VERSION;
        hdr32[2] = orig_bytes;
        hdr32[3] = num_chunks;
        hdr32[4] = num_mats;
        hdr32[5] = (U)low_bytes;
        U *dir32 = hdr32 + (HEADER_BYTES / 4);
        for (U i = 0; i < num_chunks; ++i) {
            dir32[i] = chunk_words[i];
        }
        uint16_t *lanes16 = reinterpret_cast<uint16_t *>(dir32 + num_chunks);
        for (uint64_t i = 0; i < total_lanes; ++i) {
            lanes16[i] = lane_u32s[i];
        }
    } else {
        store_u32_le(d_pkt + 0, GKV1_MAGIC);
        store_u32_le(d_pkt + 4, GKV1_VERSION);
        store_u32_le(d_pkt + 8, orig_bytes);
        store_u32_le(d_pkt + 12, num_chunks);
        store_u32_le(d_pkt + 16, num_mats);
        store_u32_le(d_pkt + 20, (U)low_bytes);

        size_t dir_end = (size_t)HEADER_BYTES + (size_t)num_chunks * 4u;
        for (U i = 0; i < num_chunks; ++i) {
            store_u32_le(d_pkt + (size_t)HEADER_BYTES + (size_t)i * 4u, chunk_words[i]);
        }
        for (uint64_t i = 0; i < total_lanes; ++i) {
            store_u16_le(d_pkt + dir_end + (size_t)i * 2u, lane_u32s[i]);
        }
    }
}

// Compacts all chunks (from `slot_out`) and all low-bit lanes (from `low_padded_in`) into
// contiguous `d_pkt` in ONE launch. Skips immediately if `*total_pkt >= orig_bytes`.
__global__ void kv_compact_packet_gpu(
    B *d_pkt,
    const B *slot_out,
    const U *chunk_words,
    const U *chunk_pkt_offs,
    const U *low_padded_in,
    const uint16_t *lane_u32s,
    const U *lane_byte_offs,
    const uint64_t *total_pkt_ptr,
    const U *low_base_ptr,
    U orig_bytes,
    U num_chunks,
    U num_mats
) {
    if (*total_pkt_ptr >= (uint64_t)orig_bytes) return;
    U bid = (U)blockIdx.x;
    if (bid < num_chunks) {
        U len = chunk_words[bid] & ~RAW_FLAG;
        const B *src = slot_out + (size_t)bid * (size_t)RANS_SLOT_STRIDE;
        B *dst = d_pkt + (size_t)chunk_pkt_offs[bid];
        copy_span_cta(dst, src, (size_t)len);
    } else {
        U lane_id = bid - num_chunks;
        if (lane_id >= num_mats * 4u) return;
        U nwords = (U)lane_u32s[lane_id];
        if (nwords == 0u) return;
        const B *src = reinterpret_cast<const B *>(low_padded_in + (size_t)lane_id * LANE_STRIDE);
        B *dst = d_pkt + (size_t)(*low_base_ptr) + (size_t)lane_byte_offs[lane_id];
        copy_span_cta(dst, src, (size_t)nwords * 4u);
    }
}

// Multi-page batched packet plan builder for non-matrix page batches (`grid = 1`, `block = 1..64`).
// Strides across `blockDim.x` so any `batch` size packs contiguously into `d_pkt` (leaving
// `orig_bytes` literal slots for incompressible pages), computing per-page directories and
// writing `GKV1/v2` headers without a fixed shared-memory batch cap.
__global__ void kv_build_packet_plan_batch_gpu(
    B *d_pkt,
    const U *chunk_words,
    U *chunk_pkt_offs,
    uint64_t *total_pkt_arr,
    uint64_t *pkt_out_offs,
    uint64_t *total_batch_bytes_out,
    U orig_bytes,
    U num_chunks_per_page,
    int batch
) {
    if (blockIdx.x != 0) return;

    uint64_t meta = (uint64_t)HEADER_BYTES + (uint64_t)num_chunks_per_page * 4ull;
    for (int p = threadIdx.x; p < batch; p += blockDim.x) {
        uint64_t pos = meta;
        size_t base_c = (size_t)p * (size_t)num_chunks_per_page;
        for (U c = 0; c < num_chunks_per_page; ++c) {
            U w = chunk_words[base_c + c];
            U len = w & ~RAW_FLAG;
            chunk_pkt_offs[base_c + c] = (U)pos;
            pos += (uint64_t)len;
        }
        total_pkt_arr[p] = pos;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        uint64_t batch_pos = 0ull;
        for (int i = 0; i < batch; ++i) {
            pkt_out_offs[i] = batch_pos;
            uint64_t pos = total_pkt_arr[i];
            batch_pos += (pos < (uint64_t)orig_bytes) ? pos : (uint64_t)orig_bytes;
        }
        *total_batch_bytes_out = batch_pos;
    }
    __syncthreads();

    for (int p = threadIdx.x; p < batch; p += blockDim.x) {
        uint64_t out_off = pkt_out_offs[p];
        if (total_pkt_arr[p] < (uint64_t)orig_bytes) {
            size_t base_c = (size_t)p * (size_t)num_chunks_per_page;
            B *hdr = d_pkt + out_off;
            if ((((uintptr_t)hdr) & 3u) == 0u) {
                U *hdr32 = reinterpret_cast<U *>(hdr);
                hdr32[0] = GKV1_MAGIC;
                hdr32[1] = GKV1_VERSION;
                hdr32[2] = orig_bytes;
                hdr32[3] = num_chunks_per_page;
                hdr32[4] = 0u;
                hdr32[5] = 0u;
                U *dir32 = hdr32 + (HEADER_BYTES / 4);
                for (U c = 0; c < num_chunks_per_page; ++c) {
                    dir32[c] = chunk_words[base_c + c];
                }
            } else {
                store_u32_le(hdr + 0, GKV1_MAGIC);
                store_u32_le(hdr + 4, GKV1_VERSION);
                store_u32_le(hdr + 8, orig_bytes);
                store_u32_le(hdr + 12, num_chunks_per_page);
                store_u32_le(hdr + 16, 0u);
                store_u32_le(hdr + 20, 0u);
                for (U c = 0; c < num_chunks_per_page; ++c) {
                    store_u32_le(hdr + (size_t)HEADER_BYTES + (size_t)c * 4u, chunk_words[base_c + c]);
                }
            }
        }
    }
}

// Compacts all chunks (and raw literals for incompressible pages) across `batch` pages in one launch.
// `grid = num_chunks_per_page * batch`, `block = 128`.
__global__ void kv_compact_packet_batch_gpu(
    B *d_pkt,
    const B *slot_out,
    const B *raw_buf_c,
    const U *chunk_words,
    const U *chunk_pkt_offs,
    const uint64_t *total_pkt_arr,
    const uint64_t *pkt_out_offs,
    U orig_bytes,
    U num_chunks_per_page,
    int batch
) {
    U bid = (U)blockIdx.x;
    U p = bid / num_chunks_per_page;
    U c = bid - p * num_chunks_per_page;
    if ((int)p >= batch) return;
    uint64_t pkt_len = total_pkt_arr[p];
    uint64_t out_base = pkt_out_offs[p];
    if (pkt_len < (uint64_t)orig_bytes) {
        U len = chunk_words[bid] & ~RAW_FLAG;
        const B *src = slot_out + (size_t)bid * (size_t)RANS_SLOT_STRIDE;
        B *dst = d_pkt + (size_t)out_base + (size_t)chunk_pkt_offs[bid];
        copy_span_cta(dst, src, (size_t)len);
    } else {
        size_t start = ((size_t)orig_bytes * (size_t)c) / (size_t)num_chunks_per_page;
        size_t end = ((size_t)orig_bytes * (size_t)(c + 1u)) / (size_t)num_chunks_per_page;
        if (end > start) {
            const B *src = raw_buf_c + (size_t)p * (size_t)orig_bytes + start;
            B *dst = d_pkt + (size_t)out_base + start;
            copy_span_cta(dst, src, end - start);
        }
    }
}

} // extern "C"
