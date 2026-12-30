#include "common-arch.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "cp-async.cuh"
#include "fattn-common.cuh"
#include "fattn-int8.cuh"
#include "mma.cuh"

#include <algorithm>

// FlashAttention with int8 tensor cores, which are 4x as fast as the f16 ones, for prompt batches with quantized K/V.
// flash_attn_int8_pack requantizes the listed K/V rows to one scale per chunk of 64 tokens and stores them in the order of the MMA fragments.
// flash_attn_int8 quantizes Q to one scale per query, and the probabilities of a chunk of K/V tokens to 8 bits relative to their maximum.
// It splits the K/V tokens into slices, flash_attn_int8_combine merges the results of the slices.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

using namespace ggml_cuda_mma;

static constexpr int FA8_D       = 128;  // head size
static constexpr int FA8_NHEADS  = 16;   // Q heads per K/V head, the rows of the MMAs of a warp
static constexpr int FA8_NWARPS  = 8;    // Q tokens per block
static constexpr int FA8_NTOK    = 64;   // K/V tokens per chunk
static constexpr int FA8_NSTAGES = 3;    // chunks in shared memory: the preceding, the current and the next one
static constexpr int FA8_NTHREAD = FA8_NWARPS * WARP_SIZE;

// A packed chunk of a K/V head.
struct fa8_chunk {
    int4   K[FA8_NTOK / 8][2][WARP_SIZE];
    int4   V[FA8_D / 8][WARP_SIZE];
    float2 d;  // scales of K and V
    float2 padding;
};

struct fa8_stage {
    fa8_chunk kv;
    half2     mask[FA8_NWARPS][FA8_NTOK / 2];
};

static_assert(sizeof(fa8_stage) % sizeof(int4) == 0, "bad stage size");

// The K/V token at position k of the P fragments, so that a lane has the probabilities that it calculated from its S fragments.
static __device__ __forceinline__ int fa8_token(const int k) {
    const int i = k % 4;
    return 16 * (k / 16) + 8 * (i / 2) + 2 * ((k % 16) / 4) + i % 2;
}

// The values [4t, 4t + 4) and [16 + 4t, 16 + 4t + 4) of a block of 32.
static __device__ __forceinline__ void fa8_dequantize(const block_q4_0 * b, const int t, float * x) {
    const float d = __half2float(b->d);
#    pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q = b->qs[4 * t + i];
        x[i]        = float((q & 0x0F) - 8) * d;
        x[4 + i]    = float((q >> 4)   - 8) * d;
    }
}

static __device__ __forceinline__ void fa8_dequantize(const block_q4_1 * b, const int t, float * x) {
    const float2 dm = __half22float2(b->dm);
#    pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q = b->qs[4 * t + i];
        x[i]        = float(q & 0x0F) * dm.x + dm.y;
        x[4 + i]    = float(q >> 4) * dm.x + dm.y;
    }
}

static __device__ __forceinline__ void fa8_dequantize(const block_q8_0 * b, const int t, float * x) {
    const float d = __half2float(b->d);
#    pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[i]     = float(b->qs[4 * t + i]) * d;
        x[4 + i] = float(b->qs[16 + 4 * t + i]) * d;
    }
}

template <typename block_t>
static __device__ __forceinline__ void fa8_dequantize_sub32(const block_t * ptr, const int sub, const int t, float * x) {
    fa8_dequantize(ptr + sub, t, x);
}

template <>
__device__ __forceinline__ void fa8_dequantize_sub32<block_iq2_kv>(const block_iq2_kv * ptr, const int sub, const int t, float * x) {
    const block_iq2_kv * b = ptr + (sub >> 1);
    const int base = (sub & 1) * 8;
    const float d     = __half2float(b->d);
    const float d_in  = d * IQ2_KV_C_INNER;
    const float d_out = d * IQ2_KV_C_OUTER;
    const uint8_t p0  = b->qs[base + t];
    const uint8_t p1  = b->qs[base + 4 + t];
#    pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c0 = (p0 >> (2 * i)) & 3;
        const float m0 = ((c0 ^ (c0 >> 1)) & 1) ? d_in : d_out;
        x[i] = (c0 & 2) ? m0 : -m0;

        const int c1 = (p1 >> (2 * i)) & 3;
        const float m1 = ((c1 ^ (c1 >> 1)) & 1) ? d_in : d_out;
        x[4 + i] = (c1 & 2) ? m1 : -m1;
    }
}

static __device__ __forceinline__ float fa8_quad_max(float x) {
    x = fmaxf(x, __shfl_xor_sync(0xFFFFFFFF, x, 1));
    return fmaxf(x, __shfl_xor_sync(0xFFFFFFFF, x, 2));
}

static __device__ __forceinline__ float fa8_abs_max(const float * x) {
    float amax = 0.0f;
#    pragma unroll
    for (int i = 0; i < 32; ++i) {
        amax = fmaxf(amax, fabsf(x[i]));
    }
    return amax;
}

static __device__ __forceinline__ void fa8_quantize(const float * x, const float amax, int * q) {
    const float inv = amax == 0.0f ? 0.0f : 127.0f / amax;
#    pragma unroll
    for (int i = 0; i < 8; ++i) {
        const char4 c = make_char4(roundf(x[4 * i + 0] * inv), roundf(x[4 * i + 1] * inv), roundf(x[4 * i + 2] * inv),
                                   roundf(x[4 * i + 3] * inv));
        ggml_cuda_memcpy_1<4>(q + i, &c);
    }
}

template <typename block_K_t, typename block_V_t>
__launch_bounds__(FA8_NTHREAD, 1) static __global__ void flash_attn_int8_pack(const char *    K_ptr,
                                                                              const char *    V_ptr,
                                                                              const int32_t * rows_ptr,
                                                                              fa8_chunk *     dst_ptr,
                                                                              const int64_t   nb11,
                                                                              const int64_t   nb12,
                                                                              const int64_t   nb21,
                                                                              const int64_t   nb22) {
    __shared__ int    sV[FA8_NTOK][FA8_D / 4];
    __shared__ float2 smax[FA8_NWARPS];

    const int lane  = threadIdx.x % WARP_SIZE;
    const int t     = lane % 4;
    const int token = threadIdx.x / 4;

    fa8_chunk *   dst = dst_ptr + int64_t(blockIdx.y) * gridDim.x + blockIdx.x;
    const int64_t row = max(rows_ptr[int64_t(blockIdx.x) * FA8_NTOK + token], 0);

    const block_K_t * K = (const block_K_t *) (K_ptr + row * nb11 + blockIdx.y * nb12);
    const block_V_t * V = (const block_V_t *) (V_ptr + row * nb21 + blockIdx.y * nb22);

    float xK[32];
    float xV[32];
#    pragma unroll
    for (int i = 0; i < 4; ++i) {
        fa8_dequantize_sub32(K, i, t, xK + 8 * i);
        fa8_dequantize_sub32(V, i, t, xV + 8 * i);
    }
    float2 amax = make_float2(warp_reduce_max(fa8_abs_max(xK)), warp_reduce_max(fa8_abs_max(xV)));
    if (lane == 0) {
        smax[threadIdx.x / WARP_SIZE] = amax;
    }
    __syncthreads();
#    pragma unroll
    for (int i = 0; i < FA8_NWARPS; ++i) {
        amax.x = fmaxf(amax.x, smax[i].x);
        amax.y = fmaxf(amax.y, smax[i].y);
    }
    if (threadIdx.x == 0) {
        dst->d = make_float2(amax.x / 127.0f, amax.y / 127.0f);
    }

    int       q[8];
    const int n = token / 8;
    fa8_quantize(xK, amax.x, q);
    dst->K[n][0][lane] = make_int4(q[0], q[1], q[2], q[3]);
    dst->K[n][1][lane] = make_int4(q[4], q[5], q[6], q[7]);

    fa8_quantize(xV, amax.y, q);
#    pragma unroll
    for (int i = 0; i < 4; ++i) {
        sV[token][8 * i + t]     = q[2 * i];
        sV[token][8 * i + 4 + t] = q[2 * i + 1];
    }
    __syncthreads();

#    pragma unroll
    for (int i = 0; i < FA8_D / 8 / FA8_NWARPS; ++i) {
        const int d = i * FA8_NWARPS + threadIdx.x / WARP_SIZE;
        const int j = 8 * d + lane / 4;
        int       v[4];
#    pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint32_t vl = 0;
#    pragma unroll
            for (int b = 0; b < 4; ++b) {
                vl |= uint32_t(((const uint8_t *) sV[fa8_token(16 * l + 4 * t + b)])[j]) << (8 * b);
            }
            v[l] = vl;
        }
        dst->V[d][lane] = make_int4(v[0], v[1], v[2], v[3]);
    }
}

// The MMA sums start at the bits of a float whose unit in the last place is 1, so that they are the bits of the biased float sums.
static constexpr float FA8_BIAS = 12582912.0f;  // 1.5*2^23
static_assert(FA8_D * 127 * 127 < (1 << 22) && FA8_NTOK * 255 * 127 < (1 << 22),
              "the sums do not fit into the mantissa");

// D = C + A * B. D and C are separate, so that all sums can start with the same registers. The A values are s8 or u8.
template <bool A_signed>
static __device__ __forceinline__ tile<16, 8, int> fa8_mma(const tile<16, 8, int> & A,
                                                           const int                B0,
                                                           const int                B1,
                                                           const tile<16, 8, int> & C) {
    tile<16, 8, int> D;
    if constexpr (A_signed) {
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, "
            "%12, %13};"
            : "=r"(D.x[0]), "=r"(D.x[1]), "=r"(D.x[2]), "=r"(D.x[3])
            : "r"(A.x[0]), "r"(A.x[1]), "r"(A.x[2]), "r"(A.x[3]), "r"(B0), "r"(B1), "r"(C.x[0]), "r"(C.x[1]),
              "r"(C.x[2]), "r"(C.x[3]));
    } else {
        asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, "
            "%12, %13};"
            : "=r"(D.x[0]), "=r"(D.x[1]), "=r"(D.x[2]), "=r"(D.x[3])
            : "r"(A.x[0]), "r"(A.x[1]), "r"(A.x[2]), "r"(A.x[3]), "r"(B0), "r"(B1), "r"(C.x[0]), "r"(C.x[1]),
              "r"(C.x[2]), "r"(C.x[3]));
    }
    return D;
}

// The scores are base 2 logarithms.
static constexpr float FA8_LOG2E   = 1.44269504f;
static constexpr float FA8_LOG2_PM = 7.99435344f;  // log2(255), the largest probability of a chunk

static __host__ __device__ int fa8_slice_start(const int slice, const int nslices, const int nchunks) {
    return int64_t(slice) * nchunks / nslices;
}

// The blocks of a slice follow each other, so that they read the K/V from the L2 cache.
__launch_bounds__(FA8_NTHREAD, 1) static __global__ void flash_attn_int8(const float *     Q_ptr,
                                                                         const fa8_chunk * KV_ptr,
                                                                         const half2 *     mask_ptr,
                                                                         half2 *           out_ptr,
                                                                         float2 *          meta_ptr,
                                                                         const float       scale,
                                                                         const int         n_tokens,
                                                                         const int         n_heads,
                                                                         const int         nchunks,
                                                                         const int64_t     s01,
                                                                         const int64_t     s02,
                                                                         const int64_t     s31) {
#    if defined(CP_ASYNC_AVAILABLE)
    extern __shared__ fa8_stage stages[];

    const int lane = threadIdx.x;
    const int g    = lane / 4;
    const int t    = lane % 4;
    const int tid  = threadIdx.y * WARP_SIZE + lane;

    const int ntj     = (n_tokens + FA8_NWARPS - 1) / FA8_NWARPS;
    const int head_KV = blockIdx.x / ntj;
    const int token   = (blockIdx.x % ntj) * FA8_NWARPS + threadIdx.y;
    const int slice   = blockIdx.y;
    const int c0      = fa8_slice_start(slice, gridDim.y, nchunks);
    const int c1      = fa8_slice_start(slice + 1, gridDim.y, nchunks);

    const fa8_chunk * GGML_CUDA_RESTRICT KV   = KV_ptr + int64_t(head_KV) * nchunks;
    const half2 * GGML_CUDA_RESTRICT     mask = mask_ptr + token * s31;

    const auto load = [&](const int c) {
        fa8_stage &   s   = stages[c % FA8_NSTAGES];
        int4 *        dst = (int4 *) &s.kv;
        const int4 *  src = (const int4 *) (KV + c);
        constexpr int nkv = sizeof(fa8_chunk) / sizeof(int4);
#        pragma unroll
        for (int l0 = 0; l0 < nkv; l0 += FA8_NTHREAD) {
            const int l = l0 + tid;
            if (l < nkv) {
                cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(dst + l), src + l);
            }
        }
        if (lane < FA8_NTOK / 8 && token < n_tokens) {
            cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(s.mask[threadIdx.y] + 4 * lane),
                              mask + int64_t(c) * (FA8_NTOK / 2) + 4 * lane);
        }
    };

    load(c0);
    cp_async_commit_group();

    // Q fragments of the heads g and 8 + g
    tile<16, 8, int> A[FA8_D / 32];
    float            dQ[2];
#        pragma unroll
    for (int r = 0; r < 2; ++r) {
        const float * q = Q_ptr + min(token, n_tokens - 1) * s01 + (head_KV * FA8_NHEADS + g + 8 * r) * s02;
        float         x[32];
        int           qi[8];
#        pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 v = *(const float4 *) (q + 16 * i + 4 * t);
            x[4 * i + 0]   = v.x;
            x[4 * i + 1]   = v.y;
            x[4 * i + 2]   = v.z;
            x[4 * i + 3]   = v.w;
        }
        const float amax = fa8_quad_max(fa8_abs_max(x));
        fa8_quantize(x, amax, qi);
        dQ[r] = amax / 127.0f * scale * FA8_LOG2E;
#        pragma unroll
        for (int i = 0; i < 4; ++i) {
            A[i].x[r]     = qi[2 * i];
            A[i].x[2 + r] = qi[2 * i + 1];
        }
    }

    // The registers are opaque to the compiler, else it would set a copy of them for each sum.
    tile<16, 8, int> C_bias;
#        pragma unroll
    for (int l = 0; l < 4; ++l) {
        asm volatile("mov.b32 %0, 0x4B400000;" : "=r"(C_bias.x[l]));
    }

    // O, O_bias and sum are relative to 2^S_max
    constexpr float S_min           = -1e30f;
    float           S_max[2]        = { S_min, S_min };
    float           sum[2]          = { 0.0f, 0.0f };
    float           O[FA8_D / 8][4] = { { 0.0f } };
    float           O_bias[2]       = { 0.0f, 0.0f };

    // The tensor cores multiply the probabilities of a chunk with V while the FPUs calculate those of the next chunk.
    tile<16, 8, int> P[FA8_NTOK / 32];  // of the preceding chunk
    float            S_chunk[2]   = { S_min, S_min };
    float            sum_chunk[2] = { 0.0f, 0.0f };
    float            weight[2];
#        pragma unroll
    for (int i = 0; i < FA8_NTOK / 32; ++i) {
#        pragma unroll
        for (int l = 0; l < 4; ++l) {
            P[i].x[l] = 0;
        }
    }

    const auto rescale = [&](const fa8_chunk & kv) {
#        pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float S_new = fmaxf(S_max[r], S_chunk[r]);
            weight[r]         = exp2f(S_chunk[r] - S_new);
            if (S_new > S_max[r]) {
                const float f = exp2f(S_max[r] - S_new);
                sum[r] *= f;
                O_bias[r] *= f;
#        pragma unroll
                for (int d = 0; d < FA8_D / 8; ++d) {
                    O[d][2 * r + 0] *= f;
                    O[d][2 * r + 1] *= f;
                }
                S_max[r] = S_new;
            }
            sum[r] += sum_chunk[r] * weight[r];
            weight[r] *= kv.d.y;
            O_bias[r] += FA8_BIAS * weight[r];
        }
    };
    const auto accumulate = [&](const fa8_chunk & kv, const int d) {
        const int4       v = kv.V[d][lane];
        tile<16, 8, int> C = fa8_mma<false>(P[0], v.x, v.y, C_bias);
        C                  = fa8_mma<false>(P[1], v.z, v.w, C);
#        pragma unroll
        for (int l = 0; l < 4; ++l) {
            O[d][l] += __int_as_float(C.x[l]) * weight[l / 2];
        }
    };

    bool pending = false;  // P has probabilities that are not in O
    for (int c = c0; c < c1; ++c) {
        cp_async_wait_group<0>();
        __syncthreads();

        // No warp uses the chunk c - 2 anymore, the next chunk replaces it.
        if (c + 1 < c1) {
            load(c + 1);
            cp_async_commit_group();
        }

        if (token >= n_tokens) {
            continue;
        }

        const fa8_stage & s    = stages[c % FA8_NSTAGES];
        const fa8_chunk & prev = stages[(c + FA8_NSTAGES - 1) % FA8_NSTAGES].kv;

        half2    mh[FA8_NTOK / 8];
        bool     masked    = true;
        uint32_t mask_bits = 0;
#        pragma unroll
        for (int n = 0; n < FA8_NTOK / 8; ++n) {
            mh[n]  = s.mask[threadIdx.y][4 * n + t];
            masked = masked && *(const uint32_t *) &mh[n] == 0xFC00FC00;
            mask_bits |= *(const uint32_t *) &mh[n];
        }
        if (__all_sync(0xFFFFFFFF, masked)) {
            if (pending) {
                rescale(prev);
#        pragma unroll
                for (int d = 0; d < FA8_D / 8; ++d) {
                    accumulate(prev, d);
                }
                pending = false;
            }
            continue;
        }

        // S = (C - FA8_BIAS) * dS, the maximum and the differences do not need the subtraction.
        const float dS[2] = { fmaxf(dQ[0] * s.kv.d.x, 1e-30f), fmaxf(dQ[1] * s.kv.d.x, 1e-30f) };
        float       C[FA8_NTOK / 8][4];
#        pragma unroll
        for (int n = 0; n < FA8_NTOK / 8; ++n) {
            const int4       q0 = s.kv.K[n][0][lane];
            const int4       q1 = s.kv.K[n][1][lane];
            tile<16, 8, int> Ci = fa8_mma<true>(A[0], q0.x, q0.y, C_bias);
            Ci                  = fa8_mma<true>(A[1], q0.z, q0.w, Ci);
            Ci                  = fa8_mma<true>(A[2], q1.x, q1.y, Ci);
            Ci                  = fa8_mma<true>(A[3], q1.z, q1.w, Ci);
#        pragma unroll
            for (int l = 0; l < 4; ++l) {
                C[n][l] = __int_as_float(Ci.x[l]);
            }
        }
        if (__any_sync(0xFFFFFFFF, mask_bits != 0)) {
            const float inv[2] = { FA8_LOG2E / dS[0], FA8_LOG2E / dS[1] };
#        pragma unroll
            for (int n = 0; n < FA8_NTOK / 8; ++n) {
                const float2 m = __half22float2(mh[n]);
#        pragma unroll
                for (int l = 0; l < 4; ++l) {
                    C[n][l] += (l % 2 == 0 ? m.x : m.y) * inv[l / 2];
                }
            }
        }
        float C_max[2] = { C[0][0], C[0][2] };
#        pragma unroll
        for (int n = 0; n < FA8_NTOK / 8; ++n) {
#        pragma unroll
            for (int l = 0; l < 4; ++l) {
                C_max[l / 2] = fmaxf(C_max[l / 2], C[n][l]);
            }
        }

        if (pending) {
            rescale(prev);
        } else {
            weight[0] = weight[1] = 0.0f;
        }
        pending = true;

        float offset[2];
#        pragma unroll
        for (int r = 0; r < 2; ++r) {
            C_max[r]     = fa8_quad_max(C_max[r]);
            S_chunk[r]   = (C_max[r] - FA8_BIAS) * dS[r];
            offset[r]    = FA8_LOG2_PM - C_max[r] * dS[r];
            sum_chunk[r] = 0.0f;
        }

        tile<16, 8, int> P_new[FA8_NTOK / 32];
#        pragma unroll
        for (int i = 0; i < FA8_NTOK / 32; ++i) {
#        pragma unroll
            for (int l = 0; l < 4; ++l) {
                accumulate(prev, 8 * i + 2 * l + 0);
                accumulate(prev, 8 * i + 2 * l + 1);

                const int r = l % 2;
                int       v[4];
#        pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const float p = exp2f(C[4 * i + 2 * (l / 2) + b / 2][2 * r + b % 2] * dS[r] + offset[r]);
                    sum_chunk[r] += p;
                    v[b] = __float_as_int(p + 8388608.0f);
                }
                P_new[i].x[l] = __byte_perm(__byte_perm(v[0], v[1], 0x0040), __byte_perm(v[2], v[3], 0x0040), 0x5410);
            }
        }
        P[0] = P_new[0];
        P[1] = P_new[1];
    }
    if (pending) {
        const fa8_chunk & prev = stages[(c1 - 1) % FA8_NSTAGES].kv;
        rescale(prev);
#        pragma unroll
        for (int d = 0; d < FA8_D / 8; ++d) {
            accumulate(prev, d);
        }
    }
    cp_async_wait_all();

    if (token >= n_tokens) {
        return;
    }
#        pragma unroll
    for (int r = 0; r < 2; ++r) {
        float total = sum[r] + __shfl_xor_sync(0xFFFFFFFF, sum[r], 1);
        total += __shfl_xor_sync(0xFFFFFFFF, total, 2);
        const int64_t row = (int64_t(slice) * n_tokens + token) * n_heads + head_KV * FA8_NHEADS + g + 8 * r;
        if (t == 0) {
            meta_ptr[row] = make_float2(S_max[r], total);
        }
        const float inv = total == 0.0f ? 0.0f : 1.0f / total;
#        pragma unroll
        for (int d = 0; d < FA8_D / 8; ++d) {
            out_ptr[row * (FA8_D / 2) + 4 * d + t] =
                make_half2((O[d][2 * r] - O_bias[r]) * inv, (O[d][2 * r + 1] - O_bias[r]) * inv);
        }
    }
#    else
    GGML_UNUSED_VARS(Q_ptr, KV_ptr, mask_ptr, out_ptr, meta_ptr, scale, n_tokens, n_heads, nchunks, s01, s02, s31);
    NO_DEVICE_CODE;
#    endif  // defined(CP_ASYNC_AVAILABLE)
}

// A block merges the results of the slices for 16 heads of a token.
static __global__ void flash_attn_int8_combine(const half2 *  parts_ptr,
                                               const float2 * meta_ptr,
                                               float *        dst_ptr,
                                               const int      n_tokens,
                                               const int      n_heads,
                                               const int      nslices) {
    const half2 * GGML_CUDA_RESTRICT  parts = parts_ptr;
    const float2 * GGML_CUDA_RESTRICT meta  = meta_ptr;
    const int64_t                     nrows = int64_t(n_tokens) * n_heads;

    for (int64_t row = int64_t(blockIdx.x) * FA8_NHEADS; row < int64_t(blockIdx.x + 1) * FA8_NHEADS; ++row) {
        float S_max = meta[row].x;
        for (int s = 1; s < nslices; ++s) {
            S_max = fmaxf(S_max, meta[s * nrows + row].x);
        }
        float  sum = 0.0f;
        float2 val = make_float2(0.0f, 0.0f);
        for (int s = 0; s < nslices; ++s) {
            const float2 m = meta[s * nrows + row];
            const float  w = m.y * exp2f(m.x - S_max);
            const float2 p = __half22float2(parts[(s * nrows + row) * (FA8_D / 2) + threadIdx.x]);
            sum += w;
            val.x += w * p.x;
            val.y += w * p.y;
        }
        ((float2 *) dst_ptr)[row * (FA8_D / 2) + threadIdx.x] =
            make_float2(fattn_normalize(val.x, sum), fattn_normalize(val.y, sum));
    }
}

struct fa8_layout {
    int    njobs;    // blocks per slice
    int    nchunks;  // chunks per K/V head
    size_t nbytes_KV;
    size_t nbytes_slice;
    size_t nbytes_extra;  // behind the data of dst, the f16 K/V of the f16 kernel would be there
};

static size_t fa8_max_pool_bytes(const size_t min_needed) {
    static constexpr size_t FA8_BASE_POOL_BYTES = 48ull * 1024 * 1024;
    static constexpr size_t FA8_CAP_POOL_BYTES  = 448ull * 1024 * 1024;
    static constexpr size_t FA8_VRAM_MARGIN     = 96ull * 1024 * 1024;

    static const size_t env_override = []() -> size_t {
        const char * s = getenv("GGML_CUDA_FA8_MAX_POOL_MB");
        if (s != nullptr && atoi(s) > 0) {
            return size_t(atoi(s)) * 1024ull * 1024ull;
        }
        return 0;
    }();
    if (env_override > 0) {
        return env_override;
    }

    if (min_needed <= FA8_BASE_POOL_BYTES) {
        return FA8_BASE_POOL_BYTES;
    }

    // Lazily probe free VRAM once when a long prompt actually needs >48 MiB.
    // On tight on-GPU KV configs this stays at 48 MiB; with mapped-host global KV it scales up to 384 MiB (~360K tokens).
    static const size_t dynamic_cap = []() -> size_t {
        size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return FA8_BASE_POOL_BYTES;
        }
        if (free_bytes <= FA8_VRAM_MARGIN + FA8_BASE_POOL_BYTES) {
            return FA8_BASE_POOL_BYTES;
        }
        return std::min<size_t>(FA8_CAP_POOL_BYTES, free_bytes - FA8_VRAM_MARGIN);
    }();
    return dynamic_cap;
}

static fa8_layout fa8_get_layout(const ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];

    fa8_layout layout;
    layout.njobs        = (Q->ne[1] + FA8_NWARPS - 1) / FA8_NWARPS * K->ne[2];
    layout.nchunks      = dst->src[5]->ne[0] / FA8_NTOK;
    layout.nbytes_KV    = sizeof(fa8_chunk) * layout.nchunks * K->ne[2];
    layout.nbytes_slice = GGML_PAD(size_t(Q->ne[1] * Q->ne[2]) * (FA8_D * sizeof(half) + sizeof(float2)), 128);
    layout.nbytes_extra = fa8_max_pool_bytes(layout.nbytes_KV + layout.nbytes_slice);
    return layout;
}

void ggml_cuda_flash_attn_ext_int8(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    const fa8_layout layout = fa8_get_layout(dst);
    const int        nsm    = ggml_cuda_info().devices[ctx.device].nsm;

    // Few slices leave SMs idle in the last wave of blocks, each block has the overhead of about 2 chunks.
    const int nslices_max = std::min<size_t>(
        { 64, size_t(layout.nchunks), (layout.nbytes_extra - layout.nbytes_KV) / layout.nbytes_slice });
    int     nslices   = 1;
    int64_t cost_best = INT64_MAX;
    for (int n = 1; n <= nslices_max; ++n) {
        const int64_t nwaves = (int64_t(n) * layout.njobs + nsm - 1) / nsm;
        const int64_t cost   = nwaves * ((layout.nchunks + n - 1) / n + 2);
        if (cost < cost_best) {
            cost_best = cost;
            nslices   = n;
        }
    }

    float scale;
    memcpy(&scale, dst->op_params, sizeof(float));

    const int64_t nrows = Q->ne[1] * Q->ne[2];
    const size_t  need_bytes = layout.nbytes_KV + size_t(nslices) * layout.nbytes_slice;
    ggml_cuda_pool_alloc<char> pool_buf(ctx.pool(), need_bytes);
    char *        extra = pool_buf.get();
    fa8_chunk *   KV    = (fa8_chunk *) extra;
    float2 *      meta  = (float2 *) (extra + layout.nbytes_KV);
    half2 *       parts = (half2 *) (meta + nslices * nrows);

    const ggml_cuda_kernel_launch_params params_pack(dim3(layout.nchunks, K->ne[2], 1), dim3(FA8_NTHREAD, 1, 1), 0,
                                                     ctx.stream());
    if (K->type == GGML_TYPE_Q4_0 && V->type == GGML_TYPE_Q4_0) {
        ggml_cuda_kernel_launch(
            flash_attn_int8_pack<block_q4_0, block_q4_0>, params_pack,
            (const char *) K->data, (const char *) V->data, (const int32_t *) kv_rows->data, KV, (int64_t) K->nb[1],
            (int64_t) K->nb[2], (int64_t) V->nb[1], (int64_t) V->nb[2]);
    } else if (K->type == GGML_TYPE_Q4_1 && V->type == GGML_TYPE_Q4_1) {
        ggml_cuda_kernel_launch(
            flash_attn_int8_pack<block_q4_1, block_q4_1>, params_pack,
            (const char *) K->data, (const char *) V->data, (const int32_t *) kv_rows->data, KV, (int64_t) K->nb[1],
            (int64_t) K->nb[2], (int64_t) V->nb[1], (int64_t) V->nb[2]);
    } else if (K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0) {
        ggml_cuda_kernel_launch(
            flash_attn_int8_pack<block_q8_0, block_q8_0>, params_pack,
            (const char *) K->data, (const char *) V->data, (const int32_t *) kv_rows->data, KV, (int64_t) K->nb[1],
            (int64_t) K->nb[2], (int64_t) V->nb[1], (int64_t) V->nb[2]);
    } else if (K->type == GGML_TYPE_IQ2_KV && V->type == GGML_TYPE_IQ2_KV) {
        ggml_cuda_kernel_launch(
            flash_attn_int8_pack<block_iq2_kv, block_iq2_kv>, params_pack,
            (const char *) K->data, (const char *) V->data, (const int32_t *) kv_rows->data, KV, (int64_t) K->nb[1],
            (int64_t) K->nb[2], (int64_t) V->nb[1], (int64_t) V->nb[2]);
    } else {
        ggml_cuda_kernel_launch(
            flash_attn_int8_pack<block_q4_0, block_iq2_kv>, params_pack,
            (const char *) K->data, (const char *) V->data, (const int32_t *) kv_rows->data, KV, (int64_t) K->nb[1],
            (int64_t) K->nb[2], (int64_t) V->nb[1], (int64_t) V->nb[2]);
    }

    CUDA_SET_SHARED_MEMORY_LIMIT(flash_attn_int8, FA8_NSTAGES * sizeof(fa8_stage));
    const ggml_cuda_kernel_launch_params params(dim3(layout.njobs, nslices, 1), dim3(WARP_SIZE, FA8_NWARPS, 1),
                                                FA8_NSTAGES * sizeof(fa8_stage), ctx.stream());
    ggml_cuda_kernel_launch(flash_attn_int8, params, (const float *) Q->data, (const fa8_chunk *) KV,
                            (const half2 *) mask->data, parts, meta, scale, (int) Q->ne[1], (int) Q->ne[2],
                            layout.nchunks, int64_t(Q->nb[1] / sizeof(float)), int64_t(Q->nb[2] / sizeof(float)),
                            int64_t(mask->nb[1] / sizeof(half2)));

    const ggml_cuda_kernel_launch_params params_combine(dim3(nrows / FA8_NHEADS, 1, 1), dim3(FA8_D / 2, 1, 1), 0,
                                                        ctx.stream());
    ggml_cuda_kernel_launch(flash_attn_int8_combine, params_combine, (const half2 *) parts, (const float2 *) meta,
                            (float *) dst->data, (int) Q->ne[1], (int) Q->ne[2], nslices);
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_flash_attn_ext_should_use_int8(const int cc, const ggml_tensor * dst) {
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    // Only measured on Ada Lovelace. The f16 kernel is as fast for a single group of tokens.
    if (cc != GGML_CUDA_CC_ADA_LOVELACE || !kv_rows || !mask || dst->src[4] || dst->src[6] || dst->src[7] ||
        Q->ne[1] <= FA8_NWARPS) {
        return false;
    }
    const bool kv_ok = (K->type == GGML_TYPE_Q4_0   && V->type == GGML_TYPE_Q4_0)   ||
                       (K->type == GGML_TYPE_Q4_1   && V->type == GGML_TYPE_Q4_1)   ||
                       (K->type == GGML_TYPE_Q8_0   && V->type == GGML_TYPE_Q8_0)   ||
                       (K->type == GGML_TYPE_IQ2_KV && V->type == GGML_TYPE_IQ2_KV) ||
                       (K->type == GGML_TYPE_Q4_0   && V->type == GGML_TYPE_IQ2_KV);
    if (!kv_ok) {
        return false;
    }
    if (K->ne[0] != FA8_D || V->ne[0] != FA8_D || Q->ne[2] != K->ne[2] * FA8_NHEADS || Q->ne[3] != 1 ||
        kv_rows->ne[1] != 1 || kv_rows->ne[0] % FA8_NTOK != 0) {
        return false;
    }
    if (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[3] != 1 || mask->nb[1] % 16 != 0 ||
        Q->nb[1] % 16 != 0 || Q->nb[2] % 16 != 0) {
        return false;
    }
    float max_bias;
    float logit_softcap;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f ||
        (V->view_src && V->view_src == K->view_src && V->view_offs == K->view_offs)) {
        return false;
    }
    const fa8_layout layout = fa8_get_layout(dst);
    return layout.nbytes_KV + layout.nbytes_slice <= layout.nbytes_extra;
}

#else

bool ggml_cuda_flash_attn_ext_should_use_int8(const int cc, const ggml_tensor * dst) {
    GGML_UNUSED_VARS(cc, dst);
    return false;
}

void ggml_cuda_flash_attn_ext_int8(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, dst);
    GGML_ABORT("int8 attention is only supported on NVIDIA GPUs");
}

#endif  // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
