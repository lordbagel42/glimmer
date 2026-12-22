#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-float.cuh"
#include "common-launch.cuh"
#include "convert.cuh"
#include "cp-async.cuh"
#include "mma.cuh"
#include "mmq-few.cuh"
#include "mmq-wide.cuh"
#include "quantize.cuh"

#include <algorithm>
#include <climits>

// Wide MMQ: int8 MMA mat-mul for prompt batches with IQ2_XS or IQ3_S src0.
// The generic MMQ decodes a tile of src0 into shared memory, then multiplies it, and the tensor cores idle during the decoding.
// Here each warp decodes its own 16 src0 rows into the registers of the MMA fragments, so that the decoding of one warp overlaps with the MMAs of others.
// The scale of a sub-block is multiplied into the int8 values of src0 with lookup tables. This rounds them to 1/127 of the largest value that a block can hold,
// an error far below that of the 2 bit quantization. src1 has one scale per 128 values, so that the sums of a stage stay integers.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

using namespace ggml_cuda_mma;

static constexpr int MMQ_WIDE_NROWS     = 16;  // src0 rows of a warp
static constexpr int MMQ_WIDE_NSUB      = 4;   // sub-blocks of 32 values per src1 stage
// int4 per src1 stage and column group: the values, then a scale per column
static constexpr int MMQ_WIDE_NQS_INT4  = (MMQ_WIDE_NSUB / 2) * WARP_SIZE;
static constexpr int MMQ_WIDE_Y_INT4    = MMQ_WIDE_NQS_INT4 + 2;
static constexpr int MMQ_WIDE_NSTAGES_K = QK_K / (32 * MMQ_WIDE_NSUB);         // src1 stages per unit of 256 values
static constexpr int MMQ_WIDE_NSTAGES   = 2;                                   // stages of the src1 ring

// The decoders of the src0 types. The nibbles of an entry of lut_t::sel select the bytes of an entry of lut_t::vals, which has the values of a scale.
// vmax: the largest grid value times the largest scale, stored as 127. d_scale: the factor of the block scale d.
template <ggml_type type_src0> struct mmq_wide_src0;

template <> struct mmq_wide_src0<GGML_TYPE_IQ2_XS> {
    typedef block_iq2_xs   block_t;
    static constexpr float vmax    = 43.0f * 31.0f;
    static constexpr float d_scale = 0.125f * vmax / 127.0f;

    // Bits 0-1 of a nibble are the level of the value, bit 2 is set for a negative value. vals has the positive (x) and the negative (y) values.
    struct lut_t {
        uint32_t sel[512];
        uint2    vals[16];
    };
};

template <> struct mmq_wide_src0<GGML_TYPE_IQ3_S> {
    typedef block_iq3_s    block_t;
    static constexpr float vmax    = 15.0f * 31.0f;
    static constexpr float d_scale = vmax / 127.0f;

    // A nibble is the level of the value. vals has the positive values.
    struct lut_t {
        uint16_t sel[512];
        uint2    vals[16];
    };
};

// ncg: column groups of a tile, nwarps: warps of a block. The wider tiles decode src0 for more columns, the results of a warp must fit into its registers.
template <ggml_type type_src0, int ncg, int nwarps> struct mmq_wide_tile {
    typedef mmq_wide_src0<type_src0> src0_t;
    typedef typename src0_t::block_t block_t;
    typedef typename src0_t::lut_t   lut_t;
    // The src0 blocks are copied from the preceding 16 byte boundary, an odd number of 16 byte chunks avoids bank conflicts.
    static constexpr int             nchunks       = (14 + (int) sizeof(block_t) + 15) / 16;
    static constexpr int             stride        = 16 * (nchunks | 1);
    static constexpr int             ncols         = ncg * MMQ_FEW_NCOLS;
    static constexpr int             nrows         = nwarps * MMQ_WIDE_NROWS;
    static constexpr int             nbytes_y      = MMQ_WIDE_NSTAGES * ncg * MMQ_WIDE_Y_INT4 * (int) sizeof(int4);
    static constexpr int             nbytes_x      = nrows * stride;
    static constexpr int             nbytes_shared = nbytes_y + nbytes_x + (int) sizeof(lut_t);
};

template <ggml_type type_src0> using mmq_wide_tile_128 = mmq_wide_tile<type_src0, 16, 16>;
template <ggml_type type_src0> using mmq_wide_tile_256 = mmq_wide_tile<type_src0, 32, 8>;

#    if defined(CP_ASYNC_AVAILABLE)

template <ggml_type type_src0> static __device__ __forceinline__ int mmq_wide_value(const int v, const int ls) {
    return (int) (float(v * (2 * ls + 1)) * (127.0f / mmq_wide_src0<type_src0>::vmax) + 0.5f);
}

static __device__ __forceinline__ void mmq_wide_init_lut(mmq_wide_src0<GGML_TYPE_IQ2_XS>::lut_t * lut, const int i) {
    const uint64_t grid = iq2xs_grid[i];  // bytes 8, 25, 43
    uint32_t       sel  = 0;
#        pragma unroll
    for (int j = 0; j < 8; ++j) {
        sel |= (uint32_t) ((grid >> (8 * j + 4)) & 0x3) << (4 * j);
    }
    lut->sel[i] = sel;

    if (i < 16) {
        const int v0 = mmq_wide_value<GGML_TYPE_IQ2_XS>(8, i);
        const int v1 = mmq_wide_value<GGML_TYPE_IQ2_XS>(25, i);
        const int v2 = mmq_wide_value<GGML_TYPE_IQ2_XS>(43, i);
        lut->vals[i] =
            make_uint2(v0 | (v1 << 8) | (v2 << 16), (-v0 & 0xFF) | ((-v1 & 0xFF) << 8) | ((-v2 & 0xFF) << 16));
    }
}

static __device__ __forceinline__ void mmq_wide_init_lut(mmq_wide_src0<GGML_TYPE_IQ3_S>::lut_t * lut, const int i) {
    const uint32_t grid = iq3s_grid[i];  // bytes 1, 3, .., 15
    uint32_t       sel  = 0;
#        pragma unroll
    for (int j = 0; j < 4; ++j) {
        sel |= ((grid >> (8 * j + 1)) & 0x7) << (4 * j);
    }
    lut->sel[i] = sel;

    if (i < 16) {
        uint2 vals = make_uint2(0, 0);
#        pragma unroll
        for (int l = 0; l < 4; ++l) {
            vals.x |= mmq_wide_value<GGML_TYPE_IQ3_S>(2 * l + 1, i) << (8 * l);
            vals.y |= mmq_wide_value<GGML_TYPE_IQ3_S>(2 * l + 9, i) << (8 * l);
        }
        lut->vals[i] = vals;
    }
}

// Bit 2 of the nibbles of a grid entry: the 7 stored signs, and an 8th that makes the number of negative values even.
static __device__ __forceinline__ uint32_t mmq_wide_signs(uint32_t signs) {
    signs |= (__popc(signs) & 1) << 7;
    signs = (signs | (signs << 12)) & 0x000F000F;
    signs = (signs | (signs << 6)) & 0x03030303;
    signs = (signs | (signs << 3)) & 0x11111111;
    return signs << 2;
}

// The A fragments of lane (g, t) for sub-block s of a block: the values [4t, 4t + 4) in lo and [16 + 4t, 16 + 4t + 4) in hi.
static __device__ __forceinline__ void mmq_wide_decode(const block_iq2_xs *                           bx,
                                                       const mmq_wide_src0<GGML_TYPE_IQ2_XS>::lut_t * lut,
                                                       const int                                      s,
                                                       int &                                          lo,
                                                       int &                                          hi) {
    const int t   = threadIdx.x % 4;
    const int odd = t & 1;

    // A grid entry has the values of 2 lanes: even lanes decode an entry for lo, odd lanes one for hi, and they exchange the halves.
    const uint32_t q    = bx->qs[4 * s + 2 * odd + t / 2];
    const uint32_t sel    = lut->sel[q & 0x1FF] | mmq_wide_signs(q >> 9);
    const int      scales = bx->scales[s];
    const uint2    vals   = lut->vals[odd ? scales >> 4 : scales & 0x0F];
    const int      v0   = __byte_perm(vals.x, vals.y, sel);
    const int      v1   = __byte_perm(vals.x, vals.y, sel >> 16);
    const int      peer = __shfl_xor_sync(0xFFFFFFFF, odd ? v0 : v1, 1);
    lo                  = odd ? peer : v0;
    hi                  = odd ? v1 : peer;
}

static __device__ __forceinline__ int mmq_wide_decode4(const block_iq3_s *                           bx,
                                                       const mmq_wide_src0<GGML_TYPE_IQ3_S>::lut_t * lut,
                                                       const uint2                                   vals,
                                                       const int                                     s,
                                                       const int                                     j) {
    const uint32_t q     = bx->qs[8 * s + j] | (((uint32_t) bx->qh[s] << (8 - j)) & 0x100);
    const uint32_t signs = bx->signs[4 * s + j / 2] >> (4 * (j % 2));
    const uint32_t v     = __byte_perm(vals.x, vals.y, lut->sel[q]);
    const uint32_t neg   = (0x80808080 - v) ^ 0x80808080;  // no borrow between the bytes, they are at most 127
    const uint32_t mask  = (((signs & 0xF) * 0x00204081) & 0x01010101) * 0xFF;
    return (v & ~mask) | (neg & mask);
}

static __device__ __forceinline__ void mmq_wide_decode(const block_iq3_s *                           bx,
                                                       const mmq_wide_src0<GGML_TYPE_IQ3_S>::lut_t * lut,
                                                       const int                                     s,
                                                       int &                                         lo,
                                                       int &                                         hi) {
    const int   t    = threadIdx.x % 4;
    const uint2 vals = lut->vals[(bx->scales[s / 2] >> (4 * (s % 2))) & 0x0F];
    lo               = mmq_wide_decode4(bx, lut, vals, s, t);
    hi               = mmq_wide_decode4(bx, lut, vals, s, 4 + t);
}

#    endif  // defined(CP_ASYNC_AVAILABLE)

// The blocks split the tiles, ordered (row tile, column tile), and the units of 256 values of the tiles into equal ranges.
// A block that does not reach the end of a tile writes its sums to tmp, mul_mat_q_wide_fixup adds them to the results of the block that does.
static __host__ __device__ int mmq_wide_range_start(const int64_t block, const int64_t nblocks, const int64_t ntotal) {
    return block * ntotal / nblocks;
}

// Each thread quantizes 4 values of one column, each warp the values of a stage with one scale. Columns beyond ne1 are zero.
template <typename src_t>
static __global__ void quantize_mmq_wide(const src_t * x_ptr,
                                         int4 *        y_ptr,
                                         const int     ne0,
                                         const int64_t stride_col,
                                         const int     ne1) {
    static_assert(32 * MMQ_WIDE_NSUB == 4 * WARP_SIZE, "a warp quantizes a stage");
    ggml_cuda_pdl_lc();
    const src_t * GGML_CUDA_RESTRICT x = x_ptr;
    int4 * GGML_CUDA_RESTRICT        y = y_ptr;

    const int i0 = (blockDim.x * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= ne0) {
        return;
    }
    ggml_cuda_pdl_sync();

    float xi[4] = { 0.0f };
    float amax  = 0.0f;
    if ((int) blockIdx.x < ne1) {
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            xi[i] = ggml_cuda_cast<float>(x[int64_t(blockIdx.x) * stride_col + i0 + i]);
            amax  = fmaxf(amax, fabsf(xi[i]));
        }
    }
    amax = warp_reduce_max(amax);

    const float d     = amax / 127.0f;
    const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    const char4 q =
        make_char4(roundf(xi[0] * d_inv), roundf(xi[1] * d_inv), roundf(xi[2] * d_inv), roundf(xi[3] * d_inv));

    const int lane = threadIdx.x % WARP_SIZE;
    const int g    = blockIdx.x % MMQ_FEW_NCOLS;
    int4 *    yg = y + (int64_t(i0 / (32 * MMQ_WIDE_NSUB)) * (gridDim.x / MMQ_FEW_NCOLS) + blockIdx.x / MMQ_FEW_NCOLS) *
                           MMQ_WIDE_Y_INT4;
    ggml_cuda_memcpy_1<4>((int *) (yg + lane / 16 * WARP_SIZE + 4 * g + lane % 4) + lane % 16 / 4, &q);
    if (lane == 0) {
        ((float *) (yg + MMQ_WIDE_NQS_INT4))[g] = d;
    }
}

template <ggml_type type_dst, typename wide_tile>
__launch_bounds__(wide_tile::nrows / MMQ_WIDE_NROWS * WARP_SIZE, 1) static __global__ void mul_mat_q_wide(
    const char *  x_ptr,
    const int4 *  y_ptr,
    void *        dst_ptr,
    float *       tmp_ptr,
    const int     nunits,
    const int     nrows_x,
    const int     ncols_dst,
    const int64_t stride_row_x,
    const int     stride_col_dst) {
#    if defined(CP_ASYNC_AVAILABLE)
    typedef ggml_cuda_float_type_t<type_dst> dst_t;
    typedef typename wide_tile::block_t      block_t;
    typedef typename wide_tile::lut_t        lut_t;

    const char * GGML_CUDA_RESTRICT x   = x_ptr;
    const int4 * GGML_CUDA_RESTRICT y   = y_ptr;
    dst_t * GGML_CUDA_RESTRICT      dst = (dst_t *) dst_ptr;
    float * GGML_CUDA_RESTRICT      tmp = tmp_ptr;

    constexpr int nthreads = wide_tile::nrows / MMQ_WIDE_NROWS * WARP_SIZE;
    constexpr int nrows    = wide_tile::nrows;
    constexpr int ncg_tile = wide_tile::ncols / MMQ_FEW_NCOLS;
    constexpr int ny_stage = ncg_tile * MMQ_WIDE_Y_INT4;

    extern __shared__ char data_mmq_wide[];
    int4 *                 ys  = (int4 *) data_mmq_wide;
    char *                 xs  = data_mmq_wide + wide_tile::nbytes_y;
    lut_t *                lut = (lut_t *) (xs + wide_tile::nbytes_x);

    const int tid = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int g   = threadIdx.x / 4;
    const int t   = threadIdx.x % 4;

    for (int i = tid; i < 512; i += nthreads) {
        mmq_wide_init_lut(lut, i);
    }
    ggml_cuda_pdl_sync();

    const int ncg    = (ncols_dst + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;
    const int ntj    = (ncg + ncg_tile - 1) / ncg_tile;
    const int nti    = (nrows_x + nrows - 1) / nrows;
    const int ntotal = nti * ntj * nunits;

    int       iu_total = mmq_wide_range_start(blockIdx.x, gridDim.x, ntotal);
    const int iu_stop  = mmq_wide_range_start(blockIdx.x + 1, gridDim.x, ntotal);

    while (iu_total < iu_stop) {
        const int it   = iu_total / nunits;
        const int iu0  = iu_total % nunits;
        const int iu1  = min(nunits, iu0 + iu_stop - iu_total);
        const int row0 = (it / ntj) * nrows + threadIdx.y * MMQ_WIDE_NROWS;
        const int cg0  = (it % ntj) * ncg_tile;

        const auto row_ptr = [&](const int i) {
            return x + int64_t(min(row0 + i, nrows_x - 1)) * stride_row_x;
        };
        char * xs_warp = xs + threadIdx.y * MMQ_WIDE_NROWS * wide_tile::stride;

        const auto load_x = [&](const int iu) {
#        pragma unroll
            for (int c0 = 0; c0 < MMQ_WIDE_NROWS * wide_tile::nchunks; c0 += WARP_SIZE) {
                const int       c   = c0 + threadIdx.x;
                const int       i   = c / wide_tile::nchunks;
                const int       ic  = c % wide_tile::nchunks;
                const uintptr_t src = (uintptr_t) (row_ptr(i) + int64_t(iu) * sizeof(block_t));
                // The chunks with data of the block, they are inside the allocation, which ggml aligns and pads to 128 bytes.
                if (16 * ic < int(src % 16) + int(sizeof(block_t))) {
                    cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(xs_warp + i * wide_tile::stride + 16 * ic),
                                      (const void *) (src - src % 16 + 16 * ic));
                }
            }
        };
        const auto load_y = [&](const int is) {
            const int4 * yu   = y + (int64_t(is) * ncg + cg0) * MMQ_WIDE_Y_INT4;
            int4 *       ys_s = ys + (is % MMQ_WIDE_NSTAGES) * ny_stage;
#        pragma unroll
            for (int l0 = 0; l0 < ny_stage; l0 += nthreads) {
                const int l = l0 + tid;
                if (l < ny_stage && cg0 + l / MMQ_WIDE_Y_INT4 < ncg) {
                    cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(ys_s + l), yu + l);
                }
            }
        };

        const int is0 = iu0 * MMQ_WIDE_NSTAGES_K;
        const int is1 = iu1 * MMQ_WIDE_NSTAGES_K;

        float sum[ncg_tile][4] = { { 0.0f } };

        load_x(iu0);
        load_y(is0);
        cp_async_commit_group();

        tile<16, 8, int> A[QK_K / 32];  // of a unit
        float            dx[2];

        for (int iu = iu0; iu < iu1; ++iu) {
#        pragma unroll
            for (int h = 0; h < MMQ_WIDE_NSTAGES_K; ++h) {
                const int is = iu * MMQ_WIDE_NSTAGES_K + h;

                cp_async_wait_group<0>();
                __syncthreads();

                // No warp uses the preceding src1 stage anymore, the next stage replaces it.
                if (is + 1 < is1) {
                    load_y(is + 1);
                    cp_async_commit_group();
                }

                // Decode the blocks of the unit, then the next blocks replace them. A warp uses only its own blocks.
                if (h == 0) {
#        pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const int       i      = g + 8 * r;
                        const int       offset = (uintptr_t) (row_ptr(i) + int64_t(iu) * sizeof(block_t)) % 16;
                        const block_t * bx     = (const block_t *) (xs_warp + i * wide_tile::stride + offset);
                        dx[r]                  = __half2float(bx->d) * wide_tile::src0_t::d_scale;
#        pragma unroll
                        for (int v = 0; v < QK_K / 32; ++v) {
                            mmq_wide_decode(bx, lut, v, A[v].x[r], A[v].x[2 + r]);
                        }
                    }
                    if (iu + 1 < iu1) {
                        __syncwarp();
                        load_x(iu + 1);
                        cp_async_commit_group();
                    }
                }

                const int4 * ys_stage = ys + (is % MMQ_WIDE_NSTAGES) * ny_stage;
#        pragma unroll
                for (int c = 0; c < ncg_tile; ++c) {
                    const int4 * yc = ys_stage + c * MMQ_WIDE_Y_INT4;
                    const float2 dy = ((const float2 *) (yc + MMQ_WIDE_NQS_INT4))[t];  // of the columns 2t and 2t + 1

                    // The sums start at the bits of a float whose unit in the last place is 1, a subtraction then converts them.
                    // This is faster than a conversion instruction. The sums are less than 2^22: 32*MMQ_WIDE_NSUB products of 7 bit values.
                    static_assert(32 * MMQ_WIDE_NSUB * 127 * 127 < (1 << 22), "the sums do not fit into the mantissa");
                    constexpr float  bias = 12582912.0f;  // 1.5*2^23
                    tile<16, 8, int> C;
#        pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        C.x[l] = __float_as_int(bias);
                    }
#        pragma unroll
                    for (int j = 0; j < MMQ_WIDE_NSUB / 2; ++j) {
                        const int4      q = yc[j * WARP_SIZE + threadIdx.x];
                        tile<8, 8, int> B;
                        B.x[0] = q.x;
                        B.x[1] = q.y;
                        mma(C, A[MMQ_WIDE_NSUB * h + 2 * j + 0], B);
                        B.x[0] = q.z;
                        B.x[1] = q.w;
                        mma(C, A[MMQ_WIDE_NSUB * h + 2 * j + 1], B);
                    }
#        pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        sum[c][l] += (__int_as_float(C.x[l]) - bias) * (l % 2 == 0 ? dy.x : dy.y) * dx[l / 2];
                    }
                }
            }
        }
        __syncthreads();
        cp_async_wait_all();

        const bool    end    = iu1 == nunits;
        float * const tmp_bl = tmp + int64_t(blockIdx.x) * nrows * wide_tile::ncols;
#        pragma unroll
        for (int c = 0; c < ncg_tile; ++c) {
#        pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int i = tile<16, 8, int>::get_i(l);
                const int j = c * MMQ_FEW_NCOLS + tile<16, 8, int>::get_j(l);
                if (row0 + i < nrows_x && cg0 * MMQ_FEW_NCOLS + j < ncols_dst) {
                    if (end) {
                        dst[int64_t(cg0 * MMQ_FEW_NCOLS + j) * stride_col_dst + row0 + i] =
                            ggml_cuda_cast<dst_t>(sum[c][l]);
                    } else {
                        tmp_bl[j * nrows + threadIdx.y * MMQ_WIDE_NROWS + i] = sum[c][l];
                    }
                }
            }
        }

        iu_total += iu1 - iu0;
    }
#    else
    GGML_UNUSED_VARS(x_ptr, y_ptr, dst_ptr, tmp_ptr, nunits, nrows_x, ncols_dst, stride_row_x, stride_col_dst);
    NO_DEVICE_CODE;
#    endif  // defined(CP_ASYNC_AVAILABLE)
}

// Adds the sums of the preceding blocks to the first tile that a block of mul_mat_q_wide completes.
template <ggml_type type_dst, typename wide_tile>
static __global__ void mul_mat_q_wide_fixup(void *        dst_ptr,
                                            const float * tmp_ptr,
                                            const int     nunits,
                                            const int     nrows_x,
                                            const int     ncols_dst,
                                            const int     stride_col_dst) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;
    constexpr int                            nrows = wide_tile::nrows;
    constexpr int                            ncols = wide_tile::ncols;

    dst_t * GGML_CUDA_RESTRICT       dst = (dst_t *) dst_ptr;
    const float * GGML_CUDA_RESTRICT tmp = tmp_ptr;

    const int ntj    = (ncols_dst + ncols - 1) / ncols;
    const int nti    = (nrows_x + nrows - 1) / nrows;
    const int ntotal = nti * ntj * nunits;
    const int start  = mmq_wide_range_start(blockIdx.x, gridDim.x, ntotal);
    const int stop   = mmq_wide_range_start(blockIdx.x + 1, gridDim.x, ntotal);
    const int it     = start / nunits;
    if (start % nunits == 0 || stop < (it + 1) * nunits) {
        return;
    }
    ggml_cuda_pdl_sync();

    const int row0 = (it / ntj) * nrows;
    const int col0 = (it % ntj) * ncols;
    for (int l = blockIdx.y * blockDim.x + threadIdx.x; l < nrows * ncols; l += gridDim.y * blockDim.x) {
        const int i = l % nrows;
        const int j = l / nrows;
        if (row0 + i >= nrows_x || col0 + j >= ncols_dst) {
            continue;
        }
        float sum = 0.0f;
        for (int b = (int) blockIdx.x - 1; b >= 0; --b) {
            const int b_start = mmq_wide_range_start(b, gridDim.x, ntotal);
            if (b_start < mmq_wide_range_start(b + 1, gridDim.x, ntotal)) {
                sum += tmp[int64_t(b) * nrows * ncols + l];
            }
            if (b_start <= it * nunits) {
                break;
            }
        }
        dst_t & result = dst[int64_t(col0 + j) * stride_col_dst + row0 + i];
        result         = ggml_cuda_cast<dst_t>(ggml_cuda_cast<float>(result) + sum);
    }
}

template <ggml_type type_dst, typename wide_tile>
static void launch_mul_mat_q_wide(ggml_backend_cuda_context & ctx,
                                  const ggml_tensor *         src0,
                                  const int4 *                src1_q,
                                  ggml_tensor *               dst) {
    const int nblocks        = ggml_cuda_info().devices[ctx.device].nsm;
    const int nunits         = src0->ne[0] / QK_K;
    const int nrows_x        = src0->ne[1];
    const int ncols_dst      = dst->ne[1];
    const int stride_col_dst = dst->nb[1] / ggml_type_size(dst->type);

    ggml_cuda_pool_alloc<float> tmp(ctx.pool(), size_t(nblocks) * wide_tile::nrows * wide_tile::ncols);

    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q_wide<type_dst, wide_tile>), wide_tile::nbytes_shared);
    const ggml_cuda_kernel_launch_params params(dim3(nblocks, 1, 1),
                                                dim3(WARP_SIZE, wide_tile::nrows / MMQ_WIDE_NROWS, 1),
                                                wide_tile::nbytes_shared, ctx.stream());
    ggml_cuda_kernel_launch(mul_mat_q_wide<type_dst, wide_tile>, params, (const char *) src0->data, src1_q, dst->data,
                            tmp.get(), nunits, nrows_x, ncols_dst, (int64_t) src0->nb[1], stride_col_dst);

    const ggml_cuda_kernel_launch_params params_fixup(dim3(nblocks, wide_tile::nrows * wide_tile::ncols / 1024, 1),
                                                      dim3(256, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(mul_mat_q_wide_fixup<type_dst, wide_tile>, params_fixup, dst->data, tmp.get(), nunits,
                            nrows_x, ncols_dst, stride_col_dst);
}

template <ggml_type type_src0>
static void launch_mul_mat_q_wide(ggml_backend_cuda_context & ctx,
                                  const ggml_tensor *         src0,
                                  const int4 *                src1_q,
                                  ggml_tensor *               dst) {
    // The wider tiles are faster if at least 3/4 of their columns are used.
    const bool wider = 4 * dst->ne[1] >= 3 * GGML_PAD(dst->ne[1], mmq_wide_tile_256<type_src0>::ncols);
    if (dst->type == GGML_TYPE_BF16) {
        if (wider) {
            launch_mul_mat_q_wide<GGML_TYPE_BF16, mmq_wide_tile_256<type_src0>>(ctx, src0, src1_q, dst);
        } else {
            launch_mul_mat_q_wide<GGML_TYPE_BF16, mmq_wide_tile_128<type_src0>>(ctx, src0, src1_q, dst);
        }
    } else {
        if (wider) {
            launch_mul_mat_q_wide<GGML_TYPE_F32, mmq_wide_tile_256<type_src0>>(ctx, src0, src1_q, dst);
        } else {
            launch_mul_mat_q_wide<GGML_TYPE_F32, mmq_wide_tile_128<type_src0>>(ctx, src0, src1_q, dst);
        }
    }
}

void ggml_cuda_mul_mat_q_wide(ggml_backend_cuda_context & ctx,
                              const ggml_tensor *         src0,
                              const ggml_tensor *         src1,
                              ggml_tensor *               dst) {
    const int64_t ne00 = src0->ne[0];
    const int64_t ncg  = (src1->ne[1] + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;

    ggml_cuda_pool_alloc<int4> src1_q(ctx.pool(), ne00 / (32 * MMQ_WIDE_NSUB) * ncg * MMQ_WIDE_Y_INT4);

    const int                            nthreads = 256;
    const dim3                           grid(ncg * MMQ_FEW_NCOLS, (ne00 + 4 * nthreads - 1) / (4 * nthreads), 1);
    const ggml_cuda_kernel_launch_params params(grid, dim3(nthreads, 1, 1), 0, ctx.stream());
    const int64_t                        stride_col = src1->nb[1] / src1->nb[0];
    if (src1->type == GGML_TYPE_BF16) {
        ggml_cuda_kernel_launch(quantize_mmq_wide<ggml_cuda_float_type_t<GGML_TYPE_BF16>>, params,
                                (const ggml_cuda_float_type_t<GGML_TYPE_BF16> *) src1->data, src1_q.get(), (int) ne00,
                                stride_col, (int) src1->ne[1]);
    } else {
        ggml_cuda_kernel_launch(quantize_mmq_wide<float>, params, (const float *) src1->data, src1_q.get(), (int) ne00,
                                stride_col, (int) src1->ne[1]);
    }

    if (src0->type == GGML_TYPE_IQ2_XS) {
        launch_mul_mat_q_wide<GGML_TYPE_IQ2_XS>(ctx, src0, src1_q.get(), dst);
    } else {
        launch_mul_mat_q_wide<GGML_TYPE_IQ3_S>(ctx, src0, src1_q.get(), dst);
    }
}

bool ggml_cuda_should_use_mmq_wide(const ggml_tensor * src0,
                                   const ggml_tensor * src1,
                                   const ggml_tensor * dst,
                                   const int           cc) {
#    ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#    endif  // GGML_CUDA_FORCE_CUBLAS
    // only measured on Ada Lovelace
    if (cc != GGML_CUDA_CC_ADA_LOVELACE || (src0->type != GGML_TYPE_IQ2_XS && src0->type != GGML_TYPE_IQ3_S)) {
        return false;
    }
    if (ggml_cuda_info().devices[ggml_cuda_get_device()].smpbo <
        (size_t) std::max(mmq_wide_tile_256<GGML_TYPE_IQ2_XS>::nbytes_shared,
                          mmq_wide_tile_256<GGML_TYPE_IQ3_S>::nbytes_shared)) {
        return false;
    }
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) ||
        (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16)) {
        return false;
    }
    if (src0->nb[0] != ggml_type_size(src0->type) || src1->nb[0] != ggml_type_size(src1->type) ||
        dst->nb[0] != ggml_type_size(dst->type)) {
        return false;
    }
    if (src0->ne[2] * src0->ne[3] != 1 || src1->ne[2] * src1->ne[3] != 1 || !ggml_cuda_is_aligned(src0, 2) ||
        !ggml_cuda_is_aligned(src1, 16)) {
        return false;
    }
    // The generic MMQ has narrower tiles, so at least 3/4 of the columns of the tiles must be used. It is also faster for small products.
    constexpr int64_t min_work     = 5000000000;
    const int64_t     ncols        = src1->ne[1];
    const int64_t     ncols_padded = GGML_PAD(ncols, mmq_wide_tile_128<GGML_TYPE_IQ2_XS>::ncols);
    return 4 * ncols >= 3 * ncols_padded && src0->ne[0] * src0->ne[1] * ncols >= min_work &&
           src0->ne[0] / QK_K * (src0->ne[1] / mmq_wide_tile_256<GGML_TYPE_IQ2_XS>::nrows + 1) *
                   (ncols_padded / mmq_wide_tile_128<GGML_TYPE_IQ2_XS>::ncols) <
               INT_MAX;
}

#else

bool ggml_cuda_should_use_mmq_wide(const ggml_tensor * src0,
                                   const ggml_tensor * src1,
                                   const ggml_tensor * dst,
                                   const int           cc) {
    GGML_UNUSED_VARS(src0, src1, dst, cc);
    return false;
}

void ggml_cuda_mul_mat_q_wide(ggml_backend_cuda_context & ctx,
                              const ggml_tensor *         src0,
                              const ggml_tensor *         src1,
                              ggml_tensor *               dst) {
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
    GGML_ABORT("wide MMQ is only supported on NVIDIA GPUs");
}

#endif  // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
