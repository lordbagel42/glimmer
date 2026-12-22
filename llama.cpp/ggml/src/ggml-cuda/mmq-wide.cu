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

#include <climits>

// Wide MMQ: int8 MMA mat-mul for prompt batches with IQ2_XS src0.
// The generic MMQ decodes a tile of src0 into shared memory, then multiplies it, and the tensor cores idle during the decoding.
// Here each warp decodes its own 16 src0 rows into the registers of the MMA fragments, so that the decoding of one warp overlaps with the MMAs of others.
// The scale of a sub-block is multiplied into the int8 values of src0 with lookup tables. This rounds them to 1/127 of the largest value that a block can hold,
// an error far below that of the 2 bit quantization, and leaves one FMA per 32 values and result instead of three.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

using namespace ggml_cuda_mma;

static constexpr int MMQ_WIDE_NCG    = 16;                                     // column groups of a tile
static constexpr int MMQ_WIDE_NCOLS  = MMQ_WIDE_NCG * MMQ_FEW_NCOLS;           // src1 columns of a tile
static constexpr int MMQ_WIDE_NROWS  = 16;                                     // src0 rows of a warp
static constexpr int MMQ_WIDE_NSUB   = 4;                                      // sub-blocks of 32 values per src1 stage
static constexpr int MMQ_WIDE_Y_INT4 = (MMQ_WIDE_NSUB / 2) * (WARP_SIZE + 4);  // int4 per src1 stage and column group
static constexpr int MMQ_WIDE_NSTAGES_K = QK_K / (32 * MMQ_WIDE_NSUB);         // src1 stages per unit of 256 values
static constexpr int MMQ_WIDE_NSTAGES   = 2;                                   // stages of the src0 and src1 rings

static constexpr int MMQ_WIDE_NWARPS     = 16;
static constexpr int MMQ_WIDE_NROWS_TILE = MMQ_WIDE_NWARPS * MMQ_WIDE_NROWS;
// The src0 blocks are copied from the preceding 16 byte boundary, an odd number of 16 byte chunks avoids bank conflicts.
static constexpr int MMQ_WIDE_NCHUNKS    = (14 + (int) sizeof(block_iq2_xs) + 15) / 16;
static constexpr int MMQ_WIDE_STRIDE     = 16 * (MMQ_WIDE_NCHUNKS | 1);

// sel | sign has 8 nibbles that select a byte of vals: bits 0-1 are the level of the grid value, bit 2 is the sign.
// vals has the 3 positive (x) and the 3 negative (y) values of each scale.
struct mmq_wide_lut {
    uint32_t sel[512];
    uint32_t sign[128];
    uint2    vals[16];
};

// The largest grid value times the largest scale 2*15 + 1, stored as 127.
static constexpr float MMQ_WIDE_VMAX = 43.0f * 31.0f;

static constexpr int MMQ_WIDE_NBYTES_Y      = MMQ_WIDE_NSTAGES * MMQ_WIDE_NCG * MMQ_WIDE_Y_INT4 * (int) sizeof(int4);
static constexpr int MMQ_WIDE_NBYTES_X      = MMQ_WIDE_NSTAGES * MMQ_WIDE_NROWS_TILE * MMQ_WIDE_STRIDE;
static constexpr int MMQ_WIDE_NBYTES_SHARED = MMQ_WIDE_NBYTES_Y + MMQ_WIDE_NBYTES_X + (int) sizeof(mmq_wide_lut);

#    if defined(CP_ASYNC_AVAILABLE)

static __device__ __forceinline__ int mmq_wide_value(const int v, const int ls) {
    return (int) (float(v * (2 * ls + 1)) * (127.0f / MMQ_WIDE_VMAX) + 0.5f);
}

static __device__ __forceinline__ void mmq_wide_init_lut(mmq_wide_lut * lut, const int tid) {
    static_assert(MMQ_WIDE_NWARPS * WARP_SIZE == 512, "each thread sets one entry");
    const uint64_t grid = iq2xs_grid[tid];  // bytes 8, 25, 43
    uint32_t       sel  = 0;
#        pragma unroll
    for (int j = 0; j < 8; ++j) {
        sel |= (uint32_t) ((grid >> (8 * j + 4)) & 0x3) << (4 * j);
    }
    lut->sel[tid] = sel;

    if (tid < 128) {
        const uint32_t signs = tid | (__popc(tid) & 1) << 7;
        uint32_t       sign  = 0;
#        pragma unroll
        for (int j = 0; j < 8; ++j) {
            sign |= ((signs >> j) & 1) << (4 * j + 2);
        }
        lut->sign[tid] = sign;
    }
    if (tid < 16) {
        const int v[3] = { mmq_wide_value(8, tid), mmq_wide_value(25, tid), mmq_wide_value(43, tid) };
        lut->vals[tid] = make_uint2(v[0] | (v[1] << 8) | (v[2] << 16),
                                    (-v[0] & 0xFF) | ((-v[1] & 0xFF) << 8) | ((-v[2] & 0xFF) << 16));
    }
}

// The A fragments of lane (g, t) for sub-block s of a row: the values [4t, 4t + 4) in lo and [16 + 4t, 16 + 4t + 4) in hi.
static __device__ __forceinline__ void mmq_wide_decode(const block_iq2_xs * bx,
                                                       const mmq_wide_lut * lut,
                                                       const int            s,
                                                       int &                lo,
                                                       int &                hi) {
    const int t   = threadIdx.x % 4;
    const int odd = t & 1;

    // A grid entry has the values of 2 lanes: even lanes decode an entry for lo, odd lanes one for hi, and they exchange the halves.
    const uint32_t q    = bx->qs[4 * s + 2 * odd + t / 2];
    const uint32_t sel  = lut->sel[q & 0x1FF] | lut->sign[q >> 9];
    const int      ls   = bx->scales[s];
    const uint2    vals = lut->vals[odd ? ls >> 4 : ls & 0x0F];
    const int      v0   = __byte_perm(vals.x, vals.y, sel);
    const int      v1   = __byte_perm(vals.x, vals.y, sel >> 16);
    const int      peer = __shfl_xor_sync(0xFFFFFFFF, odd ? v0 : v1, 1);
    lo                  = odd ? peer : v0;
    hi                  = odd ? v1 : peer;
}

#    endif  // defined(CP_ASYNC_AVAILABLE)

// The blocks split the tiles, ordered (row tile, column tile), and the units of 256 values of the tiles into equal ranges.
// A block that does not reach the end of a tile writes its sums to tmp, mul_mat_q_wide_fixup adds them to the results of the block that does.
static __host__ __device__ int mmq_wide_range_start(const int64_t block, const int64_t nblocks, const int64_t ntotal) {
    return block * ntotal / nblocks;
}

template <ggml_type type_dst>
__launch_bounds__(MMQ_WIDE_NWARPS * WARP_SIZE, 1) static __global__ void mul_mat_q_wide(const char *  x_ptr,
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

    const char * GGML_CUDA_RESTRICT x   = x_ptr;
    const int4 * GGML_CUDA_RESTRICT y   = y_ptr;
    dst_t * GGML_CUDA_RESTRICT      dst = (dst_t *) dst_ptr;
    float * GGML_CUDA_RESTRICT      tmp = tmp_ptr;

    constexpr int nthreads = MMQ_WIDE_NWARPS * WARP_SIZE;
    constexpr int nrows    = MMQ_WIDE_NROWS_TILE;
    constexpr int ny_stage = MMQ_WIDE_NCG * MMQ_WIDE_Y_INT4;

    extern __shared__ char data_mmq_wide[];
    int4 *                 ys  = (int4 *) data_mmq_wide;
    char *                 xs  = data_mmq_wide + MMQ_WIDE_NBYTES_Y;
    mmq_wide_lut *         lut = (mmq_wide_lut *) (xs + MMQ_WIDE_NBYTES_X);

    const int tid = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int g   = threadIdx.x / 4;
    const int t   = threadIdx.x % 4;

    mmq_wide_init_lut(lut, tid);
    ggml_cuda_pdl_sync();

    const int ncg    = (ncols_dst + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;
    const int ntj    = (ncg + MMQ_WIDE_NCG - 1) / MMQ_WIDE_NCG;
    const int nti    = (nrows_x + nrows - 1) / nrows;
    const int ntotal = nti * ntj * nunits;

    int       iu_total = mmq_wide_range_start(blockIdx.x, gridDim.x, ntotal);
    const int iu_stop  = mmq_wide_range_start(blockIdx.x + 1, gridDim.x, ntotal);

    while (iu_total < iu_stop) {
        const int it   = iu_total / nunits;
        const int iu0  = iu_total % nunits;
        const int iu1  = min(nunits, iu0 + iu_stop - iu_total);
        const int row0 = (it / ntj) * nrows + threadIdx.y * MMQ_WIDE_NROWS;
        const int cg0  = (it % ntj) * MMQ_WIDE_NCG;

        const auto row_ptr = [&](const int i) {
            return x + int64_t(min(row0 + i, nrows_x - 1)) * stride_row_x;
        };
        char * xs_warp = xs + threadIdx.y * MMQ_WIDE_NROWS * MMQ_WIDE_STRIDE;

        const auto load_x = [&](const int iu) {
            char * xs_stage = xs_warp + (iu % MMQ_WIDE_NSTAGES) * nrows * MMQ_WIDE_STRIDE;
#        pragma unroll
            for (int c0 = 0; c0 < MMQ_WIDE_NROWS * MMQ_WIDE_NCHUNKS; c0 += WARP_SIZE) {
                const int       c   = c0 + threadIdx.x;
                const int       i   = c / MMQ_WIDE_NCHUNKS;
                const int       ic  = c % MMQ_WIDE_NCHUNKS;
                const uintptr_t src = (uintptr_t) (row_ptr(i) + int64_t(iu) * sizeof(block_iq2_xs));
                // The chunks with data of the block, they are inside the allocation, which ggml aligns and pads to 128 bytes.
                if (16 * ic < int(src % 16) + int(sizeof(block_iq2_xs))) {
                    cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(xs_stage + i * MMQ_WIDE_STRIDE + 16 * ic),
                                      (const void *) (src - src % 16 + 16 * ic));
                }
            }
        };
        const auto load_y = [&](const int is) {
            const int    iu   = is / MMQ_WIDE_NSTAGES_K;
            const int    j    = (is % MMQ_WIDE_NSTAGES_K) * (MMQ_WIDE_NSUB / 2);
            const int4 * yu   = y + (int64_t(iu) * ncg + cg0) * MMQ_FEW_Q8_1_INT4;
            int4 *       ys_s = ys + (is % MMQ_WIDE_NSTAGES) * ny_stage;
#        pragma unroll
            for (int l0 = 0; l0 < ny_stage; l0 += nthreads) {
                const int l = l0 + tid;
                const int c = l / MMQ_WIDE_Y_INT4;
                const int m = l % MMQ_WIDE_Y_INT4;
                if (l < ny_stage && cg0 + c < ncg) {
                    constexpr int nqs = (MMQ_WIDE_NSUB / 2) * WARP_SIZE;
                    const int     md  = m - nqs;  // the ds are ordered (t, j)
                    const int src = m < nqs ?
                                        j * WARP_SIZE + m :
                                        4 * WARP_SIZE + 4 * (md / (MMQ_WIDE_NSUB / 2)) + j + md % (MMQ_WIDE_NSUB / 2);
                    cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(ys_s + l), yu + c * MMQ_FEW_Q8_1_INT4 + src);
                }
            }
        };

        const int is0 = iu0 * MMQ_WIDE_NSTAGES_K;
        const int is1 = iu1 * MMQ_WIDE_NSTAGES_K;

        float sum[MMQ_WIDE_NCG][4] = { { 0.0f } };

        load_x(iu0);
        load_y(is0);
        cp_async_commit_group();

        for (int is = is0; is < is1; ++is) {
            const int iu = is / MMQ_WIDE_NSTAGES_K;

            // The preceding stage is not used anymore.
            if (is + 1 < is1) {
                if ((is + 1) % MMQ_WIDE_NSTAGES_K == 0) {
                    load_x(iu + 1);
                }
                load_y(is + 1);
            }
            cp_async_commit_group();
            cp_async_wait_group<MMQ_WIDE_NSTAGES - 1>();
            __syncthreads();

            tile<16, 8, int> A[MMQ_WIDE_NSUB];
            float            dx[2];
#        pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int            i      = g + 8 * r;
                const int            offset = (uintptr_t) (row_ptr(i) + int64_t(iu) * sizeof(block_iq2_xs)) % 16;
                const block_iq2_xs * bx =
                    (const block_iq2_xs *) (xs_warp + (iu % MMQ_WIDE_NSTAGES) * nrows * MMQ_WIDE_STRIDE +
                                            i * MMQ_WIDE_STRIDE + offset);
                dx[r] = __half2float(bx->d) * (0.125f * MMQ_WIDE_VMAX / 127.0f);
#        pragma unroll
                for (int v = 0; v < MMQ_WIDE_NSUB; ++v) {
                    mmq_wide_decode(bx, lut, (is % MMQ_WIDE_NSTAGES_K) * MMQ_WIDE_NSUB + v, A[v].x[r], A[v].x[2 + r]);
                }
            }

            const int4 * ys_stage = ys + (is % MMQ_WIDE_NSTAGES) * ny_stage;
#        pragma unroll
            for (int c = 0; c < MMQ_WIDE_NCG; ++c) {
                const int4 * yc = ys_stage + c * MMQ_WIDE_Y_INT4;

                tile<8, 8, int> B[MMQ_WIDE_NSUB];
                float2          dy[MMQ_WIDE_NSUB];  // of the columns 2t and 2t + 1
#        pragma unroll
                for (int j = 0; j < MMQ_WIDE_NSUB / 2; ++j) {
                    const int4   q    = yc[j * WARP_SIZE + threadIdx.x];
                    const float4 d    = ((const float4 *) yc)[(MMQ_WIDE_NSUB / 2) * (WARP_SIZE + t) + j];
                    B[2 * j + 0].x[0] = q.x;
                    B[2 * j + 0].x[1] = q.y;
                    B[2 * j + 1].x[0] = q.z;
                    B[2 * j + 1].x[1] = q.w;
                    dy[2 * j + 0]     = make_float2(d.x, d.y);
                    dy[2 * j + 1]     = make_float2(d.z, d.w);
                }

                float acc[4] = { 0.0f };
#        pragma unroll
                for (int v = 0; v < MMQ_WIDE_NSUB; ++v) {
                    tile<16, 8, int> C;
                    mma(C, A[v], B[v]);
#        pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        acc[l] += C.x[l] * (l % 2 == 0 ? dy[v].x : dy[v].y);
                    }
                }
#        pragma unroll
                for (int l = 0; l < 4; ++l) {
                    sum[c][l] += acc[l] * dx[l / 2];
                }
            }

            __syncthreads();
        }
        cp_async_wait_all();

        const bool    end    = iu1 == nunits;
        float * const tmp_bl = tmp + int64_t(blockIdx.x) * nrows * MMQ_WIDE_NCOLS;
#        pragma unroll
        for (int c = 0; c < MMQ_WIDE_NCG; ++c) {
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
template <ggml_type type_dst>
static __global__ void mul_mat_q_wide_fixup(void *        dst_ptr,
                                            const float * tmp_ptr,
                                            const int     nunits,
                                            const int     nrows_x,
                                            const int     ncols_dst,
                                            const int     stride_col_dst) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;
    constexpr int                            nrows = MMQ_WIDE_NROWS_TILE;

    dst_t * GGML_CUDA_RESTRICT       dst = (dst_t *) dst_ptr;
    const float * GGML_CUDA_RESTRICT tmp = tmp_ptr;

    const int ntj    = (ncols_dst + MMQ_WIDE_NCOLS - 1) / MMQ_WIDE_NCOLS;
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
    const int col0 = (it % ntj) * MMQ_WIDE_NCOLS;
    for (int l = blockIdx.y * blockDim.x + threadIdx.x; l < nrows * MMQ_WIDE_NCOLS; l += gridDim.y * blockDim.x) {
        const int i = l % nrows;
        const int j = l / nrows;
        if (row0 + i >= nrows_x || col0 + j >= ncols_dst) {
            continue;
        }
        float sum = 0.0f;
        for (int b = (int) blockIdx.x - 1; b >= 0; --b) {
            const int b_start = mmq_wide_range_start(b, gridDim.x, ntotal);
            if (b_start < mmq_wide_range_start(b + 1, gridDim.x, ntotal)) {
                sum += tmp[int64_t(b) * nrows * MMQ_WIDE_NCOLS + l];
            }
            if (b_start <= it * nunits) {
                break;
            }
        }
        dst_t & result = dst[int64_t(col0 + j) * stride_col_dst + row0 + i];
        result         = ggml_cuda_cast<dst_t>(ggml_cuda_cast<float>(result) + sum);
    }
}

template <ggml_type type_dst>
static void launch_mul_mat_q_wide(ggml_backend_cuda_context & ctx,
                                  const ggml_tensor *         src0,
                                  const int4 *                src1_q,
                                  ggml_tensor *               dst) {
    const int nblocks        = ggml_cuda_info().devices[ctx.device].nsm;
    const int nunits         = src0->ne[0] / QK_K;
    const int nrows_x        = src0->ne[1];
    const int ncols_dst      = dst->ne[1];
    const int stride_col_dst = dst->nb[1] / ggml_type_size(dst->type);

    ggml_cuda_pool_alloc<float> tmp(ctx.pool(), size_t(nblocks) * MMQ_WIDE_NROWS_TILE * MMQ_WIDE_NCOLS);

    CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_q_wide<type_dst>, MMQ_WIDE_NBYTES_SHARED);
    const ggml_cuda_kernel_launch_params params(dim3(nblocks, 1, 1), dim3(WARP_SIZE, MMQ_WIDE_NWARPS, 1),
                                                MMQ_WIDE_NBYTES_SHARED, ctx.stream());
    ggml_cuda_kernel_launch(mul_mat_q_wide<type_dst>, params, (const char *) src0->data, src1_q, dst->data, tmp.get(),
                            nunits, nrows_x, ncols_dst, (int64_t) src0->nb[1], stride_col_dst);

    const ggml_cuda_kernel_launch_params params_fixup(dim3(nblocks, MMQ_WIDE_NROWS_TILE * MMQ_WIDE_NCOLS / 1024, 1),
                                                      dim3(256, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(mul_mat_q_wide_fixup<type_dst>, params_fixup, dst->data, tmp.get(), nunits, nrows_x,
                            ncols_dst, stride_col_dst);
}

void ggml_cuda_mul_mat_q_wide(ggml_backend_cuda_context & ctx,
                              const ggml_tensor *         src0,
                              const ggml_tensor *         src1,
                              ggml_tensor *               dst) {
    const int64_t ne00 = src0->ne[0];
    const int64_t ncg  = (src1->ne[1] + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;

    ggml_cuda_pool_alloc<int4> src1_q(ctx.pool(), ne00 / QK_K * ncg * MMQ_FEW_Q8_1_INT4);
    quantize_mmq_few_q8_1_cuda(src1->data, src1->type, src1_q.get(), MMQ_Q8_1_DS_LAYOUT_D4, /*nvfp4_order =*/false,
                               ne00, src1->nb[1] / src1->nb[0], src1->nb[2] / src1->nb[0], src1->nb[3] / src1->nb[0],
                               src1->ne[1], 1, 1, ctx.stream());

    if (dst->type == GGML_TYPE_BF16) {
        launch_mul_mat_q_wide<GGML_TYPE_BF16>(ctx, src0, src1_q.get(), dst);
    } else {
        launch_mul_mat_q_wide<GGML_TYPE_F32>(ctx, src0, src1_q.get(), dst);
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
    if (cc != GGML_CUDA_CC_ADA_LOVELACE || src0->type != GGML_TYPE_IQ2_XS) {
        return false;
    }
    if (ggml_cuda_info().devices[ggml_cuda_get_device()].smpbo < (size_t) MMQ_WIDE_NBYTES_SHARED) {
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
    // The generic MMQ is faster for few src0 rows and has narrower tiles, so at least 3/4 of the columns of the tiles must be used.
    const int64_t ncols        = src1->ne[1];
    const int64_t ncols_padded = GGML_PAD(ncols, MMQ_WIDE_NCOLS);
    return 4 * ncols >= 3 * ncols_padded && src0->ne[1] >= 4096 &&
           src0->ne[0] / QK_K * (src0->ne[1] / MMQ_WIDE_NROWS_TILE + 1) * (ncols_padded / MMQ_WIDE_NCOLS) < INT_MAX;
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
