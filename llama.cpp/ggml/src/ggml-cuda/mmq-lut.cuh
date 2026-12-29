#pragma once

#include "common.cuh"

#include <cstdint>

// Decoders with lookup tables for IQ2_XS and IQ3_S src0. They multiply the scale of a sub-block into the int8 values, so that the MMAs of several sub-blocks can add up in integers.
// This rounds the values to 1/127 of the largest value that a block can hold, an error far below that of the 2 bit quantization.

// The decoders of the src0 types. The nibbles of an entry of lut_t::sel select the bytes of an entry of lut_t::vals, which has the values of a scale.
// vmax: the largest grid value times the largest scale, stored as 127. d_scale: the factor of the block scale d.
template <ggml_type type_src0> struct mmq_lut_src0;

template <> struct mmq_lut_src0<GGML_TYPE_IQ2_XXS> {
    typedef block_iq2_xxs  block_t;
    static constexpr float vmax    = 43.0f * 31.0f;
    static constexpr float d_scale = 0.125f * vmax / 127.0f;

    // Bits 0-1 of a nibble are the level of the value, bit 2 is set for a negative value. vals has the positive (x) and the negative (y) values.
    struct lut_t {
        uint32_t sel[256];
        uint2    vals[16];
    };
};

template <> struct mmq_lut_src0<GGML_TYPE_IQ2_XS> {
    typedef block_iq2_xs   block_t;
    static constexpr float vmax    = 43.0f * 31.0f;
    static constexpr float d_scale = 0.125f * vmax / 127.0f;

    // Bits 0-1 of a nibble are the level of the value, bit 2 is set for a negative value. vals has the positive (x) and the negative (y) values.
    struct lut_t {
        uint32_t sel[512];
        uint2    vals[16];
    };
};

template <> struct mmq_lut_src0<GGML_TYPE_IQ3_S> {
    typedef block_iq3_s    block_t;
    static constexpr float vmax    = 15.0f * 31.0f;
    static constexpr float d_scale = vmax / 127.0f;

    // A nibble is the level of the value. vals has the positive values.
    struct lut_t {
        uint16_t sel[512];
        uint2    vals[16];
    };
};

// The int32 sums start at the bits of a float whose unit in the last place is 1, a subtraction then converts them. This is faster than a conversion instruction.
// The sums must be less than 2^22, 128 products of 7 bit values are.
static constexpr float MMQ_LUT_BIAS = 12582912.0f;  // 1.5*2^23
static_assert(128 * 127 * 127 < (1 << 22), "the sums do not fit into the mantissa");

#if defined(CP_ASYNC_AVAILABLE)

template <ggml_type type_src0> static __device__ __forceinline__ int mmq_lut_value(const int v, const int ls) {
    return (int) (float(v * (2 * ls + 1)) * (127.0f / mmq_lut_src0<type_src0>::vmax) + 0.5f);
}

// Bit 2 of the nibbles of a grid entry: the 7 stored signs, and an 8th that makes the number of negative values even.
static __device__ __forceinline__ uint32_t mmq_lut_signs(uint32_t signs) {
    signs |= (__popc(signs) & 1) << 7;
    signs = (signs | (signs << 12)) & 0x000F000F;
    signs = (signs | (signs << 6)) & 0x03030303;
    signs = (signs | (signs << 3)) & 0x11111111;
    return signs << 2;
}

static __device__ __forceinline__ void mmq_lut_init(mmq_lut_src0<GGML_TYPE_IQ2_XXS>::lut_t * lut, const int i) {
    if (i < 256) {
        const uint64_t grid = iq2xxs_grid[i];  // bytes 8, 25, 43
        uint32_t       sel  = 0;
#    pragma unroll
        for (int j = 0; j < 8; ++j) {
            sel |= (uint32_t) ((grid >> (8 * j + 4)) & 0x3) << (4 * j);
        }
        lut->sel[i] = sel;
    }

    if (i < 16) {
        const int v0 = mmq_lut_value<GGML_TYPE_IQ2_XXS>(8, i);
        const int v1 = mmq_lut_value<GGML_TYPE_IQ2_XXS>(25, i);
        const int v2 = mmq_lut_value<GGML_TYPE_IQ2_XXS>(43, i);
        lut->vals[i] =
            make_uint2(v0 | (v1 << 8) | (v2 << 16), (-v0 & 0xFF) | ((-v1 & 0xFF) << 8) | ((-v2 & 0xFF) << 16));
    }
}

static __device__ __forceinline__ void mmq_lut_init(mmq_lut_src0<GGML_TYPE_IQ2_XS>::lut_t * lut, const int i) {
    const uint64_t grid = iq2xs_grid[i];  // bytes 8, 25, 43
    uint32_t       sel  = 0;
#    pragma unroll
    for (int j = 0; j < 8; ++j) {
        sel |= (uint32_t) ((grid >> (8 * j + 4)) & 0x3) << (4 * j);
    }
    lut->sel[i] = sel;

    if (i < 16) {
        const int v0 = mmq_lut_value<GGML_TYPE_IQ2_XS>(8, i);
        const int v1 = mmq_lut_value<GGML_TYPE_IQ2_XS>(25, i);
        const int v2 = mmq_lut_value<GGML_TYPE_IQ2_XS>(43, i);
        lut->vals[i] =
            make_uint2(v0 | (v1 << 8) | (v2 << 16), (-v0 & 0xFF) | ((-v1 & 0xFF) << 8) | ((-v2 & 0xFF) << 16));
    }
}

static __device__ __forceinline__ void mmq_lut_init(mmq_lut_src0<GGML_TYPE_IQ3_S>::lut_t * lut, const int i) {
    const uint32_t grid = iq3s_grid[i];  // bytes 1, 3, .., 15
    uint32_t       sel  = 0;
#    pragma unroll
    for (int j = 0; j < 4; ++j) {
        sel |= ((grid >> (8 * j + 1)) & 0x7) << (4 * j);
    }
    lut->sel[i] = sel;

    if (i < 16) {
        uint2 vals = make_uint2(0, 0);
#    pragma unroll
        for (int l = 0; l < 4; ++l) {
            vals.x |= mmq_lut_value<GGML_TYPE_IQ3_S>(2 * l + 1, i) << (8 * l);
            vals.y |= mmq_lut_value<GGML_TYPE_IQ3_S>(2 * l + 9, i) << (8 * l);
        }
        lut->vals[i] = vals;
    }
}

static __device__ __forceinline__ void mmq_lut_decode(const block_iq2_xxs *                          bx,
                                                      const mmq_lut_src0<GGML_TYPE_IQ2_XXS>::lut_t * lut,
                                                      const int                                      s,
                                                      int &                                          lo,
                                                      int &                                          hi) {
    const int      t     = threadIdx.x % 4;
    const uint8_t  q     = ((const uint8_t *) (bx->qs + 4 * s))[t];
    const uint32_t aux32 = (uint32_t) bx->qs[4 * s + 2] | ((uint32_t) bx->qs[4 * s + 3] << 16);
    const uint32_t sel   = lut->sel[q] | mmq_lut_signs((aux32 >> (7 * t)) & 0x7F);
    const uint2    vals  = lut->vals[aux32 >> 28];
    lo                   = __byte_perm(vals.x, vals.y, sel);
    hi                   = __byte_perm(vals.x, vals.y, sel >> 16);
}

// The A fragments of lane (g, t) for sub-block s of a block: the values [8t, 8t + 4) in lo and [8t + 4, 8t + 8) in hi, src1 has the same order.
// So a lane decodes whole grid entries and needs no data of other lanes. The blocks are aligned to 2 bytes, bytes are loaded in pairs.
static __device__ __forceinline__ void mmq_lut_decode(const block_iq2_xs *                          bx,
                                                      const mmq_lut_src0<GGML_TYPE_IQ2_XS>::lut_t * lut,
                                                      const int                                     s,
                                                      int &                                         lo,
                                                      int &                                         hi) {
    const int      t      = threadIdx.x % 4;
    const uint32_t q      = bx->qs[4 * s + t];
    const uint32_t sel    = lut->sel[q & 0x1FF] | mmq_lut_signs(q >> 9);
    const uint32_t scales = ((const uint16_t *) bx->scales)[s / 2];
    const uint2    vals   = lut->vals[(scales >> (8 * (s % 2) + 4 * (t / 2))) & 0x0F];
    lo                    = __byte_perm(vals.x, vals.y, sel);
    hi                    = __byte_perm(vals.x, vals.y, sel >> 16);
}

// signs: bit i is set if value i of the 4 is negative.
static __device__ __forceinline__ int mmq_lut_decode4(const uint2 vals, const uint32_t sel, const uint32_t signs) {
    const uint32_t v    = __byte_perm(vals.x, vals.y, sel);
    const uint32_t neg  = (0x80808080 - v) ^ 0x80808080;  // no borrow between the bytes, they are at most 127
    const uint32_t mask = (((signs & 0xF) * 0x00204081) & 0x01010101) * 0xFF;
    return (v & ~mask) | (neg & mask);
}

static __device__ __forceinline__ void mmq_lut_decode(const block_iq3_s *                          bx,
                                                      const mmq_lut_src0<GGML_TYPE_IQ3_S>::lut_t * lut,
                                                      const int                                    s,
                                                      int &                                        lo,
                                                      int &                                        hi) {
    const int      t      = threadIdx.x % 4;
    const uint32_t q      = ((const uint16_t *) bx->qs)[4 * s + t];
    const uint32_t qh     = ((const uint16_t *) bx->qh)[s / 2] >> (8 * (s % 2) + 2 * t);
    const uint32_t signs  = bx->signs[4 * s + t];
    const uint32_t scales = ((const uint16_t *) bx->scales)[s / 4];
    const uint2    vals   = lut->vals[(scales >> (4 * (s % 4))) & 0x0F];
    lo                    = mmq_lut_decode4(vals, lut->sel[(q & 0xFF) | ((qh & 1) << 8)], signs);
    hi                    = mmq_lut_decode4(vals, lut->sel[(q >> 8) | ((qh & 2) << 7)], signs >> 4);
}

#endif  // defined(CP_ASYNC_AVAILABLE)
