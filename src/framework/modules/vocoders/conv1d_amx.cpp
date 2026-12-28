// Fork patch: the kernels of conv1d_amx.h. Compiled with -ffp-contract=off (CMakeLists.txt): GCC also merges the
// intrinsics of a product and a sum into one FMA, and the result would differ from the separate ggml ops.

#include "conv1d_amx.h"

#ifdef AUDIOCPP_CONV1D_AMX

#include <immintrin.h>

#include <cmath>
#include <utility>

namespace engine::modules::conv1d_amx {
namespace {

constexpr int64_t T_PAD = 32;  // zero tail of xp, so a partial last time block may read past T_in

// sinf() of 16 floats with the double-precision polynomials of the FMA variant of glibc sinf: the same bits for every
// |x| < 120; the other lanes (large, infinite, NaN) call sinf. Without Reduce, |x| < 0.75.
template <bool Reduce>
__attribute__((target("avx512f")))
inline __m512d sin8(__m512d x) {
    __m512d r = x;
    __m512i quadrant = _mm512_setzero_si512();
    if (Reduce) {
        // adding 1.5 * 2^52 rounds x * 2/pi to the quadrant n and leaves n mod 4 in the two lowest bits
        const __m512d shifted = _mm512_fmadd_pd(x, _mm512_set1_pd(0x1.45f306dc9c883p-1), _mm512_set1_pd(0x1.8p52));
        r = _mm512_fnmadd_pd(_mm512_sub_pd(shifted, _mm512_set1_pd(0x1.8p52)), _mm512_set1_pd(0x1.921fb54442d18p+0), x);
        quadrant = _mm512_castpd_si512(shifted);
    }
    const __m512d r2 = _mm512_mul_pd(r, r), r3 = _mm512_mul_pd(r2, r), r5 = _mm512_mul_pd(r3, r2);
    const __m512d sine = _mm512_fmadd_pd(
        r5, _mm512_fmadd_pd(r2, _mm512_set1_pd(-0x1.994eb3774cf24p-13), _mm512_set1_pd(0x1.1107605230bc4p-7)),
        _mm512_fmadd_pd(r3, _mm512_set1_pd(-0x1.555545995a603p-3), r));
    if (!Reduce) {
        return sine;
    }
    const __m512d r4 = _mm512_mul_pd(r2, r2), r6 = _mm512_mul_pd(r4, r2);
    const __m512d cosine = _mm512_fmadd_pd(
        r6, _mm512_fmadd_pd(r2, _mm512_set1_pd(0x1.99343027bf8c3p-16), _mm512_set1_pd(-0x1.6c087e89a359dp-10)),
        _mm512_fmadd_pd(r4, _mm512_set1_pd(0x1.55553e1068f19p-5),
                        _mm512_fmadd_pd(r2, _mm512_set1_pd(-0x1.ffffffd0c621cp-2), _mm512_set1_pd(1.0))));
    const __m512d value = _mm512_mask_mov_pd(sine, _mm512_test_epi64_mask(quadrant, _mm512_set1_epi64(1)), cosine);
    return _mm512_castsi512_pd(
        _mm512_xor_si512(_mm512_castpd_si512(value), _mm512_slli_epi64(_mm512_srli_epi64(quadrant, 1), 63)));
}

__attribute__((target("avx512f"), noinline))
__m512 scalar_lanes(__m512 y, __m512 x, unsigned lanes) {
    alignas(64) float in[16], out[16];
    _mm512_store_ps(in, x);
    _mm512_store_ps(out, y);
    for (; lanes != 0; lanes &= lanes - 1) {
        const int i = __builtin_ctz(lanes);
        out[i] = sinf(in[i]);
    }
    return _mm512_load_ps(out);
}

__attribute__((target("avx512f")))
inline __m512 sin16(__m512 x) {
    const __m512 magnitude = _mm512_abs_ps(x);
    // only -0 needs this: the polynomial already returns the other tiny values
    const __mmask16 tiny = _mm512_cmp_ps_mask(magnitude, _mm512_set1_ps(0x1p-12f), _CMP_LT_OQ);
    const bool reduce = _mm512_cmp_ps_mask(magnitude, _mm512_set1_ps(0.75f), _CMP_NLT_UQ) != 0;
    const __mmask16 large = reduce ? _mm512_cmp_ps_mask(magnitude, _mm512_set1_ps(120.0f), _CMP_NLT_UQ) : 0;
    const __m512 inside = _mm512_mask_mov_ps(x, large, _mm512_setzero_ps());
    const __m512d x0 = _mm512_cvtps_pd(_mm512_castps512_ps256(inside));
    const __m512d x1 = _mm512_cvtps_pd(_mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(inside), 1)));
    const __m256 y0 = _mm512_cvtpd_ps(reduce ? sin8<true>(x0) : sin8<false>(x0));
    const __m256 y1 = _mm512_cvtpd_ps(reduce ? sin8<true>(x1) : sin8<false>(x1));
    __m512 y = _mm512_castpd_ps(_mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_castps_pd(y0)), _mm256_castps_pd(y1), 1));
    y = _mm512_mask_mov_ps(y, tiny, x);
    return large != 0 ? scalar_lanes(y, x, large) : y;
}

// Arguments that a correctly rounded sinf and glibc without FMA round differently, and the ends of each range. If one
// differs from this system's sinf, Snake calls sinf for every value.
__attribute__((target("avx512f")))
bool sin16_matches() {
    alignas(64) const float inputs[32] = {
        0x1.906ef8p-1f, -0x1.2cf642p+1f, 0x1.314fdep+1f, -0x1.320978p+1f, 0x1.343646p+1f, -0x1.4a720ep+1f,
        0x1.4d63e2p-4f, -0x1.39e656p-3f, 0x1.69d744p-3f, -0x1.fcdc4p-3f,
        0x1.ab6152p+5f, -0x1.46b80ep+6f, 0x1.46ba88p+6f, -0x1.52e6cp+6f, 0x1.9eb0a8p+6f, -0x1.d0f4aap+6f,
        -0.0f, 0x1p-13f, 0x1.7ffffep-1f, 0.75f, 0x1.dffffep+6f, 120.0f, 1e6f,
    };
    alignas(64) float actual[32];
    _mm512_store_ps(actual, sin16(_mm512_load_ps(inputs)));
    _mm512_store_ps(actual + 16, sin16(_mm512_load_ps(inputs + 16)));
    for (int i = 0; i < 32; ++i) {
        const volatile float x = inputs[i];  // keeps the compiler from folding sinf
        const float expected = sinf(x);
        if (std::memcmp(&expected, &actual[i], sizeof(float)) != 0) {
            return false;
        }
    }
    return true;
}

// userdata: the left padding. src: x [T_in, IC] f32, then alpha and 1/alpha [IC] f32 for Snake or nothing.
__attribute__((target("avx512f,avx512bw,avx512bf16")))
void prepare_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    static const bool vector_sine = sin16_matches();
    const ggml_tensor * x = dst->src[0];
    const float * alpha = dst->src[1] != nullptr ? (const float *) dst->src[1]->data : nullptr;
    const float * inv_alpha = alpha != nullptr ? (const float *) dst->src[2]->data : nullptr;
    const int64_t T = x->ne[0], IC = x->ne[1];
    const int64_t Tp = dst->ne[0] / 2, NP = dst->ne[1], pad_left = (int64_t) (intptr_t) userdata;
    uint16_t * xp = (uint16_t *) dst->data;
    const __m512i idx = _mm512_set_epi16(31, 15, 30, 14, 29, 13, 28, 12, 27, 11, 26, 10, 25, 9, 24, 8,
                                         23, 7, 22, 6, 21, 5, 20, 4, 19, 3, 18, 2, 17, 1, 16, 0);
    for (int64_t p = ith; p < NP; p += nth) {
        uint16_t * row = xp + p * Tp * 2;
        std::memset(row, 0, pad_left * 2 * sizeof(uint16_t));
        uint16_t * out = row + pad_left * 2;
        for (int64_t t = 0; t < T; t += 16) {
            const __mmask16 valid = T - t >= 16 ? 0xffff : (__mmask16) ((1u << (T - t)) - 1);
            __m256i half[2];
            for (int h = 0; h < 2; ++h) {
                const int64_t c = 2 * p + h;
                if (c >= IC) {
                    half[h] = _mm256_setzero_si256();
                    continue;
                }
                __m512 v = _mm512_maskz_loadu_ps(valid, (const float *) ((const char *) x->data + c * x->nb[1]) + t);
                if (alpha != nullptr) {
                    const __m512 ax = _mm512_mul_ps(v, _mm512_set1_ps(alpha[c]));
                    const __m512 s = vector_sine ? sin16(ax) : scalar_lanes(ax, ax, 0xffff);
                    v = _mm512_add_ps(v, _mm512_mul_ps(_mm512_mul_ps(s, s), _mm512_set1_ps(inv_alpha[c])));
                }
                half[h] = (__m256i) _mm512_cvtneps_pbh(v);
            }
            const __m512i ab = _mm512_inserti64x4(_mm512_castsi256_si512(half[0]), half[1], 1);
            // whole pairs of frames: the part after T is zero, and T_PAD leaves room for it
            _mm512_storeu_si512(out + 2 * t, _mm512_permutexvar_epi16(idx, ab));
        }
        const int64_t end = pad_left + (T + 15) / 16 * 16;
        std::memset(row + end * 2, 0, (Tp - end) * 2 * sizeof(uint16_t));
    }
}

struct alignas(64) tile_cfg {
    uint8_t  palette_id;
    uint8_t  start_row;
    uint8_t  reserved[14];
    uint16_t colsb[16];
    uint8_t  rows[16];
};

__attribute__((target("amx-tile,amx-bf16,avx512f")))
void conv_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const auto & cp = *(const conv_params *) userdata;
    const ggml_tensor * xpt = dst->src[0];  // [2*Tp, ICp/2] bf16 bits
    const ggml_tensor * wpt = dst->src[1];  // [k*ICp, OC] bf16
    const float * bias = dst->src[2] != nullptr ? (const float *) dst->src[2]->data : nullptr;
    const ggml_tensor * residual = dst->src[3];
    const uint16_t * xp = (const uint16_t *) xpt->data;
    const uint16_t * wp = (const uint16_t *) wpt->data;
    const int64_t Tp = xpt->ne[0] / 2, T_out = dst->ne[0], OC = dst->ne[1];
    const int64_t K = cp.kernel, D = cp.dilation, ICp = cp.icp, Kw = K * ICp, IB = ICp / 32;

    // same tile layout as ggml_tile_config_init() in ggml-cpu/amx/mmq.cpp
    tile_cfg tc = {};
    tc.palette_id = 1;
    tc.rows[0] = 8;   tc.colsb[0] = 64;
    tc.rows[1] = 8;   tc.colsb[1] = 64;
    tc.rows[2] = 16;  tc.colsb[2] = 32;
    tc.rows[3] = 16;  tc.colsb[3] = 32;
    for (int i = 4; i < 8; ++i) {
        tc.rows[i] = 16;
        tc.colsb[i] = 64;
    }
    _tile_loadconfig(&tc);

    alignas(64) float scratch[16 * 32];
    const int64_t OB = OC / 16, TB = (T_out + 31) / 32, n_blocks = OB * TB;
    const int64_t per = (n_blocks + nth - 1) / nth;
    const int64_t b0 = ith * per, b1 = std::min(n_blocks, b0 + per);
    for (int64_t blk = b0; blk < b1; ++blk) {
        const int64_t o0 = (blk / TB) * 16, t0 = (blk % TB) * 32;
        _tile_zero(4);
        _tile_zero(5);
        for (int64_t j = 0; j < K; ++j) {
            const uint16_t * xj = xp + (t0 + j * D) * 2;
            for (int64_t c = 0; c < IB; ++c) {
                _tile_loadd(6, wp + o0 * Kw + j * ICp + c * 32, Kw * 2);
                _tile_loadd(7, xj + c * 16 * Tp * 2, Tp * 4);
                _tile_dpbf16ps(4, 6, 7);
                _tile_loadd(7, xj + c * 16 * Tp * 2 + 32, Tp * 4);
                _tile_dpbf16ps(5, 6, 7);
            }
        }
        float * y = (float *) dst->data + o0 * T_out + t0;
        const bool whole = t0 + 32 <= T_out;
        if (whole && bias == nullptr && residual == nullptr) {
            _tile_stored(4, y, T_out * 4);
            _tile_stored(5, y + 16, T_out * 4);
            continue;
        }
        _tile_stored(4, scratch, 32 * 4);
        _tile_stored(5, scratch + 16, 32 * 4);
        const uint32_t valid = whole ? 0xffffffffu : (1u << (T_out - t0)) - 1;
        const __mmask16 m0 = (__mmask16) valid, m1 = (__mmask16) (valid >> 16);
        for (int r = 0; r < 16; ++r) {
            __m512 y0 = _mm512_load_ps(scratch + r * 32);
            __m512 y1 = _mm512_load_ps(scratch + r * 32 + 16);
            if (bias != nullptr) {
                const __m512 b = _mm512_set1_ps(bias[o0 + r]);
                y0 = _mm512_add_ps(y0, b);
                y1 = _mm512_add_ps(y1, b);
            }
            if (residual != nullptr) {
                const float * res = (const float *) ((const char *) residual->data + (o0 + r) * residual->nb[1]) + t0;
                y0 = _mm512_add_ps(_mm512_maskz_loadu_ps(m0, res), y0);
                y1 = _mm512_add_ps(_mm512_maskz_loadu_ps(m1, res + 16), y1);
            }
            _mm512_mask_storeu_ps(y + r * T_out, m0, y0);
            _mm512_mask_storeu_ps(y + r * T_out + 16, m1, y1);
        }
    }
}

}  // namespace

ggml_tensor * build(ggml_context * ctx, ggml_tensor * x, ggml_tensor * wp, conv_params * cp, int64_t oc, const fused_steps & f) {
    const int64_t T_in = x->ne[0] + f.pad_left + f.pad_right;
    const int64_t T_out = T_in - (cp->kernel - 1) * cp->dilation;
    GGML_ASSERT(T_out > 0 && x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float));
    GGML_ASSERT((f.alpha == nullptr) == (f.inv_alpha == nullptr));
    for (const auto & [t, n] : {std::pair{f.alpha, x->ne[1]}, std::pair{f.inv_alpha, x->ne[1]}, std::pair{f.bias, oc}}) {
        GGML_ASSERT(t == nullptr || (t->type == GGML_TYPE_F32 && ggml_nelements(t) == n && ggml_is_contiguous(t)));
    }
    GGML_ASSERT(f.residual == nullptr || (f.residual->type == GGML_TYPE_F32 && f.residual->nb[0] == sizeof(float) &&
                                          f.residual->ne[0] == T_out && f.residual->ne[1] == oc));
    ggml_tensor * prep_args[] = {x, f.alpha, f.inv_alpha};
    ggml_tensor * xp = ggml_custom_4d(ctx, GGML_TYPE_F16, 2 * (T_in + T_PAD), cp->icp / 2, 1, 1, prep_args, 3,
                                      prepare_op, GGML_N_TASKS_MAX, (void *) (intptr_t) f.pad_left);
    ggml_tensor * conv_args[] = {xp, wp, f.bias, f.residual};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, T_out, oc, 1, 1, conv_args, 4, conv_op, GGML_N_TASKS_MAX, cp);
}

}  // namespace engine::modules::conv1d_amx

#endif
