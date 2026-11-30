#pragma once

// Fork patch: stride-1 Conv1d on AMX-BF16 tiles without im2col, for the HiFT vocoder.
//
// ggml_conv_1d builds an im2col matrix of [T_out, IC * k] floats and multiplies it with the weights; with 64-256
// channels and tens of thousands of samples that matrix is hundreds of MB and the convolution is memory bound.
// Here the input is converted once to bf16 with neighbouring channels interleaved, xp[IC/2][Tp][2], which is exactly
// the AMX VNNI layout of a B tile: for tap j and 32 input channels, rows are channel pairs and columns are 16 time
// steps, read straight from xp with a row stride of Tp pairs. A tiles are the weights packed at load time as
// Wp[OC][k][ICp] bf16. C tiles are 16 output channels x 16 time steps and land directly in ggml's [OC][T] layout.
//
// Two ggml custom ops: prepare (x -> xp) and conv (xp, Wp -> y); the graph puts the thread barrier between them.
// Opt-in: AUDIOCPP_HIFT_AMX=1, used only when the CPU has AMX-BF16 and the convolution has stride 1 and OC % 16 == 0.
// Tile registers tmm4..tmm7 configured 16 x 64 bytes, as ggml's AMX code does, so the configs never conflict.

#include <ggml.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__x86_64__) && defined(__linux__) && defined(__GNUC__)
#include <cpuid.h>
#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>
#define AUDIOCPP_CONV1D_AMX 1
#endif

namespace engine::modules::conv1d_amx {

// Portable parts: hift_vocoder.cpp names them on every platform (behind enabled(), which is false without AMX).
inline int64_t pad32(int64_t n) {
    return (n + 31) / 32 * 32;
}

inline uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);  // round to nearest even
}

// weight [OC][IC][k] (PyTorch order) -> Wp [OC][k][ICp] bf16, zero-padded channels
inline std::vector<uint16_t> pack_weight(const std::vector<float> & w, int64_t oc, int64_t ic, int64_t k) {
    const int64_t icp = pad32(ic);
    std::vector<uint16_t> out((size_t) (oc * k * icp), 0);
    for (int64_t o = 0; o < oc; ++o) {
        for (int64_t i = 0; i < ic; ++i) {
            for (int64_t j = 0; j < k; ++j) {
                out[(size_t) ((o * k + j) * icp + i)] = to_bf16(w[(size_t) ((o * ic + i) * k + j)]);
            }
        }
    }
    return out;
}

struct conv_params {
    int64_t kernel = 0;
    int64_t dilation = 1;
    int64_t icp = 0;
};

#ifdef AUDIOCPP_CONV1D_AMX

inline bool enabled() {
    static const bool on = [] {
        const char * e = std::getenv("AUDIOCPP_HIFT_AMX");
        if (e == nullptr || std::atoi(e) == 0) {
            return false;
        }
        unsigned a = 0, b = 0, c = 0, d = 0;
        if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) {
            return false;
        }
        const bool amx_bf16 = (d >> 22) & 1, amx_tile = (d >> 24) & 1;
        const bool avx512_bf16 = __get_cpuid_count(7, 1, &a, &b, &c, &d) && ((a >> 5) & 1);
        // ARCH_REQ_XCOMP_PERM for XFEATURE_XTILEDATA
        return amx_bf16 && amx_tile && avx512_bf16 && syscall(SYS_arch_prctl, 0x1023, 18) == 0;
    }();
    return on;
}

constexpr int64_t T_PAD = 32;  // zero tail of xp, so a partial last time block may read past T_in

__attribute__((target("avx512f,avx512bw,avx512bf16")))
inline void prepare_op(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * x = dst->src[0];  // [T_in, IC] f32
    const int64_t T = x->ne[0], IC = x->ne[1];
    const int64_t Tp = dst->ne[0] / 2, NP = dst->ne[1];
    uint16_t * xp = (uint16_t *) dst->data;
    const __m512i idx = _mm512_set_epi16(31, 15, 30, 14, 29, 13, 28, 12, 27, 11, 26, 10, 25, 9, 24, 8,
                                         23, 7, 22, 6, 21, 5, 20, 4, 19, 3, 18, 2, 17, 1, 16, 0);
    for (int64_t p = ith; p < NP; p += nth) {
        const int64_t c0 = 2 * p, c1 = 2 * p + 1;
        const float * a = c0 < IC ? (const float *) ((const char *) x->data + c0 * x->nb[1]) : nullptr;
        const float * b = c1 < IC ? (const float *) ((const char *) x->data + c1 * x->nb[1]) : nullptr;
        uint16_t * row = xp + p * Tp * 2;
        int64_t t = 0;
        if (a != nullptr && b != nullptr) {
            for (; t + 16 <= T; t += 16) {
                const __m256i va = (__m256i) _mm512_cvtneps_pbh(_mm512_loadu_ps(a + t));
                const __m256i vb = (__m256i) _mm512_cvtneps_pbh(_mm512_loadu_ps(b + t));
                const __m512i ab = _mm512_inserti64x4(_mm512_castsi256_si512(va), vb, 1);
                _mm512_storeu_si512(row + 2 * t, _mm512_permutexvar_epi16(idx, ab));
            }
        }
        for (; t < Tp; ++t) {
            row[2 * t] = (a != nullptr && t < T) ? to_bf16(a[t]) : 0;
            row[2 * t + 1] = (b != nullptr && t < T) ? to_bf16(b[t]) : 0;
        }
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
inline void conv_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const auto & cp = *(const conv_params *) userdata;
    const ggml_tensor * xpt = dst->src[0];  // [2*Tp, ICp/2] bf16 bits
    const ggml_tensor * wpt = dst->src[1];  // [k*ICp, OC] bf16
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
        if (t0 + 32 <= T_out) {
            _tile_stored(4, y, T_out * 4);
            _tile_stored(5, y + 16, T_out * 4);
        } else {
            _tile_stored(4, scratch, 32 * 4);
            _tile_stored(5, scratch + 16, 32 * 4);
            for (int r = 0; r < 16; ++r) {
                std::memcpy(y + r * T_out, scratch + r * 32, (T_out - t0) * sizeof(float));
            }
        }
    }
    (void) Tp;
}

// y [T_out, OC] f32 = conv1d(x [T_in, IC] f32, packed weight [k*ICp, OC] bf16), stride 1, no padding
inline ggml_tensor * build(ggml_context * ctx, ggml_tensor * x, ggml_tensor * wp, conv_params * cp, int64_t oc) {
    const int64_t T_in = x->ne[0];
    const int64_t T_out = T_in - (cp->kernel - 1) * cp->dilation;
    ggml_tensor * prep_args[] = {x};
    ggml_tensor * xp = ggml_custom_4d(ctx, GGML_TYPE_F16, 2 * (T_in + T_PAD), cp->icp / 2, 1, 1, prep_args, 1,
                                      prepare_op, GGML_N_TASKS_MAX, nullptr);
    ggml_tensor * conv_args[] = {xp, wp};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, T_out, oc, 1, 1, conv_args, 2, conv_op, GGML_N_TASKS_MAX, cp);
}

#else

// No AMX code off x86-64 Linux/GCC-compatible builds: enabled() is false, so build() is never reached.
inline bool enabled() {
    return false;
}

inline ggml_tensor * build(ggml_context *, ggml_tensor *, ggml_tensor *, conv_params *, int64_t) {
    GGML_ABORT("conv1d_amx::build called without AMX support");
}

#endif

}  // namespace engine::modules::conv1d_amx
