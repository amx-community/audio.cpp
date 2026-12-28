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
// They also do what surrounds the convolution in the vocoder, with the same bits as separate ggml ops, so the graph does
// not write and read each step through memory: prepare applies Snake and the zero padding, conv adds the bias and the
// residual. AUDIOCPP_HIFT_AMX_FUSE=0 returns the separate ops. The kernels are in conv1d_amx.cpp, which is compiled
// without FMA contraction: x + s*s/alpha must round after every operation, as the ggml ops do.
// On by default where the CPU has AMX-BF16 (AUDIOCPP_HIFT_AMX=0 turns it off), on the CPU backend, for convolutions with
// stride 1 and OC % 16 == 0.
// Tile registers tmm4..tmm7 configured 16 x 64 bytes, as ggml's AMX code does, so the configs never conflict.

#include "engine/framework/core/amx.h"

#include <ggml.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__x86_64__) && defined(__linux__) && defined(__GNUC__)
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

// The steps around the convolution that its ops take over
struct fused_steps {
    int64_t pad_left = 0;             // zeros before and after x (after Snake)
    int64_t pad_right = 0;
    ggml_tensor * alpha = nullptr;    // [IC] f32, with inv_alpha: x + sin(x * alpha)^2 * inv_alpha
    ggml_tensor * inv_alpha = nullptr;
    ggml_tensor * bias = nullptr;     // [OC] f32
    ggml_tensor * residual = nullptr; // [T_out, OC] f32, added after the bias
};

#ifdef AUDIOCPP_CONV1D_AMX

// On by default where the CPU has AMX-BF16 (core/amx.h); AUDIOCPP_HIFT_AMX=0 or AUDIOCPP_AMX=0 turns it off.
inline bool enabled() {
    static const bool on = core::amx::env_switch("AUDIOCPP_HIFT_AMX") != core::amx::Switch::Off && core::amx::bf16_available();
    return on;
}

// AUDIOCPP_HIFT_AMX_FUSE=0 keeps padding, Snake, bias and residual as ggml ops around the convolution
inline bool fuse_enabled() {
    static const bool on = enabled() && core::amx::env_switch("AUDIOCPP_HIFT_AMX_FUSE") != core::amx::Switch::Off;
    return on;
}

// y [T_out, OC] f32 = conv1d(x [T_in, IC] f32, packed weight [k*ICp, OC] bf16), stride 1, with the steps in f
ggml_tensor * build(ggml_context * ctx, ggml_tensor * x, ggml_tensor * wp, conv_params * cp, int64_t oc, const fused_steps & f = {});

#else

// No AMX code off x86-64 Linux/GCC-compatible builds: enabled() is false, so build() is never reached.
inline bool enabled() {
    return false;
}

inline bool fuse_enabled() {
    return false;
}

inline ggml_tensor * build(ggml_context *, ggml_tensor *, ggml_tensor *, conv_params *, int64_t, const fused_steps & = {}) {
    GGML_ABORT("conv1d_amx::build called without AMX support");
}

#endif

}  // namespace engine::modules::conv1d_amx
