// The AMX convolution of the HiFT vocoder with padding, Snake, bias and residual inside its ops, against the same
// convolution with ggml ops around it: the results must have the same bits.

#include "../../src/framework/modules/vocoders/conv1d_amx.h"

#include <ggml-cpu.h>
#include <ggml.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace amx = engine::modules::conv1d_amx;

namespace {

struct Case {
    int64_t frames, channels, out, kernel, dilation, left, right;
    bool snake, bias, residual;
    float range;
    bool special;
};

bool run(const Case & c, int threads, std::mt19937 & rng) {
    ggml_context * ctx = ggml_init({size_t{192} << 20, nullptr, false});
    std::normal_distribution<float> normal;
    const auto fill = [&](ggml_tensor * t, float scale) {
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            static_cast<float *>(t->data)[i] = normal(rng) * scale;
        }
        return t;
    };
    const int64_t T_out = c.frames + c.left + c.right - (c.kernel - 1) * c.dilation;
    ggml_tensor * x = fill(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.frames, c.channels), c.range);
    if (c.special) {
        const float values[] = {0.0f, -0.0f, 1e-42f, 119.99999f, 120.0f, -1e6f, 1e30f, std::numeric_limits<float>::infinity(),
                                std::numeric_limits<float>::quiet_NaN()};
        for (int64_t i = 0; i < ggml_nelements(x); i += 1 + static_cast<int64_t>(rng() % 97)) {
            static_cast<float *>(x->data)[i] = values[rng() % 9];
        }
    }
    ggml_tensor * alpha = fill(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, c.channels), 1.0f);
    ggml_tensor * inv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, c.channels);
    for (int64_t i = 0; i < c.channels; ++i) {
        static_cast<float *>(inv->data)[i] = 1.0f / (static_cast<float *>(alpha->data)[i] + 1.0e-9f);
    }
    ggml_tensor * bias = fill(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, c.out), 0.3f);
    ggml_tensor * residual = fill(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T_out, c.out), 1.0f);

    std::vector<float> w(static_cast<size_t>(c.out * c.channels * c.kernel));
    for (float & v : w) {
        v = normal(rng) * 0.1f;
    }
    const auto packed = amx::pack_weight(w, c.out, c.channels, c.kernel);
    amx::conv_params params{c.kernel, c.dilation, amx::pad32(c.channels)};
    ggml_tensor * wp = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, c.kernel * params.icp, c.out);
    std::memcpy(wp->data, packed.data(), packed.size() * sizeof(uint16_t));

    ggml_tensor * h = x;
    if (c.snake) {
        ggml_tensor * s = ggml_sin(ctx, ggml_mul(ctx, h, alpha));
        h = ggml_add(ctx, h, ggml_mul(ctx, ggml_sqr(ctx, s), inv));
    }
    h = ggml_pad_ext(ctx, h, static_cast<int>(c.left), static_cast<int>(c.right), 0, 0, 0, 0, 0, 0);
    ggml_tensor * expected = amx::build(ctx, h, wp, &params, c.out);
    if (c.bias) {
        expected = ggml_add(ctx, expected, bias);
    }
    if (c.residual) {
        expected = ggml_add(ctx, residual, expected);
    }

    amx::fused_steps steps;
    steps.pad_left = c.left;
    steps.pad_right = c.right;
    steps.alpha = c.snake ? alpha : nullptr;
    steps.inv_alpha = c.snake ? inv : nullptr;
    steps.bias = c.bias ? bias : nullptr;
    steps.residual = c.residual ? residual : nullptr;
    ggml_tensor * actual = amx::build(ctx, x, wp, &params, c.out, steps);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, expected);
    ggml_build_forward_expand(graph, actual);
    bool same = ggml_graph_compute_with_ctx(ctx, graph, threads) == GGML_STATUS_SUCCESS && ggml_are_same_shape(expected, actual);
    int64_t different = 0;
    for (int64_t i = 0; same && i < ggml_nelements(actual); ++i) {
        const float a = static_cast<float *>(expected->data)[i];
        const float b = static_cast<float *>(actual->data)[i];
        // which NaN a sum of two NaN returns depends on the operand order the compiler chose
        different += std::memcmp(&a, &b, sizeof(float)) != 0 && !(std::isnan(a) && std::isnan(b));
    }
    same = same && different == 0;
    if (!same) {
        std::printf("frames %lld channels %lld -> %lld kernel %lld dilation %lld pad %lld,%lld snake %d bias %d residual %d "
                    "range %g special %d threads %d: %lld values differ\n",
                    (long long) c.frames, (long long) c.channels, (long long) c.out, (long long) c.kernel,
                    (long long) c.dilation, (long long) c.left, (long long) c.right, c.snake, c.bias, c.residual, c.range,
                    c.special, threads, (long long) different);
    }
    ggml_free(ctx);
    return same;
}

}  // namespace

int main() {
    if (!amx::enabled()) {
        std::printf("no AMX-BF16 here, nothing to compare\n");
        return 0;
    }
    std::mt19937 rng(5);
    int cases = 0;
    int failures = 0;
    for (const int threads : {1, 5, 12}) {
        for (const int64_t frames : {1, 2, 15, 16, 17, 31, 32, 33, 47, 64, 100, 1000}) {
            for (const int64_t kernel : {3, 7, 11}) {
                for (const int64_t dilation : {1, 5}) {
                    for (int steps = 0; steps < 8; ++steps) {
                        const int64_t span = (kernel - 1) * dilation;
                        const bool causal = (rng() & 1) != 0;
                        const int64_t channels = std::vector<int64_t>{1, 16, 33, 64}[rng() % 4];
                        const float range = std::vector<float>{0.2f, 3.0f, 80.0f}[rng() % 3];
                        const Case c{frames, channels, rng() % 2 ? 32 : 16, kernel, dilation, causal ? span : span / 2,
                                     causal ? 0 : span / 2, (steps & 1) != 0, (steps & 2) != 0, (steps & 4) != 0, range,
                                     rng() % 3 == 0};
                        ++cases;
                        failures += !run(c, threads, rng);
                    }
                }
            }
        }
    }
    std::printf("%d cases, %d failed\n", cases, failures);
    return failures == 0 ? 0 : 1;
}
