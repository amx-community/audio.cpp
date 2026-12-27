// MUL_MAT with a Q8_0 weight in ggml's AMX buffer against a scalar reference with the same arithmetic (integer sum per
// block, one fused multiply-add per block in the order of K): the result must repeat it to the bit for every shape and
// thread count, however the rows and columns are packed and split. The other quantized types: every thread count
// against one thread and one row at a time, so that a batch of sequences gets the bits of single ones.
#include "test_assert.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

ggml_backend_buffer_type_t amx_buffer_type() {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    auto get_extra = reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(
        ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts"));
    for (auto * buft = get_extra != nullptr ? get_extra(dev) : nullptr; buft != nullptr && *buft != nullptr; ++buft) {
        if (std::string(ggml_backend_buft_name(*buft)) == "AMX") {
            return *buft;
        }
    }
    return nullptr;
}

struct Case {
    int64_t k, n, m, batch;
    int64_t ne3 = 1;  // `batch` counts all matrices: ne2 * ne3
};

struct BlockQ8 {
    ggml_fp16_t d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8) == 34);

std::vector<float> reference_q8_0(const Case & c, const std::vector<uint8_t> & weights, const std::vector<float> & x) {
    const auto * w = reinterpret_cast<const BlockQ8 *>(weights.data());
    const int64_t kb = c.k / 32;
    std::vector<BlockQ8> a(static_cast<size_t>(kb));
    std::vector<float> out(static_cast<size_t>(c.n * c.m * c.batch));
    const auto from_float = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    for (int64_t row = 0; row < c.m * c.batch; ++row) {
        from_float(x.data() + row * c.k, a.data(), c.k);
        for (int64_t col = 0; col < c.n; ++col) {
            const BlockQ8 * b = w + col * kb;
            float acc = 0.0F;
            for (int64_t i = 0; i < kb; ++i) {
                int32_t sum = 0;
                for (int j = 0; j < 32; ++j) {
                    sum += static_cast<int32_t>(a[i].qs[j]) * b[i].qs[j];
                }
                acc = std::fma(static_cast<float>(sum), ggml_fp16_to_fp32(b[i].d) * ggml_fp16_to_fp32(a[i].d), acc);
            }
            out[static_cast<size_t>(row * c.n + col)] = acc;
        }
    }
    return out;
}

using ContextPtr = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using BackendPtr = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
using BufferPtr = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

int run(ggml_backend_t backend, ggml_backend_buffer_type_t buft, ggml_type type, const Case & c,
        const std::vector<int> & threads, std::mt19937 & rng) {
    std::normal_distribution<float> dist(0.0F, 1.0F);
    std::vector<float> wf(static_cast<size_t>(c.k * c.n)), x(static_cast<size_t>(c.k * c.m * c.batch));
    for (auto & v : wf) v = dist(rng);
    for (auto & v : x) v = dist(rng);
    // full-scale blocks: the largest sums and compensations
    for (int64_t j = 0; j < std::min<int64_t>(c.k, 32); ++j) {
        wf[static_cast<size_t>(j)] = 1.0F;
        x[static_cast<size_t>(j)] = -1.0F;
    }
    std::vector<uint8_t> wq(ggml_row_size(type, c.k) * static_cast<size_t>(c.n));
    ggml_quantize_chunk(type, wf.data(), wq.data(), 0, c.n, c.k, nullptr);

    ContextPtr wctx(ggml_init({ggml_tensor_overhead() * 4, nullptr, true}), ggml_free);
    ContextPtr gctx(ggml_init({ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true}), ggml_free);
    auto * w = ggml_new_tensor_2d(wctx.get(), type, c.k, c.n);
    BufferPtr wbuf(ggml_backend_alloc_ctx_tensors_from_buft(wctx.get(), buft), ggml_backend_buffer_free);
    engine::test::require(wbuf != nullptr, "AMX buffer allocation failed");
    ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
    auto * in = ggml_new_tensor_4d(gctx.get(), GGML_TYPE_F32, c.k, c.m, c.batch / c.ne3, c.ne3);
    auto * out = ggml_mul_mat(gctx.get(), w, in);
    // right after the output in the buffer: a kernel that writes past its end shows here
    auto * guard = ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, 4096);
    BufferPtr gbuf(ggml_backend_alloc_ctx_tensors(gctx.get(), backend), ggml_backend_buffer_free);
    engine::test::require(ggml_backend_supports_op(backend, out), "AMX buffer does not take this MUL_MAT");
    auto * graph = ggml_new_graph(gctx.get());
    ggml_build_forward_expand(graph, out);
    ggml_backend_tensor_set(in, x.data(), 0, x.size() * sizeof(float));

    std::vector<float> want;
    if (type == GGML_TYPE_Q8_0) {
        want = reference_q8_0(c, wq, x);
    } else {
        const int64_t rows = c.m * c.batch;
        ContextPtr rctx(ggml_init({ggml_tensor_overhead() * 4 + ggml_graph_overhead(), nullptr, true}), ggml_free);
        auto * row_in = ggml_new_tensor_1d(rctx.get(), GGML_TYPE_F32, c.k);
        auto * row_out = ggml_mul_mat(rctx.get(), w, row_in);
        BufferPtr rbuf(ggml_backend_alloc_ctx_tensors(rctx.get(), backend), ggml_backend_buffer_free);
        auto * row_graph = ggml_new_graph(rctx.get());
        ggml_build_forward_expand(row_graph, row_out);
        ggml_backend_cpu_set_n_threads(backend, 1);
        want.resize(static_cast<size_t>(c.n * rows));
        for (int64_t row = 0; row < rows; ++row) {
            ggml_backend_tensor_set(row_in, x.data() + row * c.k, 0, ggml_nbytes(row_in));
            engine::test::require(ggml_backend_graph_compute(backend, row_graph) == GGML_STATUS_SUCCESS, "graph failed");
            ggml_backend_tensor_get(row_out, want.data() + row * c.n, 0, ggml_nbytes(row_out));
        }
    }
    int failed = 0;
    std::vector<float> got(static_cast<size_t>(c.n * c.m * c.batch));
    for (const int nth : threads) {
        ggml_backend_cpu_set_n_threads(backend, nth);
        std::memset(out->data, 0xff, ggml_nbytes(out));
        std::memset(guard->data, 0x5a, ggml_nbytes(guard));
        engine::test::require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "graph failed");
        ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
        const auto * guard_bytes = static_cast<const uint8_t *>(guard->data);
        for (size_t i = 0; i < ggml_nbytes(guard); ++i) {
            if (guard_bytes[i] != 0x5a) {
                std::printf("FAIL %s K=%lld N=%lld M=%lld batch=%lld threads=%d: changed byte %zu after the output\n",
                    ggml_type_name(type), (long long) c.k, (long long) c.n, (long long) c.m, (long long) c.batch, nth, i);
                ++failed;
                break;
            }
        }
        if (std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) != 0) {
            size_t bad = 0;
            while (std::memcmp(&got[bad], &want[bad], sizeof(float)) == 0) ++bad;
            std::printf("FAIL %s K=%lld N=%lld M=%lld batch=%lld threads=%d: first difference at row %zu column %zu: %.9g, expected %.9g\n",
                ggml_type_name(type), (long long) c.k, (long long) c.n, (long long) c.m, (long long) c.batch, nth,
                bad / static_cast<size_t>(c.n), bad % static_cast<size_t>(c.n), got[bad], want[bad]);
            ++failed;
        }
    }
    return failed;
}

}  // namespace

int main() {
    const auto buft = amx_buffer_type();
    if (buft == nullptr) {
        std::printf("amx_mul_mat_test: this build or CPU has no AMX buffer, nothing to check\n");
        return 0;
    }
    BackendPtr backend(ggml_backend_cpu_init(), ggml_backend_free);
    std::mt19937 rng(7);
    std::vector<int> all;
    for (int i = 1; i <= 24; ++i) all.push_back(i);
    const std::vector<int> some = {1, 3, 6, 7, 16};
    int failed = 0, cases = 0;
    const auto check = [&](ggml_type type, const Case & c, const std::vector<int> & threads) {
        failed += run(backend.get(), buft, type, c, threads, rng);
        ++cases;
    };
    for (const auto type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K}) {
        for (const int64_t n : {32, 64, 96, 1024, 2048, 3072, 6144}) {
            for (const int64_t k : {1024, 2048, 6144}) {
                check(type, {k, n, 1, 1}, all);
            }
        }
    }
    for (const int64_t k : {32, 96, 160, 1024}) {  // odd numbers of blocks too
        for (const int64_t n : {32, 96, 544}) {
            for (const int64_t m : {1, 2, 3, 4, 5, 7, 11, 12, 13, 16, 17, 23, 24, 25, 31, 32, 33, 47, 64, 85}) {
                check(GGML_TYPE_Q8_0, {k, n, m, 1}, some);
            }
        }
    }
    for (const auto type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K}) {  // lanes of a batch of sequences
        for (const int64_t m : {2, 3, 4, 6, 8, 16}) {
            for (const auto & [k, n] : {std::pair<int64_t, int64_t>{2048, 2048}, {2048, 6144}, {6144, 2048}, {1024, 3072}, {3072, 1024}}) {
                check(type, {k, n, m, 1}, {1, 6, 7, 16, 24});
            }
        }
    }
    check(GGML_TYPE_Q8_0, {2048, 128, 700, 1}, some);  // more rows than one L2-sized block of the input
    check(GGML_TYPE_Q8_0, {128, 64, 5, 3}, some);      // batches
    check(GGML_TYPE_Q8_0, {128, 64, 1, 3}, some);
    check(GGML_TYPE_Q8_0, {128, 64, 5, 6, 2}, some);   // ne2 = 3, ne3 = 2
    check(GGML_TYPE_Q8_0, {96, 32, 13, 4, 4}, all);    // ne2 = 1, ne3 = 4
    check(GGML_TYPE_Q8_0, {2048, 64, 390, 1}, some);   // last block of groups holds one group
    check(GGML_TYPE_Q8_0, {64, 32, 12, 1}, all);
    check(GGML_TYPE_Q8_0, {64, 32, 25, 1}, all);
    check(GGML_TYPE_Q8_0, {32, 2048, 1, 1}, all);
    check(GGML_TYPE_Q8_0, {32, 64, 40, 1}, some);
    std::printf("amx_mul_mat_test: %d cases, %s\n", cases, failed == 0 ? "all identical to the reference" : "FAILED");
    return failed == 0 ? 0 : 1;
}
