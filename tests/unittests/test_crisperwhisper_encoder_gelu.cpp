#include "engine/models/crisperwhisper/model.h"

#include "test_assert.h"

#include <optional>
#include <stdexcept>
#include <string>

using engine::core::BackendType;
using engine::models::crisperwhisper::backend_supports_gelu_erf_approx;
using engine::models::crisperwhisper::select_encoder_gelu;
using engine::modules::GeluApproximation;
using engine::test::require;

int main() {
    const std::optional<std::string> unset;
    const std::optional<std::string> exact = std::string("exact");
    const std::optional<std::string> approx = std::string("approx_erf");

    // Unset: approx_erf on CPU, exact on every other backend, even one that would report the op.
    require(select_encoder_gelu(unset, BackendType::Cpu, true) == GeluApproximation::ApproxErf, "CPU default");
    for (const auto backend : {BackendType::Cuda, BackendType::Hip, BackendType::Metal, BackendType::Vulkan,
             BackendType::Sycl, BackendType::WebGPU}) {
        require(select_encoder_gelu(unset, backend, false) == GeluApproximation::ExactErf, "GPU default");
        require(select_encoder_gelu(unset, backend, true) == GeluApproximation::ExactErf, "GPU default with op");
    }

    // Explicit values: exact always; approx_erf where the backend runs the op, exact (fallback) otherwise.
    require(select_encoder_gelu(exact, BackendType::Cpu, true) == GeluApproximation::ExactErf, "CPU exact");
    require(select_encoder_gelu(exact, BackendType::Cuda, false) == GeluApproximation::ExactErf, "CUDA exact");
    require(select_encoder_gelu(approx, BackendType::Cpu, true) == GeluApproximation::ApproxErf, "CPU approx_erf");
    require(select_encoder_gelu(approx, BackendType::Cuda, false) == GeluApproximation::ExactErf, "CUDA fallback");
    require(select_encoder_gelu(approx, BackendType::Cuda, true) == GeluApproximation::ApproxErf, "op present");

    bool threw = false;
    try {
        (void) select_encoder_gelu(std::string("tanh"), BackendType::Cpu, true);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    require(threw, "unknown value throws");

    // The CPU backend has the kernel, so the CPU default keeps the approx erf GELU.
    engine::core::ExecutionContext cpu({BackendType::Cpu, 0, 1});
    require(backend_supports_gelu_erf_approx(cpu.backend()), "CPU backend runs GELU_ERF_APPROX");
    require(select_encoder_gelu(unset, cpu.backend_type(), backend_supports_gelu_erf_approx(cpu.backend())) ==
            GeluApproximation::ApproxErf, "CPU session default");
    require(!backend_supports_gelu_erf_approx(nullptr), "null backend");
    return 0;
}
