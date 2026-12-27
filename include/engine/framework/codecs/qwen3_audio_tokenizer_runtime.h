#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/io/json.h"
#include "engine/framework/modules/optimizations/conv1d_direct.h"
#include "engine/framework/runtime/session.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace engine::core { class ConstantTensorCache; }

namespace engine::codecs {

// Row-major [frames, code_groups] codes for the Qwen3 12.5 Hz audio tokenizer.
struct Qwen3SpeechCodes {
    std::vector<int32_t> codes;
    int64_t frames = 0;
    int64_t code_groups = 0;
};

// Qwen3 encodes one semantic code and the remaining active acoustic codes.
// Checkpoints can contain more acoustic codebooks than the decoder consumes.
struct Qwen3AudioTokenizerEncoderConfig {
    int64_t sample_rate = 24000;
    int64_t filters = 64;
    int64_t kernel_size = 7;
    int64_t last_kernel_size = 3;
    int64_t residual_kernel_size = 3;
    int64_t compress = 2;
    std::vector<int64_t> strides{4, 5, 6, 8};
    int64_t hidden_size = 512;
    int64_t intermediate_size = 2048;
    int64_t num_layers = 8;
    int64_t num_heads = 8;
    float norm_eps = 1.e-5F;
    int64_t codebook_dim = 256;
    int64_t codebook_size = 2048;
    int64_t active_quantizers = 16;
};

Qwen3AudioTokenizerEncoderConfig parse_qwen3_audio_tokenizer_encoder_config(const io::json::Value & root);

struct Qwen3AudioTokenizerDecoderConfig {
    int64_t codebook_size = 0;
    int64_t codebook_dim = 0;
    int64_t latent_dim = 0;
    int64_t hidden_size = 0;
    int64_t intermediate_size = 0;
    int64_t decoder_dim = 0;
    int64_t num_heads = 0;
    int64_t num_kv_heads = 0;
    int64_t num_layers = 0;
    int64_t num_quantizers = 0;
    int64_t num_semantic_quantizers = 1;
    int64_t sliding_window = 0;
    int64_t head_dim = 0;
    float rope_theta = 10000.0F;
    float rms_norm_eps = 1.0e-5F;
    std::vector<int64_t> upsample_rates;
    std::vector<int64_t> upsampling_ratios;
};

Qwen3AudioTokenizerDecoderConfig parse_qwen3_audio_tokenizer_decoder_config(const io::json::Value & root);

struct Qwen3SpeechTokenizerEncoderWeights;
class Qwen3SpeechTokenizerEncoderGraph;

// Session-owned encoder graph and weights; execution_context must outlive it.
class Qwen3SpeechTokenizerEncoderRuntime {
public:
    Qwen3SpeechTokenizerEncoderRuntime(
        std::shared_ptr<const assets::TensorSource> source,
        core::ExecutionContext & execution_context,
        size_t graph_arena_bytes,
        engine::assets::TensorStorageType linear_weight_storage_type,
        engine::assets::TensorStorageType conv_weight_storage_type,
        bool flash_attention,
        Qwen3AudioTokenizerEncoderConfig config = {});
    ~Qwen3SpeechTokenizerEncoderRuntime();

    void release_runtime_graph();
    size_t cached_graph_count() const noexcept { return graph_ ? 1 : 0; }

    Qwen3SpeechCodes encode(const runtime::AudioBuffer & audio) const;

private:
    std::shared_ptr<const Qwen3SpeechTokenizerEncoderWeights> weights_;
    core::ExecutionContext * execution_context_ = nullptr;
    size_t graph_arena_bytes_ = 0;
    bool flash_attention_ = false;
    std::unique_ptr<core::ConstantTensorCache> constants_;
    mutable std::unique_ptr<Qwen3SpeechTokenizerEncoderGraph> graph_;
};

struct Qwen3SpeechTokenizerDecoderWeights;
class Qwen3SpeechTokenizerDecoderGraph;
class Qwen3SpeechDecoderStreamState;
// Decoder history after a voice reference; immutable, usable only with the runtime that made it.
struct Qwen3SpeechDecoderReferenceState;

// Owns offline/windowed/stateful graphs and stream state for one session.
// execution_context must outlive the runtime; reset_stream() starts an utterance.
class Qwen3SpeechTokenizerDecoderRuntime {
public:
    static constexpr int kSampleRate = 24000;
    static constexpr int64_t kSamplesPerFrame = 1920;
    static constexpr int64_t kLeftContextFrames = 25;
    Qwen3SpeechTokenizerDecoderRuntime(
        std::shared_ptr<const assets::TensorSource> source,
        const Qwen3AudioTokenizerDecoderConfig & config,
        core::ExecutionContext & execution_context,
        size_t graph_arena_bytes,
        size_t constant_context_bytes,
        engine::assets::TensorStorageType linear_weight_storage_type,
        engine::assets::TensorStorageType conv_weight_storage_type,
        bool flash_attention,
        bool stateful_stream = false,
        // The convolutions through conv1d_direct with F32 weights instead of the ggml graphs (audio equal up to rounding);
        // a CPU kernel, resolved against execution_context's backend.
        modules::conv1d_direct::Policy conv1d_direct = modules::conv1d_direct::Policy::Off,
        // Fork patch: where a CPU session has AMX-BF16, the wide convolutions on its tiles (input rounded to BF16) and the
        // others on the AVX-512 kernel, whatever conv1d_direct says.
        bool amx_convolutions = false);
    ~Qwen3SpeechTokenizerDecoderRuntime();

    // Fork patch: whether the convolutions run on the AMX-BF16 tiles (requested, not switched off, and the CPU has them).
    bool amx_convolutions() const noexcept { return amx_convolutions_; }

    runtime::AudioBuffer decode(const Qwen3SpeechCodes & codec_codes) const;
    runtime::AudioBuffer decode_stream_chunk(
        const Qwen3SpeechCodes & codec_codes,
        int64_t context_frames,
        int64_t frames_per_chunk) const;

    // Reference lengths whose decoder state can stand in for decoding the reference again.
    static bool can_prime_reference(int64_t frames) noexcept;
    // Decode a voice reference once and keep the convolution and attention history it leaves.
    std::shared_ptr<const Qwen3SpeechDecoderReferenceState> prime_reference(const Qwen3SpeechCodes & reference) const;
    bool matches_reference(const Qwen3SpeechDecoderReferenceState & state, const Qwen3SpeechCodes & reference) const;
    // Audio of the codes that follow the reference: decode(reference + codes) without the reference samples, with the
    // same chunk boundaries. Equal up to floating point summation order.
    runtime::AudioBuffer decode_after_reference(
        const Qwen3SpeechDecoderReferenceState & state,
        const Qwen3SpeechCodes & codec_codes) const;

    // Clear stateful convolution and attention history between utterances.
    void reset_stream() const;
    // Drop all decoder workspaces and history between utterances, keeping weights.
    void release_runtime_graphs();
    size_t cached_graph_count() const noexcept;

private:
    struct DecodeStats;
    void validate_codes(const Qwen3SpeechCodes & codec_codes) const;
    void decode_chunks(const Qwen3SpeechCodes & codec_codes, int64_t first_frame,
                       std::vector<float> & samples, DecodeStats & stats) const;

    core::ExecutionContext * execution_context_ = nullptr;
    std::shared_ptr<const Qwen3SpeechTokenizerDecoderWeights> weights_;
    size_t graph_arena_bytes_ = 0;
    bool flash_attention_ = false;
    std::unique_ptr<core::ConstantTensorCache> constants_;
    bool stateful_stream_ = false;
    bool amx_convolutions_ = false;
    mutable std::unique_ptr<Qwen3SpeechDecoderStreamState> stream_state_;
    mutable int64_t stream_graph_capacity_ = 0;
    mutable std::map<int64_t, std::unique_ptr<Qwen3SpeechTokenizerDecoderGraph>> stateful_graphs_;
    // Offline decoding keeps one graph: graph_ or, after a primed reference, reference_graph_ with its own history.
    mutable std::unique_ptr<Qwen3SpeechDecoderStreamState> reference_state_;
    mutable std::unique_ptr<Qwen3SpeechTokenizerDecoderGraph> reference_graph_;
    mutable std::unique_ptr<Qwen3SpeechTokenizerDecoderGraph> graph_;
    mutable std::unique_ptr<Qwen3SpeechTokenizerDecoderGraph> stream_graph_;
    mutable std::unique_ptr<Qwen3SpeechTokenizerDecoderGraph> stream_initial_graph_;
    // Always present to keep this public class layout identical when the private
    // Strix Halo compile definition differs between translation units.
    mutable std::array<std::unique_ptr<Qwen3SpeechTokenizerDecoderGraph>, 2> optimized_graphs_;
};

}  // namespace engine::codecs
