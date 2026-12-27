#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend.h"
#include "engine/models/qwen3_tts/assets.h"
#include "engine/models/qwen3_tts/types.h"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace engine::models::qwen3_tts {

enum class Qwen3TalkerPromptMode {
    VoiceClone,
    VoiceDesign,
    CustomVoice,
};

struct Qwen3TalkerPrefill {
    Qwen3TalkerPromptMode prompt_mode = Qwen3TalkerPromptMode::VoiceClone;
    std::vector<int32_t> input_ids;
    std::vector<int32_t> instruct_ids;
    std::vector<int32_t> reference_ids;
    std::optional<Qwen3SpeechCodes> reference_codes = std::nullopt;
    std::optional<Qwen3SpeakerEmbedding> speaker_embedding = std::nullopt;
    std::string speaker;
    std::string language = "Auto";
    bool icl_mode = false;
    bool x_vector_only_mode = false;
    Qwen3TextConditioningMode text_conditioning_mode = Qwen3TextConditioningMode::Prefill;
};

struct Qwen3TalkerCodes {
    Qwen3SpeechCodes generated_codes;
    Qwen3SpeechCodes decoder_input_codes;
};

void validate_qwen3_talker_voice_clone_prefill(
    const Qwen3TalkerPrefill & prefill,
    int64_t hidden_size);

struct Qwen3TalkerBatchItem {
    Qwen3TalkerPrefill prefill;
    Qwen3TTSGenerationOptions options;
};

// Items are numbered in the order next() returns them, and end in any order. Exceptions of the callbacks stop the batch.
struct Qwen3TalkerBatchCallbacks {
    std::function<std::optional<Qwen3TalkerBatchItem>()> next;  // no value: no more items
    std::function<void(size_t, Qwen3SpeechCodes)> done;
    std::function<void(size_t, std::exception_ptr)> failed;  // only this item; the others go on
    std::function<bool(size_t)> abandoned;  // optional: true ends an item that is no longer needed, without a report
};

class Qwen3TalkerWeightsRuntime;
class Qwen3TalkerStepRuntime;

class Qwen3TalkerStepRuntime {
public:
    class Impl;
    explicit Qwen3TalkerStepRuntime(std::unique_ptr<Impl> impl);
    ~Qwen3TalkerStepRuntime();

    Qwen3TalkerCodes generate(
        const Qwen3TalkerPrefill & prefill,
        const Qwen3TTSGenerationOptions & options,
        float repetition_penalty = 1.05F,
        const std::function<void(const std::vector<int32_t> &)> & on_frame = {});
    // Several sequences in every pass over the weights, up to `lanes` at a time. The codes of an item are those of
    // generate() with its options.repetition_penalty, up to rounding of long K/V caches.
    bool supports_batch() const noexcept;
    void generate_batch(int64_t lanes, const Qwen3TalkerBatchCallbacks & callbacks);
    // Rows of the K/V cache, all lanes together, that the last batch left for the next one.
    int64_t retained_batch_cache_rows() const noexcept;
    int64_t release_cached_step_graph();

private:
    std::unique_ptr<Impl> impl_;
};

class Qwen3Talker {
public:
    explicit Qwen3Talker(Qwen3TTSTalkerConfig config);

    const Qwen3TTSTalkerConfig & config() const noexcept;

    std::shared_ptr<const Qwen3TalkerWeightsRuntime> create_weights_runtime(
        std::shared_ptr<const Qwen3TTSAssets> assets,
        const core::BackendConfig & backend_config,
        size_t graph_arena_bytes,
        size_t talker_constant_context_bytes,
        size_t code_predictor_constant_context_bytes,
        engine::assets::TensorStorageType weight_storage_type,
        Qwen3TTSPerfMode perf_mode,
        int64_t kv_cache_alignment = 1,
        bool packed_projections = false,
        ggml_type kv_cache_type = GGML_TYPE_F32,
        bool optimized_kv_cache_write = false,
        bool bf16_activations = false) const;

    std::shared_ptr<Qwen3TalkerStepRuntime> create_step_runtime(
        std::shared_ptr<const Qwen3TalkerWeightsRuntime> weights,
        int64_t prompt_capacity,
        int64_t generation_capacity) const;

private:
    Qwen3TTSTalkerConfig config_;
};

}  // namespace engine::models::qwen3_tts
