#pragma once

#include "engine/framework/runtime/cache_slots.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/streaming_audio.h"
#include "engine/framework/text/language_normalizer.h"
#include "engine/framework/runtime/streaming_tts_session.h"
#include "engine/models/qwen3_tts/assets.h"
#include "engine/models/qwen3_tts/prompt_tts_voice_clone.h"
#include "engine/models/qwen3_tts/speaker_encoder.h"
#include "engine/models/qwen3_tts/talker.h"
#include "engine/framework/codecs/qwen3_audio_tokenizer_runtime.h"
#include "engine/models/qwen3_tts/rknn_speech_decoder.h"
#include "engine/models/qwen3_tts/tokenizer_text.h"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace engine::models::qwen3_tts {

class Qwen3TTSSession
    : public runtime::RuntimeSessionBase
    , public runtime::IOfflineVoiceTaskSession
    , public runtime::StreamingTtsSessionBase {
public:
    Qwen3TTSSession(
        runtime::TaskSpec task,
        runtime::SessionOptions options,
        std::shared_ptr<const Qwen3TTSAssets> assets);

    std::string family() const override;
    runtime::VoiceTaskKind task_kind() const override;
    runtime::RunMode run_mode() const override;
    void prepare(const runtime::SessionPreparationRequest & request) override;
    runtime::TaskResult run(const runtime::TaskRequest & request) override;

protected:
    using ResultCallback = runtime::IBatchedOfflineVoiceTaskSession::ResultCallback;
    // run_batch() of BatchedQwen3TTSSession.
    void run_requests(const std::vector<runtime::TaskRequest> & requests, const ResultCallback & on_result);

private:
    runtime::TaskResult generate_stream(const runtime::TaskRequest & request) override;
    void reset_stream_state() override;

    struct VoicePromptCacheKey {
        std::string reference_text;
        Qwen3VoiceCloneMode mode = Qwen3VoiceCloneMode::Icl;
        int sample_rate = 0;
        int channels = 0;
        uint64_t sample_count = 0;
        uint64_t sample_hash = 0;
    };

    struct VoicePromptCacheKeyEqual {
        bool operator()(const VoicePromptCacheKey & lhs, const VoicePromptCacheKey & rhs) const noexcept;
    };

    struct VoicePromptCacheEntry {
        Qwen3VoiceClonePrompt prompt;
        // Decoder history after prompt.reference_codes, made on the first decode that uses it.
        std::shared_ptr<const codecs::Qwen3SpeechDecoderReferenceState> decoder_state;
    };

    Qwen3TTSRequest make_request(const runtime::TaskRequest & request) const;
    // The request after text_normalization, with that option turned off: a request is normalized once.
    runtime::TaskRequest with_normalized_text(const runtime::TaskRequest & request);
    runtime::TaskResult synthesize(const runtime::TaskRequest & request, bool streaming, int64_t default_text_chunk_size);
    // Generates the text chunks of all requests in shared batches. A request is delivered when its last chunk is ready;
    // one that fails leaves its exception in the returned list, at its index.
    std::vector<std::exception_ptr> synthesize_batch(
        const std::vector<runtime::TaskRequest> & requests,
        const ResultCallback & on_result,
        int64_t default_text_chunk_size);
    Qwen3TalkerPrefill build_prefill(const Qwen3TTSRequest & request, std::shared_ptr<VoicePromptCacheEntry> & voice);
    runtime::AudioBuffer decode_speech(const Qwen3SpeechCodes & codes,
        VoicePromptCacheEntry * voice = nullptr) const;
    runtime::AudioBuffer generate_audio(
        const Qwen3TalkerPrefill & prefill,
        const Qwen3TTSGenerationOptions & options,
        VoicePromptCacheEntry * voice,
        int64_t stream_frames,
        runtime::StreamingAudioChunkPolicy stream_policy,
        double & talker_ms,
        double & decoder_ms);
    // The entry stays valid while the caller holds it, also after the cache has dropped it for another voice.
    std::shared_ptr<VoicePromptCacheEntry> resolve_voice_prompt(
        const Qwen3VoiceCloneInput & input,
        const Qwen3TTSVoiceClonePromptBuilder & prompt_builder);

    runtime::TaskSpec task_;
    std::shared_ptr<const Qwen3TTSAssets> assets_;
    size_t talker_graph_arena_bytes_ = 32ull * 1024ull * 1024ull;
    size_t speech_encoder_graph_arena_bytes_ = 32ull * 1024ull * 1024ull;
    size_t speech_decoder_graph_arena_bytes_ = 32ull * 1024ull * 1024ull;
    size_t speaker_encoder_graph_arena_bytes_ = 32ull * 1024ull * 1024ull;
    // No-alloc GGML context capacities for reusable constant tensor descriptors.
    // Generous on purpose; ConstantTensorCache fits them to the host when it has
    // to, so a small machine is not asked to reserve what it does not have.
    size_t talker_constant_context_bytes_ = 4ull * 1024ull * 1024ull;
    size_t code_predictor_constant_context_bytes_ = 4ull * 1024ull * 1024ull;
    size_t speech_decoder_constant_context_bytes_ = 4ull * 1024ull * 1024ull;
    engine::assets::TensorStorageType talker_weight_storage_type_ = engine::assets::TensorStorageType::Native;
    engine::assets::TensorStorageType speech_encoder_weight_storage_type_ = engine::assets::TensorStorageType::Native;
    engine::assets::TensorStorageType speech_decoder_weight_storage_type_ = engine::assets::TensorStorageType::Native;
    engine::assets::TensorStorageType conv_weight_storage_type_ = engine::assets::TensorStorageType::F32;
    std::unique_ptr<RknnSpeechDecoder> rknn_decoder_;
    int64_t speech_decoder_code_groups_ = 0;
    bool mem_saver_ = false;
    // Voice the concatenated codes of all text chunks in one decode pass; false voices each chunk.
    bool stitch_decode_ = false;
    engine::text::LanguageNormalizer text_normalizer_;
    // Offline cloning: keep the decoder state after the reference instead of decoding the reference on every request.
    bool reference_decoder_cache_ = false;
    // Sequences generated together: requests of run_batch(), text chunks of one offline request. 1 is no batching.
    int64_t offline_batch_size_ = 1;
    // Where offline requests are split that do not set text_chunk_size themselves.
    int64_t text_chunk_size_ = 0;
    // The same for run(): shorter by default while batching.
    int64_t single_text_chunk_size_ = 0;
    Qwen3TextTokenizer text_tokenizer_;
    Qwen3Talker talker_;
    std::shared_ptr<const Qwen3TalkerWeightsRuntime> talker_weights_;
    std::shared_ptr<Qwen3TalkerStepRuntime> talker_step_;
    core::ExecutionContext voice_prompt_context_;
    std::unique_ptr<codecs::Qwen3SpeechTokenizerDecoderRuntime> speech_decoder_;
    std::unique_ptr<codecs::Qwen3SpeechTokenizerEncoderRuntime> speech_encoder_;
    std::unique_ptr<Qwen3TTSEcapaTdnnEncoderRuntime> speaker_encoder_;
    runtime::CacheSlots<VoicePromptCacheKey, std::shared_ptr<VoicePromptCacheEntry>, VoicePromptCacheKeyEqual> voice_prompt_cache_;
    runtime::StreamingAudioController<int32_t> stream_audio_;
};

// With offline_batch_size above 1. A session that would only run the requests in turn does not advertise batching to the server.
class BatchedQwen3TTSSession final
    : public Qwen3TTSSession
    , public runtime::IBatchedOfflineVoiceTaskSession {
public:
    using Qwen3TTSSession::Qwen3TTSSession;
    using ResultCallback = runtime::IBatchedOfflineVoiceTaskSession::ResultCallback;
    std::vector<runtime::TaskResult> run_batch(const std::vector<runtime::TaskRequest> & requests) override;
    void run_batch(const std::vector<runtime::TaskRequest> & requests, const ResultCallback & on_result) override;
};

std::unique_ptr<runtime::IVoiceTaskSession> make_qwen3_tts_session(
    const runtime::TaskSpec & task,
    const runtime::SessionOptions & options,
    std::shared_ptr<const Qwen3TTSAssets> assets);

}  // namespace engine::models::qwen3_tts
