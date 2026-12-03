#pragma once

#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/audio/dsp.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/modules/speech_encoders/whisper_embedding.h"
#include "engine/framework/modules/transformers/transformer_blocks.h"
#include "engine/framework/runtime/model.h"
#include "engine/framework/tokenizers/llama_bpe.h"

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace engine::models::crisperwhisper {

struct CrisperWhisperAssets {
    assets::ResourceBundle resources;
    std::shared_ptr<const assets::TensorSource> source;
    std::shared_ptr<tokenizers::LlamaBpeTokenizer> tokenizer;
    modules::WhisperEmbeddingConfig encoder;
    int64_t decoder_layers = 0, decoder_heads = 0, decoder_ffn = 0;
    int64_t vocabulary_size = 0, max_positions = 0;
    int32_t eos = 0;
    std::vector<int32_t> suppress;
    std::vector<bool> control_tokens;
    std::vector<std::pair<int64_t, int64_t>> alignment_heads;
    // Language code -> token id of <|xx|>, in vocabulary order.
    std::vector<std::pair<std::string, int32_t>> languages;
    int32_t start_of_transcript = -1;

    std::vector<int32_t> prompt(const std::string & language, const std::string & mode,
                                const std::string & context = {}, const std::string & transcript = {}) const;
    std::string decode_text(const std::vector<int32_t> & tokens) const;
};

struct CrisperWhisperWeights {
    std::unique_ptr<core::BackendWeightStore> store;
    modules::WhisperEmbeddingWeights encoder;
    std::vector<modules::TransformerDecoderBlockWeights> decoder;
    core::TensorValue embedding, positions;
    modules::NormWeights decoder_norm;
};

// Spoken-language probabilities for one encoder window, most likely first.
struct CrisperWhisperLanguageScores {
    std::vector<std::pair<std::string, float>> ranked;
    double encoder_ms = 0.0;
    double decoder_ms = 0.0;
};

struct CrisperWhisperWord {
    std::string text;
    double start = -1.0, end = -1.0;
};

struct CrisperWhisperDecodeResult {
    std::vector<int32_t> tokens;
    std::vector<float> attention;
    audio::WhisperLogMelFeatures features;
    std::vector<CrisperWhisperWord> words;
    bool reached_eos = false;
    double stop_probability = -1.0;
    // Wall time of this window: encoder (0 when the language probe already encoded it) and all decoder steps.
    double encoder_ms = 0.0;
    double decoder_ms = 0.0;
    int64_t decoder_steps = 0;
};

std::vector<CrisperWhisperWord> align_words(const CrisperWhisperAssets & assets,
    const CrisperWhisperDecodeResult & decoded, const std::string & language);
std::vector<CrisperWhisperWord> align_transcript(const std::string & text,
    const std::vector<CrisperWhisperWord> & hypothesis, double duration);

std::shared_ptr<const CrisperWhisperAssets> load_assets(const std::filesystem::path & path);
std::unique_ptr<CrisperWhisperWeights> load_weights(
    const CrisperWhisperAssets & assets, core::ExecutionContext & execution, assets::TensorStorageType type);

// Encoder GELU for the session option crisperwhisper.encoder_gelu (nullopt when unset). Unset: approx_erf on the CPU
// backend, exact on any other backend. approx_erf on a backend that lacks the op (approx_supported false) gives exact;
// the session warns. Any other value throws.
modules::GeluApproximation select_encoder_gelu(const std::optional<std::string> & requested,
    core::BackendType backend, bool approx_supported);
// Whether the backend runs ggml_gelu_erf_approx (GGML_UNARY_OP_GELU_ERF_APPROX); ggml has a kernel only on CPU.
bool backend_supports_gelu_erf_approx(ggml_backend_t backend);

// Encoder lowering choices (session options crisperwhisper.encoder_attention / crisperwhisper.encoder_gelu).
struct CrisperWhisperRuntimeOptions {
    bool encoder_flash_attention = false;
    modules::GeluApproximation encoder_gelu = modules::GeluApproximation::ExactErf;
};

class CrisperWhisperEncoderDecoderRuntime {
public:
    CrisperWhisperEncoderDecoderRuntime(const CrisperWhisperAssets & assets,
        const CrisperWhisperWeights & weights, core::ExecutionContext & execution,
        CrisperWhisperRuntimeOptions options = {});
    ~CrisperWhisperEncoderDecoderRuntime();
    CrisperWhisperDecodeResult transcribe(const std::vector<float> & samples,
        const std::vector<int32_t> & prompt, int64_t max_tokens,
        const std::string & language, double recovery_tail_sec = 0.0,
        const std::vector<int32_t> & sibling_prompt = {}, bool keep_denser_sibling = false,
        bool short_window = false);
    // short_window: audio of at most kShortWindowSamples (10 s) is encoded with a 10 s encoder context, and the
    // cross-attention cache after it holds the encoder output of silence (encoded once per runtime). The log-mel
    // features are those of the audio padded to 30 s, as for any window.
    static constexpr int64_t kShortWindowFrames = 500;
    static constexpr size_t kShortWindowSamples = kShortWindowFrames * 320;
    // One decoder step after <|startoftranscript|> (openai/whisper detect_language); the encoder
    // output is reused by the next transcribe() of the same samples.
    CrisperWhisperLanguageScores detect_language(const std::vector<float> & samples);

private:
    struct Graphs;
    void encode(const std::vector<float> & samples);
    void encode_short(const std::vector<float> & samples);
    const CrisperWhisperAssets & assets_;
    const CrisperWhisperWeights & weights_;
    core::ExecutionContext & execution_;
    CrisperWhisperRuntimeOptions options_;
    audio::WhisperLogMelExtractor frontend_;
    std::unique_ptr<Graphs> graphs_;
    std::vector<float> encoded_samples_;
    audio::WhisperLogMelFeatures encoded_features_;
    bool encoded_ = false;
    std::vector<std::vector<uint8_t>> silence_cache_;  // cross-attention key and value per decoder layer for silence
};

std::shared_ptr<runtime::IVoiceModelLoader> make_crisperwhisper_loader();

}  // namespace engine::models::crisperwhisper
