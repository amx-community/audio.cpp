// generate_batch() of the Qwen3-TTS talker against generate(), on a small talker with generated weights: no model needed.
//
//   - codes: every item gets the codes generate() gives, for several numbers of lanes. The longest one runs for 300
//     frames: its attention mask is then larger than the nodes that follow the last attention, whose memory it must not
//     share, since a step writes only the cells it opens.
//   - abandoned: an item that is no longer needed ends without a report and does not change the others.
//   - retained cache: a large K/V cache is given back however the batch ends, a small one is kept for the next batch.
//   - alignment: no batching with an aligned K/V cache, whose size changes the rounding of generate().
#include "test_assert.h"
#include "test_cpu_threads.h"

#include "engine/framework/assets/tensor_source.h"
#include "engine/models/qwen3_tts/assets.h"
#include "engine/models/qwen3_tts/talker.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace qt = engine::models::qwen3_tts;

bool ends_with(std::string_view text, std::string_view tail) {
    return text.size() >= tail.size() && text.substr(text.size() - tail.size()) == tail;
}

// Every tensor the talker asks for, uniform with variance 1 / fan-in; norms and biases are 1.
class GeneratedSource final : public engine::assets::TensorSource {
public:
    explicit GeneratedSource(const qt::Qwen3TTSConfig & config) : talker_(config.talker), predictor_(config.code_predictor) {}

    const std::filesystem::path & source_path() const noexcept override { return path_; }
    bool has_tensor(std::string_view) const noexcept override { return true; }
    std::vector<engine::assets::TensorMetadata> tensors() const override { return {}; }

    engine::assets::TensorMetadata require_metadata(std::string_view name) const override {
        return {std::string(name), "F32", shape(name)};
    }

    engine::assets::RawTensorData require_tensor_data(std::string_view name) const override {
        const auto values = require_f32(name, std::nullopt);
        std::vector<std::byte> bytes(values.size() * sizeof(float));
        std::memcpy(bytes.data(), values.data(), bytes.size());
        return {require_metadata(name), std::move(bytes)};
    }

    std::vector<float> require_f32(
        std::string_view name, const std::optional<std::vector<int64_t>> & expected) const override {
        const auto dims = shape(name);
        engine::test::require(!expected || *expected == dims, "unexpected shape for " + std::string(name));
        int64_t count = 1;
        for (const auto dim : dims) {
            count *= dim;
        }
        std::vector<float> values(static_cast<size_t>(count), 1.0F);
        if (dims.size() > 1) {
            uint32_t seed = 1;
            for (const char c : name) {
                seed = seed * 31 + static_cast<unsigned char>(c);
            }
            std::mt19937 rng(seed);
            const float scale = std::sqrt(3.0F / static_cast<float>(count / dims.front()));
            for (auto & value : values) {
                value = scale * (static_cast<float>(rng() >> 8) / 8388608.0F - 1.0F);
            }
        }
        return values;
    }

    std::optional<std::vector<float>> optional_f32(
        std::string_view name, const std::optional<std::vector<int64_t>> & expected) const override {
        return require_f32(name, expected);
    }

    int64_t require_i64_scalar(std::string_view name) const override {
        throw std::runtime_error("unexpected scalar request: " + std::string(name));
    }

private:
    template <typename Config>
    static std::vector<int64_t> layer_shape(std::string_view name, const Config & config) {
        const int64_t hidden = config.hidden_size;
        const int64_t queries = config.num_attention_heads * config.head_dim;
        const int64_t keys = config.num_key_value_heads * config.head_dim;
        if (ends_with(name, "q_proj.weight")) return {queries, hidden};
        if (ends_with(name, "k_proj.weight") || ends_with(name, "v_proj.weight")) return {keys, hidden};
        if (ends_with(name, "o_proj.weight")) return {hidden, queries};
        if (ends_with(name, "q_norm.weight") || ends_with(name, "k_norm.weight")) return {config.head_dim};
        if (ends_with(name, "gate_proj.weight") || ends_with(name, "up_proj.weight")) return {config.intermediate_size, hidden};
        if (ends_with(name, "down_proj.weight")) return {hidden, config.intermediate_size};
        if (ends_with(name, "norm.weight")) return {hidden};
        throw std::runtime_error("unexpected tensor: " + std::string(name));
    }

    std::vector<int64_t> shape(std::string_view name) const {
        if (name == "talker.model.codec_embedding.weight" || name == "talker.codec_head.weight") {
            return {talker_.vocab_size, talker_.hidden_size};
        }
        if (name == "talker.model.text_embedding.weight") return {talker_.text_vocab_size, talker_.text_hidden_size};
        if (name == "talker.text_projection.linear_fc1.weight") return {talker_.text_hidden_size, talker_.text_hidden_size};
        if (name == "talker.text_projection.linear_fc1.bias") return {talker_.text_hidden_size};
        if (name == "talker.text_projection.linear_fc2.weight") return {talker_.hidden_size, talker_.text_hidden_size};
        if (name == "talker.text_projection.linear_fc2.bias") return {talker_.hidden_size};
        if (name == "talker.code_predictor.small_to_mtp_projection.weight") return {predictor_.hidden_size, talker_.hidden_size};
        if (name == "talker.code_predictor.small_to_mtp_projection.bias") return {predictor_.hidden_size};
        if (name.find("code_predictor.model.codec_embedding.") != std::string_view::npos) {
            return {predictor_.vocab_size, talker_.hidden_size};
        }
        if (name.find("code_predictor.lm_head.") != std::string_view::npos) return {predictor_.vocab_size, predictor_.hidden_size};
        return name.find("code_predictor.") != std::string_view::npos ? layer_shape(name, predictor_) : layer_shape(name, talker_);
    }

    std::filesystem::path path_ = "generated";
    qt::Qwen3TTSTalkerConfig talker_;
    qt::Qwen3TTSCodePredictorConfig predictor_;
};

std::shared_ptr<const qt::Qwen3TTSAssets> make_assets() {
    auto assets = std::make_shared<qt::Qwen3TTSAssets>();
    auto & talker = assets->config.talker;
    talker.max_position_embeddings = 2048;
    talker.hidden_size = 64;
    talker.text_hidden_size = 64;
    talker.text_vocab_size = 64;
    talker.intermediate_size = 128;
    talker.num_hidden_layers = 2;
    talker.num_attention_heads = 4;
    talker.num_key_value_heads = 2;
    talker.head_dim = 16;
    talker.num_code_groups = 4;
    talker.vocab_size = 1024 + 64;  // the last 1024 are never sampled
    talker.codec_bos_id = 1;
    talker.codec_pad_id = 2;
    talker.codec_think_id = 3;
    talker.codec_nothink_id = 4;
    talker.codec_think_bos_id = 5;
    talker.codec_think_eos_id = 6;
    talker.codec_eos_token_id = talker.vocab_size;  // never: max_new_tokens sets the lengths
    auto & predictor = assets->config.code_predictor;
    predictor.hidden_size = 32;
    predictor.intermediate_size = 64;
    predictor.num_hidden_layers = 2;
    predictor.num_attention_heads = 4;
    predictor.num_key_value_heads = 2;
    predictor.head_dim = 8;
    predictor.vocab_size = 64;
    assets->config.tts_bos_token_id = 1;
    assets->config.tts_eos_token_id = 2;
    assets->config.tts_pad_token_id = 3;
    assets->model_weights = std::make_shared<GeneratedSource>(assets->config);
    return assets;
}

std::shared_ptr<qt::Qwen3TalkerStepRuntime> make_runtime(int64_t kv_cache_alignment = 1) {
    const auto assets = make_assets();
    engine::core::BackendConfig backend;
    backend.threads = engine::test::cpu_threads(4);
    const qt::Qwen3Talker talker(assets->config.talker);
    constexpr size_t kArena = 32ull << 20;
    return talker.create_step_runtime(
        talker.create_weights_runtime(assets, backend, kArena, 4ull << 20, 4ull << 20,
            engine::assets::TensorStorageType::F32, qt::Qwen3TTSPerfMode::MixedAttention, kv_cache_alignment),
        2048, 2048);
}

qt::Qwen3TalkerBatchItem make_item(int index, int64_t max_new_tokens) {
    qt::Qwen3TalkerBatchItem item;
    item.prefill.prompt_mode = qt::Qwen3TalkerPromptMode::VoiceDesign;
    for (int i = 0; i < 9 + index % 4; ++i) {
        item.prefill.input_ids.push_back((7 * index + 5 * i + 4) % 64);
    }
    item.options.max_new_tokens = max_new_tokens;
    item.options.seed = static_cast<uint32_t>(100 + index);
    return item;
}

struct Outcome {
    std::map<size_t, std::vector<int32_t>> codes;
    std::map<size_t, std::string> errors;
    std::string stopped;  // by an exception
};

// `on_done` sees the outcome after every finished item and may throw; `abandoned` is asked with it.
Outcome run_batch(qt::Qwen3TalkerStepRuntime & runtime, int64_t lanes, const std::vector<qt::Qwen3TalkerBatchItem> & items,
    const std::function<void(const Outcome &)> & on_done = {},
    const std::function<bool(const Outcome &, size_t)> & abandoned = {}) {
    Outcome out;
    size_t next = 0;
    qt::Qwen3TalkerBatchCallbacks callbacks;
    callbacks.next = [&]() -> std::optional<qt::Qwen3TalkerBatchItem> {
        return next < items.size() ? std::optional(items[next++]) : std::nullopt;
    };
    callbacks.done = [&](size_t index, qt::Qwen3SpeechCodes codes) {
        engine::test::require(out.codes.emplace(index, std::move(codes.codes)).second, "an item was reported twice");
        if (on_done) on_done(out);
    };
    callbacks.failed = [&](size_t index, std::exception_ptr error) {
        try {
            std::rethrow_exception(error);
        } catch (const std::exception & exception) {
            out.errors[index] = exception.what();
        }
    };
    if (abandoned) {
        callbacks.abandoned = [&](size_t index) { return abandoned(out, index); };
    }
    try {
        runtime.generate_batch(lanes, callbacks);
    } catch (const std::exception & error) {
        out.stopped = error.what();
    }
    return out;
}

void run_tests() {
    using engine::test::require;
    const auto runtime = make_runtime();
    require(runtime->supports_batch(), "the CPU backend must support batches");
    std::vector<qt::Qwen3TalkerBatchItem> items;
    std::vector<std::vector<int32_t>> expected;
    for (const int64_t frames : {40, 300, 2, 17, 3, 120, 299, 64, 1, 200}) {
        items.push_back(make_item(static_cast<int>(items.size()), frames));
        const auto & item = items.back();
        expected.push_back(runtime->generate(item.prefill, item.options, item.options.repetition_penalty).generated_codes.codes);
        // The last frame of a length-limited sequence is dropped.
        require(expected.back().size() == static_cast<size_t>(4 * (frames - 1)), "unexpected length from generate()");
    }
    for (const int64_t lanes : {2, 3, 6, 8}) {
        const auto out = run_batch(*runtime, lanes, items);
        require(out.stopped.empty() && out.errors.empty() && out.codes.size() == items.size(),
            "a batch of " + std::to_string(lanes) + " lanes did not finish: " + out.stopped);
        for (const auto & [index, codes] : out.codes) {
            require(codes == expected[index],
                "item " + std::to_string(index) + " differs from generate() with " + std::to_string(lanes) + " lanes");
        }
    }

    // Items 1 and 6 are the long ones; 1 is dropped as soon as anything has finished.
    {
        const auto out = run_batch(*runtime, 3, items, {},
            [](const Outcome & seen, size_t index) { return index == 1 && !seen.codes.empty(); });
        require(out.stopped.empty() && out.codes.size() == items.size() - 1 && out.codes.count(1) == 0,
            "an abandoned item must not be reported");
        for (const auto & [index, codes] : out.codes) {
            require(codes == expected[index], "item " + std::to_string(index) + " changed beside an abandoned one");
        }
    }

    // Six lanes past 512 rows each, ended by an exception and in the ordinary way.
    std::vector<qt::Qwen3TalkerBatchItem> long_items;
    for (int index = 0; index < 6; ++index) {
        long_items.push_back(make_item(index, index == 0 ? 520 : 700));
    }
    int64_t rows_at_end = 0;
    const auto stopped = run_batch(*runtime, 6, long_items, [&](const Outcome &) {
        rows_at_end = runtime->retained_batch_cache_rows();
        throw std::runtime_error("the client is gone");
    });
    require(stopped.stopped == "the client is gone", "the exception of a callback must end the batch");
    require(rows_at_end > 6 * 512, "the cache of six long lanes is smaller than expected");
    require(runtime->retained_batch_cache_rows() == 0, "a stopped batch kept " +
        std::to_string(runtime->retained_batch_cache_rows()) + " rows of K/V cache");
    require(run_batch(*runtime, 6, long_items).codes.size() == long_items.size(), "the batch after a stopped one did not finish");
    require(runtime->retained_batch_cache_rows() == 0, "a finished batch kept a large K/V cache");
    const auto after = run_batch(*runtime, 3, {items[0], items[3]});
    require(after.codes.at(0) == expected[0] && after.codes.at(1) == expected[3], "wrong codes after a stopped batch");
    require(runtime->retained_batch_cache_rows() > 0, "a small K/V cache must be kept for the next batch");

    require(!make_runtime(512)->supports_batch(), "an aligned K/V cache must turn batching off");
}

}  // namespace

int main() {
    try {
        run_tests();
        std::puts("qwen3_tts_talker_batch_test: ok");
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "qwen3_tts_talker_batch_test: %s\n", error.what());
        return 1;
    }
}
