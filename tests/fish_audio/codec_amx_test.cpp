// Fork patch: the Fish DAC waveform decoder with its convolutions on AMX-BF16 or AVX512-FP16 tiles against the graph that
// AUDIOCPP_FISH_CODEC_AMX=0 keeps. The codec has its real shapes and generated weights, so no model is needed: offline,
// streaming and windowed decoding, one frame (shorter than the history of a dilated convolution) to 24. On a CPU without
// the tiles both decoders are the same graph and must agree exactly.
#include "test_cpu_threads.h"

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/codecs/fish_dac_codec_runtime.h"
#include "engine/framework/core/amx.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/modules/optimizations/conv1d_direct.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace assets = engine::assets;
using engine::codecs::FishDacCodecRuntime;
using engine::codecs::FishDacCodes;

// The tensors of the codec. A weight is uniform with variance gain^2 / fan-in, so the levels stay near 1 through the
// decoder; gain 0 marks what only the encoder reads.
class GeneratedCodec final : public assets::TensorSource {
public:
    GeneratedCodec() {
        const int64_t dim = 1024;
        conv("encoder.block.0.conv", {64, 1, 7}, 64);
        int64_t channels = 64;
        const int64_t encoder_strides[] = {2, 4, 8, 8};
        for (int block = 0; block < 4; ++block) {
            const auto prefix = "encoder.block." + std::to_string(block + 1) + ".block";
            for (int unit = 0; unit < 3; ++unit) residual(prefix + "." + std::to_string(unit), channels, 0.0F);
            snake(prefix + ".3", channels);
            conv(prefix + ".4.conv", {2 * channels, channels, 2 * encoder_strides[block]}, 2 * channels);
            channels *= 2;
            if (block == 3) transformer(prefix + ".5", 4, 0.0F);
        }
        snake("encoder.block.5", dim);
        conv("encoder.block.6.conv", {dim, dim, 3}, dim);
        for (const std::string i : {"0", "1"}) {
            conv("quantizer.downsample." + i + ".0.conv", {dim, dim, 2}, dim);
            convnext("quantizer.downsample." + i + ".1", 0.0F);
            conv("quantizer.upsample." + i + ".0.conv", {dim, dim, 2}, dim, dim, 1.0F);
            convnext("quantizer.upsample." + i + ".1", 1.0F);
        }
        transformer("quantizer.pre_module", 8, 0.0F);
        transformer("quantizer.post_module", 8, 1.0F);
        quantizer("quantizer.semantic_quantizer.quantizers.0", 4096);
        for (int i = 0; i < 9; ++i) quantizer("quantizer.quantizer.quantizers." + std::to_string(i), 1024);
        conv("decoder.model.0.conv", {1536, dim, 7}, 1536, 7 * dim, 1.0F);
        channels = 1536;
        const int64_t strides[] = {8, 8, 4, 2};
        for (int block = 0; block < 4; ++block) {
            const auto prefix = "decoder.model." + std::to_string(block + 1) + ".block";
            snake(prefix + ".0", channels);
            conv(prefix + ".1.conv", {channels, channels / 2, 2 * strides[block]}, channels / 2, 2 * channels, 0.7F);
            channels /= 2;
            for (int unit = 0; unit < 3; ++unit) residual(prefix + "." + std::to_string(unit + 2), channels, 0.4F);
        }
        snake("decoder.model.5", channels);
        conv("decoder.model.6.conv", {1, channels, 7}, 1, 7 * channels, 0.2F);
    }

    const std::filesystem::path & source_path() const noexcept override { return path_; }
    bool has_tensor(std::string_view name) const noexcept override { return tensors_.count(std::string(name)) != 0; }
    assets::TensorMetadata require_metadata(std::string_view name) const override {
        return {std::string(name), "F32", tensors_.at(std::string(name)).shape};
    }
    std::vector<assets::TensorMetadata> tensors() const override { return {}; }
    assets::RawTensorData require_tensor_data(std::string_view name) const override {
        const auto values = generate(name);
        assets::RawTensorData raw{require_metadata(name), std::vector<std::byte>(values.size() * sizeof(float))};
        std::memcpy(raw.bytes.data(), values.data(), raw.bytes.size());
        return raw;
    }
    std::vector<float> require_f32(std::string_view name, const std::optional<std::vector<int64_t>> & shape) const override {
        if (shape && *shape != tensors_.at(std::string(name)).shape) {
            throw std::runtime_error("unexpected shape requested for " + std::string(name));
        }
        return generate(name);
    }
    std::optional<std::vector<float>> optional_f32(
        std::string_view name, const std::optional<std::vector<int64_t>> & shape) const override {
        if (!has_tensor(name)) return std::nullopt;
        return require_f32(name, shape);
    }
    int64_t require_i64_scalar(std::string_view name) const override {
        throw std::runtime_error("unexpected scalar request: " + std::string(name));
    }

private:
    struct Tensor {
        std::vector<int64_t> shape;
        float center = 0.0F;
        float spread = 0.0F;
    };

    void weight(const std::string & name, std::vector<int64_t> shape, int64_t fan_in, float gain) {
        tensors_[name] = {std::move(shape), 0.0F, gain * std::sqrt(3.0F / static_cast<float>(fan_in))};
    }
    void conv(const std::string & prefix, std::vector<int64_t> shape, int64_t outputs, int64_t fan_in = 1, float gain = 0.0F) {
        weight(prefix + ".weight", std::move(shape), fan_in, gain);
        tensors_[prefix + ".bias"] = {{outputs}, 0.0F, 0.02F};
    }
    void snake(const std::string & prefix, int64_t channels) { tensors_[prefix + ".alpha"] = {{1, channels, 1}, 1.0F, 0.2F}; }
    void residual(const std::string & prefix, int64_t channels, float gain) {
        snake(prefix + ".block.0", channels);
        conv(prefix + ".block.1.conv", {channels, channels, 7}, channels, 7 * channels, gain);
        snake(prefix + ".block.2", channels);
        conv(prefix + ".block.3.conv", {channels, channels, 1}, channels, channels, gain);
    }
    void convnext(const std::string & prefix, float gain) {
        conv(prefix + ".dwconv.conv", {1024, 1, 7}, 1024, 7, gain);
        tensors_[prefix + ".norm.weight"] = {{1024}, 1.0F, 0.1F};
        tensors_[prefix + ".norm.bias"] = {{1024}, 0.0F, 0.02F};
        conv(prefix + ".pwconv1", {4096, 1024}, 4096, 1024, gain);
        conv(prefix + ".pwconv2", {1024, 4096}, 1024, 4096, gain);
        tensors_[prefix + ".gamma"] = {{1024}, 0.2F, 0.05F};
    }
    void transformer(const std::string & prefix, int layers, float gain) {
        for (int i = 0; i < layers; ++i) {
            const auto layer = prefix + ".layers." + std::to_string(i);
            tensors_[layer + ".attention_norm.weight"] = {{1024}, 1.0F, 0.1F};
            tensors_[layer + ".ffn_norm.weight"] = {{1024}, 1.0F, 0.1F};
            for (const char * name : {"q_proj", "k_proj", "v_proj", "wo"}) {
                weight(layer + ".attention." + name + ".weight", {1024, 1024}, 1024, gain);
            }
            weight(layer + ".feed_forward.w1.weight", {3072, 1024}, 1024, gain);
            weight(layer + ".feed_forward.w2.weight", {1024, 3072}, 3072, gain);
            weight(layer + ".feed_forward.w3.weight", {3072, 1024}, 1024, gain);
            tensors_[layer + ".attention_layer_scale.gamma"] = {{1024}, 0.2F, 0.05F};
            tensors_[layer + ".ffn_layer_scale.gamma"] = {{1024}, 0.2F, 0.05F};
        }
        tensors_[prefix + ".norm.weight"] = {{1024}, 1.0F, 0.1F};
    }
    void quantizer(const std::string & prefix, int64_t size) {
        conv(prefix + ".in_proj", {8, 1024, 1}, 8);
        conv(prefix + ".out_proj", {1024, 8, 1}, 1024, 8, 0.3F);
        tensors_[prefix + ".codebook.weight"] = {{size, 8}, 0.0F, 1.7F};
    }

    std::vector<float> generate(std::string_view name) const {
        const auto & tensor = tensors_.at(std::string(name));
        int64_t count = 1;
        for (const int64_t d : tensor.shape) count *= d;
        uint64_t state = 14695981039346656037ULL;  // FNV-1a of the name, then a 64-bit LCG
        for (const char c : name) state = (state ^ static_cast<unsigned char>(c)) * 1099511628211ULL;
        std::vector<float> values(static_cast<size_t>(count));
        for (auto & value : values) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            const float u = static_cast<float>(static_cast<int32_t>(state >> 32)) / 2147483648.0F;
            value = tensor.center + tensor.spread * u;
        }
        return values;
    }

    std::map<std::string, Tensor> tensors_;
    std::filesystem::path path_ = "generated";
};

void set_switch(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

std::unique_ptr<FishDacCodecRuntime> make_codec(
    const std::shared_ptr<const assets::TensorSource> & source, const char * amx, const char * fp16, int threads) {
    set_switch("AUDIOCPP_FISH_CODEC_AMX", amx);
    set_switch("AUDIOCPP_FISH_CODEC_FP16", fp16);
    engine::codecs::FishDacCodecRuntimeOptions options;
    options.graph_arena_bytes = size_t{512} << 20;
    options.weight_context_bytes = size_t{32} << 20;
    options.matmul_weight_storage_type = assets::TensorStorageType::F16;
    options.conv_weight_storage_type = assets::TensorStorageType::F16;
    engine::core::BackendConfig backend;
    backend.threads = threads;
    engine::core::ExecutionContext execution(backend);
    auto component = engine::codecs::FishDacCodecComponent::load_from_tensor_source(
        source, {}, {}, execution.backend(), execution.backend_type(), options);
    return std::make_unique<FishDacCodecRuntime>(std::move(component), backend, threads, options.graph_arena_bytes);
}

FishDacCodes make_codes(int64_t first, int64_t frames) {
    FishDacCodes codes;
    codes.codebooks = 10;
    codes.frames = frames;
    for (int64_t book = 0; book < codes.codebooks; ++book) {
        for (int64_t frame = first; frame < first + frames; ++frame) {
            codes.codes.push_back(static_cast<int32_t>((frame * 131 + frame * frame * 7 + book * 37 + 17) % 1024));
        }
    }
    return codes;
}

std::vector<float> decode_stream(FishDacCodecRuntime & codec, int64_t frames) {
    codec.reset_decode_stream();
    std::vector<float> samples;
    const int64_t plan[] = {7, 1, 3, 8, 5};
    for (int64_t start = 0, step = 0; start < frames; ++step) {
        const int64_t count = std::min(plan[step % 5], frames - start);
        const auto audio = codec.decode_stream(make_codes(start, count));
        samples.insert(samples.end(), audio.samples.begin(), audio.samples.end());
        start += count;
    }
    return samples;
}

struct Outputs {
    std::vector<std::pair<std::string, std::vector<float>>> audio;
};

Outputs run(FishDacCodecRuntime & codec) {
    Outputs out;
    for (const int64_t frames : {1, 2, 24}) {
        out.audio.emplace_back("offline " + std::to_string(frames), codec.decode_codes(make_codes(0, frames)).samples);
    }
    const auto offline = out.audio.back().second;
    out.audio.emplace_back("stream", decode_stream(codec, 24));
    if (decode_stream(codec, 24) != out.audio.back().second) throw std::runtime_error("a second stream differs from the first");
    // Windows carry the history of every convolution, as the stream does, and within one kernel they repeat the offline
    // samples exactly. That is what catches a lost history: in one layer it is about as large as the rounding of the tiles.
    out.audio.emplace_back("windows of 8", codec.decode_codes_windowed(make_codes(0, 24), 8).samples);
    if (out.audio.back().second != offline) throw std::runtime_error("windowed decoding differs from offline decoding");
    return out;
}

void compare(const Outputs & graph, const Outputs & tiles, const std::string & label, bool exact, double min_snr) {
    for (size_t i = 0; i < graph.audio.size(); ++i) {
        const auto & expected = graph.audio[i].second;
        const auto & actual = tiles.audio[i].second;
        const auto name = label + ", " + graph.audio[i].first;
        if (expected.size() != actual.size()) throw std::runtime_error(name + ": length differs");
        double signal = 0.0, noise = 0.0;
        for (size_t s = 0; s < expected.size(); ++s) {
            if (!std::isfinite(actual[s])) throw std::runtime_error(name + ": nonfinite audio");
            signal += static_cast<double>(expected[s]) * expected[s];
            noise += (static_cast<double>(actual[s]) - expected[s]) * (static_cast<double>(actual[s]) - expected[s]);
        }
        const double level = std::sqrt(signal / static_cast<double>(expected.size()));
        const double snr = noise == 0.0 ? 999.0 : 10.0 * std::log10(signal / noise);
        std::cout << name << ": level " << level << ", snr " << snr << " dB" << std::endl;
        if (!(level > 0.01 && level < 0.7)) throw std::runtime_error(name + ": the generated codec is silent or saturated");
        if (exact ? actual != expected : !(snr >= min_snr)) throw std::runtime_error(name + ": too far from the graph");
        if (!exact && actual == expected) throw std::runtime_error(name + ": the tiles were not used");
    }
}

}  // namespace

int main() {
    try {
        const auto source = std::make_shared<GeneratedCodec>();
        const int threads = engine::test::cpu_threads(4);
        const auto graph = run(*make_codec(source, "0", "0", threads));
        const bool amx = engine::modules::conv1d_direct::amx_available();
        const bool fp16 = engine::modules::conv1d_direct::fp16_available() && !engine::core::amx::switched_off();
        // Measured: 41.0 to 41.6 dB on AMX-BF16 and 46.6 to 47.7 dB on AVX512-FP16. The limits allow twice that error.
        const auto tiles = run(*make_codec(source, "1", "0", threads));
        compare(graph, tiles, amx ? "AMX-BF16" : "no AMX-BF16", !amx, 35.0);
        compare(tiles, run(*make_codec(source, "1", "0", 1)), "one thread", true, 0.0);
        compare(graph, run(*make_codec(source, "1", "1", threads)), fp16 ? "AVX512-FP16" : "no AVX512-FP16", !fp16, 41.0);
        std::cout << "fish_dac_amx_test passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "fish_dac_amx_test failed: " << error.what() << "\n";
        return 1;
    }
}
