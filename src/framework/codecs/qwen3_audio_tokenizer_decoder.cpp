#include "engine/framework/codecs/qwen3_audio_tokenizer_runtime.h"

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/amx.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/constant_tensor_cache.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/io/json.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/attention/scaled_dot_product_attention.h"
#include "engine/framework/modules/attention/streaming_frame_attention_cache.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/feed_forward_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/lookup_modules.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/optimizations/conv1d_direct.h"
#include "engine/framework/modules/positional_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <ggml-backend.h>
#include <ggml-cpp.h>
#include <ggml.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace engine::codecs {
namespace json = engine::io::json;

Qwen3AudioTokenizerDecoderConfig parse_qwen3_audio_tokenizer_decoder_config(const io::json::Value & root) {
    const auto & decoder = root.require("decoder_config");
    Qwen3AudioTokenizerDecoderConfig config;
    config.codebook_size = json::require_i64(decoder, "codebook_size");
    config.codebook_dim = json::require_i64(decoder, "codebook_dim");
    config.latent_dim = json::require_i64(decoder, "latent_dim");
    config.hidden_size = json::require_i64(decoder, "hidden_size");
    config.intermediate_size = json::require_i64(decoder, "intermediate_size");
    config.decoder_dim = json::require_i64(decoder, "decoder_dim");
    config.num_heads = json::require_i64(decoder, "num_attention_heads");
    config.num_kv_heads = json::require_i64(decoder, "num_key_value_heads");
    config.num_layers = json::require_i64(decoder, "num_hidden_layers");
    config.num_quantizers = json::require_i64(decoder, "num_quantizers");
    config.num_semantic_quantizers = json::require_i64(decoder, "num_semantic_quantizers");
    config.sliding_window = json::require_i64(decoder, "sliding_window");
    config.head_dim = json::require_i64(decoder, "head_dim");
    config.rope_theta = json::optional_f32(decoder, "rope_theta", config.rope_theta);
    config.rms_norm_eps = json::optional_f32(decoder, "rms_norm_eps", config.rms_norm_eps);
    config.upsample_rates = json::require_i64_array(decoder, "upsample_rates");
    config.upsampling_ratios = json::require_i64_array(decoder, "upsampling_ratios");
    return config;
}

namespace {

using Clock = std::chrono::steady_clock;
namespace binding = modules::binding;

constexpr int64_t kSampleRate = Qwen3SpeechTokenizerDecoderRuntime::kSampleRate;
constexpr int64_t kDecodeSamplesPerCode = Qwen3SpeechTokenizerDecoderRuntime::kSamplesPerFrame;
constexpr int64_t kChunkCodes = 300;
constexpr int64_t kLeftContextCodes = Qwen3SpeechTokenizerDecoderRuntime::kLeftContextFrames;
#if defined(ENGINE_HIP_STRIX_HALO_OPTIMIZATIONS)
constexpr std::array<int64_t, 2> kStrixHaloCachedChunkFrames{300, 105};
#endif
constexpr float kCodebookEps = 1.0e-5F;
constexpr float kMaskNegInf = -1.0e9F;

// A decoder convolution through conv1d_direct. The weight in ggml's layout is not loaded; its shape stays in the
// ggml-path weights next to it. A ConvTranspose1d with K = J * s runs in polyphase form, a stride-1 convolution with J
// taps and s * OC outputs whose s phases are interleaved afterwards; its left context is then J - 1 input frames and not
// an output carry. A SnakeBeta in front is applied while the op gathers the input and the history, which is kept
// before the activation.
// Fork patch: the wide ones may run on AMX-BF16 tiles, which round their input to BF16.
struct DirectConv {
    core::TensorValue weight;  // F32, as pack_weight lays it out, or BF16 from pack_weight_amx
    core::TensorValue bias;
    std::vector<float> snake_alpha;  // empty: no activation
    std::vector<float> snake_gain;
    // Read by the ops when a graph runs; every graph holds the weights. The left context is zeros in an offline graph and
    // the stream history, a separate operand, in a stateful one.
    modules::conv1d_direct::Params offline;
    modules::conv1d_direct::Params stateful;
};

struct CausalConv {
    modules::Conv1dWeights data;
    int dilation = 1;
    bool depthwise = false;
    std::shared_ptr<const DirectConv> direct = nullptr;
};

struct CausalUpsample {
    modules::ConvTranspose1dWeights data;
    int stride;
    std::shared_ptr<const DirectConv> direct = nullptr;
};

struct LayerNormWeights {
    std::vector<float> weight;
    std::vector<float> bias;
    float eps = 1.0e-6F;
};

struct RmsNormWeights {
    std::vector<float> weight;
    float eps = 1.0e-5F;
};

struct CodebookWeights {
    std::vector<float> embedding;
};

struct TransformerLayerWeights {
    modules::AttentionWeights attention;
    modules::GatedFeedForwardWeights mlp;
    RmsNormWeights input_norm;
    RmsNormWeights post_norm;
    std::vector<float> attn_scale;
    std::vector<float> mlp_scale;
};

struct ConvNeXtWeights {
    CausalConv dwconv;
    LayerNormWeights norm;
    modules::LinearWeights pwconv1;
    modules::LinearWeights pwconv2;
    std::vector<float> gamma;
};

struct ResidualUnitWeights {
    std::vector<float> act1_alpha;
    std::vector<float> act1_beta;
    CausalConv conv1;
    std::vector<float> act2_alpha;
    std::vector<float> act2_beta;
    CausalConv conv2;
};

struct UpsampleStageWeights {
    CausalUpsample upconv;
    ConvNeXtWeights convnext;
};

struct DecoderBlockWeights {
    std::vector<float> input_alpha;
    std::vector<float> input_beta;
    CausalUpsample upconv;
    std::vector<ResidualUnitWeights> residual_units;
};

}  // namespace

struct Qwen3SpeechTokenizerDecoderWeights {
    std::shared_ptr<core::BackendWeightStore> store;
    Qwen3AudioTokenizerDecoderConfig config;
    std::vector<CodebookWeights> semantic_codebooks;
    std::vector<CodebookWeights> acoustic_codebooks;
    modules::LinearWeights semantic_output_proj;
    modules::LinearWeights acoustic_output_proj;
    CausalConv pre_conv;
    modules::LinearWeights transformer_input_proj;
    std::vector<TransformerLayerWeights> transformer_layers;
    RmsNormWeights transformer_norm;
    modules::LinearWeights transformer_output_proj;
    std::vector<UpsampleStageWeights> upsample_stages;
    CausalConv decoder_input_conv;
    std::vector<DecoderBlockWeights> decoder_blocks;
    std::vector<float> output_alpha;
    std::vector<float> output_beta;
    CausalConv output_conv;
};

// Persistent stream tensors are separate from graph scratch: grow chunks and
// short tails each use their exact frame count, and every graph uses the same
// session-owned history. Weight addresses identify layers within this session.
class Qwen3SpeechDecoderStreamState {
public:
    explicit Qwen3SpeechDecoderStreamState(size_t arena_bytes) {
        ctx_.reset(ggml_init({arena_bytes, nullptr, true}));
        if (!ctx_) throw std::runtime_error("failed to initialize Qwen3 decoder stream state");
    }

    core::TensorValue tensor(const void * layer, size_t slot, const core::TensorShape & shape) {
        auto & tensors = tensors_[layer];
        if (slot < tensors.size()) {
            if (tensors[slot].shape.dims != shape.dims || tensors[slot].shape.rank != shape.rank) {
                throw std::runtime_error("Qwen3 decoder stream cache shape changed");
            }
            return tensors[slot];
        }
        if (buffer_ || slot != tensors.size()) {
            throw std::runtime_error("Qwen3 decoder stream cache layout changed");
        }
        core::ModuleBuildContext ctx{ctx_.get(), "qwen3_tts.speech_decoder.stream_state"};
        auto value = core::make_tensor(ctx, GGML_TYPE_F32, shape);
        ggml_set_input(value.tensor);
        ggml_set_output(value.tensor);
        tensors.push_back(value);
        return value;
    }

    void allocate(ggml_backend_t backend) {
        if (buffer_) return;
        buffer_.reset(ggml_backend_alloc_ctx_tensors(ctx_.get(), backend));
        if (!buffer_) throw std::runtime_error("failed to allocate Qwen3 decoder stream state");
        reset();
    }

    void reset() {
        if (buffer_) ggml_backend_buffer_clear(buffer_.get(), 0);
        frames = 0;
    }

    // Element counts of the persistent tensors, in the order save() writes them.
    std::vector<int64_t> layout() const {
        std::vector<int64_t> counts;
        for (const auto & [layer, tensors] : tensors_) {
            for (const auto & value : tensors) counts.push_back(ggml_nelements(value.tensor));
        }
        return counts;
    }

    std::vector<float> save() const {
        std::vector<float> values;
        for (const auto & [layer, tensors] : tensors_) {
            for (const auto & value : tensors) {
                const size_t offset = values.size();
                const auto count = static_cast<size_t>(ggml_nelements(value.tensor));
                values.resize(offset + count);
                ggml_backend_tensor_get(value.tensor, values.data() + offset, 0, count * sizeof(float));
            }
        }
        return values;
    }

    void restore(const std::vector<float> & values, int64_t saved_frames) {
        size_t offset = 0;
        for (const auto & [layer, tensors] : tensors_) {
            for (const auto & value : tensors) {
                const auto count = static_cast<size_t>(ggml_nelements(value.tensor));
                ggml_backend_tensor_set(value.tensor, values.data() + offset, 0, count * sizeof(float));
                offset += count;
            }
        }
        frames = saved_frames;
    }

    int64_t frames = 0;

private:
    ggml_context_ptr ctx_;
    ggml_backend_buffer_ptr buffer_;
    std::map<const void *, std::vector<core::TensorValue>, std::less<const void *>> tensors_;
};

struct Qwen3SpeechDecoderReferenceState {
    std::weak_ptr<const Qwen3SpeechTokenizerDecoderWeights> weights;  // identifies the runtime, does not keep it
    Qwen3SpeechCodes reference;
    std::vector<int64_t> layout;
    std::vector<float> values;
};

namespace {

// Graph-local bindings into session-owned state. Each retained graph has an
// exact chunk length, so the framework's tail slices commit only real frames.
class DecoderStreamGraphState {
public:
    DecoderStreamGraphState(Qwen3SpeechDecoderStreamState & state, ggml_cgraph * graph) : state_(state), graph_(graph) {}

    core::TensorValue convolution_input(
        core::ModuleBuildContext & ctx, const void * layer,
        const core::TensorValue & input, int64_t history) {
        if (history == 0) return input;
        auto shape = input.shape;
        shape.dims[2] = history;
        auto cache = state_.tensor(layer, 0, shape);
        auto context = modules::ConcatModule({2}).build(ctx, cache, input);
        auto next = modules::SliceModule({2, context.shape.dims[2] - history, history}).build(ctx, context);
        keep(ctx, cache, next);
        return context;
    }

    // The history alone, for an op that reads it in front of the input.
    core::TensorValue convolution_history(
        core::ModuleBuildContext & ctx, const void * layer,
        const core::TensorValue & input, int64_t history) {
        auto shape = input.shape;
        const int64_t frames = shape.dims[2];
        shape.dims[2] = history;
        auto cache = state_.tensor(layer, 0, shape);
        if (frames >= history) {
            keep(ctx, cache, modules::SliceModule({2, frames - history, history}).build(ctx, input));
        } else {
            auto older = modules::SliceModule({2, frames, history - frames}).build(ctx, cache);
            keep(ctx, cache, modules::ConcatModule({2}).build(ctx, older, input));
        }
        return cache;
    }

    core::TensorValue transposed_convolution_output(
        core::ModuleBuildContext & ctx, const void * layer,
        const core::TensorValue & raw, int64_t emit, int64_t overlap) {
        if (overlap == 0) return raw;
        auto shape = raw.shape;
        shape.dims[2] = overlap;
        auto carry = state_.tensor(layer, 0, shape);
        core::TensorValue output, next;
        if (overlap <= emit) {
            auto head = modules::SliceModule({2, 0, overlap}).build(ctx, raw);
            output = modules::AddModule{}.build(ctx, head, carry);
            if (emit > overlap) {
                auto body = modules::SliceModule({2, overlap, emit - overlap}).build(ctx, raw);
                output = modules::ConcatModule({2}).build(ctx, output, body);
            }
            next = modules::SliceModule({2, emit, overlap}).build(ctx, raw);
        } else {
            // Kernels wider than one emitted chunk retain the unconsumed carry.
            auto padded = core::wrap_tensor(
                ggml_pad(ctx.ggml, carry.tensor, emit, 0, 0, 0), raw.shape, GGML_TYPE_F32);
            auto mixed = modules::AddModule{}.build(ctx, raw, padded);
            output = modules::SliceModule({2, 0, emit}).build(ctx, mixed);
            next = modules::SliceModule({2, emit, overlap}).build(ctx, mixed);
        }
        keep(ctx, carry, next);
        return output;
    }

    std::pair<core::TensorValue, core::TensorValue> attention_input(
        core::ModuleBuildContext & ctx, const void * layer,
        const core::TensorValue & key, const core::TensorValue & value, int64_t window) {
        auto shape = key.shape;
        shape.dims[2] = window;
        auto key_cache = state_.tensor(layer, 0, shape);
        auto value_cache = state_.tensor(layer, 1, shape);
        auto result = modules::StreamingFrameAttentionCacheModule({window}).build(
            ctx, key_cache, value_cache, key, value);
        keep(ctx, key_cache, result.next_key_cache);
        keep(ctx, value_cache, result.next_value_cache);
        return {result.key_context, result.value_context};
    }

    // Call after the waveform is in the graph: every old state is read before any of these writes.
    void commit(core::ModuleBuildContext & ctx) {
        for (const auto & update : updates_) {
            ggml_build_forward_expand(graph_, ggml_cpy(ctx.ggml, update.next, update.cache));
        }
    }

private:
    // Copy the new state out where it is produced. A view held until commit() would keep the full-length tensor it
    // was cut from, one per convolution, allocated to the end of the graph.
    void keep(core::ModuleBuildContext & ctx, const core::TensorValue & cache, const core::TensorValue & next) {
        auto * copy = ggml_cont(ctx.ggml, next.tensor);
        ggml_build_forward_expand(graph_, copy);
        updates_.push_back({cache.tensor, copy});
    }

    struct Update {
        ggml_tensor * cache;
        ggml_tensor * next;
    };
    Qwen3SpeechDecoderStreamState & state_;
    ggml_cgraph * graph_ = nullptr;
    std::vector<Update> updates_;
};

std::vector<float> normalized_codebook(
    const assets::TensorSource & source,
    const std::string & prefix,
    int64_t size,
    int64_t dim) {
    const auto cluster_usage = source.require_f32(prefix + "cluster_usage", {size});
    const auto embedding_sum = source.require_f32(prefix + "embedding_sum", {size, dim});
    std::vector<float> embedding(embedding_sum.size(), 0.0F);
    for (int64_t code = 0; code < size; ++code) {
        const float denom = std::max(cluster_usage[static_cast<size_t>(code)], kCodebookEps);
        for (int64_t col = 0; col < dim; ++col) {
            const size_t offset = static_cast<size_t>(code * dim + col);
            embedding[offset] = embedding_sum[offset] / denom;
        }
    }
    return embedding;
}


modules::LinearWeights load_conv1x1_as_linear(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const std::string & prefix,
    assets::TensorStorageType storage_type,
    int64_t input_dim,
    int64_t output_dim) {
    modules::LinearWeights weights;
    const auto data = source.require_tensor_as_shape(
        prefix + ".weight",
        storage_type,
        {output_dim, input_dim, 1},
        {output_dim, input_dim});
    weights.weight = store.make_tensor(data.shape, data.type, data.bytes.data(), data.bytes.size());
    return weights;
}

RmsNormWeights load_rms_norm(
    const assets::TensorSource & source,
    const std::string & prefix,
    int64_t hidden,
    float eps) {
    return {source.require_f32(prefix + ".weight", {hidden}), eps};
}

LayerNormWeights load_layer_norm(
    const assets::TensorSource & source,
    const std::string & prefix,
    int64_t hidden,
    float eps = 1.0e-6F) {
    return {
        source.require_f32(prefix + ".weight", {hidden}),
        source.require_f32(prefix + ".bias", {hidden}),
        eps,
    };
}

std::vector<float> snake_alpha_exp(const std::vector<float> & alpha) {
    std::vector<float> out(alpha.size());
    std::transform(alpha.begin(), alpha.end(), out.begin(), [](float value) { return std::exp(value); });
    return out;
}

std::vector<float> snake_inv_beta_exp(const std::vector<float> & beta) {
    std::vector<float> out(beta.size());
    std::transform(beta.begin(), beta.end(), out.begin(), [](float value) { return 1.0F / (std::exp(value) + 1.0e-9F); });
    return out;
}

// The activation in front of a convolution, as loaded; null = none.
struct SnakeBetaWeights {
    const std::vector<float> * alpha = nullptr;
    const std::vector<float> * beta = nullptr;
};

// Fork patch: shapes where the AMX tiles pay off, all output channels in full tiles and at least one tile row of input
// channels.
bool amx_worthwhile(int64_t in_channels, int64_t out_channels) {
    return in_channels >= 32 && modules::conv1d_direct::amx_supported(in_channels, out_channels);
}

// `weight` [OC][IC][K] and `bias` [OC] of a stride-1 convolution, packed for conv1d_direct: F32, or BF16 for the AMX tiles.
std::shared_ptr<const DirectConv> make_direct_conv(
    core::BackendWeightStore & store,
    modules::conv1d_direct::Isa isa,
    bool amx,
    const std::vector<float> & weight,
    std::vector<float> bias,
    int64_t in_channels,
    int64_t out_channels,
    int64_t kernel,
    int64_t dilation,
    const SnakeBetaWeights & snake) {
    auto conv = std::make_shared<DirectConv>();
    if (amx) {
        const auto packed = modules::conv1d_direct::pack_weight_amx(weight.data(), out_channels, in_channels, kernel);
        conv->weight = store.make_tensor(core::TensorShape::from_dims({static_cast<int64_t>(packed.size())}), GGML_TYPE_BF16,
                                         packed.data(), packed.size() * sizeof(uint16_t));
    } else {
        auto packed = modules::conv1d_direct::pack_weight(weight.data(), out_channels, in_channels, kernel);
        const auto packed_shape = core::TensorShape::from_dims({static_cast<int64_t>(packed.size())});
        conv->weight = store.make_f32(packed_shape, std::move(packed));
    }
    conv->bias = store.make_f32(core::TensorShape::from_dims({out_channels}), std::move(bias));
    auto & params = conv->stateful;
    params.in_channels = in_channels;
    params.out_channels = out_channels;
    params.kernel = kernel;
    params.dilation = dilation;
    params.isa = isa;
    params.amx = amx;
    if (snake.alpha != nullptr) {
        conv->snake_alpha = snake_alpha_exp(*snake.alpha);
        conv->snake_gain = snake_inv_beta_exp(*snake.beta);
        params.pre_snake_alpha = conv->snake_alpha.data();
        params.pre_snake_gain = conv->snake_gain.data();
    }
    conv->offline = params;
    conv->offline.pad_left = (kernel - 1) * dilation;
    return conv;
}

// The [amx] line goes to the engine log when one is set up, else to stderr, as those of the weight stores do.
void amx_note(const std::string & line) {
    if (debug::log_enabled()) {
        debug::log_message(debug::LogLevel::Info, line);
    } else {
        std::fprintf(stderr, "%s\n", line.c_str());
    }
}

std::shared_ptr<const Qwen3SpeechTokenizerDecoderWeights> load_weights(
    const assets::TensorSource & source,
    const Qwen3AudioTokenizerDecoderConfig & config,
    ggml_backend_t backend,
    core::BackendType backend_type,
    assets::TensorStorageType linear_weight_storage_type,
    assets::TensorStorageType conv_weight_storage_type,
    modules::conv1d_direct::Isa direct_isa,
    bool amx_tiles) {  // fork patch: the wide convolutions on AMX-BF16 tiles, the rest on direct_isa
    auto weights = std::make_shared<Qwen3SpeechTokenizerDecoderWeights>();
    weights->store = std::make_shared<core::BackendWeightStore>(
        backend,
        backend_type,
        "qwen3_tts.speech_tokenizer_decoder.weights",
        32ull * 1024ull * 1024ull);
    weights->config = config;
    const int64_t split_dim = config.codebook_dim / 2;
    const bool use_direct = direct_isa != modules::conv1d_direct::Isa::Off;
    int tile_convs = 0, tile_transposed = 0, f32_convs = 0, gathered_snakes = 0;
    const auto conv = [&](const std::string & name, int64_t in, int64_t out, int64_t kernel,
                          int dilation = 1, bool depthwise = false) {
        return CausalConv{binding::conv1d_from_source(*weights->store, source, name, conv_weight_storage_type,
                                                      out, depthwise ? 1 : in, kernel, true), dilation, depthwise};
    };
    // A dense convolution that may run through conv1d_direct, with the activation in front of it.
    const auto dense_conv = [&](const std::string & name, int64_t in, int64_t out, int64_t kernel, int dilation = 1,
                                const SnakeBetaWeights & snake = {}) {
        if (!use_direct) return conv(name, in, out, kernel, dilation);
        const bool amx = amx_tiles && amx_worthwhile(in, out);
        CausalConv result{{}, dilation};
        result.data.weight.shape = core::TensorShape::from_dims({out, in, kernel});
        result.direct = make_direct_conv(*weights->store, direct_isa, amx,
            source.require_f32(name + ".weight", {out, in, kernel}),
            source.require_f32(name + ".bias", {out}), in, out, kernel, dilation, snake);
        ++(amx ? tile_convs : f32_convs);
        gathered_snakes += snake.alpha != nullptr;
        return result;
    };
    const auto upsample = [&](const std::string & name, int64_t in, int64_t out, int64_t kernel, int64_t stride,
                              bool allow_amx, const SnakeBetaWeights & snake = {}) {
        CausalUpsample result{{}, static_cast<int>(stride)};
        if (!use_direct || kernel % stride != 0) {
            result.data = binding::conv_transpose1d_from_source(*weights->store, source, name, conv_weight_storage_type,
                                                                in, out, kernel, true);
            return result;
        }
        const bool amx = amx_tiles && allow_amx && amx_worthwhile(in, out * stride);
        const auto bias = source.require_f32(name + ".bias", {out});
        std::vector<float> phase_bias;
        phase_bias.reserve(static_cast<size_t>(out * stride));
        for (const float value : bias) phase_bias.insert(phase_bias.end(), static_cast<size_t>(stride), value);
        result.data.weight.shape = core::TensorShape::from_dims({in, out, kernel});
        result.direct = make_direct_conv(*weights->store, direct_isa, amx,
            modules::conv1d_direct::polyphase_weight(
                source.require_f32(name + ".weight", {in, out, kernel}).data(), in, out, kernel, stride),
            std::move(phase_bias), in, out * stride, kernel / stride, 1, snake);
        ++(amx ? tile_transposed : f32_convs);
        gathered_snakes += snake.alpha != nullptr;
        return result;
    };

    for (int64_t layer = 0; layer < config.num_semantic_quantizers; ++layer) {
        const std::string prefix = "decoder.quantizer.rvq_first.vq.layers." + std::to_string(layer) + "._codebook.";
        weights->semantic_codebooks.push_back({normalized_codebook(source, prefix, config.codebook_size, split_dim)});
    }
    for (int64_t layer = 0; layer < config.num_quantizers - config.num_semantic_quantizers; ++layer) {
        const std::string prefix = "decoder.quantizer.rvq_rest.vq.layers." + std::to_string(layer) + "._codebook.";
        weights->acoustic_codebooks.push_back({normalized_codebook(source, prefix, config.codebook_size, split_dim)});
    }
    weights->semantic_output_proj = load_conv1x1_as_linear(
        *weights->store,
        source,
        "decoder.quantizer.rvq_first.output_proj",
        linear_weight_storage_type,
        split_dim,
        config.hidden_size);
    weights->acoustic_output_proj = load_conv1x1_as_linear(
        *weights->store,
        source,
        "decoder.quantizer.rvq_rest.output_proj",
        linear_weight_storage_type,
        split_dim,
        config.hidden_size);
    // Not through conv1d_direct: it is under 0.1 % of the work, and Q8_0 layers of the transformer behind it would amplify
    // the different rounding. On AMX tiles it moved one line further from the Q8_0 graph (SNR 28 dB instead of 41; 42 dB
    // with F32 layers behind it). The Q8_0 graph differs from itself by about as much, 32 dB, between decoding 299 and
    // 300 frames of the same codes: this is distance from that graph, not a measure of how the audio sounds.
    weights->pre_conv = conv("decoder.pre_conv.conv", config.hidden_size, config.latent_dim, 3);
    weights->transformer_input_proj = binding::linear_from_source(*weights->store, source,
        "decoder.pre_transformer.input_proj", linear_weight_storage_type, config.hidden_size, config.latent_dim, true);
    for (int64_t layer = 0; layer < config.num_layers; ++layer) {
        const std::string prefix = "decoder.pre_transformer.layers." + std::to_string(layer);
        TransformerLayerWeights block;
        block.input_norm = load_rms_norm(source, prefix + ".input_layernorm", config.hidden_size, config.rms_norm_eps);
        block.post_norm = load_rms_norm(source, prefix + ".post_attention_layernorm", config.hidden_size, config.rms_norm_eps);
        const auto attn = prefix + ".self_attn.";
        block.attention = binding::attention_from_source(*weights->store, source,
            attn + "q_proj", attn + "k_proj", attn + "v_proj", attn + "o_proj", linear_weight_storage_type,
            config.hidden_size, config.num_heads * config.head_dim, config.num_kv_heads * config.head_dim, false, false);
        block.mlp = binding::gated_feed_forward_from_source(*weights->store, source, prefix + ".mlp",
            linear_weight_storage_type, config.hidden_size, config.intermediate_size, false);
        block.attn_scale = source.require_f32(prefix + ".self_attn_layer_scale.scale", {config.hidden_size});
        block.mlp_scale = source.require_f32(prefix + ".mlp_layer_scale.scale", {config.hidden_size});
        weights->transformer_layers.push_back(std::move(block));
    }
    weights->transformer_norm = load_rms_norm(source, "decoder.pre_transformer.norm", config.hidden_size, config.rms_norm_eps);
    weights->transformer_output_proj = binding::linear_from_source(*weights->store, source,
        "decoder.pre_transformer.output_proj", linear_weight_storage_type, config.latent_dim, config.hidden_size, true);

    for (size_t i = 0; i < config.upsampling_ratios.size(); ++i) {
        const std::string prefix = "decoder.upsample." + std::to_string(i);
        UpsampleStageWeights stage;
        const auto stride = config.upsampling_ratios[i];
        // Fork patch: never on the AMX tiles. The Q8_0 layers of the ConvNeXt block behind it amplify a BF16 rounding, as
        // those behind pre_conv do.
        stage.upconv = upsample(prefix + ".0.conv", config.latent_dim, config.latent_dim, stride, stride, false);
        stage.convnext.dwconv = conv(prefix + ".1.dwconv.conv", config.latent_dim, config.latent_dim, 7, 1, true);
        stage.convnext.norm = load_layer_norm(source, prefix + ".1.norm", config.latent_dim);
        stage.convnext.pwconv1 = binding::linear_from_source(*weights->store, source,
            prefix + ".1.pwconv1", linear_weight_storage_type, config.latent_dim * 4, config.latent_dim, true);
        stage.convnext.pwconv2 = binding::linear_from_source(*weights->store, source,
            prefix + ".1.pwconv2", linear_weight_storage_type, config.latent_dim, config.latent_dim * 4, true);
        stage.convnext.gamma = source.require_f32(prefix + ".1.gamma", {config.latent_dim});
        weights->upsample_stages.push_back(std::move(stage));
    }

    weights->decoder_input_conv = dense_conv("decoder.decoder.0.conv", config.latent_dim, config.decoder_dim, 7);
    int64_t channels = config.decoder_dim;
    for (size_t i = 0; i < config.upsample_rates.size(); ++i) {
        const std::string prefix = "decoder.decoder." + std::to_string(i + 1) + ".block";
        const int64_t out_channels = channels / 2;
        DecoderBlockWeights block;
        block.input_alpha = source.require_f32(prefix + ".0.alpha", {channels});
        block.input_beta = source.require_f32(prefix + ".0.beta", {channels});
        const auto stride = config.upsample_rates[i];
        block.upconv = upsample(prefix + ".1.conv", channels, out_channels, 2 * stride, stride, true,
                                {&block.input_alpha, &block.input_beta});
        for (int unit_index = 0; unit_index < 3; ++unit_index) {
            const std::string unit = prefix + "." + std::to_string(unit_index + 2);
            ResidualUnitWeights residual;
            residual.act1_alpha = source.require_f32(unit + ".act1.alpha", {out_channels});
            residual.act1_beta = source.require_f32(unit + ".act1.beta", {out_channels});
            residual.conv1 = dense_conv(unit + ".conv1.conv", out_channels, out_channels, 7, unit_index == 0 ? 1 : unit_index == 1 ? 3 : 9,
                                        {&residual.act1_alpha, &residual.act1_beta});
            residual.act2_alpha = source.require_f32(unit + ".act2.alpha", {out_channels});
            residual.act2_beta = source.require_f32(unit + ".act2.beta", {out_channels});
            residual.conv2 = dense_conv(unit + ".conv2.conv", out_channels, out_channels, 1, 1,
                                        {&residual.act2_alpha, &residual.act2_beta});
            block.residual_units.push_back(std::move(residual));
        }
        weights->decoder_blocks.push_back(std::move(block));
        channels = out_channels;
    }
    const auto final_index = config.upsample_rates.size() + 1;
    const auto activation = "decoder.decoder." + std::to_string(final_index);
    weights->output_alpha = source.require_f32(activation + ".alpha", {channels});
    weights->output_beta = source.require_f32(activation + ".beta", {channels});
    weights->output_conv = dense_conv("decoder.decoder." + std::to_string(final_index + 1) + ".conv", channels, 1, 7, 1,
                                      {&weights->output_alpha, &weights->output_beta});
    weights->store->upload();
    if (amx_tiles) {
        amx_note("[amx] qwen3_tts.speech_decoder: " + std::to_string(tile_convs) + " convolutions + " +
                 std::to_string(tile_transposed) + " transposed (polyphase) on AMX-BF16 tiles, " +
                 std::to_string(f32_convs) + " on the F32 kernel, " + std::to_string(gathered_snakes) +
                 " SnakeBeta in their input gather");
    }
    return weights;
}

// A convolution of the decoder through conv1d_direct: y [1, s * OC, frames] (+ residual).
core::TensorValue direct_conv(
    core::ModuleBuildContext & build_ctx,
    const core::TensorValue & input,
    const DirectConv & conv,
    const void * layer,
    DecoderStreamGraphState * stream,
    const core::TensorValue * residual = nullptr) {
    auto x = input;
    if (x.tensor->nb[0] != sizeof(float)) x = core::wrap_tensor(ggml_cont(build_ctx.ggml, x.tensor), x.shape, GGML_TYPE_F32);
    const auto & params = stream != nullptr ? conv.stateful : conv.offline;
    const int64_t context = conv.offline.pad_left;
    ggml_tensor * history = nullptr;
    if (stream != nullptr && context > 0) history = stream->convolution_history(build_ctx, layer, x, context).tensor;
    auto * output = modules::conv1d_direct::conv(
        build_ctx.ggml, x.tensor, history, conv.weight.tensor, conv.bias.tensor,
        residual != nullptr ? residual->tensor : nullptr, &params);
    return core::wrap_tensor(
        output, core::TensorShape::from_dims({1, params.out_channels, input.shape.dims[2]}), GGML_TYPE_F32);
}

core::TensorValue causal_conv1d(
    core::ModuleBuildContext & build_ctx,
    const core::TensorValue & input,
    const CausalConv & conv,
    DecoderStreamGraphState * stream = nullptr) {
    const auto & weights = conv.data;
    const auto & dims = weights.weight.shape.dims;
    const auto out_channels = dims[0];
    const auto left_pad = (dims[2] - 1) * conv.dilation;
    if (conv.direct != nullptr) return direct_conv(build_ctx, input, *conv.direct, &weights, stream);
    core::TensorValue padded_value;
    if (stream != nullptr) {
        padded_value = stream->convolution_input(build_ctx, &weights, input, left_pad);
    } else {
        auto * padded = ggml_pad_ext(
            build_ctx.ggml,
            input.tensor,
            static_cast<int>(left_pad),
            0,
            0,
            0,
            0,
            0,
            0,
            0);
        padded_value = core::wrap_tensor(
            padded,
            core::TensorShape::from_dims({input.shape.dims[0], input.shape.dims[1], input.shape.dims[2] + left_pad}),
            GGML_TYPE_F32);
    }
    auto * padded = padded_value.tensor;
    if (weights.weight.type != GGML_TYPE_F32 && weights.weight.type != GGML_TYPE_F16) {
        throw std::runtime_error(
            std::string("Qwen3 speech decoder depthwise conv does not support weight type: ") +
            ggml_type_name(weights.weight.type));
    }
    ggml_tensor * result = nullptr;
    if (conv.depthwise) {
        ggml_tensor * bias = nullptr;
        if (weights.bias) {
            bias = core::reshape_tensor(build_ctx, *weights.bias, core::TensorShape::from_dims({out_channels, 1})).tensor;
        }
        for (int64_t batch = 0; batch < padded_value.shape.dims[0]; ++batch) {
            auto * batch_input = ggml_view_2d(
                build_ctx.ggml,
                padded,
                padded->ne[0],
                padded->ne[1],
                padded->nb[1],
                static_cast<size_t>(batch) * padded->nb[2]);
            auto * batch_output = ggml_conv_1d_dw(
                build_ctx.ggml,
                weights.weight.tensor,
                core::has_backend_addressable_layout(batch_input) ? batch_input : ggml_cont(build_ctx.ggml, batch_input),
                1,
                0,
                conv.dilation);
            if (bias != nullptr) {
                batch_output = ggml_add(build_ctx.ggml, batch_output, bias);
            }
            batch_output = ggml_reshape_3d(build_ctx.ggml, batch_output, batch_output->ne[0], batch_output->ne[1], 1);
            result = result == nullptr ? batch_output : ggml_concat(build_ctx.ggml, result, batch_output, 2);
        }
        return core::wrap_tensor(
            result,
            core::TensorShape::from_dims({input.shape.dims[0], out_channels, result->ne[0]}),
            GGML_TYPE_F32);
    } else {
        return modules::Conv1dModule({dims[1], out_channels, dims[2], 1, 0, conv.dilation, weights.bias.has_value()})
            .build(build_ctx, padded_value, weights);
    }
}

core::TensorValue causal_conv_transpose1d(
    core::ModuleBuildContext & build_ctx,
    const core::TensorValue & input,
    const CausalUpsample & upsample,
    DecoderStreamGraphState * stream = nullptr) {
    const auto & weights = upsample.data;
    const auto & dims = weights.weight.shape.dims;
    const auto out_channels = dims[1];
    const int64_t right_trim = dims[2] - upsample.stride;
    if (upsample.direct != nullptr) {
        const auto phases = direct_conv(build_ctx, input, *upsample.direct, &weights, stream);
        const int64_t frames = input.shape.dims[2];
        auto * output = ggml_reshape_3d(build_ctx.ggml, phases.tensor, frames, upsample.stride, out_channels);
        output = ggml_cont(build_ctx.ggml, ggml_permute(build_ctx.ggml, output, 1, 0, 2, 3));
        return core::wrap_tensor(
            ggml_reshape_2d(build_ctx.ggml, output, frames * upsample.stride, out_channels),
            core::TensorShape::from_dims({1, out_channels, frames * upsample.stride}), GGML_TYPE_F32);
    }
    if (stream != nullptr) {
        if (right_trim < 0) throw std::runtime_error("Qwen3 stateful transposed convolution requires kernel >= stride");
        auto raw = modules::ConvTranspose1dModule({
            dims[0], out_channels, dims[2],
            upsample.stride, 0, 1, false,
        }).build(build_ctx, input, {weights.weight, std::nullopt});
        auto output = stream->transposed_convolution_output(
            build_ctx, &weights, raw, input.shape.dims[2] * upsample.stride, right_trim);
        if (weights.bias.has_value()) {
            auto bias = core::reshape_tensor(build_ctx, *weights.bias,
                core::TensorShape::from_dims({1, out_channels, 1}));
            output = modules::AddModule(false, true).build(build_ctx, output, bias);
        }
        return output;
    }
    auto output_bct = modules::ConvTranspose1dModule({
        dims[0],
        out_channels,
        dims[2],
        upsample.stride,
        0,
        1,
        weights.bias.has_value(),
    }).build(build_ctx, input, weights);
    if (right_trim <= 0) {
        return output_bct;
    }
    const int64_t trimmed_frames = output_bct.tensor->ne[0] - right_trim;
    return core::wrap_tensor(
        ggml_cont(
            build_ctx.ggml,
            ggml_view_3d(
                build_ctx.ggml,
                output_bct.tensor,
                trimmed_frames,
                out_channels,
                input.shape.dims[0],
                output_bct.tensor->nb[1],
                output_bct.tensor->nb[2],
                0)),
        core::TensorShape::from_dims({input.shape.dims[0], out_channels, trimmed_frames}),
        GGML_TYPE_F32);
}

core::TensorValue snake_beta(
    core::ModuleBuildContext & build_ctx,
    const core::TensorValue & input,
    core::ConstantTensorCache & constants,
    const std::vector<float> & alpha,
    const std::vector<float> & beta) {
    auto alpha_exp = constants.make_f32(
        core::TensorShape::from_dims({1, static_cast<int64_t>(alpha.size()), 1}),
        snake_alpha_exp(alpha));
    auto inv_beta_exp = constants.make_f32(
        core::TensorShape::from_dims({1, static_cast<int64_t>(beta.size()), 1}),
        snake_inv_beta_exp(beta));
    auto * periodic = ggml_sqr(
        build_ctx.ggml,
        ggml_sin(build_ctx.ggml, ggml_mul(build_ctx.ggml, input.tensor, alpha_exp.tensor)));
    return core::wrap_tensor(
        ggml_add(build_ctx.ggml, input.tensor, ggml_mul(build_ctx.ggml, periodic, inv_beta_exp.tensor)),
        input.shape,
        GGML_TYPE_F32);
}

core::TensorValue codebook_decode(
    core::ModuleBuildContext & build_ctx,
    ggml_tensor * codes_t_b,
    const CodebookWeights & codebook,
    int64_t dim,
    int64_t size,
    core::ConstantTensorCache & constants) {
    auto indices = core::wrap_tensor(
        codes_t_b,
        core::TensorShape::from_dims({codes_t_b->ne[1], codes_t_b->ne[0]}),
        GGML_TYPE_I32);
    indices = core::ensure_backend_addressable_layout(build_ctx, indices);
    const auto table = constants.make_f32(core::TensorShape::from_dims({size, dim}), codebook.embedding);
    return modules::CodebookLookupModule({size, dim}).build(build_ctx, indices, table);
}

core::TensorValue quantizer_decode(
    ggml_context * ctx,
    core::ModuleBuildContext & build_ctx,
    ggml_tensor * codes_t_q_b,
    const Qwen3SpeechTokenizerDecoderWeights & weights,
    core::ConstantTensorCache & constants) {
    const auto & config = weights.config;
    const int64_t split_dim = config.codebook_dim / 2;
    core::TensorValue semantic_sum;
    for (int64_t group = 0; group < config.num_semantic_quantizers; ++group) {
        auto * code_slice = ggml_view_2d(
            ctx,
            codes_t_q_b,
            codes_t_q_b->ne[0],
            codes_t_q_b->ne[2],
            codes_t_q_b->nb[2],
            static_cast<size_t>(group) * codes_t_q_b->nb[1]);
        auto decoded = codebook_decode(
            build_ctx,
            code_slice,
            weights.semantic_codebooks[static_cast<size_t>(group)],
            split_dim,
            config.codebook_size,
            constants);
        semantic_sum = semantic_sum.valid() ? modules::AddModule{}.build(build_ctx, semantic_sum, decoded) : decoded;
    }
    semantic_sum = modules::LinearModule(binding::linear_config(split_dim, config.hidden_size, false))
        .build(build_ctx, semantic_sum, weights.semantic_output_proj);

    core::TensorValue acoustic_sum;
    for (int64_t group = 0; group < config.num_quantizers - config.num_semantic_quantizers; ++group) {
        const int64_t source_group = config.num_semantic_quantizers + group;
        auto * code_slice = ggml_view_2d(
            ctx,
            codes_t_q_b,
            codes_t_q_b->ne[0],
            codes_t_q_b->ne[2],
            codes_t_q_b->nb[2],
            static_cast<size_t>(source_group) * codes_t_q_b->nb[1]);
        auto decoded = codebook_decode(
            build_ctx,
            code_slice,
            weights.acoustic_codebooks[static_cast<size_t>(group)],
            split_dim,
            config.codebook_size,
            constants);
        acoustic_sum = acoustic_sum.valid() ? modules::AddModule{}.build(build_ctx, acoustic_sum, decoded) : decoded;
    }
    acoustic_sum = modules::LinearModule(binding::linear_config(split_dim, config.hidden_size, false))
        .build(build_ctx, acoustic_sum, weights.acoustic_output_proj);
    return modules::AddModule{}.build(build_ctx, semantic_sum, acoustic_sum);
}

core::TensorValue attention(
    ggml_context * ctx,
    core::ModuleBuildContext & build_ctx,
    const core::TensorValue & input,
    ggml_tensor * positions,
    const core::TensorValue & attention_mask,
    const modules::AttentionWeights & weights,
    const Qwen3AudioTokenizerDecoderConfig & config,
    bool flash_attention,
    DecoderStreamGraphState * stream = nullptr) {
    const int64_t kv_repeat = config.num_heads / config.num_kv_heads;
    const auto q_width = config.num_heads * config.head_dim;
    const auto kv_width = config.num_kv_heads * config.head_dim;
    const modules::LinearModule query(binding::linear_config(config.hidden_size, q_width, false));
    const modules::LinearModule kv(binding::linear_config(config.hidden_size, kv_width, false));
    auto q_value = query.build(build_ctx, input, {weights.q_weight, weights.q_bias});
    auto k_value = kv.build(build_ctx, input, {weights.k_weight, weights.k_bias});
    auto v_value = kv.build(build_ctx, input, {weights.v_weight, weights.v_bias});
    auto * q = q_value.tensor;
    auto * k = k_value.tensor;
    auto * v = v_value.tensor;
    const int64_t seq = q->ne[1];
    const int64_t batch = q->ne[2];
    q = ggml_reshape_4d(ctx, q, config.head_dim, config.num_heads, seq, batch);
    k = ggml_reshape_4d(ctx, k, config.head_dim, config.num_kv_heads, seq, batch);
    v = ggml_reshape_4d(ctx, v, config.head_dim, config.num_kv_heads, seq, batch);
    auto position_value = core::wrap_tensor(positions, core::TensorShape::from_dims({seq}), GGML_TYPE_I32);
    q = modules::RoPEModule({
        config.head_dim,
        GGML_ROPE_TYPE_NEOX,
        config.rope_theta,
    }).build(
        build_ctx,
        core::wrap_tensor(q, core::TensorShape::from_dims({batch, seq, config.num_heads, config.head_dim}), GGML_TYPE_F32),
        position_value)
            .tensor;
    k = modules::RoPEModule({
        config.head_dim,
        GGML_ROPE_TYPE_NEOX,
        config.rope_theta,
    }).build(
        build_ctx,
        core::wrap_tensor(k, core::TensorShape::from_dims({batch, seq, config.num_kv_heads, config.head_dim}), GGML_TYPE_F32),
        position_value)
            .tensor;
    auto q_heads = modules::TransposeModule({{0, 2, 1, 3}, 4}).build(
        build_ctx,
        core::wrap_tensor(q, core::TensorShape::from_dims({batch, seq, config.num_heads, config.head_dim}), GGML_TYPE_F32));
    auto k_heads = modules::TransposeModule({{0, 2, 1, 3}, 4}).build(
        build_ctx,
        core::wrap_tensor(k, core::TensorShape::from_dims({batch, seq, config.num_kv_heads, config.head_dim}), GGML_TYPE_F32));
    auto v_heads = modules::TransposeModule({{0, 2, 1, 3}, 4}).build(
        build_ctx,
        core::wrap_tensor(v, core::TensorShape::from_dims({batch, seq, config.num_kv_heads, config.head_dim}), GGML_TYPE_F32));
    if (stream != nullptr) {
        auto context = stream->attention_input(build_ctx, &weights, k_heads, v_heads, config.sliding_window);
        k_heads = context.first;
        v_heads = context.second;
    }
    if (kv_repeat > 1) {
        std::vector<core::TensorValue> repeated_k;
        std::vector<core::TensorValue> repeated_v;
        repeated_k.reserve(static_cast<size_t>(config.num_heads));
        repeated_v.reserve(static_cast<size_t>(config.num_heads));
        for (int64_t head = 0; head < config.num_kv_heads; ++head) {
            auto one_k = modules::SliceModule({1, head, 1}).build(build_ctx, k_heads);
            auto one_v = modules::SliceModule({1, head, 1}).build(build_ctx, v_heads);
            for (int64_t repeat = 0; repeat < kv_repeat; ++repeat) {
                repeated_k.push_back(one_k);
                repeated_v.push_back(one_v);
            }
        }
        k_heads = repeated_k.front();
        v_heads = repeated_v.front();
        for (size_t index = 1; index < repeated_k.size(); ++index) {
            k_heads = modules::ConcatModule({1}).build(build_ctx, k_heads, repeated_k[index]);
            v_heads = modules::ConcatModule({1}).build(build_ctx, v_heads, repeated_v[index]);
        }
    }
    auto context = modules::ScaledDotProductAttentionModule({
        config.head_dim,
        flash_attention
            ? modules::ScaledDotProductAttentionLowering::Flash
            : modules::ScaledDotProductAttentionLowering::Explicit,
        GGML_PREC_F32,
        modules::AttentionCausality::NonCausal,
    }).build(
        build_ctx,
        q_heads,
        k_heads,
        v_heads,
        attention_mask);
    context = core::ensure_backend_addressable_layout(build_ctx, context);
    return modules::LinearModule(binding::linear_config(q_width, config.hidden_size, false))
        .build(build_ctx, core::reshape_tensor(build_ctx, context, core::TensorShape::from_dims({batch, seq, q_width})),
               {weights.out_weight, weights.out_bias});
}

core::TensorValue layer_scale(
    core::ModuleBuildContext & build_ctx,
    const core::TensorValue & input,
    const std::vector<float> & scale,
    core::ConstantTensorCache & constants) {
    return core::wrap_tensor(
        ggml_mul(
            build_ctx.ggml,
            input.tensor,
            constants.make_f32(core::TensorShape::from_dims({1, 1, static_cast<int64_t>(scale.size())}), scale).tensor),
        input.shape,
        GGML_TYPE_F32);
}

core::TensorValue convnext(
    core::ModuleBuildContext & build_ctx,
    const core::TensorValue & input_bct,
    const ConvNeXtWeights & weights,
    core::ConstantTensorCache & constants,
    DecoderStreamGraphState * stream = nullptr) {
    auto hidden = causal_conv1d(build_ctx, input_bct, weights.dwconv, stream);
    hidden = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(build_ctx, hidden);
    hidden = modules::LayerNormModule({static_cast<int64_t>(weights.norm.weight.size()), weights.norm.eps, true, true})
                 .build(build_ctx, hidden, binding::norm(constants, weights.norm.weight, weights.norm.bias));
    hidden = modules::LinearModule(binding::linear_config(
        weights.pwconv1.weight.shape.dims[1], weights.pwconv1.weight.shape.dims[0], true)).build(build_ctx, hidden, weights.pwconv1);
    hidden = modules::GeluModule({modules::GeluApproximation::ExactErf}).build(build_ctx, hidden);
    hidden = modules::LinearModule(binding::linear_config(
        weights.pwconv2.weight.shape.dims[1], weights.pwconv2.weight.shape.dims[0], true)).build(build_ctx, hidden, weights.pwconv2);
    hidden = core::wrap_tensor(
        ggml_mul(
            build_ctx.ggml,
            hidden.tensor,
            constants.make_f32(core::TensorShape::from_dims({1, 1, static_cast<int64_t>(weights.gamma.size())}), weights.gamma).tensor),
        hidden.shape,
        GGML_TYPE_F32);
    hidden = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(build_ctx, hidden);
    return modules::AddModule{}.build(build_ctx, input_bct, hidden);
}

core::TensorValue residual_unit(
    core::ModuleBuildContext & build_ctx,
    const core::TensorValue & input,
    const ResidualUnitWeights & weights,
    core::ConstantTensorCache & constants,
    DecoderStreamGraphState * stream = nullptr) {
    // A convolution on conv1d_direct applies the activation in front of it, and the second one adds the input too.
    auto hidden = input;
    if (weights.conv1.direct == nullptr) {
        hidden = snake_beta(
            build_ctx,
            hidden,
            constants,
            weights.act1_alpha,
            weights.act1_beta);
    }
    hidden = causal_conv1d(build_ctx, hidden, weights.conv1, stream);
    if (weights.conv2.direct != nullptr) {
        return direct_conv(build_ctx, hidden, *weights.conv2.direct, &weights.conv2.data, stream, &input);
    }
    hidden = snake_beta(
        build_ctx,
        hidden,
        constants,
        weights.act2_alpha,
        weights.act2_beta);
    hidden = causal_conv1d(build_ctx, hidden, weights.conv2, stream);
    return modules::AddModule{}.build(build_ctx, input, hidden);
}

std::vector<float> make_mask(int64_t frames, int64_t window) {
    std::vector<float> mask(static_cast<size_t>(frames * frames), kMaskNegInf);
    for (int64_t q = 0; q < frames; ++q) {
        const int64_t min_k = std::max<int64_t>(0, q - window + 1);
        for (int64_t k = min_k; k <= q; ++k) {
            mask[static_cast<size_t>(k + frames * q)] = 0.0F;
        }
    }
    return mask;
}

int graph_node_capacity(const Qwen3AudioTokenizerDecoderConfig & config) {
    return static_cast<int>(4096 + config.num_layers * config.num_heads * 16 + config.upsample_rates.size() * 512);
}

}  // namespace

class Qwen3SpeechTokenizerDecoderGraph {
public:
    Qwen3SpeechTokenizerDecoderGraph(
        std::shared_ptr<const Qwen3SpeechTokenizerDecoderWeights> weights,
        int64_t code_frames,
        core::ExecutionContext & execution_context,
        core::ConstantTensorCache & constants,
        size_t graph_arena_bytes,
        bool flash_attention,
        Qwen3SpeechDecoderStreamState * stream_state = nullptr)
        : weights_(std::move(weights)),
          stream_state_(stream_state),
          code_frames_(code_frames),
          plan_(execution_context, {"qwen3_tts.speech_decoder", graph_arena_bytes, static_cast<size_t>(graph_node_capacity(weights_->config))}),
          compute_threads_(std::max(1, execution_context.config().threads)),
          flash_attention_(flash_attention) {
        if (weights_ == nullptr) {
            throw std::runtime_error("Qwen3 speech decoder graph requires weights");
        }
        if (code_frames_ <= 0) {
            throw std::runtime_error("Qwen3 speech decoder graph requires positive frame count");
        }
        const auto & config = weights_->config;
        waveform_frames_ = code_frames_;
        for (const auto factor : config.upsampling_ratios) {
            waveform_frames_ *= factor;
        }
        for (const auto factor : config.upsample_rates) {
            waveform_frames_ *= factor;
        }

        auto & build_ctx = plan_.build_context();
        if (stream_state_ != nullptr) {
            stream_ = std::make_unique<DecoderStreamGraphState>(*stream_state_, plan_.graph());
        }
        const int64_t context_frames = code_frames_ + (stream_state_ != nullptr ? config.sliding_window : 0);
        codes_ = ggml_new_tensor_3d(build_ctx.ggml, GGML_TYPE_I32, code_frames_, config.num_quantizers, 1);
        ggml_set_input(codes_);
        positions_ = ggml_new_tensor_1d(build_ctx.ggml, GGML_TYPE_I32, code_frames_);
        ggml_set_input(positions_);
        if (flash_attention_) {
            mask_ = ggml_new_tensor_4d(build_ctx.ggml, GGML_TYPE_F16, context_frames, code_frames_, 1, 1);
        } else {
            mask_ = ggml_new_tensor_2d(build_ctx.ggml, GGML_TYPE_F32, context_frames, code_frames_);
        }
        ggml_set_input(mask_);

        constants.begin_graph();
        auto hidden = quantizer_decode(build_ctx.ggml, build_ctx, codes_, *weights_, constants);
        hidden = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(build_ctx, hidden);
        hidden = causal_conv1d(build_ctx, hidden, weights_->pre_conv, stream_.get());
        hidden = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(build_ctx, hidden);
        hidden = modules::LinearModule(binding::linear_config(config.latent_dim, config.hidden_size, true))
            .build(build_ctx, hidden, weights_->transformer_input_proj);
        for (const auto & layer : weights_->transformer_layers) {
            auto attn_in = modules::RMSNormModule({static_cast<int64_t>(layer.input_norm.weight.size()), layer.input_norm.eps, true, false})
                               .build(build_ctx, hidden, binding::norm(constants, layer.input_norm.weight));
            auto attention_mask = flash_attention_
                ? core::wrap_tensor(mask_, core::TensorShape::from_dims({1, 1, code_frames_, context_frames}), GGML_TYPE_F16)
                : core::wrap_tensor(mask_, core::TensorShape::from_dims({code_frames_, context_frames}), GGML_TYPE_F32);
            auto attn_out = attention(build_ctx.ggml, build_ctx, attn_in, positions_, attention_mask, layer.attention, config, flash_attention_, stream_.get());
            hidden = modules::AddModule{}.build(build_ctx, hidden, layer_scale(build_ctx, attn_out, layer.attn_scale, constants));
            auto mlp_in = modules::RMSNormModule({static_cast<int64_t>(layer.post_norm.weight.size()), layer.post_norm.eps, true, false})
                              .build(build_ctx, hidden, binding::norm(constants, layer.post_norm.weight));
            auto mlp_out = modules::GatedFeedForwardModule({config.hidden_size, config.intermediate_size,
                false, modules::GatedFeedForwardActivation::Silu}).build(build_ctx, mlp_in, layer.mlp);
            hidden = modules::AddModule{}.build(build_ctx, hidden, layer_scale(build_ctx, mlp_out, layer.mlp_scale, constants));
        }
        hidden = modules::RMSNormModule({static_cast<int64_t>(weights_->transformer_norm.weight.size()), weights_->transformer_norm.eps, true, false})
                     .build(build_ctx, hidden, binding::norm(constants, weights_->transformer_norm.weight));
        hidden = modules::LinearModule(binding::linear_config(config.hidden_size, config.latent_dim, true))
            .build(build_ctx, hidden, weights_->transformer_output_proj);
        hidden = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(build_ctx, hidden);
        for (const auto & stage : weights_->upsample_stages) {
            hidden = causal_conv_transpose1d(build_ctx, hidden, stage.upconv, stream_.get());
            hidden = convnext(build_ctx, hidden, stage.convnext, constants, stream_.get());
        }
        hidden = causal_conv1d(build_ctx, hidden, weights_->decoder_input_conv, stream_.get());
        for (const auto & block : weights_->decoder_blocks) {
            if (block.upconv.direct == nullptr) {  // else the convolution applies it
                hidden = snake_beta(
                    build_ctx,
                    hidden,
                    constants,
                    block.input_alpha,
                    block.input_beta);
            }
            hidden = causal_conv_transpose1d(build_ctx, hidden, block.upconv, stream_.get());
            for (const auto & unit : block.residual_units) {
                hidden = residual_unit(build_ctx, hidden, unit, constants, stream_.get());
            }
        }
        if (weights_->output_conv.direct == nullptr) {
            hidden = snake_beta(
                build_ctx,
                hidden,
                constants,
                weights_->output_alpha,
                weights_->output_beta);
        }
        output_ = ggml_clamp(build_ctx.ggml, causal_conv1d(build_ctx, hidden, weights_->output_conv, stream_.get()).tensor, -1.0F, 1.0F);
        ggml_set_output(output_);
        ggml_build_forward_expand(plan_.graph(), output_);
        if (stream_ != nullptr) {
            stream_->commit(build_ctx);
            stream_state_->allocate(execution_context.backend());
        }
        constants.finish_graph();
        constants.ensure_uploaded();

        plan_.allocate();
        positions_data_.resize(static_cast<size_t>(code_frames_));
        for (int64_t i = 0; i < code_frames_; ++i) {
            positions_data_[static_cast<size_t>(i)] = static_cast<int32_t>(i);
        }
        const auto mask = stream_state_ != nullptr
            ? std::vector<float>(static_cast<size_t>(context_frames * code_frames_), kMaskNegInf)
            : make_mask(code_frames_, config.sliding_window);
        if (flash_attention_) {
            mask_f16_data_.resize(mask.size());
            for (size_t index = 0; index < mask.size(); ++index) {
                mask_f16_data_[index] = ggml_fp32_to_fp16(mask[index]);
            }
        } else {
            mask_f32_data_ = mask;
        }
        upload_static_inputs();
    }

    bool matches(
        const Qwen3SpeechTokenizerDecoderWeights & weights,
        int64_t code_frames,
        ggml_backend_t backend,
        int threads) const {
        const bool frame_match = code_frames_ == code_frames;
        return weights_.get() == &weights && frame_match && plan_.execution().backend() == backend &&
            compute_threads_ == std::max(1, threads);
    }

    std::vector<float> run(const int32_t * codes, size_t code_count) {
        const int64_t input_frames = static_cast<int64_t>(code_count / weights_->config.num_quantizers);
        const size_t expected = static_cast<size_t>(code_frames_ * weights_->config.num_quantizers);
        if (code_count % static_cast<size_t>(weights_->config.num_quantizers) != 0 || input_frames <= 0 || input_frames > code_frames_) {
            throw std::runtime_error("Qwen3 speech decoder code count exceeds graph capacity");
        }
        if (stream_state_ != nullptr && input_frames != code_frames_) {
            throw std::runtime_error("Qwen3 stateful decoder requires an exact-length graph");
        }
        const auto upload_start = Clock::now();
        // Cached GGML graphs may reuse backend allocations whose input contents are
        // not guaranteed to survive a prior execution. Restore every declared input,
        // not only the request-varying codes, before replaying a retained graph.
        if (stream_ != nullptr) {
            const int64_t start = stream_state_->frames;
            const int64_t window = weights_->config.sliding_window;
            const int64_t keys = window + code_frames_;
            for (int64_t q = 0; q < code_frames_; ++q) {
                positions_data_[static_cast<size_t>(q)] = static_cast<int32_t>(start + q);
                for (int64_t k = 0; k < keys; ++k) {
                    const int64_t position = start - window + k;
                    const float value = position >= 0 && position <= start + q && position > start + q - window
                        ? 0.0F : kMaskNegInf;
                    const size_t index = static_cast<size_t>(k + keys * q);
                    if (flash_attention_) mask_f16_data_[index] = ggml_fp32_to_fp16(value);
                    else mask_f32_data_[index] = value;
                }
            }
        }
        upload_static_inputs();
        std::vector<int32_t> tensor_codes(expected, 0);
        for (int64_t frame = 0; frame < input_frames; ++frame) {
            for (int64_t group = 0; group < weights_->config.num_quantizers; ++group) {
                tensor_codes[static_cast<size_t>(frame + code_frames_ * group)] =
                    codes[static_cast<size_t>(frame * weights_->config.num_quantizers + group)];
            }
        }
        ggml_backend_tensor_set(codes_, tensor_codes.data(), 0, tensor_codes.size() * sizeof(int32_t));
        last_input_upload_ms_ = engine::debug::elapsed_ms(upload_start, Clock::now());
        const auto compute_start = Clock::now();
        plan_.compute();
        last_graph_compute_ms_ = engine::debug::elapsed_ms(compute_start, Clock::now());
        const auto read_start = Clock::now();
        std::vector<float> audio(static_cast<size_t>(waveform_frames_), 0.0F);
        ggml_backend_tensor_get(output_, audio.data(), 0, audio.size() * sizeof(float));
        last_output_read_ms_ = engine::debug::elapsed_ms(read_start, Clock::now());
        if (stream_state_ != nullptr) stream_state_->frames += input_frames;
        return audio;
    }

    double last_input_upload_ms() const noexcept {
        return last_input_upload_ms_;
    }

    double last_graph_compute_ms() const noexcept {
        return last_graph_compute_ms_;
    }

    double last_output_read_ms() const noexcept {
        return last_output_read_ms_;
    }

private:
    void upload_static_inputs() {
        ggml_backend_tensor_set(
            positions_,
            positions_data_.data(),
            0,
            positions_data_.size() * sizeof(int32_t));
        if (flash_attention_) {
            ggml_backend_tensor_set(
                mask_,
                mask_f16_data_.data(),
                0,
                mask_f16_data_.size() * sizeof(ggml_fp16_t));
        } else {
            ggml_backend_tensor_set(
                mask_,
                mask_f32_data_.data(),
                0,
                mask_f32_data_.size() * sizeof(float));
        }
    }

    std::shared_ptr<const Qwen3SpeechTokenizerDecoderWeights> weights_;
    Qwen3SpeechDecoderStreamState * stream_state_ = nullptr;
    std::unique_ptr<DecoderStreamGraphState> stream_;
    int64_t code_frames_ = 0;
    int64_t waveform_frames_ = 0;
    core::PreparedGraph plan_;
    int compute_threads_ = 1;
    ggml_tensor * codes_ = nullptr;
    ggml_tensor * positions_ = nullptr;
    ggml_tensor * mask_ = nullptr;
    ggml_tensor * output_ = nullptr;
    std::vector<int32_t> positions_data_;
    std::vector<float> mask_f32_data_;
    std::vector<ggml_fp16_t> mask_f16_data_;
    bool flash_attention_ = false;
    double last_input_upload_ms_ = 0.0;
    double last_graph_compute_ms_ = 0.0;
    double last_output_read_ms_ = 0.0;
};

Qwen3SpeechTokenizerDecoderRuntime::Qwen3SpeechTokenizerDecoderRuntime(
    std::shared_ptr<const assets::TensorSource> source,
    const Qwen3AudioTokenizerDecoderConfig & config,
    core::ExecutionContext & execution_context,
    size_t graph_arena_bytes,
    size_t constant_context_bytes,
    assets::TensorStorageType linear_weight_storage_type,
    assets::TensorStorageType conv_weight_storage_type,
    bool flash_attention,
    bool stateful_stream,
    modules::conv1d_direct::Policy conv1d_direct,
    bool amx_convolutions)
    : execution_context_(&execution_context),
      graph_arena_bytes_(graph_arena_bytes),
      flash_attention_(flash_attention),
      stateful_stream_(stateful_stream) {
    if (source == nullptr) {
        throw std::runtime_error("Qwen3 speech tokenizer decoder requires a tensor source");
    }
    auto direct_isa = modules::conv1d_direct::Isa::Off;
    try {
        direct_isa = modules::conv1d_direct::select(conv1d_direct, execution_context_->backend_type());
    } catch (const std::invalid_argument & error) {
        throw std::runtime_error(std::string("Qwen3 speech decoder: ") + error.what());
    }
    const bool amx_tiles = amx_convolutions && execution_context_->backend_type() == core::BackendType::Cpu &&
        core::amx::env_switch("AUDIOCPP_QWEN3_CODEC_AMX") != core::amx::Switch::Off &&
        modules::conv1d_direct::amx_available();
    amx_convolutions_ = amx_tiles;
    if (amx_tiles) direct_isa = modules::conv1d_direct::Isa::Avx512;  // for the convolutions that do not fit the tiles
    debug::trace_log_scalar("qwen3_tts.speech_decoder.conv1d_direct",
        std::string_view(modules::conv1d_direct::isa_name(direct_isa)));
    weights_ = load_weights(
        *source,
        config,
        execution_context_->backend(),
        execution_context_->backend_type(),
        linear_weight_storage_type,
        conv_weight_storage_type,
        direct_isa,
        amx_tiles);
    constants_ = std::make_unique<core::ConstantTensorCache>(
        execution_context_->backend(),
        std::max(1, execution_context_->config().threads),
        "qwen3_tts.speech_tokenizer_decoder.constants",
        constant_context_bytes);
}

Qwen3SpeechTokenizerDecoderRuntime::~Qwen3SpeechTokenizerDecoderRuntime() = default;

struct Qwen3SpeechTokenizerDecoderRuntime::DecodeStats {
    double graph_build_ms = 0.0;
    double input_upload_ms = 0.0;
    double graph_compute_ms = 0.0;
    double output_read_ms = 0.0;
    int64_t graph_rebuilds = 0;

    void add(const Qwen3SpeechTokenizerDecoderGraph & graph) {
        input_upload_ms += graph.last_input_upload_ms();
        graph_compute_ms += graph.last_graph_compute_ms();
        output_read_ms += graph.last_output_read_ms();
    }

    void log(Clock::time_point started) const {
        debug::timing_log_scalar("qwen3_tts.speech_decoder.graph.rebuilds", graph_rebuilds);
        debug::timing_log_scalar("qwen3_tts.speech_decoder.graph.build_ms", graph_build_ms);
        debug::timing_log_scalar("qwen3_tts.speech_decoder.input_upload_ms", input_upload_ms);
        debug::timing_log_scalar("qwen3_tts.speech_decoder.graph.compute_ms", graph_compute_ms);
        debug::timing_log_scalar("qwen3_tts.speech_decoder.output_read_ms", output_read_ms);
        debug::timing_log_scalar("qwen3_tts.speech_decoder.total_ms", engine::debug::elapsed_ms(started, Clock::now()));
    }
};

void Qwen3SpeechTokenizerDecoderRuntime::validate_codes(const Qwen3SpeechCodes & codec_codes) const {
    if (codec_codes.frames <= 0 || codec_codes.code_groups != weights_->config.num_quantizers) {
        throw std::runtime_error("Qwen3 speech decoder received invalid codec shape");
    }
    if (static_cast<int64_t>(codec_codes.codes.size()) != codec_codes.frames * codec_codes.code_groups) {
        throw std::runtime_error("Qwen3 speech decoder codec payload size mismatch");
    }
}

runtime::AudioBuffer Qwen3SpeechTokenizerDecoderRuntime::decode(const Qwen3SpeechCodes & codec_codes) const {
    const auto total_start = Clock::now();
    validate_codes(codec_codes);
    std::vector<float> samples;
    samples.reserve(static_cast<size_t>(codec_codes.frames * kDecodeSamplesPerCode));
    DecodeStats stats;
    decode_chunks(codec_codes, 0, samples, stats);
    stats.log(total_start);
    return runtime::AudioBuffer{kSampleRate, 1, std::move(samples)};
}

void Qwen3SpeechTokenizerDecoderRuntime::decode_chunks(
    const Qwen3SpeechCodes & codec_codes,
    int64_t first_frame,
    std::vector<float> & samples,
    DecodeStats & stats) const {
#if defined(ENGINE_HIP_STRIX_HALO_OPTIMIZATIONS)
    const bool optimized_cache_enabled = execution_context_->backend_type() == core::BackendType::Hip;
#endif
    for (int64_t start = first_frame; start < codec_codes.frames; start += kChunkCodes) {
        const int64_t end = std::min<int64_t>(start + kChunkCodes, codec_codes.frames);
        const int64_t context = start > kLeftContextCodes ? kLeftContextCodes : start;
        const int64_t chunk_start = start - context;
        const int64_t chunk_frames = end - chunk_start;
        std::vector<int32_t> chunk(static_cast<size_t>(chunk_frames * codec_codes.code_groups), 0);
        for (int64_t frame = 0; frame < chunk_frames; ++frame) {
            const int64_t src_frame = chunk_start + frame;
            const auto src = codec_codes.codes.begin() + static_cast<std::ptrdiff_t>(src_frame * codec_codes.code_groups);
            const auto dst = chunk.begin() + static_cast<std::ptrdiff_t>(frame * codec_codes.code_groups);
            std::copy(src, src + codec_codes.code_groups, dst);
        }
        const int threads = std::max(1, execution_context_->config().threads);
        auto * graph_slot = &graph_;
#if defined(ENGINE_HIP_STRIX_HALO_OPTIMIZATIONS)
        if (optimized_cache_enabled) {
            for (size_t index = 0; index < kStrixHaloCachedChunkFrames.size(); ++index) {
                if (chunk_frames == kStrixHaloCachedChunkFrames[index]) {
                    graph_slot = &optimized_graphs_[index];
                    break;
                }
            }
        }
#endif
        auto & graph = *graph_slot;
        const bool graph_rebuilt =
            graph == nullptr || !graph->matches(*weights_, chunk_frames, execution_context_->backend(), threads);
        if (graph_rebuilt) {
            const auto build_start = Clock::now();
            reference_graph_.reset();
            graph.reset();
            auto replacement = std::make_unique<Qwen3SpeechTokenizerDecoderGraph>(
                weights_,
                chunk_frames,
                *execution_context_,
                *constants_,
                graph_arena_bytes_,
                flash_attention_);
            stats.graph_build_ms += engine::debug::elapsed_ms(build_start, Clock::now());
            graph = std::move(replacement);
            ++stats.graph_rebuilds;
        }
        auto decoded = graph->run(chunk.data(), chunk.size());
        stats.add(*graph);
        const int64_t drop = context * kDecodeSamplesPerCode;
        if (drop > static_cast<int64_t>(decoded.size())) {
            throw std::runtime_error("Qwen3 speech decoder chunk context exceeds decoded waveform");
        }
        const int64_t valid_samples = chunk_frames * kDecodeSamplesPerCode;
        if (valid_samples < drop || valid_samples > static_cast<int64_t>(decoded.size())) {
            throw std::runtime_error("Qwen3 speech decoder valid sample range exceeds decoded waveform");
        }
        samples.insert(
            samples.end(),
            decoded.begin() + static_cast<std::ptrdiff_t>(drop),
            decoded.begin() + static_cast<std::ptrdiff_t>(valid_samples));
    }
}

bool Qwen3SpeechTokenizerDecoderRuntime::can_prime_reference(int64_t frames) noexcept {
    // decode() starts a new chunk every kChunkCodes frames; a longer reference would reach past the first one.
    return frames > 0 && frames < kChunkCodes;
}

std::shared_ptr<const Qwen3SpeechDecoderReferenceState> Qwen3SpeechTokenizerDecoderRuntime::prime_reference(
    const Qwen3SpeechCodes & reference) const {
    const auto started = Clock::now();
    validate_codes(reference);
    if (!can_prime_reference(reference.frames)) {
        throw std::runtime_error("Qwen3 speech decoder reference is too long for a primed state");
    }
    graph_.reset();
    reference_graph_.reset();
    if (!reference_state_) reference_state_ = std::make_unique<Qwen3SpeechDecoderStreamState>(graph_arena_bytes_);
    Qwen3SpeechTokenizerDecoderGraph graph(
        weights_, reference.frames, *execution_context_, *constants_, graph_arena_bytes_, flash_attention_, reference_state_.get());
    reference_state_->reset();
    graph.run(reference.codes.data(), reference.codes.size());
    auto state = std::make_shared<Qwen3SpeechDecoderReferenceState>();
    state->weights = weights_;
    state->reference = reference;
    state->layout = reference_state_->layout();
    state->values = reference_state_->save();
    debug::timing_log_scalar("qwen3_tts.speech_decoder.reference_state_mb",
        static_cast<double>(state->values.size() * sizeof(float)) / (1024.0 * 1024.0));
    debug::timing_log_scalar("qwen3_tts.speech_decoder.reference_prime_ms", engine::debug::elapsed_ms(started));
    return state;
}

bool Qwen3SpeechTokenizerDecoderRuntime::matches_reference(
    const Qwen3SpeechDecoderReferenceState & state,
    const Qwen3SpeechCodes & reference) const {
    return state.weights.lock() == weights_ && state.reference.frames == reference.frames &&
        state.reference.code_groups == reference.code_groups && state.reference.codes == reference.codes;
}

runtime::AudioBuffer Qwen3SpeechTokenizerDecoderRuntime::decode_after_reference(
    const Qwen3SpeechDecoderReferenceState & state,
    const Qwen3SpeechCodes & codec_codes) const {
    const auto total_start = Clock::now();
    validate_codes(codec_codes);
    if (state.weights.lock() != weights_) {
        throw std::runtime_error("Qwen3 speech decoder reference state belongs to another runtime");
    }
    const auto & reference = state.reference;
    const int64_t first_frames = std::min(kChunkCodes - reference.frames, codec_codes.frames);
    const int threads = std::max(1, execution_context_->config().threads);
    DecodeStats stats;
    if (reference_graph_ == nullptr ||
        !reference_graph_->matches(*weights_, first_frames, execution_context_->backend(), threads)) {
        const auto build_start = Clock::now();
        graph_.reset();
        reference_graph_.reset();
        if (!reference_state_) reference_state_ = std::make_unique<Qwen3SpeechDecoderStreamState>(graph_arena_bytes_);
        reference_graph_ = std::make_unique<Qwen3SpeechTokenizerDecoderGraph>(
            weights_, first_frames, *execution_context_, *constants_, graph_arena_bytes_, flash_attention_, reference_state_.get());
        stats.graph_build_ms += engine::debug::elapsed_ms(build_start, Clock::now());
        ++stats.graph_rebuilds;
    }
    if (reference_state_->layout() != state.layout) {
        throw std::runtime_error("Qwen3 speech decoder reference state layout changed");
    }
    reference_state_->restore(state.values, reference.frames);
    auto samples = reference_graph_->run(
        codec_codes.codes.data(), static_cast<size_t>(first_frames * codec_codes.code_groups));
    stats.add(*reference_graph_);
    if (first_frames < codec_codes.frames) {
        // Later chunks of decode() see kLeftContextCodes frames before the boundary, which may still be reference frames.
        Qwen3SpeechCodes combined = reference;
        combined.frames += codec_codes.frames;
        combined.codes.insert(combined.codes.end(), codec_codes.codes.begin(), codec_codes.codes.end());
        decode_chunks(combined, kChunkCodes, samples, stats);
    }
    stats.log(total_start);
    return runtime::AudioBuffer{kSampleRate, 1, std::move(samples)};
}

runtime::AudioBuffer Qwen3SpeechTokenizerDecoderRuntime::decode_stream_chunk(
    const Qwen3SpeechCodes & codec_codes,
    int64_t context_frames,
    int64_t frames_per_chunk) const {
    if (frames_per_chunk <= 0 || context_frames < 0 || context_frames > kLeftContextCodes ||
        codec_codes.frames <= context_frames || codec_codes.frames - context_frames > frames_per_chunk ||
        codec_codes.code_groups != weights_->config.num_quantizers ||
        static_cast<int64_t>(codec_codes.codes.size()) != codec_codes.frames * codec_codes.code_groups) {
        throw std::runtime_error("Qwen3 streaming speech decoder received invalid codec shape");
    }
    const auto begin = Clock::now();
    if (stateful_stream_) {
        if (!stream_state_) stream_state_ = std::make_unique<Qwen3SpeechDecoderStreamState>(graph_arena_bytes_);
        if (stream_graph_capacity_ != frames_per_chunk) {
            stateful_graphs_.clear();
            stream_graph_capacity_ = frames_per_chunk;
        }
        double graph_build_ms = 0.0, graph_compute_ms = 0.0, input_upload_ms = 0.0, output_read_ms = 0.0;
        int64_t rebuilds = 0;
        auto decode_frames = [&](const int32_t * codes, int64_t frames) {
            const auto build_start = Clock::now();
            auto & graph = stateful_graphs_[frames];
            if (graph == nullptr) {
                graph = std::make_unique<Qwen3SpeechTokenizerDecoderGraph>(
                    weights_, frames, *execution_context_, *constants_, graph_arena_bytes_, flash_attention_, stream_state_.get());
                ++rebuilds;
            }
            graph_build_ms += engine::debug::elapsed_ms(build_start);
            auto samples = graph->run(codes, static_cast<size_t>(frames * codec_codes.code_groups));
            graph_compute_ms += graph->last_graph_compute_ms();
            input_upload_ms += graph->last_input_upload_ms();
            output_read_ms += graph->last_output_read_ms();
            return samples;
        };
        // Prime the reference tail once; subsequent windows repeat old context
        // that is already represented by convolution and attention state.
        if (stream_state_->frames == 0) {
            for (int64_t offset = 0; offset < context_frames; offset += frames_per_chunk) {
                decode_frames(codec_codes.codes.data() + offset * codec_codes.code_groups,
                              std::min(frames_per_chunk, context_frames - offset));
            }
        }
        auto decoded = decode_frames(codec_codes.codes.data() + context_frames * codec_codes.code_groups,
                                     codec_codes.frames - context_frames);
        debug::timing_log_scalar("qwen3_tts.speech_decoder.graph.rebuilds", rebuilds);
        debug::timing_log_scalar("qwen3_tts.speech_decoder.graph.build_ms", graph_build_ms);
        debug::timing_log_scalar("qwen3_tts.speech_decoder.graph.compute_ms", graph_compute_ms);
        debug::timing_log_scalar("qwen3_tts.speech_decoder.input_upload_ms", input_upload_ms);
        debug::timing_log_scalar("qwen3_tts.speech_decoder.output_read_ms", output_read_ms);
        debug::timing_log_scalar("qwen3_tts.speech_decoder.total_ms", engine::debug::elapsed_ms(begin));
        return runtime::AudioBuffer{kSampleRate, 1, std::move(decoded)};
    }
    const bool initial = context_frames == 0;
    const int64_t capacity = initial ? codec_codes.frames : kLeftContextCodes + frames_per_chunk;
    auto & graph = initial ? stream_initial_graph_ : stream_graph_;
    const int threads = std::max(1, execution_context_->config().threads);
    const bool rebuild = graph == nullptr ||
        !graph->matches(*weights_, capacity, execution_context_->backend(), threads);
    if (rebuild) {
        graph.reset();
        graph = std::make_unique<Qwen3SpeechTokenizerDecoderGraph>(
            weights_, capacity, *execution_context_, *constants_, graph_arena_bytes_, flash_attention_);
    }
    debug::timing_log_scalar("qwen3_tts.speech_decoder.graph.rebuilds", static_cast<int64_t>(rebuild));
    debug::timing_log_scalar("qwen3_tts.speech_decoder.graph.build_ms", engine::debug::elapsed_ms(begin));
    // All decoder layers are causal. Right padding allows the initial and final
    // short chunks to use the same graph without changing their valid samples.
    auto decoded = graph->run(codec_codes.codes.data(), codec_codes.codes.size());
    debug::timing_log_scalar("qwen3_tts.speech_decoder.graph.compute_ms", graph->last_graph_compute_ms());
    debug::timing_log_scalar("qwen3_tts.speech_decoder.input_upload_ms", graph->last_input_upload_ms());
    debug::timing_log_scalar("qwen3_tts.speech_decoder.output_read_ms", graph->last_output_read_ms());
    decoded.resize(static_cast<size_t>(codec_codes.frames * kDecodeSamplesPerCode));
    decoded.erase(decoded.begin(), decoded.begin() + context_frames * kDecodeSamplesPerCode);
    debug::timing_log_scalar("qwen3_tts.speech_decoder.total_ms", engine::debug::elapsed_ms(begin));
    return runtime::AudioBuffer{kSampleRate, 1, std::move(decoded)};
}

size_t Qwen3SpeechTokenizerDecoderRuntime::cached_graph_count() const noexcept {
    size_t count = (graph_ != nullptr) + (reference_graph_ != nullptr) + (stream_graph_ != nullptr) +
        (stream_initial_graph_ != nullptr);
    for (const auto & graph : optimized_graphs_) count += graph != nullptr;
    for (const auto & entry : stateful_graphs_) count += entry.second != nullptr;
    return count;
}

void Qwen3SpeechTokenizerDecoderRuntime::release_runtime_graphs() {
    graph_.reset();
    reference_graph_.reset();
    reference_state_.reset();
    stream_graph_.reset();
    stream_initial_graph_.reset();
    for (auto & graph : optimized_graphs_) graph.reset();
    stateful_graphs_.clear();
    stream_graph_capacity_ = 0;
    stream_state_.reset();
}

void Qwen3SpeechTokenizerDecoderRuntime::reset_stream() const {
    if (stream_state_ != nullptr) stream_state_->reset();
}

}  // namespace engine::codecs
