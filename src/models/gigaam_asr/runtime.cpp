#include "engine/models/gigaam_asr/model.h"

#include "engine/framework/debug/profiler.h"
#include "engine/framework/decoders/ctc_host_decoder.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/lookup_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/runtime/graph_optimizer.h"
#include "engine/framework/runtime/cache_slots.h"

#include <ggml-alloc.h>

#include <algorithm>
#include <functional>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace engine::models::gigaam_asr {
namespace {

using core::TensorShape;
using core::TensorValue;

struct Graph {
    core::ExecutionContext & execution;
    std::string name;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> context{nullptr, ggml_free};
    ggml_cgraph * graph = nullptr;
    ggml_gallocr_t allocator = nullptr;
    core::HostGraphPlan host_plan;

    Graph(core::ExecutionContext & execution, size_t nodes, std::string name)
        : execution(execution), name(std::move(name)) {
        const size_t bytes = ggml_graph_overhead_custom(nodes, false) + nodes * ggml_tensor_overhead();
        context.reset(ggml_init({bytes, nullptr, true}));
        if (!context) {
            throw std::runtime_error("GigaAM graph descriptor allocation failed");
        }
        graph = ggml_new_graph_custom(context.get(), nodes, false);
        allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(execution.backend()));
    }
    ~Graph() {
        host_plan.reset();
        core::release_backend_graph_resources(execution.backend(), graph, true);
        ggml_gallocr_free(allocator);
    }
    core::ModuleBuildContext build_context() {
        return {context.get(), "gigaam_asr", execution.backend_type()};
    }
    void output(const TensorValue & value) {
        ggml_set_output(value.tensor);
        ggml_build_forward_expand(graph, value.tensor);
    }
    static std::optional<runtime::GraphOptimizationOptions> optimization(const core::ExecutionContext & execution) {
        if (execution.backend_type() == core::BackendType::Cuda)
            return runtime::graph_optimization_options_for_backend(runtime::GraphOptimizationBackend::Gpu);
        if (execution.backend_type() == core::BackendType::Cpu) {
            auto options = runtime::graph_optimization_options_for_backend(runtime::GraphOptimizationBackend::Cpu);
            // Keep views in the allocation graph so their buffer lifetimes remain visible.
            options.elide_metadata_only_ops = false;
            return options;
        }
        return std::nullopt;
    }
    void allocate() {
        if (auto options = optimization(execution)) runtime::optimize_graph(*graph, *options);
        core::validate_backend_graph_supported(execution.backend(), graph, "GigaAM");
        if (!ggml_gallocr_alloc_graph(allocator, graph)) {
            throw std::runtime_error("GigaAM graph buffer allocation failed");
        }
        core::prepare_host_graph_plan(execution, graph, host_plan);
        debug::timing_log_context_reservation(name, context.get());
        debug::timing_log_scalar(name + ".buffer_bytes", ggml_gallocr_get_buffer_size(allocator, 0));
    }
    void compute() {
        if (core::compute_graph(execution, graph, host_plan, "GigaAM") != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("GigaAM graph execution failed");
        }
    }
};

}  // namespace

struct GigaAMRuntime::Impl {
    const GigaAMAssets & assets;
    const GigaAMWeights & weights;
    const GigaAMHead & head;
    core::ExecutionContext & execution;
    struct EncoderGraph {
        std::unique_ptr<Graph> graph;
        std::unique_ptr<modules::ConformerEncoderRuntime> conformer;
        TensorValue features, positions, encoded;
        std::vector<ZapformerInputs> inputs;
        std::vector<TensorValue> extra_encoded;  // joint encoder projections of weights.extra_heads
        int64_t steps = 0;
    };
    runtime::CacheSlots<std::vector<int64_t>, std::unique_ptr<EncoderGraph>> encoders{2};
    // RNN-T decoder graphs and state of one head: the session's head first, then weights.extra_heads.
    struct Decoder {
        std::unique_ptr<Graph> predictor, joint;
        TensorValue label, has_label, hidden, cell, next_hidden, next_cell, prediction;
        TensorValue joint_frame, joint_prediction, next_label, logits;
        const GigaAMHead * spec = nullptr;  // vocabulary and sizes of this head
        std::shared_ptr<const HotwordAutomaton> hotwords;
        int32_t hotword_state = 0;
        // Beam search: the same predictor and joint over `beam_rows` hypotheses at once.
        const GigaAMHeadWeights * weights = nullptr;
        int64_t beam_rows = 0;
        std::unique_ptr<Graph> beam_predictor, beam_joint;
        TensorValue b_label, b_has_label, b_hidden, b_cell, b_next_hidden, b_next_cell, b_prediction;
        TensorValue b_frame, b_joint_prediction, b_logits;
    };
    std::vector<GigaAMHeadWeights> decoder_weights;
    std::vector<Decoder> head_decoders;
    int beam_size = 1;
    bool beam_collect = false;
    std::vector<std::vector<float>> beam_frames;  // per head: projected frames collected for stream_finish
    int64_t beam_steps = 0;

    Impl(const GigaAMAssets & assets, const GigaAMWeights & weights, core::ExecutionContext & execution)
        : assets(assets), weights(weights), head(assets.heads.at(weights.head)), execution(execution) {
        if (assets.rnnt) {
            build_decoder();
        }
    }

    EncoderGraph & build_encoder(const std::vector<int64_t> & lengths) {
        const auto frames = lengths.at(0);
        if (auto * cached = encoders.find(lengths)) {
            return **cached;
        }
        // Evict before allocation so a shape change never holds three graph buffers.
        encoders.set_capacity(1);
        encoders.set_capacity(2);
        auto state = std::make_unique<EncoderGraph>();
        auto & features = state->features;
        auto & positions = state->positions;
        auto & encoded = state->encoded;
        size_t layers = weights.encoder.layers.size();
        for (const auto & stack : weights.zapformer.stacks) layers += stack.layers.size();
        if (assets.zapformer) {
            state->graph = std::make_unique<Graph>(execution, lengths.size() * (512 + 256 * layers), "gigaam_asr.encoder");
            return build_zapformer(lengths, std::move(state));
        }
        const size_t nodes = 512 + 256 * layers;
        state->conformer = std::make_unique<modules::ConformerEncoderRuntime>(execution, core::PreparedGraphConfig{
            "gigaam_asr.encoder", ggml_graph_overhead_custom(nodes, false) + nodes * ggml_tensor_overhead(), nodes});
        auto & encoder = *state->conformer;
        auto & ctx = encoder.context();
        const int64_t mel_bins = assets.encoder.features;
        features = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({1, mel_bins, frames}));
        ggml_set_input(features.tensor);
        const int64_t steps = (frames + 3) / 4;
        state->steps = steps;
        positions = core::make_tensor(ctx, GGML_TYPE_I32, TensorShape::from_dims({steps}));
        ggml_set_input(positions.tensor);
        ggml_set_output(positions.tensor);
        auto config = assets.encoder;
        const auto width = config.hidden_size / config.heads;
        if ((width == 32 || width == 48) && execution.backend_type() != core::BackendType::Cpu &&
            config.attention == modules::ScaledDotProductAttentionLowering::Flash)
            config.padded_head_dim = 64;
        auto x = modules::ConformerEncoderModule::build(ctx, features, positions, config, weights.encoder);
        if (assets.rnnt) {
            encoded = modules::LinearModule({config.hidden_size, head.joint_hidden, true})
                .build(ctx, x, weights.joint_encoder);
        } else if (assets.vad) {
            x = modules::LinearModule({config.hidden_size, 1, true}).build(ctx, x, weights.ctc);
            encoded = core::reshape_tensor(ctx, x, TensorShape::from_dims({steps}));
        } else {
            x = modules::LinearModule({config.hidden_size, head.classes, true}).build(ctx, x, weights.ctc);
            x = core::reshape_tensor(ctx, x, TensorShape::from_dims({steps, head.classes}));
            encoded = core::wrap_tensor(ggml_argmax(ctx.ggml, x.tensor), TensorShape::from_dims({steps}), GGML_TYPE_I32);
        }
        encoder.prepare(encoded, Graph::optimization(execution));
        std::vector<int32_t> pos(static_cast<size_t>(steps));
        std::iota(pos.begin(), pos.end(), 0);
        core::write_tensor_i32(positions, pos);
        auto & result = *state;
        encoders.put(lengths, std::move(state));
        return result;
    }

    EncoderGraph & build_zapformer(const std::vector<int64_t> & lengths, std::unique_ptr<EncoderGraph> state) {
        auto & encoder = state->graph;
        auto ctx = encoder->build_context();
        const auto & config = assets.zapformer_encoder;
        for (auto frames : lengths) {
            const int64_t padded = zapformer_padded_frames(config, frames);
            auto & inputs = state->inputs.emplace_back();
            inputs.features = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({1, config.features, frames}));
            ggml_set_input(inputs.features.tensor);
            inputs.positions = core::make_tensor(ctx, GGML_TYPE_I32, TensorShape::from_dims({padded}));
            inputs.valid = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({1, padded, 1}));
            for (auto t : {inputs.positions, inputs.valid}) {
                ggml_set_input(t.tensor);
                ggml_set_output(t.tensor);  // Preserve constant inputs across repeated executions.
            }
            if (config.language_dim > 0) {
                inputs.language = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({config.language_dim}));
                ggml_set_input(inputs.language.tensor);
            }
        }
        auto x = build_zapformer_encoder(ctx, state->inputs, config, weights.zapformer);
        const int64_t padded = x.shape.at(1);  // every row's padded frames, packed
        state->encoded = head_output(ctx, x, padded, weights.head, weights.joint_encoder, weights.ctc);
        encoder->output(state->encoded);
        for (const auto & extra : weights.extra_heads) {
            state->extra_encoded.push_back(head_output(ctx, x, padded, extra.head, extra.joint_encoder, extra.ctc));
            encoder->output(state->extra_encoded.back());
        }
        encoder->allocate();
        for (const auto & inputs : state->inputs) {
            const auto padded = inputs.valid.shape.at(1);
            std::vector<int32_t> pos(static_cast<size_t>(padded));
            std::iota(pos.begin(), pos.end(), 0);
            core::write_tensor_i32(inputs.positions, pos);
            if (inputs.valid.tensor->buffer != nullptr) {
                std::vector<float> valid(static_cast<size_t>(padded), 0.0f);
                std::fill_n(valid.begin(), zapformer_encoder_frames(inputs.features.shape.at(2)), 1.0f);
                core::write_tensor_f32(inputs.valid, valid);
            }
        }
        auto & result = *state;
        encoders.put(lengths, std::move(state));
        return result;
    }

    // What a head needs from the shared Zapformer encoder output [1, frames, embed]: the RNN-T joint encoder
    // projection, or the CTC labels (argmax of the 1x1 convolution), I32 [frames].
    TensorValue head_output(core::ModuleBuildContext & ctx, const TensorValue & x, int64_t frames, size_t index,
        const modules::LinearWeights & joint_encoder, const modules::LinearWeights & ctc) const {
        const int64_t embed = assets.zapformer_encoder.embed_dim;
        const auto & spec = assets.heads.at(index);
        if (assets.rnnt) {
            return modules::LinearModule({embed, spec.joint_hidden, true}).build(ctx, x, joint_encoder);
        }
        const int64_t classes = spec.classes;
        auto logits = modules::LinearModule({embed, classes, true}).build(ctx, x, ctc);
        logits = core::reshape_tensor(ctx, logits, TensorShape::from_dims({frames, classes}));
        auto labels = core::wrap_tensor(ggml_argmax(ctx.ggml, logits.tensor), TensorShape::from_dims({frames}), GGML_TYPE_I32);
        ggml_set_output(logits.tensor);  // read back for token confidences
        ctc_logits[labels.tensor] = logits.tensor;
        return labels;
    }
    mutable std::unordered_map<const ggml_tensor *, ggml_tensor *> ctc_logits;  // CTC labels -> their logits

    // Softmax probability of `token` in a row of logits.
    static float token_probability(const float * logits, int64_t classes, int32_t token) {
        const float top = *std::max_element(logits, logits + classes);
        double sum = 0.0;
        for (int64_t c = 0; c < classes; ++c) sum += std::exp(static_cast<double>(logits[c] - top));
        return static_cast<float>(std::exp(static_cast<double>(logits[token] - top)) / sum);
    }

    // Greedy CTC over `steps` labels, continuing from `previous` (the last label of the stream so far, blank at the
    // start), as CTCGreedyDecoding.decode_labels with a stream state.
    static void decode_ctc(const int32_t * labels, int64_t steps, int32_t blank, int64_t frame_offset,
        bool timestamps, int32_t & previous, std::vector<int32_t> & ids, std::vector<int64_t> & frames,
        const float * logits, int64_t classes, std::vector<float> & probs) {
        for (int64_t t = 0; t < steps; ++t) {
            const int32_t label = labels[t];
            if (label != blank && label != previous) {
                ids.push_back(label);
                if (timestamps) {
                    frames.push_back(frame_offset + t);
                    if (logits != nullptr) probs.push_back(token_probability(logits + t * classes, classes, label));
                }
            }
            previous = label;
        }
    }
    std::vector<int32_t> ctc_previous;  // per head: session's head first, then extra heads

    std::vector<GigaAMDecodedTokens> infer_batch(const std::vector<GigaAMBatchRow> & rows) {
        if (!assets.zapformer || rows.empty() || rows.size() > 8) {
            throw std::runtime_error("GigaAM batching requires 1 to 8 Zapformer inputs");
        }
        const auto start = std::chrono::steady_clock::now();
        std::vector<int64_t> lengths;
        for (const auto & row : rows) lengths.push_back(row.features.shape.at(2));
        auto & encoder = build_encoder(lengths);
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto & inputs = encoder.inputs[i];
            core::write_tensor_f32(inputs.features, rows[i].features.values);
            if (inputs.language.tensor && inputs.language.tensor->buffer) {
                core::write_tensor_f32(inputs.language, rows[i].language);
            }
        }
        const auto encoder_start = std::chrono::steady_clock::now();
        encoder.graph->compute();
        const double encoder_ms = debug::elapsed_ms(encoder_start);
        // Every head's output is packed row after row: RNN-T joint projections, or CTC labels.
        std::vector<const TensorValue *> outputs{&encoder.encoded};
        for (const auto & t : encoder.extra_encoded) outputs.push_back(&t);
        std::vector<std::vector<float>> projected, logits;  // logits: CTC, only with timestamps (confidences)
        std::vector<std::vector<int32_t>> labels;
        bool timestamps = false;
        for (const auto & row : rows) timestamps |= row.timestamps;
        for (const auto * t : outputs) {
            if (assets.rnnt) {
                projected.push_back(core::read_tensor_f32(t->tensor));
            } else {
                labels.push_back(core::read_tensor_i32(t->tensor));
                logits.push_back(timestamps ? core::read_tensor_f32(ctc_logits.at(t->tensor)) : std::vector<float>{});
            }
        }
        std::vector<GigaAMDecodedTokens> results(rows.size());
        int64_t offset = 0;  // in encoder frames
        for (size_t i = 0; i < rows.size(); ++i) {
            auto & result = results[i];
            result.encoder_frames = zapformer_encoder_frames(lengths[i]);
            result.encoder_ms = encoder_ms;
            reset_decoders();
            result.extra_heads.resize(outputs.size() - 1);
            for (size_t h = 0; h < outputs.size(); ++h) {
                auto & ids = h == 0 ? result.ids : result.extra_heads[h - 1].ids;
                auto & frames = h == 0 ? result.frames : result.extra_heads[h - 1].frames;
                auto & probs = h == 0 ? result.probs : result.extra_heads[h - 1].probs;
                if (assets.rnnt) {
                    const float * values = projected[h].data() + offset * head_decoders[h].spec->joint_hidden;
                    if (beam_size > 1) {
                        decode_frames_beam(head_decoders[h], values, result.encoder_frames, 0, rows[i].timestamps, ids,
                            frames, probs);
                    } else {
                        decode_frames(head_decoders[h], values, result.encoder_frames, 0, rows[i].timestamps, ids,
                            frames, probs);
                    }
                } else {
                    const size_t index = h == 0 ? weights.head : weights.extra_heads[h - 1].head;
                    const int64_t classes = assets.heads.at(index).classes;
                    decode_ctc(labels[h].data() + offset, result.encoder_frames, static_cast<int32_t>(classes - 1), 0,
                        rows[i].timestamps, ctc_previous[h], ids, frames,
                        rows[i].timestamps ? logits[h].data() + offset * classes : nullptr, classes, probs);
                }
            }
            offset += zapformer_padded_frames(assets.zapformer_encoder, lengths[i]);
            result.inference_ms = debug::elapsed_ms(start);
        }
        return results;
    }

    // RNN-T decoder: thousands of tiny predictor/joint graphs. The CPU plan captures the thread count at creation, so the
    // decoder plans are built on decoder_threads() and the session count is restored for the encoder. By default the
    // decoder keeps the session's thread count, as upstream; GIGAAM_ASR_DECODER_THREADS=<n> builds its plans on n threads
    // (0 = the session's count).
    int decoder_threads() const {
        const int session = std::max(1, execution.config().threads);
        int threads = session;
        if (const char * env = std::getenv("GIGAAM_ASR_DECODER_THREADS")) {
            const int value = std::atoi(env);
            threads = value > 0 ? std::min(value, session) : session;
        }
        return threads;
    }

    void build_decoder() {
        const int session_threads = std::max(1, execution.config().threads);
        const int threads = decoder_threads();
        debug::timing_log_scalar("gigaam_asr.decoder_threads", static_cast<int64_t>(threads));
        core::set_backend_threads(execution.backend(), threads);
        GigaAMHeadWeights primary;
        primary.head = weights.head;
        primary.joint_encoder = weights.joint_encoder;
        primary.joint_predictor = weights.joint_predictor;
        primary.joint_output = weights.joint_output;
        primary.predictor = weights.predictor;
        primary.embedding = weights.embedding;
        head_decoders.resize(1 + weights.extra_heads.size());
        decoder_weights.push_back(primary);
        for (const auto & head : weights.extra_heads) decoder_weights.push_back(head);
        for (size_t i = 0; i < head_decoders.size(); ++i) {
            build_decoder_graphs(head_decoders[i], decoder_weights[i]);
            head_decoders[i].weights = &decoder_weights[i];
        }
        core::set_backend_threads(execution.backend(), session_threads);
    }

    void build_decoder_graphs(Decoder & d, const GigaAMHeadWeights & w) {
        d.spec = &assets.heads.at(w.head);
        const auto & h = *d.spec;
        const auto hidden_size = h.predictor_hidden;
        d.predictor = std::make_unique<Graph>(execution, 512, "gigaam_asr.predictor");
        auto ctx = d.predictor->build_context();
        d.label = core::make_tensor(ctx, GGML_TYPE_I32, TensorShape::from_dims({1}));
        d.has_label = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({1, 1}));
        d.hidden = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({1, hidden_size}));
        d.cell = core::make_tensor(ctx, GGML_TYPE_F32, d.hidden.shape);
        for (auto t : {d.label, d.has_label, d.hidden, d.cell}) {
            ggml_set_input(t.tensor);
        }
        ggml_set_output(d.has_label.tensor);
        auto x = modules::EmbeddingModule({h.classes, hidden_size}).build(ctx, d.label, w.embedding);
        x = modules::MulModule().build(ctx, x, modules::RepeatModule({x.shape}).build(ctx, d.has_label));
        const auto state = modules::LSTMCellModule({hidden_size, hidden_size}).build(ctx, x, d.hidden, d.cell, w.predictor);
        d.next_hidden = state.hidden;
        d.next_cell = state.cell;
        d.prediction = modules::LinearModule({hidden_size, h.joint_hidden, true})
            .build(ctx, state.hidden, w.joint_predictor);
        d.predictor->output(d.prediction);
        d.predictor->output(d.next_hidden);
        d.predictor->output(d.next_cell);
        d.predictor->allocate();

        d.joint = std::make_unique<Graph>(execution, 128, "gigaam_asr.joint");
        ctx = d.joint->build_context();
        d.joint_frame = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({1, h.joint_hidden}));
        d.joint_prediction = core::make_tensor(ctx, GGML_TYPE_F32, d.joint_frame.shape);
        ggml_set_input(d.joint_frame.tensor);
        ggml_set_input(d.joint_prediction.tensor);
        // Both inputs survive multiple joint evaluations between updates.
        ggml_set_output(d.joint_frame.tensor);
        ggml_set_output(d.joint_prediction.tensor);
        x = modules::AddModule().build(ctx, d.joint_frame, d.joint_prediction);
        x = modules::ReluModule().build(ctx, x);
        x = modules::LinearModule({h.joint_hidden, h.classes, true}).build(ctx, x, w.joint_output);
        d.next_label = core::wrap_tensor(ggml_argmax(ctx.ggml, x.tensor), TensorShape::from_dims({1}), GGML_TYPE_I32);
        d.logits = x;
        ggml_set_output(d.logits.tensor);  // read back for token confidences
        d.joint->output(d.next_label);
        d.joint->allocate();
    }

    void build_beam_graphs(Decoder & d, int64_t rows) {
        if (d.beam_rows == rows) {
            return;
        }
        const int session_threads = std::max(1, execution.config().threads);
        core::set_backend_threads(execution.backend(), decoder_threads());
        const auto & w = *d.weights;
        const auto & h = *d.spec;
        const auto hidden_size = h.predictor_hidden;
        d.beam_predictor = std::make_unique<Graph>(execution, 512, "gigaam_asr.beam_predictor");
        auto ctx = d.beam_predictor->build_context();
        d.b_label = core::make_tensor(ctx, GGML_TYPE_I32, TensorShape::from_dims({rows}));
        d.b_has_label = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({rows, 1}));
        d.b_hidden = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({rows, hidden_size}));
        d.b_cell = core::make_tensor(ctx, GGML_TYPE_F32, d.b_hidden.shape);
        for (auto t : {d.b_label, d.b_has_label, d.b_hidden, d.b_cell}) {
            ggml_set_input(t.tensor);
        }
        ggml_set_output(d.b_has_label.tensor);
        auto x = modules::EmbeddingModule({h.classes, hidden_size}).build(ctx, d.b_label, w.embedding);
        x = modules::MulModule().build(ctx, x, modules::RepeatModule({x.shape}).build(ctx, d.b_has_label));
        const auto state = modules::LSTMCellModule({hidden_size, hidden_size}).build(ctx, x, d.b_hidden, d.b_cell, w.predictor);
        d.b_next_hidden = state.hidden;
        d.b_next_cell = state.cell;
        d.b_prediction = modules::LinearModule({hidden_size, h.joint_hidden, true})
            .build(ctx, state.hidden, w.joint_predictor);
        d.beam_predictor->output(d.b_prediction);
        d.beam_predictor->output(d.b_next_hidden);
        d.beam_predictor->output(d.b_next_cell);
        d.beam_predictor->allocate();
        const std::vector<float> ones(static_cast<size_t>(rows), 1.0f);
        core::write_tensor_f32(d.b_has_label, ones);

        d.beam_joint = std::make_unique<Graph>(execution, 128, "gigaam_asr.beam_joint");
        ctx = d.beam_joint->build_context();
        d.b_frame = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({rows, h.joint_hidden}));
        d.b_joint_prediction = core::make_tensor(ctx, GGML_TYPE_F32, d.b_frame.shape);
        ggml_set_input(d.b_frame.tensor);
        ggml_set_input(d.b_joint_prediction.tensor);
        ggml_set_output(d.b_frame.tensor);
        ggml_set_output(d.b_joint_prediction.tensor);
        x = modules::AddModule().build(ctx, d.b_frame, d.b_joint_prediction);
        x = modules::ReluModule().build(ctx, x);
        d.b_logits = modules::LinearModule({h.joint_hidden, h.classes, true}).build(ctx, x, w.joint_output);
        d.beam_joint->output(d.b_logits);
        d.beam_joint->allocate();
        d.beam_rows = rows;
        core::set_backend_threads(execution.backend(), session_threads);
    }

    // RNN-T greedy decoding state: the predictor output for the last emitted label (blank at the start).
    void reset_decoder(Decoder & d) {
        d.hotword_state = 0;
        const int32_t blank = static_cast<int32_t>(d.spec->classes - 1);
        const std::vector<float> zeros(static_cast<size_t>(d.spec->predictor_hidden), 0.0f);
        core::write_tensor_f32(d.hidden, zeros);
        core::write_tensor_f32(d.cell, zeros);
        core::write_tensor_i32(d.label, &blank, 1);
        const float zero = 0.0f;
        core::write_tensor_f32(d.has_label, &zero, 1);
        d.predictor->compute();
        ggml_backend_tensor_copy(d.prediction.tensor, d.joint_prediction.tensor);
        const float one = 1.0f;
        core::write_tensor_f32(d.has_label, &one, 1);
    }

    // Greedy RNN-T over `steps` projected encoder frames, continuing the decoder state; frames are reported
    // from `frame_offset`.
    void decode_frames(Decoder & d, const float * projected, int64_t steps, int64_t frame_offset, bool timestamps,
        std::vector<int32_t> & ids, std::vector<int64_t> & frames, std::vector<float> & probs) {
        const auto & h = *d.spec;
        std::vector<float> logits(static_cast<size_t>(h.classes));
        const int32_t blank = static_cast<int32_t>(h.classes - 1);
        for (int64_t t = 0; t < steps; ++t) {
            core::write_tensor_f32(d.joint_frame, projected + t * h.joint_hidden,
                static_cast<size_t>(h.joint_hidden));
            for (int64_t symbol = 0; symbol < h.max_symbols_per_step; ++symbol) {
                d.joint->compute();
                int32_t token;
                const bool boosted = d.hotwords && !d.hotwords->empty();
                if (boosted) {
                    // Hotwords: the joint logits with the automaton's bonuses decide instead of the plain argmax.
                    ggml_backend_tensor_get(d.logits.tensor, logits.data(), 0, logits.size() * sizeof(float));
                    token = d.hotwords->select(logits, d.hotword_state);
                } else {
                    ggml_backend_tensor_get(d.next_label.tensor, &token, 0, sizeof(token));
                }
                if (token == blank) {
                    break;
                }
                ids.push_back(token);
                if (boosted) d.hotword_state = d.hotwords->step(d.hotword_state, token);
                if (timestamps) {
                    frames.push_back(frame_offset + t);
                    if (assets.zapformer) {
                        if (!boosted) ggml_backend_tensor_get(d.logits.tensor, logits.data(), 0, logits.size() * sizeof(float));
                        probs.push_back(token_probability(logits.data(), h.classes, token));
                    }
                }
                // Blank transitions leave the predictor state untouched.
                ggml_backend_tensor_copy(d.next_hidden.tensor, d.hidden.tensor);
                ggml_backend_tensor_copy(d.next_cell.tensor, d.cell.tensor);
                core::write_tensor_i32(d.label, &token, 1);
                d.predictor->compute();
                ggml_backend_tensor_copy(d.prediction.tensor, d.joint_prediction.tensor);
            }
        }
    }

    // Fork-only beam search (the reference decodes greedily): per frame up to 3 symbol expansions; each hypothesis keeps
    // its own predictor state; blank ends the hypothesis for this frame; identical token sequences are merged
    // (log-sum-exp; timestamps follow the likelier alignment); the `beam_size` best survive each step. Hotword
    // bonuses are added to the scores of expansions.
    struct BeamHyp {
        std::vector<int32_t> ids;
        std::vector<int64_t> frames;
        std::vector<float> probs;
        double score = 0.0;
        std::vector<float> hidden, cell, prediction;
        int32_t hotword_state = 0;
    };

    static void merge_hyp(std::vector<BeamHyp> & into, BeamHyp && hyp) {
        for (auto & other : into) {
            if (other.ids == hyp.ids) {
                if (hyp.score > other.score) {  // timestamps and confidences follow the most likely alignment
                    other.frames = std::move(hyp.frames);
                    other.probs = std::move(hyp.probs);
                }
                const double hi = std::max(other.score, hyp.score), lo = std::min(other.score, hyp.score);
                other.score = hi + std::log1p(std::exp(lo - hi));
                return;
            }
        }
        into.push_back(std::move(hyp));
    }

    void decode_frames_beam(Decoder & d, const float * projected, int64_t steps, int64_t frame_offset, bool timestamps,
        std::vector<int32_t> & ids, std::vector<int64_t> & frames, std::vector<float> & probs) {
        const auto beam = static_cast<size_t>(beam_size);
        const auto & h = *d.spec;
        const int64_t classes = h.classes;
        const int32_t blank = static_cast<int32_t>(classes - 1);
        const int64_t max_symbols = std::min<int64_t>(3, h.max_symbols_per_step);
        const bool boosted = d.hotwords && !d.hotwords->empty();
        BeamHyp start;
        start.hidden = core::read_tensor_f32(d.hidden.tensor);
        start.cell = core::read_tensor_f32(d.cell.tensor);
        start.prediction = core::read_tensor_f32(d.joint_prediction.tensor);
        start.hotword_state = d.hotword_state;
        std::vector<BeamHyp> hyps;
        hyps.push_back(std::move(start));
        std::vector<float> logits(static_cast<size_t>(classes));
        std::vector<double> logp(static_cast<size_t>(classes));
        std::vector<int32_t> order(static_cast<size_t>(classes - 1));
        struct Candidate {
            double score;
            size_t hyp;
            int32_t token;
            float prob;
        };
        build_beam_graphs(d, static_cast<int64_t>(beam));
        const auto joint = static_cast<size_t>(h.joint_hidden);
        const auto hidden = static_cast<size_t>(h.predictor_hidden);
        std::vector<float> frame_rows(beam * joint), prediction_rows(beam * joint, 0.0f), all_logits(beam * logits.size());
        std::vector<float> hidden_rows(beam * hidden, 0.0f), cell_rows(beam * hidden, 0.0f);
        std::vector<int32_t> label_rows(beam, blank);
        for (int64_t t = 0; t < steps; ++t) {
            for (size_t r = 0; r < beam; ++r) {
                std::copy_n(projected + t * h.joint_hidden, joint, frame_rows.begin() + static_cast<std::ptrdiff_t>(r * joint));
            }
            core::write_tensor_f32(d.b_frame, frame_rows);
            std::vector<BeamHyp> active = std::move(hyps), ended;
            for (int64_t symbol = 0; symbol < max_symbols && !active.empty(); ++symbol) {
                std::vector<Candidate> candidates;
                for (size_t i = 0; i < active.size(); ++i) {
                    std::copy(active[i].prediction.begin(), active[i].prediction.end(),
                        prediction_rows.begin() + static_cast<std::ptrdiff_t>(i * joint));
                }
                core::write_tensor_f32(d.b_joint_prediction, prediction_rows);
                d.beam_joint->compute();
                ggml_backend_tensor_get(d.b_logits.tensor, all_logits.data(), 0, all_logits.size() * sizeof(float));
                for (size_t i = 0; i < active.size(); ++i) {
                    std::copy_n(all_logits.begin() + static_cast<std::ptrdiff_t>(i * logits.size()), logits.size(), logits.begin());
                    const float top = *std::max_element(logits.begin(), logits.end());
                    double sum = 0.0;
                    for (const float v : logits) sum += std::exp(static_cast<double>(v - top));
                    const double norm = static_cast<double>(top) + std::log(sum);
                    for (int64_t c = 0; c < classes; ++c) logp[static_cast<size_t>(c)] = logits[static_cast<size_t>(c)] - norm;
                    BeamHyp stay = active[i];
                    stay.score += logp[static_cast<size_t>(blank)];
                    merge_hyp(ended, std::move(stay));
                    std::iota(order.begin(), order.end(), 0);
                    const auto take = std::min(beam, order.size());
                    const auto key = [&](int32_t c) {
                        return logp[static_cast<size_t>(c)] +
                               (boosted ? d.hotwords->bonus(active[i].hotword_state, c) : 0.0f);
                    };
                    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(take), order.end(),
                        [&](int32_t a, int32_t b) { return key(a) > key(b); });
                    for (size_t k = 0; k < take; ++k) {
                        const int32_t c = order[k];
                        candidates.push_back({active[i].score + key(c), i, c,
                            static_cast<float>(std::exp(logp[static_cast<size_t>(c)]))});
                    }
                }
                std::sort(candidates.begin(), candidates.end(),
                    [](const Candidate & a, const Candidate & b) { return a.score > b.score; });
                if (candidates.size() > beam) candidates.resize(beam);
                if (ended.size() >= beam) {
                    std::vector<double> scores;
                    for (const auto & h : ended) scores.push_back(h.score);
                    std::nth_element(scores.begin(), scores.begin() + static_cast<std::ptrdiff_t>(beam - 1), scores.end(),
                        std::greater<double>());
                    const double floor = scores[beam - 1];
                    candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
                        [&](const Candidate & c) { return c.score <= floor; }), candidates.end());
                }
                std::vector<BeamHyp> next;
                if (candidates.empty()) {
                    active.clear();
                    break;
                }
                for (size_t r = 0; r < candidates.size(); ++r) {
                    const auto & h = active[candidates[r].hyp];
                    label_rows[r] = candidates[r].token;
                    std::copy(h.hidden.begin(), h.hidden.end(), hidden_rows.begin() + static_cast<std::ptrdiff_t>(r * hidden));
                    std::copy(h.cell.begin(), h.cell.end(), cell_rows.begin() + static_cast<std::ptrdiff_t>(r * hidden));
                }
                core::write_tensor_i32(d.b_label, label_rows.data(), label_rows.size());
                core::write_tensor_f32(d.b_hidden, hidden_rows);
                core::write_tensor_f32(d.b_cell, cell_rows);
                d.beam_predictor->compute();
                const auto next_hidden = core::read_tensor_f32(d.b_next_hidden.tensor);
                const auto next_cell = core::read_tensor_f32(d.b_next_cell.tensor);
                const auto next_prediction = core::read_tensor_f32(d.b_prediction.tensor);
                for (size_t r = 0; r < candidates.size(); ++r) {
                    const auto & c = candidates[r];
                    BeamHyp h = active[c.hyp];
                    const auto at = [&](const std::vector<float> & v, size_t width) {
                        return std::vector<float>(v.begin() + static_cast<std::ptrdiff_t>(r * width),
                            v.begin() + static_cast<std::ptrdiff_t>((r + 1) * width));
                    };
                    h.hidden = at(next_hidden, hidden);
                    h.cell = at(next_cell, hidden);
                    h.prediction = at(next_prediction, joint);
                    h.ids.push_back(c.token);
                    if (timestamps) {
                        h.frames.push_back(frame_offset + t);
                        if (assets.zapformer) h.probs.push_back(c.prob);
                    }
                    if (boosted) h.hotword_state = d.hotwords->step(h.hotword_state, c.token);
                    h.score = c.score;
                    merge_hyp(next, std::move(h));
                }
                active = std::move(next);
            }
            std::sort(ended.begin(), ended.end(), [](const BeamHyp & a, const BeamHyp & b) { return a.score > b.score; });
            if (ended.size() > beam) ended.resize(beam);
            hyps = std::move(ended);
        }
        const auto & best = *std::max_element(hyps.begin(), hyps.end(),
            [](const BeamHyp & a, const BeamHyp & b) { return a.score < b.score; });
        ids.insert(ids.end(), best.ids.begin(), best.ids.end());
        frames.insert(frames.end(), best.frames.begin(), best.frames.end());
        probs.insert(probs.end(), best.probs.begin(), best.probs.end());
        // The decoder continues from the best hypothesis.
        core::write_tensor_f32(d.hidden, best.hidden);
        core::write_tensor_f32(d.cell, best.cell);
        core::write_tensor_f32(d.joint_prediction, best.prediction);
        d.hotword_state = best.hotword_state;
    }

    void reset_decoders() {
        for (auto & d : head_decoders) reset_decoder(d);
        ctc_previous.assign(1 + weights.extra_heads.size(), -1);
        ctc_previous[0] = static_cast<int32_t>(assets.heads.at(weights.head).classes - 1);
        for (size_t i = 0; i < weights.extra_heads.size(); ++i) {
            ctc_previous[i + 1] = static_cast<int32_t>(assets.heads.at(weights.extra_heads[i].head).classes - 1);
        }
    }

    // Every head over the same frames: the session's head into result.ids, the others into result.extra_heads.
    void decode_heads(const TensorValue & primary, const std::vector<TensorValue> & extra, int64_t steps,
        int64_t frame_offset, bool timestamps, GigaAMDecodedTokens & result) {
        if (!assets.rnnt) {
            result.extra_heads.resize(extra.size());
            const auto run = [&](const TensorValue & labels, size_t index, size_t head_index, std::vector<int32_t> & ids,
                                 std::vector<int64_t> & frames, std::vector<float> & probs) {
                const int64_t classes = assets.heads.at(head_index).classes;
                std::vector<float> logits;
                if (timestamps) logits = core::read_tensor_f32(ctc_logits.at(labels.tensor));
                decode_ctc(core::read_tensor_i32(labels.tensor).data(), steps, static_cast<int32_t>(classes - 1),
                    frame_offset, timestamps, ctc_previous[index], ids, frames, timestamps ? logits.data() : nullptr,
                    classes, probs);
            };
            run(primary, 0, weights.head, result.ids, result.frames, result.probs);
            for (size_t i = 0; i < extra.size(); ++i) {
                run(extra[i], i + 1, weights.extra_heads[i].head, result.extra_heads[i].ids, result.extra_heads[i].frames,
                    result.extra_heads[i].probs);
            }
            return;
        }
        result.extra_heads.resize(extra.size());
        if (beam_size > 1 && beam_collect) {
            beam_frames.resize(1 + extra.size());
            const auto keep = [&](const TensorValue & value, size_t head) {
                const auto values = core::read_tensor_f32(value.tensor);
                beam_frames[head].insert(beam_frames[head].end(), values.begin(),
                    values.begin() + steps * head_decoders[head].spec->joint_hidden);
            };
            keep(primary, 0);
            for (size_t i = 0; i < extra.size(); ++i) keep(extra[i], i + 1);
            beam_steps += steps;
            return;
        }
        const auto decode = [&](Decoder & d, const float * values, std::vector<int32_t> & ids,
                                std::vector<int64_t> & frames, std::vector<float> & probs) {
            if (beam_size > 1) {
                decode_frames_beam(d, values, steps, frame_offset, timestamps, ids, frames, probs);
            } else {
                decode_frames(d, values, steps, frame_offset, timestamps, ids, frames, probs);
            }
        };
        const auto projected = core::read_tensor_f32(primary.tensor);
        decode(head_decoders[0], projected.data(), result.ids, result.frames, result.probs);
        for (size_t i = 0; i < extra.size(); ++i) {
            const auto values = core::read_tensor_f32(extra[i].tensor);
            decode(head_decoders[i + 1], values.data(), result.extra_heads[i].ids, result.extra_heads[i].frames,
                result.extra_heads[i].probs);
        }
    }

    GigaAMDecodedTokens finish_collected(bool timestamps) {
        GigaAMDecodedTokens result;
        if (beam_frames.empty()) {
            return result;
        }
        result.extra_heads.resize(beam_frames.size() - 1);
        decode_frames_beam(head_decoders[0], beam_frames[0].data(), beam_steps, 0, timestamps, result.ids,
            result.frames, result.probs);
        for (size_t head = 1; head < beam_frames.size(); ++head) {
            auto & out = result.extra_heads[head - 1];
            decode_frames_beam(head_decoders[head], beam_frames[head].data(), beam_steps, 0, timestamps, out.ids,
                out.frames, out.probs);
        }
        beam_frames.clear();
        beam_steps = 0;
        return result;
    }

    // Streaming uses one graph per chunk size. Its caches carry the stream between computes.
    struct StreamGraph {
        std::unique_ptr<Graph> graph;
        ZapformerStreamConfig config;
        ZapformerStreamGraph encoder;
        TensorValue projected;
        std::vector<TensorValue> extra_projected;
    };
    std::unique_ptr<StreamGraph> stream;
    int64_t stream_position = 0;
    std::vector<float> stream_features;

    void stream_begin(const ZapformerStreamConfig & config, const std::vector<float> & language) {
        if (!assets.zapformer) {
            throw std::runtime_error("GigaAM streaming requires a Zapformer checkpoint");
        }
        const auto & c = stream ? stream->config : config;
        if (!stream || c.chunk != config.chunk || c.left_context != config.left_context ||
            c.window_left != config.window_left || c.window_right != config.window_right) {
            stream.reset();
            auto state = std::make_unique<StreamGraph>();
            state->config = config;
            size_t layers = 0;
            for (const auto & s : weights.zapformer.stacks) layers += s.layers.size();
            state->graph = std::make_unique<Graph>(execution, 1024 + 384 * layers, "gigaam_asr.stream_encoder");
            auto ctx = state->graph->build_context();
            state->encoder = build_zapformer_stream_encoder(ctx, assets.zapformer_encoder, config, weights.zapformer);
            state->projected = head_output(ctx, state->encoder.encoded, config.chunk, weights.head,
                weights.joint_encoder, weights.ctc);
            state->graph->output(state->projected);
            for (const auto & extra : weights.extra_heads) {
                state->extra_projected.push_back(
                    head_output(ctx, state->encoder.encoded, config.chunk, extra.head, extra.joint_encoder, extra.ctc));
                state->graph->output(state->extra_projected.back());
            }
            for (auto * update : state->encoder.updates) {
                ggml_build_forward_expand(state->graph->graph, update);
            }
            state->graph->allocate();
            stream = std::move(state);
        }
        reset_zapformer_stream(stream->encoder);
        if (stream->encoder.language.tensor != nullptr && stream->encoder.language.tensor->buffer != nullptr) {
            core::write_tensor_f32(stream->encoder.language, language);
        }
        stream_position = 0;
        reset_decoders();
    }

    // `mel` holds `mel_frames` (at most 4 * chunk) time-major frames; fewer only for the last chunk of a stream.
    GigaAMDecodedTokens stream_chunk(const float * mel, int64_t mel_frames, bool timestamps) {
        if (!stream) {
            throw std::runtime_error("GigaAM stream_chunk called before stream_begin");
        }
        const auto started = std::chrono::steady_clock::now();
        const auto & config = stream->config;
        const int64_t mels = assets.zapformer_encoder.features;
        const int64_t capacity = 4 * config.chunk;
        if (mel_frames <= 0 || mel_frames > capacity) {
            throw std::runtime_error("GigaAM stream chunk has an invalid number of mel frames");
        }
        stream_features.assign(static_cast<size_t>(capacity * mels), 0.0f);
        std::copy(mel, mel + mel_frames * mels, stream_features.begin());
        core::write_tensor_f32(stream->encoder.features, stream_features);
        write_zapformer_stream_inputs(stream->encoder, assets.zapformer_encoder, config, stream_position, mel_frames);
        stream->graph->compute();
        GigaAMDecodedTokens result;
        result.encoder_ms = debug::elapsed_ms(started);
        const int64_t frames = std::min(config.chunk, ((mel_frames + 1) / 2 + 1) / 2);
        result.encoder_frames = frames;
        decode_heads(stream->projected, stream->extra_projected, frames, stream_position, timestamps, result);
        stream_position += frames;
        result.inference_ms = debug::elapsed_ms(started);
        return result;
    }

    GigaAMDecodedTokens infer(const audio::AudioTensor & mel, bool timestamps, const std::vector<float> & language) {
        const auto started = std::chrono::steady_clock::now();
        const int64_t frames = mel.shape.at(2);
        if (assets.zapformer) return std::move(infer_batch({{mel, timestamps, language}}).front());
        auto & encoder = build_encoder({frames});
        const auto & encoded = encoder.encoded;
        core::write_tensor_f32(encoder.features, mel.values);
        const auto encoder_start = std::chrono::steady_clock::now();
        encoder.conformer->compute();
        const int32_t blank = static_cast<int32_t>(head.classes - 1);
        GigaAMDecodedTokens result;
        result.encoder_ms = debug::elapsed_ms(encoder_start);
        result.encoder_frames = encoder.steps;
        auto & ids = result.ids;
        if (!assets.rnnt) {
            const auto labels = core::read_tensor_i32(encoded.tensor);
            for (const auto & span : decoders::CtcHostDecoder(blank).decode(labels)) {
                ids.push_back(span.id);
                if (timestamps) result.frames.push_back(span.start_frame);
            }
        } else {
            reset_decoders();
            decode_heads(encoded, encoder.extra_encoded, encoder.steps, 0, timestamps, result);
        }
        result.inference_ms = debug::elapsed_ms(started);
        return result;
    }

};

GigaAMRuntime::GigaAMRuntime(
    const GigaAMAssets & assets, const GigaAMWeights & weights, core::ExecutionContext & execution)
    : impl_(std::make_unique<Impl>(assets, weights, execution)) {}

GigaAMRuntime::~GigaAMRuntime() = default;

GigaAMDecodedTokens GigaAMRuntime::transcribe(const audio::AudioTensor & features, bool timestamps,
    const std::vector<float> & language) {
    return impl_->infer(features, timestamps, language);
}

std::vector<GigaAMDecodedTokens> GigaAMRuntime::transcribe_batch(const std::vector<GigaAMBatchRow> & rows) {
    return impl_->infer_batch(rows);
}

std::vector<float> GigaAMRuntime::speech_logits(const audio::AudioTensor & features) {
    if (!impl_->assets.vad) {
        throw std::runtime_error("GigaAM speech_logits needs a VAD checkpoint");
    }
    auto & encoder = impl_->build_encoder({features.shape.at(2)});
    core::write_tensor_f32(encoder.features, features.values);
    encoder.conformer->compute();
    return core::read_tensor_f32(encoder.encoded.tensor);
}

void GigaAMRuntime::set_hotwords(std::shared_ptr<const HotwordAutomaton> hotwords) {
    if (!impl_->head_decoders.empty()) impl_->head_decoders[0].hotwords = std::move(hotwords);
}

void GigaAMRuntime::set_beam_size(int beam) {
    if (beam < 1) {
        throw std::runtime_error("GigaAM beam_size must be at least 1");
    }
    impl_->beam_size = impl_->assets.rnnt ? beam : 1;
}

void GigaAMRuntime::set_beam_collect(bool collect) {
    impl_->beam_collect = collect;
    impl_->beam_frames.clear();
    impl_->beam_steps = 0;
}

GigaAMDecodedTokens GigaAMRuntime::stream_finish(bool timestamps) {
    return impl_->finish_collected(timestamps);
}

void GigaAMRuntime::stream_begin(const ZapformerStreamConfig & config, const std::vector<float> & language) {
    impl_->stream_begin(config, language);
}

GigaAMDecodedTokens GigaAMRuntime::stream_chunk(const float * mel, int64_t mel_frames, bool timestamps) {
    return impl_->stream_chunk(mel, mel_frames, timestamps);
}

}  // namespace engine::models::gigaam_asr
