#include "engine/models/qwen3_tts/assets.h"
#include "engine/models/qwen3_tts/prompt_tts_custom_voice.h"
#include "engine/framework/codecs/qwen3_audio_tokenizer_runtime.h"
#include "engine/framework/debug/profiler.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// decode_after_reference() against decode() of the joined codes, over reference and utterance lengths on both sides of
// the 300-frame chunk boundary.
void check_reference_state(
    engine::codecs::Qwen3SpeechTokenizerDecoderRuntime & decoder,
    int64_t code_groups, int64_t vocabulary, double max_tolerance, double relative_tolerance, bool quick) {
    using Codes = engine::codecs::Qwen3SpeechCodes;
    const auto make_codes = [&](int64_t begin, int64_t frames) {
        Codes codes;
        codes.frames = frames;
        codes.code_groups = code_groups;
        for (int64_t frame = begin; frame < begin + frames; ++frame) {
            for (int64_t group = 0; group < code_groups; ++group) {
                codes.codes.push_back(static_cast<int32_t>((frame * 37 + frame * frame * 11 + group * 113) % vocabulary));
            }
        }
        return codes;
    };
    std::map<int64_t, std::vector<float>> joined;  // every case is a prefix length of one code sequence
    const std::vector<int64_t> references = quick ? std::vector<int64_t>{1, 66, 299} : std::vector<int64_t>{1, 23, 66, 150, 275, 299};
    for (const int64_t reference_frames : references) {
        const auto reference = make_codes(0, reference_frames);
        auto state = decoder.prime_reference(reference);
        if (!decoder.matches_reference(*state, reference) ||
            (reference_frames > 1 && decoder.matches_reference(*state, make_codes(1, reference_frames)))) {
            throw std::runtime_error("reference state does not identify its codes");
        }
        std::vector<int64_t> lengths{1, 2, 31, 300 - reference_frames, 300 - reference_frames + 1};
        if (!quick) lengths.push_back(700);
        for (const int64_t frames : lengths) {
            auto & expected = joined[reference_frames + frames];
            if (expected.empty()) expected = decoder.decode(make_codes(0, reference_frames + frames)).samples;
            const auto codes = make_codes(reference_frames, frames);
            const auto audio = decoder.decode_after_reference(*state, codes).samples;
            const size_t skip = static_cast<size_t>(reference_frames * decoder.kSamplesPerFrame);
            if (audio.size() != expected.size() - skip) throw std::runtime_error("primed decoder output length differs");
            double squared = 0.0, expected_squared = 0.0, maximum = 0.0;
            for (size_t i = 0; i < audio.size(); ++i) {
                if (!std::isfinite(audio[i])) throw std::runtime_error("nonfinite primed audio");
                const double error = static_cast<double>(audio[i]) - expected[i + skip];
                maximum = std::max(maximum, std::abs(error));
                squared += error * error;
                expected_squared += static_cast<double>(expected[i + skip]) * expected[i + skip];
            }
            const double relative = std::sqrt(squared / expected_squared);
            std::cout << "reference=" << reference_frames << " frames=" << frames
                      << " max_abs=" << maximum << " relative_rmse=" << relative << std::endl;
            if (!std::isfinite(relative) || maximum > max_tolerance || relative > relative_tolerance) {
                throw std::runtime_error("primed decoder differs from decoding the joined codes beyond tolerance");
            }
            // The state is immutable: a second use, and one after the graphs are dropped, must repeat exactly.
            if (frames <= 31) {
                if (decoder.decode_after_reference(*state, codes).samples != audio) {
                    throw std::runtime_error("primed decoder output changed on reuse");
                }
                decoder.release_runtime_graphs();
                if (decoder.cached_graph_count() != 0 || decoder.decode_after_reference(*state, codes).samples != audio) {
                    throw std::runtime_error("primed decoder output changed after release");
                }
            }
            if (decoder.cached_graph_count() > 1) throw std::runtime_error("offline decoder retained more than one graph");
        }
    }
    // A stateful stream and primed decodes keep separate histories.
    const auto reference = make_codes(0, 23);
    const auto state = decoder.prime_reference(reference);
    std::vector<float> streamed[2];
    for (const bool interleave : {false, true}) {
        decoder.reset_stream();
        for (int64_t offset = 0; offset < 12; offset += 4) {
            const auto audio = decoder.decode_stream_chunk(make_codes(0, offset + 4), offset, 4);
            streamed[interleave].insert(streamed[interleave].end(), audio.samples.begin(), audio.samples.end());
            if (interleave) decoder.decode_after_reference(*state, make_codes(23, 2));
        }
    }
    if (streamed[0].empty() || streamed[0] != streamed[1]) {
        throw std::runtime_error("primed decoding changed a running stream");
    }
    bool rejected = false;
    try {
        decoder.prime_reference(make_codes(0, 300));
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    if (!rejected || decoder.can_prime_reference(300) || decoder.can_prime_reference(0)) {
        throw std::runtime_error("a reference of a whole chunk must not be primed");
    }
}

}  // namespace

// Integration test with real decoder weights and identical input codes. Request
// sampling is deliberately outside this test so decoder errors cannot be hidden
// by different autoregressive trajectories between offline and streaming modes.
int main(int argc, char ** argv) {
    const auto started = std::chrono::steady_clock::now();
    try {
        std::string model, text;
        bool native = false, quick = false, reference_only = false;
        auto conv_storage = engine::assets::TensorStorageType::F32;
        engine::core::BackendConfig backend;
        backend.threads = 8;
        engine::debug::LoggingConfig logging;
        for (int i = 1; i < argc; ++i) {
            const std::string arg(argv[i]);
            if (arg == "--model" && i + 1 < argc) model = argv[++i];
            else if (arg == "--text" && i + 1 < argc) text = argv[++i];
            else if (arg == "--native") native = true;
            else if (arg == "--quick") quick = true;
            else if (arg == "--reference-only") reference_only = true;
            else if (arg == "--threads" && i + 1 < argc) backend.threads = std::stoi(argv[++i]);
            else if (arg == "--conv-type" && i + 1 < argc) {
                const std::string value(argv[++i]);
                if (value == "f32") conv_storage = engine::assets::TensorStorageType::F32;
                else if (value == "f16") conv_storage = engine::assets::TensorStorageType::F16;
                else throw std::runtime_error("test conv type must be f32 or f16");
            }
            else if (arg == "--backend" && i + 1 < argc) {
                const std::string value(argv[++i]);
                if (value == "cuda") backend.type = engine::core::BackendType::Cuda;
                else if (value == "cpu") backend.type = engine::core::BackendType::Cpu;
                else if (value == "vulkan") backend.type = engine::core::BackendType::Vulkan;
                else throw std::runtime_error("test backend must be cpu, cuda or vulkan");
            } else if (arg == "--log" && i + 1 < argc) {
                logging.enabled = true;
                logging.file_path = argv[++i];
            } else throw std::runtime_error("unknown test argument: " + arg);
        }
        if (model.empty()) throw std::runtime_error("--model GGUF is required");
        engine::debug::configure_logging(logging);
        namespace qwen = engine::models::qwen3_tts;
        auto assets = qwen::load_qwen3_tts_assets(model);
        engine::core::ExecutionContext execution(backend);
        const auto storage = native ? engine::assets::TensorStorageType::Native : engine::assets::TensorStorageType::F32;
        constexpr size_t arena = 64 * 1024 * 1024;
        qwen::Qwen3SpeechCodes codes;
        codes.frames = 103;
        codes.code_groups = assets->config.speech_tokenizer.num_quantizers;
        const auto vocabulary = std::min(assets->config.speech_tokenizer.codebook_size,
                                         assets->config.speech_tokenizer.semantic_codebook_size);
        if (vocabulary <= 0) throw std::runtime_error("decoder has no codebook vocabulary");
        for (int64_t frame = 0; frame < codes.frames; ++frame) {
            for (int64_t group = 0; group < codes.code_groups; ++group) {
                codes.codes.push_back(static_cast<int32_t>((frame * 37 + group * 113) % vocabulary));
            }
        }
        if (!text.empty()) {
            if (assets->config.variant != qwen::Qwen3TTSVariant::CustomVoice) {
                throw std::runtime_error("--text requires CustomVoice weights");
            }
            qwen::Qwen3TextTokenizer tokenizer(assets);
            qwen::Qwen3TTSCustomVoicePromptBuilder prompt_builder(
                tokenizer, assets->config.talker.max_position_embeddings, assets->config.talker.max_position_embeddings);
            qwen::Qwen3TTSRequest request;
            request.text = text;
            request.language = "English";
            request.custom_voice = qwen::Qwen3CustomVoiceInput{"Aiden", ""};
            request.generation.seed = 42;
            request.generation.max_new_tokens = 256;
            qwen::Qwen3Talker talker(assets->config.talker);
            auto weights = talker.create_weights_runtime(
                assets, backend, arena, arena, arena,
                engine::assets::TensorStorageType::Native, qwen::Qwen3TTSPerfMode::Standard);
            auto step = talker.create_step_runtime(weights, assets->config.talker.max_position_embeddings, 256);
            codes = step->generate(prompt_builder.build_prefill(request), request.generation).generated_codes;
            if (codes.frames <= 23) throw std::runtime_error("test text generated too few speech frames");
        }
        engine::codecs::Qwen3SpeechTokenizerDecoderRuntime decoder(
            assets->speech_tokenizer_weights,
            engine::codecs::parse_qwen3_audio_tokenizer_decoder_config(assets->resources.parse_json("speech_tokenizer_config")),
            execution, arena, arena, storage, conv_storage, false, true);
        // Batch geometry changes floating point reduction order;
        // this bound catches state/reset/padding errors, not ULP drift.
        const double tolerance = backend.type == engine::core::BackendType::Cpu && !native && conv_storage == engine::assets::TensorStorageType::F32 ? 1.0e-4 : 0.02;
        // Q8_0 linears quantize activations and turn a last-bit difference into a much larger one: decode() of 299
        // and of 300 frames of the same codes differ by 0.026 relative RMSE and 0.27 peak over their common part.
        check_reference_state(decoder, codes.code_groups, vocabulary, native ? 0.5 : tolerance, native ? 0.05 : tolerance, quick);
        decoder.release_runtime_graphs();
        if (reference_only) {
            std::cout << "qwen3_tts_decoder_streaming_test reference state passed\n";
            return 0;
        }
        const auto reference = decoder.decode(codes);
        const size_t samples_per_frame = reference.samples.size() / static_cast<size_t>(codes.frames);
        if (samples_per_frame * codes.frames != reference.samples.size()) {
            throw std::runtime_error("offline decoder output is not frame aligned");
        }
        auto first = codes;
        first.frames = 4;
        first.codes.resize(first.frames * first.code_groups);
        const auto initial = decoder.decode_stream_chunk(first, 0, first.frames);
        if (decoder.cached_graph_count() < 2) throw std::runtime_error("missing offline or streaming graph");
        for (int i = 0; i < 2; ++i) {
            decoder.release_runtime_graphs();
            if (decoder.cached_graph_count() != 0) throw std::runtime_error("decoder graph retained after release");
        }
        if (decoder.decode(codes).samples != reference.samples ||
            decoder.decode_stream_chunk(first, 0, first.frames).samples != initial.samples) {
            throw std::runtime_error("decoder output changed after release and reprepare");
        }

        for (const bool with_reference : {false, true}) {
            for (const int64_t cap : {1, 4, 12}) {
                for (const bool grow : {false, true}) {
                    decoder.reset_stream();
                    std::vector<float> output;
                    const int64_t prefix = with_reference ? 23 : 0;
                    int64_t target = grow ? 1 : cap;
                    for (int64_t offset = prefix; offset < codes.frames;) {
                        const int64_t count = std::min(target, codes.frames - offset);
                        const int64_t context = std::min(offset, decoder.kLeftContextFrames);
                        qwen::Qwen3SpeechCodes window;
                        window.frames = context + count;
                        window.code_groups = codes.code_groups;
                        window.codes.assign(codes.codes.begin() + (offset - context) * codes.code_groups,
                                            codes.codes.begin() + (offset + count) * codes.code_groups);
                        auto audio = decoder.decode_stream_chunk(window, context, cap);
                        output.insert(output.end(), audio.samples.begin(), audio.samples.end());
                        offset += count;
                        if (grow) target = std::min(cap, target * 2);
                    }
                    const size_t skip = static_cast<size_t>(prefix) * samples_per_frame;
                    if (output.size() != reference.samples.size() - skip) {
                        throw std::runtime_error("stateful decoder output length differs from offline");
                    }
                    double squared = 0.0, reference_squared = 0.0, maximum = 0.0;
                    for (size_t i = 0; i < output.size(); ++i) {
                        if (!std::isfinite(output[i])) throw std::runtime_error("nonfinite stateful audio");
                        const double expected = reference.samples[i + skip];
                        const double error = output[i] - expected;
                        maximum = std::max(maximum, std::abs(error));
                        squared += error * error;
                        reference_squared += expected * expected;
                    }
                    const double relative = std::sqrt(squared / reference_squared);
                    engine::debug::trace_log_scalar("qwen3_tts.decoder_test.max_abs", maximum);
                    engine::debug::trace_log_scalar("qwen3_tts.decoder_test.relative_rmse", relative);
                    std::cout << "prefix=" << prefix << " cap=" << cap << " grow=" << grow
                              << " max_abs=" << maximum << " relative_rmse=" << relative << '\n';
                    if (!std::isfinite(relative) || maximum > tolerance || relative > tolerance) {
                        throw std::runtime_error("stateful decoder differs from offline beyond tolerance");
                    }
                }
            }
        }
        engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(started));
        std::cout << "qwen3_tts_decoder_streaming_test passed\n";
        return 0;
    } catch (const std::exception & error) {
        engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(started));
        std::cerr << error.what() << '\n';
        return 1;
    }
}
