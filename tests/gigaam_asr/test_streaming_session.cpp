// GigaAM-v4 streaming session test: the transcript and word timestamps of sample_16k.wav at 160 ms chunks must
// match the checkpoint's own GigaAMStreaming (PyTorch fp32, see README.md: python_reference.py
// --future-context-ms 160 --word-timestamps) and must not depend on how the audio is packetized or on its
// sample rate and channel count (the stream resamples like the offline path). On a longer input (three clips back
// to back, 42 s) the stream's word timestamps must agree with the offline chunked mode (same encoder, one
// long-form chunk) word for word, without drift (as the Parakeet window timestamp check, within two frames).
//
// Requires models/GigaAM-ASR-GGUF/gigaam-v4-rnnt-f16.gguf (see docs/models/gigaam_asr.md); without it the test
// SKIPs via SKIP_RETURN_CODE. Pass --model to use another file and --spec for a model spec directory.

#include "engine/framework/audio/resampling.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/runtime/model.h"
#include "engine/framework/runtime/registry.h"
#include "engine/framework/runtime/session.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef ENGINE_REPO_ROOT
#define ENGINE_REPO_ROOT "."
#endif

namespace {

constexpr int kExitSkip = 125;
const char * kExpectedText =
    "Some call me nature, others call me Mother Nature. I've been here for over 4.5 billion years. "
    "22 500 times longer than you.";
// First and last words of the reference (16 kHz samples; frames of 40 ms).
const engine::runtime::WordTimestamp kFirstWord{{15360, 16640}, "Some", 0.0f};
const engine::runtime::WordTimestamp kLastWord{{221440, 225151}, "you.", 0.0f};  // end clipped to the audio

std::string arg_value(int argc, char ** argv, const std::string & name, const std::string & fallback) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (argv[i] == name) return argv[i + 1];
    }
    return fallback;
}

struct StreamResult {
    std::string text;
    std::string deltas;
    std::vector<engine::runtime::WordTimestamp> words;
    std::vector<engine::runtime::SpeechSegment> segments;
};

StreamResult run_stream(engine::runtime::IStreamingVoiceTaskSession & session, const std::vector<float> & samples,
    int sample_rate, int channels, size_t packet_frames, const std::map<std::string, std::string> & extra = {}) {
    StreamResult out;
    session.set_stream_event_sink([&](const engine::runtime::StreamEvent & event) {
        if (event.partial_text) out.deltas += event.partial_text->text;
    });
    engine::runtime::TaskRequest request;
    request.options["return_timestamps"] = "true";
    for (const auto & [key, value] : extra) request.options[key] = value;
    session.start_stream(request);
    const size_t step = packet_frames * static_cast<size_t>(channels);
    for (size_t offset = 0; offset < samples.size(); offset += step) {
        const size_t count = std::min(step, samples.size() - offset);
        session.process_audio_chunk({sample_rate, channels, static_cast<int64_t>(offset / channels),
            std::vector<float>(samples.begin() + static_cast<std::ptrdiff_t>(offset),
                               samples.begin() + static_cast<std::ptrdiff_t>(offset + count))});
    }
    const auto result = session.finish_stream();
    session.set_stream_event_sink(nullptr);
    out.text = result.text_output ? result.text_output->text : "";
    out.words = result.word_timestamps;
    out.segments = result.speech_segments;
    return out;
}

bool same_word(const engine::runtime::WordTimestamp & a, const engine::runtime::WordTimestamp & b) {
    return a.word == b.word && a.span.start_sample == b.span.start_sample && a.span.end_sample == b.span.end_sample;
}

}  // namespace

int main(int argc, char ** argv) {
    const std::filesystem::path root(ENGINE_REPO_ROOT);
    const std::filesystem::path model_path =
        arg_value(argc, argv, "--model", (root / "models/GigaAM-ASR-GGUF/gigaam-v4-rnnt-f16.gguf").string());
    const std::string spec = arg_value(argc, argv, "--spec", "");
    if (!std::filesystem::exists(model_path)) {
        std::printf("SKIP: %s not found\n", model_path.string().c_str());
        return kExitSkip;
    }
    try {
        const auto wav = engine::audio::read_wav_f32(root / "assets/resources/sample_16k.wav");
        if (wav.sample_rate != 16000 || wav.channels != 1) throw std::runtime_error("sample_16k.wav must be 16 kHz mono");

        auto registry = engine::runtime::make_default_registry();
        engine::runtime::ModelLoadRequest load;
        load.model_path = model_path;
        load.family_hint = "gigaam_asr";
        if (!spec.empty()) load.model_spec_override = std::filesystem::path(spec);
        auto model = registry.load(load);
        engine::runtime::SessionOptions options;
        options.backend.type = engine::core::BackendType::Cpu;
        options.backend.threads = 4;
        options.options["gigaam_asr.future_context_ms"] = "160";
        auto session = model->create_task_session(
            {engine::runtime::VoiceTaskKind::Asr, engine::runtime::RunMode::Streaming}, options);
        auto * streaming = dynamic_cast<engine::runtime::IStreamingVoiceTaskSession *>(session.get());
        if (streaming == nullptr) throw std::runtime_error("gigaam_asr has no streaming session");
        engine::runtime::AudioBuffer contract{16000, 1, {}};
        session->prepare(engine::runtime::build_preparation_request(contract));

        int failures = 0;
        const auto check = [&](bool ok, const std::string & what) {
            if (!ok) {
                std::fprintf(stderr, "FAIL: %s\n", what.c_str());
                ++failures;
            }
        };
        // Packets of 7 ms, one chunk (160 ms), 1 s and the whole file in one call: the same stream.
        StreamResult first;
        for (const size_t packet : {112u, 2560u, 16000u, static_cast<unsigned>(wav.samples.size())}) {
            const auto result = run_stream(*streaming, wav.samples, 16000, 1, packet);
            const std::string label = "packet " + std::to_string(packet) + " samples";
            check(result.text == kExpectedText, label + ": text \"" + result.text + "\"");
            check(result.deltas == result.text, label + ": the deltas do not add up to the final text");
            check(result.words.size() == 23, label + ": " + std::to_string(result.words.size()) + " words");
            if (!result.words.empty()) {
                check(same_word(result.words.front(), kFirstWord) && same_word(result.words.back(), kLastWord),
                    label + ": first/last word timestamps");
            }
            if (packet == 112u) {
                first = result;
            } else {
                bool same = result.words.size() == first.words.size();
                for (size_t i = 0; same && i < first.words.size(); ++i) same = same_word(result.words[i], first.words[i]);
                check(same, label + ": words differ from 7 ms packets");
            }
        }
        // 48 kHz stereo: the stream resamples exactly as the offline linear resampler does, so it equals streaming
        // the resampled 16 kHz signal; word times come back in 48 kHz samples.
        const auto up = engine::audio::resample_mono_linear(wav.samples, 16000, 48000);
        std::vector<float> stereo;
        for (const float value : up) {
            stereo.push_back(value);
            stereo.push_back(value);
        }
        const auto down = engine::audio::resample_mono_linear(up, 48000, 16000);
        const auto expected = run_stream(*streaming, down, 16000, 1, 2560);
        const auto resampled = run_stream(*streaming, stereo, 48000, 2, 1501);
        check(resampled.text == expected.text, "48 kHz stereo: text \"" + resampled.text + "\"");
        bool scaled = resampled.words.size() == expected.words.size();
        for (size_t i = 0; scaled && i < expected.words.size(); ++i) {
            scaled = resampled.words[i].word == expected.words[i].word &&
                     resampled.words[i].span.start_sample == 3 * expected.words[i].span.start_sample;
        }
        check(scaled, "48 kHz stereo: word timestamps");
        // No drift on a longer stream: offline (chunked encoder, one 42 s chunk) against streaming.
        const auto other = engine::audio::read_wav_f32(
            root / "assets/asr_validation/librispeech/librispeech_test_clean_6930-75918-0001.wav");
        std::vector<float> joined = wav.samples;
        joined.insert(joined.end(), other.samples.begin(), other.samples.end());
        joined.insert(joined.end(), wav.samples.begin(), wav.samples.end());
        const auto streamed = run_stream(*streaming, joined, 16000, 1, 320);
        auto offline_options = options;
        auto offline_base = model->create_task_session(
            {engine::runtime::VoiceTaskKind::Asr, engine::runtime::RunMode::Offline}, offline_options);
        auto * offline = dynamic_cast<engine::runtime::IOfflineVoiceTaskSession *>(offline_base.get());
        engine::runtime::TaskRequest request;
        request.audio_input = engine::runtime::AudioBuffer{16000, 1, joined};
        request.options["return_timestamps"] = "true";
        request.options["audio_chunk_mode"] = "none";
        offline_base->prepare(engine::runtime::build_preparation_request(request));
        const auto full = offline->run(request);
        check(full.text_output && full.text_output->text == streamed.text, "42 s: offline chunked text differs from the stream");
        check(full.word_timestamps.size() == streamed.words.size() && !streamed.words.empty(), "42 s: word count");
        int64_t worst = 0;
        for (size_t i = 0; i < std::min(full.word_timestamps.size(), streamed.words.size()); ++i) {
            check(full.word_timestamps[i].word == streamed.words[i].word, "42 s: word " + std::to_string(i));
            worst = std::max<int64_t>(worst,
                std::llabs(full.word_timestamps[i].span.start_sample - streamed.words[i].span.start_sample));
        }
        check(worst <= 1280, "42 s: timestamp drift " + std::to_string(worst) + " samples");
        std::printf("42 s: %zu words, largest start difference stream vs offline %lld samples\n", streamed.words.size(),
            static_cast<long long>(worst));
        // endpoint_silence_ms is a request option: streams of one session may use different values (the endpoint VAD
        // session is rebuilt when it changes); the same value again gives the same result.
        const auto vad = root / "assets/framework/models/silero_vad/silero_vad_16k.safetensors";
        if (std::filesystem::exists(vad)) {
            auto vad_options = options;
            vad_options.options["gigaam_asr.vad_model_path"] = vad.string();
            auto vad_session = model->create_task_session(
                {engine::runtime::VoiceTaskKind::Asr, engine::runtime::RunMode::Streaming}, vad_options);
            auto * vad_streaming = dynamic_cast<engine::runtime::IStreamingVoiceTaskSession *>(vad_session.get());
            vad_session->prepare(engine::runtime::build_preparation_request(contract));
            std::vector<float> paused = wav.samples;
            paused.insert(paused.end(), 16000, 0.0f);
            paused.insert(paused.end(), wav.samples.begin(), wav.samples.end());
            const auto first = run_stream(*vad_streaming, paused, 16000, 1, 320, {{"endpoint_silence_ms", "300"}});
            const auto longer = run_stream(*vad_streaming, paused, 16000, 1, 320, {{"endpoint_silence_ms", "700"}});
            const auto again = run_stream(*vad_streaming, paused, 16000, 1, 320, {{"endpoint_silence_ms", "300"}});
            check(first.segments.size() >= 2 && longer.segments.size() >= 2, "endpoints: a 1 s pause ends a segment");
            bool same = again.text == first.text && again.segments.size() == first.segments.size();
            for (size_t i = 0; same && i < first.segments.size(); ++i) {
                same = again.segments[i].span.end_sample == first.segments[i].span.end_sample;
            }
            check(same, "endpoints: the same endpoint_silence_ms again gives the same segments");
            std::printf("endpoints: %zu segments at 300 ms, %zu at 700 ms, then 300 ms again\n", first.segments.size(),
                longer.segments.size());
        }
        if (failures == 0) std::printf("gigaam_asr streaming session test passed\n");
        return failures == 0 ? 0 : 1;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
