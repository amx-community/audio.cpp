#include "engine/models/gigaam_asr/model.h"

#include "engine/framework/assets/bundled_assets.h"
#include "engine/framework/audio/chunking.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/streaming_resampler.h"
#include "engine/framework/io/filesystem.h"
#include "engine/framework/io/json.h"
#include "engine/framework/io/text.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/registry.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include "engine/framework/runtime/streaming_asr_session.h"

#include <algorithm>
#include <cmath>
#include <future>
#include <numeric>
#include <stdexcept>

namespace engine::models::gigaam_asr {
namespace {

// The VAD for audio_chunk_mode=vad and for the streaming endpoint: gigaam_asr.vad_model_path, by default the
// bundled Silero VAD, looked up in the working directory and then beside the library like the other families' default.
std::filesystem::path vad_model_path(const runtime::SessionOptions & options) {
    const std::filesystem::path bundled = std::filesystem::path("assets") / "framework" / "models" / "silero_vad";
    const auto path = runtime::find_option(options.options, {"gigaam_asr.vad_model_path", "vad_model_path"});
    if (!path || std::filesystem::path(*path) == bundled) {
        return engine::assets::resolve_bundled_asset(bundled);
    }
    return *path;
}

bool vad_model_exists(const std::filesystem::path & path) {
    return io::is_existing_directory(path) || io::is_existing_file(path);
}

class GigaAMSession : public runtime::RuntimeSessionBase,
                            public runtime::IOfflineVoiceTaskSession,
                            public runtime::StreamingAsrSessionBase {
public:
    GigaAMSession(const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                  std::shared_ptr<const GigaAMAssets> assets, std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), mode_(task.mode), assets_(std::move(assets)), contract_(std::move(contract)) {
        auto validation_options = options;
        validation_options.options.erase("gigaam_asr.vad_model_path");
        runtime::validate_spec_backed_session_options(validation_options, *contract_, "gigaam_asr", "GigaAM ASR");
        if (task.task != runtime::VoiceTaskKind::Asr ||
            (task.mode != runtime::RunMode::Offline && task.mode != runtime::RunMode::Streaming)) {
            throw std::runtime_error("GigaAM requires an offline or streaming ASR session");
        }
        if (task.mode == runtime::RunMode::Streaming) {
            // Streaming: GigaAM-v4 dual-mode checkpoints; the default future context is the largest one, like
            // modeling_gigaam.GigaAMStreaming.
            if (assets_->stream_contexts.empty()) {
                throw std::runtime_error("GigaAM streaming requires a Zapformer checkpoint with streaming contexts");
            }
            int64_t ms = 0;
            for (const auto & c : assets_->stream_contexts) ms = std::max(ms, c.future_context_ms);
            if (const auto option = runtime::find_option(options.options, {"gigaam_asr.future_context_ms", "future_context_ms"})) {
                ms = std::stoll(*option);
            }
            stream_context_ = assets_->stream_context(ms);
        } else if (const auto option =
                       runtime::find_option(options.options, {"gigaam_asr.future_context_ms", "future_context_ms"})) {
            // Offline with a future context: the whole input through the chunked (streaming) encoder, as
            // GigaAMDualASR.transcribe(future_context_ms=...) does; without the option, full context.
            stream_context_ = assets_->stream_context(std::stoll(*option));
            offline_chunked_ = true;
        }
        const auto type = assets::parse_tensor_storage_type(
            runtime::find_option(options.options, {"gigaam_asr.weight_type", "weight_type"}).value_or("native"));
        const auto head = runtime::find_option(options.options, {"gigaam_asr.head", "head"}).value_or("e2e");
        if (head == "both") {
            // Zapformer: e2e as the transcript, the other heads from the same encoder pass in custom_schema_output.
            if (!assets_->zapformer || assets_->heads.size() < 2) {
                throw std::runtime_error("GigaAM head=both needs a checkpoint with several heads (Zapformer)");
            }
            head_ = assets_->head_index("e2e");
            for (size_t i = 0; i < assets_->heads.size(); ++i) {
                if (i != head_) extra_heads_.push_back(i);
            }
        } else {
            head_ = assets_->head_index(head);
        }
        weights_ = load_gigaam_weights(*assets_, execution_context(), type, head_, extra_heads_);
        runtime_ = std::make_unique<GigaAMRuntime>(*assets_, *weights_, execution_context());
    }

    std::string family() const override { return "gigaam_asr"; }
    runtime::VoiceTaskKind task_kind() const override { return runtime::VoiceTaskKind::Asr; }
    runtime::RunMode run_mode() const override { return mode_; }
    runtime::StreamingPolicy streaming_policy() const override {
        runtime::StreamingPolicy policy;
        policy.input = runtime::StreamingInputKind::AudioChunks;
        policy.output = runtime::StreamingOutputKind::FinalResult;
        // 20 ms packets: an encoder chunk is complete 10 ms (the STFT window past its last hop) after its own
        // audio, so packets of a whole chunk would hold every chunk back until the next packet arrives.
        policy.preferred_audio_chunk_samples = 320;
        policy.preferred_audio_chunk_seconds = 0.02;
        return policy;
    }
    void prepare(const runtime::SessionPreparationRequest & request) override {
        runtime::validate_spec_backed_request_options(request.options, *contract_, "GigaAM ASR");
        mark_prepared();
    }
    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        const auto start = std::chrono::steady_clock::now();
        auto row = plan(request);
        const auto extract_chunk = [&](size_t index) {
            return extract(row, index);
        };
        std::future<std::pair<audio::AudioTensor, double>> pending;
        const bool prefetch = execution_context().backend_type() != core::BackendType::Cpu;
        double frontend_ms = 0.0;
        double encoder_ms = 0.0;
        double inference_ms = 0.0;
        for (size_t index = 0; index < row.chunks.size(); ++index) {
            auto prepared = pending.valid() ? pending.get() : extract_chunk(index);
            // Keep at most one next-chunk frontend result while the GPU runs.
            if (prefetch && index + 1 < row.chunks.size()) {
                pending = std::async(std::launch::async, extract_chunk, index + 1);
            }
            frontend_ms += prepared.second;
            const auto & features = prepared.first;
            const auto decoded = offline_chunked_ ? transcribe_chunked(features, row.timestamps, row.language)
                                                  : runtime_->transcribe(features, row.timestamps, row.language);
            encoder_ms += decoded.encoder_ms;
            inference_ms += decoded.inference_ms;
            append(row, index, decoded);
        }
        debug::timing_log_scalar("gigaam_asr.frontend_ms", frontend_ms);
        debug::timing_log_scalar("gigaam_asr.encoder_ms", encoder_ms);
        debug::timing_log_scalar("gigaam_asr.inference_ms", inference_ms);
        attach_extra_heads(row.result, row.extra_texts, row.extra_words, row.timestamps);
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(start));
        return std::move(row.result);
    }

protected:
    struct Utterance {
        std::vector<float> mono;
        std::vector<runtime::TimeSpan> chunks;
        std::vector<float> language;
        bool timestamps;
        bool vad;
        double sample_ratio;
        runtime::TaskResult result;
        std::vector<std::string> extra_texts;  // head=both: the other heads, in extra_heads_ order
        std::vector<std::vector<runtime::WordTimestamp>> extra_words;
    };

    Utterance plan(const runtime::TaskRequest & request) {
        require_prepared("GigaAM run");
        if (mode_ != runtime::RunMode::Offline) {
            throw std::runtime_error("GigaAM run() requires an offline session; stream with process_audio_chunk");
        }
        runtime::validate_spec_backed_request_options(request.options, *contract_, "GigaAM ASR");
        if (!request.audio_input) {
            throw std::runtime_error("GigaAM requires audio input");
        }
        auto language = assets_->language_embedding(runtime::find_option(request.options, {"language"}).value_or(""));
        const auto & audio_input = *request.audio_input;
        const bool timestamps = runtime::parse_bool_option(
            runtime::find_option(request.options, {"return_timestamps"}).value_or("false"), "return_timestamps");
        token_timestamps_ = parse_timestamp_unit(request);
        runtime_->set_hotwords(hotwords_for(request));
        beam_size_ = parse_beam_size(request);
        runtime_->set_beam_size(beam_size_);
        auto mono = audio::convert_interleaved_audio_to_mono_linear_resampled(
            audio_input.samples, audio_input.sample_rate, audio_input.channels, 16000);
        const auto mode = audio::parse_audio_chunk_mode(request.options);
        // Zapformer (v4, Multilingual-v2) long-form segments are up to 30 s (modeling_gigaam LONGFORM_THRESHOLD);
        // v3 and Multilingual keep 25 s.
        const float max_seconds = assets_->zapformer ? 30.0f : 25.0f;
        const float seconds = audio::parse_audio_chunk_seconds_override(request.options).value_or(max_seconds);
        if (!std::isfinite(seconds) || seconds < 0.02f || seconds > max_seconds) {
            throw runtime::InvalidRequestError("GigaAM audio_chunk_duration_sec must be between 0.02 and " +
                std::to_string(static_cast<int>(max_seconds)));
        }
        const auto chunk_samples = static_cast<int64_t>(seconds * 16000);
        // vad (opt-in): chunks at the VAD's speech segments, so music or background noise that GigaAM-v4 would turn into
        // a short word such as "Да." or "Okay." is not transcribed; speech the VAD misses (very quiet) is lost too.
        const bool vad = mode == audio::AudioChunkMode::Vad;
        std::vector<runtime::TimeSpan> chunks;
        if (mode == audio::AudioChunkMode::Auto || mode == audio::AudioChunkMode::QuietEnergy) {
            chunks = audio::plan_quiet_energy_audio_chunks(
                mono, {chunk_samples, std::min<int64_t>(80000, chunk_samples / 2), 1600});
        } else if (vad && vad_session().family() == "gigaam_vad") {
            // GigaAM's own VAD: transcribe_longform's segments (pauses up to 0.7 s merged, 0.2 s padding, long speech
            // cut at its least likely frame, at most audio_chunk_duration_sec), scored on the 16 kHz mono audio.
            runtime::TaskRequest vad_request;
            vad_request.audio_input = runtime::AudioBuffer{16000, 1, mono};
            vad_request.options["segmentation"] = "longform";
            // The long-form segmentation needs a limit of at least 1 s (it merges pauses up to 0.7 s); shorter
            // audio_chunk_duration_sec values cut its segments into pieces of that length here.
            vad_request.options["max_segment_duration_sec"] = std::to_string(std::max(seconds, 1.0f));
            vad_session().prepare(runtime::build_preparation_request(vad_request));
            for (const auto & segment : vad_session().run(vad_request).speech_segments) {
                for (int64_t at = segment.span.start_sample; at < segment.span.end_sample; at += chunk_samples) {
                    chunks.push_back({at, std::min(at + chunk_samples, segment.span.end_sample)});
                }
            }
            keep_quiet_edges(chunks, static_cast<int64_t>(mono.size()), chunk_samples);
        } else if (vad) {
            // GigaAM-v4 follows transcribe_longform: merge pauses up to 0.7 s, pad 0.2 s; v3 keeps 0.5 s / 0.25 s.
            const int rate = audio_input.sample_rate;
            const audio::VadAudioChunkOptions vad_options = assets_->zapformer
                ? audio::VadAudioChunkOptions{static_cast<int64_t>(seconds * rate), rate * 7 / 10, rate / 5}
                : audio::VadAudioChunkOptions{static_cast<int64_t>(seconds * rate), rate / 2, rate / 4};
            const auto spans = audio::plan_vad_audio_chunks(audio_input, vad_session(), vad_options);
            const double ratio = 16000.0 / audio_input.sample_rate;
            for (const auto & span : spans) {
                chunks.push_back({std::llround(span.start_sample * ratio), std::llround(span.end_sample * ratio)});
            }
            keep_quiet_edges(chunks, static_cast<int64_t>(mono.size()), chunk_samples);
        } else if (mode == audio::AudioChunkMode::Fixed || mode == audio::AudioChunkMode::None) {
            const int64_t size =
                mode == audio::AudioChunkMode::None ? static_cast<int64_t>(mono.size()) : chunk_samples;
            for (const auto & c : audio::plan_audio_chunks(static_cast<int64_t>(mono.size()), {size, size})) {
                chunks.push_back({c.copy_start_sample, c.copy_start_sample + c.valid_samples});
            }
        } else {
            throw std::runtime_error("GigaAM supports auto, fixed, quiet_energy, vad, and none audio chunking");
        }
        audio::attach_short_audio_chunks(chunks, kAnalysisWindowSamples, kMaxChunkSamples);
        runtime::TaskResult result;
        result.text_output = runtime::Transcript{"", ""};
        debug::trace_log_scalar("gigaam_asr.audio_chunk_count", static_cast<int64_t>(chunks.size()));
        Utterance row{std::move(mono), std::move(chunks), std::move(language), timestamps, vad,
                      static_cast<double>(audio_input.sample_rate) / 16000.0, std::move(result),
                      std::vector<std::string>(extra_heads_.size()),
                      std::vector<std::vector<runtime::WordTimestamp>>(extra_heads_.size())};
        return row;
    }

    std::pair<audio::AudioTensor, double> extract(const Utterance & row, size_t index) {
        const auto & span = row.chunks[index];
        const std::vector<float> samples(row.mono.begin() + span.start_sample, row.mono.begin() + span.end_sample);
        const auto frontend_start = std::chrono::steady_clock::now();
        auto features = assets_->frontend->extract(samples, static_cast<size_t>(options().backend.threads));
        return {std::move(features), debug::elapsed_ms(frontend_start)};
    }

    void append(Utterance & row, size_t index, const GigaAMDecodedTokens & decoded) {
        auto & result = row.result;
        const auto & span = row.chunks[index];
        const auto sample_ratio = row.sample_ratio;
        const auto text = assets_->decode(decoded.ids, head_);
        if (!result.text_output->text.empty() && !text.empty()) {
            result.text_output->text += ' ';
        }
        result.text_output->text += text;
        if (row.chunks.size() > 1 || row.vad) {
            result.speech_segments.push_back(
                {{std::llround(span.start_sample * sample_ratio), std::llround(span.end_sample * sample_ratio)},
                 0.0f,
                 text});
        }
        const double frame_samples = static_cast<double>(span.end_sample - span.start_sample) / decoded.encoder_frames;
        if (row.timestamps) {
            append_words(decoded.ids, decoded.frames, decoded.ids.size(), static_cast<double>(span.start_sample),
                frame_samples, sample_ratio, result.word_timestamps, head_, decoded.probs);
        }
        for (size_t i = 0; i < extra_heads_.size(); ++i) {
            const auto & part = decoded.extra_heads.at(i);
            const auto extra = assets_->decode(part.ids, extra_heads_[i]);
            if (!row.extra_texts[i].empty() && !extra.empty()) row.extra_texts[i] += ' ';
            row.extra_texts[i] += extra;
            if (row.timestamps) {
                append_words(part.ids, part.frames, part.ids.size(), static_cast<double>(span.start_sample),
                    frame_samples, sample_ratio, row.extra_words[i], extra_heads_[i], part.probs);
            }
        }
    }

    std::vector<runtime::TaskResult> run_packed(const std::vector<runtime::TaskRequest> & requests) {
        if (requests.empty() || requests.size() > 8) {
            throw std::runtime_error("GigaAM requires 1 to 8 offline requests per batch");
        }
        const auto own_decoder_state = [&](const runtime::TaskRequest & request) {
            return hotwords_for(request) != nullptr || parse_timestamp_unit(request) != parse_timestamp_unit(requests[0]) ||
                   parse_beam_size(request) != parse_beam_size(requests[0]);
        };
        if (offline_chunked_ || std::any_of(requests.begin(), requests.end(), own_decoder_state)) {
            // The chunked (streaming) encoder keeps one stream state, and hotwords, the timestamp unit and the beam
            // size are set per session: decode such requests one by one.
            std::vector<runtime::TaskResult> results;
            for (const auto & request : requests) results.push_back(run(request));
            return results;
        }
        std::vector<Utterance> rows;
        size_t rounds = 0;
        for (const auto & request : requests) {
            rows.push_back(plan(request));
            rounds = std::max(rounds, rows.back().chunks.size());
        }
        for (size_t index = 0; index < rounds; ++index) {
            std::vector<audio::AudioTensor> features;
            features.reserve(rows.size());
            std::vector<GigaAMBatchRow> batch;
            for (const auto & row : rows) {
                if (index >= row.chunks.size()) continue;
                features.push_back(extract(row, index).first);
                batch.push_back({features.back(), row.timestamps, row.language});
            }
            const auto decoded = runtime_->transcribe_batch(batch);
            size_t i = 0;
            for (auto & row : rows) {
                if (index < row.chunks.size()) append(row, index, decoded.at(i++));
            }
        }
        std::vector<runtime::TaskResult> results;
        for (auto & row : rows) {
            attach_extra_heads(row.result, row.extra_texts, row.extra_words, row.timestamps);
            results.push_back(std::move(row.result));
        }
        return results;
    }

    // Streaming (modeling_gigaam.GigaAMStreaming): audio -> 16 kHz mono -> log-mel frames as soon as a full STFT window
    // is available -> one encoder chunk per 4 * chunk mel frames -> greedy RNN-T with a state kept across chunks.
    // With endpoint_silence_ms and a streaming VAD, a pause of that length ends the segment like GigaAMStreaming.flush()
    // (the rest of the chunk is decoded at once) and the next speech starts a fresh stream.
    void begin_stream(const runtime::TaskRequest & request) override {
        require_prepared("GigaAM start_stream");
        runtime::validate_spec_backed_request_options(request.options, *contract_, "GigaAM ASR");
        stream_language_ = assets_->language_embedding(runtime::find_option(request.options, {"language"}).value_or(""));
        stream_timestamps_ = runtime::parse_bool_option(
            runtime::find_option(request.options, {"return_timestamps"}).value_or("false"), "return_timestamps");
        token_timestamps_ = parse_timestamp_unit(request);
        runtime_->set_hotwords(hotwords_for(request));
        if (parse_beam_size(request) > 1) {
            throw std::runtime_error("GigaAM beam_size applies to offline decoding; streaming decodes greedily");
        }
        runtime_->set_beam_size(1);
        const auto endpoint = runtime::find_option(request.options, {"endpoint_silence_ms"});
        stream_endpoint_ms_ = endpoint ? std::stoll(*endpoint) : 0;
        if (stream_endpoint_ms_ < 0) {
            throw runtime::InvalidRequestError("GigaAM endpoint_silence_ms must not be negative");
        }
        if (stream_endpoint_ms_ > 0) {
            start_stream_vad();
        }
        runtime_->stream_begin(stream_context_.encoder, stream_language_);
    }

    void reset_stream_state() override {
        stream_samples_.clear();
        stream_mel_.clear();
        stream_ids_.clear();
        stream_frames_.clear();
        stream_probs_.clear();
        stream_chunk_ms_.clear();
        stream_committed_text_.clear();
        stream_committed_words_.clear();
        stream_vad_pending_.clear();
        stream_speech_segments_.clear();
        stream_extra_.clear();
        stream_extra_text_.assign(extra_heads_.size(), "");
        stream_extra_words_.assign(extra_heads_.size(), {});
        stream_endpoint_ms_ = 0;
        stream_resampler_.reset();
        stream_source_rate_ = 0;
        stream_source_channels_ = 0;
        stream_received_ = 0;
        stream_source_frames_ = 0;
        stream_segment_start_ = 0;
        stream_vad_samples_ = 0;
        stream_segments_ = 0;
        stream_frontend_ms_ = 0.0;
    }

    void consume_audio(const runtime::AudioChunk & chunk) override {
        if (chunk.sample_rate <= 0 || chunk.channels <= 0 ||
            chunk.samples.size() % static_cast<size_t>(chunk.channels) != 0) {
            throw std::runtime_error("GigaAM streaming audio chunk has an invalid format");
        }
        if (stream_source_rate_ == 0) {
            stream_source_rate_ = chunk.sample_rate;
            stream_source_channels_ = chunk.channels;
            // Linear resampling, sample for sample the offline path (convert_interleaved_audio_to_mono_linear_resampled).
            stream_resampler_ = std::make_unique<audio::StreamingLinearResampler>(chunk.sample_rate, 16000);
        } else if (chunk.sample_rate != stream_source_rate_ || chunk.channels != stream_source_channels_) {
            throw std::runtime_error("GigaAM streaming audio format cannot change within a stream");
        }
        stream_source_frames_ += static_cast<int64_t>(chunk.samples.size()) / chunk.channels;
        feed(stream_resampler_->process(audio::mixdown_interleaved_to_mono_average(chunk.samples, chunk.channels)),
            false);
    }

    void complete_stream(runtime::TaskResult & result) override {
        if (stream_resampler_) {
            feed(stream_resampler_->process({}, true), true);
        }
        stream_features();
        stream_encode(true);
        runtime::AsrStreamMetadata metadata;
        metadata.is_final = true;
        if (stream_endpoint_ms_ > 0) {
            close_segment(metadata, assets_->decode(stream_ids_, head_), stream_received_);
        }
        publish_stream(true, std::move(metadata));
        result.speech_segments = stream_speech_segments_;
        commit_extra_heads();
        attach_extra_heads(result, stream_extra_text_, stream_extra_words_, stream_timestamps_);
        auto times = stream_chunk_ms_;
        std::sort(times.begin(), times.end());
        const auto quantile = [&](double q) {
            return times.empty() ? 0.0 : times[std::min(times.size() - 1, static_cast<size_t>(q * times.size()))];
        };
        debug::timing_log_scalar("gigaam_asr.stream.future_context_ms", stream_context_.future_context_ms);
        debug::timing_log_scalar("gigaam_asr.stream.chunks", static_cast<int64_t>(times.size()));
        debug::timing_log_scalar("gigaam_asr.stream.segments", stream_segments_ + 1);
        debug::timing_log_scalar("gigaam_asr.stream.frontend_ms", stream_frontend_ms_);
        debug::timing_log_scalar("gigaam_asr.stream.chunk_ms_total", std::accumulate(times.begin(), times.end(), 0.0));
        debug::timing_log_scalar("gigaam_asr.stream.chunk_ms_p50", quantile(0.5));
        debug::timing_log_scalar("gigaam_asr.stream.chunk_ms_p95", quantile(0.95));
        debug::timing_log_scalar("gigaam_asr.stream.chunk_ms_max", times.empty() ? 0.0 : times.back());
        debug::timing_log_scalar("gigaam_asr.stream.audio_ms", static_cast<double>(stream_received_) / 16.0);
    }

private:
    // 16 kHz mono samples into the frontend (and the endpoint VAD); `last` marks the resampler's tail.
    void feed(const std::vector<float> & mono, bool last) {
        size_t offset = 0;
        while (offset < mono.size()) {
            // Up to the next VAD window boundary, so an endpoint cuts the stream exactly where the VAD saw the pause.
            size_t count = mono.size() - offset;
            if (stream_endpoint_ms_ > 0) {
                count = std::min(count, kVadWindow - stream_vad_pending_.size());
            }
            stream_samples_.insert(stream_samples_.end(), mono.begin() + static_cast<std::ptrdiff_t>(offset),
                mono.begin() + static_cast<std::ptrdiff_t>(offset + count));
            stream_received_ += static_cast<int64_t>(count);
            bool endpoint = false;
            if (stream_endpoint_ms_ > 0) {
                stream_vad_pending_.insert(stream_vad_pending_.end(), mono.begin() + static_cast<std::ptrdiff_t>(offset),
                    mono.begin() + static_cast<std::ptrdiff_t>(offset + count));
                if (stream_vad_pending_.size() == kVadWindow) {
                    endpoint = vad_window();
                }
            }
            offset += count;
            if (endpoint) {
                end_segment();
            }
        }
        if (!last) {
            stream_features();
            if (stream_encode(false)) {
                publish_stream(false, {});
            }
        }
    }

    // One 32 ms window through the streaming VAD; true at the end of speech.
    bool vad_window() {
        runtime::AudioChunk window;
        window.sample_rate = 16000;
        window.channels = 1;
        window.start_sample = stream_vad_samples_;
        window.samples = std::move(stream_vad_pending_);
        stream_vad_pending_.clear();
        stream_vad_samples_ += static_cast<int64_t>(kVadWindow);
        const auto event = stream_vad_->process_audio_chunk(window);
        bool end = false;
        runtime::AsrStreamMetadata metadata;
        for (const auto & activity : event.voice_activity) {
            if (activity.kind == runtime::VoiceActivityEvent::Kind::SpeechStart) {
                auto start = activity;
                start.sample = to_input_samples(activity.sample);
                metadata.voice_activity.push_back(start);
            } else {
                end = true;  // SpeechEnd or a closed SpeechSegment
            }
        }
        if (!metadata.voice_activity.empty()) {
            publish_metadata(std::move(metadata));
        }
        return end;
    }

    int64_t to_input_samples(int64_t samples_16k) const {
        return std::llround(static_cast<double>(samples_16k) * stream_source_rate_ / 16000.0);
    }

    // The segment that just ended, as kroko_asr reports endpoints: a SpeechSegment activity event and an entry
    // of the final result's speech_segments, both in input samples. Segments without text are not reported.
    void close_segment(runtime::AsrStreamMetadata & metadata, const std::string & text, int64_t end_16k) {
        if (text.empty()) {
            return;
        }
        runtime::SpeechSegment segment{{to_input_samples(stream_segment_start_), to_input_samples(end_16k)}, 0.0f, text};
        stream_speech_segments_.push_back(segment);
        runtime::VoiceActivityEvent activity;
        activity.kind = runtime::VoiceActivityEvent::Kind::SpeechSegment;
        activity.sample = segment.span.end_sample;
        activity.segment = segment;
        metadata.voice_activity.push_back(std::move(activity));
    }

    // Endpoint: decode the rest of the segment as GigaAMStreaming.flush() would, keep its text and words, and start
    // a fresh encoder and decoder state for the audio that follows.
    void end_segment() {
        stream_features();
        stream_encode(true);
        const auto text = assets_->decode(stream_ids_, head_);
        if (!text.empty()) {
            if (!stream_committed_text_.empty()) stream_committed_text_ += ' ';
            stream_committed_text_ += text;
        }
        if (stream_timestamps_) {
            const size_t first = stream_committed_words_.size();
            append_stream_words(stream_ids_.size(), stream_committed_words_);
            if (stream_committed_words_.size() > first) {  // as the final result: the last word ends with the audio
                auto & end = stream_committed_words_.back().span.end_sample;
                end = std::min<int64_t>(end, std::llround(static_cast<double>(stream_received_) * stream_source_rate_ / 16000.0));
            }
        }
        commit_extra_heads();
        stream_samples_.clear();  // less than one STFT window, dropped by flush() as well
        stream_mel_.clear();
        stream_ids_.clear();
        stream_frames_.clear();
        stream_probs_.clear();
        runtime::AsrStreamMetadata metadata;
        close_segment(metadata, text, stream_received_);
        publish_stream(false, std::move(metadata));
        stream_segment_start_ = stream_received_;
        ++stream_segments_;
        debug::trace_log_scalar("gigaam_asr.stream.endpoint_sample", stream_received_);
        runtime_->stream_begin(stream_context_.encoder, stream_language_);
    }

    void start_stream_vad() {
        const auto path = vad_model_path(options());
        if (!vad_model_exists(path)) {
            throw std::runtime_error("GigaAM endpoint_silence_ms needs a streaming VAD model, and there is none at " +
                                     path.string() + ": set gigaam_asr.vad_model_path (e.g. to the Silero VAD in "
                                     "assets/framework/models/silero_vad of the audio.cpp source tree)");
        }
        if (!stream_vad_model_) {
            runtime::ModelLoadRequest load;
            load.model_path = path;
            stream_vad_model_ = runtime::load_vad_model(load);
        }
        // endpoint_silence_ms is a request option: a stream with another value gets a VAD session with that silence
        // (the VAD model stays loaded).
        if (!stream_vad_ || stream_vad_endpoint_ms_ != stream_endpoint_ms_) {
            stream_vad_ = nullptr;
            stream_vad_session_.reset();
            runtime::SessionOptions vad_options{options().backend, {}, {}};
            vad_options.options["min_silence_duration_ms"] = std::to_string(stream_endpoint_ms_);
            stream_vad_session_ = stream_vad_model_->create_task_session(
                {runtime::VoiceTaskKind::Vad, runtime::RunMode::Streaming}, vad_options);
            stream_vad_ = dynamic_cast<runtime::IStreamingVoiceTaskSession *>(stream_vad_session_.get());
            if (stream_vad_ == nullptr) {
                throw std::runtime_error("GigaAM endpoint VAD model must provide a streaming VAD session");
            }
            runtime::AudioBuffer contract;
            contract.sample_rate = 16000;
            contract.channels = 1;
            stream_vad_session_->prepare(runtime::build_preparation_request(contract));
            stream_vad_endpoint_ms_ = stream_endpoint_ms_;
        }
        stream_vad_->reset();
    }

    // Mel frames for every complete STFT window (center = false); keep the samples of the next window.
    void stream_features() {
        const auto & stft = assets_->frontend->config();
        const auto available = static_cast<int64_t>(stream_samples_.size());
        if (available < stft.n_fft) {
            return;
        }
        const int64_t frames = (available - stft.n_fft) / stft.hop_length + 1;
        const auto started = std::chrono::steady_clock::now();
        const std::vector<float> window(stream_samples_.begin(),
            stream_samples_.begin() + (frames - 1) * stft.hop_length + stft.n_fft);
        const auto mel = assets_->frontend->extract(window, 1);
        const int64_t mels = mel.shape.at(1);
        const size_t base = stream_mel_.size();
        stream_mel_.resize(base + static_cast<size_t>(frames * mels));
        for (int64_t t = 0; t < frames; ++t) {
            for (int64_t m = 0; m < mels; ++m) {
                stream_mel_[base + static_cast<size_t>(t * mels + m)] = mel.values[static_cast<size_t>(m * frames + t)];
            }
        }
        stream_samples_.erase(stream_samples_.begin(), stream_samples_.begin() + frames * stft.hop_length);
        stream_frontend_ms_ += debug::elapsed_ms(started);
    }

    // Runs every complete chunk, and on `final` the rest. Returns whether new encoder frames were decoded.
    bool stream_encode(bool final) {
        const int64_t mels = assets_->zapformer_encoder.features;
        const int64_t size = 4 * stream_context_.encoder.chunk;
        bool decoded = false;
        size_t offset = 0;
        while (true) {
            const int64_t pending = static_cast<int64_t>(stream_mel_.size() - offset) / mels;
            if (pending == 0 || (pending < size && !final)) {
                break;
            }
            const int64_t frames = std::min(pending, size);
            const auto result = runtime_->stream_chunk(stream_mel_.data() + offset, frames, stream_timestamps_);
            stream_chunk_ms_.push_back(result.inference_ms);
            debug::trace_log_scalar("gigaam_asr.stream.chunk_ms", result.inference_ms);
            stream_ids_.insert(stream_ids_.end(), result.ids.begin(), result.ids.end());
            stream_extra_.resize(result.extra_heads.size());
            for (size_t i = 0; i < result.extra_heads.size(); ++i) {
                stream_extra_[i].ids.insert(stream_extra_[i].ids.end(), result.extra_heads[i].ids.begin(),
                    result.extra_heads[i].ids.end());
                stream_extra_[i].frames.insert(stream_extra_[i].frames.end(), result.extra_heads[i].frames.begin(),
                    result.extra_heads[i].frames.end());
                stream_extra_[i].probs.insert(stream_extra_[i].probs.end(), result.extra_heads[i].probs.begin(),
                    result.extra_heads[i].probs.end());
            }
            stream_frames_.insert(stream_frames_.end(), result.frames.begin(), result.frames.end());
            stream_probs_.insert(stream_probs_.end(), result.probs.begin(), result.probs.end());
            offset += static_cast<size_t>(frames * mels);
            decoded = true;
        }
        stream_mel_.erase(stream_mel_.begin(), stream_mel_.begin() + static_cast<std::ptrdiff_t>(offset));
        return decoded;
    }

    // The other heads of head=both: the current segment's tokens into the committed text and words.
    void commit_extra_heads() {
        for (size_t i = 0; i < stream_extra_.size() && i < extra_heads_.size(); ++i) {
            const auto text = assets_->decode(stream_extra_[i].ids, extra_heads_[i]);
            if (!stream_extra_text_[i].empty() && !text.empty()) stream_extra_text_[i] += ' ';
            stream_extra_text_[i] += text;
            if (stream_timestamps_) {
                const double frame = 4.0 * static_cast<double>(assets_->frontend->config().hop_length);
                append_words(stream_extra_[i].ids, stream_extra_[i].frames, stream_extra_[i].ids.size(),
                    static_cast<double>(stream_segment_start_), frame,
                    static_cast<double>(stream_source_rate_) / 16000.0, stream_extra_words_[i], extra_heads_[i],
                    stream_extra_[i].probs);
            }
            stream_extra_[i] = {};
        }
    }

    // head=both: {"heads": {"<name>": {"text": ..., "words": [...]}}} for the heads beside the transcript's own.
    void attach_extra_heads(runtime::TaskResult & result, const std::vector<std::string> & texts,
        const std::vector<std::vector<runtime::WordTimestamp>> & words, bool timestamps) const {
        if (extra_heads_.empty()) {
            return;
        }
        namespace json = io::json;
        json::Value::Object heads;
        for (size_t i = 0; i < extra_heads_.size(); ++i) {
            json::Value::Object head;
            head.emplace("text", json::Value::make_string(i < texts.size() ? texts[i] : ""));
            if (timestamps && i < words.size()) {
                json::Value::Array list;
                for (const auto & word : words[i]) {
                    json::Value::Object item;
                    item.emplace("word", json::Value::make_string(word.word));
                    item.emplace("start_sample", json::Value::make_number(static_cast<double>(word.span.start_sample)));
                    item.emplace("end_sample", json::Value::make_number(static_cast<double>(word.span.end_sample)));
                    item.emplace("confidence", json::Value::make_number(word.confidence));
                    list.push_back(json::Value::make_object(std::move(item)));
                }
                head.emplace("words", json::Value::make_array(std::move(list)));
            }
            heads.emplace(assets_->heads[extra_heads_[i]].name, json::Value::make_object(std::move(head)));
        }
        json::Value::Object data;
        data.emplace("transcript_head", json::Value::make_string(assets_->heads[head_].name));
        data.emplace("heads", json::Value::make_object(std::move(heads)));
        result.custom_schema_output = runtime::CustomSchemaOutput{"gigaam_asr.heads.v1", json::Value::make_object(std::move(data))};
    }

    // hotwords (or the request text when the option is absent, as the server's prompt field) with hotwords_score:
    // bonuses for their SentencePiece pieces in the greedy RNN-T search of the session's head.
    std::shared_ptr<const HotwordAutomaton> hotwords_for(const runtime::TaskRequest & request) const {
        auto text = runtime::find_option(request.options, {"hotwords"});
        if (!text && request.text_input && !request.text_input->text.empty()) text = request.text_input->text;
        if (!text || text->empty()) {
            return nullptr;
        }
        if (!assets_->rnnt || assets_->pieces_for(head_).empty()) {
            throw std::runtime_error("GigaAM hotwords need RNN-T heads with a SentencePiece vocabulary (v3/v4 rnnt, Multilingual-v2)");
        }
        const float score = runtime::parse_float_option(request.options, {"hotwords_score"}).value_or(2.0f);
        std::vector<std::string> vocabulary;
        for (const auto & piece : assets_->pieces_for(head_)) vocabulary.push_back(piece.text);
        return std::make_shared<HotwordAutomaton>(parse_hotwords(*text), vocabulary,
            static_cast<int32_t>(assets_->heads.at(head_).classes - 1), score);
    }

    // Fork-only: beam search over the RNN-T heads (the reference decodes greedily).
    static int parse_beam_size(const runtime::TaskRequest & request) {
        const auto value = runtime::find_option(request.options, {"beam_size"});
        const int beam = value ? std::stoi(*value) : 1;
        if (beam < 1 || beam > 16) {
            throw std::runtime_error("GigaAM beam_size must be between 1 and 16");
        }
        return beam;
    }

    static bool parse_timestamp_unit(const runtime::TaskRequest & request) {
        const auto unit = runtime::find_option(request.options, {"timestamp_unit"}).value_or("word");
        if (unit != "word" && unit != "token") {
            throw std::runtime_error("GigaAM timestamp_unit must be word or token");
        }
        return unit == "token";
    }

    std::string piece_text(int32_t id, size_t head) const {
        const auto & pieces = assets_->pieces_for(head);
        if (!pieces.empty()) return pieces.at(static_cast<size_t>(id)).text;
        const auto & own = assets_->heads.empty() ? assets_->characters : assets_->heads.at(head).characters;
        const auto & vocabulary = own.empty() ? assets_->characters : own;
        return vocabulary.at(static_cast<size_t>(id));
    }
    std::string piece_text(int32_t id) const { return piece_text(id, head_); }

    // Words of the first `count` tokens of the current segment, in samples of the input stream.
    void append_stream_words(size_t count, std::vector<runtime::WordTimestamp> & out) const {
        // One encoder frame = 4 hops of 10 ms (GigaAMStreaming: frame_shift_ms = 40).
        const double frame = 4.0 * static_cast<double>(assets_->frontend->config().hop_length);
        const double ratio = static_cast<double>(stream_source_rate_) / 16000.0;
        append_words(stream_ids_, stream_frames_, count, static_cast<double>(stream_segment_start_), frame, ratio, out, head_,
            stream_probs_);
    }

    // Partial results publish every word up to the start of the last one, which may still grow (as
    // GigaAMStreaming._publish with word_timestamps); the final one publishes all and clips the last end.
    void publish_stream(bool final, runtime::AsrStreamMetadata metadata) {
        auto text = stream_committed_text_;
        const auto current = assets_->decode(stream_ids_, head_);
        if (!current.empty()) {
            if (!text.empty()) text += ' ';
            text += current;
        }
        std::vector<runtime::WordTimestamp> words;
        if (stream_timestamps_) {
            words = stream_committed_words_;
            // Tokens are final once emitted; a word may still grow.
            size_t count = final || token_timestamps_ ? stream_ids_.size() : 0;
            for (size_t i = stream_ids_.size(); !final && i-- > 0;) {
                const auto piece = piece_text(stream_ids_[i]);
                if (piece == " " || piece.compare(0, 3, "\xE2\x96\x81") == 0) {
                    count = piece == " " ? i + 1 : i;
                    break;
                }
            }
            append_stream_words(count, words);
            if (final && !words.empty()) {
                words.back().span.end_sample = std::min(words.back().span.end_sample, stream_source_frames_);
            }
            // The word still being decoded is not in the list, so every published word is final.
            metadata.words_final = true;
        }
        publish_transcript({std::move(text), ""}, std::move(words), std::move(metadata));
    }

    // Match upstream frames_to_words: token emission frames, not forced alignment.
    // `probs` (when not empty) are the tokens' softmax probabilities; a word's confidence is their geometric mean.
    void append_words(const std::vector<int32_t> & ids, const std::vector<int64_t> & frames, size_t count,
        double start_sample, double frame_samples, double sample_ratio,
        std::vector<runtime::WordTimestamp> & out, size_t head, const std::vector<float> & probs = {}) const {
        const auto prob = [&](size_t i) { return i < probs.size() ? probs[i] : 0.0f; };
        if (token_timestamps_) {
            // timestamp_unit=token: one entry per token at its emission frame; "▁" (a word start) becomes a space.
            for (size_t i = 0; i < count; ++i) {
                auto piece = piece_text(ids[i], head);
                if (piece.compare(0, 3, "\xE2\x96\x81") == 0) {
                    piece.replace(0, 3, " ");
                }
                out.push_back({{std::llround((start_sample + frames[i] * frame_samples) * sample_ratio),
                                std::llround((start_sample + (frames[i] + 1) * frame_samples) * sample_ratio)},
                               std::move(piece), prob(i)});
            }
            return;
        }
        std::string word;
        bool has_word_tokens = false;
        int64_t first_frame = 0, last_frame = 0;
        double log_prob = 0.0;
        int tokens = 0;
        const auto commit_word = [&] {
            auto trimmed = io::trim_ascii_whitespace(word);
            if (!trimmed.empty()) {
                const float confidence = probs.empty() || tokens == 0
                    ? 0.0f : static_cast<float>(std::exp(log_prob / tokens));
                out.push_back({{std::llround((start_sample + first_frame * frame_samples) * sample_ratio),
                                std::llround((start_sample + (last_frame + 1) * frame_samples) * sample_ratio)},
                               std::move(trimmed),
                               confidence});
            }
            word.clear();
            has_word_tokens = false;
            log_prob = 0.0;
            tokens = 0;
        };
        for (size_t i = 0; i < count; ++i) {
            auto piece = piece_text(ids[i], head);
            if (piece.compare(0, 3, "\xE2\x96\x81") == 0) {
                commit_word();
                piece.erase(0, 3);
            } else if (piece == " ") {
                commit_word();
                continue;
            }
            if (!has_word_tokens)
                first_frame = frames[i];
            has_word_tokens = true;
            word += piece;
            last_frame = frames[i];
            if (!probs.empty()) {
                log_prob += std::log(std::max(prob(i), 1e-12f));
                ++tokens;
            }
        }
        commit_word();
    }

    // One offline chunk through the streaming encoder: a fresh stream, every encoder chunk, the rest as final.
    GigaAMDecodedTokens transcribe_chunked(
        const audio::AudioTensor & mel, bool timestamps, const std::vector<float> & language) {
        const int64_t mels = mel.shape.at(1), frames = mel.shape.at(2);
        std::vector<float> time_major(static_cast<size_t>(mels * frames));
        for (int64_t t = 0; t < frames; ++t) {
            for (int64_t m = 0; m < mels; ++m) {
                time_major[static_cast<size_t>(t * mels + m)] = mel.values[static_cast<size_t>(m * frames + t)];
            }
        }
        runtime_->stream_begin(stream_context_.encoder, language);
        runtime_->set_beam_collect(beam_size_ > 1);  // beam search runs once over all chunks (stream_finish)
        GigaAMDecodedTokens out;
        const int64_t size = 4 * stream_context_.encoder.chunk;
        for (int64_t offset = 0; offset < frames; offset += size) {
            const auto part = runtime_->stream_chunk(
                time_major.data() + offset * mels, std::min(size, frames - offset), timestamps);
            out.ids.insert(out.ids.end(), part.ids.begin(), part.ids.end());
            out.frames.insert(out.frames.end(), part.frames.begin(), part.frames.end());
            out.probs.insert(out.probs.end(), part.probs.begin(), part.probs.end());
            out.extra_heads.resize(part.extra_heads.size());
            for (size_t i = 0; i < part.extra_heads.size(); ++i) {
                auto & dst = out.extra_heads[i];
                dst.ids.insert(dst.ids.end(), part.extra_heads[i].ids.begin(), part.extra_heads[i].ids.end());
                dst.frames.insert(dst.frames.end(), part.extra_heads[i].frames.begin(), part.extra_heads[i].frames.end());
                dst.probs.insert(dst.probs.end(), part.extra_heads[i].probs.begin(), part.extra_heads[i].probs.end());
            }
            out.encoder_frames += part.encoder_frames;
            out.encoder_ms += part.encoder_ms;
            out.inference_ms += part.inference_ms;
        }
        if (beam_size_ > 1) {
            const auto started = std::chrono::steady_clock::now();
            auto decoded = runtime_->stream_finish(timestamps);
            runtime_->set_beam_collect(false);
            out.ids = std::move(decoded.ids);
            out.frames = std::move(decoded.frames);
            out.probs = std::move(decoded.probs);
            out.extra_heads = std::move(decoded.extra_heads);
            out.inference_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        }
        return out;
    }

    static constexpr size_t kVadWindow = 512;  // 32 ms at 16 kHz, the Silero streaming window
    // A shorter chunk has no full STFT window (n_fft 320, 20 ms): it is attached to the chunk before it.
    static constexpr int64_t kAnalysisWindowSamples = 320;
    // The longest chunk GigaAM is given: modeling_gigaam's transcribe() refuses more than 30 s (LONGFORM_THRESHOLD) and
    // transcribe_longform cuts at strict_limit_duration = 30 s. audio_chunk_duration_sec stops at 30 s for Zapformer
    // checkpoints and 25 s for the others; the limit keeps the attach rule from growing a chunk past what the model takes.
    static constexpr int64_t kMaxChunkSamples = 30 * 16000;

private:
    // audio_chunk_mode=vad drops only stretches without speech that are long enough to be cut between two speech
    // segments: a quiet start or end of the input up to 0.75 s (the Silero chunker's merge gap plus its padding) stays
    // in its chunk, with either VAD, so a clip that starts or ends with a short silence decodes as without the VAD
    // (GigaAM's first words and punctuation depend on that leading context).
    static void keep_quiet_edges(std::vector<runtime::TimeSpan> & chunks, int64_t total, int64_t chunk_samples) {
        if (chunks.empty()) {
            return;
        }
        const int64_t edge = 16000 / 2 + 16000 / 4;
        auto & first = chunks.front();
        if (first.start_sample <= edge && first.end_sample <= chunk_samples) {
            first.start_sample = 0;
        }
        auto & last = chunks.back();
        if (total - last.end_sample <= edge && total - last.start_sample <= chunk_samples) {
            last.end_sample = total;
        }
    }

    runtime::IOfflineVoiceTaskSession & vad_session() {
        if (!vad_session_) {
            const auto path = vad_model_path(options());
            if (!vad_model_exists(path)) {
                throw std::runtime_error("GigaAM audio_chunk_mode=vad needs a VAD model, and there is none at " +
                                         path.string() + ": set gigaam_asr.vad_model_path");
            }
            auto model = runtime::make_default_registry().load(path);
            runtime::SessionOptions vad_options{options().backend, {}, {}};
            if (assets_->zapformer && model->metadata().family == "silero_vad") {
                // transcribe_longform's speech detection: hysteresis 0.5 / 0.35, speech and pauses from 0.1 s.
                vad_options.options = {{"threshold", "0.5"}, {"neg_threshold", "0.35"},
                                       {"min_speech_duration_ms", "100"}, {"min_silence_duration_ms", "100"}};
            }
            auto session = model->create_task_session({runtime::VoiceTaskKind::Vad, runtime::RunMode::Offline}, vad_options);
            auto * offline = dynamic_cast<runtime::IOfflineVoiceTaskSession *>(session.get());
            if (!offline) {
                throw std::runtime_error("GigaAM VAD model must provide an offline VAD session");
            }
            vad_model_ = std::move(model);
            session.release();
            vad_session_.reset(offline);
        }
        return *vad_session_;
    }

    runtime::RunMode mode_;
    std::shared_ptr<const GigaAMAssets> assets_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    size_t head_ = 0;
    std::vector<size_t> extra_heads_;  // head=both
    std::vector<GigaAMHeadTokens> stream_extra_;
    std::vector<std::string> stream_extra_text_;
    std::vector<std::vector<runtime::WordTimestamp>> stream_extra_words_;
    GigaAMAssets::StreamContext stream_context_;
    std::vector<float> stream_samples_, stream_mel_, stream_vad_pending_;
    std::vector<int32_t> stream_ids_;
    std::vector<int64_t> stream_frames_;
    std::vector<float> stream_probs_;
    std::vector<double> stream_chunk_ms_;
    std::string stream_committed_text_;
    std::vector<runtime::WordTimestamp> stream_committed_words_;
    std::vector<runtime::SpeechSegment> stream_speech_segments_;
    std::unique_ptr<audio::StreamingLinearResampler> stream_resampler_;
    int stream_source_rate_ = 0, stream_source_channels_ = 0;
    int64_t stream_received_ = 0;         // 16 kHz samples into the frontend
    int64_t stream_source_frames_ = 0;    // input frames, at the input rate
    int64_t stream_segment_start_ = 0;    // 16 kHz sample where the current segment began
    int64_t stream_vad_samples_ = 0;
    int64_t stream_segments_ = 0;
    int64_t stream_endpoint_ms_ = 0, stream_vad_endpoint_ms_ = 0;
    bool stream_timestamps_ = false;
    std::vector<float> stream_language_;
    bool offline_chunked_ = false;
    bool token_timestamps_ = false;  // timestamp_unit=token
    double stream_frontend_ms_ = 0.0;
    std::unique_ptr<runtime::ILoadedVoiceModel> stream_vad_model_;
    std::unique_ptr<runtime::IVoiceTaskSession> stream_vad_session_;
    runtime::IStreamingVoiceTaskSession * stream_vad_ = nullptr;
    std::unique_ptr<GigaAMWeights> weights_;
    std::unique_ptr<GigaAMRuntime> runtime_;
    int beam_size_ = 1;
    std::unique_ptr<runtime::ILoadedVoiceModel> vad_model_;
    std::unique_ptr<runtime::IOfflineVoiceTaskSession> vad_session_;
};

// Do not advertise batching to the server for streaming or Conformer checkpoints.
class BatchedGigaAMSession final : public GigaAMSession, public runtime::IBatchedOfflineVoiceTaskSession {
public:
    using GigaAMSession::GigaAMSession;
    using runtime::IBatchedOfflineVoiceTaskSession::run_batch;

    std::vector<runtime::TaskResult> run_batch(const std::vector<runtime::TaskRequest> & requests) override {
        return run_packed(requests);
    }
};

}  // namespace

std::shared_ptr<runtime::IVoiceModelLoader> make_gigaam_asr_loader() {
    runtime::SpecBackedVoiceModelConfig<GigaAMAssets> config;
    config.family = "gigaam_asr";
    config.load_assets = load_gigaam_assets;
    config.refine_capabilities = [](const GigaAMAssets & assets, runtime::CapabilitySet & capabilities) {
        capabilities.languages = assets.languages;
    };
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                               std::shared_ptr<const GigaAMAssets> assets,
                               std::shared_ptr<const model_spec::ModelContract> contract)
        -> std::unique_ptr<runtime::IVoiceTaskSession> {
        if (assets->zapformer && task.mode == runtime::RunMode::Offline) {
            return std::make_unique<BatchedGigaAMSession>(task, options, std::move(assets), std::move(contract));
        }
        return std::make_unique<GigaAMSession>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

}  // namespace engine::models::gigaam_asr
