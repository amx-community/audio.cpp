#include "engine/models/crisperwhisper/model.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/chunking.h"
#include "engine/framework/audio/resampling.h"
#include "engine/framework/io/text.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/partial_text.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace engine::models::crisperwhisper {

modules::GeluApproximation select_encoder_gelu(const std::optional<std::string> & requested,
    core::BackendType backend, bool approx_supported) {
    if (requested.has_value() && *requested != "exact" && *requested != "approx_erf") {
        throw std::runtime_error("CrisperWhisper encoder_gelu must be exact or approx_erf");
    }
    const bool approx = requested.has_value() ? *requested == "approx_erf" : backend == core::BackendType::Cpu;
    return approx && approx_supported ? modules::GeluApproximation::ApproxErf : modules::GeluApproximation::ExactErf;
}

bool backend_supports_gelu_erf_approx(ggml_backend_t backend) {
    if (backend == nullptr) {
        return false;
    }
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({4 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    if (ctx == nullptr) {
        throw std::runtime_error("CrisperWhisper: failed to initialize the GELU probe context");
    }
    ggml_tensor * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 1280, 1500);
    return ggml_backend_supports_op(backend, ggml_gelu_erf_approx(ctx.get(), x));
}

namespace {

class CrisperWhisperSession final : public runtime::RuntimeSessionBase,
    public runtime::IOfflineVoiceTaskSession, public runtime::IStreamingVoiceTaskSession {
public:
    CrisperWhisperSession(const runtime::TaskSpec & task, const runtime::SessionOptions & options,
        std::shared_ptr<const CrisperWhisperAssets> assets, std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), assets_(std::move(assets)), contract_(std::move(contract)),
          mode_(task.mode), task_(task.task) {
        runtime::validate_spec_backed_session_options(options, *contract_, "crisperwhisper", "CrisperWhisper");
        if (task_ != runtime::VoiceTaskKind::Asr && task_ != runtime::VoiceTaskKind::Alignment) {
            throw std::runtime_error("CrisperWhisper requires an ASR or alignment session");
        }
        if (task_ == runtime::VoiceTaskKind::Alignment && mode_ != runtime::RunMode::Offline) {
            throw std::runtime_error("CrisperWhisper alignment requires offline mode");
        }
        const auto type = assets::parse_tensor_storage_type(
            runtime::find_option(options.options, {"crisperwhisper.weight_type"}).value_or("native"));
        const auto encoder_attention =
            runtime::find_option(options.options, {"crisperwhisper.encoder_attention"}).value_or("flash");
        if (encoder_attention != "explicit" && encoder_attention != "flash") {
            throw std::runtime_error("CrisperWhisper encoder_attention must be explicit or flash");
        }
        const auto encoder_gelu = runtime::find_option(options.options, {"crisperwhisper.encoder_gelu"});
        CrisperWhisperRuntimeOptions runtime_options;
        runtime_options.encoder_flash_attention = encoder_attention == "flash";
        runtime_options.encoder_gelu = select_encoder_gelu(encoder_gelu, execution_context().backend_type(),
            backend_supports_gelu_erf_approx(execution_context().backend()));
        if (encoder_gelu == "approx_erf" && runtime_options.encoder_gelu != modules::GeluApproximation::ApproxErf) {
            constexpr const char * warning =
                "crisperwhisper.encoder_gelu=approx_erf needs the CPU backend; this backend uses exact.";
            if (debug::log_enabled()) {
                debug::log_message(debug::LogLevel::Warning, "crisperwhisper", warning);
            } else {
                std::fprintf(stderr, "[warning][crisperwhisper] %s\n", warning);
            }
        }
        weights_ = load_weights(*assets_, execution_context(), type);
        runtime_ = std::make_unique<CrisperWhisperEncoderDecoderRuntime>(*assets_, *weights_, execution_context(),
            runtime_options);
    }
    std::string family() const override { return "crisperwhisper"; }
    runtime::VoiceTaskKind task_kind() const override { return task_; }
    runtime::RunMode run_mode() const override { return mode_; }
    void prepare(const runtime::SessionPreparationRequest & request) override {
        runtime::validate_spec_backed_request_options(request.options, *contract_, "CrisperWhisper");
        mark_prepared();
    }
    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        require_prepared("CrisperWhisper run");
        begin(request);
        while (next_chunk_ < chunks_.size()) {
            decode_chunk();
        }
        return finalize();
    }
    runtime::StreamingPolicy streaming_policy() const override {
        runtime::StreamingPolicy policy;
        policy.input = runtime::StreamingInputKind::None;
        policy.output = runtime::StreamingOutputKind::PullEvents;
        return policy;
    }
    void start_stream(const runtime::TaskRequest & request) override {
        require_prepared("CrisperWhisper start_stream");
        begin(request);
    }
    std::optional<runtime::StreamEvent> next_stream_event() override {
        if (!started_) {
            throw std::runtime_error("CrisperWhisper stream has not started");
        }
        if (next_chunk_ == chunks_.size()) {
            return std::nullopt;
        }
        decode_chunk();
        runtime::StreamEvent event;
        auto delta = publisher_.publish(result_.text_output->text);
        if (!delta.empty()) {
            event.partial_text = runtime::Transcript{std::move(delta), language_};
        }
        event.word_timestamps = result_.word_timestamps;
        return event;
    }
    runtime::StreamEvent process_audio_chunk(const runtime::AudioChunk &) override {
        throw std::runtime_error("CrisperWhisper streaming requires complete audio; output is committed per continuation window");
    }
    runtime::TaskResult finalize() override {
        if (!started_ || next_chunk_ != chunks_.size()) {
            throw std::runtime_error("CrisperWhisper finalize requires all continuation windows to finish");
        }
        if (task_ == runtime::VoiceTaskKind::Alignment) {
            std::vector<CrisperWhisperWord> hypothesis;
            for (const auto & word : result_.word_timestamps) {
                hypothesis.push_back({word.word, static_cast<double>(word.span.start_sample) / sample_rate_,
                    static_cast<double>(word.span.end_sample) / sample_rate_});
            }
            const auto aligned = align_transcript(transcript_, hypothesis, static_cast<double>(audio_.size()) / 16000);
            result_.word_timestamps.clear();
            result_.text_output->text.clear();
            for (const auto & word : aligned) {
                runtime::WordTimestamp timed;
                timed.word = word.text;
                timed.span = {std::llround(word.start * sample_rate_), std::llround(word.end * sample_rate_)};
                result_.word_timestamps.push_back(std::move(timed));
                if (!result_.text_output->text.empty()) {
                    result_.text_output->text += ' ';
                }
                result_.text_output->text += word.text;
            }
        }
        debug::timing_log_scalar("crisperwhisper.encoder_ms", encoder_ms_);
        debug::timing_log_scalar("crisperwhisper.decoder_ms", decoder_ms_);
        debug::timing_log_scalar("crisperwhisper.decoder_steps", decoder_steps_);
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(start_time_));
        auto result = std::move(result_);
        reset();
        return result;
    }
    void reset() override {
        started_ = false;
        next_chunk_ = 0;
        audio_.clear();
        chunks_.clear();
        words_.clear();
        gap_cut_ = -1.0;
        gap_cuts_ = 0;
        retried_until_ = -1;
        stretch_end_ = -1;
        publisher_.reset();
        result_ = {};
        encoder_ms_ = decoder_ms_ = 0.0;
        decoder_steps_ = 0;
    }

private:
    void begin(const runtime::TaskRequest & request) {
        runtime::validate_spec_backed_request_options(request.options, *contract_, "CrisperWhisper");
        if (!request.audio_input) {
            throw std::runtime_error("CrisperWhisper requires audio input");
        }
        reset();
        start_time_ = std::chrono::steady_clock::now();
        language_ = runtime::find_option(request.options, {"language"}).value_or("auto");
        // "auto" or no language: detect once per request on the first window.
        detect_language_ = language_ == "auto" || language_.empty();
        if (detect_language_) {
            language_.clear();
        }
        transcription_mode_ = runtime::find_option(request.options, {"transcription_mode"}).value_or("verbatim");
        transcript_ = request.text_input ? io::trim_ascii_whitespace(request.text_input->text) : "";
        if ((transcription_mode_ == "verbatimize" || task_ == runtime::VoiceTaskKind::Alignment) && transcript_.empty()) {
            throw std::runtime_error("CrisperWhisper alignment and verbatimize require transcript text input");
        }
        if (task_ == runtime::VoiceTaskKind::Alignment && transcription_mode_ == "verbatimize") {
            throw std::runtime_error("CrisperWhisper alignment requires transcription_mode=verbatim or intended");
        }
        max_tokens_ = runtime::parse_i64_option(request.options, {"max_tokens"}).value_or(256);
        return_timestamps_ = runtime::parse_bool_option(
            runtime::find_option(request.options, {"return_timestamps"}).value_or("false"), "return_timestamps");
        return_timestamps_ = return_timestamps_ || task_ == runtime::VoiceTaskKind::Alignment;
        const auto & audio = *request.audio_input;
        sample_rate_ = audio.sample_rate;
        audio_ = audio::convert_interleaved_audio_to_mono_linear_resampled(
            audio.samples, audio.sample_rate, audio.channels, audio.sample_rate);
        if (sample_rate_ != 16000) {
            audio_ = audio::resample_mono_soxr_or_sinc(audio_, sample_rate_, 16000, {});
        }
        if (transcription_mode_ == "verbatimize" && audio_.size() > 480000) {
            throw std::runtime_error("CrisperWhisper verbatimize requires audio no longer than 30 seconds");
        }
        const auto chunk_mode = transcription_mode_ == "verbatimize" ? audio::AudioChunkMode::None :
            audio::parse_audio_chunk_mode(request.options);
        const float duration = chunk_mode == audio::AudioChunkMode::None ? 30.0f :
            audio::parse_audio_chunk_seconds_override(request.options).value_or(30.0f);
        const float overlap = chunk_mode == audio::AudioChunkMode::None ? 0.0f :
            runtime::parse_float_option(request.options, {"audio_chunk_overlap_sec"}).value_or(4.0f);
        if (!std::isfinite(duration) || duration <= 0 || duration > 30 ||
            !std::isfinite(overlap) || overlap < 0 || overlap >= duration) {
            throw std::runtime_error("CrisperWhisper requires 0 <= audio_chunk_overlap_sec < audio_chunk_duration_sec <= 30");
        }
        if (chunk_mode != audio::AudioChunkMode::Auto && chunk_mode != audio::AudioChunkMode::Fixed &&
            chunk_mode != audio::AudioChunkMode::None) {
            throw std::runtime_error("CrisperWhisper continuation supports auto, fixed or none audio chunking");
        }
        if (chunk_mode == audio::AudioChunkMode::None && audio_.size() > 480000) {
            throw std::runtime_error("CrisperWhisper audio exceeds 30 seconds; use audio_chunk_mode=auto");
        }
        hop_ = static_cast<int64_t>((duration - overlap) * 16000);
        window_ = static_cast<int64_t>(duration * 16000);
        // auto: each window starts where the previous one's last kept word ends (openai/whisper seek with word
        // timestamps), so a window that stops early does not drop the rest of its audio. fixed: constant hop.
        seek_ = chunk_mode == audio::AudioChunkMode::Auto && static_cast<int64_t>(audio_.size()) > window_;
        if (seek_) {
            chunks_ = {make_span(0)};
        } else {
            chunks_ = audio::plan_audio_chunks(audio_.size(), {window_, hop_});
            // The shared planner emits every hop; continuation stops at the first
            // window that already covers the input end, as the reference does.
            const auto last = std::find_if(chunks_.begin(), chunks_.end(), [&](const auto & span) {
                return span.copy_start_sample + span.valid_samples >= static_cast<int64_t>(audio_.size());
            });
            if (last != chunks_.end()) {
                chunks_.erase(last + 1, chunks_.end());
            }
        }
        single_window_ = !seek_ && chunks_.size() == 1;
        result_.text_output = runtime::Transcript{"", language_};
        started_ = true;
        trace(debug::LogLevel::Info, "crisperwhisper", "language=" + (detect_language_ ? std::string("auto") : language_) +
            " mode=" + transcription_mode_ +
            " windows=" + (seek_ ? std::string("seek") : std::to_string(chunks_.size())) + " max_tokens=" + std::to_string(max_tokens_));
    }
    void decode_chunk() {
        const auto & span = chunks_.at(next_chunk_);
        std::string context;
        for (size_t i = words_.size() > 12 ? words_.size() - 12 : 0; i < words_.size(); ++i) {
            if (!context.empty()) {
                context += ' ';
            }
            context += words_[i];
        }
        // Seek only: text without any punctuation for this long means the decoder fell into an unpunctuated style,
        // and the previous-text prompt would carry it into every later window. Decode this one without it.
        const bool reset_context = seek_ && lost_punctuation();
        if (reset_context) {
            context.clear();
        }
        const std::vector<float> samples(audio_.begin() + span.copy_start_sample,
            audio_.begin() + span.copy_start_sample + span.valid_samples);
        if (detect_language_ && language_.empty()) {
            detect_language(samples);
        }
        const bool final_window = span.copy_start_sample + span.valid_samples >= static_cast<int64_t>(audio_.size());
        const auto decode = [&](bool short_window) {
            return runtime_->transcribe(samples,
                assets_->prompt(language_, transcription_mode_, context, transcript_), max_tokens_, language_,
                single_window_ ? 0.0 : (seek_ ? final_window : next_chunk_ + 1 == chunks_.size()) ? 2.0 : 4.0,
                // A retry of a skipped stretch is checked against the same mode without the previous-text prompt.
                transcription_mode_ == "verbatimize" ? std::vector<int32_t>{} : gap_cuts_ > 0 ?
                    assets_->prompt(language_, transcription_mode_, "", transcript_) :
                    assets_->prompt(language_, transcription_mode_ == "verbatim" ? "intended" : "verbatim", context),
                gap_cuts_ > 0, short_window);
        };
        // A retry of a skipped stretch (at most 10 s) runs the encoder on 10 s instead of 30 s; one that runs out
        // of tokens (usually a loop) is decoded again from the full 30 s encoding, as before.
        const bool short_retry = seek_ && gap_cuts_ > 0 &&
            static_cast<size_t>(span.valid_samples) <= CrisperWhisperEncoderDecoderRuntime::kShortWindowSamples;
        auto decoded = decode(short_retry);
        std::string encoder_note = short_retry ? " short_encoder=true" : "";
        if (short_retry && !decoded.reached_eos) {
            const auto first = decoded;
            decoded = decode(false);
            decoded.encoder_ms += first.encoder_ms;
            decoded.decoder_ms += first.decoder_ms;
            decoded.decoder_steps += first.decoder_steps;
            encoder_note = " short_encoder=fallback";
        }
        const auto & words = decoded.words;
        size_t keep = words.size();
        std::optional<int64_t> next_start;
        if (seek_) {
            next_start = plan_seek(decoded, span, final_window, keep);
        } else if (next_chunk_ + 1 < chunks_.size()) {
            const auto overlap = std::find_if(words.begin(), words.end(), [&](const auto & word) {
                return word.start >= static_cast<double>(hop_) / 16000;
            });
            const bool placed = std::any_of(words.begin(), words.end(), [](const auto & word) { return word.start >= 0; });
            const size_t count_drop = words.size() > 2 ? words.size() - 2 : 0;
            keep = placed ? std::max(count_drop, static_cast<size_t>(overlap - words.begin())) : count_drop;
        }
        for (size_t i = 0; i < keep; ++i) {
            const auto & word = words[i];
            words_.push_back(word.text);
            if (!result_.text_output->text.empty()) {
                result_.text_output->text += ' ';
            }
            result_.text_output->text += word.text;
            if (return_timestamps_ && word.start >= 0) {
                const double offset = static_cast<double>(span.copy_start_sample) / 16000;
                runtime::WordTimestamp timed;
                timed.word = word.text;
                timed.span = {std::llround((word.start + offset) * sample_rate_),
                              std::llround((word.end + offset) * sample_rate_)};
                if (!result_.word_timestamps.empty()) {
                    timed.span.start_sample = std::max(timed.span.start_sample, result_.word_timestamps.back().span.end_sample);
                    timed.span.end_sample = std::max(timed.span.end_sample, timed.span.start_sample);
                }
                result_.word_timestamps.push_back(std::move(timed));
            }
        }
        if (single_window_) {
            result_.text_output->text = io::trim_ascii_whitespace(assets_->decode_text(decoded.tokens));
        }
        encoder_ms_ += decoded.encoder_ms;
        decoder_ms_ += decoded.decoder_ms;
        decoder_steps_ += decoded.decoder_steps;
        std::ostringstream timing;
        timing << std::fixed << std::setprecision(1) << " encoder_ms=" << decoded.encoder_ms
               << " decoder_ms=" << decoded.decoder_ms << " decoder_steps=" << decoded.decoder_steps;
        trace(debug::LogLevel::Info, "crisperwhisper", "window=" + std::to_string(next_chunk_) +
            " tokens=" + std::to_string(decoded.tokens.size()) + " committed_words=" + std::to_string(keep) +
            " eos=" + (decoded.reached_eos ? "true" : "false") + timing.str() +
            (seek_ ? " start_sec=" + seconds(span.copy_start_sample) +
                " next_sec=" + (next_start ? seconds(*next_start) : std::string("end")) +
                (span.copy_start_sample + span.valid_samples < static_cast<int64_t>(audio_.size()) && span.valid_samples < window_ ?
                    " clip_sec=" + seconds(span.copy_start_sample + span.valid_samples) : std::string()) +
                (gap_cut_ >= 0.0 ? " gap_cut_sec=" + seconds(span.copy_start_sample + std::llround(gap_cut_ * 16000)) : std::string()) +
                (gap_cuts_ > 0 ? " retry=next" : std::string()) + encoder_note +
                (reset_context ? " context=reset" : std::string()) : std::string()));
        if (next_start) {
            chunks_.push_back(make_span(*next_start, next_limit_));
        }
        ++next_chunk_;
    }
    // The last kStyleWords committed words carry no punctuation at all.
    bool lost_punctuation() const {
        if (words_.size() < kStyleWords) {
            return false;
        }
        return std::none_of(words_.end() - kStyleWords, words_.end(), [](const std::string & word) {
            return word.find_first_of(".,!?:;\"") != std::string::npos || word.find("\xE2\x80\xA6") != std::string::npos ||
                word.find("\xC2\xBB") != std::string::npos;
        });
    }
    audio::AudioChunkSpan make_span(int64_t start, int64_t limit = -1) const {
        audio::AudioChunkSpan span;
        span.index = static_cast<int64_t>(chunks_.size());
        span.output_start_sample = span.copy_start_sample = start;
        span.valid_samples = std::min<int64_t>(window_, (limit > start ? limit : static_cast<int64_t>(audio_.size())) - start);
        return span;
    }
    static std::string seconds(int64_t samples) {
        std::ostringstream out;
        out << std::fixed << std::setprecision(2) << static_cast<double>(samples) / 16000;
        return out.str();
    }
    // Seek planning for the window just decoded: how many words to commit and where the next window starts.
    std::optional<int64_t> plan_seek(const CrisperWhisperDecodeResult & decoded, const audio::AudioChunkSpan & span,
        bool final_window, size_t & keep) {
        const auto & words = decoded.words;
        const double window_sec = static_cast<double>(span.valid_samples) / 16000;
        keep = words.size();
        if (!final_window) {
            // Words that end near the window edge may be cut by it, unplaced ones could not be aligned, and a
            // window that ran out of tokens may end mid-word: leave them to the next window.
            while (keep > 0 && (words[keep - 1].start < 0 || words[keep - 1].end > window_sec - kEdgeSec)) {
                --keep;
            }
            if (!decoded.reached_eos && keep == words.size() && keep > 0) {
                --keep;
            }
        }
        // A stretch with speech energy but no words means the decoder skipped it: it often jumps ahead (after the
        // previous-text prompt, over voice-over or a clip), and the alignment then pins the first word after the
        // jump to the start of the stretch. Commit only the words before the stretch, without the one just before
        // it, and decode the stretch again in a short window that ends where the words resume, so the decoder
        // cannot jump over it; that retry also tries the prompt without previous text and keeps the denser decode.
        // Music and other non-speech sound pass this check too; for them the retry costs one short window.
        gap_cut_ = -1.0;
        next_limit_ = -1;
        double gap_end = -1.0;
        {
            double covered = 0.0;
            for (size_t i = 0; i < keep; ++i) {
                if (words[i].start < 0) {
                    continue;
                }
                // Each stretch is decoded again once: a gap that ends where an earlier retry ended is accepted.
                const auto resume = span.copy_start_sample + static_cast<int64_t>(std::llround(words[i].start * 16000));
                if (resume > retried_until_ + 16000 &&
                    active_seconds(decoded, covered, words[i].start) >= kGapSpeechSec) {
                    gap_cut_ = covered;
                    gap_end = words[i].start;
                    keep = i > 0 ? i - 1 : 0;
                    break;
                }
                covered = std::max(covered, words[i].end);
            }
        }
        gap_cuts_ = gap_cut_ >= 0.0 ? gap_cuts_ + 1 : 0;
        double last_end = -1.0;
        for (size_t i = 0; i < keep; ++i) {
            last_end = std::max(last_end, words[i].end);
        }
        double advance;
        const bool clipped = span.copy_start_sample + span.valid_samples < static_cast<int64_t>(audio_.size()) &&
            span.valid_samples < window_;
        if (gap_cut_ >= 0.0) {
            advance = std::max(last_end, 0.0);
        } else if (clipped && keep <= kFewWords) {
            // A retry that heard at most a few words (music, noise, a jingle): go on just before its end, or from
            // the first word it left to the next window; if the stretch goes on, decode its rest as the next retry.
            advance = window_sec - kEdgeSec;
            if (keep > 0 && keep < words.size() && words[keep].start >= 0.0) {
                advance = std::min(advance, words[keep].start);
            }
            advance = std::max(advance, last_end);
            const auto at = span.copy_start_sample + static_cast<int64_t>(std::llround(advance * 16000));
            if (stretch_end_ > at + static_cast<int64_t>(kTileMinSec * 16000)) {
                next_limit_ = std::min(stretch_end_, at + static_cast<int64_t>(kRetrySec * 16000));
                retried_until_ = next_limit_;
                gap_cuts_ = 1;
            }
            if (at >= static_cast<int64_t>(audio_.size())) {
                return std::nullopt;
            }
            return at;
        } else if (last_end < 0.0 && clipped) {
            // nothing in a retried stretch: go on just before its end
            advance = window_sec - kEdgeSec;
        } else if (last_end >= 0.0) {
            advance = last_end;
        } else if (!final_window && keep < words.size() && words[keep].start >= 0.0) {
            advance = words[keep].start;
        } else {
            advance = window_sec;
        }
        if (final_window && gap_cut_ < 0.0) {
            // The last window stopped early with speech left after its last word: decode the rest too.
            if (last_end < 0.0 || !decoded.reached_eos || window_sec - last_end < kTailSec ||
                active_seconds(decoded, last_end, window_sec) < kTailSpeechSec) {
                return std::nullopt;
            }
        }
        if (gap_cut_ >= 0.0) {
            // The retry window ends where the words resume, or earlier if the stretch is long.
            next_limit_ = span.copy_start_sample + static_cast<int64_t>(std::llround(
                std::min(gap_end, advance + kRetrySec) * 16000));
            retried_until_ = next_limit_;
            stretch_end_ = span.copy_start_sample + static_cast<int64_t>(std::llround(gap_end * 16000));
        } else {
            advance = std::max(advance, kMinAdvanceSec);
        }
        const auto next = span.copy_start_sample + static_cast<int64_t>(std::llround(advance * 16000));
        if (next >= static_cast<int64_t>(audio_.size())) {
            return std::nullopt;
        }
        return next;
    }
    // Seconds of frames above the window's speech-energy threshold in [from, to), as the runtime's
    // early-EOT check measures them (mean log-mel per frame, floor + 20 % of the 10..95 percentile range).
    static double active_seconds(const CrisperWhisperDecodeResult & decoded, double from, double to) {
        const auto frames = static_cast<size_t>(decoded.features.frames);
        const auto bins = static_cast<size_t>(decoded.features.mel_bins);
        if (frames < 2 || bins == 0) {
            return 0.0;
        }
        std::vector<float> energy(frames, 0.0f);
        for (size_t f = 0; f < frames; ++f) {
            for (size_t m = 0; m < bins; ++m) {
                energy[f] += decoded.features.values[m * frames + f];
            }
            energy[f] /= static_cast<float>(bins);
        }
        auto sorted = energy;
        std::sort(sorted.begin(), sorted.end());
        const auto percentile = [&](double q) {
            const auto index = q * (frames - 1);
            const auto lo = static_cast<size_t>(index);
            return sorted[lo] + (sorted[std::min(lo + 1, frames - 1)] - sorted[lo]) * (index - lo);
        };
        const double floor = percentile(0.1), range = percentile(0.95) - floor;
        if (range < 1e-3) {
            return 0.0;
        }
        size_t active = 0;
        for (size_t f = static_cast<size_t>(std::max(0.0, from) / 0.01); f < frames && f < static_cast<size_t>(to / 0.01); ++f) {
            active += energy[f] > floor + 0.2 * range;
        }
        return 0.01 * static_cast<double>(active);
    }
    void detect_language(const std::vector<float> & samples) {
        const auto scores = runtime_->detect_language(samples);
        encoder_ms_ += scores.encoder_ms;
        decoder_ms_ += scores.decoder_ms;
        ++decoder_steps_;
        language_ = scores.ranked.front().first;
        result_.text_output->language = language_;
        std::ostringstream line;
        line << "detected_language=" << language_ << " probability=" << std::fixed << std::setprecision(4)
             << scores.ranked.front().second << " top=";
        for (size_t i = 0; i < std::min<size_t>(5, scores.ranked.size()); ++i) {
            line << (i ? "," : "") << scores.ranked[i].first << ':' << scores.ranked[i].second;
        }
        line << " step_ms=" << std::setprecision(1) << scores.decoder_ms << " encoder_ms=" << scores.encoder_ms;
        trace(debug::LogLevel::Info, "crisperwhisper", line.str());
        debug::timing_log_scalar("crisperwhisper.language_detection_ms", scores.decoder_ms);
        debug::timing_log_scalar("crisperwhisper.detected_language", language_);
        debug::timing_log_scalar("crisperwhisper.language_probability", static_cast<double>(scores.ranked.front().second));
    }
    std::shared_ptr<const CrisperWhisperAssets> assets_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    std::unique_ptr<CrisperWhisperWeights> weights_;
    std::unique_ptr<CrisperWhisperEncoderDecoderRuntime> runtime_;
    runtime::RunMode mode_;
    runtime::VoiceTaskKind task_;
    std::string language_, transcription_mode_, transcript_;
    static constexpr double kEdgeSec = 1.0;         // a word ending this close to a window edge may be cut
    static constexpr double kMinAdvanceSec = 1.0;   // every seek moves at least this far
    static constexpr double kTailSec = 2.0;         // final window: unheard tail that may hold speech
    static constexpr double kTailSpeechSec = 1.0;   // ... and needs this much speech energy to be decoded
    int64_t max_tokens_ = 256, hop_ = 416000, window_ = 480000;
    static constexpr double kGapSpeechSec = 2.0;    // speech without words that marks a skipped stretch
    static constexpr double kRetrySec = 10.0;       // ... which is decoded again in windows at most this long
    static constexpr size_t kFewWords = 3;          // a retry with at most this many words heard no speech
    static constexpr double kTileMinSec = 3.0;      // ... and the rest of its stretch is retried if this long
    static constexpr size_t kStyleWords = 40;       // committed words without punctuation that mean the style broke
    bool seek_ = false, single_window_ = false;
    double gap_cut_ = -1.0;
    int64_t next_limit_ = -1, retried_until_ = -1, stretch_end_ = -1;
    int gap_cuts_ = 0;
    int sample_rate_ = 16000;
    std::vector<float> audio_;
    std::vector<audio::AudioChunkSpan> chunks_;
    std::vector<std::string> words_;
    runtime::PartialTextPublisher publisher_;
    runtime::TaskResult result_;
    size_t next_chunk_ = 0;
    bool started_ = false;
    bool return_timestamps_ = false;
    bool detect_language_ = false;
    double encoder_ms_ = 0.0, decoder_ms_ = 0.0;
    int64_t decoder_steps_ = 0;
    std::chrono::steady_clock::time_point start_time_;
};

}  // namespace

std::shared_ptr<runtime::IVoiceModelLoader> make_crisperwhisper_loader() {
    runtime::SpecBackedVoiceModelConfig<CrisperWhisperAssets> config;
    config.family = "crisperwhisper";
    config.load_assets = load_assets;
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
        std::shared_ptr<const CrisperWhisperAssets> assets, std::shared_ptr<const model_spec::ModelContract> contract) {
        return std::make_unique<CrisperWhisperSession>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

}  // namespace engine::models::crisperwhisper
