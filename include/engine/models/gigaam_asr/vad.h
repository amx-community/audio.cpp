#pragma once

#include "engine/models/gigaam_asr/model.h"

#include <filesystem>
#include <memory>
#include <utility>
#include <vector>

namespace engine::models::gigaam_asr {

// GigaAM's long-form segmentation, as modeling_gigaam.transcribe_longform: speech probabilities of GigaAM's own VAD
// (speech_probabilities), hysteresis (speech_timestamps), cuts of long speech at the least likely frame
// (_min_prob_cuts), pauses merged, padding, at most `limit` seconds per segment (_segment_audio_file).
struct GigaAMVadOptions {
    float threshold = 0.5f;
    float neg_threshold = 0.35f;
    double min_speech = 0.1;
    double min_silence = 0.1;
    double merge_gap = 0.7;
    double pad = 0.2;
    double limit = 30.0;
};

using GigaAMVadSpan = std::pair<double, double>;  // seconds

std::vector<GigaAMVadSpan> gigaam_speech_timestamps(const std::vector<float> & probs, double step_sec, double duration,
    const GigaAMVadOptions & options);
std::vector<GigaAMVadSpan> gigaam_longform_segments(const std::vector<float> & probs, double step_sec, double duration,
    const GigaAMVadOptions & options);

class GigaAMVad {
public:
    GigaAMVad(std::shared_ptr<const GigaAMAssets> assets, core::ExecutionContext & execution);
    // Speech probability every step_sec() of 16 kHz mono audio, on independent windows of the checkpoint's length.
    std::vector<float> speech_probabilities(const std::vector<float> & mono_16khz, size_t threads);
    // Segment boundaries in seconds for transcribe_longform.
    std::vector<GigaAMVadSpan> segments(const std::vector<float> & mono_16khz, const GigaAMVadOptions & options,
        size_t threads);
    double step_sec() const;

private:
    std::shared_ptr<const GigaAMAssets> assets_;
    std::unique_ptr<GigaAMWeights> weights_;
    std::unique_ptr<GigaAMRuntime> runtime_;
};

// The VAD checkpoint at `path`, or nullptr when it is not a GigaAM VAD (e.g. Silero).
std::shared_ptr<const GigaAMAssets> try_load_gigaam_vad_assets(const std::filesystem::path & path);

}  // namespace engine::models::gigaam_asr
