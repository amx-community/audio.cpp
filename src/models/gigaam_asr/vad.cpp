#include "engine/models/gigaam_asr/vad.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>

namespace engine::models::gigaam_asr {
namespace {

int64_t ceil_eps(double value) {
    return static_cast<int64_t>(std::ceil(value - 1e-9));
}

// _min_prob_cuts: split [start, end] into ceil((end - start) / limit) parts at the least likely frames, keeping
// `margin` from both ends; equal parts when no frame fits.
std::vector<double> min_prob_cuts(double start, double end, const std::vector<float> & probs, double steps_per_sec,
    double limit, double margin) {
    if (end - start <= limit) {
        return {};
    }
    const auto parts = static_cast<int64_t>(std::ceil((end - start) / limit));
    int64_t best = -1;
    for (int64_t k = ceil_eps((start + margin) * steps_per_sec); k < ceil_eps((end - margin) * steps_per_sec); ++k) {
        const double t = static_cast<double>(k) / steps_per_sec;
        if (static_cast<int64_t>(std::ceil((t - start) / limit)) + static_cast<int64_t>(std::ceil((end - t) / limit)) != parts) {
            continue;
        }
        if (k < static_cast<int64_t>(probs.size()) && (best < 0 || probs[static_cast<size_t>(k)] < probs[static_cast<size_t>(best)])) {
            best = k;
        }
    }
    std::vector<double> cuts;
    if (best < 0) {
        for (int64_t q = 1; q < parts; ++q) cuts.push_back(start + (end - start) * static_cast<double>(q) / static_cast<double>(parts));
        return cuts;
    }
    const double cut = static_cast<double>(best) / steps_per_sec;
    cuts = min_prob_cuts(start, cut, probs, steps_per_sec, limit, margin);
    cuts.push_back(cut);
    const auto right = min_prob_cuts(cut, end, probs, steps_per_sec, limit, margin);
    cuts.insert(cuts.end(), right.begin(), right.end());
    return cuts;
}

}  // namespace

std::vector<GigaAMVadSpan> gigaam_speech_timestamps(const std::vector<float> & probs, double step_sec, double duration,
    const GigaAMVadOptions & o) {
    const int64_t min_silence_steps = ceil_eps(o.min_silence / step_sec);
    const double steps_per_sec = 1.0 / step_sec;
    std::vector<GigaAMVadSpan> speeches;
    bool triggered = false;
    int64_t start = 0, temp_end = -1;
    for (int64_t step = 0; step < static_cast<int64_t>(probs.size()); ++step) {
        const float prob = probs[static_cast<size_t>(step)];
        if (prob >= o.threshold) {
            temp_end = -1;
            if (!triggered) {
                triggered = true;
                start = step;
            }
            continue;
        }
        if (prob < o.neg_threshold && triggered) {
            if (temp_end < 0) temp_end = step;
            if (step - temp_end + 1 < min_silence_steps) continue;
            if (static_cast<double>(temp_end - start) * step_sec > o.min_speech) {
                speeches.emplace_back(static_cast<double>(start) / steps_per_sec, static_cast<double>(temp_end) / steps_per_sec);
            }
            temp_end = -1;
            triggered = false;
        }
    }
    if (triggered && duration - static_cast<double>(start) / steps_per_sec > o.min_speech) {
        speeches.emplace_back(static_cast<double>(start) / steps_per_sec, duration);
    }
    return speeches;
}

std::vector<GigaAMVadSpan> gigaam_longform_segments(const std::vector<float> & probs, double step_sec, double total,
    const GigaAMVadOptions & o) {
    const auto speech = gigaam_speech_timestamps(probs, step_sec, total, o);
    const double inner = o.limit - std::max(2 * o.pad, o.merge_gap) - 0.001;
    const double margin = 0.1 * o.limit;
    std::vector<GigaAMVadSpan> segs;
    for (const auto & [start, end] : speech) {
        std::vector<double> edges{start};
        const auto cuts = min_prob_cuts(start, end, probs, 1.0 / step_sec, inner, margin);
        edges.insert(edges.end(), cuts.begin(), cuts.end());
        edges.push_back(end);
        for (size_t i = 0; i + 1 < edges.size(); ++i) segs.emplace_back(edges[i], edges[i + 1]);
    }
    std::vector<std::pair<size_t, size_t>> groups;
    for (size_t q = 0; q < segs.size(); ++q) {
        if (!groups.empty() && segs[q].first - segs[q - 1].second <= o.merge_gap + 1e-9) {
            groups.back().second = q;
        } else {
            groups.emplace_back(q, q);
        }
    }
    std::vector<GigaAMVadSpan> boundaries;
    for (const auto & [i, j] : groups) {
        double start = std::max(0.0, segs[i].first - o.pad);
        const double end = std::min(total, segs[j].second + o.pad);
        size_t k = i;
        while (end - start > o.limit + 1e-9) {
            // The widest pause whose middle keeps the segment within the limit (ties: later middle, later pause).
            bool found = false;
            std::tuple<double, double, size_t> best{0.0, 0.0, 0};
            for (size_t m = k; m < j; ++m) {
                const double mid = (segs[m].second + segs[m + 1].first) / 2;
                if (mid - start > o.limit + 1e-9) break;
                const std::tuple<double, double, size_t> candidate{segs[m + 1].first - segs[m].second, mid, m};
                if (!found || candidate > best) best = candidate;
                found = true;
            }
            if (!found) {
                throw std::runtime_error("GigaAM VAD could not split a segment within the limit");
            }
            boundaries.emplace_back(start, std::get<1>(best));
            start = std::get<1>(best);
            k = std::get<2>(best) + 1;
        }
        boundaries.emplace_back(start, end);
    }
    return boundaries;
}

GigaAMVad::GigaAMVad(std::shared_ptr<const GigaAMAssets> assets, core::ExecutionContext & execution)
    : assets_(std::move(assets)) {
    if (!assets_ || !assets_->vad) {
        throw std::runtime_error("GigaAMVad needs a GigaAM VAD checkpoint");
    }
    weights_ = load_gigaam_weights(*assets_, execution, assets::TensorStorageType::Native);
    runtime_ = std::make_unique<GigaAMRuntime>(*assets_, *weights_, execution);
}

double GigaAMVad::step_sec() const {
    return 4.0 * static_cast<double>(assets_->frontend->config().hop_length) / 16000.0;
}

std::vector<float> GigaAMVad::speech_probabilities(const std::vector<float> & mono, size_t threads) {
    const auto & stft = assets_->frontend->config();
    if (static_cast<int64_t>(mono.size()) < stft.n_fft) {
        return {};
    }
    const auto mel = assets_->frontend->extract(mono, threads);  // [1, mels, frames], center = false
    const int64_t mels = mel.shape.at(1), frames = mel.shape.at(2);
    const int64_t window = 4 * static_cast<int64_t>(std::llround(assets_->vad_window_sec / step_sec()));
    std::vector<float> probs;
    for (int64_t start = 0; start < frames; start += window) {
        const int64_t count = std::min(window, frames - start);
        audio::AudioTensor part;
        part.shape = {1, mels, count};
        part.values.resize(static_cast<size_t>(mels * count));
        for (int64_t m = 0; m < mels; ++m) {
            std::copy_n(mel.values.begin() + static_cast<std::ptrdiff_t>(m * frames + start), count,
                part.values.begin() + static_cast<std::ptrdiff_t>(m * count));
        }
        for (const float logit : runtime_->speech_logits(part)) {
            probs.push_back(1.0f / (1.0f + std::exp(-logit)));
        }
    }
    return probs;
}

std::vector<GigaAMVadSpan> GigaAMVad::segments(const std::vector<float> & mono, const GigaAMVadOptions & options,
    size_t threads) {
    const auto probs = speech_probabilities(mono, threads);
    return gigaam_longform_segments(probs, step_sec(), static_cast<double>(mono.size()) / 16000.0, options);
}

std::shared_ptr<const GigaAMAssets> try_load_gigaam_vad_assets(const std::filesystem::path & path) {
    try {
        auto assets = load_gigaam_assets(path);
        return assets->vad ? assets : nullptr;
    } catch (const std::exception &) {
        return nullptr;
    }
}

}  // namespace engine::models::gigaam_asr
