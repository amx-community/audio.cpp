#include "engine/community_models/gigaedge_tts/russian_normalizer.h"

#include "engine/community_models/gigaedge_tts/assets.h"
#include "engine/community_models/gigaedge_tts/frontend.h"
#include "engine/community_models/gigaedge_tts/russian_text.h"
#include "engine/community_models/gigaedge_tts/text_models.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/text_normalizer.h"

#include <memory>
#include <string>
#include <vector>

namespace engine::models::gigaedge_tts {
namespace {

constexpr int kSentencePauseMs = 500;
// The limit of the acoustic model does not apply here; this one keeps a sentence inside the 512 tokens of the homograph
// models.
constexpr int kMaxSentenceChars = 1000;

// The text stage of GigaEdge TTS alone: its acoustic model is neither loaded nor run.
class GigaEdgeRussianNormalizer final : public text::TextNormalizer {
public:
    explicit GigaEdgeRussianNormalizer(const text::TextNormalizerConfig & config)
        : assets_(load_gigaedge_tts_assets(config.model_path)), models_(assets_, cpu_backend(config.backend)) {
        FrontendOptions options;
        options.text_data_path = config.data_path;
        options.sentence_pause_ms = kSentencePauseMs;
        options.max_sentence_chars = kMaxSentenceChars;
        options.homograph_surer_model = true;
        options.models = models_.files();
        options.make_model = [this](const std::string & name) { return models_.make(name); };
        frontend_ = std::make_unique<GigaEdgeFrontend>(*assets_, options);
        if (debug::trace_log_enabled()) {
            frontend_->set_homograph_log([](const std::string & line) {
                debug::trace_log_scalar("gigaedge_tts.normalizer.homograph", line);
            });
        }
    }

    bool accepts(const std::string & language, const std::string & text) const override {
        return is_russian_text(language, text);
    }

    std::string normalize(const std::string & text, const std::vector<std::string> & markup) override {
        return normalize_around_markup([this](const std::string & piece) { return normalize_text(piece); }, text, markup);
    }

private:
    std::string normalize_text(const std::string & text) const {
        std::string out;
        for (const auto & span : split_russian_spans(text)) {
            const auto prepared = span.russian ? prepare_span(span.text) : span.text;
            if (prepared.empty()) {
                continue;
            }
            if (!out.empty()) {
                out += span.line_begin ? '\n' : ' ';
            }
            out += prepared;
        }
        return out;
    }

    // The text models are small and tested on the CPU only; the session may run on any backend.
    static core::BackendConfig cpu_backend(const core::BackendConfig & session) {
        core::BackendConfig out;
        out.threads = session.threads;
        return out;
    }

    std::string prepare_span(const std::string & text) const {
        std::string out;
        bool sentence_begin = true;
        for (const auto & sentence : frontend_->normalize(acute_to_plus_marks(text))) {
            auto marked = text::utf8_to_utf32(plus_to_acute_marks(frontend_->prepare(sentence.text).stressed));
            // The stage writes in lower case; the model it feeds learned sentences that begin with a capital letter.
            for (auto & c : marked) {
                if (!sentence_begin) {
                    break;
                }
                if (c >= 0x0430 && c <= 0x044F) {
                    c -= 0x20;
                    break;
                }
                if (c == 0x0451) {
                    c = 0x0401;
                    break;
                }
            }
            // A piece cut out of a longer sentence ends with a dot that is not in the text, and has a shorter pause.
            sentence_begin = sentence.pause_after_ms == 0 || sentence.pause_after_ms == kSentencePauseMs;
            if (!sentence_begin && !marked.empty() && marked.back() == U'.') {
                marked.back() = U',';
            }
            if (!out.empty()) {
                out += ' ';
            }
            out += text::utf32_to_utf8(marked);
        }
        return out;
    }

    std::shared_ptr<const GigaEdgeTtsAssets> assets_;
    GigaEdgeTextModels models_;
    std::unique_ptr<GigaEdgeFrontend> frontend_;
};

}  // namespace

void register_russian_normalizer() {
    text::register_text_normalizer("gigaedge_tts", {"ru"}, [](const text::TextNormalizerConfig & config) {
        return std::unique_ptr<text::TextNormalizer>(new GigaEdgeRussianNormalizer(config));
    });
}

}  // namespace engine::models::gigaedge_tts
