#include "engine/framework/text/language_normalizer.h"

#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/text/TN/languages.h"

#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace engine::text {
namespace {

namespace tn = normalization;

tn::Rule markup_rule(std::vector<std::string> tokens) {
    constexpr int kPriority = 1000;
    return tn::Rule("model.markup", kPriority, [tokens = std::move(tokens)](const tn::Context & context) -> std::optional<tn::Match> {
        const auto rest = context.text.substr(context.offset);
        size_t size = 0;
        for (const auto & token : tokens) {
            if (token.size() > size && rest.substr(0, token.size()) == token) {
                size = token.size();
            }
        }
        if (size == 0) {
            return std::nullopt;
        }
        return tn::Match{size, tn::Protected{std::string(rest.substr(0, size))}};
    }, tn::RulePhase::Protect);
}

}  // namespace

LanguageNormalizer::LanguageNormalizer(std::vector<std::string> markup) : markup_(std::move(markup)) {}

void LanguageNormalizer::use(TextNormalizers normalizers) {
    normalizers_ = std::move(normalizers);
}

TextNormalizer * LanguageNormalizer::normalizer_for(const std::string & text, const std::string & language) const {
    const auto tag = language_tag(language);
    for (const auto & [key, normalizer] : normalizers_) {
        if ((tag.empty() || tag == key) && normalizer->accepts(language, text)) {
            return normalizer.get();
        }
    }
    return nullptr;
}

bool LanguageNormalizer::enabled(const std::unordered_map<std::string, std::string> & request_options) const {
    const auto value = runtime::find_option(request_options, {"text_normalization"});
    return value ? runtime::parse_bool_option(*value, "text_normalization") : !normalizers_.empty();
}

bool LanguageNormalizer::asked(const std::unordered_map<std::string, std::string> & request_options) {
    return runtime::find_option(request_options, {"text_normalization"}).has_value();
}

std::string LanguageNormalizer::normalize(const std::string & text, const std::string & language, bool asked) {
    const auto refused = [&](const std::exception & error) {
        if (asked) {
            throw runtime::InvalidRequestError(std::string("text_normalization: ") + error.what());
        }
        return text;
    };
    try {
        if (auto * normalizer = normalizer_for(text, language)) {
            auto out = normalizer->normalize(text, markup_);
            return out.empty() ? text : out;
        }
        const auto tag = language_tag(language);
        if (!tn::has_language(tag)) {
            return text;
        }
        auto found = frontends_.find(tag);
        if (found == frontends_.end()) {
            auto pack = tn::make_language(tag);
            if (!markup_.empty()) {
                pack.add_rules({markup_rule(markup_)});
            }
            found = frontends_.try_emplace(tag, std::move(pack)).first;
        }
        return found->second.normalize(tn::normalize_unicode(text, tn::UnicodeForm::NFC));
    } catch (const std::invalid_argument & error) {
        return refused(error);
    } catch (const std::out_of_range & error) {
        return refused(error);
    }
}

}  // namespace engine::text
