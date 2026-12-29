#pragma once

#include "engine/framework/text/TN/frontend.h"
#include "engine/framework/text/text_normalizer.h"

#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace engine::text {

// The shared text normalization (text/TN) for a model that takes the language with every request: numbers, dates, money
// and units become words of that language. A pack is built on its first use and kept.
class LanguageNormalizer {
public:
    // markup: the control tokens the tokenizer of the model reads inside a text ("[breath]"). They come back untouched.
    explicit LanguageNormalizer(std::vector<std::string> markup = {});

    // Read their languages in place of the packs; a text its normalizer does not accept goes to the pack.
    void use(TextNormalizers normalizers);
    // The request option text_normalization. Not set: true with a normalizer in use, false with the packs only.
    bool enabled(const std::unordered_map<std::string, std::string> & request_options) const;

    // language: any name or code of text/language.h. When it is empty or "auto" only a normalizer in use that knows its
    // language by the text reads it; otherwise, and for a language without a pack, the text comes back as it is. A text nobody can read (broken UTF-8, a
    // number too long) is an InvalidRequestError when the request asked for normalization itself (asked), and comes back
    // as it is when it is on by default.
    std::string normalize(const std::string & text, const std::string & language, bool asked = true);
    static bool asked(const std::unordered_map<std::string, std::string> & request_options);

private:
    TextNormalizer * normalizer_for(const std::string & text, const std::string & language) const;

    std::vector<std::string> markup_;
    TextNormalizers normalizers_;
    std::map<std::string, normalization::Frontend> frontends_;
};

}  // namespace engine::text
