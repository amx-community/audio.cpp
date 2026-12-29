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

    // Asked before the packs; it takes the texts it accepts. nullptr: the packs only.
    void use(std::unique_ptr<TextNormalizer> normalizer);
    // The request option text_normalization. Not set: true with a normalizer of its own, false with the packs only.
    bool enabled(const std::unordered_map<std::string, std::string> & request_options) const;

    // language: any name or code of text/language.h. The text comes back as it is when the language is empty or "auto",
    // or has no pack. Throws InvalidRequestError for a text the pack refuses (broken UTF-8, a number too long to read).
    std::string normalize(const std::string & text, const std::string & language);

private:
    std::vector<std::string> markup_;
    std::unique_ptr<TextNormalizer> normalizer_;
    std::map<std::string, normalization::Frontend> frontends_;
};

}  // namespace engine::text
