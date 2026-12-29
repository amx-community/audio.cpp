#pragma once

#include "engine/framework/core/backend.h"
#include "engine/framework/runtime/session.h"

#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace engine::text {

// A normalizer used in place of the built-in pack of a language. A model family or a library offers it by name.
class TextNormalizer {
public:
    virtual ~TextNormalizer() = default;
    // Whether it takes this text. language: as in the request, so it may be empty or "auto".
    virtual bool accepts(const std::string & language, const std::string & text) const = 0;
    // markup: the control tokens of the model that will read the text; they come back untouched.
    virtual std::string normalize(const std::string & text, const std::vector<std::string> & markup) = 0;
};

struct TextNormalizerConfig {
    std::filesystem::path model_path;
    std::filesystem::path data_path; // optional data of the normalizer; empty: none
    core::BackendConfig backend;     // of the session that asks
};
using TextNormalizerFactory = std::function<std::unique_ptr<TextNormalizer>(const TextNormalizerConfig & config)>;

// A build may leave a family out, so families register themselves here and need no link dependency on each other.
void register_text_normalizer(const std::string & name, TextNormalizerFactory factory);
std::unique_ptr<TextNormalizer> make_text_normalizer(const std::string & name, const TextNormalizerConfig & config);

// The normalizer named by the session options <family>.text_normalizer, .text_normalizer_path and
// .text_normalizer_data_path; nullptr when none is named.
std::unique_ptr<TextNormalizer> text_normalizer_from_options(const runtime::SessionOptions & options, const std::string & family);

}  // namespace engine::text
