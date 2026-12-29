#pragma once

#include "engine/framework/core/backend.h"
#include "engine/framework/io/json.h"
#include "engine/framework/runtime/session.h"

#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace engine::text {

// A normalizer that reads a language in place of its built-in pack. A model family or a library offers it by name.
class TextNormalizer {
public:
    virtual ~TextNormalizer() = default;
    // Whether it takes this text; the built-in pack reads the rest. language: as in the request, so when it is empty or
    // "auto" the normalizer tells its own language by the text.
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
using TextNormalizers = std::map<std::string, std::unique_ptr<TextNormalizer>>; // by language_tag()

// The key of a language: its ISO 639-1 code where it has one. Empty for an empty language and "auto".
std::string language_tag(const std::string & language);

// A build may leave a family out, so families register themselves here and need no link dependency on each other.
// languages: the codes it can read.
void register_text_normalizer(const std::string & name, std::vector<std::string> languages, TextNormalizerFactory factory);

// {"<language>": "<name>"} or {"<language>": {"name": ..., "path": ..., "data_path": ...}}. The name "builtin" is the
// built-in pack. Relative paths are resolved against base; empty: left as they are.
std::map<std::string, runtime::TextNormalizerChoice> parse_text_normalizers(
    const io::json::Value & value, const std::filesystem::path & base = {});

// The normalizers of a session: SessionOptions::text_normalizers, and over them, language by language, the session option
// <family>.text_normalizers (the same JSON object as a string).
TextNormalizers make_text_normalizers(const runtime::SessionOptions & options, const std::string & family);

}  // namespace engine::text
