#include "engine/framework/text/text_normalizer.h"

#include "engine/framework/text/language.h"

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace engine::text {
namespace {

constexpr const char * kBuiltin = "builtin";

struct Offer {
    std::vector<std::string> languages;
    TextNormalizerFactory factory;
};

struct Registry {
    std::mutex mutex;
    std::map<std::string, Offer> offers;
};

Registry & registry() {
    static Registry instance;
    return instance;
}

std::string joined(const std::vector<std::string> & items) {
    std::string out;
    for (const auto & item : items) {
        out += (out.empty() ? "" : ", ") + item;
    }
    return out;
}

Offer find_offer(const std::string & name) {
    auto & known = registry();
    const std::lock_guard<std::mutex> lock(known.mutex);
    const auto found = known.offers.find(name);
    if (found != known.offers.end()) {
        return found->second;
    }
    std::vector<std::string> names = {kBuiltin};
    for (const auto & [key, offer] : known.offers) {
        names.push_back(key);
    }
    throw std::runtime_error("this build has no text normalizer '" + name + "'; available: " + joined(names));
}

}  // namespace

std::string language_tag(const std::string & language) {
    const auto key = language_key(language);
    if (key.empty() || key == "auto") {
        return {};
    }
    try {
        return resolve_language(language, LanguageFormat::ISO2);
    } catch (const std::invalid_argument &) {
        return key;
    }
}

void register_text_normalizer(const std::string & name, std::vector<std::string> languages, TextNormalizerFactory factory) {
    auto & known = registry();
    const std::lock_guard<std::mutex> lock(known.mutex);
    known.offers[name] = {std::move(languages), std::move(factory)};
}

std::map<std::string, runtime::TextNormalizerChoice> parse_text_normalizers(
    const io::json::Value & value, const std::filesystem::path & base) {
    if (!value.is_object()) {
        throw std::runtime_error("text_normalizers must be an object: language -> normalizer");
    }
    std::map<std::string, runtime::TextNormalizerChoice> out;
    for (const auto & [language, entry] : value.as_object()) {
        const std::string where = "text_normalizers." + language;
        const auto tag = language_tag(language);
        if (tag.empty()) {
            throw std::runtime_error(where + ": name a language");
        }
        runtime::TextNormalizerChoice choice;
        if (entry.is_string()) {
            choice.name = entry.as_string();
        } else if (entry.is_object()) {
            for (const auto & [key, item] : entry.as_object()) {
                if (!item.is_string()) {
                    throw std::runtime_error(where + "." + key + " must be a string");
                }
                const auto path = [&, &text = item.as_string()] {
                    const auto given = std::filesystem::u8path(text);
                    return given.empty() || given.is_absolute() || base.empty() ? given : base / given;
                };
                if (key == "name") {
                    choice.name = item.as_string();
                } else if (key == "path") {
                    choice.path = path();
                } else if (key == "data_path") {
                    choice.data_path = path();
                } else {
                    throw std::runtime_error(where + " has an unknown key: " + key);
                }
            }
        } else {
            throw std::runtime_error(where + " must be a name or an object");
        }
        if (choice.name.empty()) {
            throw std::runtime_error(where + " needs a name");
        }
        if (!out.emplace(tag, std::move(choice)).second) {
            throw std::runtime_error(where + ": the language is given twice");
        }
    }
    return out;
}

TextNormalizers make_text_normalizers(const runtime::SessionOptions & options, const std::string & family) {
    auto choices = options.text_normalizers;
    const auto own = options.options.find(family + ".text_normalizers");
    if (own != options.options.end() && !own->second.empty()) {
        for (auto & [tag, choice] : parse_text_normalizers(io::json::parse(own->second))) {
            choices[tag] = std::move(choice);
        }
    }
    TextNormalizers out;
    for (const auto & [tag, choice] : choices) {
        if (choice.name == kBuiltin) {
            continue;
        }
        const auto offer = find_offer(choice.name);
        if (std::find(offer.languages.begin(), offer.languages.end(), tag) == offer.languages.end()) {
            throw std::runtime_error("the text normalizer '" + choice.name + "' does not read '" + tag + "', only: " +
                                     joined(offer.languages));
        }
        out[tag] = offer.factory({choice.path, choice.data_path, options.backend});
    }
    return out;
}

}  // namespace engine::text
