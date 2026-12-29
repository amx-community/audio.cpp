#include "engine/framework/text/text_normalizer.h"

#include "engine/framework/runtime/options.h"

#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace engine::text {
namespace {

struct Registry {
    std::mutex mutex;
    std::map<std::string, TextNormalizerFactory> factories;
};

Registry & registry() {
    static Registry instance;
    return instance;
}

}  // namespace

void register_text_normalizer(const std::string & name, TextNormalizerFactory factory) {
    auto & known = registry();
    const std::lock_guard<std::mutex> lock(known.mutex);
    known.factories[name] = std::move(factory);
}

std::unique_ptr<TextNormalizer> make_text_normalizer(const std::string & name, const TextNormalizerConfig & config) {
    TextNormalizerFactory factory;
    std::string available;
    {
        auto & known = registry();
        const std::lock_guard<std::mutex> lock(known.mutex);
        for (const auto & [key, value] : known.factories) {
            available += (available.empty() ? "" : ", ") + key;
            if (key == name) {
                factory = value;
            }
        }
    }
    if (!factory) {
        throw std::runtime_error("this build has no text normalizer '" + name + "'; available: " +
                                 (available.empty() ? "none" : available));
    }
    return factory(config);
}

std::unique_ptr<TextNormalizer> text_normalizer_from_options(const runtime::SessionOptions & options, const std::string & family) {
    const std::string key = family + ".text_normalizer";
    const auto value = [&](const std::string & name) {
        const auto found = options.options.find(name);
        return found == options.options.end() ? std::string() : found->second;
    };
    const auto name = value(key);
    TextNormalizerConfig config;
    config.model_path = std::filesystem::u8path(value(key + "_path"));
    config.data_path = std::filesystem::u8path(value(key + "_data_path"));
    config.backend = options.backend;
    if (name.empty()) {
        if (!config.model_path.empty() || !config.data_path.empty()) {
            throw std::runtime_error(key + "_path and " + key + "_data_path need " + key);
        }
        return nullptr;
    }
    return make_text_normalizer(name, config);
}

}  // namespace engine::text
