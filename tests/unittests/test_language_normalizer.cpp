#include "engine/framework/runtime/errors.h"
#include "engine/framework/text/language_normalizer.h"

#include "test_assert.h"

#include <iostream>
#include <memory>
#include <string>
#include <vector>

using engine::test::require_eq;

namespace {

// Takes the texts with an exclamation mark, whatever their language.
class Shouting final : public engine::text::TextNormalizer {
public:
    bool accepts(const std::string &, const std::string & text) const override {
        return text.find('!') != std::string::npos;
    }
    std::string normalize(const std::string & text, const std::vector<std::string> & markup) override {
        return text == "!" ? std::string() : text + "/" + std::to_string(markup.size());
    }
};

template <typename Call>
std::string error_of(Call && call) {
    try {
        call();
    } catch (const std::exception & error) {
        return error.what();
    }
    return {};
}

}  // namespace

int main() {
    try {
        engine::text::LanguageNormalizer plain;
        const std::string russian = "Встреча 05.12.2026, цена 5 руб.";
        const std::string spoken = "Встреча пятого декабря две тысячи двадцать шестого года, цена пять рублей.";
        for (const char * language : {"ru", "Russian", "rus", "ru-RU"}) {
            require_eq(plain.normalize(russian, language), spoken, std::string("language ") + language);
        }
        for (const char * language : {"", "auto", "Auto", "pt", "yue", "nonsense"}) {
            require_eq(plain.normalize(russian, language), russian, std::string("no pack: '") + language + "'");
        }
        require_eq(plain.normalize("I have 2 cats.", "English"), std::string("I have two cats."), "another language in one session");
        require_eq(plain.normalize("省了1/3的电费", "zh"), std::string("省了三分之一的电费"), "Chinese");
        require_eq(plain.normalize(russian, "ru"), spoken, "back to the first language");
        require_eq(plain.normalize("", "ru"), std::string(), "empty");

        engine::text::LanguageNormalizer model({"[breath]", "[AA]", "[AA1]", "<strong>", "</strong>"});
        require_eq(model.normalize("[breath]2 cats [AA1] <strong>3</strong> dogs", "en"),
                   std::string("[breath]two cats [AA1] <strong>three</strong> dogs"), "control tokens stay");
        require_eq(model.normalize("[breath]", "en"), std::string("[breath]"), "a token alone");

        bool refused = false;
        try {
            plain.normalize("\xC3\x28", "ru");
        } catch (const engine::runtime::InvalidRequestError &) {
            refused = true;
        }
        require_eq(refused, true, "broken UTF-8 is an error of the request");

        namespace text = engine::text;
        text::LanguageNormalizer packs;
        require_eq(packs.enabled({}), false, "packs are opt-in");
        require_eq(packs.enabled({{"text_normalization", "true"}}), true, "packs asked for");
        engine::runtime::SessionOptions options;
        require_eq(text::text_normalizer_from_options(options, "fam") == nullptr, true, "no normalizer named");
        options.options["fam.text_normalizer_path"] = "x.gguf";
        require_eq(error_of([&] { text::text_normalizer_from_options(options, "fam"); }).empty(), false, "a path without a name");
        options.options["fam.text_normalizer"] = "shouting";
        require_eq(error_of([&] { text::text_normalizer_from_options(options, "fam"); }).find("no text normalizer 'shouting'") !=
                       std::string::npos, true, "an unknown name is an error");
        std::string path;
        text::register_text_normalizer("shouting", [&path](const text::TextNormalizerConfig & config) {
            path = config.model_path.u8string();
            return std::unique_ptr<text::TextNormalizer>(new Shouting());
        });
        model.use(text::text_normalizer_from_options(options, "fam"));
        require_eq(path, std::string("x.gguf"), "the path reaches the factory");
        require_eq(model.enabled({}), true, "on by default with a normalizer");
        require_eq(model.enabled({{"text_normalization", "false"}}), false, "a request turns it off");
        require_eq(model.normalize("2 cats!", "en"), std::string("2 cats!/5"), "the normalizer comes first and gets the tokens");
        require_eq(model.normalize("2 cats", "en"), std::string("two cats"), "the pack reads what it does not take");
        require_eq(model.normalize("!", "en"), std::string("!"), "an empty answer keeps the text");
        std::cout << "language_normalizer_test passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
