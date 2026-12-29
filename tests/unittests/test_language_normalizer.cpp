#include "engine/framework/runtime/errors.h"
#include "engine/framework/text/language_normalizer.h"

#include "test_assert.h"

#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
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

// Refuses every text, like a normalizer that meets broken UTF-8.
class Picky final : public engine::text::TextNormalizer {
public:
    bool accepts(const std::string &, const std::string &) const override { return true; }
    std::string normalize(const std::string &, const std::vector<std::string> &) override {
        throw std::invalid_argument("cannot read this");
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
        namespace json = engine::io::json;
        text::LanguageNormalizer packs;
        require_eq(packs.enabled({}), false, "packs are opt-in");
        require_eq(packs.enabled({{"text_normalization", "true"}}), true, "packs asked for");
        packs.use({});
        require_eq(packs.enabled({}), false, "no normalizer changes nothing");

        const auto parse = [](const std::string & value) { return text::parse_text_normalizers(json::parse(value), "/cfg"); };
        const auto chosen = parse(R"({"English": "shouting", "ru-RU": {"name": "loud", "path": "a.gguf", "data_path": "/d"}})");
        require_eq(chosen.size(), size_t{2}, "two languages");
        require_eq(chosen.at("en").name, std::string("shouting"), "a name alone");
        require_eq(chosen.at("ru").path == std::filesystem::path("/cfg") / "a.gguf", true, "a relative path starts at the base");
        require_eq(chosen.at("ru").data_path == std::filesystem::path("/d"), true, "an absolute path stays");
        for (const char * bad : {R"([])", R"({"": "a"})", R"({"auto": "a"})", R"({"ru": ""})", R"({"ru": {"path": "a"}})", R"({"ru": 1})",
                                 R"({"ru": {"name": "a", "file": "b"}})", R"({"ru": "a", "Russian": "b"})"}) {
            require_eq(error_of([&] { parse(bad); }).empty(), false, std::string("refused: ") + bad);
        }

        engine::runtime::SessionOptions options;
        require_eq(text::make_text_normalizers(options, "fam").empty(), true, "none chosen");
        options.text_normalizers = text::parse_text_normalizers(json::parse(R"({"en": {"name": "shouting", "path": "x.gguf"}})"));
        require_eq(error_of([&] { text::make_text_normalizers(options, "fam"); }).find("no text normalizer 'shouting'") !=
                       std::string::npos, true, "an unknown name is an error");
        std::string path;
        text::register_text_normalizer("shouting", {"en", "de"}, [&path](const text::TextNormalizerConfig & config) {
            path = config.model_path.u8string();
            return std::unique_ptr<text::TextNormalizer>(new Shouting());
        });
        model.use(text::make_text_normalizers(options, "fam"));
        require_eq(path, std::string("x.gguf"), "the path reaches the factory");
        require_eq(model.enabled({}), true, "on by default with a normalizer");
        require_eq(model.enabled({{"text_normalization", "false"}}), false, "a request turns it off");
        require_eq(model.normalize("2 cats!", "en"), std::string("2 cats!/5"), "the normalizer reads its language and gets the tokens");
        require_eq(model.normalize("2 cats!", "auto"), std::string("2 cats!/5"), "without a language it goes by the text");
        require_eq(model.normalize("2 cats", "en"), std::string("two cats"), "the pack reads what it does not take");
        require_eq(model.normalize("2 Katzen!", "de"), std::string("zwei Katzen!"), "another language keeps its pack");
        require_eq(model.normalize("!", "en"), std::string("!"), "an empty answer keeps the text");

        const std::string id = "身份证号110101199003077777";
        require_eq(error_of([&] { model.normalize(id, "zh"); }).empty(), false, "asked: a number the pack refuses is an error");
        require_eq(model.normalize(id, "zh", text::LanguageNormalizer::asked({})), id, "on by default: it stays as it is");
        require_eq(text::LanguageNormalizer::asked({{"text_normalization", "false"}}), true, "the request has the option");
        refused = false;
        try {
            text::LanguageNormalizer strict;
            text::register_text_normalizer("picky", {"en"}, [](const text::TextNormalizerConfig &) {
                return std::unique_ptr<text::TextNormalizer>(new Picky());
            });
            engine::runtime::SessionOptions picky;
            picky.text_normalizers = text::parse_text_normalizers(json::parse(R"({"en": "picky"})"));
            strict.use(text::make_text_normalizers(picky, "fam"));
            require_eq(strict.normalize("x", "en", false), std::string("x"), "a refusal of a normalizer, on by default");
            strict.normalize("x", "en");
        } catch (const engine::runtime::InvalidRequestError &) {
            refused = true;
        }
        require_eq(refused, true, "a refusal of a normalizer is an error of the request");

        options.options["fam.text_normalizers"] = R"({"en": "builtin", "de": "shouting"})";
        const auto own = text::make_text_normalizers(options, "fam");
        require_eq(own.size() == 1 && own.count("de") == 1, true, "the option of the family wins, language by language");
        require_eq(text::make_text_normalizers(options, "other").count("en"), size_t{1}, "the other family keeps the common choice");
        options.options["fam.text_normalizers"] = R"({"fr": "shouting"})";
        require_eq(error_of([&] { text::make_text_normalizers(options, "fam"); }).find("does not read 'fr'") != std::string::npos,
                   true, "a language it cannot read is an error");
        std::cout << "language_normalizer_test passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
