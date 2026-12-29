#include "engine/community_models/gigaedge_tts/russian_text.h"
#include "engine/framework/text/codepoints.h"

#include <iostream>
#include <string>

namespace {

int failures = 0;

void expect_equal(const std::string & got, const std::string & want, const char * what) {
    if (got != want) {
        std::cerr << what << ": got '" << got << "', expected '" << want << "'\n";
        ++failures;
    }
}

void expect(bool ok, const char * what) {
    if (!ok) {
        std::cerr << what << "\n";
        ++failures;
    }
}

std::string spans(const std::string & text) {
    std::string out;
    for (const auto & span : engine::models::gigaedge_tts::split_russian_spans(text)) {
        out += std::string(span.russian ? "R" : "-") + (span.line_begin ? "^" : "") + "[" + span.text + "]";
    }
    return out;
}

}  // namespace

// Answers like the real stage: nothing in front of the first word, a capital letter at the start, a full stop at the
// end, a mark in every "замок", "5" in words.
struct FakeStage {
    std::string operator()(const std::string & text) const {
        using namespace engine::text;
        auto in = utf8_to_utf32(text);
        const std::u32string marks = U" .,;:!?…)»—";
        in.erase(0, in.find_first_not_of(marks));
        const bool question = in.back() == U'?';
        in.erase(in.find_last_not_of(marks) + 1);
        std::u32string out;
        for (const char32_t c : in) {
            out += c == U'5' ? std::u32string(U"пять") : std::u32string(1, c);
        }
        for (size_t at = 0; (at = out.find(U"замок", at)) != std::u32string::npos; at += 1) {
            out.insert(at + 2, 1, char32_t{0x0301});
        }
        if (out.front() >= 0x0430 && out.front() <= 0x044F) {
            out.front() -= 0x20;
        }
        return utf32_to_utf8(out) + (question ? "?" : ".");
    }
};

int main() {
    using namespace engine::models::gigaedge_tts;
    const std::string acute = "\xCC\x81";

    expect_equal(plus_to_acute_marks("з+амок, зам+ок."), "за" + acute + "мок, замо" + acute + "к.", "marks");
    expect_equal(plus_to_acute_marks("+на ст+ол ещ+ё"), "+на стол ещё", "one vowel, yo, a mark before a consonant");
    expect_equal(plus_to_acute_marks("2 + 2, а+"), "2 + 2, а+", "a plus that is no mark");
    expect_equal(plus_to_acute_marks(""), "", "empty");

    expect_equal(acute_to_plus_marks("за" + acute + "мок"), "з+амок", "back to plus");
    expect_equal(acute_to_plus_marks("з+а" + acute + "мок"), "з+амок", "both marks");
    expect_equal(acute_to_plus_marks(acute + "cafe" + acute), "cafe", "acute on other letters");
    expect_equal(plus_to_acute_marks(acute_to_plus_marks("гитха" + acute + "б")), "гитха" + acute + "б", "round trip");

    expect_equal(acute_to_plus_marks("ЗА" + acute + "МОК и ЗАМОК"), "з+амок и ЗАМОК", "a marked word in capitals");
    expect_equal(acute_to_plus_marks("З+АМОК"), "з+амок", "a plus in capitals");
    expect_equal(acute_to_plus_marks("Ива" + acute + "нов"), "Ив+анов", "one capital stays");

    expect_equal(spans("Привет! Как дела?"), "R^[Привет! Как дела?]", "one span");
    expect_equal(spans("Мы в городе Київ. Там тепло."), "-^[Мы в городе Київ.]R[Там тепло.]", "another Cyrillic language");
    expect_equal(spans("Он сказал «да». Hello my dear friend. И ушёл."),
                 "R^[Он сказал «да».]-[Hello my dear friend.]R[И ушёл.]", "a Latin sentence");
    expect_equal(spans("GPU. Версия 0.9.9 на GPU."), "R^[GPU. Версия 0.9.9 на GPU.]", "Latin words");
    expect_equal(spans("Первая\n\nВторая строка\nи её конец.\nТретья"),
                 "R^[Первая]R^[Вторая строка\nи её конец.]R^[Третья]", "lines");
    expect_equal(spans("- хлеб\n- молоко"), "R^[- хлеб]R^[- молоко]", "a list");
    expect_equal(spans("Буква α здесь. Ок 🍕!"), "-^[Буква α здесь.]R[Ок 🍕!]", "Greek is a letter, emoji is not");
    expect_equal(spans(" \n "), "", "blank");

    expect(is_russian_text("ru", "GPU"), "named language, short");
    expect(is_russian_text("Russian", "Привет"), "named language, long");
    expect(!is_russian_text("en", "Привет"), "another language");
    expect(is_russian_text("Auto", "Привет, GPU!"), "auto, Russian");
    expect(is_russian_text("", "Привет"), "no language, Russian");
    expect(!is_russian_text("auto", "Hello"), "auto, no Cyrillic");
    expect(!is_russian_text("auto", "Привіт"), "auto, another Cyrillic language");

    expect(is_russian_text("ru-RU", "GPU"), "a locale");
    expect(is_russian_text("rus", "GPU"), "a three-letter code");
    expect(!is_russian_text("nonsense", "Привет"), "an unknown language");

    expect_equal(acute_to_plus_marks(acute + acute + "Привет"), "Привет", "marks before the first letter");
    expect_equal(acute_to_plus_marks(acute), "", "a mark alone");

    FakeStage stage;
    const std::vector<std::string> markup = {"[breath]", "[laughter]", "<strong>", "</strong>"};
    const auto prepared = [&](const std::string & text) {
        return normalize_around_markup(stage, text, markup);
    };
    expect_equal(prepared("Привет [laughter] как дела?"), "Привет [laughter] как дела?", "a token inside a sentence");
    expect_equal(prepared("[breath]замок, [breath] Кто там?"), "[breath]за" + acute + "мок, [breath] Кто там?", "tokens at the start");
    expect_equal(prepared("Он сказал <strong>замок</strong>, громко"), "Он сказал <strong>за" + acute + "мок</strong>, громко.",
                 "a pair of tokens");
    expect_equal(prepared("Да <strong>важно</strong>, а это нет."), "Да <strong>важно</strong>, а это нет.", "a comma after a token");
    expect_equal(prepared("Он ушёл</strong>. Она осталась"), "Он ушёл</strong>. Она осталась.", "a sentence end after a token");
    expect_equal(prepared("Да [breath]... нет"), "Да [breath]... нет.", "dots after a token");
    expect_equal(prepared("Да [breath] — нет"), "Да [breath] — нет.", "a dash after a token");
    expect_equal(prepared("Уже [breath] 5 рублей"), "Уже [breath] пять рублей.", "a number inside a sentence");
    expect_equal(prepared("Да. [breath] 5 рублей"), "Да. [breath] Пять рублей.", "a number at the start of a sentence");
    expect_equal(prepared("[breath] 5 рублей"), "[breath] Пять рублей.", "a number at the start of the text");
    expect_equal(prepared("Да [breath] -5 рублей"), "Да [breath] -пять рублей.", "a minus is not punctuation");
    expect_equal(prepared("[breath]"), "[breath]", "a token alone");
    expect_equal(prepared("Привет"), "Привет.", "no tokens");

    if (failures == 0) {
        std::cout << "gigaedge_russian_text_test passed\n";
    }
    return failures == 0 ? 0 : 1;
}
