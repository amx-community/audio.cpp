#include "engine/community_models/gigaedge_tts/russian_text.h"

#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/language.h"

#include <algorithm>

namespace engine::models::gigaedge_tts {
namespace {

using text::is_ascii_alnum;
using text::is_ascii_alpha;
using text::utf32_to_utf8;
using text::utf8_to_utf32;
using Normalize = std::function<std::string(const std::string &)>;

constexpr char32_t kAcute = 0x0301;

bool is_russian_letter(char32_t c) {
    return (c >= 0x0410 && c <= 0x044F) || c == 0x0401 || c == 0x0451;
}

bool is_russian_capital(char32_t c) {
    return (c >= 0x0410 && c <= 0x042F) || c == 0x0401;
}

char32_t russian_lower(char32_t c) {
    return c == 0x0401 ? 0x0451 : is_russian_capital(c) ? c + 0x20 : c;
}

// Letters the Russian stage has no reading for: other alphabets and Latin letters with diacritics. Symbols and emoji are not letters: it drops them, nobody speaks them.
bool is_foreign_letter(char32_t c) {
    if (is_russian_letter(c) || c == kAcute) {
        return false;
    }
    return (c >= 0x00C0 && c <= 0x02AF && c != 0x00D7 && c != 0x00F7) || (c >= 0x0370 && c <= 0x1FFF) ||
        (c >= 0x2C00 && c <= 0x2DFF) || (c >= 0x2E80 && c <= 0xD7FF && !(c >= 0x3000 && c <= 0x303F)) ||
        (c >= 0xF900 && c <= 0xFDFF) || (c >= 0xFE70 && c <= 0xFEFE) || (c >= 0x20000 && c <= 0x3FFFF);
}

bool is_space(char32_t c) {
    return c == U' ' || c == U'\t' || c == U'\r' || c == U'\n' || c == 0x00A0;
}

bool reads_as_russian(const std::u32string & sentence) {
    bool russian = false;
    size_t latin_words = 0;
    bool in_word = false;
    for (const char32_t c : sentence) {
        if (is_foreign_letter(c)) {
            return false;
        }
        russian = russian || is_russian_letter(c);
        latin_words += is_ascii_alpha(c) && !in_word ? 1 : 0;
        in_word = is_ascii_alpha(c);
    }
    constexpr size_t kLatinSentenceWords = 3;
    return russian || latin_words < kLatinSentenceWords;
}

std::u32string trimmed(const std::u32string & text, size_t begin, size_t end) {
    while (begin < end && is_space(text[begin])) {
        ++begin;
    }
    while (end > begin && is_space(text[end - 1])) {
        --end;
    }
    return text.substr(begin, end - begin);
}

bool is_russian_vowel(char32_t c) {
    static const std::u32string vowels = U"аеёиоуыэюяАЕЁИОУЫЭЮЯ";
    return vowels.find(c) != std::u32string::npos;
}

// A piece between two control tokens. The stage reads it as a text of its own, so the capital letter and the full stop it
// gives a sentence are taken back where the piece is not one.
std::string normalize_piece(const Normalize & normalize, const std::string & text, bool first, bool last) {
    const auto in = utf8_to_utf32(text);
    const auto core = trimmed(in, 0, in.size());
    if (std::none_of(core.begin(), core.end(), [](char32_t c) {
            return is_russian_letter(c) || is_ascii_alnum(c);
        })) {
        return text;
    }
    auto out = utf8_to_utf32(normalize(utf32_to_utf8(core)));
    if (out.empty()) {
        return text;
    }
    if (!first && is_russian_letter(core.front()) && !is_russian_capital(core.front())) {
        out.front() = russian_lower(out.front());
    }
    static const std::u32string ends = U".!?…";
    static const std::u32string clause_ends = U",;:";
    if (!last && out.back() == U'.' && ends.find(core.back()) == std::u32string::npos) {
        out.pop_back();
        if (clause_ends.find(core.back()) != std::u32string::npos) {
            out += core.back();
        }
    }
    const auto begin = std::find_if_not(in.begin(), in.end(), is_space);
    const auto end = std::find_if_not(in.rbegin(), in.rend(), is_space).base();
    return utf32_to_utf8(std::u32string(in.begin(), begin) + out + std::u32string(end, in.end()));
}

}  // namespace

bool is_russian_text(const std::string & language, const std::string & text) {
    static const text::LanguageMap languages = {{"ru", "ru", {"ru-RU"}}};
    if (languages.find(language).has_value()) {
        return true;
    }
    const auto key = text::language_key(language);
    if (!key.empty() && key != "auto") {
        return false;
    }
    bool russian = false;
    for (const char32_t c : utf8_to_utf32(text)) {
        if (is_russian_letter(c)) {
            russian = true;
        } else if (c >= 0x0400 && c <= 0x052F) {
            return false;
        }
    }
    return russian;
}

std::string normalize_around_markup(const Normalize & normalize, const std::string & text,
                                    const std::vector<std::string> & markup) {
    if (markup.empty()) {
        return normalize(text);
    }
    std::string out;
    for (size_t begin = 0; begin < text.size();) {
        size_t at = std::string::npos;
        size_t size = 0;
        for (const auto & token : markup) {
            const auto found = token.empty() ? std::string::npos : text.find(token, begin);
            if (found < at || (found == at && found != std::string::npos && token.size() > size)) {
                at = found;
                size = token.size();
            }
        }
        const bool last = at == std::string::npos;
        const auto end = last ? text.size() : at;
        out += normalize_piece(normalize, text.substr(begin, end - begin), begin == 0, last);
        if (last) {
            break;
        }
        out += text.substr(at, size);
        begin = at + size;
    }
    return out;
}

std::vector<RussianTextSpan> split_russian_spans(const std::string & text) {
    const auto in = utf8_to_utf32(text);
    static const std::u32string ends = U".!?…";
    static const std::u32string closing = U"\"')»”’";
    std::vector<RussianTextSpan> spans;
    std::u32string span;
    bool span_russian = false;
    bool span_begins_line = true;
    bool line_begin = true;
    const auto flush = [&] {
        if (!span.empty()) {
            spans.push_back({utf32_to_utf8(span), span_russian, span_begins_line});
            span.clear();
        }
    };
    const auto add = [&](size_t begin, size_t end) {
        const auto sentence = trimmed(in, begin, end);
        if (sentence.empty()) {
            return;
        }
        const bool russian = reads_as_russian(sentence);
        if (line_begin || russian != span_russian) {
            flush();
            span_russian = russian;
            span_begins_line = line_begin;
        } else if (!span.empty()) {
            span += U' ';
        }
        span += sentence;
        line_begin = false;
    };
    size_t begin = 0;
    for (size_t i = 0; i < in.size();) {
        if (!is_space(in[i])) {
            ++i;
            continue;
        }
        size_t next = i;
        size_t breaks = 0;
        while (next < in.size() && is_space(in[next])) {
            breaks += in[next] == U'\n' ? 1 : 0;
            ++next;
        }
        size_t last = i;
        while (last > begin && closing.find(in[last - 1]) != std::u32string::npos) {
            --last;
        }
        const bool ended = last > begin && ends.find(in[last - 1]) != std::u32string::npos;
        const bool goes_on = next < in.size() &&
            ((is_russian_letter(in[next]) && !is_russian_capital(in[next])) || (in[next] >= U'a' && in[next] <= U'z'));
        const bool new_line = breaks > 1 || (breaks == 1 && (ended || !goes_on));
        if (new_line || (ended && !goes_on)) {
            add(begin, i);
            begin = next;
            line_begin = line_begin || new_line;
        }
        i = next;
    }
    add(begin, in.size());
    flush();
    return spans;
}

std::string acute_to_plus_marks(const std::string & text) {
    const auto in = utf8_to_utf32(text);
    std::u32string out;
    for (size_t begin = 0; begin < in.size();) {
        size_t end = begin;
        size_t capitals = 0;
        bool marked = false;
        while (end < in.size() && (is_russian_letter(in[end]) || in[end] == kAcute || in[end] == U'+')) {
            capitals += is_russian_capital(in[end]) ? 1 : 0;
            marked = marked || !is_russian_letter(in[end]);
            ++end;
        }
        const bool lower = marked && capitals > 1;
        for (size_t i = begin; i < end; ++i) {
            const char32_t c = lower ? russian_lower(in[i]) : in[i];
            if (c != kAcute) {
                out += c;
            } else if (i > begin && !out.empty() && is_russian_vowel(out.back()) && (out.size() < 2 || out[out.size() - 2] != U'+')) {
                out.insert(out.size() - 1, 1, U'+');
            }
        }
        if (end < in.size()) {
            out += in[end++];
        }
        begin = end;
    }
    return utf32_to_utf8(out);
}

std::string plus_to_acute_marks(const std::string & text) {
    const auto in = utf8_to_utf32(text);
    std::u32string out;
    for (size_t begin = 0; begin < in.size();) {
        size_t end = begin;
        size_t vowels = 0;
        while (end < in.size() && (is_russian_letter(in[end]) || in[end] == U'+')) {
            vowels += is_russian_vowel(in[end]) ? 1 : 0;
            ++end;
        }
        for (size_t i = begin; i < end; ++i) {
            if (in[i] == U'+' && i + 1 < end && is_russian_vowel(in[i + 1])) {
                const char32_t vowel = in[++i];
                out += vowel;
                if (vowels > 1 && vowel != U'ё' && vowel != U'Ё') {
                    out += kAcute;
                }
            } else {
                out += in[i];
            }
        }
        if (end < in.size()) {
            out += in[end++];
        }
        begin = end;
    }
    return utf32_to_utf8(out);
}

}  // namespace engine::models::gigaedge_tts
