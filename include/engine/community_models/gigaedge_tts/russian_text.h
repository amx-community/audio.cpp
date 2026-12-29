#pragma once

#include <functional>
#include <string>
#include <vector>

namespace engine::models::gigaedge_tts {

// true: `language` names Russian, or it is empty or "auto" and the Cyrillic letters of the text are all Russian ones.
bool is_russian_text(const std::string & language, const std::string & text);

// Runs `normalize` over the text between the control tokens in `markup`, each piece on its own; the tokens stay.
std::string normalize_around_markup(const std::function<std::string(const std::string &)> & normalize,
                                    const std::string & text, const std::vector<std::string> & markup);

// Neighbouring sentences of one line that are all Russian or all not.
struct RussianTextSpan {
    std::string text;
    bool russian = false;    // no letters but Russian and Latin ones, and not a sentence in Latin letters alone
    bool line_begin = false; // the first span of a line. A line wrapped inside a sentence is no new line
};
std::vector<RussianTextSpan> split_russian_spans(const std::string & text);

// "за́мок" -> "з+амок"; a mark that does not follow a Russian vowel is dropped. A word in capitals with a mark goes to lower
// case, or it would read as an abbreviation.
std::string acute_to_plus_marks(const std::string & text);
// The way back. Words of one vowel and "ё" get no mark: there is nothing to choose, and a mark would stress "на" or "и".
std::string plus_to_acute_marks(const std::string & text);

}  // namespace engine::models::gigaedge_tts
