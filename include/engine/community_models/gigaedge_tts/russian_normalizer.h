#pragma once

namespace engine::models::gigaedge_tts {

// Offers the text stage of GigaEdge TTS to the other families as the text normalizer "gigaedge_tts" (Russian: numbers,
// dates, units, abbreviations and Latin words in words that agree with the sentence, and stress marks).
void register_russian_normalizer();

}  // namespace engine::models::gigaedge_tts
