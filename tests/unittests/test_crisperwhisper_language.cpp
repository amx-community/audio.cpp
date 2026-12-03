// Language detection pieces that need no model weights: the language token table read from a checkpoint (from
// generation_config.lang_to_id, or from the <|xx|> run after <|startoftranscript|>) and the ranking of one decoder
// step's logits. Tiny synthetic checkpoints: config, generation config and tokenizer files written here.
// argv[1]: the family model spec (model_specs/crisperwhisper.json).

#include "engine/framework/model_spec/package.h"
#include "engine/models/crisperwhisper/model.h"

#include "test_assert.h"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using engine::models::crisperwhisper::load_assets;
using engine::models::crisperwhisper::rank_languages;
using engine::test::require;
using engine::test::require_close;

namespace {

using Languages = std::vector<std::pair<std::string, int32_t>>;

// ids 0-1 text, 2.. the Whisper control tokens (2 <|endoftext|>, 3 <|startoftranscript|>, 4-6 en ru de, 7 <|translate|>).
const std::vector<std::string> kText = {"h", "i"};
const std::vector<std::string> kAdded = {"<|endoftext|>", "<|startoftranscript|>", "<|en|>", "<|ru|>", "<|de|>",
    "<|translate|>", "<|transcribe|>", "<|startoflm|>", "<|startofprev|>", "<|nospeech|>", "<|notimestamps|>"};

void write(const std::filesystem::path & path, const std::string & text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
    require(out.good(), "write " + path.string());
}

std::filesystem::path make_checkpoint(const std::string & name, const std::string & generation_extra) {
    const auto dir = std::filesystem::temp_directory_path() / ("crisperwhisper_language_test_" + name);
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    std::string vocab = "{", added_json = "[", added_decoder = "{";
    for (size_t i = 0; i < kText.size(); ++i) {
        vocab += (i ? "," : "") + std::string("\"") + kText[i] + "\":" + std::to_string(i);
    }
    vocab += "}";
    for (size_t i = 0; i < kAdded.size(); ++i) {
        const auto id = std::to_string(kText.size() + i);
        const auto token = "{\"id\":" + id + ",\"content\":\"" + kAdded[i] +
            "\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true}";
        added_json += (i ? "," : "") + token;
        added_decoder += (i ? "," : "") + std::string("\"") + id + "\":" + token;
    }
    added_json += "]";
    added_decoder += "}";
    write(dir / "vocab.json", vocab);
    write(dir / "merges.txt", "#version: 0.2\n");
    write(dir / "tokenizer.json", "{\"added_tokens\":" + added_json + ",\"model\":{\"type\":\"BPE\",\"vocab\":" + vocab +
        ",\"merges\":[]}}");
    write(dir / "tokenizer_config.json", "{\"added_tokens_decoder\":" + added_decoder + "}");
    write(dir / "config.json", "{\"model_type\":\"whisper\",\"num_mel_bins\":80,\"max_source_positions\":1500,"
        "\"d_model\":64,\"encoder_attention_heads\":2,\"encoder_layers\":1,\"encoder_ffn_dim\":256,"
        "\"decoder_layers\":2,\"decoder_attention_heads\":2,\"decoder_ffn_dim\":256,\"vocab_size\":" +
        std::to_string(kText.size() + kAdded.size()) + ",\"max_target_positions\":448,\"eos_token_id\":2,"
        "\"activation_function\":\"gelu\"}");
    write(dir / "generation_config.json", "{\"alignment_heads\":[[1,0]],\"suppress_tokens\":[]" + generation_extra + "}");
    const std::string header = "{}      ";  // an empty safetensors header: assets never read tensors
    const uint64_t length = header.size();
    write(dir / "model.safetensors", std::string(reinterpret_cast<const char *>(&length), sizeof(length)) + header);
    return dir;
}

std::string show(const Languages & languages) {
    std::string out;
    for (const auto & [code, id] : languages) {
        out += (out.empty() ? "" : " ") + code + "=" + std::to_string(id);
    }
    return out;
}

void test_language_table(const std::filesystem::path & spec) {
    {
        // No lang_to_id: the run of <|xx|> tokens right after <|startoftranscript|>, up to <|translate|>.
        const auto dir = make_checkpoint("run", "");
        engine::model_spec::ScopedSpecOverride scoped(spec, dir);
        const auto assets = load_assets(dir);
        require(assets->start_of_transcript == 3, "start of transcript id");
        const Languages expected = {{"en", 4}, {"ru", 5}, {"de", 6}};
        require(assets->languages == expected, "languages from the token run: " + show(assets->languages));
    }
    {
        // lang_to_id wins; entries that are not <|xx|> codes or are out of range are dropped; sorted by token id.
        const auto dir = make_checkpoint("table",
            ",\"lang_to_id\":{\"<|ru|>\":5,\"<|en|>\":4,\"<|translate|>\":7,\"<|haw|>\":9999}");
        engine::model_spec::ScopedSpecOverride scoped(spec, dir);
        const auto assets = load_assets(dir);
        const Languages expected = {{"en", 4}, {"ru", 5}};
        require(assets->languages == expected, "languages from lang_to_id: " + show(assets->languages));
    }
}

void test_ranking() {
    const Languages languages = {{"en", 4}, {"ru", 5}, {"de", 6}};
    // A text token with a much larger logit does not take probability from the languages.
    std::vector<float> logits = {50.0f, 0.0f, 0.0f, 0.0f, 1.0f, 3.0f, 1.0f, 40.0f};
    auto ranked = rank_languages(logits, languages);
    require(ranked.size() == 3 && ranked[0].first == "ru", "most likely language first");
    const double sum = std::exp(1.0) + std::exp(3.0) + std::exp(1.0);
    require_close(ranked[0].second, static_cast<float>(std::exp(3.0) / sum), 1e-6f, "ru probability");
    // en and de tie exactly: the lower token id comes first, as argmax picks it.
    require(ranked[1].first == "en" && ranked[2].first == "de", "tie keeps token id order");
    require_close(ranked[1].second + ranked[2].second + ranked[0].second, 1.0f, 1e-6f, "probabilities sum to 1");

    logits[4] = logits[5] = logits[6] = -std::numeric_limits<float>::infinity();
    bool threw = false;
    try {
        (void) rank_languages(logits, languages);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    require(threw, "all language logits -inf is an error");
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::cerr << "usage: crisperwhisper_language_test <model_specs/crisperwhisper.json>\n";
        return 2;
    }
    try {
        test_language_table(argv[1]);
        test_ranking();
    } catch (const std::exception & error) {
        std::cerr << "crisperwhisper_language_test: " << error.what() << "\n";
        return 1;
    }
    std::cout << "crisperwhisper_language_test: ok\n";
    return 0;
}
