// run_batch() of Qwen3-TTS against run() of the same requests, and what a batch does when a part of it goes wrong.
// Exits non-zero when any check fails.
//
//   - batch: every request of a batch gives the audio run() gives, sample for sample, for each number of lanes. The
//     requests differ in length, voice, seed, sampling options and max_tokens, there are more voices than voice prompt
//     cache slots, and one long text is split into chunks. Holds for utterances under about 20 seconds: with a K/V cache
//     of 512 rows or more, the attention of a single sequence sums in an order that depends on the number of threads.
//   - long: an utterance above that does not change its neighbours, whose cache grows with it, and repeats itself. Not with
//     attention=eager, where its bits depend on the size of the cache, which an earlier batch leaves larger; the same
//     holds for run().
//   - chunks: run() of one long text gives the same audio with its chunks in lanes and in turn.
//   - defaults: a single long text is split at 200 characters, VoiceDesign excepted; a request of a batch is not.
//   - offered: run_batch() exists only with more than one lane, which other backends, types and an aligned K/V cache refuse.
//   - empty, one: a batch of no request and of one.
//   - invalid: requests that cannot be served are reported after the others were delivered.
//   - callback: an exception of the result callback ends the batch and leaves the session usable.
//   - cancelled: a cancelled batch ends early with an exception.
//   - repeat: with --repeat N, N more batches, all identical, without growing memory (Linux).
//
// Usage:
//   qwen3_tts_batch_test --model <gguf or dir> --clone-audio <wav> --reference-text-file <txt>
//     [--voice-id <name> | --design] [--threads 8] [--lanes 2,3,4,8] [--repeat 0] [--session-option key=value]...
// Without --voice-id or --design the model must be a Base checkpoint.

#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/registry.h"
#include "engine/framework/runtime/session.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

namespace rt = engine::runtime;

std::optional<std::string> find_arg(int argc, char ** argv, const std::string & name) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (argv[i] == name) {
            return std::string(argv[i + 1]);
        }
    }
    return std::nullopt;
}

bool has_flag(int argc, char ** argv, const std::string & name) {
    for (int i = 1; i < argc; ++i) {
        if (argv[i] == name) {
            return true;
        }
    }
    return false;
}

int failures = 0;

void check(const std::string & name, bool ok, const std::string & detail = "") {
    std::cout << (ok ? "PASS " : "FAIL ") << name << (detail.empty() ? "" : ": ") << detail << std::endl;
    failures += ok ? 0 : 1;
}

// The audio of a request, or the message of the exception that ended it.
struct Outcome {
    std::vector<float> samples;
    std::string error;
    bool delivered = false;
};

bool same_audio(const Outcome & lhs, const Outcome & rhs) {
    return lhs.delivered && rhs.delivered && !lhs.samples.empty() && lhs.samples.size() == rhs.samples.size() &&
        std::memcmp(lhs.samples.data(), rhs.samples.data(), lhs.samples.size() * sizeof(float)) == 0;
}

double resident_mb() {
    std::ifstream status("/proc/self/status");
    for (std::string line; std::getline(status, line);) {
        if (line.rfind("VmRSS:", 0) == 0) {
            return std::stod(line.substr(6)) / 1024.0;
        }
    }
    return 0.0;
}

class Runner {
public:
    Runner(int argc, char ** argv) {
        const auto model_path = find_arg(argc, argv, "--model");
        const auto clone_audio = find_arg(argc, argv, "--clone-audio");
        const auto reference_text_file = find_arg(argc, argv, "--reference-text-file");
        voice_id_ = find_arg(argc, argv, "--voice-id").value_or("");
        design_ = has_flag(argc, argv, "--design");
        base_ = voice_id_.empty() && !design_;
        if (!model_path || (base_ && (!clone_audio || !reference_text_file))) {
            throw std::invalid_argument(
                "usage: qwen3_tts_batch_test --model <gguf or dir> --clone-audio <wav> --reference-text-file <txt> "
                "[--voice-id <name> | --design] [--threads 8] [--lanes 2,3,4,8] [--repeat 0] [--session-option key=value]...");
        }
        threads_ = std::stoi(find_arg(argc, argv, "--threads").value_or("8"));
        for (int i = 1; i + 1 < argc; ++i) {
            const std::string value = argv[i + 1];
            const auto split = value.find('=');
            if (std::string(argv[i]) == "--session-option" && split != std::string::npos) {
                session_options_[value.substr(0, split)] = value.substr(split + 1);
            }
        }
        if (base_) {
            auto wav = engine::audio::read_wav_f32(std::filesystem::path(*clone_audio));
            reference_audio_ = rt::AudioBuffer{wav.sample_rate, wav.channels, std::move(wav.samples)};
            std::ifstream input(*reference_text_file, std::ios::binary);
            if (!input) {
                throw std::runtime_error("cannot open " + *reference_text_file);
            }
            reference_text_.assign(std::istreambuf_iterator<char>(input), {});
            reference_text_.erase(reference_text_.find_last_not_of("\r\n ") + 1);
        }
        rt::ModelLoadRequest load_request;
        load_request.model_path = *model_path;
        load_request.family_hint = "qwen3_tts";
        registry_ = std::make_unique<rt::ModelRegistry>(rt::make_default_registry());
        model_ = registry_->load(load_request);
    }

    // `voice` picks a reference: the whole clip or its first part, so that several voices need no more files.
    rt::TaskRequest request(
        const std::string & text,
        const std::unordered_map<std::string, std::string> & options,
        int voice = 0) const {
        rt::TaskRequest out;
        out.text_input = rt::Transcript{text, "en"};
        if (base_) {
            out.voice = rt::VoiceCondition{};
            out.voice->speaker = rt::VoiceReference{};
            out.voice->speaker->audio = reference_audio_;
            auto & samples = out.voice->speaker->audio->samples;
            samples.resize(samples.size() * static_cast<size_t>(4 - voice) / 4);
            out.options["reference_text"] = reference_text_;
        } else if (design_) {
            out.options["instruct"] = voice == 0 ? "A calm middle-aged man." : "An excited young woman.";
        } else {
            out.options["voice_id"] = voice_id_;
        }
        for (const auto & [key, value] : options) {
            out.options[key] = value;
        }
        return out;
    }

    std::vector<rt::TaskRequest> requests() const {
        std::vector<rt::TaskRequest> out{
            request("The afternoon train is running on time.", {{"seed", "17"}}),
            request("Please remember to bring an umbrella tomorrow, the forecast says heavy rain will start before noon.",
                {{"seed", "18"}, {"temperature", "0.7"}, {"top_p", "0.9"}}, 1),
            request("Yes.", {{"seed", "19"}, {"repetition_penalty", "1.2"}}),
            request("Our new library opens next Monday.", {{"do_sample", "false"}, {"subtalker_do_sample", "false"}, {"max_tokens", "90"}}, 2),
            request("Good morning, everyone.", {{"seed", "20"}, {"max_tokens", "5"}}),
            request("Good morning, everyone.", {{"seed", "20"}, {"max_tokens", "2"}}, 1),
            request("Thank you for calling. All our lines are busy at the moment.", {{"seed", "21"}, {"subtalker_top_k", "10"}}, 1),
            request("The afternoon train is running on time.", {{"seed", "22"}}),
            request("First we take the bus to the station. Then we walk along the river. The museum opens at ten.",
                {{"seed", "23"}, {"text_chunk_size", "40"}}, 2),
        };
        if (base_) {
            out.push_back(request("See you next week.", {{"seed", "24"}, {"x_vector_only_mode", "true"}}));
            out.push_back(request("The shop on the corner sells fresh bread.",
                {{"seed", "25"}, {"x_vector_only_mode", "true"}, {"text_conditioning_mode", "incremental"}}));
        }
        return out;
    }

    bool design() const { return design_; }

    bool eager() const {
        const auto it = session_options_.find("qwen3_tts.attention");
        return it != session_options_.end() && it->second == "eager";
    }

    // "" or the error; `offered` says whether a session with these options, on top of the common ones, has run_batch().
    std::string open_session(const std::unordered_map<std::string, std::string> & options, bool & offered) {
        rt::SessionOptions session_options;
        session_options.backend.type = engine::core::BackendType::Cpu;
        session_options.backend.threads = threads_;
        session_options.options = session_options_;
        for (const auto & [key, value] : options) {
            session_options.options[key] = value;
        }
        try {
            const auto session = model_->create_task_session(rt::TaskSpec{rt::VoiceTaskKind::Tts, rt::RunMode::Offline}, session_options);
            offered = dynamic_cast<rt::IBatchedOfflineVoiceTaskSession *>(session.get()) != nullptr;
            return "";
        } catch (const std::exception & error) {
            offered = false;
            return error.what();
        }
    }

    // Runs `body` with a fresh offline session, released before returning: two of them do not fit a small machine.
    // run_batch() is there with more than one lane.
    void with_session(int lanes, const std::function<void(rt::IOfflineVoiceTaskSession &, rt::IBatchedOfflineVoiceTaskSession *)> & body) {
        rt::SessionOptions options;
        options.backend.type = engine::core::BackendType::Cpu;
        options.backend.threads = threads_;
        options.options = session_options_;
        options.options["qwen3_tts.offline_batch_size"] = std::to_string(lanes);
        auto session = model_->create_task_session(rt::TaskSpec{rt::VoiceTaskKind::Tts, rt::RunMode::Offline}, options);
        auto * offline = dynamic_cast<rt::IOfflineVoiceTaskSession *>(session.get());
        auto * batched = dynamic_cast<rt::IBatchedOfflineVoiceTaskSession *>(session.get());
        if (offline == nullptr) {
            throw std::runtime_error("Qwen3 TTS session must implement offline run()");
        }
        check("offered lanes=" + std::to_string(lanes), (batched != nullptr) == (lanes > 1));
        if (lanes > 1 && batched == nullptr) {
            throw std::runtime_error("Qwen3 TTS session with several lanes must implement run_batch()");
        }
        session->prepare(rt::build_preparation_request(request("Hello.", {})));
        body(*offline, batched);
    }

private:
    int threads_ = 8;
    std::unordered_map<std::string, std::string> session_options_;
    bool base_ = true;
    bool design_ = false;
    std::string voice_id_;
    rt::AudioBuffer reference_audio_;
    std::string reference_text_;
    std::unique_ptr<rt::ModelRegistry> registry_;
    std::unique_ptr<rt::ILoadedVoiceModel> model_;
};

Outcome run_one(rt::IOfflineVoiceTaskSession & session, const rt::TaskRequest & request) {
    Outcome out;
    try {
        out.samples = session.run(request).audio_output->samples;
        out.delivered = true;
    } catch (const std::exception & error) {
        out.error = error.what();
    }
    return out;
}

struct BatchOutcome {
    std::vector<Outcome> results;
    std::string error;
    bool invalid_request = false;
    bool duplicate = false;
};

BatchOutcome run_batch(rt::IBatchedOfflineVoiceTaskSession & session, const std::vector<rt::TaskRequest> & requests) {
    BatchOutcome out;
    out.results.resize(requests.size());
    try {
        session.run_batch(requests, [&](size_t index, rt::TaskResult result) {
            auto & entry = out.results.at(index);
            out.duplicate = out.duplicate || entry.delivered;
            entry.samples = std::move(result.audio_output->samples);
            entry.delivered = true;
        });
    } catch (const rt::InvalidRequestError & error) {
        out.error = error.what();
        out.invalid_request = true;
    } catch (const std::exception & error) {
        out.error = error.what();
    }
    return out;
}

void check_batch(const std::string & name, const BatchOutcome & actual, const std::vector<Outcome> & expected) {
    std::string differing;
    for (size_t index = 0; index < expected.size(); ++index) {
        if (!same_audio(actual.results[index], expected[index])) {
            differing += " " + std::to_string(index) + " (" + std::to_string(actual.results[index].samples.size()) + " samples, expected " +
                std::to_string(expected[index].samples.size()) + ")";
        }
    }
    check(name, differing.empty() && actual.error.empty() && !actual.duplicate,
        differing.empty() ? actual.error : "requests differ from run():" + differing);
}

void check_edges(rt::IOfflineVoiceTaskSession & offline, rt::IBatchedOfflineVoiceTaskSession & session,
    const std::vector<rt::TaskRequest> & requests, const rt::TaskRequest & long_request,
    const std::vector<Outcome> & expected, int lanes, bool long_repeats) {
    const std::string suffix = " lanes=" + std::to_string(lanes);
    const auto with_long = run_batch(session, {requests[1], long_request, requests[0], requests[6]});
    const auto again = run_batch(session, {long_request, requests[1]});
    const double seconds = static_cast<double>(with_long.results[1].samples.size()) / 24000.0;
    std::string differing;
    const auto compare = [&](const char * name, const Outcome & actual, const Outcome & wanted) {
        if (!same_audio(actual, wanted)) differing += std::string(", differs: ") + name;
    };
    if (long_repeats) compare("the long one the second time", again.results[0], with_long.results[1]);
    compare("request 1 beside it", with_long.results[0], expected[1]);
    compare("request 0 beside it", with_long.results[2], expected[0]);
    compare("request 6 beside it", with_long.results[3], expected[6]);
    compare("request 1 beside it the second time", again.results[1], expected[1]);
    check("long" + suffix, seconds > 22.0 && differing.empty(), std::to_string(seconds) + " s" + with_long.error + differing);
    check("empty" + suffix, run_batch(session, {}).error.empty());
    check_batch("one" + suffix, run_batch(session, {requests[0]}), {expected[0]});

    // Every way to fail: an option that does not read, no text, a sequence the talker does not take.
    auto mixed = std::vector<rt::TaskRequest>{requests[0], requests[1], requests[2], requests[3], requests[4]};
    mixed[1].options["top_p"] = "2";
    mixed[3].text_input.reset();
    mixed[4].options["max_tokens"] = "1000000";
    const auto partial = run_batch(session, mixed);
    check("invalid" + suffix,
        same_audio(partial.results[0], expected[0]) && same_audio(partial.results[2], expected[2]) &&
            !partial.results[1].delivered && !partial.results[3].delivered && !partial.results[4].delivered &&
            partial.error.find("request 1:") != std::string::npos && partial.error.find("request 3:") != std::string::npos &&
            partial.error.find("request 4:") != std::string::npos && !partial.invalid_request,
        partial.error);
    const auto rejected = run_batch(session, {mixed[1], requests[0], mixed[1]});
    check("invalid requests only" + suffix, rejected.invalid_request && same_audio(rejected.results[1], expected[0]), rejected.error);

    size_t delivered = 0;
    std::string stopped;
    try {
        session.run_batch(requests, [&](size_t, rt::TaskResult) {
            if (++delivered == 2) {
                throw std::runtime_error("the client is gone");
            }
        });
    } catch (const std::exception & error) {
        stopped = error.what();
    }
    check("callback" + suffix, delivered == 2 && stopped == "the client is gone", stopped);
    check_batch("after callback" + suffix, run_batch(session, requests), expected);
    check("run() after a batch" + suffix, same_audio(run_one(offline, requests[0]), expected[0]));

    const auto run = std::make_shared<engine::core::RunCancellationState>();
    BatchOutcome cancelled;
    double late_ms = 0.0;
    {
        const auto scope = engine::core::enter_cancellable_run_scope(run);
        std::chrono::steady_clock::time_point requested;
        std::thread watcher([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(1500));
            requested = std::chrono::steady_clock::now();
            engine::core::request_run_cancellation(run);
        });
        cancelled = run_batch(session, requests);
        const auto ended = std::chrono::steady_clock::now();
        watcher.join();
        late_ms = std::chrono::duration<double, std::milli>(ended - requested).count();
    }
    size_t undelivered = 0;
    for (const auto & result : cancelled.results) {
        undelivered += result.delivered ? 0 : 1;
    }
    check("cancelled" + suffix, !cancelled.error.empty() && undelivered > 0 && late_ms < 1000.0,
        cancelled.error + ", " + std::to_string(late_ms) + " ms after the request, undelivered " + std::to_string(undelivered));
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        if (const auto log = find_arg(argc, argv, "--log")) {
            engine::debug::configure_logging({true, *log});
        }
        Runner runner(argc, argv);
        const auto requests = runner.requests();
        std::string long_text;
        for (int i = 0; i < 5; ++i) {
            long_text += "The harbour was quiet that morning, and the old boats moved slowly with the tide. ";
        }
        const auto long_request = runner.request(long_text, {{"seed", "26"}, {"text_chunk_size", "8192"}});
        std::vector<Outcome> expected;
        runner.with_session(1, [&](rt::IOfflineVoiceTaskSession & offline, rt::IBatchedOfflineVoiceTaskSession *) {
            for (const auto & request : requests) {
                expected.push_back(run_one(offline, request));
                std::cout << "run() request " << expected.size() - 1 << ": " << expected.back().samples.size() / 24000.0
                          << " s " << expected.back().error << std::endl;
            }
        });
        // The aligned cache rounds differently from one sequence, f16 and bf16 have no batched path.
        for (const auto & [key, value] : std::vector<std::pair<std::string, std::string>>{
                 {"qwen3_tts.talker_kv_cache_alignment", "512"}, {"qwen3_tts.kv_cache_type", "f16"},
                 {"qwen3_tts.kv_cache_write", "optimized"}, {"qwen3_tts.activation_type", "bf16"}}) {
            bool offered = true;
            const auto refused = runner.open_session({{key, value}, {"qwen3_tts.offline_batch_size", "2"}}, offered);
            check("offered " + key + "=" + value, refused.find("offline_batch_size above 1 requires") != std::string::npos, refused);
        }
        bool offered = true;
        const auto aligned = runner.open_session({{"qwen3_tts.talker_kv_cache_alignment", "512"}}, offered);
        check("offered by default with an aligned cache", aligned.empty() && !offered, aligned);
        std::vector<int> lanes;
        std::istringstream list(find_arg(argc, argv, "--lanes").value_or("2,3,4,8"));
        for (std::string value; std::getline(list, value, ',');) {
            lanes.push_back(std::stoi(value));
        }
        const int repeat = std::stoi(find_arg(argc, argv, "--repeat").value_or("0"));
        for (const int count : lanes) {
            runner.with_session(count, [&](rt::IOfflineVoiceTaskSession & offline, rt::IBatchedOfflineVoiceTaskSession * session) {
                auto & batched = *session;
                const std::string suffix = " lanes=" + std::to_string(count);
                check_batch("batch" + suffix, run_batch(batched, requests), expected);
                check("chunks" + suffix, same_audio(run_one(offline, requests[8]), expected[8]));
                if (count == lanes.front()) {
                    // Longer than 200 characters, shorter than 20 seconds.
                    std::unordered_map<std::string, std::string> options{{"seed", "27"}, {"max_tokens", "120"}};
                    const std::string text = requests[1].text_input->text + " " + requests[6].text_input->text + " " + requests[8].text_input->text;
                    const auto by_default = run_one(offline, runner.request(text, options));
                    const auto in_batch = run_batch(batched, {runner.request(text, options), requests[0]});
                    options["text_chunk_size"] = "8192";
                    const auto whole = run_one(offline, runner.request(text, options));
                    options["text_chunk_size"] = "200";
                    const auto split = run_one(offline, runner.request(text, options));
                    check("defaults" + suffix, !same_audio(whole, split) && same_audio(by_default, runner.design() ? whole : split) &&
                        same_audio(in_batch.results[0], whole));
                }
                if (repeat > 0 && count == lanes.back()) {
                    bool same = true;
                    // The graphs change size from batch to batch, so the peaks of two quarters are compared.
                    double early_peak = 0.0;
                    double late_peak = 0.0;
                    for (int round = 0; round < repeat; ++round) {
                        // Rotated, so that every request meets every lane.
                        const std::vector<size_t> order{static_cast<size_t>(round) % requests.size(), 2, 4, (static_cast<size_t>(round) * 5 + 3) % requests.size(), 0};
                        std::vector<rt::TaskRequest> batch;
                        for (const size_t index : order) {
                            batch.push_back(requests[index]);
                        }
                        const auto result = run_batch(batched, batch);
                        for (size_t slot = 0; slot < order.size(); ++slot) {
                            same = same && same_audio(result.results[slot], expected[order[slot]]);
                        }
                        if (round >= repeat / 4 && round < repeat / 2) {
                            early_peak = std::max(early_peak, resident_mb());
                        } else if (round >= repeat - repeat / 4) {
                            late_peak = std::max(late_peak, resident_mb());
                        }
                        if (round % 20 == 0) {
                            std::cout << "repeat " << round << " resident " << resident_mb() << " MB" << std::endl;
                        }
                    }
                    check("repeat" + suffix, same && late_peak < early_peak + 32.0,
                        std::to_string(repeat) + " batches, peak " + std::to_string(early_peak) + " MB in the second quarter, " +
                            std::to_string(late_peak) + " MB in the last");
                }
                check_edges(offline, batched, requests, long_request, expected, count, !runner.eager());
            });
        }
        std::cout << "qwen3_tts_batch_test: " << (failures == 0 ? "ok" : "FAILED") << "\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception & error) {
        std::cerr << "qwen3_tts_batch_test: " << error.what() << "\n";
        return 1;
    }
}
