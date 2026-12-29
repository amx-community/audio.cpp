# Qwen3 TTS

Qwen3 TTS includes Base voice cloning, VoiceDesign, and CustomVoice variants.
For shared conversion guidance, see [Qwen3 GGUF checkpoints](qwen3.md#gguf-checkpoints).

## Qwen3 TTS Base

Qwen3 TTS Base is the voice-clone TTS path. It requires reference audio and,
by default, its transcript. To use reference audio without a transcript, pass
`--request-option x_vector_only_mode=true`.

| Field | Value |
|---|---|
| Family | `qwen3_tts` |
| Model directory | `models/Qwen3-TTS-12Hz-1.7B-Base` |
| Tasks | `tts`, `clon` |
| Modes | `offline`, `streaming` |
| Voice input | Reference WAV through `--voice-ref` |
| Transcript | `--reference-text` required unless `x_vector_only_mode=true` |

```bash
audiocpp_cli --task tts --family qwen3_tts --model models/Qwen3-TTS-12Hz-1.7B-Base --backend cuda --text "Hello from Qwen3 TTS." --voice-ref assets/resources/b.wav --reference-text "Some call me nature. Others call me Mother Nature. I've been here for over 4.5 billion years. 22,500 times longer than you." --out out.wav
```

`tts` and `clon` enter the same Base synthesis implementation.

### Common Options (use directly)

| Option | Values | Default | Meaning |
|---|---|---:|---|
| `--text` | text | required | Text to synthesize. |
| `--voice-ref` | WAV path | required | Voice clone reference audio. |
| `--reference-text` | text | required by default | Transcript for reference audio; optional with `x_vector_only_mode=true`. |
| `--language` | language code | empty string | Text language hint. |
| `--text-chunk-size` | integer chars | `200` offline on CPU (fork), else `8192` | Long-form text chunk size. `8192` keeps the whole text in one sequence, see [Native Batching](#native-batching). Each chunk is voiced separately; with the session option `qwen3_tts.stitch_decode=true` the talker still runs per chunk but the codes of all chunks are voiced in one decoder pass. |
| `--max-tokens` | positive integer | checkpoint generation config (`2048` if absent) | Maximum generated speech tokens per chunk. |

## Qwen3 TTS CustomVoice

Qwen3 CustomVoice uses speaker ids packaged with the model. Use `--request-option voice_id=Vivian` to select one; legacy `--speaker Vivian` remains accepted. Examples use `Vivian` and `Ryan`.

CustomVoice ships in two sizes, `Qwen3-TTS-12Hz-1.7B-CustomVoice` and
`Qwen3-TTS-12Hz-0.6B-CustomVoice`. Both package the same nine speakers
(`aiden`, `dylan`, `eric`, `ono_anna`, `ryan`, `serena`, `sohee`, `uncle_fu`,
`vivian`) and accept the same options; the 0.6B checkpoint only shrinks the
talker. The variant is read from the checkpoint `config.json`, so the commands
below work unchanged after swapping the model directory.

| Field | Value |
|---|---|
| Family | `qwen3_tts` |
| Model directory | `models/Qwen3-TTS-12Hz-1.7B-CustomVoice` or `models/Qwen3-TTS-12Hz-0.6B-CustomVoice` |
| Task | `tts` |
| Modes | `offline`, `streaming` |
| Voice input | Built-in speaker id through `--speaker` |
| Style control | Optional instruction through `--instruct` |
| External voice WAV | Not used by this path |

```bash
audiocpp_cli --task tts --family qwen3_tts --model models/Qwen3-TTS-12Hz-1.7B-CustomVoice --backend cuda --text "Hello from a custom voice." --speaker Vivian --instruct "Very happy." --out out.wav
```

The 0.6B checkpoint installs as a standalone GGUF (`qwen3_tts_0_6b_customvoice_q8_0`
or `qwen3_tts_0_6b_customvoice_bf16`) or as the original safetensors
(`qwen3_tts_0_6b_customvoice_safetensors`) and runs through the same command:

```bash
python3 tools/model_manager_v2.py install qwen3_tts_0_6b_customvoice_q8_0 --models-root models
audiocpp_cli --task tts --family qwen3_tts --model models/Qwen3-TTS-12Hz-0.6B-CustomVoice-GGUF/qwen3-tts-12hz-0.6b-customvoice-q8_0.gguf --backend cuda --text "Hello from a custom voice." --speaker Ryan --out out.wav
```

### Common Options (use directly)

| Option | Values | Default | Meaning |
|---|---|---:|---|
| `--text` | text | required | Text to synthesize. |
| `--speaker` | packaged speaker name | required | Built-in speaker id, such as `Vivian` or `Ryan`. |
| `--instruct` | text | empty string | Style or emotion instruction. |
| `--language` | language code | empty string | Text language hint. |
| `--text-chunk-size` | integer chars | `200` offline on CPU (fork), else `8192` | Long-form text chunk size. `8192` keeps the whole text in one sequence, see [Native Batching](#native-batching). Each chunk is voiced separately; with the session option `qwen3_tts.stitch_decode=true` the talker still runs per chunk but the codes of all chunks are voiced in one decoder pass. |
| `--max-tokens` | positive integer | checkpoint generation config (`2048` if absent) | Maximum generated speech tokens per chunk. |

## Qwen3 TTS VoiceDesign

Qwen3 VoiceDesign creates a voice from an instruction. It does not require a speaker reference WAV.

| Field | Value |
|---|---|
| Family | `qwen3_tts` |
| Model directory | `models/Qwen3-TTS-12Hz-1.7B-VoiceDesign` |
| Tasks | `tts`, `vdes` |
| Modes | `offline`, `streaming` |
| Voice input | Instruction text through `--instruct` |
| Reference audio | Not required |

```bash
audiocpp_cli --task vdes --family qwen3_tts --model models/Qwen3-TTS-12Hz-1.7B-VoiceDesign --backend cuda --text "Hello from a designed voice." --instruct "A warm adult narrator" --out out.wav
```

`tts` and `vdes` enter the same VoiceDesign synthesis implementation.

### Common Options (use directly)

| Option | Values | Default | Meaning |
|---|---|---:|---|
| `--text` | text | required | Text to synthesize. |
| `--instruct` | text | empty string | Optional voice design instruction. |
| `--language` | language code | empty string | Text language hint. |
| `--text-chunk-size` | integer chars | `8192` | Long-form text chunk size. Each chunk is voiced separately; with the session option `qwen3_tts.stitch_decode=true` the talker still runs per chunk but the codes of all chunks are voiced in one decoder pass. |
| `--max-tokens` | positive integer | checkpoint generation config (`2048` if absent) | Maximum generated speech tokens per chunk. |

## Qwen3 TTS Streaming

All three TTS variants accept `--mode streaming`. Audio is decoded and emitted
while speech tokens are still being generated, rather than after the complete
utterance. The first audio chunk contains one codec frame (80 milliseconds at
24 kHz). Subsequent chunks double up to the configured `stream_frames_per_event`
maximum: with the default 12, the sequence is 1, 2, 4, 8, 12, 12, and so on.
These are audio durations, not latency guarantees.
Set `stream_chunk_policy=fixed` to use `stream_frames_per_event` from the first
event instead; the last event may contain fewer frames. A fixed size of 1 emits
one frame at a time. The default policy is `grow`.

Streaming retains 25 codec frames of left context and reuses a fixed-capacity
decoder graph, with a separate cached graph for the first frame. The final
partial chunk is flushed at end of generation. The
final audio is exactly the concatenation of the emitted chunks. Streaming uses
smaller codec windows than offline decoding, so waveform differences are expected;
the offline decoding path is unchanged.

For the server, configure the model with `"mode": "streaming"` and request
`"stream_format": "sse"` from `/v1/audio/speech` (streaming defaults to PCM).
Audio arrives through the existing `speech.audio.delta`
events. Base models require reference audio; the transcript can be omitted only
with `x_vector_only_mode=true`.
VoiceDesign accepts an empty instruction; CustomVoice requires a packaged speaker.

## Qwen3 TTS Sampling

These sampling controls are shared by the Qwen3 TTS Base, VoiceDesign, and CustomVoice paths.

### Common Options (use directly)

| Option | Values | Default | Meaning |
|---|---|---:|---|
| `--do-sample` | `true`, `false` | `true` | Enable sampling. |
| `--temperature` | float | `0.9` | Main talker temperature; must be > 0 when `--do-sample=true`, ignored when false. |
| `--top-k` | integer | `50` | Main talker top-k. |
| `--top-p` | float | `1.0` | Main talker top-p. |
| `--repetition-penalty` | float > 0 | `1.05` | Main talker repetition penalty. |
| `--seed` | integer | random if omitted | Sampling seed. |

### Request Options (use with `--request-option`)

| Option | Values | Default | Meaning |
|---|---|---:|---|
| `subtalker_do_sample` | bool | `true` | Enable subtalker sampling for the remaining audio codebooks. |
| `voice_id` | packaged speaker name | unset | CustomVoice preset selection. Legacy `speaker` remains accepted. An explicit request option takes precedence over the structured voice's cached id. |
| `subtalker_temperature` | float | `0.9` | Must be > 0 when `subtalker_do_sample=true`; ignored when false. |
| `subtalker_top_k` | integer | `50` | Subtalker top-k. |
| `subtalker_top_p` | float | `1.0` | Subtalker top-p. |
| `x_vector_only_mode` | bool | `false` | Base voice cloning using only the reference speaker embedding, without ICL reference codec prompting. |
| `text_conditioning_mode` | `prefill` or `incremental` | `prefill` | With `x_vector_only_mode=true`: `prefill` places the whole text in the prompt; `incremental` places its first token there and feeds the rest one token per generated frame, which is the layout Python `generate_voice_clone` uses by default (`non_streaming_mode=False`). ICL prompts always interleave the text with the reference codes, and VoiceDesign and CustomVoice always prefill it; the option is rejected for them. |
| `stream_frames_per_event` | positive integer | `12` | Codec frames per fixed event, or the maximum for growing events. Smaller values reduce chunk latency but increase decoding overhead. Ignored offline. |
| `stream_chunk_policy` | `grow` or `fixed` | `grow` | Grow from one frame to the configured maximum, or emit fixed-size chunks. Ignored offline. |
| `text_normalization` | bool | `false`; `true` with a normalizer chosen for any language (fork) | Rewrite numbers, dates, money and units of the text as words with the [shared text normalization](../framework/text_normalization.md) of the request `language`. The text is unchanged when the language is `auto` or has no pack (Portuguese). The reference transcript is not touched. A chosen normalizer may also know its language by the text. |

### Session Options (use with `--session-option`)

These options apply to Base, VoiceDesign, and CustomVoice sessions. Arena and
constant-context sizes are in MiB.

`cuda_perf` is a preset. Explicit session options override its settings:

```bash
--session-option qwen3_tts.perf_mode=cuda_perf \
--session-option qwen3_tts.attention=eager \
--session-option qwen3_tts.packed_projections=false
```

In server configs, put the same keys and values in the model's `session_options`.

| Option | Values | Default | Meaning |
|---|---|---:|---|
| `qwen3_tts.mem_saver` | bool | `false` | Release the talker cached-step graph after each request. Voice-prompt, prefill, code-predictor, and speech-decoder caches remain reusable. |
| `qwen3_tts.lora` | adapter directory or checkpoint file | not set | Load a PEFT Talker/Subtalker adapter at session creation. Keep `adapter_config.json` beside its weights. A trained custom voice may also provide `speaker_embedding` and `tts_config.json` sidecars; select its name with `voice_id`. |
| `qwen3_tts.lora_scale` | finite float | `1` | Strength multiplier applied after the adapter's alpha/r scaling. Speaker embedding replacements are not scaled. |
| `qwen3_tts.text_normalizers` | JSON object | the `text_normalizers` of the server config, else not set | (fork) The [text normalizer of each language](../framework/text_normalization.md#choosing-the-normalizer-of-a-language), in place of its built-in pack. See [Russian stress marks](#russian-stress-marks). |
| `qwen3_tts.perf_mode` | `off`, `flash_attention`, `cuda_perf` | `off` | Preset. `off` keeps normal defaults; `flash_attention` selects flash attention. `cuda_perf` also selects packing, optimized cache writes, F16 KV and convolution weights, stateful streaming decoding, and KV alignment 256. Explicit options override the preset. |
| `qwen3_tts.attention` | `mixed`, `auto`, `eager`, `flash` | `mixed` | `mixed` uses manual prefill and contiguous-K/V flash cached decoding for the talker and code predictor, with eager speech tokenization. `auto` uses the shared backend policy; `eager` disables flash; `flash` uses flash with K/V views. Explicit values override the preset; `cuda_perf` selects `flash`. |
| `qwen3_tts.activation_type` | `f32`, `bf16` | `f32` | `bf16` applies reference-style BF16 activation rounding to text projection, talker and code predictor. Weight storage is unchanged. Independent of `perf_mode`; may change the designed voice and does not guarantee token parity with PyTorch or Flash Attention 2. Validated on CUDA. |
| `qwen3_tts.packed_projections` | bool | `false`; `true` with `cuda_perf` | Pack QKV and gate/up projections in the talker and code predictor without changing weight dtype. |
| `qwen3_tts.kv_cache_write` | `standard`, `optimized` | `standard`; `optimized` with `cuda_perf` | Optimized cache views and I64 indices allow backend fusion where supported; no CUDA-version requirement. |
| `qwen3_tts.kv_cache_type` | `f32`, `f16` | `f32`; `f16` with `cuda_perf` | Talker and code-predictor KV storage. F16 reduces cache memory and may change numerical results. Explicit values override the preset. |
| `qwen3_tts.talker_kv_cache_alignment` | int ≥ 1 | `1`; `256` with `cuda_perf` | Round talker KV capacity to this many rows. Alignment 1 disables padding. Explicit values override the preset. Larger alignments may use more memory and change numerical results. |
| `qwen3_tts.stream_decoder` | `windowed`, `stateful` | `windowed`; `stateful` with `cuda_perf` | GGML streaming decoder. `stateful` carries convolution and attention history and caches graphs for exact chunk lengths. Uses more graph memory and can change audio. |
| `qwen3_tts.stitch_decode` | bool | `false` | Voice the concatenated speech codes of all text chunks in one decoder pass instead of voicing each chunk separately. Per-chunk voicing voices the voice-clone reference once per chunk and zeroes the stateful vocoder cache at every chunk boundary (measured on RK3588, 300 characters, 22.5 s reference: 7 vocoder runs for 159.9 s against 1 run for 57.5 s); the stitched pass costs device memory proportional to the utterance, since one decode call builds a vocoder graph sized by its frame count. |
| `qwen3_tts.reference_decoder_cache` | bool | `true` on CPU, else `false` (fork) | Offline voice cloning. The speech decoder normally decodes the reference codes together with every utterance and trims them off. With this option it decodes the reference once per cached voice prompt, keeps the convolution and attention state after it (about 5 MiB of host memory per voice), and decodes only the new codes of later utterances. The first utterance of a voice gains nothing and spends 5 to 8 % more decoder time. Same audio length and chunk boundaries; samples differ by rounding: about 100 dB SNR against the joint decode with F32 linear weights (`speech_decoder_weight_type=f32`), 36 to 49 dB with Q8_0, which amplifies the last bits when it quantizes activations. Applies to references shorter than 300 codec frames (24 s), longer ones are decoded as before; streaming is unchanged; requires the GGML decoder, and has no effect with `voice_prompt_cache_slots=0`. Validated on CPU. |
| `qwen3_tts.text_chunk_size` | positive integer | `8192`; `200` in `run()` with `offline_batch_size` above 1 for Base and CustomVoice (fork) | Split length, in characters, of offline requests that do not set `text_chunk_size`. Streaming ignores it. |
| `qwen3_tts.offline_batch_size` | integer 1..16 | `6` where the requirements hold (fork), else `1` | Sequences generated together: the requests of `run_batch()` and the text chunks of one offline request, see [Native Batching](#native-batching). `1` turns batching off. Above 1 requires the CPU backend with `activation_type=f32`, `kv_cache_type=f32`, `kv_cache_write=standard` and `talker_kv_cache_alignment=1`; elsewhere the session is refused. |
| `qwen3_tts.voice_prompt_cache_slots` | nonnegative integer | `1` | Cached voice-clone prompts; `0` disables prompt caching. |
| `qwen3_tts.weight_type` | `native`, `f32`, `f16`, `bf16`, `q8_0` | `native` | Talker weight storage fallback. |
| `qwen3_tts.talker_weight_type` | `native`, `f32`, `f16`, `bf16`, `q8_0` | inherits `weight_type` | Explicit talker weight storage override. |
| `qwen3_tts.speech_encoder_weight_type` | `native`, `f32`, `f16`, `bf16`, `q8_0` | `native` | Reference speech encoder matmul weight storage. |
| `qwen3_tts.speech_decoder_weight_type` | `native`, `f32`, `f16`, `bf16`, `q8_0` | `native` | Speech decoder matmul weight storage. |
| `qwen3_tts.conv1d_direct` | `auto`, `off`, `scalar`, `avx2`, `avx512` | `auto` (fork) | Speech decoder convolutions through the direct CPU kernels; see "Speech decoder on CPU". |
| `qwen3_tts.conv_weight_type` | `native`, `f32`, `f16` | `f32`; `f16` with `cuda_perf` | Speech tokenizer and speaker encoder convolution weight storage. The speech decoder convolutions that run through `conv1d_direct` ignore it. |
| `qwen3_tts.talker_graph_arena_mb` | positive integer | `32` | Talker graph arena. |
| `qwen3_tts.speech_encoder_graph_arena_mb` | positive integer | `32` | Reference speech encoder graph arena. |
| `qwen3_tts.speech_decoder_graph_arena_mb` | positive integer | `32` | Speech decoder graph arena. |
| `qwen3_tts.speaker_encoder_graph_arena_mb` | positive integer | `32` | Speaker encoder graph arena. |
| `qwen3_tts.talker_constant_context_mb` | positive integer | `4` | Talker constant tensor context. |
| `qwen3_tts.code_predictor_constant_context_mb` | positive integer | `4` | Code predictor constant tensor context. |
| `qwen3_tts.speech_decoder_constant_context_mb` | positive integer | `4` | Speech decoder constant tensor context. |
| `qwen3_tts.exec_plan` | JSON object of component plans, encoded as a string | `{}` | `{"speech_decoder":{"impl":"rknn","artifacts":{"main":"/models/decoder.rknn","first":"/models/decoder-first.rknn","window":"/models/decoder-window.rknn"}}}` selects the NPU decoder and skips GGML decoder weights. `main` is required; `first` optionally uses a smaller engine for the first streaming group; `window` optionally streams with window semantics. No decoder-specific params. See [component execution plans](../build/rockchip-npu.md#component-execution-plans). |

### Russian stress marks

Fork only. The original weights guess Russian stress and often guess wrong. Two parts fix that, and each needs the other:

1. an adapter trained to follow a combining acute (U+0301) after the stressed vowel, given in `qwen3_tts.lora`
   (for example `siriusfreak/qwen3-tts-12hz-1.7b-ru-stress-cf`);
2. the text normalizer `gigaedge_tts` with a [GigaEdge TTS](gigaedge_tts.md) GGUF. Only its text part runs: numbers, dates, units and
   Latin words become Russian words, homographs are read by the whole sentence, and the stressed vowel of every word of two
   or more vowels gets the mark.

```json
{
  "text_normalizers": {
    "ru": { "name": "gigaedge_tts", "path": "models/gigaedge-tts-f32.gguf" }
  },
  "models": [
    { "id": "qwen3_tts", "family": "qwen3_tts", "path": "models/qwen3-tts-1.7b-base.gguf", "task": "clon", "mode": "offline",
      "session_options": { "qwen3_tts.lora": "adapters/ru-stress-cf" } }
  ]
}
```

Without the adapter the marks make the original weights misread words. The normalizer replaces the built-in Russian pack of the
[shared text normalization](../framework/text_normalization.md), and `text_normalization` is then on by default for every
request; `text_normalization=false` turns it off for one. Every other language keeps its pack. It runs when the request's `language` is
Russian, or when it is empty or `Auto` and all Cyrillic letters of the text are Russian. A mark in the input, U+0301 after a
vowel or `+` before it, wins over the normalizer.

- A sentence with letters of another alphabet (other Cyrillic languages, Greek, Chinese) or Latin letters with diacritics
  ("café"), and a sentence in Latin letters alone, pass unchanged. In the other sentences symbols and emoji are dropped, and capitals stay only at the start.
- Words whose stress is not known, words of one vowel and words with `ё` get no mark. Of the two homograph models
  the surer one decides; they are right in most sentences, not in all of them.
- `text_chunk_size` counts the normalized text: the marks and the numbers written out make it longer.
- It always runs on the CPU, with the threads of the session. A semicolon becomes a full stop.
- It adds about 150 MB per session and 5 to 40 ms per short request.

`--log` prints the prepared text as `qwen3_tts.text_normalization.text`. The build needs the `gigaedge_tts` family.

## Speech decoder on CPU

With `qwen3_tts.conv1d_direct=auto`, the default in this fork, a CPU session runs the convolutional part of the speech
decoder (the input and output convolutions, the transposed convolutions and the residual units with their SnakeBeta
activations) through `conv1d_direct` ([neural_modules.md](../framework/neural_modules.md)) instead of `ggml_conv_1d`,
`ggml_conv_transpose_1d` and a scalar `sin`. `auto` takes the best kernel of the CPU:

| CPU | kernel |
|---|---|
| AMX-BF16 | the wide convolutions on AMX-BF16 tiles, the rest on AVX-512; `AUDIOCPP_QWEN3_CODEC_AMX=0` or `AUDIOCPP_AMX=0` leaves the AVX-512 kernel for all |
| AVX-512F | AVX-512, F32 weights |
| AVX2+FMA | AVX2, F32 weights |
| others, and every non-CPU backend | the ggml graphs |

`off` keeps the ggml graphs, bit for bit. `scalar`, `avx2` and `avx512` force one F32 kernel and are rejected on a
non-CPU session or a CPU without it; `scalar` is a reference, slower than the ggml graphs. The vector kernels need GCC
or Clang: an MSVC build has only `scalar`, and `auto` keeps the ggml graphs there. These convolutions keep their own
packed weights whatever `conv_weight_type` says. Both streaming decoders use them too.

The waveform differs from `off` by rounding. F32 kernels: more than 100 dB SNR with F32 linear weights
(`speech_decoder_weight_type=f32`), 57 to 94 dB with the Q8_0 GGUF, whose linear layers quantize activations and amplify
the last bits. AMX tiles: 50 to 56 dB with Q8_0. The output does not depend on the thread count.

Measured with the Q8_0 GGUF of the 1.7B Base model, voice cloning with a 5.3 s reference, six lines of 2 to 4 s, median of
interleaved runs, no AMX and one line at a time. "Upstream" decodes the reference with every line on the ggml graphs; "this
fork" has the direct kernels and `reference_decoder_cache`. Decoder time is per codec frame (80 ms) of new audio.

| CPU | threads | decoder, upstream -> this fork | real-time factor |
|---|---:|---|---|
| AMD Ryzen 9 5950X (AVX2) | 6 | 121 ms -> 11.4 ms | 2.91 -> 1.45 |
| AMD Ryzen 9 5950X (AVX2) | 12 | 106 ms -> 8.5 ms | 2.57 -> 1.32 |
| Intel Xeon Gold 5412U (AVX-512, AMX off) | 6 | 99 ms -> 8.0 ms | 2.18 -> 1.02 |
| Intel Xeon Gold 5412U (AVX-512, AMX off) | 12 | 84 ms -> 4.3 ms | 1.59 -> 0.59 |

## Native Batching

With `qwen3_tts.offline_batch_size=N` above 1 offline sessions of all three variants implement
`IBatchedOfflineVoiceTaskSession::run_batch`, behind the server's
[`/v1/tasks/batch`](../../app/server/api.md#post-v1tasksbatch). Up to N sequences share every pass over the weights of
the talker and of the code predictor. On a CPU most of the time of a pass goes
into reading the weights, so N sequences together take less than one after another.

```bash
audiocpp_server --backend cpu --threads 8 --family qwen3_tts --task clon \
  --model models/Qwen3-TTS-12Hz-1.7B-Base --session-option qwen3_tts.offline_batch_size=4
```

- Requests may differ in text, voice, seed, sampling options and `max_tokens`.
  Each has its own random stream and gives the audio of `run()` with the same
  options. Utterances above about 20 seconds can differ in rounding and so in the
  codes they sample: their K/V cache has 512 rows or more, and there the attention
  of a single sequence sums in an order that depends on `threads`. With
  `attention=eager` they depend on the size of that cache, which earlier requests of
  the session leave larger, with and without lanes.
- A request is decoded and reported, with its index, as soon as it ends. Its lane
  takes the next waiting request at the following frame.
- A request that cannot be served does not stop the others. When they are done,
  the batch ends with an error that names the failed ones. On the server it is the
  `error` event after the `task.batch.result` events. The other text chunks of a
  failed request are not generated further.
- The text chunks of one offline request take lanes in the same way, in `run()` and
  `/v1/audio/speech` as well as in a batch, and are joined in order. Only a text
  longer than `text_chunk_size` has more than one. Each chunk starts its intonation
  anew, as without lanes; VoiceDesign also designs the voice anew for each chunk.
- Fork defaults on the CPU backend: 6 lanes, and a single offline text of Base or
  CustomVoice above 200 characters is split at sentence ends (at a comma or a space
  where a sentence is longer). The requests of a batch stay as the client cut them.
  To get a whole phrase as one sequence, send `text_chunk_size=8192` with the request
  (`"options": {"text_chunk_size": 8192}` in `/v1/audio/speech`), or set the session
  option `qwen3_tts.text_chunk_size=8192` for all requests; the lanes then serve only
  `run_batch()`. `qwen3_tts.offline_batch_size=1` restores the upstream behaviour altogether.
- Streaming requests are never split by these defaults nor batched. A stream that sets
  `text_chunk_size` itself is generated in order, one chunk at a time.
- The weights and the speech decoder are shared. A lane adds its talker K/V cache,
  about 0.22 MiB per row (12.5 rows per second of audio) for the 1.7B models. The
  cache stays for the next batch up to 2560 rows of all lanes together (about
  560 MiB); a larger one is released when its batch ends.
- Only the CPU backend batches, with the cache settings listed for
  `qwen3_tts.offline_batch_size`. With other settings, and with one lane, `run_batch()` is not
  available and `/v1/tasks/batch` answers 400: send the requests one by one.

## Rockchip NPU decoder

The speech decoder stage can run on a Rockchip NPU through `librknnrt` instead
of ggml. The path is opt-in at build time:

```bash
cmake -S . -B build -DENGINE_ENABLE_RKNN=ON \
  -DENGINE_RKNN_INCLUDE_DIR=/usr/local/include \
  -DENGINE_RKNN_LIBRARY=/usr/lib/librknnrt.so
```

The `.rknn` must be the stateful fp16 vocoder export for the same checkpoint
and target SoC: inputs `audio_codes`, `freqs_in`, `cache_valid`, `cache_in`;
outputs `audio_values` and `cache_out`; 1920 samples per token at 24 kHz, with
the convolution and KV cache carried across steps in the graph I/O. The
optional first-group model runs the first token group at a smaller compiled
batch; the cache layout is batch-independent, so its cache feeds the main
model directly. The optional window model (`artifacts.window`) streams with the
ggml path's window semantics instead: every event runs a full decode of its
whole `[left context + new]` window from a zeroed cache and drops the context
frames' audio, so each event reproduces the CPU streaming function exactly
(25 frames re-voiced per event, at one NPU step of `25 + frames_per_event`
tokens). Naming the same file as `main` aliases it: the resident engine covers
the default 25 + 12 window; a dedicated export compiled at `--codes-length
25 + stream_frames_per_event` is cheaper per event. Offline decoding keeps
using `main`. A `.rknn` is compiled per SoC and is not portable between
chips. Build the file with
[`tools/rknn/prepare_qwen3_tts_rknn_vocoder.py`](../../tools/rknn/prepare_qwen3_tts_rknn_vocoder.py)
and see [the Rockchip NPU build guide](../build/rockchip-npu.md) for the toolkit
venv, the measured numbers, and the limits of this path. This path is opt-in
and validated only on RK3588.

