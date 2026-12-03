# CrisperWhisper 2.0

> [!WARNING]
> If SOXR is unavailable, a built-in resampler is used. Output may differ from the SOXR path.

[CrisperWhisper 2.0 Large](https://huggingface.co/nyralabs/CrisperWhisper2.0_large)
is a Whisper encoder-decoder model for verbatim and intended transcription.
The model weights and generated outputs use the upstream non-commercial research
license. See the checkpoint's license before using or redistributing them.

| Field | Value |
|---|---|
| Family | `crisperwhisper` |
| Tasks | `asr`, `align` |
| Modes | ASR: `offline`, `streaming`; alignment: `offline` |
| Output | Transcript and optional word timestamps |
| Long-form audio | Continuation windows up to 30 seconds; each starts where the previous one's last kept word ends |
| Languages | Whisper language codes, or automatic detection (default) |

The BF16 and Q8_0 GGUF packages contain the tokenizer and configuration. Use
`crisperwhisper-2-large-q8_0.gguf` for the smaller package; no external tokenizer
files are required.

## Plain Whisper checkpoints (fork)

In this fork the `crisperwhisper` family also runs plain Whisper checkpoints, whose
tokenizer has no CrisperWhisper mode tokens. Checked with two models:

| Checkpoint | License | FLEURS ru WER | FLEURS en WER |
|---|---|---|---|
| [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | MIT | 4.42 % | 4.34 % |
| TheWhisper large-v3-turbo ([TheStageAI/thewhisper-large-v3-turbo](https://huggingface.co/TheStageAI/thewhisper-large-v3-turbo), a fine-tune of turbo) | CC BY 4.0 | 3.93 % | 4.10 % |

When `[verbatim_1]` is not in the vocabulary, the prompt skips the mode tokens and
puts the previous window's text after `<|startofprev|>`, the way Whisper was trained.
`verbatim` and `intended` then give the same prompt, and `verbatimize` is refused.
Language detection, long-form seeking, the faster encoder and the AMX paths work as
for CrisperWhisper 2.0. The embedded model spec is the family's, so the loader log
names the variant "CrisperWhisper 2.0" for these files too.

The numbers: FLEURS test sets (775 Russian, 647 English utterances), q8_0 GGUFs,
explicit `language`, CUDA on an NVIDIA RTX 5060 Ti 16 GB, Whisper's text normalizers
with `ё` folded into `е` for Russian, corpus WER. TheWhisper is better on Russian by
0.50 points (paired bootstrap, 95 % interval -0.80 to -0.21) and on English by 0.24
(-0.51 to +0.01, borderline). Speed and memory are the same for both: 122 s for the
Russian set and 82 s for the English one including model load, about 1.2 GiB of VRAM
above idle.
The same weights in whisper.cpp's q8_0 format, run on CPU by a whisper.cpp-based
engine, give the same WER within 0.05 points.

Convert them like any checkpoint of the family (see [Conversion](#conversion)),
with `--type q8_0`. TheWhisper's `model.safetensors` is FP32, while turbo's is F16;
the converter keeps the tensors it does not quantize (convolutions, norms, biases) in
the source type, so cast the FP32 checkpoint to F16 first to get turbo's layout:
587 tensors, 232 of them Q8_0 and 355 F16, about 934 MB. TheWhisper ships an empty
`suppress_tokens` list where turbo suppresses 88 tokens; the family reads the list
from each checkpoint's `generation_config.json`, so this is a difference of the
models, not of the engine.

## CLI

```bash
audiocpp_cli --task asr --family crisperwhisper \
  --model models/CrisperWhisper2.0-GGUF/crisperwhisper-2-large-bf16.gguf \
  --backend cuda --audio speech.wav \
  --request-option language=en \
  --text-out transcript.txt --words-out words.json --log
```

Use `transcription_mode=intended` for cleaned transcription, including normalized
numbers. The default `verbatim` mode preserves disfluencies and vocal events.
Without `language`, or with `language=auto`, the spoken language is detected once
per request: one decoder step after `<|startoftranscript|>` on the first window
(the first 30 seconds), taking the most likely language token, as
`detect_language` does in openai/whisper. Every window of the request is then
transcribed in that language, and the detected code is returned in the
transcript `language` field. The log line `detected_language=` shows the
probability and the runner-up languages. Detection reuses the encoder pass of
the first window, so it costs a single decoder step. An explicit code skips
detection and decodes exactly as before. A recording that switches language
mid-way keeps the first window's language; send such parts as separate requests.

### Faster encoder (opt-in)

Two session options trade bit-exactness with the reference for encoder speed. In this
fork both fast lowerings are the default; `explicit` / `exact` give the reference lowering.

| Session option | Values | Effect |
|---|---|---|
| `crisperwhisper.encoder_attention` | `flash` (default), `explicit` | `flash` runs encoder self-attention through `ggml_flash_attn_ext` instead of matmul + softmax over a `[heads, 1500, 1500]` score tensor. On CPU this is the largest single saving. On CPUs with AMX the tiled kernel uses BF16 tiles (fork: on by default, `GGML_FA_AMX=0` turns it off). |
| `crisperwhisper.encoder_gelu` | `approx_erf` (default on CPU), `exact` (default on other backends) | `approx_erf` uses the vectorized CPU erf kernel for the encoder GELUs instead of the scalar `erff` loop. The kernel (`GGML_UNARY_OP_GELU_ERF_APPROX`) exists only in the ggml CPU backend, so on CUDA, Metal, Vulkan and other backends the default is `exact`; an explicit `approx_erf` there falls back to `exact` with a warning. |

`flash` and `approx_erf` change rounding, so a word can occasionally differ from the
explicit path; they do not change the decoding algorithm. Each window's log line reports
`encoder_ms`, `decoder_ms` and `decoder_steps`; request totals are in the timing log
(`crisperwhisper.encoder_ms`, `crisperwhisper.decoder_ms`, `crisperwhisper.decoder_steps`).

To restore disfluencies in a known clean transcript, use
`--request-option transcription_mode=verbatimize --text "Your clean transcript"`.
This mode requires audio no longer than 30 seconds.

To align an existing transcript, use `--task align --text "The words spoken"`
with `--audio` and `--words-out`. Alignment first transcribes the recording,
then maps the supplied words onto those timestamps. Unmatched words are
interpolated between neighboring anchors; they are not independently detected
in the audio. Alignment supports long recordings in offline mode.

Long recordings are processed in overlapping windows. Each window receives the
last confirmed words as context. `--mode streaming` emits newly committed text
after each window. It requires the complete input recording; it is not live PCM
or causal streaming. Concatenate text deltas to obtain the final transcript.

## Server

Register separate model IDs for transcription and alignment in the server config:

```json
{
  "host": "127.0.0.1",
  "port": 8080,
  "backend": "cuda",
  "lazy_load": true,
  "models": [
    {
      "id": "crisperwhisper",
      "family": "crisperwhisper",
      "path": "/path/to/crisperwhisper-2-large-q8_0.gguf",
      "task": "asr",
      "mode": "streaming"
    },
    {
      "id": "crisperwhisper-align",
      "family": "crisperwhisper",
      "path": "/path/to/crisperwhisper-2-large-q8_0.gguf",
      "task": "align",
      "mode": "offline"
    }
  ]
}
```

```bash
audiocpp_server --config server.json --log

curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -F model=crisperwhisper -F file=@speech.wav -F language=en -F stream=true

curl http://127.0.0.1:8080/v1/audio/alignments \
  -F model=crisperwhisper-align -F file=@speech.wav \
  -F language=en -F 'text=The words spoken in the recording.'
```

Omit `stream=true` for a final transcription response. Streaming emits ordinary
`transcript.text.delta` events after each continuation window; it does not accept
live microphone chunks. See [usage](../usage.md) for server options.

## Common Options

| Option | Default | Meaning |
|---|---|---|
| `--audio` | Required | Input recording. |
| `--text-out` | None | Save the transcript. |
| `--words-out` | None | Save word timestamps as JSON; also enables timestamp output. |
| `--mode` | `offline` | `offline` or window-based `streaming`. |

## Request Options (use with `--request-option`)

| Option | Default | Meaning |
|---|---|---|
| `language` | `auto` | Whisper language code, such as `de`, `fr`, `es`, or `ja`; `auto` detects it from the first window. |
| `transcription_mode` | `verbatim` | `verbatim`, `intended`, or `verbatimize` with a clean transcript supplied through `--text`. |
| `return_timestamps` | `false` | Return word timestamps. |
| `max_tokens` | `256` | Maximum generated tokens per window, up to 439 and limited by remaining decoder context. |
| `audio_chunk_mode` | `auto` | `auto` seeks: the next window starts at the end of the last word kept from the previous one, so a window that stops early does not drop the rest of its audio (as openai/whisper `transcribe()` does with word timestamps). A stretch with speech energy but no words inside a window (the decoder jumped over it) is decoded again in a window of at most 10 seconds that ends where the words resume, with and without the previous-text prompt; that retry runs the encoder on 10 seconds instead of 30 (the cross-attention cache after them holds encoded silence) and is encoded again over 30 seconds only if its decode runs out of tokens. A retry that hears at most 3 words (music, noise) is followed by a retry of the rest of its stretch, not by a 30 second window. After 40 words without any punctuation the next window is decoded without the previous-text prompt. `fixed` steps by `duration - overlap`. `none` requires at most 30 seconds. |
| `audio_chunk_duration_sec` | `30` | Encoder window length, at most 30 seconds. |
| `audio_chunk_overlap_sec` | `4` | Overlap between `fixed` windows; must be less than window length. |

## Session Options (use with `--session-option`)

| Option | Default | Meaning |
|---|---|---|
| `crisperwhisper.weight_type` | `native` | Matmul weight storage override. |

## Conversion

Convert the original checkpoint with the standard GGUF tool. Configuration,
tokenizer, license, and model spec are embedded in the resulting file.

```bash
audiocpp_gguf --input /path/to/checkpoint/model.safetensors \
  --root /path/to/checkpoint --family crisperwhisper \
  --model-spec model_specs/crisperwhisper.json --type orig \
  --output crisperwhisper-2-large-bf16.gguf
```
