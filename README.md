# amx-community/audio.cpp — a CPU-first fork for Intel AMX

This is a fork of [0xShug0/audio.cpp](https://github.com/0xShug0/audio.cpp) tuned for **CPU-only inference on Intel Xeon
with AMX** (Advanced Matrix Extensions: Sapphire Rapids and newer). We run it in production on an
**Intel Xeon Gold 5412U (Sapphire Rapids, 24 cores, AMX-INT8/BF16) with 256 GB DDR5 and no GPU** — speech recognition
and TTS for a personal voice assistant.

- **Default branch `amx`** = upstream + a linear series of patches; `main` mirrors upstream. Each rebase onto a
  newer upstream is tagged `amx-<date>-<upstream sha>`; the current base is upstream `cc24933d`, tag
  `amx-2026-12-27-cc24933`.
- **AMX switches itself on.** Where the CPU has AMX, the fork's AMX paths turn on by themselves: each checks CPUID and, on
  Linux, asks the kernel for the AMX tile state at run time. On any other CPU they quietly stay off, so the same code serves
  Xeons with AMX, older Intel CPUs and AMD. `AUDIOCPP_AMX=0` turns all of them off, and each path also has its own switch
  ([table](#amx-on-by-default)). They round to BF16 or INT8, the way GPU stacks use FP16 or BF16, so the texts are not bit
  for bit those of the stock path; WER with and without AMX is [below](#amx-on-by-default).
- **It is of use without AMX too.** Qwen3-TTS voice cloning on an AVX2-only CPU needs no option to be faster than
  upstream: direct convolutions, a cached voice reference and batching are on by default, see
  [the table](#qwen3-tts-on-a-cpu-without-amx). GigaAM on such a CPU runs at upstream's speed: GigaAM-v4, 10 min of
  Russian speech, Ryzen 9 5950X (AVX2, 14 threads, 5 runs each): Q8_0 10.46 s against upstream's 10.57 s, F16 8.51 s against
  8.58 s (measured on an earlier base). Its GigaAM texts differ from upstream's only where the fork means them to (the
  checkpoint's F16 RoPE tables, 30 s long-form chunks).
- **AMX in upstream's optimized CPU implementation** (`--backend-impl optimized_v1`): its AMX-INT8 tier started here and is
  upstream since [#1677](https://github.com/0xShug0/audio.cpp/pull/1677). Its Q8_0 products with 32 or more columns run on AMX tiles and give the results of its AVX-512
  VNNI kernel bit for bit. Under `optimized_v1` the fork's AMX weight buffer stays off unless `AUDIOCPP_AMX_STORES` names
  stores; the default implementation keeps it. `GGML_OPTIMIZED_AMX=0` (upstream) or `AUDIOCPP_AMX=0` (fork) turns the tier
  off. Xeon Gold 5412U on the e6f39a4 base, whole process with model load, median of 3, GigaAM-v4 Q8_0, 50 min of Russian
  speech, 16 threads: upstream 53.6 s, upstream `optimized_v1` 33.3 s, this fork by default 29.8 s, this fork with
  `optimized_v1` 26.4 s.
- The upstream README follows below unchanged.

### Upstream now

What started here and is merged into 0xShug0/audio.cpp; the fork no longer carries its own copies.

| What | Pull requests |
|---|---|
| GigaAM-v4: the port, streaming with word timestamps, any input rate and end of phrase | [#1434](https://github.com/0xShug0/audio.cpp/pull/1434), [#1440](https://github.com/0xShug0/audio.cpp/pull/1440), [#1473](https://github.com/0xShug0/audio.cpp/pull/1473) |
| GigaAM's own long-form VAD (`gigaam_vad`), Silero VAD segmentation by default for GigaAM | [#1723](https://github.com/0xShug0/audio.cpp/pull/1723), [#1575](https://github.com/0xShug0/audio.cpp/pull/1575) |
| Words, voice activity and segments on the server's details routes, the kind of word list in a stream event, Kroko's spans | [#1477](https://github.com/0xShug0/audio.cpp/pull/1477), [#1499](https://github.com/0xShug0/audio.cpp/pull/1499), [#1500](https://github.com/0xShug0/audio.cpp/pull/1500) |
| Whisper: encoder flash attention and approximate GELU, plain checkpoints with ready packages, windows that start at the last kept word | [#1538](https://github.com/0xShug0/audio.cpp/pull/1538), [#1553](https://github.com/0xShug0/audio.cpp/pull/1553), [#1537](https://github.com/0xShug0/audio.cpp/pull/1537) |
| GigaEdge TTS with the direct Conv1d kernel (`conv1d_direct`), bounded graph caches | [#1488](https://github.com/0xShug0/audio.cpp/pull/1488), [#1514](https://github.com/0xShug0/audio.cpp/pull/1514) |
| `conv1d_direct` for the HiFT vocoder of CosyVoice3 | [#1528](https://github.com/0xShug0/audio.cpp/pull/1528) |
| AMX-INT8 tier of `optimized_v1` | [#1677](https://github.com/0xShug0/audio.cpp/pull/1677) |
| Supertonic 3: Q8_0 package without per-run copies; **new in this base:** vectorized erf GELU, pointwise convolutions as linears | [#1731](https://github.com/0xShug0/audio.cpp/pull/1731), [#1903](https://github.com/0xShug0/audio.cpp/pull/1903), [#1904](https://github.com/0xShug0/audio.cpp/pull/1904) |
| Convolution bias by broadcasting (**new in this base**) | [#1934](https://github.com/0xShug0/audio.cpp/pull/1934) |
| TinyASR (**new in this base**) | [#1886](https://github.com/0xShug0/audio.cpp/pull/1886) |
| Graph optimizer fix, thread count of the server, Windows packages with llamafile SGEMM | [#1476](https://github.com/0xShug0/audio.cpp/pull/1476), [#1510](https://github.com/0xShug0/audio.cpp/pull/1510), [#1518](https://github.com/0xShug0/audio.cpp/pull/1518), [#1866](https://github.com/0xShug0/audio.cpp/pull/1866) |

The switch `AUDIOCPP_SUPERTONIC_GELU_EXACT` is gone with the fork's copy of that GELU. GigaAM Multilingual-v2 came upstream
from another contributor ([#1475](https://github.com/0xShug0/audio.cpp/pull/1475)); it shares the Zapformer code, so the fork's AMX paths and RoPE tables apply to it (checked, see
[below](#multilingual-v2-with-the-amx-paths)); the other GigaAM additions share the code but were not checked on it. In this
base the Conformer checkpoints of GigaAM (v2, v3 and the VAD) run on upstream's shared Conformer runtime ([#1932](https://github.com/0xShug0/audio.cpp/pull/1932)); v4 and
Multilingual-v2 keep the Zapformer graphs the fork's additions build on.

## What the fork adds

| Change | How to enable | What it does |
|---|---|---|
| AMX weight buffer | on by default with AMX-INT8; `AUDIOCPP_AMX_STORES=0` turns it off, `=<store>[,<store>…]` or `all` picks the stores | Q8_0 matrices of the weight stores go to ggml's AMX buffer type, packed 16 columns at a time; their MUL_MATs run there on an AVX512-VNNI kernel for up to 12 rows at once (`GGML_AMX_Q8_ROWS=0`: on AMX-INT8 tiles, as in upstream ggml; the same bits, slower), see [below](#q8_0-products-in-the-amx-buffer) |
| AMX flash attention | on by default with AMX-BF16; `GGML_FA_AMX=0` turns it off | Q·Kᵀ and softmax·V of the tiled CPU flash attention on AMX-BF16 tiles. Its softmax makes no denormal numbers, which cost more than the rest of it on wide score ranges (`GGML_FA_SOFTMAX_NODENORM=0` returns the plain exp; the output is the same) |
| AMX Conv1d for HiFT | on by default with AMX-BF16; `AUDIOCPP_HIFT_AMX=0` turns it off | stride-1 Conv1d of the HiFT vocoder on AMX-BF16 tiles, no im2col; the padding, Snake, bias and residual around it run inside the same ops (`AUDIOCPP_HIFT_AMX_FUSE=0` returns the separate ones; the output is the same) |
| Text normalizer of each language | `text_normalizers` in the server config, for example `{"ru": {"name": "gigaedge_tts", "path": "..."}}` | Qwen3-TTS and CosyVoice3 can hand a language to a normalizer of its own; the other languages keep the built-in packs, and without the setting nothing changes. The first one is the text part of GigaEdge TTS for Russian: numbers that agree with the sentence, homographs, stress marks; see [docs](docs/framework/text_normalization.md#choosing-the-normalizer-of-a-language) |
| AMX for GigaEdge TTS | opt-in: `--session-option gigaedge_tts.conv1d_amx=true` (CLI and server) or `AUDIOCPP_GIGAEDGE_AMX=1` | the wide flow and decoder convolutions on AMX-BF16 tiles: ×1.4–1.55 on 1 thread, ×1.16–1.20 on 8; not bit-exact, so off by default; see [below](#gigaedge-tts) |
| AMX for the Fish DAC codec | on by default with AMX-BF16; `AUDIOCPP_FISH_CODEC_AMX=0` turns it off, `AUDIOCPP_FISH_CODEC_FP16=1` takes the AVX512-FP16 tiles instead | the waveform decoder of the Fish DAC codec (Fish Audio Drama 3, `fish_drama3`, and Fish Audio S2, `fish_audio`) on `conv1d_direct`: Conv1d on AMX-BF16 tiles, ConvTranspose1d in polyphase form, the Snakes in the input gather; the codec 21 → 2 ms per audio frame, see [below](#fish-dac-codec) |
| Qwen3-TTS speech decoder | on by default with AVX2, AVX-512 or AMX-BF16; `--session-option qwen3_tts.conv1d_direct=off` returns the ggml graphs, `AUDIOCPP_QWEN3_CODEC_AMX=0` only the AMX tiles | the convolutions of the waveform decoder (`qwen3_tts`) on `conv1d_direct`: Conv1d on AMX-BF16 tiles or the F32 kernels, ConvTranspose1d in polyphase form, the SnakeBetas in the input gather; the decoder 28.3 → 3.4 ms per 80 ms frame on 6 threads of the Xeon, see [below](#qwen3-tts-speech-decoder) |
| Qwen3-TTS cached voice reference | on by default on the CPU backend; `--session-option qwen3_tts.reference_decoder_cache=false` turns it off | offline voice cloning decodes the reference once per voice instead of with every utterance; see [the model page](docs/models/qwen3_tts.md#session-options-use-with---session-option) |
| Qwen3-TTS K/V cache in place | always on the CPU backend; `AUDIOCPP_QWEN3_KV_VIEW=0` returns the copy | a step no longer copies the whole cache of every layer; the same bytes |
| Qwen3-TTS in batches | on by default on the CPU backend; `--session-option qwen3_tts.offline_batch_size=1` turns it off, `qwen3_tts.text_chunk_size=8192` keeps long texts whole | `/v1/tasks/batch` for `qwen3_tts`, and a single offline text above 200 characters cut at sentence ends: up to 6 sequences share every pass over the weights, an audiobook chapter at a real-time factor of 0.077 instead of 0.194, see [below](#qwen3-tts-in-batches) |
| AMX tier of `optimized_v1` | upstream since [#1677](https://github.com/0xShug0/audio.cpp/pull/1677) (`--backend-impl optimized_v1` with AMX-INT8; `GGML_OPTIMIZED_AMX=0`, backend parameters `isa=amx` / `isa=avx512`); the fork adds `AUDIOCPP_AMX=0` as one more off switch and keeps its AMX weight buffer off under `optimized_v1` unless `AUDIOCPP_AMX_STORES` names stores | upstream's optimized CPU implementation runs its Q8_0 products with 32 or more columns on AMX-INT8 tiles, bit-identical to its VNNI kernel |
| RoPE memo | `GGML_ROPE_MEMO=1` (opt-in, not AMX) | caches RoPE sin/cos rows that DiT models recompute in every layer and step |
| GigaAM-v4 beyond upstream | `head=both`, `hotwords`, `timestamp_unit=token`, `beam_size`, … | word confidence, the `ctc` revision, both heads, hotwords, Silero VAD with `transcribe_longform`'s settings, beam search, the checkpoint's F16 RoPE tables; see [below](#gigaam-v4) |
| Plain Whisper | upstream since [#1553](https://github.com/0xShug0/audio.cpp/pull/1553): packages `whisper_large_v3_turbo_q8_0` and `thewhisper_large_v3_turbo_q8_0` of the `crisperwhisper` family | the fork adds the FLEURS WER of both on the model page, ru / en: turbo 4.42 / 4.34 %, TheWhisper 3.93 / 4.10 % (CUDA; Russian with ё folded into е); see [the model page](docs/models/crisperwhisper.md#plain-whisper-checkpoints). On long recordings on the CPU we recommend TheWhisper, see [below](#whisper-on-long-recordings) |
| Whisper language detection | `language=auto` (now the default) or no language | one decoder step on the first 30 s picks the language (as `detect_language` in openai/whisper); it is returned in the transcription JSON |
| Whisper encoder on AMX | on by default with AMX-BF16 (`GGML_FA_AMX=0` turns it off) | upstream's encoder flash attention ([#1538](https://github.com/0xShug0/audio.cpp/pull/1538), session option `crisperwhisper.attention`) asks for F32 precision; on the CPU backend the fork builds it at default precision, so the AMX-BF16 tiles take it (without AMX the CPU kernel computes the same either way). The fork also keeps the cross-attention value cache transposed, so the decoder does not copy it on every step. The fork's own options `crisperwhisper.encoder_attention` and `crisperwhisper.encoder_gelu` are gone; use `crisperwhisper.attention=eager` for the explicit graph |
| Whisper on long recordings | upstream since [#1537](https://github.com/0xShug0/audio.cpp/pull/1537) (`audio_chunk_mode=auto`) | each window starts at the last kept word. The fork's re-decoding of skipped speech and its punctuation guard are no longer carried; see [below](#whisper-on-long-recordings) for what that changes |
| im2col by output rows | always (CPU) | ggml-cpu's F32/F16 im2col gives each thread a block of output rows instead of a share of the channels of every row, and copies contiguous taps; the output is bit-identical. The im2col of the CosyVoice3 flow's position convolution 550 → 258 ms per pass (Ryzen 9 5950X, 14 threads), about 1 % of the synthesis |
| Decoder attention split over the open keys | on (CPU), off with `GGML_FA_SPLIT_VALID=0` | flash attention with one query row and 512 or more keys splits only the keys the mask leaves open over the threads, not the unwritten tail of the K/V cache. It needs F16 or F32 K and V of the same type, one F16 mask row shared by all heads, and no attention sinks; anything else is split by capacity as before. The last bits change as they do with the number of threads, so a sampling decoder takes another take with the same seed. Measured on the CosyVoice3 decoder: a step 13 % faster at 11 s of audio and a third at 30 s, nothing at 4 s (12 threads); Qwen3-TTS decoding one row at a time gains nothing |
| Supertonic 3 Q8_0 package | upstream since [#1731](https://github.com/0xShug0/audio.cpp/pull/1731) (recipe in [docs/tts.md](docs/tts.md#q8_0-package)) | the fork adds the AMX weight buffer for its Q8_0 pointwise kernels (`supertonic.weights`, on by default with AMX-INT8). See [below](#supertonic-3) |
| `[amx]` line in the log | always | the line saying how many tensors went to the AMX buffer goes through the engine log when one is set up (`--log`, a log file, the C API's log callback), else to stderr as before; same text |

## AMX on by default

A path switches on when the CPU reports it in CPUID leaf 7 (AMX-TILE with AMX-INT8 for the weight buffer; AMX-TILE with
AMX-BF16 and AVX512-BF16 for the BF16 paths) and, on Linux, the kernel grants the tile state
(`arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)`). The check runs once per process
(`include/engine/framework/core/amx.h`; `ggml-cpu/fa-amx.h` repeats it, since ggml cannot include framework headers).
Otherwise the stock path runs and nothing is printed. A switch is off with `0`, `off`, `false`, `no`, `none` or an empty
value; `1` keeps working as before.

| Path | Switches on with | Turn off | What runs on AMX |
|---|---|---|---|
| AMX weight buffer | AMX-INT8 | `AUDIOCPP_AMX_STORES=0` | Q8_0 matrices of `gigaam_asr.weights` (GigaAM v3, v4, Multilingual-v2), `crisperwhisper.weights` (Whisper, CrisperWhisper), `cosyvoice3.flow.dit.weights` and `cosyvoice3.ar.weights` (the CosyVoice3 flow and its autoregressive decoder), `supertonic.weights` (the pointwise kernels of a Supertonic 3 Q8_0 package; F16 has none) and `qwen3_tts.talker.weights` (the Qwen3-TTS talker and code predictor): the stores measured to gain. `AUDIOCPP_AMX_STORES=<store>[,<store>…]` or `all` names the stores as before. The log says `[amx] <store>: N Q8_0 tensors, … MiB in the AMX buffer` |
| AMX flash attention | AMX-BF16 | `GGML_FA_AMX=0` | the tiled CPU flash attention (64 or more query rows, F16/F32 K and V, head sizes divisible by 32) of every model that does not ask for F32 attention: the Whisper encoder (the fork asks for default precision there on the CPU backend) and the CosyVoice3 flow DiT. GigaAM asks for F32 and is not affected |
| AMX Conv1d for HiFT | AMX-BF16 | `AUDIOCPP_HIFT_AMX=0` | the stride-1 convolutions of the HiFT vocoder (CosyVoice3) on the CPU backend; off, they run on upstream's direct F32 kernel (`cosyvoice3.conv1d_direct`) |
| AMX for the Fish DAC codec | AMX-BF16 | `AUDIOCPP_FISH_CODEC_AMX=0` | the decoder convolutions of the Fish DAC codec (`fish_drama3`, `fish_audio`) on the CPU backend: 25 Conv1d and 6 ConvTranspose1d (polyphase); the last conv (96 → 1, no AMX shape) on the AVX512-FP16 tiles where the CPU has them. Off, the F16 graph runs (im2col + GEMM, `ggml_conv_transpose_1d`) |
| AMX for the Qwen3-TTS speech decoder | AMX-BF16, with `qwen3_tts.conv1d_direct=auto` (the default) | `AUDIOCPP_QWEN3_CODEC_AMX=0` | 25 Conv1d and 4 ConvTranspose1d (polyphase) of the `qwen3_tts` speech decoder on the CPU backend; the two 1024 → 1024 upsamplers and the last conv (96 → 1) on the F32 AVX-512 kernel, which also takes all of them with the switch off. `m5_tts` and `libra_tts`, which use the same decoder, do not ask for it. The log says `[amx] qwen3_tts.speech_decoder: …` |
| AMX tier of `optimized_v1` | AMX-INT8, with `--backend-impl optimized_v1` | `GGML_OPTIMIZED_AMX=0` | the Q8_0 matrix products of `optimized_v1` with 32 or more columns; under `optimized_v1` the AMX weight buffer is off unless `AUDIOCPP_AMX_STORES` names stores |
| every AMX path | | `AUDIOCPP_AMX=0` | |

The AMX paths are CPU-only: other backends never take them. `GGML_ROPE_MEMO` stays opt-in: it is not an AMX path, it keeps
per-thread rows that grow with the number of positions, and it gains only in DiT models.

**Quality with and without AMX** (FLEURS test, the same 300 random utterances per language for every row; Whisper's text
normalizers and corpus WER as in transcribe.cpp's FLEURS scoring; offline; 16 threads):

| Model | Test set | WER with AMX (default) | WER with `AUDIOCPP_AMX=0` | Texts that differ | Words that differ |
|---|---|---|---|---|---|
| GigaAM-v4 e2e, Q8_0 | Russian, 300 | 4.69 % | 4.68 % | 10 of 300 | 13 of 5936 |
| GigaAM-v4 e2e, Q8_0 | English, 300 | 4.86 % | 4.85 % | 17 of 300 | 22 of 6494 |
| Whisper large-v3-turbo q8_0, `language=en` | English, 300 | 4.08 % | 4.12 % | 5 of 300 | 9 of 6502 |

GigaAM F16 has no AMX path (its attention asks for F32), so its texts do not change. On the full FLEURS test sets the
GigaAM numbers are in [the GigaAM-v4 section](#long-audio) (Q8_0 4.34 / 4.86 % with AMX, 4.36 / 4.92 % without).

**Speed with and without AMX** (Xeon Gold 5412U, the machine otherwise idle, whole process with model load, median of 3):

| | AMX (default) | `AUDIOCPP_AMX=0` | |
|---|---|---|---|
| GigaAM-v4 Q8_0, 40 min English podcast, 24 threads | 13.98 s | 23.20 s | ×1.66 |
| GigaAM-v4 Q8_0, 5 min Russian, streaming at 320 ms, 16 threads | 6.24 s | 7.59 s | ×1.22 |
| Whisper large-v3-turbo q8_0, 5 min Russian, 16 threads | 17.36 s | 34.67 s | ×2.00 |
| Same, this build, server, whole request¹ | 17.05 s | 34.87 s | ×2.05 |

¹ Since the 6f2aa49 rebase, measured on the server the way a client calls it (`/v1/audio/transcriptions/details`, HTTP request
with upload), the machine quiet but not idle; median of 3 (2 for the switched-off rows). With only `GGML_FA_AMX=0` (Q8_0 weights still on AMX-INT8)
19.35 s.

**Sound.** The CosyVoice3 autoregressive decoder runs from the AMX buffer too, and its last bits differ, so with the same
seed it samples another take. `AUDIOCPP_AMX_STORES=cosyvoice3.flow.dit.weights` with `GGML_FA_SPLIT_VALID=0` gives the takes
of the bases before, byte for byte. Against `AUDIOCPP_AMX=0` those takes are
another rendering of the same phrase (same length; the flow runs its Q8_0 products from the AMX buffer, where an
AVX512-VNNI kernel takes them by default (`GGML_AMX_Q8_ROWS=0` returns the tiles, slower here), its attention and the vocoder's
convolutions on AMX-BF16, so the waveforms do not line up sample by sample). The HiFT path alone changes the phase of the vocoder's sine source
(correlation 0.5–0.7 against the F32 path, log-mel L1 0.14–0.19) for a small gain over the direct F32 kernel (the time outside
the flow and the language model, vocoder included, 0.64 → 0.56 s per request on 4 threads); `AUDIOCPP_HIFT_AMX=0` keeps the F32 vocoder with the rest of AMX on. GigaEdge TTS is F32 by
default and takes no AMX path unless asked (`gigaedge_tts.conv1d_amx`, below): its default output is byte-identical with AMX on
and off.

On a CPU without AMX (Ryzen 9 5950X, AVX2, 14 threads) none of these switches on. When they became the default there, the texts
and times stayed those of the build before: GigaAM-v4 offline (10 min, Q8_0 and F16) and streaming (5 min, 320 ms), Whisper large-v3-turbo (5 min) and GigaEdge
TTS give byte-identical output; GigaAM Q8_0 10.09 → 10.06 s, F16 8.23 → 8.29 s (12 interleaved pairs), Whisper 51.79 → 51.75 s.

## Fish DAC codec

**The codec of Fish Audio Drama 3 on CPU, ×10.** On a CPU session the F16 waveform decoder of the Fish DAC codec took
30 % of Drama 3's time (21 ms per 46.4 ms audio frame on a Xeon Gold 5412U, 24 threads), and it was not F16 arithmetic
that cost: `ggml_repeat` of the convolution biases took 26 % of it, the naive `ggml_conv_transpose_1d` 28 %, im2col
18 %. The bias is added by broadcasting now (bit-identical, upstream since [#1934](https://github.com/0xShug0/audio.cpp/pull/1934)), and the fork runs the decoder
convolutions on `conv1d_direct`:

- each stride-1 Conv1d with OC % 16 == 0 and IC ≥ 32 (25 of them) on AMX-BF16 tiles, weights packed to BF16 at load time;
- each ConvTranspose1d (2 upsamplers, 4 decoder blocks; K = 2s) in polyphase form: a stride-1 Conv1d with K/s taps and
  s·OC outputs over the input padded by K/s − 1 frames (or the stream history), the s phases interleaved afterwards;
- the Snake in front of each of these convolutions inside the input gather, the residual add in the store;
- the last conv (96 → 1) on AVX512-FP16 tiles.

Xeon Gold 5412U, 24 threads, offline, Q4_K_S package, seed 123; a short Russian set (two phrases with the default voice,
one cloned; 866 frames), real-time factor without the warm-up requests:

| | F16 graph (before) | bias by broadcast (`AUDIOCPP_FISH_CODEC_AMX=0`; upstream now) | AMX (default) | `AUDIOCPP_FISH_CODEC_FP16=1` |
|---|---|---|---|---|
| codec, ms per audio frame | 20.4–21.9 | 14.5–15.5 | 1.8–2.1 | 3.6–3.7 |
| real-time factor, short set | 1.47–1.50 | 1.33–1.37 | 1.07–1.15 | 1.09–1.11 |
| real-time factor, 444-character text in 4 chunks, plain and cloned | 1.64 | | 1.22 | |

The rest of a frame is the A3B backbone step (24 ms) and the codebook tower (13.5 ms).

These numbers and those under "Sound" were measured with the model on base e6f39a4 and not repeated on this one.
`fish_dac_amx_test`, which decodes with the codec's real shapes and generated weights, gives the same samples as on the
older base, bit for bit: with AMX, with AVX512-FP16 and with `AUDIOCPP_FISH_CODEC_AMX=0`, offline, streaming and in
windows. The exception is a single frame decoded offline: there it stopped on an assertion (fixed upstream), so there is
nothing to compare it with. With the same generated weights, 100 frames decoded offline take 37.8 ms per frame on the F16 graph, 4.0 with AMX
and 8.8 with AVX512-FP16 on 6 threads; 21.4, 2.1 and 4.6 on 12. Fish Audio S2 uses the same codec and has not been
measured. Echo-TTS decodes latents instead of codes, and that graph stays F16.

**Sound.** The codes do not change (the codec runs after generation), so the audio can be compared sample by sample with
the F16 graph: SNR 42–47 dB with AMX on the short set, 43.7–45.5 dB on the long text, 43.7–44.6 dB with two more cloned
voices, 43.4–44.6 dB through the server's streaming route; 48–53 dB with `AUDIOCPP_FISH_CODEC_FP16=1`. GigaAM-v4
transcripts of all of them have the same words as those of the F16 graph (only punctuation moves). The server returns the
same samples as the CLI, and its streaming route with AMX has an SNR of 46 dB against the offline output with AMX (the F16 graph's
own stream-vs-offline difference is 54–56 dB). With `AUDIOCPP_FISH_CODEC_AMX=0` or `AUDIOCPP_AMX=0` the WAVs are byte for
byte those of the build before the change. Not run on a CPU without AMX: the model needs about 25 GB of RAM, more than our
AVX2 machine has; there the codec takes the same stock path as with `AUDIOCPP_AMX=0`.

## Q8_0 products in the AMX buffer

Q8_0 has a float scale for every 32 inputs, which leaves the tiles little to do: the integers of each block are stored,
converted and added to the output one block at a time. And a model that generates token by token has one input row per
product and waits for the weights to come from memory. So the fork computes the Q8_0 products of the AMX buffer another way:

- up to 12 input rows stay in AVX-512 registers over the whole K, and each column of the weight is read once for all of
  them; the threads split the output by 16 columns instead of 64 (one row) or 32;
- the packed weight has no compensation column any more (64 of every 608 bytes): the `128 · a` term of the VNNI product
  is taken from the input instead of the weight;
- while the weight comes from memory, up to 4 × 16 columns are read at a time with a prefetch two blocks ahead: one core
  then gets the full memory rate, a single stream does not.

The arithmetic is the same: the integers and one fused multiply-add per block in the order of K, so the results are those
of the tiles bit for bit (`amx_mul_mat_test` compares them with a scalar reference). One product on a Xeon Gold 5412U,
weights read from memory, µs before → after:

| K × N, input rows | 1 thread | 6 threads | 16 threads |
|---|---|---|---|
| 1024 × 1024, 1 | 65 → 58 | 14.4 → 11.8 | 8.2 → 7.5 |
| 2048 × 6144, 1 | 781 → 685 | 138 → 120 | 71 → 61 |
| 1024 × 3072, 2 | 283 → 178 | 52 → 34 | 28 → 17.7 |
| 1024 × 3072, 4 | 291 → 192 | 54 → 36 | 28 → 18.9 |
| 2048 × 6144, 8 | 1399 → 1115 | 285 → 196 | 117 → 92 |
| 2048 × 6144, 32 | 3548 → 2644 | 645 → 459 | 261 → 199 |
| 2048 × 6144, 85 | 9834 → 6131 | 1827 → 1102 | 1140 → 449 |
| 1024 × 4096, 1500 | 50537 → 34920 | 9247 → 6134 | 3626 → 2736 |

`GGML_AMX_Q8_ROWS=0` returns to the tiles (the packed layout stays the new one).

## Qwen3-TTS talker and code predictor

One second of speech takes 12.5 steps of the 1.7B talker and 200 passes of the code predictor, one row each. Besides the
products above, the cached steps now read the K/V cache in place instead of copying the whole cache of every layer first
(any CPU; `AUDIOCPP_QWEN3_KV_VIEW=0` returns the copy). The audio is the same byte for byte. Qwen3-TTS 1.7B Base Q8_0, 198 s
of Russian speech in 15 requests, voice clone, Xeon Gold 5412U, real-time factor of the whole run,
threads pinned (`taskset`, `OMP_PROC_BIND=true`). 4 × 6 is the median of three runs, the other rows are single runs:

| servers × threads | before | after |
|---|---|---|
| 4 × 6 | 0.233 | 0.195 |
| 3 × 8 | 0.251 | 0.205 |
| 2 × 12 | 0.262 | 0.213 |
| 1 × 16 | 0.327 | 0.266 |
| 1 × 24 | 0.354 | 0.281 |

Four servers read about 200 of the 220 GB/s this machine has, so there the memory sets the speed. When each server is
pinned to its own cores (`taskset`), `OMP_PROC_BIND=true` keeps its threads from meeting on one core now and then.

## Qwen3-TTS in batches

Most of the time of a Qwen3-TTS step on a CPU goes into reading 1.7 GB of weights from memory, for one 80 ms frame of
one sequence. With `qwen3_tts.offline_batch_size=N` up to N sequences go through the talker and the code predictor together and
the weights are read once for all of them. The sequences are the requests of one
[`/v1/tasks/batch`](app/server/api.md#post-v1tasksbatch) call, or the text chunks of one long offline request.

Xeon Gold 5412U, Qwen3-TTS 1.7B Base Q8_0, voice clone with a 6 s reference, an audiobook chapter of 15 texts (198 s of
audio) through the server, median of three interleaved runs, threads pinned as above:

| servers × threads, lanes | real-time factor | time for the chapter | first text ready | peak memory, all servers |
|---|---|---|---|---|
| 4 × 6, one by one | 0.194 | 38.5 s | 12.0 s | 14.8 GB |
| 1 × 16, 4 lanes | 0.114 | 22.6 s | 4.8 s | 4.0 GB |
| 1 × 16, 6 lanes | 0.096 | 18.9 s | 3.3 s | 4.2 GB |
| 2 × 12, 4 lanes | 0.092 | 18.2 s | 2.7 s | 7.7 GB |
| 2 × 12, 6 lanes | 0.076 | 15.1 s | 3.3 s | 8.0 GB |

The same chapter as one request, 1 × 16, cut at 200 characters: 0.267 with the chunks in turn, 0.095 with
6 lanes.

The audio is the same byte for byte in all rows of the table: each text gives the samples it gives alone. That holds
without AMX too, on this Xeon and on a Ryzen. Utterances above about 20 seconds can differ in rounding, see
[the model page](docs/models/qwen3_tts.md#native-batching).

With one lane, and with settings that rule batching out (another backend, F16 or aligned K/V, BF16 activations),
`/v1/tasks/batch` answers 400, as upstream does.

**Defaults.** In this fork batching is on where it works, on the CPU backend with its standard settings: six lanes, and
a single offline text of the Base and CustomVoice models above 200 characters is cut at sentence ends so that there is
something to batch. The price is the intonation, which starts anew at every joint. The texts of a `/v1/tasks/batch` call
stay as the client cut them. To get a whole phrase in one sequence send `text_chunk_size=8192` with the request, or set
the session option `qwen3_tts.text_chunk_size=8192`. Streaming is not cut and not batched. The code before the commit
with these defaults keeps upstream's: one lane, texts whole up to 8192 characters.

### Qwen3-TTS on a CPU without AMX

What is on by itself on an AVX2-only CPU, and how to turn it off. The option names go after `--session-option`; AVX-512
without AMX is treated the same way.

| What | Default without AMX | Off |
|---|---|---|
| direct convolutions of the speech decoder | on, the AVX2 kernel | `qwen3_tts.conv1d_direct=off` |
| cached voice reference | on | `qwen3_tts.reference_decoder_cache=false` |
| batching, six lanes; one long text cut at about 200 characters | on | `qwen3_tts.offline_batch_size=1`, `qwen3_tts.text_chunk_size=8192` |
| K/V cache in place | on | `AUDIOCPP_QWEN3_KV_VIEW=0` |

Measured with this build on a Ryzen 9 5950X (AVX2, no AVX-512 or AMX), 1.7B Base Q8_0, voice clone. The machine is a
14-core virtual machine on a shared host; one run per row.

| Work | Settings | 6 threads | 12 threads |
|---|---|---|---|
| six short lines one by one, real-time factor | convolutions and reference cache off | 2.87 | 3.14 |
| | defaults | 1.91 | 2.36 |
| audiobook chapter, 15 texts, 198 s of audio, real-time factor | one lane | 1.79 | 2.32 |
| | defaults, six lanes | **0.62** | **0.66** |

The absolute numbers follow the load of the host: the build before this rebase took 0.59 for the chapter at 12 threads in
a quieter hour (without the direct convolutions), and 0.88 next to this build's 0.68. So compare rows, not machines. More threads than
six do not help here, memory bandwidth is the limit. Peak memory 4.2 GB with six lanes, 3.8 GB with one. The chapter is
the same byte for byte with one lane and with six. Not measured: CPUs with fewer cores, other memory.

## Qwen3-TTS speech decoder

After the talker went to the AMX buffer, the speech decoder of Qwen3-TTS was over a third of a voice clone's time on the
CPU: im2col, the naive `ggml_conv_transpose_1d` and a scalar `sinf` in SnakeBeta. Its convolutions now run on
`conv1d_direct`, offline and in the stateful graphs (cached reference, `stream_decoder=stateful`):

- the input convolution and the 24 convolutions of the residual blocks on AMX-BF16 tiles, weights packed at load time;
- the ConvTranspose1d of the 4 decoder blocks (K = 2s) and of the 2 upsamplers (K = s) in polyphase form, as in the
  [Fish DAC codec](#fish-dac-codec); in a stateful graph their history is K/s − 1 input frames, not an output carry;
- SnakeBeta, `v + sin²(αv)/β`, inside the input gather with a vectorized sine, the residual add in the store;
- in F32 on the AVX-512 kernel: the last convolution (one output channel does not fill a tile) and the two upsamplers;
  `pre_conv` stays on the ggml graph. The upsamplers and `pre_conv` have Q8_0 layers behind them, which quantize their
  activations and so amplify any difference in rounding. On tiles they moved single lines further from the ggml graph
  (28 dB SNR on one line with `pre_conv`, 33 and 34 dB on two of 66 with the upsamplers), for under 1 % of the work. This
  is distance from that graph, not worse sound: the ggml graph is itself only about 32 dB away from its own output when
  it decodes 300 instead of 299 frames of the same codes.

Xeon Gold 5412U, Qwen3-TTS 1.7B Base Q8_0, voice clone with a 5.3 s reference, six short Russian lines (206 frames,
16.5 s), median of three runs through the server, base and new build in turn, measured on an earlier base:

| | 6 threads, before | 6 threads, AMX | 12 threads, before | 12 threads, AMX |
|---|---|---|---|---|
| speech decoder, ms per frame | 28.3 | 3.4 | 18.0 | 1.9 |
| real-time factor | 0.91 | 0.61 | 0.60 | 0.39 |
| peak memory, GB | 3.95 | 3.42 | 3.95 | 3.42 |

"Before" has the talker on AMX already. Loading takes 0.2–0.3 s longer (packing).

With `--backend-impl optimized_v1` the convolutions run on the tiles too: on the same six lines (199 frames there) the
decoder goes from 22 to 3.2 ms per frame on 6 threads and from 13 to 1.9 on 12, the real-time factor from 1.05 to 0.83
and from 0.68 to 0.54 (SNR against the ggml graph 51.3–52.6 dB). The default implementation is still faster for this model,
0.61 and 0.39: its talker runs from the AMX weight buffer, which is off under `optimized_v1`.

**Sound.** The codes do not change (the decoder runs after generation), so the audio can be compared sample by sample
with the ggml graph of the same package (F32 convolutions, Q8_0 linear layers): SNR 50.3–56.1 dB on 66 lines in two
voices, 20 s texts included. Whisper large-v3-turbo hears the same words as before the change in all of them. They were
not compared by ear.

**Without AMX** (AVX2, AVX-512, or the switches `AUDIOCPP_QWEN3_CODEC_AMX=0` / `AUDIOCPP_AMX=0`) all these convolutions
run on the F32 kernel: 57–94 dB SNR against the ggml graph with the Q8_0 package, more than 100 dB with F32 linear
weights. `qwen3_tts.conv1d_direct=off` keeps the ggml graph byte for byte.

## Fish Audio Drama 3

**Not carried since the 25e6834 rebase.** Upstream reworked Drama 3 after the previous base (per-request tower LoRA adapters [#1690](https://github.com/0xShug0/audio.cpp/pull/1690) and a shared LoRA runtime [#1741](https://github.com/0xShug0/audio.cpp/pull/1741), duration-aware output fitting [#1730](https://github.com/0xShug0/audio.cpp/pull/1730), FP8 E4M3 experts [#1715](https://github.com/0xShug0/audio.cpp/pull/1715), a host cache for staged experts [#1708](https://github.com/0xShug0/audio.cpp/pull/1708)). The fork's history prefill reuse (`fish_drama3.reuse_history_prefill`) and its converter options (`--dense-type`, `--tower-type`, `--low-disk`) touch the same code and need a re-port and a new check on the model, so this rebase drops them; the codec on AMX ([above](#fish-dac-codec)) stays. The description and the numbers (a 10 min four-voice dialogue, real-time factor 2.00 → 1.10 with the codec, the history prefill and the lighter package) are in the README of tag `amx-2026-12-13-e6f39a4` and of the previous `amx` head (2ccd315c).

## Supertonic 3

Supertonic 3 (Supertone, 31 languages, ten preset voices) is in upstream with an F16 package and, since [#1731](https://github.com/0xShug0/audio.cpp/pull/1731), a real Q8_0 package: the 88 ConvNeXt pointwise kernels of the text encoder, the flow and the vocoder in Q8_0, stored `[out, in]` and run as linears (193 MB instead of 313 MB; recipe in [docs/tts.md](docs/tts.md#q8_0-package)), and a graph without per-run copies of masks, gammas and attention projections. Both started in this fork. The fork adds:

- **The AMX weight buffer** for the Q8_0 package: on a CPU with AMX-INT8 its Q8_0 matrices go there (`[amx] supertonic.weights: 88 Q8_0 tensors`; `AUDIOCPP_AMX_STORES=0` or `AUDIOCPP_AMX=0` turns it off).

The vectorized erf GELU ([#1903](https://github.com/0xShug0/audio.cpp/pull/1903)) and the pointwise convolutions as linears ([#1904](https://github.com/0xShug0/audio.cpp/pull/1904)) came from here and are upstream
on the CPU backend since this base; upstream has no switch back to exact erf.

Speed (measured on an older base): synthesis of 17.8 s of Russian speech (voice F1), without model load, median of 3. "fork" is the fork as it
starts, "exact" kept exact erf (the switch is gone now), `optimized_v1` is `--backend-impl optimized_v1`. Xeon Gold 5412U
(AMX), the machine otherwise idle; Ryzen 9 5950X (AVX2, no AVX-512 or AMX; a virtual machine on a shared host, so its
spread is wider). No GPU.

| CPU, threads | upstream, F16 | fork, F16, exact | fork, F16 | fork, Q8_0, exact | **fork, Q8_0** | fork, Q8_0, `optimized_v1` |
|---|---:|---:|---:|---:|---:|---:|
| Xeon Gold 5412U, 8 | 3.23 s | 2.48 s | 2.19 s | 1.47 s | **1.10 s** | 0.85 s |
| Xeon Gold 5412U, 16 | 2.80 s | 1.64 s | 1.56 s | 1.00 s | **0.80 s** | 0.70 s |
| Ryzen 9 5950X, 7 | 3.37 s | 2.89 s | 2.54 s | 2.31 s | **1.95 s** | 1.85 s |
| Ryzen 9 5950X, 14 | 2.60 s | 2.15 s | 2.13 s | 1.69 s | **1.46 s** | 1.35 s |

On the Xeon with 8 threads the fork's Q8_0 package runs at 16× real time against 5.5× for upstream's F16. The AMX weight
buffer takes the Q8_0 matrices only under the default implementation; under `optimized_v1` its own AMX tier runs them
and is faster for Supertonic, but the fork keeps the default implementation as everywhere else.

Quality: ten preset voices read the same 42-word Russian text (420 words) with the same seed; GigaAM-v4 transcribes the
output; word errors against the given text (lower case, ё folded into е). Correlation is with the F16 exact output of the
same machine, sample by sample (in brackets: spectral correlation).

| Package, GELU | Word errors, Xeon | Word errors, Ryzen | Correlation, Xeon | Durations |
|---|---:|---:|---:|---|
| F16, exact (= upstream F16 byte for byte) | 4 / 420 | 4 / 420 | 1 | reference |
| F16, approximate (fork default) | 2 / 420 | 2 / 420 | 0.987, min 0.946 (0.995) | equal; one or two voices of ten ±1 sample |
| Q8_0, exact | 3 / 420 (AMX) | 0 / 420 | 0.881, min 0.756 (0.965) | equal |
| Q8_0, approximate (fork default) | 0 / 420 (AMX) | 1 / 420 | 0.866, min 0.764 (0.951) | equal; one or two voices ±1 sample |
| F16, exact, another seed (for scale) | 6 / 420 | | 0.015 (0.489) | equal |

The errors of the fork's rows are the same two words that F16 misses (a rare noun, and a word whose stress the text
leaves ambiguous); neither quantization nor the approximate GELU adds new ones. The waveforms drift because the flow
amplifies any rounding, while another seed is a different rendering altogether.

GPUs: the approximate GELU and the AMX buffer are CPU-only, so a GPU session computes what the branch without them
computes. CUDA (RTX 5060 Ti) was checked with that branch: both packages load with no unsupported ops, the F16 output equals
upstream's byte for byte, word errors F16 3 and Q8_0 2 of 420; 17.8 s of speech in 0.34 s (F16) and 0.31 s (Q8_0); a
67-minute audiobook (8,705 words, one process) in 30.0 s and 27.6 s, peak VRAM under 1 GB. Metal (Apple M1, four voices):
both packages run, F16 equals upstream's byte for byte, 17.8 s of speech in 0.87 s (F16; upstream 1.04 s) and 0.81 s
(Q8_0). On both GPUs durations differ from the CPU's by a few milliseconds, as upstream's do. On the M1 CPU the copy
removal does not speed up F16 (within noise); Q8_0 is 28 % faster there.

## GigaEdge TTS

**Faster than the vendor SDK, with the same sound.** 1.6–3× faster than the SDK on 1–4 threads of a Xeon, 1.4–2.5× on
an AVX2-only Ryzen, and in real time on one core with 1 GB. Docs: [docs/models/gigaedge_tts.md](docs/models/gigaedge_tts.md).

- Port of the GigaEdge TTS checkpoint (Russian VITS with BERT prosody features, two fixed voices, MIT): the whole acoustic
  path on ggml (BERT, text encoder, duration predictor, flow and the HiFi-GAN decoder in the SDK's streaming windows) and the
  SDK's text stage (normalization, stress, homographs; MIT, attributed in `THIRD_PARTY_NOTICES.md`) with its three text
  networks on ggml. Upstream since [#1488](https://github.com/0xShug0/audio.cpp/pull/1488); the kernel is chosen with the session option
  `gigaedge_tts.conv1d_direct` (`auto`, `off`, `scalar`, `avx2`, `avx512`).
- Memory (upstream since [#1514](https://github.com/0xShug0/audio.cpp/pull/1514)): the graphs cached per text length are capped (8 per cache, 24 for the duration
  predictor, 16 for the text networks), so a long session no longer grows with every new length: one session over
  1322 requests (Ryzen 9 5950X, 4 threads), peak RSS 3419 MB before, 749 MB after, the same audio byte for byte and the
  same speed.
- Parity with the vendor SDK: durations 2228/2228 per voice, audio correlation ≥ 0.999998 end to end on 24 phrases; the text
  stage gives the same stressed text on 462/462 sentences without its networks and 445/462 with them (the rest are homograph
  decisions near the 0.9 threshold, where the SDK's own int8 ONNX build is not stable).
- The two share-alike (CC BY-SA) dictionaries of the SDK (`yo.dict`, `morph.dict`) are never embedded in GGUF; the runtime reads
  them from the downloaded model folder (`text_data_path`). Without them 4/462 sentences differ (no «ё», weaker numeral agreement).
- Stress can be forced in the input with `+` before the stressed vowel, as in the SDK.
- GPUs: runs on CUDA (RTX 5060 Ti) and Metal (Apple M1) with the default `gigaedge_tts.conv1d_direct=auto`, which keeps
  the ggml graphs there (the direct kernel is CPU-only); forcing a CPU kernel on a GPU session is an error, not a crash.
  The audio differs from the CPU's by float rounding (CUDA: correlation 0.9999; one noise-free phrase of the second voice
  came out one frame longer).

Speed, 71.5 s of audio (12 phrases, the second pass in one process), real-time factor = time to synthesize / audio
length, lower is better. Xeon Gold 5412U (AVX-512; AMX unused: everything is F32), the machine otherwise idle; AMD Ryzen 9
5950X (AVX2 only, no AVX-512, a virtual machine on a shared host, 14 cores, so 12 threads instead of 16). No GPU.

| threads | Xeon: this port | Xeon: vendor SDK (ONNX Runtime) | Xeon: before the direct convolution | Ryzen (AVX2): this port | Ryzen: vendor SDK |
|---|---|---|---|---|---|
| 1 | **0.080** | 0.128 | 0.48 | **0.108** | 0.147 |
| 2 | **0.048** | 0.102 | 0.29 | **0.062** | 0.106 |
| 4 | **0.031** | 0.090 | 0.27 | **0.039** | 0.097 |
| 16 (Ryzen: 12) | **0.020** | 0.34–0.41 | 0.21 | **0.030** | 0.224 |
| 1 core, 1 GB limit | **0.083** | 0.129 | 0.48 | **0.108** | 0.149 |

Peak RSS 0.50 GB (SDK 0.48–0.54 GB). The sound is the SDK's: 2228 of 2228 durations equal per voice, end to end
correlation ≥ 0.999998 on 24 phrases.

**AMX option (opt-in).** `--session-option gigaedge_tts.conv1d_amx=true` (CLI or server; `session_options` in a server
config) or `AUDIOCPP_GIGAEDGE_AMX=1` runs the widest convolutions on AMX-BF16 tiles inside the same direct op: the 16 flow
WaveNet layers (192 → 384 channels, kernel 5) and the decoder convolutions with at least 32 input channels; inputs and weights
rounded to BF16, F32 accumulation. Xeon Gold 5412U, 27 min of speech (a short story, 63 paragraphs), whole process with model
load, two days: **1 thread 108.0 → 71.4 s and 114.1 → 80.6 s (×1.42–1.51), 8 threads 30.7 → 26.5 s and 33.7 → 28.1 s
(×1.16–1.20)**; on 8 threads the stages it does not touch (prior, BERT, text encoder) take most of what is left. **One vCPU of
a cloud VM** (Xeon, Emerald Rapids, 5 GB RAM), 68 min of speech (three short stories) in four processes: 464 → 299 s (×1.55),
**6.8 → 4.4 min per hour of speech**, peak RSS 0.72 GB, the same audio byte for byte as on the 5412U. It is off by default, unlike the fork's other AMX paths, because the audio is not
bit-exact: against F32 every duration is the same, the waveform differs by relative L2 2.3 % (SNR 32.8 dB, log-mel L1 0.020)
on the story and 2.8–3.4 % on 12 test phrases (for scale: the HiFT AMX path above, log-mel 0.14–0.19). Without the option the
audio is byte for byte the previous build's. It needs AMX-BF16 and the `avx512` direct kernel; elsewhere the F32 path runs and
one `[amx]` line says so. `AUDIOCPP_GIGAEDGE_AMX=0` or `AUDIOCPP_AMX=0` keep it off.

**The trap that made it slow.** Before, 97 % of the time was the flow and the HiFi-GAN decoder: narrow (8–64 channel)
dilated 1-D convolutions over thousands of samples. `ggml_conv_1d` is im2col + matrix multiply, and here the cost was not
the arithmetic but the copies (im2col, the pads of the streaming states) and ggml-cpu's fallback for F32 matrix products:
the fast GEMM (tinyBLAS) only takes them when `IC × kernel` is a multiple of 16 (8 with AVX2) and the output length a
multiple of 4; otherwise every output element is its own short `ggml_vec_dot_f32` call. Profile before (1 thread): im2col
25 %, `ggml_vec_dot_f32` 22.5 %, tinyBLAS 15.5 %, pad 10 %. These convolutions now run through a direct kernel (register
tiles, the streaming states and pads read while gathering a tile, activations, bias and residual fused into the store, the
upsampling ConvTranspose1d in polyphase form), and the WaveNet gate of the flow (tanh · sigmoid) is one vectorized op;
the kernel now takes about half of the time at close to the FMA peak. Against the onnxruntime replay of the SDK the
durations stay 2228/2228 per voice and the audio differs by relative L2 ≤ 4e-5. If `ggml_compute_forward_im2col_f32`,
`ggml_compute_forward_pad_f32` and `ggml_vec_dot_f32` top a CPU profile of another model, it is the same trap; the
`hifigan`, `bigvgan` and `vocos` vocoders of the framework still take that path. Details:
[docs/models/gigaedge_tts.md](docs/models/gigaedge_tts.md#why-narrow-1-d-convolutions-were-slow-the-im2col-trap).

## GigaAM-v4

[ai-sage/GigaAM-v4](https://huggingface.co/ai-sage/GigaAM-v4) (Russian + English, MIT) runs in upstream since
[#1434](https://github.com/0xShug0/audio.cpp/pull/1434) and [#1440](https://github.com/0xShug0/audio.cpp/pull/1440) (full
context, the `rnnt` revision, one head per session), with streaming since
[#1473](https://github.com/0xShug0/audio.cpp/pull/1473). The fork adds the rest of what the checkpoint's own
`modeling_gigaam.py` can do, each part checked against it; the same code serves Multilingual-v2
([#1475](https://github.com/0xShug0/audio.cpp/pull/1475)), whose Zapformer encoder has the same layers plus language
conditioning. Ready GGUFs:
[amx-community/GigaAM-v4-GGUF](https://huggingface.co/amx-community/GigaAM-v4-GGUF) (`rnnt` and `ctc`, F16 and Q8_0, and
GigaAM's VAD).

| What | How | Notes |
|---|---|---|
| Streaming (upstream since #1473) | `--mode streaming`, `gigaam_asr.future_context_ms=160\|320\|640` (default 640) | the checkpoint's own chunked mode (`GigaAMStreaming`); see below |
| Word timestamps (streaming: upstream since #1473) | `return_timestamps=true`; `timestamp_unit=token` for tokens (fork) | offline and streaming; from the decoder's emission frames |
| Word confidence | in the words of the result | geometric mean of the token probabilities; below 0.5 more than half of the words are wrong |
| End of phrase (upstream since #1473) | `endpoint_silence_ms` with `gigaam_asr.vad_model_path` (bundled Silero) | streaming: decodes the rest at once, reports voice activity and `speech_segments` |
| Both heads | `gigaam_asr.head=both` | e2e transcript plus raw text and words from one encoder pass |
| `ctc` revision | the CTC GGUFs | offline and streaming |
| Hotwords | `hotwords="Kubernetes, PostgreSQL"`, `hotwords_score` (default 2); the server's `prompt` | RNN-T heads; bonus-only automaton as in parakeet_tdt |
| GigaAM's own VAD (upstream since [#1723](https://github.com/0xShug0/audio.cpp/pull/1723)) | `gigaam-vad-f32.gguf` (family `gigaam_vad`) in `gigaam_asr.vad_model_path`, `audio_chunk_mode=vad` | long audio segmented exactly as `transcribe_longform`; in the fork the chunk limit is 30 s for v4 by default, as in the reference |
| Silero VAD with `transcribe_longform`'s settings | `audio_chunk_mode=vad` with Silero (the default VAD) | v4 and Multilingual-v2: hysteresis 0.5 / 0.35, pauses up to 0.7 s merged, 0.2 s padding |
| Beam search (fork-only, not in the reference) | `beam_size=4` (default 1 = greedy, as the reference) | RNN-T heads, offline and chunked offline; works with hotwords, timestamps and confidence |
| Decoder threads | `GIGAAM_ASR_DECODER_THREADS=<n>` | builds the RNN-T decoder plans on n threads (default: the session's threads, as upstream) |
| Long-form chunks | `audio_chunk_duration_sec` up to 30 s (v4 and Multilingual-v2 default 30, v3 25) | as the checkpoints |
| Chunked offline | `future_context_ms` in an offline session | as `transcribe(future_context_ms=...)` |
| Any input (upstream since #1473) | any sample rate and channel count | streaming resampler, sample for sample the offline one |
| RoPE as the checkpoint | always | cos/sin rounded to F16 as the checkpoint stores them, applied in one CPU node; the encoder with F32 weights moves from relative L2 1.2–1.5e-4 to 1–4e-6 of PyTorch |
| Server | `/v1/audio/transcriptions/details` with `stream=true`, `/v1/audio/transcriptions/live/details` (upstream since #1477) | words with confidence (`options={"return_timestamps":"true"}`), voice activity and segments as SSE events; `chunking_strategy={"type":"server_vad","silence_duration_ms":N}` sets the end of phrase |

Verified on CPU (Xeon Gold 5412U with AVX-512 and AMX, Ryzen 9 5950X with AVX2) and on two GPUs, where the AMX paths do
not apply:

- **CUDA** (RTX 5060 Ti, CUDA 13.3, Linux; upstream code with #1497): against the CPU backend of the same build, F16
  streaming at 160 and 640 ms with word timestamps gives the same words on 13 of 13 clips; F16 offline differs in 1–3
  words of about 1,090, Q8_0 offline in 4–5 (the quantized matmul rounds differently on the GPU).
- **Metal** (Apple M1, Q8_0, this fork): streaming at 160 / 320 / 640 ms and offline give the same words as the x86 CPU
  (punctuation and case may differ in a few places); real-time factor 0.135 / 0.10 / 0.08 streaming and 0.05 offline.

### Streaming

GigaAM-v4 is trained for both full context and chunked streaming. The audio is cut into encoder chunks of 160, 320 or
640 ms, attention sees its own chunk plus 1.28 s of history, the convolutions see nothing past the chunk, and each chunk
is recognized as soon as its audio has arrived. Every cache (frontend convolutions, per-layer keys, values and
convolution history) lives in the graph, so a stream costs one small graph per chunk.

```bash
audiocpp_cli --task asr --family gigaam_asr --mode streaming \
  --model gigaam-v4-rnnt-q8_0.gguf --session-option gigaam_asr.future_context_ms=160 \
  --request-option return_timestamps=true --backend cpu --threads 4 --audio speech.wav   # --audio - reads PCM from stdin
```

A word is published once the next one has started, as `GigaAMStreaming(word_timestamps=True)` does. With
`endpoint_silence_ms` the rest of the chunk is decoded at once after a pause and the next speech starts a fresh stream.

**Parity** (PyTorch fp32, F16 GGUF): RNN-T streaming text byte-identical on 48 of 48 runs (8 recordings, 2 s to 5 min,
Russian and English, 160/320/640 ms, both heads) and the same for packets of 7 ms to 60 s; word timestamps equal to the
sample on 24 of 24; endpoint segments equal `GigaAMStreaming` on each stretch; stream word timestamps do not drift from
offline ones over 42 s (at most 141 samples). CTC: streaming 12 of 12, its words 8 of 8, chunked offline 8 of 8, full
context 5 of 6 (the 6th differs in a syllable cut off at the end of the file; equal with F32 weights). On an AVX2-only CPU
47 of the 48 RNN-T texts are byte-identical; the 48th (5 min, 640 ms, e2e) drops one «и». Q8_0 changes 0.3–1.6 % of the
words of the 5 min recording. Streaming against full context on that recording: 4–6 % of the words differ, mostly
endings and short words.

**Numbers** (Xeon Gold 5412U, 45 s of speech, median time per encoder chunk, decoding included; in brackets the
real-time factor with Q8_0 + AMX):

| chunk | threads | F16 | Q8_0 | Q8_0 + AMX |
|---|---|---|---|---|
| 160 ms | 1 | 45 ms | 33 ms | 25 ms (0.16) |
| 160 ms | 4 | 15 ms | 10 ms | 8 ms (0.05) |
| 320 ms | 1 | 60 ms | 47 ms | 30 ms (0.10) |
| 320 ms | 4 | 18 ms | 15 ms | 10 ms (0.03) |
| 640 ms | 1 | 91 ms | 85 ms | 39 ms (0.06) |
| 640 ms | 4 | 28 ms | 24 ms | 13 ms (0.02) |

- One vCPU limited to 1 GB (cgroup quota, one core): Q8_0 + AMX keeps up with 160 ms chunks with 5× headroom (p99 30 ms per
  160 ms), peak RSS 0.31 GB (F16: 0.49 GB, p99 57 ms). Full-context decoding of the same 45 s on one thread takes 2.6 s
  (RTF 0.06), so 640 ms streaming costs about the same as offline and 160 ms about 2.7×.
- **Latency**, end of a phrase to its complete text, 4 threads, Q8_0 + AMX, 20 ms packets: about 0.11 s with 160 and
  320 ms chunks; with 640 ms 0.26–0.44 s, because the model often emits the last syllable only with the next chunk (the
  same in PyTorch); with `endpoint_silence_ms=300` that drops to 0.15–0.26 s. (An earlier version of this README said
  0.9–1.05 s for 640 ms: the streaming policy asked for packets of a whole chunk, so every chunk waited for the next
  packet. It now asks for 20 ms packets.)
- For scale, T-one (t-tech streaming CTC for Russian, 71M, 300 ms chunks, onnxruntime, greedy decoding) on the same
  machine: 30 ms per chunk on one thread (RTF 0.10), 0.7–0.9 s from the end of a phrase to its text (it publishes a phrase
  at the pause), 0.57 GB RSS.
- **End of phrase, which VAD** (WER, 320 ms chunks, 500 ms endpoints): the streaming Silero VAD 5.85 % on an hour of
  Golos commands and 7.00 % on two hours of English tech podcasts (e2e), GigaAM's VAD 6.03 and 7.23 %; one stream without
  endpoints 7.13 % on Golos. Use Silero for endpoints; since the 25e6834 rebase GigaAM's VAD (upstream's `gigaam_vad`)
  is offline only and is no longer an endpoint option.

### Long audio

GigaAM-v4's own VAD (the `gigaam_vad` family, upstream since [#1723](https://github.com/0xShug0/audio.cpp/pull/1723); `gigaam-vad-f32.gguf` from
[amx-community/GigaAM-v4-GGUF](https://huggingface.co/amx-community/GigaAM-v4-GGUF), or
`tools/gguf/gigaam_vad_convert.py`) makes `audio_chunk_mode=vad` the same as `transcribe_longform`: segment boundaries
equal on 1244 of 1244 segments. The fork's earlier `gigaam-v4-vad.gguf` (family `gigaam_asr`, from
`gigaam_asr_convert.py --vad`) no longer loads; its tensors are those of `gigaam-vad-f32.gguf` byte for byte.

```bash
audiocpp_cli --task asr --family gigaam_asr --model gigaam-v4-rnnt-q8_0.gguf \
  --session-option gigaam_asr.vad_model_path=gigaam-vad-f32.gguf --request-option audio_chunk_mode=vad \
  --backend cpu --threads 8 --audio long.wav --text-out out.txt
```

WER (F16; two hours of English tech podcasts with manual transcripts, an hour of Golos crowd commands glued into 5 min
files):

| | podcasts, e2e | podcasts, raw | Golos, raw |
|---|---|---|---|
| fixed chunks of 25 s at quiet points (upstream default) | 6.18 % | 5.63 % | 6.47 % |
| the same with 30 s | 6.02 % | 5.67 % | 6.42 % |
| Silero VAD with `transcribe_longform`'s settings | 5.97 % | 5.65 % | 5.18 % |
| **GigaAM's VAD** | **5.93 %** | **5.65 %** | **4.82 %** |
| PyTorch `transcribe_longform` (reference) | 5.92 % | 5.65 % | 4.82 % |

**FLEURS test** (short clips, offline, e2e head; 775 Russian and 647 English utterances, the dataset's normalized
transcriptions, Whisper's text normalizers, corpus WER as in transcribe.cpp's FLEURS scoring):

| | Russian | English |
|---|---|---|
| this fork, F16 | 4.34 % | 4.92 % |
| this fork, Q8_0 + AMX | 4.34 % | 4.86 % |
| this fork, Q8_0 without AMX | 4.36 % | 4.92 % |
| PyTorch `modeling_gigaam.py` (as reported in the GigaAM-v4 pull request of transcribe.cpp) | 4.34 % | 4.92 % |
| GigaAM-v3 e2e (same source) | 5.38 % | — |

The AMX weight buffer computes the same Q8_0 products in another order; it changes 21 of 775 Russian and 36 of 647
English texts against the same Q8_0 without AMX, at the same WER.

- **Hotwords**: twelve show and guest names on the podcasts raised the correctly written occurrences of the most frequent
  ones (3 → 6 of 6, 12 → 15 of 17, 40 → 43 of 44) while the WER stayed the same (6.02 → 5.98 %, raw 5.67 → 5.64 %).
- **Confidence**: on a 40 min podcast the median word confidence is 0.96 for correct words and 0.82 for wrong ones; 53 %
  of the words below 0.5 are wrong, against 2.3 % overall.
- **Beam search** (fork-only: the checkpoint's own code decodes greedily, and so does this fork unless asked): with 4 beams
  the WER on the podcasts drops from 5.93 to 5.46 % (e2e) and from 5.65 to 5.53 % (raw), mostly short words the greedy
  search drops; on Golos it is 4.98 against 4.82 %. Together with the hotwords 99 of the 106 occurrences of the twelve
  names are written correctly (greedy 75, hotwords alone 90, beam alone 79), WER 5.53 %. The words are the same as from
  a PyTorch beam search of the same kind. `beam_size` is declared in this repository's `model_specs/gigaam_asr.json`, not
  in the specs embedded in the published GGUFs (they stay loadable by upstream): use a deployment build
  (`-DAUDIOCPP_DEPLOYMENT_BUILD=ON`, built-in specs), run from a directory with `model_specs/`, or pass
  `--model-spec-override`.

**Long audio speed** (40 min English podcast, Xeon Gold 5412U, 24 threads, wall time with model load, best of 2):

| | Q8_0 + AMX | F16, no AMX |
|---|---|---|
| fixed 30 s chunks at quiet points | 14.4 s | — |
| GigaAM's VAD | 16.2 s | 24.1 s |
| GigaAM's VAD + 4 beams | 24.3 s | 31.5 s |
| GigaAM's VAD + hotwords / + hotwords and 4 beams | 16.8 / 29.0 s | — |
| Silero VAD | 24.3 s | — |

The F16 texts are byte-identical on this machine and on a Ryzen 9 5950X (AVX2), greedy and beam.

### Multilingual-v2 with the AMX paths

[Multilingual-v2](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2) (upstream since #1475) takes the same AMX weight
buffer (store `gigaam_asr.weights`, on by default): its 234 Q8_0 matrices (861 MiB) go there. FLEURS Russian, 300 random
test utterances, Q8_0, 8 threads (a rough run on a shared machine, not a quiet benchmark):

| | WER without AMX | WER with AMX | time without / with AMX |
|---|---|---|---|
| offline | 3.96 % | 3.98 % | 221 s / 116 s (×1.9) |
| streaming, 320 ms | 5.15 % | 5.16 % | 453 s / 279 s (×1.6) |

AMX changes 11 and 9 of the 300 texts. The checkpoint's F16 RoPE tables (fork-only) change 8 and 9 of the 300 texts
against upstream at the same WER (upstream: 3.96 and 5.18 %).

**Known gaps.** The fork's additions are not tested on GPUs beyond the runs listed above; beam search only offline and over RNN-T heads; GigaAM's VAD is offline only (endpoints use a streaming VAD such as Silero); the multilingual and emotion checkpoints are not covered.

## Whisper on long recordings

**Upstream now.** Long recordings run on upstream's seek ([#1537](https://github.com/0xShug0/audio.cpp/pull/1537), `audio_chunk_mode=auto`,
the default): each window starts where the last word kept from the previous window ends, so a window that stops early no
longer throws away the rest of its audio. The fixed 26 s hop of the old code silently dropped 7.0 % of the words of a
50 min Russian talk show and 2.4 % of a 98 min Russian podcast. The fork used to add two things on top of seek: decoding
again a stretch of speech the decoder jumped over (retries) and a punctuation guard (a window after 40 words without
punctuation was decoded without the previous-text prompt). Upstream took seek without them, and this rebase follows
upstream: neither is carried any more.

**What that changes.** Lost words: words in runs of at least 8 consecutive words that a reference has and the transcript does
not (case, punctuation and ё/е ignored); references: GigaAM-v4 for the 50 min file and the 8 min video, the show's own
transcript for The Bike Shed episode 428. "No punctuation": the longest run of words without any punctuation mark. Server
path, explicit language, 16 threads, Xeon Gold 5412U, AMX on:

| Recording | previous fork (seek + retries + guard), turbo | this build, turbo | this build, TheWhisper large-v3-turbo |
|---|---|---|---|
| 50 min Russian talk show with news inserts: lost (places) | 0 | 180 (5) | **0** |
| same: no punctuation, words | 85 | 22 | 24 |
| The Bike Shed 428 (36 min English podcast): lost (places) | 35 (1) | 56 (2) | **0** |
| same: no punctuation, words | 136 | 560 | 90 |
| 8 min English video: lost | 0 | 0 | 0 |

- With turbo, seek alone loses speech again where a window ends right after a news insert or a voice-over on music, the
  places the retries were made for. It is not the AMX arithmetic: with `AUDIOCPP_AMX=0` turbo loses the same 180 words in the
  same 5 places and 56 on the podcast. On upstream's own CrisperWhisper 2.0 model seek alone lost nothing on these files.
- Without the guard, turbo falls into a lower-case style without punctuation for long stretches of the podcast (560 words in a
  row).
- **TheWhisper large-v3-turbo** (TheStage AI's fine-tune of turbo, CC BY 4.0, package `thewhisper_large_v3_turbo_q8_0`) needs
  neither: no lost runs and no loops on all three files, punctuation kept, and none of turbo's stock lines (the Russian
  subtitle-credit and "to be continued" lines that turbo writes on music and at the end) on 11 recordings; its own habit is to
  repeat a short word two or three times at the very end. It writes a bit more verbatim text (fillers, repeated words). This
  is the model we recommend for long recordings on the CPU.
- The retries are kept on a branch for a possible opt-in later; on these files they bring turbo back to 8 lost words (one
  place) on the 50 min file and 0 on the podcast, but they cost time and decode closing music into extra lines.

**Known gaps.** Whisper still writes junk on music and at the very end of a recording, and word timestamps of such a tail can
reach past the end of the audio (into the padded last window). Repetition loops longer than 24 tokens are not caught by the
decoder; none occurred on these files.

## Numbers (Xeon Gold 5412U, 24 threads, recognition time without model load)

| GigaAM | 50 min Russian talk | 97 min Russian podcast |
|---|---|---|
| v3, Q8_0 + AMX | 20.5 s (147× real time) | 39.9 s (146×) |
| **v4, Q8_0 + AMX** | **19.1 s (158×)** | **36.9 s (159×)** |
| v4, F16, no AMX | 29.0 s (103×) | 56.9 s (102×) |

- Since the cc24933 rebase. Against the previous `amx` (eff565f0) the outputs are the same byte for byte on the Xeon:
  GigaAM-v4 (Q8_0 and F16, offline and streaming, CTC, token timestamps, chunked offline, beam search, hotwords,
  Multilingual-v2, `optimized_v1`, AMX on and off), GigaAM v3 (RNN-T and CTC, now on upstream's shared Conformer runtime),
  `gigaam_vad`, Whisper large-v3-turbo (AMX on and off), GigaEdge TTS, CosyVoice3 (AMX on and off) and Supertonic 3
  Q8_0; on the Ryzen GigaAM-v4 Q8_0 and F16 offline and Supertonic 3 Q8_0. Supertonic 3 F16 changed with upstream's GELU
  and pointwise convolutions: with AMX off it equals plain upstream byte for byte. Xeon Gold 5412U otherwise idle, model load
  not counted, median of 3, previous → this build: GigaAM-v4, 10 min of Russian speech, 16 threads, Q8_0 4.32 → 3.82 s, F16
  7.32 → 7.32 s; Supertonic 3, 17.8 s of audio, 8 threads, Q8_0 1.06 → 0.97 s, F16 2.69 → 1.68 s; CosyVoice3 clone, 8 s
  of audio, 16 threads, 7.20 → 6.70 s. Qwen3-TTS, the chapter above: real-time factor 0.077 (2 × 12 threads, six lanes) and
  0.194 (4 × 6, one lane). Not tested on this base: GPU backends, Fish with its real weights, ARM, Windows.
- Since the 25e6834 rebase (upstream now has the `optimized_v1` AMX tier, the Supertonic Q8_0 package, `gigaam_vad` and packed offline GigaAM batches): not re-measured. Against the previous `amx` (2ccd315c) the outputs are the same byte for byte on the Xeon: GigaAM-v4 (Q8_0 and F16, offline and streaming, CTC, both heads, token timestamps, chunked offline, beam search, hotwords, Multilingual-v2, AMX on and off, `optimized_v1`), long audio with `audio_chunk_mode=vad` (Silero, and GigaAM's VAD as the new `gigaam_vad` file against the old one: same segments and texts), Whisper large-v3-turbo (AMX on and off, `optimized_v1`), GigaEdge TTS and Supertonic 3 (F16 and Q8_0; AMX on and off, exact GELU, `optimized_v1`).
- Since the e6f39a4 rebase (upstream now has `optimized_v1`): with the default implementation the outputs are those of the previous `amx` byte for byte: on the Xeon GigaAM-v4 (Q8_0 and F16, offline and streaming, CTC, both heads, Multilingual-v2, AMX on and off), Whisper large-v3-turbo (AMX on and off) and GigaEdge TTS; on the Ryzen GigaAM-v4 Q8_0 and F16 offline, Whisper large-v3-turbo and GigaEdge TTS. Speed of the default implementation is that of the previous build (GigaAM-v4 Q8_0, 50 min, 16 threads: 29.8 s both).
- Since the 6f2aa49 rebase (upstream now has the Whisper encoder, plain checkpoints and seek): GigaAM-v4 (Q8_0 and F16, offline
  and streaming, CTC, both heads, Multilingual-v2, AMX on and off), GigaEdge TTS and CosyVoice3 (AMX on and off) give the same
  output byte for byte as the previous `amx` on the Xeon and on the Ryzen. Whisper large-v3-turbo and TheWhisper large-v3-turbo give
  the same texts as before on short clips; on the Xeon with `AUDIOCPP_AMX=0` they equal plain upstream. Server, 5 min Russian,
  16 threads, quiet machine, median of 3: previous fork build 17.47 s, this build turbo 17.05 s, TheWhisper 17.58 s; 50 min
  Russian talk show with news inserts: previous build (turbo, retries) 225.3 s, this build with TheWhisper 171.7 s (107 windows
  instead of 166).
- Since the 17765ca rebase: not re-measured. Against the previous `amx` (dd52d2f1) the outputs are the same byte for byte:
  GigaAM-v4 (Q8_0 and F16, offline and streaming, CTC, both heads, Multilingual-v2, AMX on and off), Whisper large-v3-turbo
  and TheWhisper large-v3-turbo on the CPU (AMX on and off), GigaEdge TTS, CosyVoice3 (AMX on and off) and the C API, on the
  Xeon and on the Ryzen; on CUDA the Whisper texts equal the previous build's with `encoder_gelu=exact`.
- Since the 45773b1 rebase (same texts and audio as the previous `amx`, 602172b9): Xeon Gold 5412U otherwise idle, whole
  process with model load, median of 3, previous → this build: GigaAM-v4 Q8_0, 40 min English podcast, 24 threads 14.10 →
  14.09 s, F16 22.26 → 22.02 s; 5 min of Russian streaming at 320 ms on 16 threads 6.34 → 6.27 s; Whisper large-v3-turbo
  q8_0, 5 min, 16 threads 17.26 → 17.33 s.
- Since the 9c105c0 rebase (same texts): the RoPE tables run as one CPU node instead of seven ggml nodes. 40 min English podcast, 24 threads, whole process with model load, median of 3: Q8_0 + AMX 19.1 → 13.7 s (encoder
  16.0 → 10.9 s), F16 26.1 → 21.2 s; a 45 s stream at 320 ms on 16 threads 1.45 → 1.14 s. The numbers in the table above
  are from earlier builds.
- The RNN-T decoder keeps the session's thread count again, as upstream (the fork had built its plans on `min(4, threads)`;
  `GIGAAM_ASR_DECODER_THREADS=<n>` still does that by hand). Same texts; 40 min podcast offline within 1 % on 4, 16 and
  24 threads (16.55 → 16.14 s, 13.86 → 13.98 s on 16 and 24), 5 min of streaming 15–18 % faster on 16 and 24 threads
  (160 ms: 12.71 → 10.48 s and 13.05 → 10.88 s; 320 ms: 7.45 → 6.24 s and 7.48 → 6.31 s).
- GigaAM-v4 parity: with F16 weights the text matches the PyTorch reference (`modeling_gigaam.py`, `ai-sage/GigaAM-v4@rnnt`)
  byte for byte on 134 of 134 chunks of the 50-minute recording and on 260 of 262 chunks of the 97-minute one (the other two
  differ in punctuation only); Q8_0 changes 0.3–0.5 % of the words.
- CosyVoice3 (one Russian sentence, 16 threads): 10.5–15.2 s with the AMX paths on, 28.2–31.8 s with them off; the output is
  deterministic and byte-identical to the same patches on an older upstream.

## Build

```bash
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release -DENGINE_ENABLE_NATIVE_CPU=ON
cmake --build build --target audiocpp_cli audiocpp_server
./build/bin/audiocpp_server --config server.json   # AMX paths switch on by themselves; AUDIOCPP_AMX=0 turns them off
```

`ENGINE_ENABLE_NATIVE_CPU=ON` builds for the CPU it runs on. For one binary for any x86-64 CPU use
`-DENGINE_ENABLE_CPU_ALL_VARIANTS=ON` (ggml picks its CPU kernels at start-up; the AMX checks run as above). Checked with GigaAM-v4 and Whisper on 5 min of
Russian speech. On the Ryzen this build loads ggml's `haswell` kernels, nothing switches on, and the texts match the native
build. On the Xeon it loads `sapphirerapids`, and the AMX weight buffer and the AMX flash attention switch on: the Whisper
encoder takes 13.1 s, as in the native build, against 35.0 s with `AUDIOCPP_AMX=0`. The texts differ from the native build's
in 0–4 words of 733–747, because the kernels are compiled with other flags.

## How this was made

Built with [Claude Code](https://claude.com/claude-code) (Claude Opus). I don't review the C++ line by line; I trust
measurements: outputs are checked against reference implementations and every change goes through parity and speed runs
on real audio. I use this daily for my own voice assistant. Issues and pull requests are welcome; changes that are useful
beyond AMX are offered upstream.

Upstream license: Apache-2.0 (see `LICENSE`). Many of the changes are marked with `fork patch:` comments.

---

# audio.cpp
<a href="https://trendshift.io/repositories/64983?utm_source=repository-badge&amp;utm_medium=badge&amp;utm_campaign=badge-repository-64983" target="_blank" rel="noopener noreferrer"><img src="https://trendshift.io/api/badge/repositories/64983" alt="0xShug0%2Faudio.cpp | Trendshift" width="250" height="55"/></a>
[![0xShug0/audio.cpp | Trendshift](https://trendshift.io/api/badge/trendshift/repositories/64983/daily?language=C%2B%2B)](https://trendshift.io/repositories/64983?utm_source=trendshift-badge&utm_medium=badge&utm_campaign=badge-trendshift-64983)

`audio.cpp` is a high-performance C++ audio inference framework built on top of `ggml`, designed to make modern local audio models practical, portable, and fast.

Tired of juggling a dozen Conda environments, hundreds of Python packages, and dependency conflicts just to try a few audio models? audio.cpp gives those paths a shared native runtime instead. Runs on Windows, Linux, and macOS, with support for NVIDIA, AMD, Apple Silicon, and CPU-only machines.

Lost in a sea of audio model names, papers, and codebases? Explore **100+ audio models** in the [Audio Model Architecture Atlas](https://huggingface.co/spaces/audio-cpp/Audio-Model-Architecture-Atlas) to see how they're built, what they share, and where they differ, whether you're learning or building your own.

[![Hugging Face](https://img.shields.io/badge/Hugging_Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/audio-cpp/audio.cpp-gguf) [![ModelScope](https://img.shields.io/badge/ModelScope-624AFF)](https://www.modelscope.cn/models/HereIsMark/audio.cpp-gguf) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/0xShug0/audio.cpp/blob/main/Notebooks/colab_audio_cpp.ipynb) [![Open Architecture Atlas](https://img.shields.io/badge/Open-Architecture_Atlas-007e70?logo=huggingface&logoColor=white)](https://huggingface.co/spaces/audio-cpp/Audio-Model-Architecture-Atlas)

**Supported backends:** [![CPU](https://img.shields.io/badge/CPU-555555)](#linux-build) [![CUDA](https://img.shields.io/badge/CUDA-76B900?logo=nvidia&logoColor=white)](#linux-build) [![HIP/ROCm](https://img.shields.io/badge/HIP%2FROCm-ED1C24?logo=amd&logoColor=white)](#hiprocm-build) [![Vulkan](https://img.shields.io/badge/Vulkan-AC162C?logo=vulkan&logoColor=white)](#linux-build) [![Metal](https://img.shields.io/badge/Metal-000000?logo=apple&logoColor=white)](#metal-build) [![WebGPU](https://img.shields.io/badge/WebGPU-005A9C?logo=webgpu&logoColor=white)](#webgpu-build) [![SYCL](https://img.shields.io/badge/SYCL-0071C5?logo=intel&logoColor=white)](#sycl-build)


> [!TIP]
>
> **v0.9.9 highlights — since v0.9.8**
>
> **Music generation** — Play along with [Magenta RealTime 3](docs/models/magenta_realtime_3.md) or generate songs from lyrics with [ACE Music V1 Flash](docs/models/ace_music.md). [Compose with ACE Music and render with YuE2](docs/models/ace_music.md#render-with-yue2) in one command, with [YuE2 RS-FTW 4.6B](docs/models/yue2.md#rs-ftw-46b) as an alternative renderer. ACE Music supports experimental native batching and a growing streaming window.
>
> **[LoRA adapters](docs/lora.md)** — ACE Music V1 Flash, Fish Drama 3 and Irodori-TTS v5 now support LoRA. Fish Drama 3 can also switch adapters per request.
>
> **Speech and conversation** — New speech models include [LongCat-AudioDiT2](docs/models/longcat_audiodit2.md), [Irodori-TTS v5 Small and Small MF](docs/models/irodori_tts_v5.md), [Chotu-TTS](docs/models/chotu_tts.md), [Haru](docs/community_models/haru.md), [Fish Audio Realtime1-Mini Thinker and ATD](docs/community_models/fish_realtime.md), and [GigaAM VAD](docs/models/gigaam_vad.md).
>
> **Voice cloning** — [WeSpeaker and ReDimNet2+](docs/models/speaker_encoders.md) extract speaker embeddings. The [verified voice cloning pipeline](assets/pipeline/verified_voice_cloning.json) uses WeSpeaker to score and filter generated clips by similarity to a reference voice.
>
> **Separation** — Split songs into 12 stems with [DeFormer](docs/models/deformer.md), isolate speech, music and effects with [DBS-TIGER or DBS-BSRNN](docs/models/dbs.md), or separate two speakers with [DialogueSidon2](docs/models/dialogue_sidon2.md).
>
> **Analysis and restoration** — Track beats and downbeats with [Beat This!](docs/models/beat_this.md) or restore high frequencies in compressed stereo audio with [Overtone](docs/models/overtone.md).
>
> **WebUI** — The new **Audio to subtitles** app lets you transcribe, edit and export SRT or VTT files. ACE Music controls let you edit ABC scores and reuse saved semantic codes.
>
> **CPU acceleration** — Enable `--backend cpu --backend-impl optimized_v1` on supported x86 systems. [Measured reductions in request time](https://github.com/0xShug0/audio.cpp/pull/1588) include **57% for Piper, 35–38% for Irodori-TTS, 31% for PocketTTS and 26% for CrisperWhisper**.
>
> **Memory controls** — ACE Music adds `ace_music.mem_saver_level=2` to release language model buffers before offline rendering. The deprecated Boolean `ace_music.mem_saver` still works. MoE models can use a bounded RAM cache for offloaded experts.

audio.cpp is built for real end-to-end execution rather than one-off model demos. Its optimized, reusable building blocks support speech generation and recognition, separation, alignment, and multi-model workflows. Shared components make new models easier to integrate and let improvements benefit multiple model families while keeping inference efficient, maintainable, and portable.

## Features

⭐ **185 audio model families and 268+ variants.** Run TTS, ASR, music generation, voice cloning, conversion, separation, and more locally through a shared CLI and server API.

⭐ **Built-in WebUI.** Generate and clone voices in Studio, compare models in Arena, manage models and voice libraries, and assemble narration with reusable speakers and passage editing in the TTS app.

⭐ **Performance.** Reusable sessions, cached graphs, and batched offline inference. Selected TTS paths run **1.8–8×** faster than Python; tested Q8 packages deliver up to **1.53×** speedup and **37%** lower peak VRAM versus 16-bit weights ([report](docs/reports/gguf_q8_performance.md)). Supertonic 3 generates **10 hours** of audio in **3 minutes** on RTX 5090 ([demo](https://www.reddit.com/r/LocalLLaMA/comments/1uwpvt9/audiocpp_10_hours_of_audio_generated_in_3_minutes/)), while Nemotron 3.5 ASR matches WER at roughly **¼** the wall time in the [TranscrIA benchmark](https://github.com/Martossien/transcria/blob/main/docs/STT_BENCHMARK_REAL_MEETINGS.md). audio.cpp is among the fastest inference engines for streaming TTS latency on the [Open TTS Leaderboard](https://huggingface.co/spaces/hf-audio/open_tts_leaderboard).

⭐ **Portability.** A native `ggml` runtime supporting CUDA, HIP/ROCm, Vulkan, Metal, WebGPU, SYCL, and CPU through common CLI and server interfaces.

⭐ **Hardware-specific optimizations.** ARM NEON acceleration, Rockchip RKNN component execution, experimental HIP kernels, and CUDA, Metal, and Vulkan optimizations. Model-specific `perf_mode` presets expose optional fast paths for supported hardware.

⭐ **Parity.** Validation tooling for comparing model outputs against Python reference implementations.

⭐ **Integrations and deployment.** Powers speech, music, and transcription in [Unsloth Studio](https://github.com/unslothai/unsloth#audiocpp-audio-engine). Fun-ASR-Nano and SenseVoice can also be deployed through the [FunASR platform](https://www.funasr.com/en/deploy/audio-cpp.html).

## Contributing

> [!TIP]
> Contributions to the experimental HIP `gfx1151_v1` path, experimental ANE engine, CPU performance, and performance on Mac M5 are especially welcome! Focused contributions with clear boundaries and minimal impact on existing paths are especially valuable: improve backend support, optimize inference, or share reproducible correctness and performance results from your hardware.

audio.cpp would not be moving this quickly without generous contributors bringing in real fixes, new capabilities, and careful polish. See [CONTRIBUTING.md](CONTRIBUTING.md) for how to contribute and for a shout-out to the people already helping shape the project. Before starting a new model port, **check the supported model table because several families are already implemented or under testing**, and read the [New Model PRs section in CONTRIBUTING.md](CONTRIBUTING.md#new-model-prs). New ports should start under the community model source tree, where review is lighter than core models but still needs reproducible validation.

## News

> [!IMPORTANT]
> **2026-12-21 — Release v0.9.9** adds Magenta RealTime 3, ACE Music V1 Flash and YuE2 RS-FTW 4.6B for music generation, Haru for spoken conversation, and LongCat-AudioDiT2 for speech synthesis and voice cloning. DBS separates dialogue, music and effects, while DeFormer splits songs into 12 stems. ACE Music, Fish Drama 3 and Irodori-TTS v5 gain LoRA support. New offline pipelines pair ACE Music with YuE2 and verify cloned voices. The WebUI adds an Audio to subtitles app and editable ACE Music scores. The opt-in `optimized_v1` backend speeds up CPU inference on supported x86 systems. Thanks to everyone who contributed models, optimizations and testing!

**2026-12-08 — Release v0.9.8:** Cohere Transcribe 2.0 and Nano bring multilingual ASR, word timestamps, forced alignment, beam search and chunk-based streaming. YingMusic-Singer-Plus adds melody-conditioned singing with new lyrics, and Qwen-Audio-Jev Tiny adds audio decision-making. New TTS models include GigaEdge TTS, Libra-TTS and Reverb-TTS, while NeMo Conformer-CTC Small expands ASR. CosyVoice3 gains long-form voice conversion, and BS-RoFormer adds SW six-stem separation. Fish Audio receives major improvements, bringing **native batching**, faster inference (up to 1.32× faster) and lower memory use. Faster CosyVoice3 CPU vocoding and CrisperWhisper encoding join request-reuse and timestamp fixes. Streaming transcription details, a machine-readable HTTP API contract, offline output gain, shared multilingual text normalization and WebUI model updates round out the release.

**2026-11-30 — Release v0.9.7:** TalkingHead and DITTO bring speech-driven portrait animation with streaming audio input. New models and variants expand compact TTS, multilingual ASR, music transcription, and instrument generation. The WebUI adds streaming mode, independent auto play, automatic output saving, and clearer model controls. Faster inference and WAV processing, runtime lifecycle fixes, simpler server startup, and expanded framework documentation round out the release.

<details>
<summary><strong>Earlier releases (v0.1–v0.9.6)</strong></summary>

**2026-11-21 — Release v0.9.6:** New SoulX-Singer, Tiny Voca, Inworld Voice Isolator, M5-TTS, VoxMel-TTS, ROSVOT, and Granite Speech 5.0 models. This release expands browser WebGPU coverage, improves CPU inference and streaming reuse, reduces metadata memory reservations, and introduces a standalone MoE engine with independent placement and cache policies. CLI YAML configuration and new conditioning and frontend controls round out the release.

**2026-11-14 — Release v0.9.5:** New Zonos2/3, Kroko XL, Edda ASR, MOSS-SoundEffect v2, and MuLaCover models; MossFormer2 enhancement and super-resolution; SYCL backend support; shared DiT and MoE execution; and WebUI, model-management, and memory improvements.

2026-11-04 — **Release v0.9.4: WebGPU support brings audio inference to the browser with WASM**, and the WebUI gains streaming voice chat with animated SoulX avatars, cross-language dubbing, and voice-library export, import, and sorting. New models include Nemotron 3.5 Transcribe with CPU offload below 7 GB VRAM, LFM3-Audio, LFM D1-Omni, PocketTTS Small, SoulX-FlashHead, Real-time RE-USE, Magenta RealTime 2, Music Flamingo, Haas, and Underdog Bark 3, plus Irodori-TTS v4 Large. Experimental AMD kernel selection, new performance controls, and backend fixes improve speed, memory use, and compatibility. This release brings together community model ports, backend optimizations, and fixes shaped by real deployment reports.

**2026-10-26 — Release v0.9.3:** New speech models including Drama3, Ming 3.0 TTS/Audio Tiny, XTTS v2, Plapre 3, Gradium Phonon, and Earshot VAD, plus experimental LatentSync lip sync. Highlights include **LoRA across 11 models**, a **TTS workspace**, voice-cloning and dubbing recipes, `perf_mode` presets, lower memory use, and expanded HIP, ARM NEON, and Rockchip NPU support.

**2026-10-15 — Release v0.9.2:** New models include Voxtral TTS, TF-GridNet, MossFormer2, Hviske v6, FireRed VAD, AST, CED, and wake-word detection models. This release expands TTS streaming, adds multi-turn LFM2.5-Audio conversations, and improves model performance and compatibility. The WebUI gains a shared Voice Library and layout improvements. Downloadable C API libraries, Windows Vulkan portable builds, and packaged server configuration examples make integration easier.

**2026-09-30 - Release v0.9.0:** **100+ audio models**, an enhancement and denoising WebUI tab, speaker-tagged ASR, and performance and memory improvements. Explore the [Architecture Atlas](https://huggingface.co/spaces/audio-cpp/Audio-Model-Architecture-Atlas).

**2026-06-25 to 2026-09-23 (releases 0.1 to 0.8):** audio.cpp grew to **80+ model families and 120+ variants** across TTS, ASR, music generation, voice conversion, separation, and speech analysis. Major additions included the **native WebUI and Arena**, GGUF packaging, LoRA adapters, streaming, and CUDA/Metal performance improvements, alongside Vulkan and experimental HIP support. The C ABI, Colab integration, MP3/HTTPS frontends, and models such as YuE2 and SheetSage2 expanded integration and audio-to-score workflows.

</details>

## Supported Models

Task tags: `TTS` text to speech, `Clone` voice cloning, `VC` voice conversion, `S2S` speech-to-speech, `ASR` speech recognition, `Classify` audio classification, `Wake` wake-word detection, `Align` forced alignment, `VAD` voice activity detection, `Diar` speaker diarization, `Spk` speaker embedding extraction, `Turn` conversational turn detection, `Codec` audio codec, `Sep` source separation, `MIDI` audio-to-symbolic MIDI/events, `Music` music/song generation, `SFX` sound effects, `Video` video generation, `Edit` audio/music editing, `Design` voice design, `Dialogue` multi-speaker dialogue TTS, `Ctrl` TTS/clone voice control such as emotion, style, instruction, caption, or non-verbal tag control.

Runtime tags summarize the supported loading paths. GGUF package precision varies by model and release; check the [audio.cpp GGUF repo](https://huggingface.co/audio-cpp/audio.cpp-gguf) or [docs/gguf.md](docs/gguf.md) for the exact package list. `Bundled` means the tiny runtime asset ships under `assets/framework/models` and needs no separate model download. `Stream` means the family exposes a streaming server/session path. `LoRA` means adapter loading is supported in audio.cpp; see the [LoRA guide](docs/lora.md) for supported formats and usage.

Model weights keep the license of their original release, which is separate from audio.cpp's own license. [docs/model_licenses.md](docs/model_licenses.md) lists that license per family, and whether it allows commercial use.

**(C) marks a community model;** contributor credits appear below its family name.
Core and community models are grouped by task and listed alphabetically within each group.

### Speech Generation And Conversation

| Family | Task | Lang | Variants | Runtime |
|---|---|---|---|---|
| **audio8_tts** (C)<br>[@jasonchen31](https://github.com/jasonchen31) | TTS, Clone | auto, yue, zh, nl, en, fr, de, it, ja, ko, pl, es | [Audio8 TTS Realistic / Preview 0.6B](docs/models/audio8_tts.md) | GGUF BF16/Q8, Stream |
| **auk** (C) | TTS, audio editing | auto | [AuK Base and AuK-Flash](docs/models/auk.md) | GGUF F32/F16/Q8 |
| **breeze_tts** | TTS, Clone, Design, Ctrl | zh, en | [BreezeTTS 2](docs/models/breeze_tts.md) | GGUF BF16/Q8/Q4_0, Stream |
| **chatterbox** | TTS, Clone, VC | ar, da, de, el, en, es, fi, fr, hi, it, ja, ko, ms, nl, no, pl, pt, sv, sw, tr, zh | [Chatterbox 0.5B](docs/tts.md#chatterbox) | GGUF 16/Q8 |
| **chatterbox_turbo** (C)<br>[@pannagaps](https://github.com/pannagaps) | TTS (testing) | en | [Chatterbox Turbo](docs/models/chatterbox_turbo.md) | GGUF 16/Q8 |
| **chotu_tts** | TTS | en | [Chotu-TTS v0.3](docs/models/chotu_tts.md) | Experimental, CPU, GGUF F32, Stream |
| **confucius4_tts** | TTS, Clone | zh, en, ja, ko, de, fr, es, id, it, th, pt, ru, ms, vi | [Confucius4-TTS](docs/tts.md#confucius4-tts) | GGUF F32, Stream |
| **cosyvoice3** | TTS, Clone | zh, en, ja, ko, de, es, fr, it, ru, yue | [Fun-CosyVoice3](docs/models/cosyvoice3.md) | GGUF F32/Q8, LoRA |
| **dots_tts** | TTS, Clone, Edit, Ctrl | multilingual | [DotTTS SOAR](docs/models/dots_tts.md)<br>DotTTS MeanFlow<br>DotTTS Edit | GGUF 16/Q8, Stream |
| **dramabox** | TTS, Clone | en | [DramaBox](docs/tts.md#dramabox) | GGUF Q8 |
| **echo_tts** (C)<br>[@5uck1ess](https://github.com/5uck1ess) | TTS, Clone | en | [Echo-TTS](docs/models/echo_tts.md) | GGUF 16/Q8 |
| **f5_tts** (C)<br>[@tareko](https://github.com/tareko) | TTS, Clone | en, ar (Habibi) | [F5-TTS / Habibi](docs/models/f5_tts.md) | GGUF, LoRA |
| **firered_audio** | ASR, TTS, Clone, Design, Ctrl | zh, en | [FireRedAudio](docs/models/firered_audio.md) | GGUF original/Q8 |
| **fireredtts3** | TTS, Clone, Design, Ctrl | 24 langs + 21 zh dialects | [FireRedTTS3 Base](docs/models/fireredtts3.md)<br>FireRedTTS3 Instruct/Voicedesign | GGUF original/Q8 |
| **fish_audio** | TTS, Clone, Ctrl | auto, en, zh | [Fish Audio S2 Pro](docs/models/fish_audio.md) | GGUF 16/Q8, Stream, LoRA |
| **fish_drama3** (C)<br>[@JarodMica](https://github.com/JarodMica) (base)<br>[@Th-Underscore](https://github.com/Th-Underscore) (small) | TTS, Clone, Ctrl, Edit | auto | [Drama 3 / Drama3-small](docs/models/fish_drama3.md) | Mixed Q2_K/Q3_K/Q4_K GGUF, IQ3_XXS (small), Stream, LoRA |
| **gigaedge_tts** (C)<br>[@Ruslan](https://github.com/Ruslan) | TTS | ru | [GigaEdge TTS](docs/models/gigaedge_tts.md) | GGUF FP32/F16, Stream |
| **glm_tts** (C)<br>Mirek [@mirek190](https://github.com/mirek190) | TTS, Clone | zh, en | [GLM-TTS](docs/models/glm_tts.md) | GGUF |
| **gradium_phonon** | TTS | en, fr, de, es, pt, ar, nl, fi, hi, it, ja, ko, no, pl, sv | [Phonon 31M EN, 40M per-language/Multilingual](docs/models/gradium_phonon.md) | GGUF Q8, Safetensors, Stream |
| **haru** (C) | Dialogue, S2S · Conversation | en, es, pt, de, fr, zh, ja, ru, ko | [Haru-4B, Haru-122B-A10B-Preview](docs/community_models/haru.md) | GGUF Q8_0, mixed IQ2_S/IQ4_XS, Stream |
| **higgs_audio_tts** | TTS, Clone, Ctrl | auto | [Higgs Audio v3 TTS 4B](docs/models/higgs_audio_tts.md) | GGUF 16/Q8, Stream |
| **index_tts2** | TTS, Clone, Ctrl | zh, en, ja, es, ar | [IndexTTS-2](docs/models/index_tts2.md)<br>IndexTTS-2.5 | GGUF 16/Q8, Stream |
| **inflect_v2** (C)<br>Jan [@JanWerder](https://github.com/JanWerder) | TTS | en | [Inflect Micro v2 and Nano v2](docs/models/inflect_v2.md) | GGUF FP32 |
| **irodori_tts** | TTS, Clone, Design, Ctrl | ja | [Irodori-TTS-v4.1-Small (RF and MF)](docs/models/irodori_tts.md)<br>Irodori-TTS-v4.1-Anime<br>Irodori-TTS-500M-v3<br>Irodori-TTS-600M-v3-VoiceDesign | GGUF 16/Q8, Stream |
| **irodori_tts_v5** | TTS, Clone, Design, Ctrl | ja | [Irodori-TTS-v5-Small (RF and MF)](docs/models/irodori_tts_v5.md) | GGUF 16/Q8, Stream, LoRA |
| **kale_tts** (C)<br>Kale | TTS | en | [kale-tts-1](docs/models/kale_tts.md) | GGUF FP32 |
| **kitten_tts** (C)<br>Community | TTS | en + 15 | [Mini 0.8, TTS2 Mini](docs/models/kitten_tts.md) | GGUF FP32 |
| **kitten_tts2** (C)<br>[@dignome](https://github.com/dignome) | TTS, Clone | en, ar, zh, fr, de, hi, it, pt, ru, es, nl, id, ja, ko, pl, tr | [Kitten TTS 2](docs/models/kitten_tts2.md) | GGUF Q8/Q4; BF16 (previous checkpoint) |
| **kokoro_tts** | TTS | en-us, en-gb, es, fr, hi, it, ja, pt-br, zh | [Kokoro 82M](docs/models/kokoro_tts.md) | Safetensors, local GGUF BF16/Q8, Stream |
| **kugelaudio** | TTS, Clone | European multilingual | [KugelAudio-0-Open](docs/models/kugelaudio.md) | GGUF BF16 / Q8_0 / Q4_K, Stream |
| **lfm2_audio** (C)<br>[@ykhrustalev](https://github.com/ykhrustalev) / Liquid AI | ASR, TTS, S2S · Conversation | en, ja | [LFM2.5-Audio](docs/models/lfm2_audio.md) | GGUF F32/16/Q8/Q4, Stream |
| **lfm3_audio** (C)<br>Community | ASR, TTS, S2S · Conversation | en, ar, da, de, el, es, fi, fr, he, it, ja, ko, nl, pl, pt, sv, tr, zh | [LFM3-Audio](docs/models/lfm3_audio.md) | GGUF BF16/16/Q8/Q4, Safetensors, Stream, experimental |
| **libra_tts** (C) | TTS | en, zh, ja, ko, de, fr, es, it, pt, ru, ar, hi, pa, bn, ur, id | [Libra-TTS](docs/community_models/libra_tts.md) | GGUF BF16/FP16/Q8_0, Safetensors via config, Stream, experimental |
| **longcat_audiodit2** | TTS, Clone | en, zh | [LongCat-AudioDiT2 NAR 3.5B DMDR](docs/models/longcat_audiodit2.md) | GGUF F16/Q8_0 |
| **m5_tts** | TTS, Clone | zh, en, de, fr, ja, ko | [M5-TTS 50M VoiceClone / CustomVoice](docs/models/m5_tts.md) | GGUF F16/Q8, Stream |
| **magpie_tts** | TTS | ar-AE, ar-MSA, ar-SA, de, en, es, fr, hi, it, ko, pt-BR, vi, zh | [MagpieTTS Multilingual 357M (v2607)](docs/models/magpie_tts.md) | GGUF original/Q8 |
| **maya1** | TTS, Design, Ctrl | en | [Maya1](docs/models/maya1.md) | GGUF original/Q8 |
| **ming3_tts** | TTS, Clone, Design, Ctrl | zh, en, ja, ko, de, fr, es | [Ming 3.0 TTS 0.5B](docs/models/ming3_tts.md) | GGUF BF16/Q8, Stream |
| **miotts** | TTS, Clone | en, ja | [MioTTS-1.7B](docs/models/miotts.md) | GGUF 16/Q8 |
| **mira_tts** (C)<br>Mirek [@mirek190](https://github.com/mirek190) | TTS, Clone | en | [MiraTTS](docs/models/mira_tts.md) | Local conversion, Stream |
| **moss_tts_local**<br>[@justinjohn0306](https://github.com/justinjohn0306) | TTS, Clone, Ctrl | auto, optional language hint | [MOSS-TTS-Local-Transformer-v1.5](docs/models/moss_tts_local.md) | GGUF 16/Q8 |
| **moss_tts_nano** | TTS, Clone | auto | [MOSS-TTS-Nano-100M](docs/models/moss_tts_nano.md) | GGUF 16/Q8, Stream |
| **moss_tts_v15** (C)<br>Chris [@christopherthompson81](https://github.com/christopherthompson81) | TTS, Clone | en, zh | [MOSS-TTS-v1.5](docs/models/moss_tts_v15.md) | GGUF |
| **moss_ttsd** (C)<br>Chris [@christopherthompson81](https://github.com/christopherthompson81) | TTS, Clone, Dialogue | en, zh | [MOSS-TTSD](docs/models/moss_ttsd.md) | GGUF BF16/Q8/Q4 |
| **moss_voicegen** (C)<br>Joost [@jrohde](https://github.com/jrohde) | Voice Design | en, zh | [MOSS-VoiceGenerator](docs/models/moss_voicegen.md) | GGUF |
| **neutts** | TTS, Ctrl | en | [NeuTTS 2E](docs/models/neutts.md) | GGUF original precision, Stream |
| **omnivoice** | TTS, Clone, Design, Ctrl | 646+ langs | [OmniVoice](docs/models/omnivoice.md)<br>VoiceTut-TTS (Egyptian Arabic) | GGUF 16/Q8, Stream |
| **outetts** (C)<br>Mirek [@mirek190](https://github.com/mirek190) | TTS, Clone | en, ar, zh, nl, fr, de, it, ja, ko, lt, ru, es, pt, be, bn, ka, hu, lv, fa, pl, sw, ta, uk | [OuteTTS 1.0 1B](docs/models/outetts.md) | GGUF, LoRA |
| **personaplex** | Dialogue, S2S · Conversation | en | [PersonaPlex 7B v1](docs/models/personaplex.md) | GGUF Q4/Q8, Stream |
| **piper_tts** (C)<br>Community | TTS | en | [Piper TTS](docs/models/piper_tts.md) | GGUF FP32 |
| **plapre** | TTS, Clone, Ctrl, Edit | da | [Plapre 3](docs/models/plapre.md) | GGUF F32/BF16, Stream |
| **pocket_tts** | TTS, Clone | en, fr, de, it, pt, es, el | [PocketTTS 100M](docs/tts.md#pockettts) | GGUF 16/Q8, Stream |
| **pocket_tts_small** | TTS, Clone | en | [PocketTTS Small 18M / 7M / 2M](docs/models/pocket_tts_small.md)<br>Base / ReFL | GGUF F32, Stream |
| **qwen3_tts** | TTS, Clone, Design, Ctrl | zh, en, fr, de, it, ja, ko, pt, ru, es | [Qwen3-TTS 0.6B Base / CustomVoice](docs/models/qwen3_tts.md)<br>1.7B Base / CustomVoice / VoiceDesign | GGUF 16/Q8, Stream, LoRA |
| **reverb** (C)<br>[@JRufer](https://github.com/JRufer) | TTS, Clone | en, de, fr, es, it, pl, pt | [Reverb-TTS](docs/models/reverb.md) | GGUF 16/Q8 |
| **sanotts** (C)<br>Ashish [@voidash](https://github.com/voidash) | TTS | en, vi, id, cs, de, es, fr, it, pt, ro, ru, tr, ne, hi | [sanoTTS voice family](docs/models/sanotts.md) | GGUF FP32 |
| **soprano_tts** (C)<br>[@drzsdrtfg](https://github.com/drzsdrtfg) | TTS | en | [Soprano 1.1 80M](docs/models/soprano_tts.md) | GGUF BF16/Q8, Stream |
| **sopro_tts** (C)<br>[@Brioch](https://github.com/Brioch)<br>[@samuel-vitorino](https://github.com/samuel-vitorino) | TTS, Clone | en, pt, fr, de | [Sopro V2 Turbo (2.2.0)](docs/models/sopro_tts.md) | Safetensors, GGUF F16, Stream |
| **supertonic** | TTS | en, ko, ja, ar, bg, cs, da, de, el, es, et, fi, fr, hi, hr, hu, id, it, lt, lv, nl, pl, pt, ro, ru, sk, sl, sv, tr, uk, vi, na | [Supertonic 3](docs/tts.md#supertonic) | GGUF original/F16/Q8, Stream |
| **tiny_voca** (C)<br>Nazeem [@n4ze3m](https://github.com/n4ze3m) | TTS | en | [tiny-voca](docs/models/tiny_voca.md) | GGUF FP32 |
| **vibevoice** | TTS, Dialogue | en, zh | [VibeVoice-1.5B](docs/tts.md#vibevoice)<br>VibeVoice-7B | GGUF 16/Q8, Stream, LoRA |
| **vieneu_v3_turbo** (C)<br>Bảo [@pnnbao97](https://github.com/pnnbao97)<br>[@phuocnguyen90](https://github.com/phuocnguyen90) | TTS, Clone | vi, en | [VieNeu-TTS v3 Turbo](docs/models/vieneu_v3_turbo.md) | GGUF BF16/Q8, Stream |
| **voxcpm1** (C)<br>[@jasonchen31](https://github.com/jasonchen31) | TTS, Clone | zh, en, ja, ko | [VoxCPM1](docs/models/voxcpm1.md) | GGUF Q8, Stream, LoRA |
| **voxcpm2** | TTS, Clone, Design, Ctrl | ar, da, de, el, en, es, fi, fr, he, hi, id, it, ja, km, ko, lo, ms, my, nl, no, pl, pt, ru, sv, sw, th, tl, tr, vi, zh | [VoxCPM2-2B](docs/tts.md#voxcpm2)<br>VocalRender-Pro | GGUF 16/Q8, Stream, LoRA |
| **voxmel_tts** | TTS, Clone | en, zh | [VoxMel 0.6B](docs/models/voxmel_tts.md) | GGUF F16/Q8 |
| **voxtral_tts** | TTS | en, fr, es, de, it, pt, nl, ar, hi | [Voxtral-4B-TTS-2603](docs/models/voxtral_tts.md) | GGUF BF16/Q8, Stream |
| **voxtream3** (C)<br>Community | TTS, Clone | Text in 12 languages, [multilingual IPA](docs/community_models/voxtream3.md#languages-and-phonemes) | [VoXtream3](docs/community_models/voxtream3.md) | GGUF native/F16/Q8, Stream, Live rate |
| **xtts_v2** (C)<br>[@whoreson](https://github.com/whoreson) | TTS, Clone | en, es, fr, de, it, pt, pl, tr, ru, nl, cs, ar, hu, hi; pre-romanized input for zh-cn, ja, ko | [Coqui XTTS v2](docs/community_models/xtts_v2.md) | GGUF original/Q8_0/Q4_K_M |
| **zipvoice** (C)<br>Community | TTS, Clone | zh, en | [ZipVoice](docs/models/zipvoice.md) | GGUF original/Q8, Stream |
| **zonos2** (C)<br>[@Ryu1845](https://github.com/Ryu1845) | TTS, Clone | en, fr, de, es, it, pt, ja, zh, ko | [ZONOS2](docs/models/zonos2.md) | GGUF Q8_0, Stream |
| **zonos3** (C)<br>[@Ryu1845](https://github.com/Ryu1845) | TTS, Clone | en, fr, de, es, it, pt, ja, zh, ko | [ZONOS3-Mini](docs/models/zonos3.md) | GGUF Q4_0/Q8_0, Stream |
| **zonos3_small** (C)<br>[@Ryu1845](https://github.com/Ryu1845) | TTS, Clone, Ctrl, ASR, Translate | multilingual (100+ speech languages) | [ZONOS3-Small](docs/models/zonos3_small.md) | GGUF Q8_0/Q4_0 experts, Stream |

### Speech Recognition And Analysis

| Family | Task | Lang | Variants | Runtime |
|---|---|---|---|---|
| **ast_audioset** | Classify | language agnostic | [AST AudioSet](docs/models/ast_audioset.md) | GGUF F32 |
| **audio8_asr** (C)<br>[@gqf2008](https://github.com/gqf2008) | ASR | en, zh, yue, ja, ko, fr, de | [Audio8-ASR-0.1B](docs/models/audio8_asr.md) (local conversion) | GGUF F16/Q8, Safetensors |
| **audio_flamingo** | ASR, Audio understanding | en | [Audio Flamingo 3 / Next](docs/models/audio_flamingo.md)<br>Music Flamingo 2601<br>SpotSound | GGUF BF16/Q8/Q4, LoRA |
| **canary_asr** | ASR, Translate | en, de, es, fr | [Canary 180M Flash](docs/models/canary_asr.md) | GGUF F32/Q8 |
| **ced** | Classify | language agnostic | [CED Tiny / Mini / Small / Base](docs/models/ced.md) | GGUF F32 |
| **citrinet_asr** | ASR | en | [Citrinet-256](docs/asr.md#citrinet-asr) | GGUF Q8 |
| **cohere_asr** | ASR | en, fr, de, es, it, pt, nl, pl, el, ar, ja, zh, vi, ko | [Cohere Transcribe 03-2026](docs/models/cohere_asr.md) | GGUF BF16/Q8/Q4_0 |
| **cohere_asr2** | ASR, Align | ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh | [Cohere Transcribe 2.0 / Nano](docs/models/cohere_asr2.md) | GGUF BF16/Q8, Stream |
| **confucius4_r2t2** (C)<br>[@davidxifeng](https://github.com/davidxifeng) | ASR | 30 languages | [Confucius4-R2T2](docs/models/r2t2.md) (1.7B & 0.6B) | Safetensors, GGUF F16/Q8/Q6/Q4/Q3/IQ4, Stream |
| **crisperwhisper** | ASR, Align | 99 language codes | [CrisperWhisper 2.0 Large](docs/models/crisperwhisper.md)<br>[Whisper large-v3-turbo, TheWhisper large-v3-turbo](docs/models/crisperwhisper.md#plain-whisper-checkpoints) | GGUF BF16/Q8/Q4_K, Stream |
| **earshot2_vad** (C)<br>[@Etherll](https://github.com/Etherll) | VAD | lang agnostic | [Earshot 2 VAD](docs/models/earshot2_vad.md) | Bundled, Stream |
| **earshot_vad** (C)<br>[@Etherll](https://github.com/Etherll) | VAD | lang agnostic | [Earshot VAD](docs/models/earshot_vad.md) | Bundled, Stream |
| **edda_asr** (C)<br>Lars Karlslund [@lkarlslund](https://github.com/lkarlslund) | ASR | da | [Edda v0.2 large](docs/models/edda_asr.md) | Safetensors, GGUF 16/Q8, Stream |
| **firered_vad** | VAD | lang agnostic | [FireRed VAD / Stream-VAD](docs/models/firered_vad.md) | GGUF F32/F16/Q8, Stream |
| **fish_atd** (C) | Turn | auto | [Fish Realtime1-Mini ATD](docs/community_models/fish_realtime.md#turn-detection) | GGUF, Stream |
| **fish_realtime** (C) | Audio understanding | auto | [Fish Realtime1-Mini Thinker](docs/community_models/fish_realtime.md#thinker) | GGUF, Stream |
| **fluid_speech** (C)<br>FluidVoice Labs | ASR | auto, bg, cs, da, de, el, en, es, et, fi, fr, hr, hu, it, lt, lv, mt, nl, pl, pt, ro, ru, sk, sl, sv, uk | [Fluid Speech Pro / Clean](docs/models/fluid_speech.md) | GGUF F16/Q8, Stream |
| **fun_asr_nano**<br>[@LauraGPT](https://github.com/LauraGPT) (FunASR team) | ASR | auto, zh, en, ja | [Fun-ASR-Nano-2512](docs/models/fun_asr_nano.md) | GGUF 16/Q8 |
| **gigaam_asr** | ASR | 21 languages with Multilingual-v2 | [GigaAM v3 CTC](docs/models/gigaam_asr.md)<br>GigaAM v3 RNN-T<br>GigaAM v3 E2E CTC<br>GigaAM v3 E2E RNN-T<br>GigaAM Multilingual CTC<br>GigaAM Multilingual Large CTC<br>GigaAM-v4 RNN-T<br>GigaAM Multilingual-v2 RNN-T | GGUF F16/F32, Q8 and Stream for Zapformer |
| **gigaam_vad** (C)<br>[@Ruslan](https://github.com/Ruslan) | VAD | lang agnostic | [GigaAM VAD](docs/models/gigaam_vad.md) | GGUF F32 |
| **granite5asr** (C)<br>[@ampersandru](https://github.com/ampersandru) | ASR | en, fr, de, es, pt, it, ja | [IBM Granite Speech 5.0 470M TurboCTC](docs/models/granite5asr.md) | GGUF Q8, Stream |
| **granite_speech5** (C) | ASR | en, fr, de, es, pt, ja | [IBM Granite Speech 5.0 2B](docs/models/granite_speech5.md) | Safetensors, GGUF orig/Q8 |
| **haas_asr** (C)<br>Third Intelligence | ASR | ja | [Haas-ja-v1.0](docs/models/haas.md) | GGUF F16/Q8, Stream |
| **higgs_audio_stt** | ASR | en | [Higgs Audio v3 STT](docs/models/higgs_audio_stt.md) | GGUF 16/Q8, Stream |
| **hviske_asr** | ASR | da | [Hviske v5.3](docs/asr.md#hviske-asr) | GGUF Q8 |
| **hviske_asr_v6** | ASR | da | [Hviske v6](docs/models/hviske_asr_v6.md) | GGUF BF16 / Q8 |
| **index_echo** | ASR, Translate | zh → en, es, ja | [Index-Echo-S2TT 2B](docs/models/index_echo.md)<br>Index-Echo-S2TT 9B | GGUF original/Q8_0/Q4_K |
| **kroko_asr** (C)<br>Mirek [@mirek190](https://github.com/mirek190) | ASR | de, en, es, fr, it, he, nl, pt, sv, tr | [Kroko Community ASR](docs/models/kroko_asr.md) | Safetensors, GGUF Q8, Stream |
| **lfm_d1_omni** | Classify | multilingual | [d1-Omni-2B](docs/models/lfm_d1_omni.md) | GGUF Q8_0/F16/BF16 |
| **marblenet_vad** | VAD | lang agnostic | [MarbleNet VAD](docs/speech_analysis.md#marblenet-vad) | Bundled |
| **micro_wake_word** | Wake | model dependent | [microWakeWord MixedNet](docs/models/micro_wake_word.md) | GGUF F32, Stream |
| **ming3_audio** | ASR, Understanding, TTS, Clone<br>S2S · Conversation | zh, en | [Ming 3.0 Audio Tiny](docs/models/ming3_audio.md) | GGUF BF16/Q8_0/Q4_K |
| **mms_forced_aligner** (C)<br>[@LysanderdeJong](https://github.com/LysanderdeJong) | Align | nl (nld), en (eng); pre-romanized Latin | [MMS-300M-1130 Forced Aligner](docs/models/mms_forced_aligner.md) | Safetensors, GGUF 16/Q8 |
| **moonshine_asr** | ASR | en | [Moonshine Streaming Tiny/Small/Medium](docs/models/moonshine_asr.md) | GGUF Q8, Stream |
| **moss_transcribe_diarize** | ASR | auto, 50+ languages | [MOSS-Transcribe-Diarize](docs/models/moss_transcribe_diarize.md) | GGUF BF16/Q8/Q4_K, Stream |
| **nemo_conformer_ctc** (C)<br>[@tarelerulz](https://github.com/tarelerulz) | ASR | en | [NeMo Conformer-CTC Small](docs/models/nemo_conformer_ctc.md) | GGUF F32 (local conversion) |
| **nemotron_3_diar** | Diar | multilingual | [Nemotron 3 Diarization](docs/models/nemotron_3_diar.md) | GGUF BF16/Q8, Batch, Stream |
| **nemotron_asr** | ASR | 100+ ASR prompt codes incl. auto | [Nemotron 3.5 ASR Streaming 0.6B](docs/asr.md#nemotron-asr) | GGUF 16/Q8, Stream |
| **nemotron_transcribe** (C)<br>[@JarodMica](https://github.com/JarodMica) | ASR, translation, audio Q&A | auto | [NVIDIA Nemotron 3.5 Transcribe 30B-A4B](docs/models/nemotron_transcribe.md) | [IQ4_NL / Q4_K / Q3_K / Q2_K experts](https://huggingface.co/Jmica/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF) |
| **niagara_asr** | ASR | en | [Niagara 19M Batch English](docs/asr.md#niagara-asr)<br>Niagara 38M Batch English | GGUF F32 |
| **open_wake_word** | Wake | en | [OpenWakeWord Alexa](docs/models/open_wake_word.md) | GGUF F32, Stream |
| **owsm** | ASR, Translate | 151 language codes | [OWSM v4 Base 102M](docs/models/owsm.md)<br>OWSM v4 Small 370M<br>OWSM v4 Medium 1B | GGUF F32 / Q8_0 / Q4_K (Small, Medium), Stream |
| **owsm_ctc** | ASR, Translate | 151 language codes | [OWSM-CTC v4 1B](docs/models/owsm_ctc.md) | GGUF F32 / Q8_0, Stream |
| **parakeet_tdt** (C)<br>[@dleiferives](https://github.com/dleiferives) | ASR | auto, bg, cs, da, de, el, en, es, et, fi, fr, hr, hu, it, lt, lv, mt, nl, pl, pt, ro, ru, sk, sl, sv, uk | [Parakeet-TDT 0.6B v3 / Orukeet r3](docs/models/parakeet_tdt.md) | GGUF F32/16/Q8, Stream |
| **phonon2_asr** (C)<br>Mirek [@mirek190](https://github.com/mirek190) | ASR | en | [Phonon-2](docs/models/phonon2_asr.md) | GGUF F32/16/BF16/Q8, Stream |
| **pulsevad** | VAD | lang agnostic | [PulseVAD 2.1K Student / 81K Teacher](docs/models/pulsevad.md) | GGUF F32 |
| **qwen3_asr** | ASR | zh, en, yue, ar, de, fr, es, pt, id, it, ko, ru, th, vi, ja, tr, hi, ms, nl, sv, da, fi, pl, cs, fil, fa, el, ro, hu, mk | [Qwen3-ASR 0.6B / 1.7B](docs/models/qwen3_asr.md)<br>QwenCleo-ASR (Egyptian Arabic)<br>Fourier 2B (English) | GGUF 16/Q8, Safetensors, Stream, LoRA |
| **qwen3_forced_aligner** | Align | zh, yue, en, de, es, fr, it, pt, ru, ko, ja | [Qwen3-ForcedAligner-0.6B](docs/models/qwen3_forced_aligner.md) | GGUF 16/Q8 |
| **qwen_audio_jev** | Classify, Audio understanding | multilingual | [Qwen-Audio-Jev Tiny](docs/models/qwen_audio_jev.md) | [GGUF](https://huggingface.co/audio-cpp/Audio-Decision/tree/main/qwen-audio-jev), Safetensors, Stream |
| **redimnet** (C)<br>[@skammer](https://github.com/skammer) | Spk | lang agnostic | [ReDimNet2+ LMFT](docs/models/speaker_encoders.md) | GGUF F32, 192D |
| **samsone** | Audio understanding | en | [SAMSONE 99M](docs/models/samsone.md)<br>SAMSONE 134M<br>SAMSONE 356M | GGUF BF16/Q8 |
| **sense_asr** (C)<br>Jason Chen [@jasonchen31](https://github.com/jasonchen31)<br>[@LauraGPT](https://github.com/LauraGPT) / FunASR | ASR | auto, zh, en, yue, ja, ko, pt, ru, es, it, fr, de, nl, pl, tr, ar, hi, vi, th, id, ms, fa, nospeech | [SenseVoice-Small](docs/models/sense_asr.md) | GGUF Q8, Stream |
| **sherpa_kws** | Wake | model dependent | [sherpa-onnx Zipformer](docs/models/sherpa_kws.md) | GGUF F32, Stream |
| **silero_vad** | VAD | lang agnostic | [Silero VAD](docs/speech_analysis.md#silero-vad) | Bundled, Stream |
| **smart_turn** | Turn | auto | [Smart Turn v3.2](docs/models/smart_turn.md) | GGUF F32 |
| **sortformer_diar** | Diar | en | [Sortformer-4spk-v1](docs/speech_analysis.md#sortformer-diarization) | - |
| **sortformer_diar_v2** (C)<br>[@LysanderdeJong](https://github.com/LysanderdeJong) | Diar | multilingual | [Sortformer v2.1](docs/models/sortformer_diar_v2.md) (local conversion) | GGUF F32/mixed F16, Stream |
| **tinyasr** (C)<br>[@Ruslan](https://github.com/Ruslan) | ASR | 23 languages | [TinyASR](docs/models/tinyasr.md) (GPL weights, distributed separately) | GGUF Q4/Q8/F16/F32 |
| **underdog_bark3** (C)<br>Mirek [@mirek190](https://github.com/mirek190) | ASR | en | [Underdog Bark 3 Standard/Plus/Pro](docs/models/underdog_bark3.md) | GGUF F32/16/BF16/Q8, Stream |
| **vibeasr** (C)<br>[@XsquirrelC](https://github.com/XsquirrelC) / VibeASR | ASR | en | [VibeASR](docs/models/vibeasr.md) (CPU only) | GGUF I8_S + I2_S |
| **vibevoice_asr** | ASR | auto | [VibeVoice ASR](docs/models/vibevoice_asr.md) | GGUF 16/Q8 |
| **vibevoice_asr_streaming** | ASR | en, zh, es, pt, de, ja, ko, fr, ru, it | [VibeVoice ASR Streaming 7B / 1.5B](docs/models/vibevoice_asr.md#vibevoice-asr-streaming-7b) | GGUF BF16/Q8/Q4, Stream |
| **voxtral_realtime** | ASR | auto | [Voxtral-Mini-4B-Realtime-2602](docs/models/voxtral_realtime.md) | GGUF 16/Q8/Q4, Stream |
| **wespeaker** (C)<br>[@skammer](https://github.com/skammer) | Spk | lang agnostic | [WeSpeaker ResNet34-LM](docs/models/speaker_encoders.md) | GGUF F32, 256D |
| **whistle_asr** (C)<br>[@bumpyclock](https://github.com/bumpyclock) | ASR | en, de, fr, es, it, nl, pl | [Whistle ASR](docs/models/whistle_asr.md) | GGUF F32, Safetensors F32 |

### Audio Conversion And Processing

| Family | Task | Lang | Variants | Runtime |
|---|---|---|---|---|
| **apollo** | S2S · Music restoration | lang agnostic | [Apollo](docs/models/apollo.md) | GGUF F32 |
| **audiosr** | S2S · Super-resolution | lang agnostic | [AudioSR Basic](docs/models/audiosr.md) | GGUF F32 |
| **beat_this** (C) | MIDI · Beat tracking | music | [Beat This! final0 / small0](docs/models/beat_this.md) | GGUF F32 |
| **bs_roformer**<br>[@mirek190](https://github.com/mirek190) | Sep | lang agnostic | [BS-RoFormer ep368 / SW six-stem](docs/audio_tools.md#bs-roformer) | GGUF Q8; F32 (SW) |
| **builtin_audio_utils** | S2S · Denoising / Enhancement | lang agnostic | [RNNoise](docs/audio_tools.md#built-in-audio-utilities)<br>DeepFilterNet2<br>ZipEnhancer<br>GTCRN Streaming<br>GTCRN DNS3<br>GTCRN VCTK<br>FlashSR | Safetensors |
| **controlfoley** | SFX | auto | [ControlFoley](docs/models/controlfoley.md) | GGUF F32/Q8 |
| **dbs** | Sep · Cinematic soundtrack separation | lang agnostic | [DBS](docs/models/dbs.md) | GGUF F32 |
| **deformer** (C)<br>[@ChuxiJ](https://github.com/ChuxiJ) | Sep · 12-stem music separation | lang agnostic | [DeFormer-M / DeFormer-S](docs/models/deformer.md) | GGUF F32 |
| **dettato** (C) | MIDI | music | [Dettato · Experimental](docs/models/dettato.md) | GGUF F16 |
| **dialogue_sidon2** | Sep · Dialogue restoration | lang agnostic | [DialogueSidon2](docs/models/dialogue_sidon2.md) | GGUF F16 / Q8_0 |
| **htdemucs** | Sep | lang agnostic | [HTDemucs](docs/audio_tools.md#htdemucs)<br>HTDemucs_ft | GGUF 16/Q8 |
| **htdemucs_6stems** | Sep | lang agnostic | [HTDemucs 6-stem](docs/audio_tools.md#htdemucs-6-stem) | GGUF 16/Q8 |
| **meanvc2** | VC | lang agnostic | [MeanVC2 120 ms / 40 ms](docs/models/meanvc2.md) | GGUF F32/Q4, Stream |
| **mel_band_roformer** | Sep | lang agnostic | [Mel-Band RoFormer](docs/audio_tools.md#mel-band-roformer) | GGUF 16/Q8 |
| **miocodec** | Codec, VC | lang agnostic | [MioCodec v2](docs/audio_tools.md#miocodec) | GGUF 16/Q8 |
| **mossformer2** | Sep, S2S · Enhancement / Super-resolution | lang agnostic | [MossFormer2 SS 16K / SE 48K / SR 48K](docs/models/mossformer2.md) | GGUF F32/F16 |
| **muscriptor** | MIDI | music | [MuScriptor Small/Medium/Large](docs/models/muscriptor.md) | GGUF F32, Stream |
| **overtone** (C) | S2S · Bandwidth extension | lang agnostic | [Overtone base / small](docs/models/overtone.md) | GGUF F16 |
| **realtime_reuse** (C) | S2S · Speech enhancement | lang agnostic | [Real-time RE-USE](docs/models/realtime_reuse.md) | GGUF F32, Stream |
| **reuse** (C) | S2S · Speech restoration | lang agnostic | [RE-USE](docs/models/reuse.md) | GGUF F32/F16/Q8_0 |
| **rosvot** | MIDI | music | [ROSVOT singing transcription](docs/models/rosvot.md) | GGUF F32 |
| **rvc** | VC | lang agnostic | [RVC v1 / v2](docs/audio_tools.md#rvc) | GGUF 16 |
| **sam_audio** | S2S · Sound separation | lang agnostic | [SAM Audio Small](docs/models/sam_audio.md)<br>SAM Audio Base<br>SAM Audio Large | GGUF F32/BF16/Q8 |
| **seed_vc** | VC | lang agnostic | [SeedVC XLS-R + HiFT](docs/models/seed_vc.md)<br>SeedVC Whisper-small + BigVGAN | GGUF 16/Q8 |
| **sheetsage2** | MIDI | music | [SheetSage2](docs/audio_tools.md#sheetsage2) | GGUF orig |
| **sidon** | S2S · Speech restoration | lang agnostic | [Sidon v0.1](docs/models/sidon.md) | GGUF F32 |
| **tf_gridnet** | Sep | lang agnostic | [TF-GridNet WSJ0-2mix](docs/models/tf_gridnet.md) | GGUF F32 |
| **tone_color_vc** | VC | lang agnostic | [Tone Color VC](docs/models/tone_color_vc.md) | GGUF F32/F16 |
| **universr** | S2S · Super-resolution | lang agnostic | [UniverSR Audio / Speech](docs/models/universr.md) | GGUF F32 |
| **voice_isolator** (C)<br>[@Etherll](https://github.com/Etherll) | S2S · Voice isolation | lang agnostic | [Voice Isolator v1 offline / realtime](docs/models/voice_isolator.md) | GGUF F32, Stream |

### Music, Media, And Editing

| Family | Task | Lang | Variants | Runtime |
|---|---|---|---|---|
| **ace_music** | Music | multilingual | [ACE Music V1 Flash](docs/models/ace_music.md) | GGUF F16/Q8_0/Q4_0, Stream, LoRA |
| **ace_step** | Music, Edit | 50+ langs | [ACE-Step 1.5 Turbo](docs/models/ace_step.md)<br>ACE-Step 1.5 Base<br>ACE-Step 1.5 XL Turbo<br>ACE-Step 1.5 XL SFT | GGUF 16/Q8, LoRA |
| **ditto** (C) | Talking portrait | lang agnostic | [DITTO](docs/models/ditto.md) | GGUF F16 / Q8, Stream |
| **foundation_1** | Music, instrument samples | en | [Foundation-1](docs/models/foundation_1.md) | GGUF F16/Q8, Experimental |
| **heartmula** | Music | zh, en, ja, ko, es | [HeartMuLa-oss-3B](docs/music_generation.md#heartmula) | GGUF 16/Q8 |
| **latentsync** (C) | Video lip sync | lang agnostic | [LatentSync 1.6](docs/models/latentsync.md) | GGUF F32/F16/Q8, experimental |
| **liveavatar** (C) | Audio-to-video | auto | [LiveAvatar](docs/models/liveavatar.md) | GGUF NVFP4, Stream |
| **magenta_realtime_2** | Music | music | [Magenta RealTime 2 Small / Base](docs/models/magenta_realtime_2.md) | GGUF F16/Q8_0, Stream |
| **magenta_realtime_3** | Music accompaniment | music | [Magenta RealTime 3 Base](docs/models/magenta_realtime_3.md) | GGUF F16/Q8_0, Stream |
| **midashenglm_gen** | Music, SFX | auto | [MiDashengLM-Gen](docs/models/midashenglm_gen.md) | GGUF F32/Q8 |
| **minimax_h3** (C) | Video, Music, TTS/Dialogue | auto | [MiniMax-H3](docs/models/minimax_h3.md) | GGUF Q4/INT8 |
| **minimax_music3** (C)<br>[@0xShug0](https://github.com/0xShug0)<br>[@JoeMattie](https://github.com/JoeMattie) | Music | auto | [MiniMax Music 3](docs/models/minimax_music3.md) | GGUF BF16/Q4/Q8 |
| **moss_soundeffect** | SFX | en, zh | [MOSS-SoundEffect v2](docs/models/moss_soundeffect.md) | GGUF BF16/Q8 |
| **mulacover** | Music | multilingual | [MuLaCover](docs/models/mulacover.md) | GGUF 16/Q8 |
| **musicgen** (C) | Music | en | [MusicGen Small](docs/models/musicgen.md) | GGUF F16/Q8_0/Q4_K |
| **soulx_flashhead** | Audio-to-video | lang agnostic | [SoulX-FlashHead Lite](docs/models/soulx_flashhead.md) | GGUF Q8/BF16, Stream |
| **soulx_singer** | Singing synthesis / voice conversion | zh, en, yue; SVC lang agnostic | [SoulX-Singer SVS/SVC](docs/models/soulx_singer.md) | GGUF F16/Q8 |
| **stable_audio** | Music, SFX, Edit | en | [Stable Audio 3 Small Music](docs/models/stable_audio.md)<br>Stable Audio 3 Small SFX<br>Stable Audio 3 Medium | GGUF 16/Q8 |
| **talkinghead** (C) | Audio-to-video | lang agnostic | [TalkingHead Realtime / Full](docs/models/talkinghead.md) | GGUF F32/F16, Stream |
| **vevo2** | TTS, Music, VC, Edit | en, zh | [Vevo2](docs/models/vevo2.md) | GGUF original/F16/Q8 |
| **yingmusic_singer_plus** | Singing, lyric replacement | zh, en | [YingMusic-Singer-Plus](docs/models/yingmusic_singer_plus.md) | GGUF F16/Q8 |
| **yue2** | Music | en | [YuE2-3B](docs/models/yue2.md) | GGUF BF16/Q8/Q4, LoRA |

## Prebuilt Binaries

Official packages for every release are attached to the [Releases page](https://github.com/0xShug0/audio.cpp/releases):

| Platform | Backends |
|---|---|
| Windows x64 | CPU, Vulkan, CUDA (12.4 / 13.3), HIP/ROCm (test) |
| Ubuntu x64 | CPU, Vulkan, HIP/ROCm (test) |
| macOS arm64 | Metal |
| macOS x64 | CPU |

The Windows CUDA packages ship the CUDA runtime in a separate `cudart` archive. Extract it next to the binaries so the CUDA backend can load `ggml-cuda.dll` and the CUDA runtime DLLs (`cudart`, cuBLAS, cuFFT).

- **HIP/ROCm (AMD GPUs):** Official Windows and Ubuntu **test builds** are available on the [Releases page](https://github.com/0xShug0/audio.cpp/releases). GPU compatibility and model coverage are still being validated; please report issues with your GPU, driver version, and reproduction command.
- **Older community Windows HIP packages:** [@IIIIIllllIIIIIlllll's fork Releases](https://github.com/IIIIIllllIIIIIlllll/audio.cpp/releases) provides v0.9.0 packages with the ROCm runtime bundled, in ROCm 6.4 and 7.1 tracks. See [docs/build/windows-hip-distribution.md](docs/build/windows-hip-distribution.md) for packaging details.


### Homebrew Install

On macOS, audio.cpp can be installed from the Homebrew tap:

```bash
brew tap 0xShug0/audio-cpp
brew trust 0xShug0/audio-cpp
brew install audio-cpp
```

## WebUI
![Maintained by contributors](https://img.shields.io/badge/maintained%20by-contributors-brightgreen)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/0xShug0/audio.cpp/blob/main/Notebooks/colab_audio_cpp.ipynb)

`audiocpp_server` includes an embedded SvelteKit/TypeScript WebUI for running local TTS, cloning, ASR,
generation, conversion, separation, VAD, diarization, and alignment workflows. The production UI is compiled
into the server binary, so using it requires neither Python nor separate frontend files:

```bash
audiocpp_server --ui --ui-management --backend cuda
```

Open `http://127.0.0.1:8080`. `--ui-management` enables catalog browsing, downloads, temporary
uploads, and dynamic model switching, so this is the easiest way to try audio.cpp without writing a
server config first. For a locked-down config-driven instance, start with `--ui` and a server config
instead; in that mode the UI only offers models declared by the config unless management is enabled.

For Docker UI downloads, mount a writable models directory at `/app/models` and
use `--ui-management`. See [docker.md](docs/docker.md#native-webui).

The native UI also provides background model downloads, long-text split-and-merge synthesis,
a browser-local saved voice library, microphone recording, and near-live ASR input. Normal managed
browser downloads use the native C++ package manager and require no Python. Legacy checkpoint
conversion remains available separately through the deprecated Python manager. See
[webui/README.md](webui/README.md) for launch commands and frontend instructions.


## Docker

Docker CUDA and CPU images are available for both CLI and server use. See [docker.md](docs/docker.md) for
available images, build commands and working Docker examples.

## Model Manager and GGUF Downloads

Download packages from the WebUI's **Models** tab or use a command-line manager.
`model_specs/*.json` declares each package's source, precision and complete file set.

Native builds with `-DAUDIOCPP_BUILD_NATIVE_MODEL_MANAGER=ON` provide
`audiocpp_model_manager`, which shares the C++ downloader used by the managed WebUI
and requires no Python. Select an exact package ID from `list`:

```bash
audiocpp_model_manager list
audiocpp_model_manager install qwen3_asr_0_6b_q8_0 --models-root models
```

From the source checkout, Python 3 users can alternatively run:

```bash
python3 tools/model_manager_v2.py install qwen3_asr_0_6b_q8_0 --models-root models
```

Python v2 also supports family defaults and precision filters. Check the install
root: CLI `models` is relative to the working directory, while the server's default
is beside its executable. Use the same explicit folder to share downloads.
The separate `tools/model_manager_deprecated.py` is only for legacy conversions.

GGUF downloads:

- Official model packages: [audio-cpp on Hugging Face](https://huggingface.co/audio-cpp)
- Community-hosted model packages: see the individual model guides linked in the supported model tables for repositories and download instructions.

See the [Model Manager guide](docs/model_manager.md) for model-manager usage and
package notes.



## Build yourself

The commands below enable deployment builds so CLI/server binaries include the
model-spec catalog for standalone loading and legacy GGUF contracts. This avoids
depending on the working directory to locate those specs. It does not rewrite
metadata already embedded in a GGUF.

| OS | Requirements |
|---|---|
| Linux | GCC 13 or newer, CMake, plus the backend toolchain for the build you want: NVIDIA CUDA Toolkit for CUDA, Vulkan SDK for Vulkan, ROCm for HIP |
| Windows | Visual Studio Build Tools 2022 or newer with C++ desktop workload, MSVC x64 compiler, Windows SDK, CMake, Ninja, MSVC OpenMP components; official NVIDIA CUDA Toolkit for CUDA builds, Vulkan SDK for Vulkan builds, AMD HIP SDK for HIP builds |
| macOS | Xcode or Xcode Command Line Tools, plus CMake. Metal builds also require the Metal compiler available through `xcrun` |

<a id="composite-builds"></a>
<details>
<summary><strong>Composite Builds</strong></summary>

Composite builds let you compile only the model families you need. `full` is the default and is what release/Docker builds should use. `custom` registers only the requested loaders while still linking required internal dependencies; `core` builds the runtime without the optional model-family set.

The helper scripts expose this as `--model-set` and `--models` on Linux/macOS, and `-ModelSet` and `-Models` on Windows:

```bash
scripts/build_linux.sh --deployment-build --backend cuda --model-set custom --models qwen3_tts,pocket_tts,qwen3_asr --target audiocpp_cli
```

Direct CMake builds use the same underlying variables:

```bash
cmake -S . -B build/debug -DCMAKE_BUILD_TYPE=Debug -DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS=qwen3_tts,pocket_tts,qwen3_asr -DAUDIOCPP_DEPLOYMENT_BUILD=ON
cmake --build build/debug --target audiocpp_cli -j 8
```

</details>

<a id="linux-build"></a>
<details>
<summary><strong>Linux Build</strong></summary>

Use the Linux helper script for CPU, CUDA, Vulkan, or HIP builds:

```bash
scripts/build_linux.sh --deployment-build --backend cuda --target audiocpp_cli --target audiocpp_server
scripts/build_linux.sh --deployment-build --backend vulkan --target audiocpp_cli --target audiocpp_server
scripts/build_linux.sh --deployment-build --backend hip --target audiocpp_cli --target audiocpp_server
scripts/build_linux.sh --deployment-build --backend cpu --target audiocpp_cli --target audiocpp_server
```

The script writes to aligned build directories such as `build/linux-cuda-release`, `build/linux-vulkan-release`, `build/linux-hip-release`, and `build/linux-cpu-release`.

Without `--cuda-arch`, CUDA builds use the portable arch list (works on many
GPUs, slower to build). For a faster build targeting only the local GPU, pass
`--cuda-arch native` (CMake >= 3.24; on older CMake this falls back to the
portable list) or an explicit arch list:

```bash
scripts/build_linux.sh --deployment-build --backend cuda --cuda-arch native --target audiocpp_cli --target audiocpp_server
scripts/build_linux.sh --deployment-build --backend cuda --cuda-arch "86;89" --target audiocpp_cli --target audiocpp_server
```

Nothing caches compiler output by default. `--ccache` wires ccache up as the
compiler launcher, which leaves a cold build about as slow as it already is and
makes a rebuild roughly 14x faster. A `CMAKE_<LANG>_COMPILER_LAUNCHER` already
set in the environment is left alone.

```bash
scripts/build_linux.sh --deployment-build --backend cuda --cuda-arch native --ccache --target audiocpp_cli
```

Composite examples:

```bash
scripts/build_linux.sh --deployment-build --backend cuda --model-set full --target audiocpp_cli
scripts/build_linux.sh --deployment-build --backend cuda --model-set custom --models qwen3_tts,pocket_tts,qwen3_asr --target audiocpp_cli
scripts/build_linux.sh --deployment-build --backend cpu --model-set core --target audiocpp_cli
```

For portable CPU kernels on machines where native ISA flags are not suitable:

```bash
scripts/build_linux.sh --deployment-build --backend cuda --native-cpu OFF --target audiocpp_cli --target audiocpp_server
```

For native WebUI model downloads, enable the native model manager:

```bash
scripts/build_linux.sh --deployment-build --backend cuda --native-model-manager --target audiocpp_server
```

For direct CMake commands, see [docs/build/linux.md](docs/build/linux.md).
For the opt-in Rockchip NPU (RKNN) decoder path, see
[docs/build/rockchip-npu.md](docs/build/rockchip-npu.md).

</details>

<a id="windows-build"></a>
<details>
<summary><strong>Windows Build</strong></summary>

Use the Windows PowerShell build script:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\build_windows.ps1 -DeploymentBuild
```

Common presets:

```powershell
.\scripts\build_windows.ps1 -Preset windows-cuda-release -Target audiocpp_cli -DeploymentBuild
.\scripts\build_windows.ps1 -Preset windows-vulkan-release -Target audiocpp_cli -DeploymentBuild
.\scripts\build_windows.ps1 -Preset windows-cpu-release -Target audiocpp_cli -DeploymentBuild
.\scripts\build_windows.ps1 -Target audiocpp_server -Jobs 16 -DeploymentBuild
.\scripts\build_windows.ps1 -Preset windows-cuda-release -ModelSet custom -Models "qwen3_tts,pocket_tts,qwen3_asr" -Target audiocpp_cli -DeploymentBuild
```

From `cmd.exe`, use the wrapper:

```bat
scripts\build_windows.cmd -DeploymentBuild
```

For native WebUI model downloads, enable the native model manager:

```powershell
.\scripts\build_windows.ps1 -NativeModelManager -Target audiocpp_server -DeploymentBuild
```

For requirements, CPU profiles, CUDA packaging, and release zips, see [docs/build/windows.md](docs/build/windows.md).

</details>

<a id="macosmetal-build"></a>
<a id="macos-cpu-build"></a>
<a id="metal-build"></a>
<details>
<summary><strong>macOS/Metal Build</strong></summary>

#### CPU-only Build

Apple builds enable Metal by default. To build a CPU-only binary, disable Metal explicitly:

```bash
cmake -S . -B build/macos-cpu-release -DAUDIOCPP_DEPLOYMENT_BUILD=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DENGINE_ENABLE_CUDA=OFF \
  -DENGINE_ENABLE_VULKAN=OFF \
  -DENGINE_ENABLE_METAL=OFF \
  -DENGINE_ENABLE_OPENMP=OFF \
  -DGGML_OPENMP=OFF
cmake --build build/macos-cpu-release \
  --parallel "$(sysctl -n hw.logicalcpu)" \
  --target audiocpp_cli audiocpp_server audiocpp_gguf
```

Confirm that the resulting CLI sees the host CPU backend:

```bash
build/macos-cpu-release/bin/audiocpp_cli --list-devices
```

#### Metal Build

On macOS, use the Metal helper script to build against ggml's Metal backend:

```bash
scripts/build_metal.sh --deployment-build --target audiocpp_cli
```

The script configures `build/macos-metal-release` by default, enables `ENGINE_ENABLE_METAL=ON`, disables CUDA and Vulkan, embeds the Metal shader library, and builds static libraries plus the requested target.

Useful variants:

```bash
scripts/build_metal.sh --deployment-build --target audiocpp_server
scripts/build_metal.sh --deployment-build --build-type Release --archs arm64 --target audiocpp_cli
scripts/build_metal.sh --deployment-build --model-set custom --models qwen3_tts,pocket_tts --target audiocpp_cli
scripts/build_metal.sh --deployment-build --with-tests --target audio_dsp_test
scripts/build_metal.sh --deployment-build --openmp auto --target audiocpp_cli
scripts/build_metal.sh --deployment-build --native-cpu OFF --target audiocpp_cli
```

The built CLI is written to:

```bash
build/macos-metal-release/bin/audiocpp_cli
```

</details>

<a id="hiprocm-build"></a>
<details>
<summary><strong>HIP/ROCm Build</strong></summary>

On Linux and Windows, HIP builds compile ggml's CUDA backend sources as HIP code for AMD GPUs. `ENGINE_ENABLE_HIP` and `ENGINE_ENABLE_CUDA` are mutually exclusive — configure with exactly one of them.

Linux (the helper script auto-detects ROCm via `ROCM_PATH`/`HIP_PATH`/hipconfig and local GPU targets via `amdgpu-arch`, falling back to `rocminfo`; pass `--gpu-targets` to build for other architectures, or when no AMD GPU is visible, e.g. in a VM or container):

```bash
scripts/build_linux.sh --deployment-build --backend hip --target audiocpp_cli --target audiocpp_server
scripts/build_linux.sh --deployment-build --backend hip --gpu-targets "gfx1100;gfx1103" --target audiocpp_cli
```

Direct CMake:

```bash
cmake -S . -B build_hip -DAUDIOCPP_DEPLOYMENT_BUILD=ON \
  -DENGINE_ENABLE_HIP=ON \
  -DGPU_TARGETS=gfx1151 \
  -DCMAKE_C_COMPILER="$(hipconfig -l)/clang" \
  -DCMAKE_CXX_COMPILER="$(hipconfig -l)/clang++" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build_hip -j$(nproc)
```

Windows (the helper script auto-detects ROCm, GPU targets, cmake, and ninja):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_windows_hip.ps1 -DeploymentBuild
```

Run with `--backend hip` (`rocm` is accepted as an alias). For GPU target selection, hipBLASLt GEMM notes, iGPU tuning, and known limitations, see [docs/build/HIP.md](docs/build/HIP.md).

</details>

<a id="webgpu-build"></a>
<details>
<summary><strong>WebGPU Build</strong></summary>

Native WebGPU builds use Dawn. Enable the backend explicitly and point CMake to the directory containing `DawnConfig.cmake`:

```bash
cmake -S . -B build/debug -DAUDIOCPP_DEPLOYMENT_BUILD=ON \
  -DCMAKE_BUILD_TYPE=Debug \
  -DENGINE_ENABLE_WEBGPU=ON \
  -DDawn_DIR=/path/to/dawn/lib/cmake/Dawn
cmake --build build/debug --target audiocpp_cli -j 8
```

Run with `--backend webgpu`. Browser builds use Emscripten to run the C++ CLI and load GGUF models inside a Web Worker, with playable/downloadable outputs. They require a browser with WebGPU, `shader-f16`, and JSPI support.

For native and browser build commands, WASM32/WASM64 memory limits, and Kokoro/eSpeak setup, see [docs/build/webgpu.md](docs/build/webgpu.md).

</details>

<a id="sycl-build"></a>
<details>
<summary><strong>SYCL Build (Intel GPUs)</strong></summary>

SYCL builds use the Intel oneAPI DPC++ compiler. Load the oneAPI environment, then enable the backend:

```bash
source /opt/intel/oneapi/setvars.sh
cmake -S . -B build/sycl -G Ninja -DAUDIOCPP_DEPLOYMENT_BUILD=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
  -DENGINE_ENABLE_SYCL=ON
cmake --build build/sycl --target audiocpp_cli -j 8
```

Run with `--backend sycl`. For requirements and device selection, see [docs/build/sycl.md](docs/build/sycl.md).

</details>

<a id="nix-nixos-build"></a>
<details>
<summary><strong>Nix / NixOS Build</strong></summary>

For Nix and NixOS builds, see the [build guide](docs/build/nixos.md).

</details>

<a id="server-frontend-modules"></a>
<details>
<summary><strong>Server Frontend Modules</strong></summary>

Optional server adapters are built from the `external/audio.cpp-server-frontends`
submodule. They are separate from the embedded WebUI. From the repository root,
fetch the package (using HTTPS here so no GitHub SSH key is required):

```bash
git -c 'url.https://github.com/.insteadOf=git@github.com:' submodule update --init external/audio.cpp-server-frontends
```

For example, build a server with audio decoding and MP3 encoding adapters:

```bash
cmake -S . -B build/debug -DAUDIOCPP_DEPLOYMENT_BUILD=ON \
  -DCMAKE_BUILD_TYPE=Debug \
  -DAUDIOCPP_BUILD_SERVER_FRONTENDS=ON \
  -DAUDIOCPP_SERVER_FRONTENDS_DIR=external/audio.cpp-server-frontends \
  -DAUDIOCPP_SERVER_FRONTEND_MODULES="audio_decode;mp3_encode"
cmake --build build/debug --target audiocpp_server --parallel 8
```

The example uses the default backend settings of a fresh build directory; add
the backend flags from the platform build instructions when needed. Module-specific
dependencies and available adapters are documented in the
[frontend package](https://github.com/0xShug0/audio.cpp-server-frontends).
See the [server guide](app/server/README.md) for configuration and usage.

</details>

<a id="build-options"></a>
<details>
<summary><strong>Build Options</strong></summary>

| Option | Meaning | Default |
|---|---|---|
| `ENGINE_ENABLE_CUDA` | Enable the ggml CUDA backend. Required for `--backend cuda`. | `OFF` |
| `ENGINE_ENABLE_HIP` | Enable the ggml HIP backend (AMD GPUs). Required for `--backend hip`; mutually exclusive with `ENGINE_ENABLE_CUDA`. | `OFF` |
| `ENGINE_ENABLE_VULKAN` | Enable the ggml Vulkan backend. Required for `--backend vulkan`. | `OFF` |
| `ENGINE_ENABLE_METAL` | Enable the ggml Metal backend. Required for `--backend metal`. | `OFF` on most platforms, `ON` on Apple |
| `ENGINE_ENABLE_SYCL` | Enable the ggml SYCL backend (Intel GPUs, oneAPI DPC++ compiler). Required for `--backend sycl`. | `OFF` |
| `ENGINE_ENABLE_LLAMAFILE` | Enable llamafile SGEMM support in ggml CPU builds. | `ON` |
| `ENGINE_ENABLE_CUDA_GRAPHS` | Enable ggml CUDA graphs support when CUDA is enabled. | `ON` |
| `ENGINE_ENABLE_NATIVE_CPU` | Build ggml CPU kernels with native host ISA flags such as `-march=native`. Disable this for portable CPU kernels or toolchains that reject generated CPU instructions. | `ON` |
| `ENGINE_ENABLE_OPENMP` | Enable OpenMP for host-side parallel work. | `ON` |
| `ENGINE_BUILD_EXAMPLES` | Build example binaries. | `OFF` |
| `AUDIOCPP_BUILD_SERVER_FRONTENDS` | Enable optional in-process server frontend adapters, separate from the embedded WebUI. | `OFF` |
| `AUDIOCPP_SERVER_FRONTEND_MODULES` | Semicolon-separated adapter modules to build. Requires `AUDIOCPP_BUILD_SERVER_FRONTENDS=ON` and an external frontend package. | empty |
| `AUDIOCPP_SERVER_FRONTENDS_DIR` | External frontend package directory containing `server_frontends.cmake`, which registers the requested modules. | empty |
| `ENGINE_BUILD_TESTS` | Build framework unit tests. | `OFF` |
| `ENGINE_BUILD_EXTENDED_TESTS` | Build extended non-model tests and probes, such as server/app/package-manager checks and backend graph tests. | `OFF` |
| `ENGINE_BUILD_MODEL_TESTS` | Build model-specific tests and probes. Other test options do not enable them. | `OFF` |
| `AUDIOCPP_BUILD_NATIVE_MODEL_MANAGER` | Build the standalone native model manager and enable server-side WebUI downloads/install management. This opt-in feature builds the HTTP/TLS dependency. | `OFF` |
| `AUDIOCPP_USE_SYSTEM_OPENSSL` | Use system OpenSSL instead of bundled BoringSSL when native model management is enabled. | `OFF` |
| `AUDIOCPP_DEPLOYMENT_BUILD` | Compile package specs into CLI/server binaries for standalone GGUF and package-spec fallback loading. Script builds expose this as `--deployment-build` on Linux/macOS and `-DeploymentBuild` on Windows. | `OFF` |
| Native model manager script flag | Build scripts expose `AUDIOCPP_BUILD_NATIVE_MODEL_MANAGER` as `--native-model-manager` on Linux/macOS and `-NativeModelManager` on Windows. `--system-openssl` / `-SystemOpenSsl` and `--boringssl-archive` / `-BoringSslArchive` configure its TLS backend. | disabled |
| `AUDIOCPP_MODEL_SET` | Model composite to build: `full`, `core`, or `custom`. Script builds expose this as `--model-set` on Linux/macOS and `-ModelSet` on Windows. | `full` |
| `AUDIOCPP_MODELS` | Comma or semicolon separated model target names when `AUDIOCPP_MODEL_SET=custom`, such as `qwen3_tts,pocket_tts,qwen3_asr`. Script builds expose this as `--models` on Linux/macOS and `-Models` on Windows. | empty |

</details>

## Usage

> [!IMPORTANT]
> Please read your model's documentation: open the [model-docs index](docs/usage.md#model-docs), choose your task category, then find your model. Also read the dedicated [CLI usage guide](docs/usage.md) and [server guide](app/server/README.md). The examples below are quick starts; model requirements, supported options, and setup details vary.

### CLI

The main CLI binary is:

```bash
build/bin/audiocpp_cli
```

High-level command shape:

```bash
audiocpp_cli --task <task> --model <path> --family <family> [--backend <backend>] [--mode <mode>] [options]
```

> **Always specify `--family` for model commands, including model-specific help.** Treat it as required; omission is supported only for backward compatibility. Automatic loader discovery without it can substantially slow startup and `--model ... --help`.

Core selectors:

- `--task vad|asr|diar|sep|gen|tts|clon|vc|s2s|align|vdes|spk|svc|midi|wake|cls|turn`
- `--model <path>`
- `--family <name>` explicitly selects the model family
- `--backend cpu|cuda|vulkan|metal|best`
- `--mode offline|streaming`; streaming is available for models whose docs list streaming support

Common interface options:

- `--load-option key=value` passes model-load options, such as PocketTTS language selection
- `--session-option key=value` passes session/runtime options, such as backend-specific weight controls
- `--request-option key=value` passes per-request model options
- `--config <id>` selects a discovered config asset
- `--weight <id>` selects a discovered weight asset
- `--device <n>` selects the backend device by index
- `--device-name <name>` selects the backend device by ggml name (e.g. `CUDA0`, `Vulkan1`) or unique description substring (mutually exclusive with `--device`)
- `--threads <n>` sets backend and OpenMP worker threads

CLI options can also be loaded from a YAML file with `--config-file`. Use the option name
without its leading dashes; scalar values map to one option, sequences repeat an option, and
boolean values enable/disable valueless flags. For scalar options supplied in both places, the
command-line value takes precedence:

```yaml
task: tts
family: pocket_tts
model: /path/to/model
backend: cuda
text: "Hello from YAML"
voice-id: alba
request-option:
  - temperature=0.7
metrics: true
do-sample: false
```

```bash
build/bin/audiocpp_cli --config-file run.yaml --text "CLI text overrides YAML"
```

Examples:

Text-to-speech:

```bash
build/bin/audiocpp_cli \
  --task tts \
  --family pocket_tts \
  --model /path/to/model \
  --backend cuda \
  --text "audio.cpp is running PocketTTS locally." \
  --voice-ref assets/resources/sample.wav \
  --out build/out/pocket_tts.wav
```

PocketTTS with another language and a built-in voice:

```bash
build/bin/audiocpp_cli \
  --task tts \
  --family pocket_tts \
  --model /path/to/models/pocket-tts \
  --backend cuda \
  --load-option language=spanish \
  --text "Hola, esta es una prueba corta de Pocket TTS." \
  --voice-id alba \
  --out build/out/pocket_tts_spanish.wav
```

ASR:

```bash
build/bin/audiocpp_cli \
  --task asr \
  --family qwen3_asr \
  --model /path/to/model \
  --backend cuda \
  --audio assets/resources/sample_16k.wav
```

Voice conversion:

```bash
build/bin/audiocpp_cli \
  --task vc \
  --family seed_vc \
  --model /path/to/model \
  --backend cuda \
  --audio assets/resources/a.wav \
  --voice-ref assets/resources/b.wav \
  --out build/out/seed_vc.wav
```

Useful CLI features:

- `--help` with `--task` shows task-oriented help
- `--help` with `--model <path>` and `--family <family>` shows model-owned request, session, and load options
- `--inspect` prints discovered configs, weights, and capabilities
- `--list-loaders` prints registered model families (`--json` for the machine-readable contract)
- `--list-devices` prints backend devices and the `--backend`/`--device` values that select them (`--json` adds [PCI ids and free/total memory](docs/usage.md#listing-devices))
- `python tools/model_manager_v2.py list --json` prints installable packages from `model_specs/*.json`
- `--batch-text-file <txt>` runs one offline request per non-empty line
- `--batch-text-dir <dir>` runs one offline request per `.txt`, `.md`, or `.json` file, normalizing each file as one paragraph
- `--batch-audio-dir <dir>` runs one offline request per `.wav`
- `--audio-chunk-mode auto` lets ASR/alignment models choose their safe long-audio policy; expert users can override with `fixed`, `vad`, or `none` where supported
- `--request-sequence <json>` runs a multi-request offline session
- `--batch-merge-audio none|concat` controls batch audio merge behavior
- `--batch-manifest-out <json>` writes a batch output manifest
- `--metrics` prints compact offline wall time, audio duration, RTF, realtime speed, sample rate, and channel metrics
- Use `--request-sequence <json> --metrics` for per-request metrics from one long-lived offline session
- `--pipeline <json>` runs a workflow instead of a raw task
- `--list-pipelines` prints registered workflows
- `--workflow-input key=value` overrides pipeline inputs
- `--recipe <name>` runs a built-in multi-model composition without a workflow file; see [Built-in recipes](docs/recipes.md)
- `--log` streams framework logs to stdout
- `--log-file <path>` streams framework logs to a file in real time
- `--segments-out`, `--turns-out`, and `--words-out` write structured JSON outputs
- `--vad-chunks-out` writes offline VAD-based chunk windows; tune them with `--vad-chunk-max-seconds`, `--vad-chunk-merge-gap-seconds`, and `--vad-chunk-padding-seconds`


### Server

The server binary is:

```bash
build/bin/audiocpp_server
```

Build:

```bash
cmake --build build -j$(nproc) --target audiocpp_server
```

Create a config file with your own model paths:

```bash
cat > server.json <<'JSON'
{
  "host": "127.0.0.1",
  "port": 8080,
  "backend": "cuda",
  "device": 0,
  "threads": 4,
  "lazy_load": true,
  "models": [
    {
      "id": "pocket-tts",
      "family": "pocket_tts",
      "path": "/path/to/models/pocket-tts",
      "task": "tts",
      "mode": "offline",
      "load_options": {
        "language": "english"
      },
      "session_options": {
        "language": "english"
      }
    },
    {
      "id": "qwen3-asr",
      "family": "qwen3_asr",
      "path": "/path/to/models/Qwen3-ASR-0.6B",
      "task": "asr",
      "mode": "offline"
    }
  ]
}
JSON
```

Set `"lazy_load": true` to register configured model ids at startup while loading each model only on first use. Use per-model `"lazy": true` or `"lazy": false` to override that default.

Set top-level `"backend"` to `"cuda"`, `"cpu"`, `"vulkan"`, `"metal"`, or `"hip"`. CUDA is the optimized path for audio.cpp; CPU, Vulkan, Metal, and HIP are intended for portability and testing when the binary is built with that backend, but performance and model coverage may be lower.

> [!WARNING]
> Lazy loading does not unload models after a request. Once a model is first used, the server keeps that model and session in memory for reuse until the server exits, unless `max_loaded_models` limits residency.

Set top-level `"max_loaded_models"` (or start with `--max-loaded-models <n>`) to bound how many models stay resident in memory at once: loading one more past the limit first unloads the least recently used idle model, and `1` enforces a single loaded model at a time. The default `0` keeps every used model in memory. See [app/server/README.md](app/server/README.md) for details.

Start:

```bash
build/bin/audiocpp_server --config server.json
```

The server exposes:

- `GET /health`
- `GET /v1/models`
- `POST /v1/audio/speech`
- `POST /v1/audio/transcriptions`
- `POST /v1/audio/transcriptions/details`
- `POST /v1/audio/alignments`
- `POST /v1/tasks/run`
- `POST /v1/tasks/batch`

More server examples are in [app/server/README.md](app/server/README.md).


<details>
<summary>Experimental pipelines</summary>

Pipelines are an experimental JSON workflow feature for chaining multiple model and audio-processing steps behind one CLI command. A pipeline can define default inputs, let users override them with `--workflow-input key=value`, split long media into model-sized chunks, merge text or audio outputs back together, write intermediate artifacts under `--out-dir`, and copy the declared `final_audio` to `--out`.

This is the higher-level layer for production-style audio jobs: redubbing, batch cleanup, long-form narration, voice conversion, source-separation workflows, transcription-plus-alignment, and future workflows that combine translation, diarization, denoise, enhancement, or review steps as those model surfaces are wired into the framework.

For batch voice cloning, [verify speaker similarity](docs/models/speaker_encoders.md#batch-voice-cloning) and pass only accepted clips to later steps.

To reuse one offline session across steps, give the first step a literal `session_id` and set its model, task and session settings there. Later steps with that ID supply their own requests and outputs. For example, these two steps load the ASR model once.

```json
{
  "steps": [
    {"id":"first", "type":"model", "session_id":"asr", "family":"qwen3_asr", "model":"asr.gguf", "task":"asr",
     "request":{"audio":"first.wav"}, "text_out":"${out_dir}/first.txt"},
    {"id":"second", "type":"model", "session_id":"asr",
     "request":{"audio":"second.wav"}, "text_out":"${out_dir}/second.txt"}
  ]
}
```

A session stays resident through intervening steps and is released after its last use in that run. Both `model` and `chunked_model` can reuse it, including with `foreach`. Declare the session before a `chunked_model` loop. Omit `session_id` when steps need independent model state.

Use a step's `inputs` map to pass results directly from an earlier single `model` step. For example, an ASR step can use `"inputs":{"audio":"clone.audio"}` alongside `"request":{"language":"en"}`. Supply each input only once.

| Destination | Source |
| --- | --- |
| `model` audio or voice_ref | `clone.audio` or a named output such as `separate.outputs.vocals` |
| `model` artifacts | `encode.artifacts` (all artifacts) |
| `format_subtitles` words | `transcribe.words` (requests timestamps automatically) |

A referenced producer skips automatic file output unless you specify `audio_out` or `out_dir`. Explicit `text_out` and `words_out` still work. Results remain in memory until the last consuming step finishes. Use `${step.text}` for text and the existing path references for file-based steps.

**Bounded batches**

Set `"batch_size": 4` at the top level of a pipeline JSON file to process up to four inputs through consecutive linked `foreach` steps before starting the next group. Omit the field or set it to zero to finish each step across all inputs before moving on.

Items run sequentially in input order. Steps sharing a named model session run in separate groups. A step that needs a completed count, report or whole batch waits for its producer to finish. The manifest reports totals across all groups. The cap limits work in progress. Input discovery, reports, batches needed by later branches and files on disk can still scale with the full input set. Model sessions stay loaded across groups, which can increase peak VRAM when several models share a GPU.

**Adding a pipeline or step type**

Compose existing steps in a JSON file and pass it to `--pipeline`. New pipelines require no C++ registration.

For a new built-in step type, make two changes in [workflow.cpp](app/workflow/workflow.cpp).

1. Implement `void handle_example(const engine::io::json::Value & step, WorkflowContext & context)` inside `namespace handlers`. Read the step's parameters there.
2. Add `{"example", {handle_example}}` to `builtin_step_handlers` and rebuild. JSON steps can now use `"type": "example"`.

[WorkflowHandler](app/workflow/workflow.h) accepts these fields in order. Only `run` is required.

| Field | When to use it |
| --- | --- |
| `run` | Execute the step. The runner calls it once per item for `foreach` by default. |
| `plan` | Validate raw parameters or plan shared resources before any step runs. |
| `produces_result` | Allow later steps to reference a single result. If `context.outputs` contains the step ID, store the result in that entry. |
| `handles_foreach` | Take control of iteration or reject it. By default the runner calls `run` once for the whole step. |
| `finish` | Run once after the step succeeds and last-use inputs are released. Use RAII for resources that must also be released on failure. |
| `supports_slices` | For handlers that own iteration, allow one `run` per group. Use `context.slice_state(local)` for per-step state and `context.last_slice` to finalize reports. |

**When to use `plan`**

The runner calls each step's optional `plan` callback once in JSON order, before it expands workflow inputs or executes any step. Use it to check the raw configuration or count shared resources. Leave checks that need expanded values or earlier results to `run`.

For example, if three steps share a `session_id`, their `plan` callbacks count three uses and reject conflicting session settings. The first `run` loads the model and creates the session. Each successful step's `finish` subtracts one use. The third releases the session. A `foreach` step counts as one use regardless of its item count.

The included same-language speech redub pipeline transcribes long speech in chunks with Qwen3 ASR, merges the transcript, then regenerates the speech in a target reference voice with Qwen3 TTS. The default test input `assets/resources/speech.wav` is about 418 seconds long and was generated from an 8,091-character speech text, so it exercises long-audio split and merge behavior rather than a short one-shot request:

```bash
build/bin/audiocpp_cli \
  --pipeline assets/pipeline/speech_redub.json \
  --backend cuda \
  --out-dir build/out/speech_redub_pipeline \
  --out build/out/speech_redub_pipeline.wav
```

Override the source speech or target voice without editing the JSON:

```bash
build/bin/audiocpp_cli \
  --pipeline assets/pipeline/speech_redub.json \
  --backend cuda \
  --workflow-input source_audio=/path/to/speech.wav \
  --workflow-input target_voice=/path/to/voice.wav \
  --workflow-input language=English \
  --out-dir build/out/speech_redub_pipeline \
  --out build/out/speech_redub_pipeline.wav
```

</details>

<details>
<summary>Tests</summary>

The repository includes both framework-level parity validation and app-level end-to-end path checks. At a high level, the flow is:

<p align="center">
  <img src="assets/figure/parity_test_flow.png" alt="Parity test flow" width="720" />
</p>

The `tests/` tree contains framework and model component checks, including comparisons against independent Python references.

The pre-cleanup tests, tools and fixtures are preserved in the backup tag [`checkpoint/before-tests-cleanup`](https://github.com/0xShug0/audio.cpp/tree/checkpoint/before-tests-cleanup), including the removed warmbench system and its original instructions.

The main app-facing test tooling under `tools/` is `tools/audiocpp_cli/run_audiocpp_cli_path_tests.py`. It drives `audiocpp_cli` through cataloged offline and streaming cases, verifies expected outputs such as audio or JSON artifacts, and is useful for checking real user-facing request paths rather than just lower-level model components. Streaming coverage is model-specific and applies to models documented with streaming support.

The Python-reference side of these tests usually requires more time-consuming setup than the C++ path because different models rely on different Python reference repos and dependency stacks. In practice, the framework-side tooling is fast to iterate on once models are installed, while Python parity runs often need extra environment preparation before they are ready.

</details>

## Projects

Last update: 2026-09-23

Have a project using audio.cpp? Submit a PR or let me know, and I’ll be happy to add it here.
- [Ebook2Audiobook](https://github.com/DrewThomasson/ebook2audiobook): Generate audiobooks from e-books, 50+ TTS engines with voice cloning and 1696+ languages!
- [AIRI Audio Server](https://github.com/dasilva333/airi-audio-server): A lightweight, zero-Python Node.js microservice wrapper providing OpenAI-compatible `/v1/audio/speech` (with real-time SSE streaming), `/v1/audio/transcriptions` (Citrinet/Whisper), dynamic voice catalog discovery, and serialized GPU queueing for `audio.cpp`.
- [Project AIRI](https://github.com/moeru-ai/airi): An open-source, next-generation AI companion and desktop frontend featuring interactive Voice Studio curation, zero-shot voice cloning dropzones, and real-time audio pipeline integration powered by `airi-audio-server` and `audio.cpp`.
- [TranscrIA](https://github.com/Martossien/transcria) is a self-hosted meeting transcription platform with diarization and local LLM correction. audio.cpp is integrated as a first-class STT engine in the product.
- [Pocket TTS Browser Engine](https://github.com/jjmlovesgit/pocket-tts-browser-engine) uses audio.cpp to bring fully local PocketTTS voices into Chrome and Edge through the browser TTS API.
- [GuideAnts](https://github.com/Elumenotion/GuideAnts) uses audio.cpp as the default local AI stack path for basic ASR and TTS, with planned reusable skills for audio.cpp scenarios and model configurations.
- [audio.cpp-webui](https://github.com/kigner/audio.cpp-webui) provides a full-task Python/Gradio WebUI for audio.cpp, focused on browser-based model downloads and common TTS, ASR, voice conversion, diarization, music, and audio workflows.
- [audio.cpp-hub](https://github.com/IIIIIllllIIIIIlllll/audio.cpp-hub) is a Web GUI for audio.cpp that packages model-oriented workflows around the native runtime.
- [Delusion](https://github.com/BrokenSource/Delusion) provide Pythonic, strongly typed wrapper classes around audio.cpp usage, including model download/cache helpers and typed request surfaces.
- [AudioCppTray](https://github.com/spicchio72/AudioCppTray) is a Windows tray management tool for `audiocpp_server.exe`, with start/stop/restart controls, notifications, log viewing, log rotation, and server configuration shortcuts.
- [AudioCpp.NET](https://github.com/dongfangzhizhu/AudioCpp.NET) provides .NET 10 bindings for audio.cpp behind a small versioned C ABI shim, shipped as managed, CPU runtime, and CUDA runtime NuGet packages for Windows and Linux.
- [yovoice](https://github.com/leemysw/yovoice) is a desktop voiceover app for macOS and Windows, built on audio.cpp with support for local text-to-speech, voice cloning, and emotion control.
- [AudioCpp-Bindings](https://github.com/christopherthompson81/AudioCpp-Bindings) provides .NET bindings over the C ABI merged in #530, an Avalonia desktop app for Linux, macOS and Windows that mirrors the web UI's seven workflows and model manager (with its interface strings imported from the web UI's own language files, so the two read alike in English, Italian, Polish, Russian and Simplified Chinese), and a C# reimplementation of the HTTP API that an existing client can be pointed at unchanged.
- [Remiqora](https://github.com/inikolax/remiqora) is an open-source (MIT) local music studio for Windows, macOS and Linux that runs YuE2-3B on audio.cpp's native server (plus MuScriptor for audio-to-MIDI) next to ACE-Step 1.5, swapping the two engines on a single GPU. It adds one-click Demucs stem splitting, a browser multitrack editor with an effects rack and WAV/MP3 export, and a LoRA training UI.
- [tts-audiobook-tool](https://github.com/zeropointnine/tts-audiobook-tool) is an audiobook creation app focused on high-quality output. It supports multiple TTS models using local generation or via audio.cpp, with voice cloning, speech-to-text verification, and automatic retries for reliable long-form narration.
- [ComeCut](https://github.com/juntaosun/ComeCut) A Lightweight Video Editor. Free for the web, desktop, and more, with features inspired by editors like CapCut..  
- [OpenDub](https://github.com/estebanstifli/OpenDub) is an open-source desktop video dubbing studio for Windows, Linux, and macOS. It uses audio.cpp for dialogue separation, transcription, alignment, speaker diarization, and IndexTTS2.5 speech generation, with editable segments, voice and emotion references, synchronized playback, and video/audio export.
- [pyVideoTrans](https://github.com/jianchang512/pyvideotrans): A one-stop video translation and dubbing tool that integrates audio.cpp as one of its built-in dubbing options.
- [LocalText2Voice](https://github.com/estebanstifli/LocalText2Voice) is a free, open-source desktop app for long-form audiobooks, podcasts and narrated videos. Features include multi-voice scripts, voice cloning and design, emotion controls, segment editing and regeneration, optional Whisper verification, M4B/MP3 export, subtitles, music mixing, a Video Storyboard beta and MCP automation.
- [Woogles-TV](https://github.com/jgbrwn/woogles-tv) is an open-source (AGPL) crossword board game for the living room: the board shows on a TV (Android TV, Chromecast or any browser) while each player's tiles stay private on their phone. It runs audio.cpp's server with Pocket TTS in Docker as an optional announcer voice, streaming moves, scores and word definitions to the TV with a choice of 15 voices.
- [TTS Audio Suite](https://github.com/diodiogod/TTS-Audio-Suite) brings audio.cpp models to ComfyUI for text-to-speech, SRT-to-speech, transcription, and voice conversion.
- [explorOS](https://exploros.techpique.com) is a free puzzle game about a command-line operating system that never existed: every machine is generated from a seed, with its own invented language to work out, solo or in a crew. Each machine speaks in its own cloned voice with Pocket TTS on audio.cpp, in the browser through audio.cpp's Emscripten build in a web worker (WebGPU, or a WASM SIMD CPU build), and in the desktop terminal app (Linux, macOS, Windows) through audio.cpp's CLI, cross-compiled for six targets.
- [Knovum](https://github.com/madebyzan/knovum) is a local-first desktop knowledge base for macOS and Windows (MIT) that links audio.cpp through a vendored C ABI for Qwen3-ASR transcription, forced alignment, voice cloning and stem separation, so a cited answer can jump back to the exact second of a recording.
- [Pandrator](https://github.com/lukaszliniewicz/Pandrator) is a free, open-source (MIT) app for Windows and Linux for making audiobooks from books and documents, and for subtitling, translating and dubbing videos. It installs audio.cpp and uses it for speech and voice cloning, Qwen3 transcription and alignment, vocal separation, sound effects and music. AI assistants can run it through MCP.

For supported precisions, memory-saving options and performance presets, see each model’s usage guide and the [GGUF guide](docs/gguf.md).

Historical measurements are preserved in the [initial-release performance report](docs/reports/initial_release_performance.md).

## Notes

- The repo supports multiple backends, but backend and model coverage are model-dependent.
- GGUF is a container, not a universal architecture adapter. Existing llama.cpp or
  whisper.cpp GGUF files are not automatically compatible unless their tensor names and
  model metadata are mapped to the audio.cpp family implementation.
- `Build_xcframework.sh` is outdated; Metal and Apple XCFramework packaging still need to be retested after the framework refactor.
