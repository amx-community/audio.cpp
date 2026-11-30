#!/usr/bin/env python3
"""Convert an official GigaAM v3, Multilingual, v4 or Multilingual-v2 ASR snapshot to GGUF."""

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path


VARIANTS = (
    "v3_ctc", "v3_rnnt", "v3_e2e_ctc", "v3_e2e_rnnt",
    "multilingual_ctc", "multilingual_large_ctc",
)


ZAPFORMER_STACK_KEYS = (
    "encoder_dim", "num_encoder_layers", "num_heads", "query_head_dim", "value_head_dim",
    "feedforward_multiple", "conv_params",
)


def zapformer_values(encoder, key, count=None):
    """The checkpoint's _zap_tuple: "a,b,c", a scalar or a list; a single value repeats `count` times."""
    if key not in encoder:
        raise ValueError(f"Zapformer encoder config has no {key}")
    value = encoder[key]
    if isinstance(value, str):
        values = [int(item) for item in value.split(",")]
    elif isinstance(value, int):
        values = [value]
    else:
        values = [int(item) for item in value]
    if count is not None and len(values) == 1:
        values *= count
    if count is not None and len(values) != count:
        raise ValueError(f"Zapformer encoder option {key} has {len(values)} values, expected {count}")
    return values


def normalize_zapformer_encoder(encoder):
    """Rewrite the per-stack encoder settings as integer arrays with one value per stack."""
    stacks = zapformer_values(encoder, "downsampling_factor")
    out = {
        "downsampling_factor": stacks,
        "frontend_channels": zapformer_values(encoder, "frontend_channels", 3),
    }
    for key in ZAPFORMER_STACK_KEYS:
        if key != "query_head_dim" or encoder.get(key) is not None:
            out[key] = zapformer_values(encoder, key, len(stacks))
    if "query_head_dim" not in out:
        out["query_head_dim"] = [d // h for d, h in zip(out["encoder_dim"], out["num_heads"])]
    encoder.update(out)


# Every tensor of a Zapformer checkpoint the runtime loads (rope_bank tables are rebuilt at load time instead):
# GigaAM-v4 (rnnt and ctc revisions) and Multilingual-v2 with its language conditioning.
ZAPFORMER_TENSOR = re.compile(
    r"encoder\.encoder_embed\.(conv[123]|convnext\.(depthwise_conv|pointwise_conv[12])|out)\.(weight|bias)"
    r"|encoder\.encoder\.encoders\.\d+\.(input_scale|residual_scales|proj\.weight)"
    r"|encoder\.encoder\.encoders\.\d+\.layers\.\d+\.("
    r"(feed_forward[12]\.(in|out)_proj|self_attn\.(qk_in_proj|vg_in_proj|out_proj)"
    r"|conv_module\.(in_proj|out_proj|depthwise_conv))\.(weight|bias)"
    r"|norm\.weight|self_attn\.in_norm\.weight|conv_module\.weighted_mean\.weights)"
    r"|encoder\.encoder\.(encoders\.\d+\.)?rope_bank\.tables\.[A-Za-z0-9_]+\.(cos|sin)"
    r"|encoder\.encoder\.out_norm\.(eps|scale)"
    r"|encoder\.language_film\.projections\.\d+\.(weight|bias)|language_fusion\.kernel\.\d+\.(weight|bias)"
    r"|language_embedding\.weight"
    r"|heads\.(e2e|raw)\.(decoder\.(embed\.weight|lstm\.(weight|bias)_(ih|hh)_l0)"
    r"|joint\.(enc|pred|joint_net\.\d+)\.(weight|bias)|decoder_layers\.0\.(weight|bias))"
    r"|preprocessor\.featurizer\.\d+\.(mel_scale\.fb|spectrogram\.window)")


def convert_zapformer(args, cfg):
    """Convert dual-head Zapformer snapshots: GigaAM-v4 (rnnt or ctc revision) and Multilingual-v2 (RNN-T).

    Stages tensors without running model code: drops the "model." prefix and the RoPE tables, stores scalars as [1],
    adds "<stack>.proj.weight_t" (the transposed OrthogonalLinear used by the stack bypass) and embeds the config, with
    the per-stack encoder settings as integer arrays, and both SentencePiece tokenizers (the ctc revision has
    character vocabularies in its config instead).
    """
    import numpy as np
    from safetensors.numpy import load_file, save_file

    if not cfg.get("encoder", {}).get("_target_", "").endswith("ZapformerEncoder") or "heads" not in cfg:
        raise ValueError("Expected a GigaAM dual-head Zapformer ASR snapshot")
    kinds = {head["_target_"].rsplit(".", 1)[-1] for head in cfg["heads"].values()}
    if kinds not in ({"RNNTHead"}, {"CTCHead"}):
        raise ValueError(f"Expected all RNN-T or all CTC heads, got {sorted(kinds)}")
    normalize_zapformer_encoder(cfg["encoder"])

    state = load_file(str(args.source / "model.safetensors"))
    unknown = sorted(name for name in state if not ZAPFORMER_TENSOR.fullmatch(name.removeprefix("model.")))
    if unknown:
        # a part of the model the runtime does not implement would be ignored silently
        raise ValueError(f"Zapformer checkpoint has {len(unknown)} tensors the runtime does not use: {unknown[:8]}")
    tensors = {}
    for name, value in state.items():
        name = name.removeprefix("model.")
        if ".rope_bank." in name:  # the runtime builds the same tables (F16 values) at load time
            continue
        if value.ndim == 0:
            value = value.reshape(1)
        tensors[name] = np.ascontiguousarray(value)
    for name in list(tensors):
        if name.endswith(".proj.weight") and name.startswith("encoder.encoder.encoders."):
            tensors[name + "_t"] = np.ascontiguousarray(tensors[name].T)
    if args.type == "f32":
        tensors = {k: v.astype(np.float32) for k, v in tensors.items()}

    args.staging_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.staging_dir / "model.safetensors"))
    tokenizers = []
    for name, decoding in cfg["decodings"].items():
        if not decoding.get("model_path"):  # CTC heads: vocabulary in the config
            continue
        file = Path(decoding["model_path"]).name
        decoding["model_path"] = file
        tokenizers.append(file)
        shutil.copyfile(args.source / file, args.staging_dir / file)
    (args.staging_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(args.converter.resolve()),
        "--input", str(args.staging_dir / "model.safetensors"),
        "--output", str(args.output), "--type", "orig" if args.type == "f32" else args.type,
        "--family", "gigaam_asr", "--model-spec", str(args.spec),
        "--root", str(args.staging_dir),
        "--sidecar", f"{args.staging_dir / 'config.json'}=config.json",
    ]
    if args.type in ("f16", "q8_0"):
        command += ["--keep-type", "preprocessor.*=f32", "--keep-type", "language_embedding.*=f32",
                    "--keep-type", "language_fusion.*=f32"]
        for name, tensor in tensors.items():
            if tensor.ndim == 1:
                command += ["--keep-type", f"{name}*=f32"]
    if args.type == "q8_0":
        # Quantize only the encoder matrices; the frontend convolutions, depthwise kernels and heads stay as stored.
        command += ["--keep-type", "encoder.encoder_embed.conv*=orig", "--keep-type", "*depthwise_conv*=orig",
                    "--keep-type", "heads.*=orig"]
    for file in tokenizers:
        command += ["--sidecar", f"{args.staging_dir / file}={file}"]
    if args.overwrite:
        command += ["--overwrite"]
    if args.command_out:
        args.command_out.write_text("\n".join(command) + "\n")
        print(f"Staged Zapformer {cfg.get('model_name')}: {len(tensors)} tensors; command in {args.command_out}")
        return
    subprocess.run(command, check=True)
    print(f"Converted Zapformer {cfg.get('model_name')}: {len(tensors)} tensors, storage={args.type}")


def convert_vad(args):
    """GigaAM's long-form VAD (vad.safetensors + vad_config.json next to a GigaAM-v4 or Multilingual-v2 snapshot): a
    small v3-style rotary Conformer with a one-class CTC head that scores speech every 40 ms. Tensors are stored as
    they are (F32)."""
    from safetensors.numpy import load_file, save_file

    cfg = json.loads((args.source / "vad_config.json").read_text())
    if cfg.get("model_name") != "vad":
        raise ValueError("Expected GigaAM's vad_config.json (model_name vad)")
    tensors = load_file(str(args.source / "vad.safetensors"))
    args.staging_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.staging_dir / "model.safetensors"))
    (args.staging_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(args.converter.resolve()),
        "--input", str(args.staging_dir / "model.safetensors"),
        "--output", str(args.output), "--type", "orig",
        "--family", "gigaam_asr", "--model-spec", str(args.spec),
        "--root", str(args.staging_dir),
        "--sidecar", f"{args.staging_dir / 'config.json'}=config.json",
    ]
    if args.overwrite:
        command += ["--overwrite"]
    if args.command_out:
        args.command_out.write_text("\n".join(command) + "\n")
        print(f"Staged GigaAM VAD: {len(tensors)} tensors; command in {args.command_out}")
        return
    subprocess.run(command, check=True)
    print(f"Converted GigaAM VAD: {len(tensors)} tensors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local Hugging Face model snapshot")
    parser.add_argument("output", type=Path)
    parser.add_argument("--staging-dir", required=True, type=Path)
    parser.add_argument("--converter", type=Path, default=Path("build/debug/bin/audiocpp_gguf"))
    parser.add_argument("--spec", type=Path, default=Path("model_specs/gigaam_asr.json"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--type", choices=["orig", "f16", "f32", "q8_0"], default="orig",
                        help="Original precision, F16 weights with F32 frontend and normalization, "
                             "F32 or Q8_0 encoder matrices (Zapformer only)")
    parser.add_argument("--vad", action="store_true",
                        help="Convert the snapshot's long-form VAD (vad.safetensors, vad_config.json) instead of the ASR model")
    parser.add_argument("--command-out", type=Path,
                        help="Zapformer only: stage, then write the audiocpp_gguf command (one argument per line) here")
    args = parser.parse_args()
    if args.vad:
        convert_vad(args)
        return

    raw_config = json.loads((args.source / "config.json").read_text())["cfg"]
    if raw_config.get("encoder", {}).get("_target_", "").endswith("ZapformerEncoder"):
        convert_zapformer(args, raw_config)
        return
    if args.type not in ("orig", "f16"):
        raise ValueError("--type f32 and q8_0 require Zapformer checkpoints")
    config = raw_config["model"]["cfg"]
    variant = config["model_name"]
    if variant not in VARIANTS:
        raise ValueError(f"Unsupported ASR variant: {variant}")
    import torch
    from safetensors.torch import save_file

    original = torch.load(args.source / "pytorch_model.bin", map_location="cpu", weights_only=True)
    state = {name.removeprefix("model."): value for name, value in original.items()}
    if not any(name.startswith("head.") for name in state):
        raise ValueError("Expected a fine-tuned ASR checkpoint, not an SSL encoder")
    uses_sentencepiece = bool(config["decoding"].get("model_path"))
    args.staging_dir.mkdir(parents=True, exist_ok=True)
    tensors = {name: value.detach().cpu().contiguous().clone() for name, value in state.items()}
    save_file(tensors, args.staging_dir / "model.safetensors")
    config["decoding"]["model_path"] = "tokenizer.model" if uses_sentencepiece else None
    (args.staging_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    if uses_sentencepiece:
        shutil.copyfile(args.source / "tokenizer.model", args.staging_dir / "tokenizer.model")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(args.converter.resolve()),
        "--input", str(args.staging_dir / "model.safetensors"),
        "--output", str(args.output), "--type", args.type,
        "--family", "gigaam_asr", "--model-spec", str(args.spec),
        "--root", str(args.staging_dir),
        "--sidecar", f"{args.staging_dir / 'config.json'}=config.json",
    ]
    if args.type == "f16":
        command += ["--keep-type", "preprocessor.*=f32"]
        for name, tensor in tensors.items():
            if tensor.ndim == 1:
                command += ["--keep-type", f"{name}*=f32"]
    if uses_sentencepiece:
        command += ["--sidecar", f"{args.staging_dir / 'tokenizer.model'}=tokenizer.model"]
    if args.overwrite:
        command += ["--overwrite"]
    subprocess.run(command, check=True)
    print(f"Converted {variant}: {len(tensors)} tensors, storage={args.type}")


if __name__ == "__main__":
    main()
