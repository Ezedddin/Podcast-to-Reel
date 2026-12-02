"""Turn a LoRA adapter from the Colab notebook into a fast local model for the Mac (MLX).

The notebook saves only the adapter (the small fine-tuned part). This script
  1. downloads the base model from Hugging Face (Qwen/Qwen3.5-2B or -4B),
  2. adds the adapter to the base weights: W + (alpha / r) * B @ A  (what
     PEFT's merge_and_unload does), in float32, then back to bfloat16,
  3. quantizes to 4 bit (as the base was during QLoRA training) and saves an
     MLX model in models/{name}-mlx/ (~1.3 GB for 2B, ~2.5 GB for 4B).

local_llm.py and the web app then use that folder; the Hugging Face download
can be deleted afterwards (huggingface-cli delete-cache).

Usage: python prepare_local_llm.py ADAPTER_DIR NAME [--bits 4]
  e.g. python prepare_local_llm.py models/qwen3.5-4b-adapter qwen3.5-4b
ADAPTER_DIR holds adapter_config.json + adapter_model.safetensors (from Drive:
runs/<run>/adapter). The base model is read from adapter_config.json.
"""
import argparse
import json
import shutil
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm.utils import load, quantize_model, save
from safetensors.numpy import load_file

HERE = Path(__file__).parent


def lora_deltas(adapter_dir):
    """{module path in the MLX model: (A, B)}; delta = scale * B @ A is computed later, one layer at a
    time while saving (all deltas of the 4B at once in float32 is ~9 GB, too much for 16 GB)."""
    cfg = json.loads((Path(adapter_dir) / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    f = Path(adapter_dir) / "adapter_model.safetensors"
    w = load_file(str(f)) if f.exists() else None
    if w is None:
        raise FileNotFoundError(f"{f} ontbreekt: download de hele adapter-map uit Drive")
    out = {}
    for k in w:
        if ".lora_A." not in k:
            continue
        a = w[k].astype(np.float32)                                  # (r, in), small
        b = w[k.replace(".lora_A.", ".lora_B.")].astype(np.float32)  # (out, r)
        path = k.split(".lora_A.")[0]
        # PEFT on the text-only model: base_model.model.model.layers.N...  ->  MLX: language_model.model.layers.N...
        path = path.removeprefix("base_model.model.")
        path = path.replace("model.language_model.", "model.", 1)
        out["language_model." + path] = (a, b)
    return cfg, scale, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adapter")
    ap.add_argument("name")
    ap.add_argument("--bits", type=int, default=4, help="0 = not quantized (bf16)")
    ap.add_argument("--base", help="base model (default: from adapter_config.json)")
    args = ap.parse_args()
    dst = HERE / "models" / f"{args.name}-mlx"
    if dst.exists():
        raise SystemExit(f"{dst} bestaat al; verwijder die map eerst als je opnieuw wilt omzetten")

    cfg, scale, deltas = lora_deltas(args.adapter)
    base = args.base or cfg["base_model_name_or_path"]
    print(f"basismodel {base}, adapter met {len(deltas)} lagen (r={cfg['r']}, alpha={cfg['lora_alpha']})", flush=True)
    model, tokenizer, config = load(base, return_config=True, lazy=True)

    params = dict(tree_flatten(model.parameters()))
    new, missing = [], []
    for path, (a, b) in deltas.items():
        k = path + ".weight"
        if k not in params and k.removeprefix("language_model.") in params:  # text-only models (Qwen2.5)
            k = k.removeprefix("language_model.")
        if k not in params:
            missing.append(k)
            continue
        w = params[k]
        if tuple(w.shape) != (b.shape[0], a.shape[1]):
            raise SystemExit(f"vorm klopt niet voor {k}: model {w.shape}, adapter {(b.shape[0], a.shape[1])}")
        # lazy: evaluated per layer when the model is saved
        new.append((k, (w.astype(mx.float32) + scale * (mx.array(b) @ mx.array(a))).astype(w.dtype)))
    if missing:
        raise SystemExit(f"{len(missing)} adapterlagen niet gevonden in het model, bv. {missing[:3]}")
    model.load_weights(new, strict=False)
    print(f"adapter toegevoegd aan {len(new)} gewichten", flush=True)

    if args.bits:
        model, config = quantize_model(model, config, 64, args.bits)
    save(dst, base, model, tokenizer, config)
    # the chat template from training (with the empty think block) travels with the model
    for f in ("chat_template.jinja",):
        if (Path(args.adapter) / f).exists():
            shutil.copy(Path(args.adapter) / f, dst / f)
    (dst / "finetune_info.json").write_text(json.dumps(
        {"base": base, "adapter": str(args.adapter), "bits": args.bits, "lora_r": cfg["r"],
         "lora_alpha": cfg["lora_alpha"]}, indent=1))
    print(f"klaar: {dst}")


if __name__ == "__main__":
    main()
