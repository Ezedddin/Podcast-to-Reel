"""Run your fine-tuned LLM (route B) locally on the Mac with MLX, on any episode.

Exactly the steps of the Colab notebook + eval_finetune.py:
  transcript -> 15-min chunks (build_chunked_set.chunks, same prompt as in training)
  -> the model answers per chunk (greedy, no thinking, max 1024 tokens)
  -> moments of all chunks merged (eval_finetune.model_moments)
Result: {"model", "moments": [...]} - the format pick_clips.choose(mode="llm") takes.

Models: models/{name}-mlx/ made by prepare_local_llm.py. Answers are cached in
llm_local/{name}/{video_id}.json; for the 20 test episodes the answers generated
in Colab (llm_chunks/picks/{name}/) are used, so the web app shows exactly what
was evaluated.

Usage: python local_llm.py VIDEO_ID_OR_URL qwen3.5-4b
"""
import json
import sys
import time
from pathlib import Path

import build_chunked_set as bcs
import suggest_clips as sc

HERE = Path(__file__).parent
CACHE = HERE / "llm_local"
_models = {}
PREFILL = 512  # prompt tokens per step; mlx_lm's default 2048 peaks ~2 GB higher on a 7k-token chunk


def available():
    """Names of the local models that are ready (models/{name}-mlx)."""
    return sorted(p.name[:-4] for p in (HERE / "models").glob("*-mlx") if (p / "config.json").exists())


def load(name):
    if name not in _models:
        from mlx_lm import load as mlx_load
        _models.clear()  # one model in memory at a time (16 GB Mac)
        _models[name] = mlx_load(str(HERE / "models" / f"{name}-mlx"))
    return _models[name]


def unload():
    """Give the memory back (model ~2.4 GB for the 4B, plus MLX's buffer cache); loading again takes seconds."""
    import gc
    import mlx.core as mx
    _models.clear()
    gc.collect()
    mx.clear_cache()


def cached(vid, name):
    for p in (CACHE / name / f"{vid}.json", HERE / "llm_chunks" / "picks" / name / f"{vid}.json"):
        if p.exists():
            return json.loads(p.read_text())
    return None


def pick(vid, name, status=print):
    """{"model", "moments"} for this episode, from cache or by running the model."""
    hit = cached(vid, name)
    if hit:
        return hit
    from mlx_lm import generate
    from eval_finetune import model_moments

    snips = sc.transcript(vid)
    parts = bcs.chunks(snips)
    status(f"{name} laden")
    model, tok = load(name)
    lines, t0 = [], time.time()
    for i, (a, b, part) in enumerate(parts, 1):
        left = "" if i == 1 else f", nog ~{(time.time() - t0) / (i - 1) * (len(parts) - i + 1) / 60:.0f} min"
        status(f"{name} leest stuk {i} van {len(parts)}{left}")
        prompt = tok.apply_chat_template(bcs.prompt(part), add_generation_prompt=True, tokenize=False,
                                         enable_thinking=False)
        text = generate(model, tok, prompt, max_tokens=1024, prefill_step_size=PREFILL)
        lines.append({"video_id": vid, "chunk_start": a, "chunk_end": b, "output": text})
    moms, bad = model_moments(lines)
    data = {"model": f"fine-tuned {name} (lokaal, MLX)", "problems": bad, "answers": lines,
            "moments": [{**m, "rank": i} for i, m in enumerate(moms, 1)]}
    (CACHE / name).mkdir(parents=True, exist_ok=True)
    (CACHE / name / f"{vid}.json").write_text(json.dumps(data, indent=1, ensure_ascii=False))
    return data


if __name__ == "__main__":
    import pick_clips as pc
    d = pick(pc.video_id(sys.argv[1]), sys.argv[2])
    print(json.dumps(d["moments"][:10], indent=1, ensure_ascii=False))
