"""Text features about HOW something is said, not only what it is about.

The sentence embedding in embed_segments.py mostly captures the topic. Here we
add, per segment (clips and unclipped stretches), from the source transcript:

  hook        (384,)  embedding of the first HOOK_WORDS words (the first ~3 s decide if people stay)
  ending      (384,)  embedding of the last HOOK_WORDS words (punchline / clear ending?)
  traits      (T,)    zero-shot scores 0..1 for each statement in TRAITS, on the whole text
  hook_traits (H,)    zero-shot scores for HOOK_TRAITS, on the hook only
  lexical     (L,)    simple word counts per 100 words: "you", "I", negations, absolutes, numbers, ...

Zero-shot = an NLI model judges "does this text entail: <trait>?" without any
training on our data. Punctuation is ignored on purpose: some transcripts are
YouTube captions without punctuation, others Whisper with punctuation.

Saved to text_features/{segment_id}.npz.
Usage: python text_features.py [SEGMENT_ID ...]   (no ids: every clip and unclipped segment without features)
"""
import csv
import re
import sys
from pathlib import Path

import numpy as np

from embed_segments import source_text

HERE = Path(__file__).parent
OUT = HERE / "text_features"
HOOK_WORDS = 15
NLI_MODEL = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"
TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TEMPLATE = "This text {}."
TRAITS = [
    "expresses a strong or controversial opinion",
    "contains an argument or disagreement between people",
    "is funny",
    "is emotional",
    "tells a personal story",
    "gives practical advice",
    "reveals a surprising fact",
    "criticizes a person or group",
    "is small talk or rambling",
    "ends with a clear conclusion",
]
HOOK_TRAITS = [
    "makes a bold claim",
    "asks a question",
    "creates curiosity",
    "is a complete thought",
]
LEXICAL = {
    "you": r"\byou\b|\byour\b",
    "i": r"\bi\b|\bme\b|\bmy\b",
    "we": r"\bwe\b|\bour\b",
    "negation": r"\bnot\b|\bno\b|\bnever\b|n't\b",
    "absolute": r"\balways\b|\bnever\b|\beveryone\b|\bnobody\b|\beverything\b|\bnothing\b",
    "number": r"\b\d+\b|\bhundred\b|\bthousand\b|\bmillion\b|\bbillion\b|\bpercent\b",
    "swear": r"\bfuck\w*|\bshit\w*|\bdamn\b|\bhell\b|\bbitch\w*|\bass\b",
    "question_word": r"\bwhy\b|\bhow\b|\bwhat\b|\bwho\b",
    "filler": r"\bum+\b|\buh+\b|\blike\b|\byou know\b|\bi mean\b",
    "laugh": r"\blaugh\w*|\bhaha\w*",
}
_m = {}


def models():
    if not _m:
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers import pipeline
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        _m["nli"] = pipeline("zero-shot-classification", model=NLI_MODEL, device=dev)
        _m["emb"] = SentenceTransformer(TEXT_MODEL, device=dev)
    return _m


def clean(text):
    text = re.sub(r"\[[^\]]*\]|>>", " ", text)          # [Music], speaker arrows
    return re.sub(r"\s+", " ", text).strip()


def zero_shot(text, labels):
    r = models()["nli"](text or " ", labels, hypothesis_template=TEMPLATE, multi_label=True, truncation=True)
    score = dict(zip(r["labels"], r["scores"]))
    return np.array([score[l] for l in labels], dtype=np.float32)


def lexical(text):
    low, n = text.lower(), max(len(text.split()), 1)
    return np.array([len(re.findall(p, low)) / n * 100 for p in LEXICAL.values()], dtype=np.float32)


def features(text):
    words = clean(text).split()
    full, hook, end = " ".join(words), " ".join(words[:HOOK_WORDS]), " ".join(words[-HOOK_WORDS:])
    emb = models()["emb"].encode([hook or " ", end or " "], normalize_embeddings=True)
    return {"hook": emb[0], "ending": emb[1], "traits": zero_shot(full, TRAITS),
            "hook_traits": zero_shot(hook, HOOK_TRAITS), "lexical": lexical(full)}


def segments():
    for r in csv.DictReader(open(HERE / "shorts_dataset.csv")):
        if r["pure_clip"] == "yes" and r["start_sec"]:
            yield r["short_id"], r["source_video_id"], float(r["start_sec"]), float(r["end_sec"])
    for r in csv.DictReader(open(HERE / "negatives.csv")):
        yield r["segment_id"], r["source_video_id"], float(r["start_sec"]), float(r["end_sec"])


def main(ids):
    OUT.mkdir(exist_ok=True)
    todo = [s for s in segments() if (s[0] in ids if ids else not (OUT / f"{s[0]}.npz").exists())]
    for i, (sid, src, a, b) in enumerate(todo, 1):
        f = features(source_text(src, a, b))
        np.savez(OUT / f"{sid}.npz", **f)
        if i % 25 == 0 or ids:
            top = sorted(zip(TRAITS, f["traits"]), key=lambda t: -t[1])[:3]
            print(f"{i}/{len(todo)} {sid} " + ", ".join(f"{t[:25]}={s:.2f}" for t, s in top), flush=True)


if __name__ == "__main__":
    main(set(sys.argv[1:]))
