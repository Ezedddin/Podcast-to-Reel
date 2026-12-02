"""Turn the SOURCE moment of each clip into numbers a model can learn from.

We embed the original stretch of the podcast/debate/interview (start_sec to
end_sec in the source video), not the edited Short: the reel-making algorithm
has to pick moments from raw episodes, so it must learn what a good *moment*
looks/sounds/reads like. Edit style (captions, crop, cuts) is measured
separately by visual_check.py and only used as a control.

Per clip, saved to embeddings/{short_id}.npz:
  image_frames  (N, 512)  CLIP embedding of 1 frame per second   -> faces, emotion, gestures, setting
  image_mean    (512,)    average over the moment
  audio         (512,)    CLAP embedding (mean over 10 s windows) -> tone, laughter, raised voices
  text          (384,)    sentence embedding of what is said in the source
  stats         dict      rms_mean, rms_std (loudness), words_per_sec, duration

Usage: python embed_segments.py [SHORT_ID ...]   (no ids: every pure clip without an embedding yet)
       python embed_segments.py --negatives     (unclipped stretches from negatives.csv)
"""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
DATASET = HERE / "shorts_dataset.csv"
OUT = HERE / "embeddings"
FRAME_FPS = 1
IMAGE_MODEL = "openai/clip-vit-base-patch32"
AUDIO_MODEL = "laion/clap-htsat-unfused"
TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_models = {}


def models():
    if not _models:
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers import ClapModel, ClapProcessor, CLIPModel, CLIPProcessor
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        _models.update(
            dev=dev, torch=torch,
            clip=CLIPModel.from_pretrained(IMAGE_MODEL).to(dev).eval(), clip_p=CLIPProcessor.from_pretrained(IMAGE_MODEL),
            clap=ClapModel.from_pretrained(AUDIO_MODEL).to(dev).eval(), clap_p=ClapProcessor.from_pretrained(AUDIO_MODEL),
            text=SentenceTransformer(TEXT_MODEL, device=dev))
    return _models


def _vec(out):
    """transformers >= 5 returns an output object instead of a tensor."""
    return out if hasattr(out, "norm") else out.pooler_output


def download_segment(vid, start, end, folder):
    from source_cache import cut
    return cut(vid, start, end, f"{folder}/{vid}_{int(start)}.mp4")


def video_frames(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    native = cap.get(cv2.CAP_PROP_FPS) or 30
    step, out, i = max(int(round(native / FRAME_FPS)), 1), [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        i += 1
    return out


def source_text(source_id, start, end):
    for p in (HERE / "transcripts" / f"{source_id}.json", HERE / "transcripts" / "whisper" / f"{source_id}.json"):
        if p.exists():
            snips = json.loads(p.read_text())
            return " ".join(s["text"].replace("\n", " ") for s in snips
                            if s["start"] + s["duration"] > start and s["start"] < end)
    return ""


def embed(row, keep_dir=None):
    m = models()
    torch = m["torch"]
    import librosa
    start, end = float(row["start_sec"]), float(row["end_sec"])
    with tempfile.TemporaryDirectory() as tmp:
        tmp = keep_dir or tmp
        clip = download_segment(row["source_video_id"], start, end, tmp)
        frames = video_frames(clip)
        pcm = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(clip), "-vn", "-ac", "1", "-ar", "48000",
                              "-f", "f32le", "-"], capture_output=True, check=True).stdout
        audio = np.frombuffer(pcm, dtype=np.float32).copy()
    with torch.no_grad():
        img = []
        for i in range(0, len(frames), 32):
            inp = m["clip_p"](images=frames[i:i + 32], return_tensors="pt").to(m["dev"])
            img.append(torch.nn.functional.normalize(_vec(m["clip"].get_image_features(**inp)), dim=-1).cpu().numpy())
        img = np.concatenate(img)
        windows = [audio[i:i + 480000] for i in range(0, max(len(audio), 1), 480000)]  # 10 s windows
        windows = [w for w in windows if len(w) > 48000] or [audio]
        inp = m["clap_p"](audio=windows, sampling_rate=48000, return_tensors="pt").to(m["dev"])
        aud = torch.nn.functional.normalize(_vec(m["clap"].get_audio_features(**inp)), dim=-1).mean(0).cpu().numpy()
    text = source_text(row["source_video_id"], start, end)
    txt = m["text"].encode(text or " ", normalize_embeddings=True)
    rms = librosa.feature.rms(y=audio)[0]
    stats = {"rms_mean": float(rms.mean()), "rms_std": float(rms.std()),
             "words_per_sec": round(len(text.split()) / max(end - start, 1), 2), "duration": round(end - start, 1)}
    OUT.mkdir(exist_ok=True)
    np.savez(OUT / f"{row['short_id']}.npz", image_frames=img, image_mean=img.mean(0), audio=aud, text=txt,
             stats=json.dumps(stats))
    return {"frames": len(img), "audio_sec": round(len(audio) / 48000, 1), "text_words": len(text.split()), **stats}


def main(ids, negatives=False):
    if negatives:   # unclipped stretches from sample_negatives.py, saved as embeddings/neg_*.npz
        rows = [dict(r, short_id=r["segment_id"], pure_clip="yes") for r in csv.DictReader(open(HERE / "negatives.csv"))]
    else:
        rows = list(csv.DictReader(open(DATASET)))
    todo = [r for r in rows if r["short_id"] in ids] if ids else \
           [r for r in rows if r["pure_clip"] == "yes" and r.get("start_sec") and not (OUT / f"{r['short_id']}.npz").exists()]
    for i, r in enumerate(todo, 1):
        try:
            info = embed(r)
        except Exception as e:
            print(f"{i}/{len(todo)} {r['short_id']} failed: {type(e).__name__}: {str(e)[:120]}", flush=True)
            continue
        print(f"{i}/{len(todo)} {r['short_id']} {json.dumps(info)}", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    main({a for a in args if a != "--negatives"}, negatives="--negatives" in args)
