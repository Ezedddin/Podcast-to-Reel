"""Check the visuals of pure-clip Shorts against their source video.

For each Short: downloads the Short (360p, video only) and only the matching
stretch of the source, samples frames and measures:

  visual_match      share of the Short's frames that are found in the source
                    (ORB keypoints + homography, so crops/zooms/captions still match).
                    Low = b-roll, memes, footage from other videos.
  source_area_shown how much of the source frame the Short shows (median).
                    ~1.0 = whole frame with bars, ~0.3 = tight vertical crop.
  crop_type         landscape / full_frame_bars / split_screen / crop
  has_captions      share of frames with burned-in text that matches the
                    spoken words (editor-added captions)
  cuts_per_min      hard cuts per minute (ffmpeg scene detection)

Usage: python visual_check.py               (all pure clips not yet checked)
       python visual_check.py SHORT_ID ...   (only these)
       (needs: pip install yt-dlp opencv-python-headless pytesseract; ffmpeg, tesseract)
"""
import csv
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytesseract

HERE = Path(__file__).parent
DATASET = HERE / "shorts_dataset.csv"
FPS = 2              # frames per second sampled from the Short
SRC_FPS = 2          # frames per second sampled from the source stretch
PAD = 10             # seconds of source before/after the matched stretch
MIN_INLIERS = 12     # homography inliers needed to call a frame "found in source"
ORB = cv2.ORB_create(nfeatures=1500)
FACES = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def download(vid, folder, section=None):
    if section:  # source: cut from the cached full episode (see source_cache.py)
        from source_cache import cut
        return cut(vid, section[0], section[1], f"{folder}/{vid}_src.mp4")
    out = f"{folder}/{vid}{'_src' if section else ''}.%(ext)s"
    cmd = [sys.executable, "-m", "yt_dlp", "-q", "--no-warnings", "-f", "bv*[height<=480]/bv*/b",
           "-S", "res:360,ext:mp4", "-o", out, f"https://www.youtube.com/watch?v={vid}"]
    if section:
        cmd[3:3] = ["--download-sections", f"*{section[0]}-{section[1]}", "--force-keyframes-at-cuts"]
    subprocess.run(cmd, check=True, capture_output=True, timeout=1800)
    return next(Path(folder).glob(f"{vid}{'_src' if section else ''}.*"))


def frames(path, fps):
    cap = cv2.VideoCapture(str(path))
    native = cap.get(cv2.CAP_PROP_FPS) or 30
    step, out, i = max(int(round(native / fps)), 1), [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            out.append((i / native, f))
        i += 1
    return out


def features(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return ORB.detectAndCompute(g, None)


def match_frame(feat, src_feats, src_shape):
    """Best source frame for this Short frame -> (inliers, share of source frame shown)."""
    kp, des = feat
    if des is None or len(kp) < 10:
        return 0, None
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    scored = []
    for j, (skp, sdes) in enumerate(src_feats):
        if sdes is None or len(skp) < 10:
            continue
        good = [m for m, n in (p for p in bf.knnMatch(des, sdes, k=2) if len(p) == 2) if m.distance < 0.75 * n.distance]
        scored.append((len(good), j, good))
    best_inliers, area = 0, None
    for _, j, good in sorted(scored, key=lambda s: -s[0])[:3]:   # verify the 3 best candidates
        if len(good) < MIN_INLIERS:
            continue
        a = np.float32([kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        b = np.float32([src_feats[j][0][m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(a, b, cv2.RANSAC, 5.0)
        inl = int(mask.sum()) if mask is not None else 0
        if H is not None and inl > best_inliers:
            best_inliers = inl
            area = shown_area(H, FRAME_SHAPE[0], src_shape)
    return best_inliers, area


FRAME_SHAPE = [None]


def shown_area(H, short_shape, src_shape):
    """Fraction of the source frame that the Short's frame covers."""
    h, w = short_shape[:2]
    corners = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), H)
    sh, sw = src_shape[:2]
    poly = corners.reshape(-1, 2)
    poly[:, 0] = poly[:, 0].clip(0, sw)
    poly[:, 1] = poly[:, 1].clip(0, sh)
    return round(float(cv2.contourArea(poly)) / (sw * sh), 2)


def crop_type(sample, area):
    h, w = sample.shape[:2]
    if w > h:
        return "landscape"
    g = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
    band = int(h * 0.15)
    sharp = lambda x: cv2.Laplacian(x, cv2.CV_64F).var()
    middle = sharp(g[int(h * .35):int(h * .65)])
    if area and area > 0.8:
        return "full_frame_bars"
    faces = FACES.detectMultiScale(g, 1.2, 6, minSize=(w // 8, w // 8))
    if len(faces) >= 2 and len({int(y > h / 2) for _, y, _, _ in faces}) == 2:
        return "split_screen"
    if sharp(g[:band]) < middle * 0.1 and sharp(g[-band:]) < middle * 0.1:
        return "full_frame_bars"
    return "crop"


def caption_share(fr, transcript):
    words = set(re.findall(r"[a-z']{3,}", transcript.lower()))
    hits = 0
    for _, f in fr:
        # Short captions are bright (white, pastel or saturated colour) with a dark
        # outline: keep only bright pixels, upscaled, so OCR does not read the
        # background. Two masks, because one never catches every caption style.
        big = cv2.resize(f, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        hsv = cv2.cvtColor(big, cv2.COLOR_BGR2HSV)
        masks = ((hsv[..., 2] > 200) & ((hsv[..., 1] < 60) | (hsv[..., 1] > 150)),   # white or vivid colour
                 hsv[..., 2] > 170)                                                  # any bright text
        txt = " ".join(pytesseract.image_to_string(255 - m.astype("uint8") * 255, config="--psm 11") for m in masks)
        found = set(re.findall(r"[a-z']{3,}", txt.lower()))
        common = found & words   # captions often show 1-3 words: one long word or two short ones is enough
        if len(common) >= 2 or any(len(w) >= 5 for w in common):
            hits += 1
    return round(hits / max(len(fr), 1), 2)


def cuts_per_min(path, duration):
    p = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path), "-vf", "select='gt(scene,0.35)',showinfo",
                        "-f", "null", "-"], capture_output=True, text=True)
    cuts = p.stderr.count("pts_time:")
    return round(cuts / max(duration, 1) * 60, 1)


def check(row, keep_dir=None):
    vid = row["short_id"]
    segs = [tuple(map(float, s.split("-"))) for s in (row["segments"] or f"{row['start_sec']}-{row['end_sec']}").split(";")]
    lo, hi = min(a for a, _ in segs), max(b for _, b in segs)
    if hi - lo > 600:           # segments far apart: only fetch the main one
        lo, hi = float(row["start_sec"]), float(row["end_sec"])
    with tempfile.TemporaryDirectory() as tmp:
        tmp = keep_dir or tmp
        short = download(vid, tmp)
        src = download(row["source_video_id"], tmp, (max(lo - PAD, 0), hi + PAD))
        sfr = frames(short, FPS)
        cfr = frames(src, SRC_FPS)
        src_feats = [features(f) for _, f in cfr]
        FRAME_SHAPE[0] = sfr[0][1].shape
        per_frame, areas = [], []
        for t, f in sfr:
            if f.std() < 12:          # black / blank frame: ignore
                continue
            inl, area = match_frame(features(f), src_feats, cfr[0][1].shape)
            per_frame.append((t, inl >= MIN_INLIERS))
            if area:
                areas.append(area)
        area = float(np.median(areas)) if areas else None
        duration = sfr[-1][0] if sfr else 0
        result = {
            "visual_match": round(sum(ok for _, ok in per_frame) / max(len(per_frame), 1), 2),
            "unmatched_frames_at": [round(t, 1) for t, ok in per_frame if not ok],
            "source_area_shown": round(area, 2) if area else "",
            "crop_type": crop_type(sfr[len(sfr) // 2][1], area),
            "has_captions": caption_share(sfr[::FPS], row["transcript"]),   # 1 frame per second
            "cuts_per_min": cuts_per_min(short, duration),
        }
    return result


COLS = ["visual_match", "source_area_shown", "crop_type", "has_captions", "cuts_per_min"]


def main(ids):
    """No ids: check every pure clip in the dataset that has no visual_match yet
    and write the columns back (progress is saved after every Short)."""
    rows = list(csv.DictReader(open(DATASET)))
    fields = list(rows[0].keys()) + [c for c in COLS if c not in rows[0]]
    todo = [r for r in rows if (r["short_id"] in ids) if ids] or \
           [r for r in rows if r["pure_clip"] == "yes" and r.get("start_sec") and not r.get("visual_match")]
    for i, r in enumerate(todo, 1):
        try:
            res = check(r)
        except Exception as e:  # removed video, download error, ...
            print(f"{i}/{len(todo)} {r['short_id']} failed: {type(e).__name__}", flush=True)
            continue
        r.update({c: res[c] for c in COLS})
        print(f"{i}/{len(todo)} {r['short_id']} {json.dumps(res)}", flush=True)
        with open(DATASET, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, restval="")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1:])
