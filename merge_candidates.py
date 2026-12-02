"""Add the verified pure clips from candidate_shorts.csv to shorts_dataset.csv.

Only candidates with verified == "yes" are added (whole Short cut from the
source). For each one: fresh views / publish date / title from YouTube, the
transcript (YouTube captions or local Whisper), start/end in the source, and a
label based on views:

    label 1  = views >= GOOD_VIEWS           (what we want to make)
    label 0  = views <  BAD_VIEWS, and the Short is at least MIN_AGE_DAYS old
               (a brand-new Short has not had time to collect views yet)
    label "" = in between, or too new: kept for regression on log_views

log_views = log10(views + 1) is added to every row so the in-between Shorts can
still be used (predict how many views, or rank clips from the same source).

Usage: python merge_candidates.py     (needs: pip install yt-dlp)
"""
import csv
import datetime as dt
import json
import math
import time
from pathlib import Path

import yt_dlp

import fetch_metadata as fm

HERE = Path(__file__).parent
DATASET = HERE / "shorts_dataset.csv"
CANDIDATES = HERE / "candidate_shorts.csv"
GOOD_VIEWS = 100_000
BAD_VIEWS = 10_000
MIN_AGE_DAYS = 30
PAUSE = 2  # seconds between metadata requests


def label_for(views, published_at, today):
    if views is None:
        return ""
    if views >= GOOD_VIEWS:
        return "1"
    if views < BAD_VIEWS and published_at:
        age = (today - dt.date.fromisoformat(published_at)).days
        if age >= MIN_AGE_DAYS:
            return "0"
    return ""


def transcript_text(vid):
    for path in (HERE / "transcripts" / f"{vid}.json", HERE / "transcripts" / "whisper" / f"{vid}.json"):
        if path.exists():
            return " ".join(s["text"].replace("\n", " ") for s in json.loads(path.read_text()))
    return ""


def log_views(views):
    return "" if views in ("", None) else round(math.log10(int(views) + 1), 3)


def main():
    rows = list(csv.DictReader(open(DATASET)))
    fields = list(rows[0].keys())
    for extra in ("log_views", "transcript_by"):
        if extra not in fields:
            fields.append(extra)
    for r in rows:
        r["log_views"] = log_views(r["views"])
        r.setdefault("transcript_by", "youtube")
    known = {r["short_id"] for r in rows}

    cands = [c for c in csv.DictReader(open(CANDIDATES)) if c["verified"] == "yes" and c["short_id"] not in known]
    now = dt.datetime.now(dt.timezone.utc)
    checked, today = now.strftime("%Y-%m-%d %H:%M UTC"), now.date()
    sources = json.loads((HERE / "sources.json").read_text()) if (HERE / "sources.json").exists() else {}
    added = 0
    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "skip_download": True}) as ydl:
        for i, c in enumerate(cands, 1):
            info = fm.fetch(c["short_id"], ydl)
            time.sleep(PAUSE)
            if not info:
                print(f"{i}/{len(cands)} {c['short_id']} gone, skipped", flush=True)
                continue
            up = info.get("upload_date")
            published = f"{up[:4]}-{up[4:6]}-{up[6:]}" if up else ""
            views = info.get("view_count")
            segs = c.get("segments", "")
            rows.append({
                "short_id": c["short_id"], "source_video_id": c["source_video_id"],
                "source_type": c["source_type"],
                "label": label_for(views, published, today),
                "transcript": transcript_text(c["short_id"]),
                "start_sec": c["start_sec"], "end_sec": c["end_sec"],
                "views": views, "published_at": published, "views_checked_at": checked,
                "thumbnail_url": f"https://i.ytimg.com/vi/{c['short_id']}/hqdefault.jpg",
                "title": info.get("title"), "channel": info.get("channel"),
                "duration_sec": info.get("duration"),
                "match_coverage": c["match_coverage"], "segments": segs,
                "unmatched_sec": c["unmatched_sec"], "pure_clip": "yes",
                "note": "gemonteerd uit meerdere stukken; start/end = langste stuk" if ";" in segs else "",
                "log_views": log_views(views), "transcript_by": c.get("transcript_by") or "youtube",
            })
            sources.setdefault(c["source_video_id"], {"title": c["source_title"], "channel": c["source_channel"]})
            added += 1
            print(f"{i}/{len(cands)} {c['short_id']} {views} label={rows[-1]['label'] or '-'}", flush=True)

    with open(DATASET, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    (HERE / "sources.json").write_text(json.dumps(sources, indent=2, ensure_ascii=False))
    for r in rows:  # write_overview wants numbers
        r["views"] = int(r["views"]) if str(r["views"]).isdigit() else 0
    fm.write_overview(rows, sources)
    print(f"added {added} pure clips; dataset now {len(rows)} rows")


if __name__ == "__main__":
    main()
