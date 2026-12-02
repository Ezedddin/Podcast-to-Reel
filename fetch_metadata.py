"""Parse links.txt, fetch YouTube metadata for each Short, write shorts_dataset.csv.

Usage: python fetch_metadata.py   (needs: pip install yt-dlp)
"""
import csv
import datetime as dt
import json
import re
import sys
from pathlib import Path

import yt_dlp

HERE = Path(__file__).parent
ID_RE = re.compile(r"(?:youtu\.be/|shorts/|v=)([A-Za-z0-9_-]{11})")
COLUMNS = [
    "short_id", "source_video_id", "source_type", "label", "transcript",
    "start_sec", "end_sec", "views", "published_at", "views_checked_at",
    "thumbnail_url", "title", "channel", "duration_sec",
]


def parse_links(path):
    rows, source_id, source_type, label = [], None, None, None
    for line in path.read_text().splitlines():
        line = line.strip().lower() if not line.strip().startswith("http") else line.strip()
        if not line:
            continue
        head = line.rstrip(":")
        if head in ("podcast", "debate", "interview"):
            source_type, expect_source = head, True
            continue
        if head in ("good", "bad"):
            label = 1 if head == "good" else 0
            continue
        m = ID_RE.search(line)
        if not m:
            continue
        if "youtu.be/" in line:
            source_id = m.group(1)
        elif m.group(1) in {r["short_id"] for r in rows}:
            print(f"  duplicate skipped: {m.group(1)}", file=sys.stderr)
        else:
            rows.append({"short_id": m.group(1), "source_video_id": source_id,
                         "source_type": source_type, "label": label})
    return rows


def fetch(video_id, ydl):
    try:
        return ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
    except Exception as e:  # private/removed videos
        print(f"  ! {video_id}: {e}", file=sys.stderr)
        return None


def main():
    rows = parse_links(HERE / "links.txt")
    checked = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    opts = {"quiet": True, "no_warnings": True, "skip_download": True}
    sources = {}
    with yt_dlp.YoutubeDL(opts) as ydl:
        for r in rows:
            print("fetching", r["short_id"])
            info = fetch(r["short_id"], ydl) or {}
            up = info.get("upload_date")
            r.update(
                views=info.get("view_count"),
                published_at=f"{up[:4]}-{up[4:6]}-{up[6:]}" if up else None,
                views_checked_at=checked,
                thumbnail_url=f"https://i.ytimg.com/vi/{r['short_id']}/hqdefault.jpg",
                title=info.get("title"),
                channel=info.get("channel"),
                duration_sec=info.get("duration"),
                transcript="", start_sec="", end_sec="",
            )
        for sid in {r["source_video_id"] for r in rows}:
            print("fetching source", sid)
            info = fetch(sid, ydl) or {}
            sources[sid] = {"title": info.get("title"), "channel": info.get("channel"),
                            "duration_sec": info.get("duration"), "views": info.get("view_count")}

    with open(HERE / "shorts_dataset.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    (HERE / "sources.json").write_text(json.dumps(sources, indent=2, ensure_ascii=False))
    write_overview(rows, sources)
    print(f"wrote {len(rows)} rows")


def write_overview(rows, sources):
    out = ["# Shorts-overzicht", "", f"Views gemeten: {rows[0]['views_checked_at']}", ""]
    for sid in dict.fromkeys(r["source_video_id"] for r in rows):
        group = [r for r in rows if r["source_video_id"] == sid]
        src = sources.get(sid, {})
        out += [f"## {group[0]['source_type']}: {src.get('title')}",
                f"Bron: https://youtu.be/{sid} · {src.get('channel')}", ""]
        for lab, name in (("1", "good"), ("0", "bad"), ("", "geen label (tussen 10k en 100k views, of te nieuw)")):
            members = [r for r in group if str(r["label"]) == lab]
            if not members:
                continue
            out += [f"**{name}**", "", "| thumbnail | short_id | views | gepubliceerd | titel |",
                    "|---|---|---:|---|---|"]
            for r in sorted(members,
                            key=lambda r: -(r["views"] or 0)):
                title = (r["title"] or "").replace("|", "/")
                out.append(f"| ![]({r['thumbnail_url']}) | [{r['short_id']}](https://youtube.com/shorts/{r['short_id']}) "
                           f"| {f'{r['views']:,}'.replace(',', '.')} | {r['published_at']} | {title} |")
            out.append("")
    (HERE / "overview.md").write_text("\n".join(out))


if __name__ == "__main__":
    main()
