"""Re-check rejected candidates against other episodes they may be cut from.

find_candidates.py resolves ONE source video per name, but some guests appeared
more than once (Trump on Full Send several times, JD Vance twice on Rogan). A
Short cut from the other episode then fails verification. Here every rejected
candidate ("no" or "?") of a name in ALTERNATIVES is located in each alternative
episode; the best match wins. If that makes it a pure clip ("yes" / "check"),
the row gets the new source_video_id / source_title and the new match columns.

Short transcripts are already cached; only the alternative episodes are
transcribed (YouTube captions if cached, else local Whisper).

Usage: python recheck_sources.py
"""
import csv
import time

import fill_transcripts as ft
from verify_candidates import PATH, fetch

# interview name in candidate_shorts.csv -> [(video id, title), ...]
ALTERNATIVES = {
    "Full Send - Donald Trump": [
        ("S7BTdUaNQM8", "Full Send Podcast - Donald Trump (Kamala, Joe Rogan, Jimmy Kimmel)"),
        ("WRbRoQcO9os", "Full Send Podcast - Donald Trump (WW3, Putin, Joe Rogan)"),
        ("bJomPd9oj9I", "Full Send Podcast - Donald Trump (Kim Jong Un, WW3, Elon Musk)"),
    ],
    "JRE #2221 - JD Vance": [
        ("vtxyvD58eDg", "Joe Rogan Experience #2526 - JD Vance"),
    ],
}
CHANNEL = {"S7BTdUaNQM8": "FULL SEND PODCAST", "WRbRoQcO9os": "FULL SEND PODCAST",
           "bJomPd9oj9I": "FULL SEND PODCAST", "vtxyvD58eDg": "PowerfulJRE"}
RANK = {"yes": 2, "check": 1}


def main():
    rows = list(csv.DictReader(open(PATH)))
    fields = list(rows[0].keys())
    sources = {}
    for name, alts in ALTERNATIVES.items():
        for vid, _ in alts:
            if vid not in sources:
                sources[vid], how = fetch(vid)
                print("source", vid, how if sources[vid] else "NOT AVAILABLE", time.strftime("%H:%M"), flush=True)
    for i, r in enumerate(rows):
        if r["interview"] not in ALTERNATIVES or r["verified"] not in ("no", "?"):
            continue
        snips, _ = fetch(r["short_id"])
        if not snips:
            continue
        speech = snips[-1]["start"] + snips[-1]["duration"]
        best = None
        for vid, title in ALTERNATIVES[r["interview"]]:
            if not sources[vid]:
                continue
            res = ft.locate(snips, sources[vid])
            verdict = ft.pure_clip(res, speech) if res else "no"
            key = (RANK.get(verdict, 0), res["coverage"] if res else 0)
            if best is None or key > best[0]:
                best = (key, vid, title, res, verdict)
        if not best or best[4] not in RANK:
            print(f"{i:4} {r['short_id']} still no ({best[0][1] if best else '-'})", flush=True)
            continue
        _, vid, title, res, verdict = best
        r.update(source_video_id=vid, source_title=title, source_channel=CHANNEL[vid], verified=verdict,
                 match_coverage=res["coverage"], start_sec=res.get("start", ""), end_sec=res.get("end", ""),
                 segments=res.get("segments", ""), unmatched_sec=res.get("unmatched_sec", ""))
        print(f"{i:4} {r['short_id']} {verdict} in {vid} ({res['coverage']})", flush=True)
        with open(PATH, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
