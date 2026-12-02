"""Find candidate Shorts for long source videos (podcast / debate / interview).

For each source in SOURCES: resolve the full video (fixed id, or best long search
hit), search YouTube for Shorts about it, keep Shorts whose title matches the
filter, and append them to candidate_shorts.csv (verified = "" until
verify_candidates.py has checked they are 100% cut from the source).

The title filter is only a cheap pre-filter; verify_candidates.py decides.

Usage: python find_candidates.py            (needs: pip install yt-dlp)
"""
import csv
import json
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "candidate_shorts.csv"
YTDLP = [sys.executable, "-m", "yt_dlp"]
MAX_PER_SOURCE = 40  # keep top views + a spread of low-view Shorts (for "bad")
SHORT_FILTER = "EgIYAQ%253D%253D"  # search filter: under 4 minutes

# (source_type, name, full video id or search query, shorts search queries,
#  title filter: every group needs at least one word in the Short's title)
SOURCES = [
    # --- already in shorts_dataset.csv: look for more Shorts ---
    ("podcast", "DOAC - Mark Cuban", "6VTSAs4Rsck", ["mark cuban diary of a ceo"], [["cuban"]]),
    ("podcast", "DOAC - Matthew McConaughey", "QMzxNfX-uAg", ["matthew mcconaughey diary of a ceo"], [["mcconaughey"]]),
    ("podcast", "JRE #2195 - Andrew Huberman", "spq8UKib3Zw", ["joe rogan andrew huberman"], [["huberman"]]),
    ("debate", "Jubilee - Dean Withers vs 20 MAGA Women", "odBbDQj-GRs", ["dean withers jubilee maga women"], [["withers", "dean"]]),
    ("debate", "Jubilee - Mehdi Hasan vs 20 Conservatives", "2S-WJN3L5eo", ["mehdi hasan jubilee"], [["mehdi", "hasan"]]),
    ("interview", "Variety - Cillian Murphy & Margot Robbie", "MecVr3Bz4o0", ["cillian murphy margot robbie actors on actors"], [["cillian", "murphy"], ["margot", "robbie"]]),
    ("interview", "The Economist - Elon Musk", "XuoqKYxDHVc", ["elon musk economist interview"], [["musk", "elon"], ["economist"]]),
    # --- new podcasts ---
    ("podcast", "JRE #2219 - Donald Trump", "JRE #2219 Donald Trump", ["joe rogan donald trump podcast", "trump rogan podcast clip"], [["trump"]]),
    ("podcast", "JRE #2255 - Mark Zuckerberg", "JRE #2255 Mark Zuckerberg", ["joe rogan zuckerberg", "zuckerberg rogan podcast clip"], [["zuckerberg", "zuck", "mark"]]),
    ("podcast", "JRE #2404 - Elon Musk", "O4wBUysNe2k", ["joe rogan elon musk", "elon musk rogan podcast clip"], [["musk", "elon"]]),
    ("podcast", "JRE #2379 - Matthew McConaughey", "GqsA7DYn5BA", ["joe rogan matthew mcconaughey", "mcconaughey rogan clip"], [["mcconaughey"]]),
    ("podcast", "Theo Von - Donald Trump", "This Past Weekend Theo Von Donald Trump", ["theo von donald trump", "trump theo von podcast clip"], [["trump", "theo"]]),
    ("podcast", "Lex Fridman - Donald Trump", "Lex Fridman Podcast Donald Trump", ["lex fridman donald trump"], [["lex", "fridman"], ["trump"]]),
    ("podcast", "Impaulsive - Donald Trump", "xrFdHO7FH8w", ["impaulsive logan paul trump", "logan paul trump podcast clip"], [["trump"]]),
    ("podcast", "DOAC - Mel Robbins", "Diary of a CEO Mel Robbins full episode", ["mel robbins diary of a ceo", "mel robbins steven bartlett"], [["mel", "robbins"]]),
    # --- new debates ---
    ("debate", "Jubilee - Charlie Kirk vs 25 Liberal Students", "Jubilee Surrounded Charlie Kirk 25 liberal college students", ["charlie kirk jubilee surrounded"], [["kirk", "charlie"]]),
    ("debate", "Jubilee - Jordan Peterson vs 20 Atheists", "Jubilee Jordan Peterson vs 20 atheists", ["jordan peterson jubilee atheists"], [["peterson"]]),
    ("debate", "Jubilee - Sam Seder vs 20 Conservatives", "Js15xgK4LIE", ["sam seder jubilee"], [["seder"]]),
    ("debate", "Trump vs Harris - ABC debate 2024", "Trump Harris presidential debate ABC full 2024", ["trump harris debate"], [["debate"], ["trump", "harris", "kamala"]]),
    ("debate", "Trump vs Biden - CNN debate 2024", "qqG96G8YdcE", ["trump biden debate"], [["debate"], ["trump", "biden"]]),
    ("debate", "Vance vs Walz - VP debate 2024", "Vance Walz vice presidential debate full CBS", ["vance walz debate"], [["vance", "walz"]]),
    # --- round 2 (2026-11-19): more episodes that independent clip channels cut a lot ---
    ("podcast", "JRE #2254 - Mel Gibson", "Joe Rogan Experience #2254 Mel Gibson", ["joe rogan mel gibson", "mel gibson rogan clip"], [["gibson"]]),
    ("podcast", "JRE #2281 - Elon Musk", "Joe Rogan Experience #2281 Elon Musk", ["joe rogan elon musk 2281", "elon musk rogan october"], [["musk", "elon"]]),
    ("podcast", "JRE #1169 - Elon Musk", "Joe Rogan Experience #1169 Elon Musk", ["joe rogan elon musk 2018", "elon musk smokes rogan"], [["musk", "elon"]]),
    ("podcast", "JRE #2221 - JD Vance", "fRyyTAs1XY8", ["joe rogan jd vance", "jd vance rogan clip"], [["vance"]]),
    ("podcast", "JRE #1330 - Bernie Sanders", "Joe Rogan Experience #1330 Bernie Sanders", ["joe rogan bernie sanders"], [["bernie", "sanders"]]),
    ("podcast", "JRE #1139 - Jordan Peterson", "Joe Rogan Experience #1139 Jordan Peterson", ["joe rogan jordan peterson"], [["peterson"]]),
    ("podcast", "JRE - Kevin Hart", "Joe Rogan Experience Kevin Hart full episode", ["joe rogan kevin hart"], [["kevin", "hart"]]),
    ("podcast", "Theo Von - JD Vance", "This Past Weekend Theo Von JD Vance", ["theo von jd vance"], [["vance"]]),
    ("podcast", "Flagrant - Donald Trump", "Flagrant Andrew Schulz Donald Trump full episode", ["flagrant trump", "andrew schulz trump podcast"], [["trump"]]),
    ("podcast", "Full Send - Donald Trump", "Full Send Podcast Donald Trump full episode", ["full send podcast trump", "nelk trump podcast"], [["trump"]]),
    ("podcast", "Lex Fridman - Elon Musk", "Lex Fridman Podcast Elon Musk War AI Aliens Politics", ["lex fridman elon musk"], [["lex", "fridman"], ["musk", "elon"]]),
    ("podcast", "PBD Podcast - Andrew Tate", "PBD Podcast Andrew Tate full episode", ["pbd podcast andrew tate", "patrick bet david andrew tate"], [["tate"]]),
    ("podcast", "DOAC - Simon Sinek", "Diary of a CEO Simon Sinek full episode", ["simon sinek diary of a ceo", "simon sinek steven bartlett"], [["sinek"]]),
    ("podcast", "DOAC - Gary Vee", "ji_N6orURuw", ["gary vee diary of a ceo", "gary vaynerchuk steven bartlett"], [["gary", "vee", "vaynerchuk"]]),
    ("podcast", "Huberman Lab - David Goggins", "Huberman Lab David Goggins full episode", ["huberman goggins", "david goggins huberman podcast"], [["goggins"]]),
    # debates
    ("debate", "Charlie Kirk - Cambridge Union", "Charlie Kirk Cambridge Union full", ["charlie kirk cambridge union", "charlie kirk cambridge"], [["kirk", "charlie"], ["cambridge"]]),
    ("debate", "Jubilee - Ben Shapiro Surrounded", "Jubilee Surrounded Ben Shapiro", ["ben shapiro jubilee surrounded"], [["shapiro"]]),
    ("debate", "Jubilee - Destiny Surrounded", "Jubilee Surrounded Destiny", ["destiny jubilee surrounded"], [["destiny"]]),
    ("debate", "Jubilee - Piers Morgan Surrounded", "o_DByg8bjtw", ["piers morgan jubilee surrounded"], [["piers", "morgan"]]),
    # interviews
    ("interview", "Piers Morgan - Cristiano Ronaldo", "Piers Morgan Uncensored Cristiano Ronaldo full interview", ["ronaldo piers morgan interview"], [["ronaldo", "cristiano"]]),
    ("interview", "Piers Morgan - Kanye West", "Piers Morgan Kanye West full interview", ["kanye west piers morgan"], [["kanye", "ye"]]),
    ("interview", "Tucker Carlson - Andrew Tate", "Tucker Carlson Andrew Tate full interview", ["tucker carlson andrew tate"], [["tate"]]),
    ("interview", "Hot Ones - Gordon Ramsay", "Hot Ones Gordon Ramsay", ["gordon ramsay hot ones"], [["ramsay", "gordon"]]),
    ("interview", "Hot Ones - Kevin Hart", "Hot Ones Kevin Hart", ["kevin hart hot ones"], [["kevin", "hart"]]),
]


def ytdlp_json(args):
    out = subprocess.run([*YTDLP, "--flat-playlist", "-j", *args],
                         capture_output=True, text=True, timeout=240).stdout
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def resolve_full(spec):
    if len(spec) == 11 and " " not in spec:
        info = ytdlp_json([f"https://www.youtube.com/watch?v={spec}"])
        return info[0] if info else {"id": spec}
    hits = [v for v in ytdlp_json([f"ytsearch5:{spec}"]) if (v.get("duration") or 0) > 1200]
    return max(hits, key=lambda v: v.get("view_count") or 0, default=None)


def find_shorts(queries, must):
    seen, found = set(), []
    for q in queries:
        for url in (f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(q + ' #shorts')}&sp={SHORT_FILTER}",
                    f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(q + ' shorts')}"):
            for v in ytdlp_json(["-I", "1:80", url]):
                title = (v.get("title") or "").lower()
                is_short = "/shorts/" in (v.get("url") or "") or 0 < (v.get("duration") or 999) <= 180
                if is_short and v["id"] not in seen and all(any(w in title for w in g) for g in must):
                    seen.add(v["id"])
                    found.append(v)
            time.sleep(2)
    return found


def pick(shorts):
    """Top views first, then an even spread over the rest so low-view Shorts stay in."""
    shorts = sorted(shorts, key=lambda v: -(v.get("view_count") or 0))
    if len(shorts) <= MAX_PER_SOURCE:
        return shorts
    top, rest = shorts[:MAX_PER_SOURCE // 2], shorts[MAX_PER_SOURCE // 2:]
    step = len(rest) / (MAX_PER_SOURCE - len(top))
    return top + [rest[int(i * step)] for i in range(MAX_PER_SOURCE - len(top))]


def main():
    rows = list(csv.DictReader(open(OUT))) if OUT.exists() else []
    known = {r["short_id"] for r in rows}
    dataset = HERE / "shorts_dataset.csv"
    if dataset.exists():
        known |= {r["short_id"] for r in csv.DictReader(open(dataset))}
    for r in rows:  # older rows came from the interview-only scan
        r.setdefault("source_type", "interview")
        r["source_type"] = r["source_type"] or "interview"
    done_names = {r["interview"] for r in rows}
    for stype, name, full_spec, queries, must in SOURCES:
        if name in done_names:
            continue
        full = resolve_full(full_spec)
        if not full:
            print(f"!! {name}: full video not found")
            continue
        shorts = [v for v in find_shorts(queries, must) if v["id"] not in known and v["id"] != full["id"]]
        chosen = pick(shorts)
        views = [v.get("view_count") or 0 for v in shorts]
        print(f"{stype:9} {name:45} full={full['id']} shorts={len(shorts):3} "
              f">=100k={sum(x >= 1e5 for x in views):2} <10k={sum(x < 1e4 for x in views):2} kept={len(chosen)}", flush=True)
        for v in chosen:
            known.add(v["id"])
            rows.append({"source_type": stype, "interview": name, "source_video_id": full["id"],
                         "source_title": full.get("title"), "source_channel": full.get("channel"),
                         "short_id": v["id"], "views": v.get("view_count"), "short_channel": v.get("channel"),
                         "short_title": v.get("title"), "verified": ""})
    fields = ["source_type", "interview", "source_video_id", "source_title", "source_channel", "short_id",
              "views", "short_channel", "short_title", "verified"]
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "candidate rows")


if __name__ == "__main__":
    main()
