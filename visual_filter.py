"""Mark pure clips whose visuals mostly do not come from the source (visual_match < 0.5) as pure_clip = no."""
import csv
rows=list(csv.DictReader(open("shorts_dataset.csv"))); f=list(rows[0].keys()); n=0
for r in rows:
    if r["pure_clip"]=="yes" and r.get("visual_match") and float(r["visual_match"])<0.5:
        r["pure_clip"]="no"; n+=1
        r["note"]="; ".join(x for x in (r["note"],f"beeld grotendeels niet uit de bron (visual_match {r['visual_match']})") if x)
w=csv.DictWriter(open("shorts_dataset.csv","w",newline=""),fieldnames=f); w.writeheader(); w.writerows(rows)
print("VISUAL FILTER: marked", n)
