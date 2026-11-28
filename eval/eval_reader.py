"""
Measure how well the photo pipeline works, end to end. This gives you the numbers for your resume.

1. Put your photos in  eval/photos/
2. Create  eval/labels.csv  with the TRUE brand names you see in each photo, separated by ';':
       image,brands
       strip1.jpg,Dolo 650
       box2.jpg,Pan 40;Combiflam
3. Run from the repo root:
       python eval/eval_reader.py

It reports two numbers:
  - Read accuracy:  did the model read the right brand name from the photo?
  - Link accuracy:  did the checker then map it to the right brand in our database
                    (or correctly refuse when unsure)?
Results per photo are saved to eval/results.csv so you can look at the failures.
"""

import os
import sys

import pandas as pd
from rapidfuzz import fuzz

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from checker import Checker, norm_brand  # noqa: E402
from reader import read_image  # noqa: E402

PHOTOS = os.path.join(HERE, "photos")
LABELS = os.path.join(HERE, "labels.csv")


def same_name(a, b, threshold=90):
    return fuzz.ratio(norm_brand(a), norm_brand(b)) >= threshold


def main():
    labels = pd.read_csv(LABELS)
    chk = Checker()
    rows = []
    for r in labels.itertuples():
        truth = [t.strip() for t in str(r.brands).split(";") if t.strip()]
        try:
            read = [m["brand"] for m in read_image(os.path.join(PHOTOS, r.image))["medicines"]]
        except Exception as e:  # keep going if one photo fails, but stop on setup errors
            msg = str(e)
            if "API_KEY_INVALID" in msg or "API key" in msg or "not found" in msg.lower():
                sys.exit(f"Stopping: setup problem, not a photo problem.\n{msg[:200]}\n"
                         "Run:  python src/reader.py --check")
            print(f"{r.image}: ERROR {msg[:150]}")
            read = []
        for t in truth:
            got = next((x for x in read if same_name(x, t)), None)
            link = chk.lookup(got) if got else None
            if link and link["status"] == "ok":
                linked_ok = same_name(link["brand"], t, 80)
                link_status = "correct" if linked_ok else "WRONG BRAND"
            elif link:
                link_status = "abstained"
            else:
                link_status = "not read"
            rows.append({"image": r.image, "true": t, "read": got or "", "read_ok": got is not None,
                         "linked_to": link["brand"] if link and link["status"] == "ok" else "",
                         "link_status": link_status})
        print(f"{r.image}: truth={truth}  read={read}")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(HERE, "results.csv"), index=False)
    n = len(res)
    if n == 0:
        sys.exit("No labelled medicines found in labels.csv")
    read_acc = res.read_ok.mean()
    correct = (res.link_status == "correct").sum()
    wrong = (res.link_status == "WRONG BRAND").sum()
    abstained = (res.link_status == "abstained").sum()
    print(f"\nMedicines labelled: {n} in {labels.shape[0]} photos")
    print(f"Read accuracy:      {read_acc:.0%}")
    print(f"Linked correctly:   {correct/n:.0%}")
    print(f"Abstained (safe):   {abstained/n:.0%}")
    print(f"Linked WRONG:       {wrong/n:.0%}   <- the dangerous number; keep it near 0")
    print("Details in eval/results.csv")


if __name__ == "__main__":
    main()
