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
sys.path.insert(0, HERE)
from checker import Checker, norm_brand  # noqa: E402
from make_synthetic import clean_brand  # noqa: E402
from reader import parse_expiry, read_image  # noqa: E402
 
PHOTOS = os.path.join(HERE, "photos")
LABELS = os.path.join(HERE, "labels.csv")
 
 
def same_name(a, b, threshold=90):
    return fuzz.ratio(norm_brand(a), norm_brand(b)) >= threshold
 
 
def link_is_correct(chk, linked_brand, truth):
    """Correct if the linked product IS the true brand (any pack size/form),
    or has exactly the same salts as it (same medicine, so the safety check is unaffected)."""
    if linked_brand.endswith("(generic)"):
        linked_salts = (linked_brand.replace(" (generic)", ""),)
    else:
        if clean_brand(linked_brand).lower() == truth.lower():
            return True
        linked_salts = chk.brand_salts.get(linked_brand, ())
    true_salts = {s for b, s in chk.brand_salts.items() if clean_brand(b).lower() == truth.lower()}
    return tuple(linked_salts) in true_salts
 
 
def main():
    labels = pd.read_csv(LABELS)
    chk = Checker()
    rows = []
    for r in labels.itertuples():
        truth = [t.strip() for t in str(r.brands).split(";") if t.strip()]
        api_error = False
        try:
            meds_read = read_image(os.path.join(PHOTOS, r.image))["medicines"]
            read = [m["brand"] for m in meds_read]
        except Exception as e:  # keep going if one photo fails, but stop on setup errors
            msg = str(e)
            if "API_KEY_INVALID" in msg or "API key" in msg or "not found" in msg.lower():
                sys.exit(f"Stopping: setup problem, not a photo problem.\n{msg[:200]}\n"
                         "Run:  python src/reader.py --check")
            print(f"{r.image}: ERROR {msg[:150]}")
            read, meds_read, api_error = [], [], True
        true_exp = str(getattr(r, "expiry", "") or "").split(";") if hasattr(r, "expiry") else []
        for j, t in enumerate(truth):
            got = next((x for x in read if same_name(x, t)), None)
            got_med = next((m for m in meds_read if same_name(m["brand"], t)), None)
            exp_true = true_exp[j] if j < len(true_exp) else ""
            exp_ok = None
            if exp_true and got_med is not None:
                exp_ok = parse_expiry(got_med.get("expiry")) == parse_expiry(exp_true)
            link = chk.lookup(got) if got else None
            if api_error:
                link_status = "api error"
            elif link and link["status"] == "ok":
                link_status = "correct" if link_is_correct(chk, link["brand"], t) else "WRONG BRAND"
            elif link:
                link_status = "abstained"
            else:
                link_status = "not read"
            rows.append({"image": r.image, "true": t, "read": got or "", "read_ok": got is not None,
                         "linked_to": link["brand"] if link and link["status"] == "ok" else "",
                         "link_status": link_status, "expiry_true": exp_true,
                         "expiry_read": (got_med or {}).get("expiry") or "", "expiry_ok": exp_ok})
        print(f"{r.image}: truth={truth}  read={read}")
 
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(HERE, "results.csv"), index=False)
    skipped = (res.link_status == "api error").sum()
    if skipped:
        print(f"\n{skipped} medicines skipped because of API errors (not counted).")
    res = res[res.link_status != "api error"]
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
    exp = res[res.expiry_ok.notna()] if "expiry_ok" in res else res.iloc[0:0]
    if len(exp):
        print(f"Expiry read correctly: {exp.expiry_ok.astype(bool).mean():.0%} ({len(exp)} dates)")
    print("Details in eval/results.csv  (open it and look at every WRONG BRAND row)")
 
 
if __name__ == "__main__":
    main()
 