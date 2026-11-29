"""
RAG step 1: download official drug-label text from openFDA for the most common salts.

Run from the repo root (after match_salts.py):
    python src/rag_fetch.py --top 150
Creates:
    data/processed/label_chunks.jsonl   one line per text chunk: salt, drug, section, text, source

openFDA (https://open.fda.gov) is free; no key needed for small runs (about 1 request/second here).
Labels are US labels, so they use US names: we query with the DDInter name from salt_map.csv
(paracetamol -> acetaminophen). Drugs only sold in India will have no label: that is expected.
"""

import argparse
import json
import os
import re
import time
import urllib.parse
import urllib.request

import pandas as pd

P = "data/processed"
OUT = f"{P}/label_chunks.jsonl"
API = "https://api.fda.gov/drug/label.json"

# Label sections that matter for safety questions (patient + professional labels)
SECTIONS = {
    "boxed_warning": "Boxed warning",
    "contraindications": "Contraindications",
    "drug_interactions": "Drug interactions",
    "warnings_and_cautions": "Warnings and precautions",
    "warnings": "Warnings",
    "do_not_use": "Do not use",
    "ask_doctor": "Ask a doctor before use",
    "ask_doctor_or_pharmacist": "Ask a doctor or pharmacist",
    "stop_use": "Stop use and ask a doctor",
    "pregnancy_or_breast_feeding": "Pregnancy or breast-feeding",
}
CHUNK_CHARS = 900  # small enough to retrieve precisely, big enough to keep a sentence's context


def fetch_label(drug):
    """Return the openFDA label that best matches a single-ingredient drug, or None."""
    q = urllib.parse.quote(f'openfda.generic_name:"{drug}"')
    url = f"{API}?search={q}&limit=10"
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            results = json.load(r).get("results", [])
    except Exception:
        return None, url
    def n_ingredients(res):
        names = res.get("openfda", {}).get("generic_name", [""])
        return len(re.split(r",| and ", names[0])) if names else 99
    # Prefer single-ingredient labels that actually have safety sections
    results = [x for x in results if any(k in x for k in SECTIONS)]
    if not results:
        return None, url
    results.sort(key=lambda x: (n_ingredients(x), -sum(k in x for k in SECTIONS)))
    best = results[0]
    set_id = best.get("set_id")
    src = f"https://dailymed.nlm.nih.gov/dailymed/lookup.cfm?setid={set_id}" if set_id else url
    return best, src


def chunk(text, size=CHUNK_CHARS):
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.;])\s+", text)
    out, cur = [], ""
    for s in sentences:
        if len(cur) + len(s) > size and cur:
            out.append(cur.strip())
            cur = ""
        cur += s + " "
    if cur.strip():
        out.append(cur.strip())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=150, help="how many of the most common salts to fetch")
    args = ap.parse_args()

    sm = pd.read_csv(f"{P}/salt_map.csv")
    sm = sm[sm.ddinter_name.notna()].sort_values("n_brands", ascending=False)
    # one query per DDInter drug name; remember which Indian salt names map to it
    drugs = sm.groupby("ddinter_name", sort=False).agg(salts=("salt", list), n=("n_brands", "sum"))
    drugs = drugs.sort_values("n", ascending=False).head(args.top)

    n_chunks, missing = 0, []
    with open(OUT, "w", encoding="utf-8") as f:
        for i, (drug, row) in enumerate(drugs.iterrows(), 1):
            label, src = fetch_label(drug)
            time.sleep(0.4)  # be polite to the free API
            if not label:
                missing.append(drug)
                continue
            for key, title in SECTIONS.items():
                for text in label.get(key, []):
                    for c in chunk(text):
                        rec = {"drug": drug, "salts": row.salts, "section": title, "text": c, "source": src}
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        n_chunks += 1
            if i % 25 == 0:
                print(f"  {i}/{len(drugs)} drugs, {n_chunks} chunks so far")

    print(f"\nSaved {n_chunks} chunks for {len(drugs) - len(missing)} drugs to {OUT}")
    if missing:
        print(f"No openFDA label for {len(missing)} drugs (often India-only), e.g.: {', '.join(missing[:10])}")


if __name__ == "__main__":
    main()
