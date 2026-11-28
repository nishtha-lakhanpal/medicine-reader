"""
Day 0 for the medicine-strip reader: build clean lookup tables and test the join.

Folder layout expected (relative to the repo root):
    data/raw/ddinter/ddinter_downloads_code_*.csv   (the 8 DDInter CSVs)
    data/raw/medicines/*.csv                        (the Kaggle "A-Z Medicine Dataset of India" CSV)

Run from the repo root:
    python src/build_data.py

Outputs (in data/processed/):
    ddinter_all.csv        merged, de-duplicated interactions (drug_a, drug_b, level)
    brand_salts.csv        one row per (brand, salt)
    unmatched_salts.csv    salts that do not exactly match any DDInter drug name, most common first
"""

import glob
import os
import re
import sys

import pandas as pd

RAW = "data/raw"
OUT = "data/processed"
os.makedirs(OUT, exist_ok=True)


def norm(name: str) -> str:
    """Lowercase a drug name and remove strengths, brackets and extra spaces."""
    s = str(name).lower()
    s = re.sub(r"\(.*?\)", " ", s)  # "(500mg)" -> " "
    s = re.sub(r"\d+(\.\d+)?\s*(mg|mcg|g|ml|iu|%|w/w|w/v)\b", " ", s)
    s = re.sub(r"[^a-z\s\-]", " ", s)  # keep letters, spaces, hyphens
    return re.sub(r"\s+", " ", s).strip()


def find_col(df, *keywords):
    """Return the first column whose name contains any keyword (case-insensitive)."""
    for c in df.columns:
        if any(k in c.lower() for k in keywords):
            return c
    return None


# ---------- Step 1: DDInter ----------
dd_files = sorted(glob.glob(f"{RAW}/ddinter/ddinter_downloads_code_*.csv"))
if not dd_files:
    sys.exit(f"No DDInter CSVs found in {RAW}/ddinter/")

dd = pd.concat((pd.read_csv(f) for f in dd_files), ignore_index=True)
print("DDInter columns:", list(dd.columns))

col_a = find_col(dd, "drug_a")
col_b = find_col(dd, "drug_b")
col_lvl = find_col(dd, "level")
if not (col_a and col_b and col_lvl):
    sys.exit("Could not find Drug_A / Drug_B / Level columns. Edit find_col calls to match the names printed above.")

dd = dd.rename(columns={col_a: "drug_a", col_b: "drug_b", col_lvl: "level"})[["drug_a", "drug_b", "level"]]
dd["drug_a"] = dd["drug_a"].map(norm)
dd["drug_b"] = dd["drug_b"].map(norm)
# Treat (A, B) and (B, A) as the same pair
pair = dd[["drug_a", "drug_b"]].apply(lambda r: tuple(sorted(r)), axis=1)
dd["drug_a"], dd["drug_b"] = zip(*pair)
dd = dd.drop_duplicates(subset=["drug_a", "drug_b"])
dd.to_csv(f"{OUT}/ddinter_all.csv", index=False)
print(f"\nDDInter: {len(dd):,} unique pairs from {len(dd_files)} files")
print(dd["level"].value_counts().to_string())

ddinter_names = set(dd["drug_a"]) | set(dd["drug_b"])

# ---------- Step 2: Kaggle medicines -> (brand, salt) ----------
med_files = sorted(glob.glob(f"{RAW}/medicines/*.csv"))
if not med_files:
    sys.exit(f"No medicine CSV found in {RAW}/medicines/")

med = pd.concat((pd.read_csv(f) for f in med_files), ignore_index=True)
print("\nMedicine columns:", list(med.columns))

brand_col = "name" if "name" in med.columns else find_col(med, "brand", "name")
comp_cols = [c for c in med.columns if "composition" in c.lower() or "salt" in c.lower()]
if not brand_col or not comp_cols:
    sys.exit("Could not find the brand name or composition columns. Edit find_col / comp_cols to match the names printed above.")
print(f"Using brand column '{brand_col}' and composition columns {comp_cols}")

rows = []
for _, r in med.iterrows():
    for c in comp_cols:
        val = r[c]
        if pd.isna(val):
            continue
        # A composition cell may hold several salts joined by '+'
        for part in str(val).split("+"):
            salt = norm(part)
            if salt:
                rows.append((str(r[brand_col]).strip(), salt))

bs = pd.DataFrame(rows, columns=["brand", "salt"]).drop_duplicates()
bs.to_csv(f"{OUT}/brand_salts.csv", index=False)
print(f"\nBrands: {bs['brand'].nunique():,}   unique salts: {bs['salt'].nunique():,}")

# ---------- Step 3: join test ----------
salts = bs["salt"].value_counts()  # how many brands use each salt
matched = salts[salts.index.isin(ddinter_names)]
unmatched = salts[~salts.index.isin(ddinter_names)]

print(f"\nExact match: {len(matched):,} of {len(salts):,} unique salts ({len(matched)/len(salts):.0%})")
print(f"Brand-weighted match: {matched.sum()/salts.sum():.0%} of brand-salt rows")

unmatched.rename("n_brands").rename_axis("salt").reset_index().to_csv(
    f"{OUT}/unmatched_salts.csv", index=False
)
print("\nTop 15 unmatched salts (fix these first on Monday):")
print(unmatched.head(15).to_string())
