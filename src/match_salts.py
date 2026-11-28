"""
Step 2: map Indian salt names to DDInter drug names.

Run after build_data.py, from the repo root:
    pip install rapidfuzz
    python src/match_salts.py

Matching is tried in this order, and the first hit wins:
    1. exact            name already in DDInter
    2. synonym          Indian/British name -> US name (paracetamol -> acetaminophen)
    3. strip_salt       drop salt forms (chlorpheniramine maleate -> chlorpheniramine)
    4. fuzzy            spelling variants (amoxycillin -> amoxicillin), score >= 92

Outputs (in data/processed/):
    salt_map.csv          salt, ddinter_name, method, score, n_brands
    fuzzy_to_review.csv   every fuzzy match. CHECK THESE BY HAND: a wrong match is a wrong safety alert
    not_in_ddinter.csv    salts still unmatched (many are drugs not sold in the US, e.g. nimesulide)
"""

import pandas as pd
from rapidfuzz import fuzz, process

P = "data/processed"

bs = pd.read_csv(f"{P}/brand_salts.csv")
dd = pd.read_csv(f"{P}/ddinter_all.csv")
names = sorted(set(dd["drug_a"]) | set(dd["drug_b"]))
name_set = set(names)

# Indian (INN/British) names -> US names used by DDInter. Add to this as you review.
SYNONYMS = {
    "paracetamol": "acetaminophen",
    "aspirin": "acetylsalicylic acid",
    "glyceryl trinitrate": "nitroglycerin",
    "nitroglycerine": "nitroglycerin",
    "acetylsalicylic acid": "aspirin",
    "amoxycillin": "amoxicillin",
    "tazobactum": "tazobactam",
    "salbutamol": "albuterol",
    "levosalbutamol": "levalbuterol",
    "frusemide": "furosemide",
    "glibenclamide": "glyburide",
    "adrenaline": "epinephrine",
    "noradrenaline": "norepinephrine",
    "lignocaine": "lidocaine",
    "cefalexin": "cephalexin",
    "rifampicin": "rifampin",
    "pethidine": "meperidine",
    "chlorpheniramine": "chlorphenamine",
    "chlorphenamine": "chlorpheniramine",
    "cyclosporin": "cyclosporine",
    "methylcobalamin": "mecobalamin",
    "beclomethasone": "beclomethasone dipropionate",
}

# Salt / ester words that DDInter usually leaves off
SALT_WORDS = {
    "hydrochloride", "hcl", "maleate", "sodium", "potassium", "calcium", "magnesium",
    "sulphate", "sulfate", "phosphate", "citrate", "acetate", "tartrate", "succinate",
    "fumarate", "mesylate", "besylate", "bromide", "hydrobromide", "dihydrate",
    "monohydrate", "trihydrate", "anhydrous", "proxetil", "axetil", "pivoxil",
    "dipropionate", "propionate", "furoate", "valerate", "disodium", "trometamol",
    "bitartrate", "hyclate", "oxalate", "malate", "napsylate", "esylate", "lysine", "ip", "bp", "usp",
}


# Fuzzy matches you checked and found WRONG: add the Indian salt name here and it stays unmatched.
BLOCK_FUZZY = {
    # "example salt",
}


def strip_salt(s):
    words = [w for w in s.split() if w not in SALT_WORDS]
    return " ".join(words)


def match(salt):
    if salt in name_set:
        return salt, "exact", 100
    # try synonym on the full name, then on the salt-stripped name
    for cand in (salt, strip_salt(salt)):
        syn = SYNONYMS.get(cand)
        if syn and syn in name_set:
            return syn, "synonym", 100
    stripped = strip_salt(salt)
    if stripped and stripped in name_set:
        return stripped, "strip_salt", 100
    # fuzzy only for longer names: short names collide too easily
    query = stripped or salt
    if len(query) >= 6 and salt not in BLOCK_FUZZY:
        hit = process.extractOne(query, names, scorer=fuzz.ratio, score_cutoff=92)
        if hit:
            return hit[0], "fuzzy", round(hit[1], 1)
    return None, "none", 0


counts = bs["salt"].value_counts()
rows = []
for salt, n in counts.items():
    m, method, score = match(salt)
    rows.append((salt, m, method, score, n))
sm = pd.DataFrame(rows, columns=["salt", "ddinter_name", "method", "score", "n_brands"])
sm.to_csv(f"{P}/salt_map.csv", index=False)

sm[sm.method == "fuzzy"].sort_values("n_brands", ascending=False).to_csv(
    f"{P}/fuzzy_to_review.csv", index=False)
missing = sm[sm.method == "none"].sort_values("n_brands", ascending=False)
missing.to_csv(f"{P}/not_in_ddinter.csv", index=False)

matched = sm[sm.method != "none"]
print("Matches by method:")
print(sm["method"].value_counts().to_string())
print(f"\nUnique salts matched: {len(matched):,} of {len(sm):,} ({len(matched)/len(sm):.0%})")
print(f"Brand-weighted match: {matched.n_brands.sum()/sm.n_brands.sum():.0%}")
print("\nTop 15 still unmatched:")
print(missing.head(15)[["salt", "n_brands"]].to_string(index=False))
print(f"\nReview {len(sm[sm.method=='fuzzy'])} fuzzy matches in {P}/fuzzy_to_review.csv")
