"""
Cheaper-equivalent finder: brands with EXACTLY the same salts, the same strengths and the
same dosage form, sorted by price per unit.

Build the table once (from the raw Kaggle CSV), from the repo root:
    python src/alternatives.py --build
Try it:
    python src/alternatives.py "Dolo 650"

Safety rules (put these in your README):
    - Only exact matches: every salt AND every strength must be identical, and the form must match
      (a tablet is never suggested for a syrup). Anything less is not an equivalent.
    - Discontinued products are excluded.
    - Always says: ask your pharmacist before switching. Same composition does not always mean the
      same release type (e.g. SR vs normal) or the same inactive ingredients.
"""

import os
import re
import sys
import glob

import pandas as pd

P = "data/processed"
RAW = "data/raw/medicines"
OUT = f"{P}/products.csv"

FORMS = ["tablet", "capsule", "syrup", "suspension", "injection", "cream", "gel", "ointment",
         "drops", "solution", "powder", "sachet", "spray", "lotion", "inhaler", "rotacap"]
RELEASE = ["sr", "er", "xr", "cr", "mr", "od", "dt", "xl", "cd", "la"]


def norm_component(text):
    """'Paracetamol (650mg) ' -> 'paracetamol 650mg'; '(0.5% w/v)' kept as '0.5%w/v'."""
    t = str(text).lower().strip()
    m = re.match(r"^(.*?)\s*\((.*?)\)\s*$", t)
    name, strength = (m.group(1), m.group(2)) if m else (t, "")
    name = re.sub(r"[^a-z\s\-]", " ", name)
    name = re.sub(r"\s+", " ", name).strip()
    strength = re.sub(r"\s+", "", strength)
    return f"{name} {strength}".strip()


def composition_key(row, comp_cols):
    parts = []
    for c in comp_cols:
        v = row[c]
        if pd.isna(v):
            continue
        for p in str(v).split("+"):
            if p.strip():
                parts.append(norm_component(p))
    return " + ".join(sorted(parts))


def form_of(name):
    words = re.sub(r"[^a-z\s]", " ", str(name).lower()).split()
    form = next((f for f in FORMS if f in words), "other")
    release = next((r for r in RELEASE if r in words), "")
    return f"{form} {release}".strip()


def units_in_pack(label):
    """'strip of 15 tablets' -> 15, 'bottle of 60 ml Syrup' -> 60 (ml), unknown -> None."""
    m = re.search(r"(\d+(\.\d+)?)", str(label))
    return float(m.group(1)) if m else None


def build():
    files = sorted(glob.glob(f"{RAW}/*.csv"))
    med = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    price_col = next(c for c in med.columns if c.lower().startswith("price"))
    comp_cols = [c for c in med.columns if "composition" in c.lower()]
    disc_col = next((c for c in med.columns if "discontinued" in c.lower()), None)
    pack_col = next((c for c in med.columns if "pack" in c.lower()), None)
    if disc_col:
        med = med[~med[disc_col].astype(str).str.lower().isin(["true", "1", "yes"])]
    out = pd.DataFrame({
        "brand": med["name"].astype(str).str.strip(),
        "manufacturer": med.get("manufacturer_name", ""),
        "composition": med.apply(lambda r: composition_key(r, comp_cols), axis=1),
        "form": med["name"].map(form_of),
        "pack": med[pack_col] if pack_col else "",
        "price": pd.to_numeric(med[price_col], errors="coerce"),
    })
    out["units"] = out["pack"].map(units_in_pack)
    out["price_per_unit"] = (out["price"] / out["units"]).round(2)
    out = out[(out.composition != "") & out.price.notna()]
    out.to_csv(OUT, index=False)
    print(f"Saved {len(out):,} products, {out.composition.nunique():,} unique compositions to {OUT}")


class Alternatives:
    def __init__(self, path=OUT):
        self.df = pd.read_csv(path)
        self.by_brand = self.df.set_index("brand")

    def find(self, brand, k=5):
        """Cheapest exact equivalents of one brand (brand must be the exact product name)."""
        if brand not in self.by_brand.index:
            return None
        me = self.by_brand.loc[[brand]].iloc[0]
        same = self.df[(self.df.composition == me.composition) & (self.df.form == me.form)
                       & (self.df.brand != brand)].copy()
        # compare per unit when both pack sizes are known, else per pack
        if pd.notna(me.price_per_unit):
            same = same[same.price_per_unit.notna()]
            same["saving_pct"] = ((1 - same.price_per_unit / me.price_per_unit) * 100).round(0)
            same = same.sort_values("price_per_unit")
        else:
            same["saving_pct"] = ((1 - same.price / me.price) * 100).round(0)
            same = same.sort_values("price")
        cheaper = same[same.saving_pct > 0].head(k)
        return {"brand": brand, "composition": me.composition, "form": me.form, "pack": me.pack,
                "price": me.price, "price_per_unit": me.price_per_unit,
                "alternatives": cheaper[["brand", "manufacturer", "pack", "price", "price_per_unit",
                                         "saving_pct"]].to_dict("records")}


def to_markdown(res):
    if not res:
        return ""
    if not res["alternatives"]:
        return f"No cheaper exact equivalent found for **{res['brand']}**."
    lines = [f"**Cheaper exact equivalents of {res['brand']}** ({res['composition']}, {res['form']}, "
             f"₹{res['price']:.0f} for {res['pack']}):", "",
             "| Brand | Maker | Pack | Price | Saving |", "|---|---|---|---|---|"]
    for a in res["alternatives"]:
        lines.append(f"| {a['brand']} | {a['manufacturer']} | {a['pack']} | ₹{a['price']:.0f} | "
                     f"{a['saving_pct']:.0f}% per unit |")
    lines.append("\n*Same salts, strengths and form. Ask your pharmacist before switching: release type "
                 "and inactive ingredients can differ.*")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--build":
        build()
        sys.exit()
    if len(sys.argv) < 2:
        sys.exit('Usage: python src/alternatives.py --build   |   python src/alternatives.py "Dolo 650"')
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from checker import Checker
    m = Checker().lookup(sys.argv[1])
    if m["status"] != "ok" or m["brand"].endswith("(generic)"):
        sys.exit(f"Not sure which product '{sys.argv[1]}' is: {m.get('reason', 'generic name given')}")
    print(to_markdown(Alternatives().find(m["brand"])))
