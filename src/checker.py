"""
Core interaction checker: brand names in -> salts, duplicate-salt warnings, interaction alerts out.

Later, the photo-reading step will produce the brand names; for now you type them.

Run after build_data.py and match_salts.py, from the repo root:
    python src/checker.py "Dolo 650" "Combiflam" "Ecosprin 75"

Design rules (these are the safety story for your README and interviews):
    - If a brand lookup is not confident, the checker ABSTAINS and says so. It never guesses a drug.
    - If a salt is not in DDInter, it says "no interaction data", never "safe".
    - Duplicate salts across brands (e.g. paracetamol in two medicines) are always flagged.
"""

import re
import sys
from itertools import combinations

import pandas as pd
from rapidfuzz import fuzz, process

from drug_classes import CRITICAL_RULES, DRUG_CLASSES, SALT_TO_CLASS

P = "data/processed"

# Brand-match score needed to accept a brand (0-100). Tune this on your photo test set.
ACCEPT = 88
# If the 2nd-best brand is this close AND has different salts, the match is ambiguous.
AMBIGUITY_GAP = 3

FORM_WORDS = {
    "tablet", "tablets", "tab", "capsule", "capsules", "cap", "syrup", "suspension",
    "injection", "inj", "cream", "gel", "ointment", "drops", "drop", "solution",
    "sr", "er", "xr", "cr", "mr", "od", "dt", "strip", "of", "ml", "mg",
}


UNIT = r"\d+(\.\d+)?\s*(mg|mcg|gm|g|iu|ml|%)"


def norm_brand(s: str) -> str:
    """'Dalgut 400mg Tablet' -> 'dalgut', 'Dolo 650 Tablet' -> 'dolo 650' (bare numbers are kept)."""
    s = str(s).lower()
    s = re.sub(rf"\b{UNIT}(\s*/\s*{UNIT})*", " ", s)  # drop strengths like 400mg, 100mg/325mg
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    words = [w for w in s.split() if w not in FORM_WORDS]
    return " ".join(words)


def label(med, salt):
    """'Combiflam Tablet (ibuprofen)', or just 'ibuprofen' for a generic entry."""
    return salt if med["brand"].endswith("(generic)") else f"{med['brand']} ({salt})"


class Checker:
    def __init__(self, path=P):
        bs = pd.read_csv(f"{path}/brand_salts.csv")
        sm = pd.read_csv(f"{path}/salt_map.csv")
        dd = pd.read_csv(f"{path}/ddinter_all.csv")

        # salt -> DDInter name (None if unmatched)
        self.salt_to_dd = {
            r.salt: (r.ddinter_name if isinstance(r.ddinter_name, str) else None)
            for r in sm.itertuples()
        }
        # brand (original name) -> sorted tuple of salts
        self.brand_salts = bs.groupby("brand")["salt"].apply(lambda x: tuple(sorted(set(x)))).to_dict()
        # normalised brand -> original brand names (several packs can share one normalised name)
        self.norm_index = {}
        for b in self.brand_salts:
            self.norm_index.setdefault(norm_brand(b), []).append(b)
        self.norm_names = list(self.norm_index)
        self.salt_names = sorted(set(bs["salt"]))
        # Generic-name index: the Indian salt name and its DDInter name both resolve to the salt,
        # so "escitalopram" finds "escitalopram oxalate" and "acetaminophen" finds "paracetamol".
        n_brands = bs["salt"].value_counts().to_dict()
        self.generic_index = {}
        for salt in sorted(self.salt_names, key=lambda x: -n_brands.get(x, 0)):
            for key in (salt, self.salt_to_dd.get(salt)):
                if key and key not in self.generic_index:
                    self.generic_index[key] = salt
        self.generic_keys = list(self.generic_index)
        # (drug_a, drug_b) sorted -> severity level
        self.ddi = {tuple(sorted((r.drug_a, r.drug_b))): r.level for r in dd.itertuples()}
        self.linker = self._load_linker()

    # ---- optional trained matcher (src/train_linker.py) -------------------
    def _load_linker(self, folder="models/brand_linker"):
        """Use the fuzzy + fine-tuned hybrid if it was trained, benchmarked and indexed; else None."""
        import json
        import os
        try:
            cfg = json.load(open(os.path.join(folder, "linker_config.json")))
            names = json.load(open(os.path.join(folder, "names.json"), encoding="utf-8"))
            if names != self.norm_names:
                print("[checker] brand_linker index is out of date: run python src/train_linker.py --index")
                return None
            import numpy as np
            from sentence_transformers import SentenceTransformer
            vecs = np.load(os.path.join(folder, "name_vecs.npy"))
            print(f"[checker] using trained hybrid brand matcher (threshold {cfg['threshold']:.3f})")
            return {"model": SentenceTransformer(folder), "vecs": vecs, "cfg": cfg}
        except FileNotFoundError:
            return None

    def pick(self, name):
        """Representative product for a normalised name: 'combiflam' -> 'Combiflam Tablet', not the
        suspension. Tablets first, then capsules, then the shortest name."""
        def rank(b):
            low = b.lower()
            return (0 if "tablet" in low else 1 if "capsule" in low else 2, len(b), b)
        return min(self.norm_index[name], key=rank)

    def _salt_sets(self, name):
        return {self.brand_salts[b] for b in self.norm_index[name]}

    def _hybrid_lookup(self, text, q, fuzzy_hits):
        import numpy as np
        L = self.linker
        qv = L["model"].encode([q], normalize_embeddings=True)[0].astype(np.float16)
        sims = (L["vecs"] @ qv).astype(np.float32)
        top = np.argpartition(-sims, 10)[:10]
        emb = {self.norm_names[j]: float(sims[j]) for j in top}
        fz = {n: sc / 100 for n, sc, _ in fuzzy_hits[:10]}
        w, f0, e0 = L["cfg"]["weight"], min(fz.values(), default=0), min(emb.values(), default=0)
        cands = sorted(((n, w * fz.get(n, f0) + (1 - w) * emb.get(n, e0)) for n in set(fz) | set(emb)),
                       key=lambda x: -x[1])
        best, score = cands[0]
        best_sets = self._salt_sets(best)
        if len(best_sets) > 1:  # this name exists with different ingredients
            return {"input": text, "status": "abstain", "reason": "name has several ingredient sets",
                    "suggestions": self.suggest(text)}
        rival = max((s for n, s in cands[1:] if self._salt_sets(n) != best_sets), default=0.0)
        if score - rival < L["cfg"]["threshold"]:
            return {"input": text, "status": "abstain", "reason": "no confident match (hybrid)",
                    "suggestions": self.suggest(text)}
        b = self.pick(best)
        return {"input": text, "status": "ok", "brand": b, "score": round(100 * score, 1),
                "salts": list(self.brand_salts[b]), "matcher": "hybrid"}

    def lookup(self, text):
        """Return a dict describing the best brand match, or an abstention."""
        q = norm_brand(text)
        if not q:
            return {"input": text, "status": "abstain", "reason": "empty after cleaning"}
        # 1) Exact brand name wins
        if q in self.norm_index:
            products = self.norm_index[q]
            salt_sets = {self.brand_salts[b] for b in products}
            if len(salt_sets) == 1:  # every pack/strength of this name has the same salts
                b = self.pick(q)
                return {"input": text, "status": "ok", "brand": b, "score": 100.0,
                        "salts": list(self.brand_salts[b])}
            examples = ", ".join(sorted(products)[:3])
            return {"input": text, "status": "abstain",
                    "reason": f"several products are called this with different ingredients ({examples})",
                    "suggestions": sorted(products)[:3]}
        # 2) The user may have typed a generic (salt) name, e.g. "aceclofenac"
        gq = norm_brand(text)
        if gq in self.generic_index:
            salt = self.generic_index[gq]
            return {"input": text, "status": "ok", "brand": f"{salt} (generic)", "score": 100.0, "salts": [salt]}
        g_hit = process.extractOne(gq, self.generic_keys, scorer=fuzz.ratio, score_cutoff=88)
        if g_hit:
            salt = self.generic_index[g_hit[0]]
            return {"input": text, "status": "ok", "brand": f"{salt} (generic)",
                    "score": round(g_hit[1], 1), "salts": [salt]}
        # 3) Fuzzy brand match. Drop very short candidates: WRatio scores "ac" highly
        #    against "acelofenac" because it is a substring.
        raw = process.extract(q, self.norm_names, scorer=fuzz.WRatio, limit=30)
        hits = [h for h in raw if len(h[0]) >= 0.6 * len(q)][:5]
        if self.linker:
            return self._hybrid_lookup(text, q, [h for h in raw if len(h[0]) >= 0.6 * len(q)])
        if not hits or hits[0][1] < ACCEPT:
            return {"input": text, "status": "abstain", "reason": "no confident match",
                    "suggestions": self.suggest(text)}
        top_name, top_score, _ = hits[0]
        top_brand = self.pick(top_name)
        top_salts = self.brand_salts[top_brand]
        # Ambiguity: a near-equal candidate with different salts
        for name, score, _ in hits[1:]:
            other_salts = self.brand_salts[self.norm_index[name][0]]
            if top_score - score <= AMBIGUITY_GAP and other_salts != top_salts:
                return {"input": text, "status": "abstain",
                        "reason": f"ambiguous: {top_name!r} ({top_score:.0f}) vs {name!r} ({score:.0f}) have different salts"}
        return {"input": text, "status": "ok", "brand": top_brand,
                "score": round(top_score, 1), "salts": list(top_salts)}

    def suggest(self, text, k=3):
        """Closest generic and brand names, shown as 'Did you mean' (never auto-accepted)."""
        q = norm_brand(text)
        generics = process.extract(q, self.generic_keys, scorer=fuzz.ratio, limit=k, score_cutoff=60)
        brands = process.extract(q, self.norm_names, scorer=fuzz.ratio, limit=k, score_cutoff=70)
        out = []
        for n, _, _ in generics:
            salt = self.generic_index[n]
            if salt not in out:
                out.append(salt)
        for n, _, _ in brands:
            if len(out) >= k:
                break
            if n not in out:
                out.append(n)
        return out[:k]

    def check(self, brand_texts):
        meds = [self.lookup(t) for t in brand_texts]
        ok = [m for m in meds if m["status"] == "ok"]

        # Duplicate salts across different medicines
        salt_owners = {}
        for m in ok:
            for s in m["salts"]:
                salt_owners.setdefault(s, []).append(m["brand"])
        duplicates = {s: b for s, b in salt_owners.items() if len(b) > 1}

        # Interactions between salts of different medicines
        interactions, no_data = [], set()
        for m1, m2 in combinations(ok, 2):
            for s1 in m1["salts"]:
                for s2 in m2["salts"]:
                    d1, d2 = self.salt_to_dd.get(s1), self.salt_to_dd.get(s2)
                    if d1 is None:
                        no_data.add(s1)
                    if d2 is None:
                        no_data.add(s2)
                    if d1 and d2 and d1 != d2:
                        level = self.ddi.get(tuple(sorted((d1, d2))))
                        if level:
                            interactions.append({"a": label(m1, s1), "b": label(m2, s2), "level": level})
        # Curated critical rules for dangerous pairs DDInter is missing
        found = {tuple(sorted((i["a"], i["b"]))) for i in interactions}
        for m1, m2 in combinations(ok, 2):
            for s1 in m1["salts"]:
                for s2 in m2["salts"]:
                    k1 = {s1, self.salt_to_dd.get(s1)}
                    k2 = {s2, self.salt_to_dd.get(s2)}
                    for rule in CRITICAL_RULES:
                        hit = (k1 & rule["a"] and k2 & rule["b"]) or (k1 & rule["b"] and k2 & rule["a"])
                        pair = tuple(sorted((label(m1, s1), label(m2, s2))))
                        if hit and pair not in found:
                            interactions.append({"a": label(m1, s1), "b": label(m2, s2),
                                                 "level": rule["level"],
                                                 "note": f"{rule['name']}: {rule['risk']}"})
                            found.add(pair)

        # Same drug class across different medicines (catches drugs DDInter lacks)
        class_members = {}
        for m in ok:
            for s in m["salts"]:
                c = SALT_TO_CLASS.get(s) or SALT_TO_CLASS.get(self.salt_to_dd.get(s) or "")
                if c:
                    class_members.setdefault(c, []).append(label(m, s))
        class_duplicates = [
            {"class": c, "medicines": meds_, "risk": DRUG_CLASSES[c]["risk"]}
            for c, meds_ in class_members.items()
            if len({x.split(" (")[0] for x in meds_}) > 1  # at least 2 different medicines
        ]

        order = {"Major": 0, "Moderate": 1, "Minor": 2, "Unknown": 3}
        interactions.sort(key=lambda x: order.get(x["level"], 9))
        return {"medicines": meds, "duplicates": duplicates, "class_duplicates": class_duplicates,
                "interactions": interactions, "no_interaction_data": sorted(no_data)}


def print_report(r):
    print("\nMEDICINES")
    for m in r["medicines"]:
        if m["status"] == "ok":
            print(f"  {m['input']!r} -> {m['brand']}  [{', '.join(m['salts'])}]  (match {m['score']})")
        else:
            sug = m.get("suggestions")
            extra = f" Did you mean: {', '.join(sug)}?" if sug else ""
            print(f"  {m['input']!r} -> NOT SURE: {m['reason']}.{extra}")
    print("\nDUPLICATE SALTS")
    if r["duplicates"]:
        for s, brands in r["duplicates"].items():
            print(f"  ! {s} is in: {', '.join(brands)}")
    else:
        print("  none found")
    print("\nSAME DRUG CLASS")
    if r["class_duplicates"]:
        for c in r["class_duplicates"]:
            print(f"  ! {c['class']}: {', '.join(c['medicines'])}. {c['risk']}")
    else:
        print("  none found")
    print("\nINTERACTIONS")
    if r["interactions"]:
        for i in r["interactions"]:
            note = f"  ({i['note']})" if i.get("note") else ""
            print(f"  [{i['level']}] {i['a']}  +  {i['b']}{note}")
    else:
        print("  none found in DDInter")
    if r["no_interaction_data"]:
        print(f"\nNO INTERACTION DATA for: {', '.join(r['no_interaction_data'])} (not 'safe', just unknown)")
    print("\nThis is not medical advice. Check with a doctor or pharmacist.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('Usage: python src/checker.py "Brand 1" "Brand 2" ...')
    print_report(Checker().check(sys.argv[1:]))
