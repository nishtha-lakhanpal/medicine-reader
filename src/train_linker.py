"""
Trained brand linker: fine-tune a small sentence-embedding model to map noisy, OCR-style
medicine names ("D0lo 65O tab", "combiflm") to the right brand, and benchmark it against
the rapidfuzz matcher the checker uses today.

Why: fuzzy string matching only knows about character edits. A model trained on realistic
noise (look-alike characters, dropped letters, missing strengths, extra words) can learn
which differences matter, e.g. "Dolo 650" vs "Dolo 500" is a different product, but
"D0lo 650 tab" is the same one.

Steps (from the repo root):
    python src/train_linker.py --make-data         # noisy pairs, brands split train / test
    python src/train_linker.py --train             # fine-tune (CPU: ~15-30 min; Colab GPU: ~3 min)
    python src/train_linker.py --bench             # rapidfuzz vs base model vs fine-tuned vs hybrid
    python src/train_linker.py --index             # encode all names so the app can use the hybrid
Options: --brands 20000 (train brands), --epochs 1, --base sentence-transformers/all-MiniLM-L6-v2

Only plain PyTorch is used for training (no extra packages). The loss is
MultipleNegativesRankingLoss written out by hand: in each batch, every noisy name must be
closer to its own brand than to every other brand in the batch.
"""

import argparse
import json
import os
import random
import re
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DATA = os.path.join(HERE, "..", "data", "processed")
OUT_DIR = os.path.join(HERE, "..", "models", "brand_linker")
PAIRS = os.path.join(DATA, "linker_pairs.jsonl")
BENCH = os.path.join(HERE, "..", "eval", "linker_results.csv")
BASE = "sentence-transformers/all-MiniLM-L6-v2"

# --------------------------------------------------------------------------- noise
LOOKALIKE = {"o": "0", "0": "o", "l": "1", "1": "l", "i": "1", "s": "5", "5": "s", "b": "6", "6": "b",
             "g": "9", "e": "c", "c": "e", "a": "o", "u": "v", "n": "h", "m": "rn", "rn": "m", "cl": "d"}
EXTRA_WORDS = ["tab", "tablet", "tabs", "strip", "cap", "10 tablets", "mg", "ip", "film coated"]


def noisy(name, rng):
    """One realistic OCR / typing variant of a clean brand name."""
    s = name.lower()
    for _ in range(rng.choice([1, 1, 2, 2, 3])):
        op = rng.random()
        if op < 0.30:  # look-alike character
            keys = [k for k in LOOKALIKE if k in s]
            if keys:
                k = rng.choice(keys)
                idx = [m.start() for m in re.finditer(re.escape(k), s)]
                i = rng.choice(idx)
                s = s[:i] + LOOKALIKE[k] + s[i + len(k):]
        elif op < 0.45 and len(s) > 4:  # drop a letter
            i = rng.randrange(1, len(s))
            s = s[:i] + s[i + 1:]
        elif op < 0.55 and len(s) > 3:  # swap neighbours
            i = rng.randrange(0, len(s) - 1)
            s = s[:i] + s[i + 1] + s[i] + s[i + 2:]
        elif op < 0.65:  # double a letter
            i = rng.randrange(0, len(s))
            s = s[:i] + s[i] + s[i:]
        elif op < 0.75:  # remove / add spaces
            s = s.replace(" ", "", 1) if " " in s and rng.random() < 0.6 else s.replace("", " ", 1)
        elif op < 0.90:  # extra pack words
            s = f"{s} {rng.choice(EXTRA_WORDS)}"
        else:  # upper-case everything (strip printing)
            s = s.upper()
    return re.sub(r"\s+", " ", s).strip()


# --------------------------------------------------------------------------- data
def load_brands():
    from checker import norm_brand
    bs = pd.read_csv(os.path.join(DATA, "brand_salts.csv"))
    salts = bs.groupby("brand")["salt"].apply(lambda x: tuple(sorted(set(x)))).to_dict()
    by_norm = {}
    for b, s in salts.items():
        by_norm.setdefault(norm_brand(b), set()).add(s)
    # keep names whose every product has the same salts (otherwise the "right answer" is ambiguous)
    return {n: next(iter(s)) for n, s in by_norm.items() if len(s) == 1 and len(n) >= 3}


def make_data(n_train, n_test=3000, per_brand=3, seed=0):
    rng = random.Random(seed)
    brands = load_brands()
    names = sorted(brands)
    rng.shuffle(names)
    test, train = names[:n_test], names[n_test:n_test + n_train]
    with open(PAIRS, "w", encoding="utf-8") as f:
        for split, group in (("train", train), ("test", test)):
            for b in group:
                for _ in range(per_brand if split == "train" else 1):
                    q = noisy(b, rng)
                    if q != b:
                        f.write(json.dumps({"split": split, "query": q, "brand": b}) + "\n")
    print(f"{len(brands)} usable brand names. Train brands {len(train)}, test brands {len(test)} "
          f"(test brands are never seen in training). Wrote {PAIRS}")


def read_pairs(split):
    return [json.loads(line) for line in open(PAIRS, encoding="utf-8") if f'"split": "{split}"' in line]


# --------------------------------------------------------------------------- training
def train(base, epochs, batch=64, lr=2e-5, scale=20.0):
    import torch
    from sentence_transformers import SentenceTransformer

    pairs = read_pairs("train")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(base, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    print(f"Training on {len(pairs)} pairs, {epochs} epoch(s), device={device}")

    def embed(texts):
        feats = model.tokenize(texts)
        feats = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in feats.items()}
        return torch.nn.functional.normalize(model(feats)["sentence_embedding"], dim=-1)

    rng = random.Random(1)
    for ep in range(epochs):
        rng.shuffle(pairs)
        t0, total = time.time(), 0.0
        steps = 0
        for i in range(0, len(pairs), batch):
            chunk = pairs[i:i + batch]
            # MNRL needs distinct positives in a batch, otherwise a "negative" is actually correct
            seen = set()
            chunk = [p for p in chunk if not (p["brand"] in seen or seen.add(p["brand"]))]
            if len(chunk) < 2:
                continue
            q = embed([p["query"] for p in chunk])
            d = embed([p["brand"] for p in chunk])
            logits = scale * q @ d.T                       # similarity of every query to every brand
            labels = torch.arange(len(chunk), device=device)  # the right brand is on the diagonal
            loss = torch.nn.functional.cross_entropy(logits, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            steps += 1
            if steps % 100 == 0:
                print(f"  epoch {ep + 1} step {steps}: loss {total / steps:.3f} ({time.time() - t0:.0f}s)")
        print(f"epoch {ep + 1}: mean loss {total / max(steps, 1):.3f}")
    os.makedirs(OUT_DIR, exist_ok=True)
    model.save(OUT_DIR)
    print(f"Saved to {OUT_DIR}")


# --------------------------------------------------------------------------- benchmark
def coverage_at_risk(conf, correct, max_wrong=0.01):
    """Best share of queries we can answer while keeping wrong links <= max_wrong of all queries.
    Below the confidence threshold the system abstains ('Did you mean...?'), which is safe."""
    order = np.argsort(-np.asarray(conf))
    c = np.asarray(correct)[order]
    wrong = np.cumsum(~c) / len(c)
    ok = np.where(wrong <= max_wrong)[0]
    return 0.0 if len(ok) == 0 else (ok[-1] + 1) / len(c)


def threshold_at_risk(conf, correct, max_wrong=0.01):
    """Lowest confidence threshold that keeps wrong links <= max_wrong of all queries."""
    conf, c = np.asarray(conf), np.asarray(correct)
    order = np.argsort(-conf)
    wrong = np.cumsum(~c[order]) / len(c)
    ok = np.where(wrong <= max_wrong)[0]
    return float("inf") if len(ok) == 0 else float(conf[order][ok[-1]])


def rapidfuzz_candidates(queries, names, k=10):
    """The app's matcher: WRatio, minus very short candidates (see checker.lookup). Scores 0-1."""
    from rapidfuzz import fuzz, process
    from checker import norm_brand
    out = []
    for q in queries:
        q = norm_brand(q)
        raw = process.extract(q, names, scorer=fuzz.WRatio, limit=30)
        out.append([(n, sc / 100) for n, sc, _ in raw if len(n) >= 0.6 * len(q)][:k])
    return out


def embed_candidates(model_path, queries, names, k=10, batch=256):
    """Top-k brands by cosine similarity. Queries are scored in chunks to keep memory small."""
    from sentence_transformers import SentenceTransformer
    from checker import norm_brand
    m = SentenceTransformer(model_path)
    print(f"  encoding {len(names)} brand names with {model_path} ...")
    D = m.encode(names, batch_size=batch, normalize_embeddings=True, show_progress_bar=True)
    Q = m.encode([norm_brand(q) for q in queries], batch_size=batch, normalize_embeddings=True)
    out = []
    for i in range(0, len(Q), 256):
        S = Q[i:i + 256] @ D.T
        top = np.argpartition(-S, k, axis=1)[:, :k]
        for row, idx in zip(S, top):
            idx = idx[np.argsort(-row[idx])]
            out.append([(names[j], float(row[j])) for j in idx])
    return out


def hybrid(fuzzy, emb, w=0.5):
    """Re-rank the union of both candidate lists by a weighted mix of the two scores.
    A candidate only one system found gets the other system's lowest score in that list."""
    out = []
    for f, e in zip(fuzzy, emb):
        fd, ed = dict(f), dict(e)
        f0 = min(fd.values()) if fd else 0
        e0 = min(ed.values()) if ed else 0
        both = {n: w * fd.get(n, f0) + (1 - w) * ed.get(n, e0) for n in set(fd) | set(ed)}
        out.append(sorted(both.items(), key=lambda x: -x[1]))
    return out


def decide(cands, brands):
    """Top candidate + a salt-aware confidence: how far the top score is above the best candidate
    with DIFFERENT salts. Two near-equal names with the same salts are not a risk; with different
    salts they are, so the system should abstain."""
    if not cands:
        return None, -1.0
    top, sc = cands[0]
    rival = max((s for n, s in cands[1:] if brands.get(n) != brands.get(top)), default=0.0)
    return top, sc - rival


def bench(base, max_index=None):
    brands = load_brands()
    names = sorted(brands)
    test = read_pairs("test")
    if max_index and len(names) > max_index:  # smaller search space for quick runs (keeps all test answers)
        keep = {p["brand"] for p in test}
        rng = random.Random(0)
        rest = [n for n in names if n not in keep]
        names = sorted(keep | set(rng.sample(rest, max(0, max_index - len(keep)))))
    queries = [p["query"] for p in test]
    truth = [p["brand"] for p in test]

    t0 = time.time()
    cand = {"rapidfuzz (current app)": rapidfuzz_candidates(queries, names)}
    secs = {"rapidfuzz (current app)": time.time() - t0}
    for label, path in (("base model (no training)", base), ("fine-tuned model", OUT_DIR)):
        if label.startswith("fine") and not os.path.exists(OUT_DIR):
            print("(no fine-tuned model yet: run --train first)")
            continue
        t0 = time.time()
        cand[label] = embed_candidates(path, queries, names)
        secs[label] = time.time() - t0
    if "fine-tuned model" in cand:
        cand["hybrid: fuzzy + fine-tuned"] = hybrid(cand["rapidfuzz (current app)"], cand["fine-tuned model"])
        secs["hybrid: fuzzy + fine-tuned"] = secs["rapidfuzz (current app)"] + secs["fine-tuned model"]

    rows, detail = [], {"query": queries, "truth": truth}
    val = np.arange(len(queries)) % 2 == 0  # threshold is chosen on half, measured on the other half
    for name, cs in cand.items():
        preds = [decide(c, brands) for c in cs]
        # correct = same name, or a different name with exactly the same salts (clinically equivalent)
        correct = np.array([p == t or (p is not None and brands.get(p) == brands[t])
                            for (p, _), t in zip(preds, truth)])
        conf = np.array([c for _, c in preds])
        thr = threshold_at_risk(conf[val], correct[val], 0.01)
        held_ans = conf[~val] >= thr
        rows.append({"system": name, "top1_accuracy": correct.mean(),
                     "answered_at_1pct_wrong": coverage_at_risk(conf, correct, 0.01),
                     "answered_at_0.5pct_wrong": coverage_at_risk(conf, correct, 0.005),
                     "heldout_answered": held_ans.mean(),
                     "heldout_wrong": (held_ans & ~correct[~val]).mean(),
                     "seconds": round(secs[name], 1)})
        if name.startswith("hybrid"):
            os.makedirs(OUT_DIR, exist_ok=True)
            with open(os.path.join(OUT_DIR, "linker_config.json"), "w") as f:
                json.dump({"threshold": thr, "weight": 0.5, "max_wrong": 0.01}, f)
        detail[name] = [p for p, _ in preds]
        detail[name + " conf"] = np.round(conf, 3)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(BENCH), exist_ok=True)
    pd.DataFrame(detail).to_csv(BENCH, index=False)
    print(f"\n{len(test)} noisy queries of brands NEVER seen in training, searching {len(names)} names\n")
    print(df.to_string(index=False, formatters={c: "{:.1%}".format for c in df.columns if c not in
                                                ("system", "seconds")}))
    print("\nanswered_at_X_wrong = share of queries the system can answer (rest abstain) while keeping "
          "wrong links under X. Confidence = score gap to the best candidate with different salts.")
    print("heldout_* = threshold picked on one half of the queries, measured on the other half "
          "(the honest number). The hybrid threshold is saved for the app: run --index next.")
    print(f"Per-query predictions: {BENCH}")


def build_index():
    """Encode every brand name the checker knows with the fine-tuned model, once, for the app."""
    from sentence_transformers import SentenceTransformer
    from checker import Checker
    names = Checker().norm_names
    m = SentenceTransformer(OUT_DIR)
    vecs = m.encode(names, batch_size=256, normalize_embeddings=True, show_progress_bar=True)
    np.save(os.path.join(OUT_DIR, "name_vecs.npy"), vecs.astype(np.float16))
    with open(os.path.join(OUT_DIR, "names.json"), "w", encoding="utf-8") as f:
        json.dump(names, f)
    print(f"Saved {len(names)} name vectors to {OUT_DIR}. Restart the app to use the hybrid matcher.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-data", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--index", action="store_true", help="encode all brand names for the app")
    ap.add_argument("--brands", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--max-index", type=int, default=None, help="limit search space for a quick benchmark")
    a = ap.parse_args()
    if a.make_data:
        make_data(a.brands)
    if a.train:
        train(a.base, a.epochs)
    if a.bench:
        bench(a.base, a.max_index)
    if a.index:
        build_index()
    if not (a.make_data or a.train or a.bench or a.index):
        ap.print_help()
