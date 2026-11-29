"""
Make a labelled test set of synthetic medicine-strip images, so you can measure the photo
reader without taking photos. Brand names come from your real data (brand_salts.csv).
 
Each image looks like a foil strip or a box label: brand name in large print, the generic
name and strength in small print, plus clutter (manufacturer, batch no., price, expiry).
Images get 3 difficulty levels: clean, medium (rotation, blur, glare) and hard (more blur,
low contrast, perspective tilt). Some images show 2 medicines side by side.
 
Run from the repo root:
    python eval/make_synthetic.py --n 60
Creates:
    eval/photos/syn_XXX.png
    eval/labels.csv   (image, brands, difficulty)
 
Later, add a few real photos to eval/photos and eval/labels.csv to check the synthetic
results hold up on real ones. Say clearly in your README which numbers are synthetic.
"""
 
import argparse
import os
import random
import re
 
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
 
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "photos")
DATA = os.path.join(HERE, "..", "data", "processed", "brand_salts.csv")
 
FONT_CANDIDATES_BOLD = ["arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"]
FONT_CANDIDATES = ["arial.ttf", "Arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"]
 
 
def font(size, bold=False):
    for name in (FONT_CANDIDATES_BOLD if bold else FONT_CANDIDATES):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)
 
 
def clean_brand(b):
    """'Cilonest 10mg Tablet' -> 'Cilonest', 'Dolo 650 Tablet' -> 'Dolo 650' (the big print on a strip)."""
    s = re.sub(r"\b(tablet|tablets|capsule|capsules|syrup|suspension|injection|cream|gel|drops|"
               r"ointment|solution|oral|dry|kit|powder|sachet|lotion|spray)\b.*$", "", b, flags=re.I)
    unit = r"\d+(\.\d+)?\s*(mg|mcg|gm|g|iu|ml|%)"
    s = re.sub(rf"\b{unit}(\s*/\s*{unit})*", "", s, flags=re.I)  # drop "10mg", "100mg/325mg"
    return re.sub(r"\s+", " ", s).strip(" -/")
 
 
def random_expiry():
    """30% already expired (2024-2026), the rest in the future."""
    if random.random() < 0.3:
        return f"{random.randint(1, 12):02d}/{random.choice([2024, 2025, 2026])}"
    return f"{random.randint(1, 12):02d}/{random.choice([2027, 2028, 2029])}"
 
 
def draw_label(brand, salts, expiry, w=900, h=420):
    foil = random.choice([(200, 200, 205), (215, 210, 200), (190, 205, 215), (235, 235, 235)])
    ink = random.choice([(180, 20, 30), (20, 60, 150), (20, 110, 60), (40, 40, 40), (120, 30, 120)])
    img = Image.new("RGB", (w, h), foil)
    d = ImageDraw.Draw(img)
    # foil texture: faint pill bumps
    for x in range(60, w, 150):
        for y in (60, h - 60):
            d.ellipse([x - 40, y - 25, x + 40, y + 25], outline=tuple(max(0, c - 25) for c in foil), width=3)
    d.text((40, 110), brand, font=font(random.randint(58, 80), bold=True), fill=ink)
    generic = " + ".join(s.title() for s in salts[:3])
    num = re.search(r"\b(\d{1,4})\b", brand)  # "Dolo 650" -> 650 mg, so the label is consistent
    strength = f"{num.group(1)} mg" if num else random.choice(["500 mg", "40 mg", "10 mg", "250 mg"])
    d.text((40, 205), f"{generic} Tablets IP {strength}", font=font(26), fill=(50, 50, 50))
    clutter = [f"Mfd. by: {random.choice(['Micro Labs', 'Cipla', 'Sun Pharma', 'Lupin', 'Mankind', 'Alkem'])} Ltd.",
               f"B.No. {random.choice('ABCDEFGH')}{random.randint(1000, 9999)}   "
               f"EXP {expiry}   "
               f"MRP Rs.{random.randint(15, 250)}.{random.randint(0, 99):02d}"]
    d.text((40, 255), clutter[0], font=font(20), fill=(70, 70, 70))
    d.text((40, 285), clutter[1], font=font(20), fill=(70, 70, 70))
    return img
 
 
def degrade(img, level):
    if level == "clean":
        return img
    angle = random.uniform(-8, 8) if level == "medium" else random.uniform(-18, 18)
    img = img.rotate(angle, expand=True, fillcolor=(120, 110, 100))
    if level == "hard":  # perspective-ish squeeze
        w, h = img.size
        img = img.resize((int(w * random.uniform(0.75, 0.9)), h))
    # glare: bright blotch
    g = Image.new("L", img.size, 0)
    gd = ImageDraw.Draw(g)
    x, y = random.randint(0, img.width), random.randint(0, img.height)
    r = random.randint(60, 180)
    gd.ellipse([x - r, y - r // 2, x + r, y + r // 2], fill=random.randint(80, 170))
    g = g.filter(ImageFilter.GaussianBlur(40))
    img = Image.composite(Image.new("RGB", img.size, (255, 255, 255)), img, g)
    img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.6, 1.4) if level == "medium" else random.uniform(1.5, 2.6)))
    if level == "hard":
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.5, 0.75))
    arr = np.array(img).astype(np.int16)
    arr += np.random.normal(0, 6 if level == "medium" else 12, arr.shape).astype(np.int16)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60, help="number of images")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
 
    bs = pd.read_csv(DATA)
    salts = bs.groupby("brand")["salt"].apply(list)
    # common brands only (names people actually have at home): brands whose salts are widely used
    pool = [b for b in salts.index if 3 <= len(clean_brand(b)) <= 18]
    os.makedirs(OUT, exist_ok=True)
 
    rows = []
    levels = ["clean", "medium", "hard"]
    for i in range(args.n):
        level = levels[i % 3]
        k = 2 if random.random() < 0.3 else 1
        chosen = random.sample(pool, k)
        exps = [random_expiry() for _ in chosen]
        tiles = [draw_label(clean_brand(b), salts[b], e) for b, e in zip(chosen, exps)]
        canvas = Image.new("RGB", (900, 420 * k + 30 * (k - 1)), (120, 110, 100))
        for j, t in enumerate(tiles):
            canvas.paste(t, (0, j * 450))
        img = degrade(canvas, level)
        name = f"syn_{i:03d}.png"
        img.save(os.path.join(OUT, name))
        rows.append({"image": name, "brands": ";".join(clean_brand(b) for b in chosen),
                     "expiry": ";".join(exps), "difficulty": level})
 
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "labels.csv"), index=False)
    print(f"Wrote {args.n} images to {OUT} and labels to eval/labels.csv")
 
 
if __name__ == "__main__":
    main()
 