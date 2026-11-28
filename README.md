# Medicine Reader: Indian prescription and medicine-strip reader with interaction alerts

Read a photo of an Indian medicine strip or prescription, map each brand (for example "Dolo 650") to its active salts, and warn about duplicate salts and dangerous drug interactions. When the system is not sure, it says so instead of guessing.

> Status: work in progress (Week 1). Data pipeline done; vision reading, app and evaluation coming next.

## Why this matters

India sells about 250,000 medicine brands, many sharing the same salts under different names. Patients on several prescriptions can easily take the same drug twice or combine drugs that interact. Most interaction databases use US drug names and miss drugs common in India.

## Data

| Source | What it gives | Size |
|---|---|---|
| A-Z Medicine Dataset of India (Kaggle) | Brand name to salt composition | 249,398 brands, 1,703 unique salts |
| [DDInter](https://ddinter.scbdd.com/) | Drug-drug interactions with severity | 150,254 unique pairs (Major 25,376 / Moderate 88,908 / Minor 6,157 / Unknown 29,813) |

Raw data is not committed. Download it into `data/raw/ddinter/` and `data/raw/medicines/`.

## Pipeline so far

1. `src/build_data.py` merges the 8 DDInter files, removes duplicate pairs (A-B = B-A), and splits each brand's composition into clean salt names (strengths and brackets removed).
2. `src/match_salts.py` links Indian salt names to DDInter names in four steps: exact match, synonym (paracetamol -> acetaminophen), salt-form stripping (chlorpheniramine maleate -> chlorpheniramine), and fuzzy matching for spelling variants (reviewed by hand).

## Results so far

| Metric | Value |
|---|---|
| Salts matched to DDInter | 951 of 1,703 (56%) |
| Brands covered (brand-weighted) | 75% (up from 63% with exact match only) |

### Known gap

Many drugs common in India are not in DDInter, because it is built mainly from US and international sources: aceclofenac, domperidone, nimesulide, ambroxol, etoricoxib, thiocolchicoside, sulbactam, tazobactam, guaifenesin, nandrolone and others. For these the app reports **"no interaction data available"**, never "safe".

## Roadmap

- [x] Build brand-to-salt and interaction tables
- [x] Link Indian salt names to DDInter (75% brand coverage)
- [ ] Labelled test set of 100 strip and prescription photos
- [ ] Read text with a vision-language model; measure read accuracy
- [ ] Brand linking with confidence score and abstention
- [ ] Interaction and duplicate-salt checker
- [ ] Web demo (Streamlit / Gradio on Hugging Face Spaces)
- [ ] Evaluation write-up with failure cases

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python src/build_data.py
python src/match_salts.py
```

## Disclaimer

This is a learning project, not medical advice. Always check with a doctor or pharmacist.
