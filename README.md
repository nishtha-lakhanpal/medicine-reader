# Medicine Reader: Indian prescription and medicine-strip reader with interaction alerts

Read a photo of an Indian medicine strip or prescription, map each brand (for example "Dolo 650") to its active salts, and warn about duplicate salts and dangerous drug interactions. When the system is not sure, it says so instead of guessing.

> Status: work in progress. Data pipeline, interaction checker, web app and safety tests done (16/16 passing). Photo reading coming next.

## Why this matters

India sells about 250,000 medicine brands, many sharing the same salts under different names. Patients on several prescriptions can easily take the same drug twice or combine drugs that interact. Most interaction databases use US drug names and miss drugs common in India.

## Data

| Source | What it gives | Size |
|---|---|---|
| A-Z Medicine Dataset of India (Kaggle) | Brand name to salt composition | 249,398 brands, 1,703 unique salts |
| [DDInter](https://ddinter.scbdd.com/) | Drug-drug interactions with severity | 150,254 unique pairs (Major 25,376 / Moderate 88,908 / Minor 6,157 / Unknown 29,813) |

Raw data is not committed. Download it into `data/raw/ddinter/` and `data/raw/medicines/`.

## How it works

1. `src/build_data.py` merges the 8 DDInter files, removes duplicate pairs (A-B = B-A), and splits each brand's composition into clean salt names.
2. `src/match_salts.py` links Indian salt names to DDInter names: exact match, synonyms (paracetamol -> acetaminophen, aspirin -> acetylsalicylic acid), salt-form stripping (escitalopram oxalate -> escitalopram), and hand-reviewed fuzzy matching.
3. `src/checker.py` takes brand or generic names and reports, in order of safety:
    - **Duplicate salts**: the same drug in two medicines (e.g. paracetamol in Dolo 650 and Combiflam)
    - **Same drug class**: e.g. two NSAID painkillers, even when DDInter has no data for one of them (`src/drug_classes.py`, 12 classes)
    - **Pair interactions** from DDInter, sorted Major > Moderate > Minor
    - **Critical rules**: dangerous pairs DDInter is missing (see below)
    - **No interaction data**: listed explicitly, never shown as "safe"
4. **Abstention**: if a name is ambiguous or unclear, the checker refuses to guess and offers "Did you mean" suggestions. Example: "dolo" is refused because Dolo (paracetamol) and Dolol (tramadol) are equally close.
5. `app/app.py` is a Gradio web app around the checker.

## Results

| Metric | Value |
|---|---|
| Salts matched to DDInter | 952 of 1,703 (56%) |
| Brands covered (brand-weighted) | 76% (up from 63% with exact match only) |
| Safety regression tests | 16 / 16 passing |

### Example

Input: `Dolo 650`, `Combiflam`, `Ecosprin 75`

- Duplicate salt: **paracetamol** in Dolo 650 and Combiflam
- **Major**: ibuprofen (Combiflam) + aspirin (Ecosprin 75)

### What the tests found

The safety tests (`tests/test_checker.py`) caught three issues that manual testing missed:

1. DDInter lists aspirin as "acetylsalicylic acid", so aspirin interactions were silently missed until a synonym was added.
2. Typing a generic name like "escitalopram" failed because Indian data stores "escitalopram oxalate".
3. **DDInter has no entry for sildenafil + nitroglycerin or tramadol + escitalopram**, both well-known dangerous combinations. A curated critical-rules layer (PDE5 inhibitor + nitrate; serotonin-syndrome combinations) now covers these.

### Known gap

Many drugs common in India are not in DDInter: aceclofenac, domperidone, nimesulide, ambroxol, etoricoxib, thiocolchicoside, sulbactam, tazobactam, guaifenesin, nandrolone and others. The same-class check partly covers them (e.g. aceclofenac + ibuprofen is flagged as two NSAIDs). Otherwise the app reports **"no interaction data available"**, never "safe". The class and critical-rule lists are curated for a learning project and should be checked against a pharmacology reference such as the WHO ATC index.

## Roadmap

- [x] Build brand-to-salt and interaction tables
- [x] Link Indian salt names to DDInter (76% brand coverage)
- [x] Interaction checker with abstention, same-class check and critical rules
- [x] Gradio web app
- [x] Safety regression tests (16/16)
- [ ] Labelled test set of 100 strip and prescription photos
- [ ] Read text with a vision-language model; measure read accuracy
- [ ] Deploy on Hugging Face Spaces
- [ ] Evaluation write-up with failure cases

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python src/build_data.py
python src/match_salts.py
pytest -v                     # safety tests
python app/app.py             # web app at http://127.0.0.1:7860
```

## Disclaimer

This is a learning project, not medical advice. Always check with a doctor or pharmacist.
