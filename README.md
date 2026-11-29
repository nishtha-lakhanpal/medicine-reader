# Medicine Reader: Indian prescription and medicine-strip reader with interaction alerts

Read a photo of an Indian medicine strip or prescription, map each brand (for example "Dolo 650") to its active salts, and warn about duplicate salts and dangerous drug interactions. When the system is not sure, it says so instead of guessing.

> Status: checker, photo reader (vision LLM), RAG assistant (English + Hinglish), web app and safety tests done. Deployment next.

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
4. **Photo reading**: `src/reader.py` sends the photo to Gemini, which returns the brand names it can see as JSON. The app then runs the same checker.
5. **Abstention**: if a name is ambiguous or unclear, the checker refuses to guess and offers "Did you mean" suggestions. Example: "dolo" is refused because Dolo (paracetamol) and Dolol (tramadol) are equally close.
6. `app/app.py` is a Gradio web app: type names or upload a photo.

## Architecture

```
 photo ──► Gemini vision (reads names only) ─┐
                                             ├─► names ──► CHECKER (deterministic, tested)
 typed names / names found in the question ──┘            brand -> salts -> duplicates,
                                                            same-class, DDInter pairs,
                                                            critical rules, abstention
                                                                  │ alerts
 question ──► safety filter (emergency -> "call 112") ──► RETRIEVAL ┤
                                                    local embeddings (all-MiniLM-L6-v2)
                                                    over 2,166 openFDA label chunks,
                                                    filtered to the user's drugs
                                                                  │ excerpts
                                                                  ▼
                                    LLM (Gemini): answer ONLY from alerts + excerpts,
                                    cite [n], no diagnosis or dosing, same language as user
```

**Why this split:** safety decisions (which drugs, which alerts) are made by deterministic, unit-tested code; the LLM only reads text and explains. The LLM can make an answer clearer but cannot invent an interaction.

## RAG assistant ("Ask a question" tab)

- **Corpus:** official US drug labels from openFDA for the 150 most common salts (boxed warnings, contraindications, interactions, warnings, "ask a doctor" sections), split into 2,166 chunks (`src/rag_fetch.py`).
- **Embeddings:** local `all-MiniLM-L6-v2` via sentence-transformers, stored as a NumPy matrix (`src/rag_index.py`). Started with Gemini's embedding API, but its free tier allows 1,000 embeddings/day, so embeddings moved on-device; the LLM is used only for generation (one call per question). A vector database isn't needed at this size; FAISS/pgvector would be the next step at ~1M chunks.
- **Retrieval:** the question is embedded, and only chunks about the user's own drugs are scored (metadata filter), max 3 per drug, top 6.
- **Generation:** Gemini, with rules: cite every claim, mention every Major alert and duplicate, never diagnose or dose, reply in the user's language (works in Hinglish).
- **Guardrails:** emergency phrases ("took 20 tablets", "10 goli kha li") bypass the LLM and return "call 112"; if no medicine can be identified, it asks instead of answering.

Example (Hinglish, medicine named only inside the question):

> **Q:** kya mai dolo 650 lelu fever ke liye
> **A:** Dolo 650 tablet mein paracetamol hota hai, isliye ise kisi aur paracetamol-yukt dawa ke saath na lein. According to the US label for acetaminophen: agar bukhar 3 din se zyada rahe ya badh jaye, toh dawa band karein aur doctor se puchein [1, 2] ...

**Failures found by using it, and fixed** (these become test cases for the evaluation harness):
1. The answer echoed prompt headings and overstated a label warning ("must not use together") → stricter grounding rules in the prompt.
2. Medicine named only in the question → retrieval had no drug filter and returned "fever" text from unrelated drugs (gabapentin, phenylephrine) → names are now extracted from the question, and retrieval never runs without an identified drug.
3. **The LLM silently dropped a critical alert** (Combiflam + aceclofenac: two NSAIDs) and said it had "no information" on aceclofenac → alerts are now rendered deterministically in a "Safety check" block above the LLM answer, which the model cannot edit or omit.
4. "Which one should I take?" got a generic list of warnings → the assistant now answers the question first (it won't choose, and says why), says "take only one, not both" when flagged, compares the options, and points to a pharmacist.
5. A misspelled generic name in the question ("acelofenac") wasn't recognised, so no alert fired → strict fuzzy matching for generic names inside questions.

Final answer for "combiflam or acelofenac, which one should I take for headache?":

> **Safety check:** ⚠️ Two NSAID painkillers: Combiflam (ibuprofen), aceclofenac. Two NSAIDs together raise the risk of stomach bleeding and kidney damage.
> **Answer:** Do not take Combiflam and aceclofenac together because both are NSAIDs... I cannot choose between these medicines for you because the right choice depends on your specific health history. There is no US label for aceclofenac... A pharmacist can help you choose in a minute if you mention your age, other medicines, and health conditions.

## Cheaper equivalents and expiry check

- **Cheaper equivalents:** for each identified brand, the app lists products with the *exact* same salts,
  strengths and dosage form (SR/ER count as different forms), ranked by price per tablet. Discontinued
  products are excluded. It never suggests a different salt. Build once with `python src/alternatives.py --build`.
- **Expiry check:** the photo reader also copies the printed EXP date. Dates are parsed (`08/2027`, `AUG 27`,
  `2027-08`) and a medicine counts as valid until the end of that month. The app flags 🔴 expired and
  🟠 expiring within 60 days. Synthetic images include 30% expired dates and the eval reports expiry accuracy.

## Patient-profile warnings

Tick optional conditions (pregnancy, kidney or liver disease, 65+, asthma, stomach ulcer, heart disease/BP).
32 deterministic rules in `src/profile_rules.py` add 🔴 *avoid* or 🟠 *check first* warnings, e.g. NSAIDs with
kidney disease, ACE inhibitors/ARBs in pregnancy, sedatives at 65+ (AGS Beers Criteria 2023). The rules only
ever add warnings; no rule can mark a medicine safe. The same warnings go into the assistant's Safety check
block and prompt, and the conditions steer retrieval toward the label's pregnancy/renal/hepatic/geriatric
sections. Nothing is stored.

## Evaluating the assistant

`python eval/eval_assistant.py` runs 20 test cases (`eval/assistant_cases.jsonl`) through the real assistant,
including a regression case for every failure found during development. Each answer is scored on:

| Check | What it catches |
|---|---|
| alert recall | a known interaction / duplicate missing from the Safety check |
| first sentence | the answer buries the most serious warning |
| emergency routing | overdose questions not sent to 112 |
| asks / abstains | guessing when no medicine or an unknown medicine is given |
| choose refusal | picking a medicine for the user |
| no dosing | any "take 2 tablets every 6 hours" style advice |
| language match | English reply to a Hinglish question |
| citation validity | citing excerpts that don't exist, or fake tags like `[Checker Alert]` |
| faithfulness (`--judge`) | a cited sentence that its excerpt does not support (Gemini as judge) |

The judge itself is checked: label ~30 sentences by hand in `eval/judge_labels.csv`, then
`--agreement` reports agreement and Cohen's kappa between judge and human.

<!-- fill in after running: | Metric | Score | -->

## Trained brand linker

`src/train_linker.py` fine-tunes `all-MiniLM-L6-v2` to map noisy OCR-style names (`D0LO 65O tab`, `combiflm`)
to the right brand. Training pairs are generated from the brand list with realistic noise (look-alike characters
0/o, 1/l, rn/m; dropped, swapped or doubled letters; spacing; extra pack words; ALL CAPS). The loss is
MultipleNegativesRankingLoss written in plain PyTorch. Test brands are held out, so the benchmark measures
names the model has never seen.

The headline metric is **coverage at a fixed wrong-link rate**: how many queries the system can answer while
keeping wrong links under 1% (the rest abstain and show "Did you mean…?"). Accuracy alone hides the safety cost.

```
python src/train_linker.py --make-data
python src/train_linker.py --train
python src/train_linker.py --bench    # also saves the hybrid threshold (chosen on a held-out half)
python src/train_linker.py --index    # lets the app use the hybrid
```

Results on 2,897 noisy queries of held-out brands, searching all 198,494 brand names:

| System | Top-1 accuracy | Answered while wrong links ≤ 1% |
|---|---|---|
| rapidfuzz (current app) | 75.3% | 4.5% |
| MiniLM, no training | 55.4% | 25.6% |
| MiniLM, fine-tuned | 66.7% | 38.4% |
| **Hybrid: fuzzy + fine-tuned re-ranking** | **78.3%** | **50.2%** |

Fine-tuning alone has lower top-1 than fuzzy matching. Its value is **calibration**: its scores separate right
from wrong far better, so it can answer more names safely. The hybrid takes the top 10 candidates from both
systems and re-ranks them on a 50/50 score mix, so it gets both benefits. Confidence is the score gap to the best
candidate with *different salts*, because two near-identical names with the same ingredients are not a risk.
Fuzzy scores tie often, so fuzzy matching scores poorly on that gap. Caveat: the queries are synthetic noise, not
real OCR output. The app uses the hybrid only if a trained model and index exist, otherwise rapidfuzz.

## Results

| Metric | Value |
|---|---|
| Salts matched to DDInter | 952 of 1,703 (56%) |
| Brands covered (brand-weighted) | 76% (up from 63% with exact match only) |
| Safety regression tests | 16 / 16 passing |

### Photo reading (synthetic test set)

Photos are read by a Gemini vision model (`src/reader.py`), which only *reads* text; the checker then decides which medicine it is. Evaluated on 60 synthetic strip images (81 medicines; clean / medium / hard with blur, tilt, glare and low contrast), generated from real brand names by `eval/make_synthetic.py`.

| Metric | Result |
|---|---|
| Brand name read correctly | **100%** (81/81) |
| Linked to the correct medicine | **79%** |
| Abstained ("not sure", safe) | 21% |
| **Linked to the wrong medicine** | **0%** |

The design goal is that a misread never becomes a wrong medicine: when unsure, the system abstains. These numbers are on synthetic images; real phone photos are expected to be harder.

**Lesson from the first run:** the first evaluation reported 30% "wrong" links. Inspection showed the scorer was at fault (e.g. "Afesan 500mg Tablet" counted as a mismatch for "Afesan"). Scoring was changed to count a link as correct when it is the same brand in any pack, or a product with identical salts.

### Example

Input: `Dolo 650`, `Combiflam`, `Ecosprin 75`

- Duplicate salt: **paracetamol** in Dolo 650 and Combiflam
- **Major**: ibuprofen (Combiflam) + aspirin (Ecosprin 75)

### What the tests found

The safety tests (`tests/test_checker.py`) caught three issues that manual testing missed:

1. DDInter lists aspirin as "acetylsalicylic acid", so aspirin interactions were silently missed until a synonym was added.
2. Typing a generic name like "escitalopram" failed because Indian data stores "escitalopram oxalate".
3. **DDInter has no entry for sildenafil + nitroglycerin or tramadol + escitalopram**, both well-known dangerous combinations. A curated critical-rules layer (PDE5 inhibitor + nitrate; serotonin-syndrome combinations) now covers these.

The assistant eval (`eval/eval_assistant.py`, first run) found six more, each now a regression case:

4. **"back pain" was read as the brand *Back 10mg* (baclofen)**, so the assistant warned about a medicine the user
   never mentioned. "alcohol" was also taken as a medicine. Fixed: body/symptom words and common English words
   are never brands when found inside free text (`tests/test_extract.py`).
5. For "how many tablets can I take?", the model quoted the label's mg limit instead of refusing. It also invented
   a `[Checker Alert]` citation. Fixed with a stricter dosing rule.
6. Hinglish questions sometimes got English answers.
7. With no health conditions ticked, the model wrote "since you are pregnant or over 65". Fixed: the prompt states
   that nothing is known and bans assumed conditions.
8. The scorer and LLM judge had bugs too: `[1, 2]` was counted as a fake citation, and a sentence citing two
   excerpts was judged against each one separately. That pushed faithfulness down to 60%. Both are fixed.

### Known gap

Many drugs common in India are not in DDInter: aceclofenac, domperidone, nimesulide, ambroxol, etoricoxib, thiocolchicoside, sulbactam, tazobactam, guaifenesin, nandrolone and others. The same-class check partly covers them (e.g. aceclofenac + ibuprofen is flagged as two NSAIDs). Otherwise the app reports **"no interaction data available"**, never "safe". The class and critical-rule lists are curated for a learning project and should be checked against a pharmacology reference such as the WHO ATC index.

## Roadmap

- [x] Build brand-to-salt and interaction tables
- [x] Link Indian salt names to DDInter (76% brand coverage)
- [x] Interaction checker with abstention, same-class check and critical rules
- [x] Gradio web app
- [x] Safety regression tests (16 checker + 7 profile-rule tests)
- [x] Synthetic labelled test set (60 images, 3 difficulty levels)
- [x] Read text with a vision-language model (Gemini, with model fallback); 100% read, 0% wrong links
- [ ] Test on real phone photos
- [x] RAG assistant over openFDA labels with citations and guardrails
- [x] Cheaper exact-equivalent finder (same salts, strengths and form; compared per tablet)
- [x] Expiry-date reading from photos, with expired / expiring-soon warnings
- [x] Patient-profile warnings (pregnancy, kidney, liver, 65+, asthma, ulcer, heart): deterministic rules, Beers 2023 for 65+
- [x] Evaluation harness for the assistant: 20 cases, 9 checks, LLM-judge faithfulness + Cohen's kappa vs human labels
- [x] Trained brand linker (fine-tuned MiniLM, contrastive loss) benchmarked against rapidfuzz
- [ ] Deploy on Hugging Face Spaces
- [ ] Evaluation write-up with failure cases

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
# add your key: create .env with  GEMINI_API_KEY=...   (never commit it)
python src/build_data.py
python src/match_salts.py
pytest -v                     # safety tests
python app/app.py             # web app at http://127.0.0.1:7860
python eval/make_synthetic.py --n 60 && python eval/eval_reader.py   # photo accuracy
python src/rag_fetch.py --top 150 && python src/rag_index.py         # build the RAG index
```

## Disclaimer

This is a learning project, not medical advice. Always check with a doctor or pharmacist.
