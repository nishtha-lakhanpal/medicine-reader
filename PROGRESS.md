# Medicine reader: progress notes (as of Sat 28 Nov 2026, 10:40 PM IST)

Repo: https://github.com/nishtha-lakhanpal/medicine-reader (Windows, VS Code, PowerShell terminal, Python 3.14 venv)

## Done
- Data: DDInter merged (150,254 pairs); Kaggle A-Z Indian medicines -> 249,398 brands, 1,703 salts
- Salt matching to DDInter: 76% brand coverage (synonyms incl. paracetamol->acetaminophen, aspirin->acetylsalicylic acid, methylcobalamin->mecobalamin)
- Checker (src/checker.py): duplicate salts, same-drug-class (src/drug_classes.py, 12 classes),
  DDInter interactions, critical rules for DDInter gaps (PDE5+nitrate, serotonin syndrome),
  abstention + "Did you mean" suggestions, generic-name lookup
- Gradio app (app/app.py) with text input + photo upload
- Safety tests (tests/test_checker.py): 16/16 passing
- README rewritten with results and "what the tests found"

## Photo reader: first run (Sat night)
- Gemini read every brand correctly on all 68 medicines where the API answered (60 synthetic images).
  13 medicines failed only because of free-tier quota (429). Model fallback worked (3.1-flash-lite, 3.5-flash-lite).
- Linking scored 36% correct / 30% WRONG, but the scorer was too strict: "Afesan 500mg Tablet" vs label "Afesan"
  counted as wrong. Fixed eval_reader.py: correct = same brand (any pack) or same salts; API errors excluded.
- reader.py now waits 30 s and retries on quota errors.

## Next
1. Re-run `python eval\eval_reader.py` with the fixed scorer; look at every WRONG BRAND row in eval/results.csv;
   put the numbers in README (label as synthetic)
2. Add .env, eval/photos/, eval/results.csv to .gitignore; commit
3. Deploy to Hugging Face Spaces (key as a Space secret, not in files)
4. Then project #9: eval/red-team harness pointed at this app

## Sun 29 Nov 2026: safe features (all except voice input)
- Cheaper exact equivalents (src/alternatives.py, Check tab): same salts+strengths+form, per-unit price
- Expiry check: reader copies EXP date, app flags expired / within 60 days; synthetic eval scores expiry
- Patient-profile warnings (src/profile_rules.py): 32 rules, both tabs; tests/test_profile.py (7)
- Assistant eval harness (eval/eval_assistant.py, 20 cases incl. all regressions; --judge, --agreement)
- Trained brand linker (src/train_linker.py): --make-data, --train, --bench vs rapidfuzz
- Not run on the full data yet: eval_assistant numbers, linker benchmark numbers -> put in README
- Dataset ideas to add next: ONC high-priority DDI list (recall test), CDSCO banned FDCs, Beers 2023
