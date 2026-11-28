"""
Same-class (therapeutic duplication) rules.

Two medicines from the same class taken together is often risky even when no
pair-level interaction is recorded, and DDInter misses many drugs common in India
(aceclofenac, nimesulide, etoricoxib, domperidone, levosulpiride, thiocolchicoside...).

Salt names are lowercase, as produced by build_data.py. Add Indian spellings too.
This list is a starting point written for a learning project: review it against a
pharmacology reference (e.g. the WHO ATC index) before relying on it.
"""

DRUG_CLASSES = {
    "NSAID painkillers": {
        "members": {"ibuprofen", "aceclofenac", "diclofenac", "nimesulide", "etoricoxib",
                    "naproxen", "ketorolac", "mefenamic acid", "piroxicam", "lornoxicam",
                    "indomethacin", "celecoxib", "etodolac", "dexketoprofen", "ketoprofen",
                    "flurbiprofen", "meloxicam"},
        "risk": "Two NSAIDs together raise the risk of stomach bleeding and kidney damage.",
    },
    "Opioid painkillers": {
        "members": {"tramadol", "tapentadol", "codeine", "morphine", "oxycodone", "fentanyl",
                    "buprenorphine", "dextropropoxyphene"},
        "risk": "Two opioids together raise the risk of dangerous drowsiness and slowed breathing.",
    },
    "Benzodiazepine sedatives": {
        "members": {"alprazolam", "clonazepam", "lorazepam", "diazepam", "etizolam",
                    "chlordiazepoxide", "nitrazepam", "clobazam"},
        "risk": "Two sedatives together can cause excessive drowsiness and slowed breathing.",
    },
    "SSRI antidepressants": {
        "members": {"escitalopram", "sertraline", "fluoxetine", "paroxetine", "citalopram",
                    "fluvoxamine", "dapoxetine"},
        "risk": "Two SSRIs together raise the risk of serotonin syndrome.",
    },
    "Proton-pump inhibitors (acidity)": {
        "members": {"omeprazole", "pantoprazole", "rabeprazole", "esomeprazole", "lansoprazole",
                    "dexlansoprazole"},
        "risk": "Two acid-reducers of the same type add no benefit; usually a duplicate prescription.",
    },
    "Dopamine-blocking anti-vomiting / gut drugs": {
        "members": {"domperidone", "levosulpiride", "metoclopramide", "itopride"},
        "risk": "Combining these raises the risk of heart-rhythm and movement side effects.",
    },
    "Antihistamines (allergy / cold)": {
        "members": {"cetirizine", "levocetirizine", "chlorpheniramine", "chlorphenamine",
                    "fexofenadine", "loratadine", "desloratadine", "bilastine", "hydroxyzine",
                    "diphenhydramine", "pheniramine", "promethazine", "cyproheptadine"},
        "risk": "Two antihistamines together add drowsiness; common in combined cold medicines.",
    },
    "Fluoroquinolone antibiotics": {
        "members": {"ciprofloxacin", "ofloxacin", "levofloxacin", "norfloxacin", "moxifloxacin",
                    "gatifloxacin", "prulifloxacin"},
        "risk": "Two antibiotics of the same class are almost always a duplicate prescription.",
    },
    "Macrolide antibiotics": {
        "members": {"azithromycin", "clarithromycin", "erythromycin", "roxithromycin"},
        "risk": "Two antibiotics of the same class are almost always a duplicate prescription.",
    },
    "Blood thinners (bleeding risk)": {
        "members": {"warfarin", "acenocoumarol", "clopidogrel", "aspirin", "prasugrel",
                    "ticagrelor", "apixaban", "rivaroxaban", "dabigatran", "heparin",
                    "enoxaparin", "cilostazol"},
        "risk": "Combining blood thinners raises bleeding risk; only take together if a doctor planned it.",
    },
    "Sulfonylureas (diabetes)": {
        "members": {"glimepiride", "gliclazide", "glipizide", "glibenclamide", "glyburide"},
        "risk": "Two sulfonylureas together raise the risk of dangerously low blood sugar.",
    },
    "Muscle relaxants": {
        "members": {"thiocolchicoside", "chlorzoxazone", "tizanidine", "methocarbamol",
                    "baclofen", "cyclobenzaprine", "eperisone", "metaxalone"},
        "risk": "Two muscle relaxants together add drowsiness and weakness.",
    },
}

# salt -> class name, for fast lookup
SALT_TO_CLASS = {s: c for c, info in DRUG_CLASSES.items() for s in info["members"]}


# ---------------------------------------------------------------------------
# Critical cross-class rules: well-known dangerous combinations that DDInter
# is missing (found by the regression tests). Checked in addition to DDInter.
# ---------------------------------------------------------------------------
SSRIS = DRUG_CLASSES["SSRI antidepressants"]["members"]

CRITICAL_RULES = [
    {
        "name": "PDE5 inhibitor + nitrate",
        "a": {"sildenafil", "tadalafil", "vardenafil", "avanafil", "udenafil"},
        "b": {"nitroglycerin", "glyceryl trinitrate", "isosorbide mononitrate",
              "isosorbide dinitrate", "isosorbide-5-mononitrate", "nicorandil", "amyl nitrite"},
        "level": "Major",
        "risk": "Can cause a sudden, dangerous drop in blood pressure.",
    },
    {
        "name": "Serotonin syndrome risk",
        "a": SSRIS | {"venlafaxine", "desvenlafaxine", "duloxetine", "clomipramine", "imipramine"},
        "b": {"tramadol", "tapentadol", "linezolid", "selegiline", "rasagiline", "pethidine",
              "meperidine", "methylene blue", "fentanyl"},
        "level": "Major",
        "risk": "Can cause serotonin syndrome (agitation, fever, fast heart rate, seizures).",
    },
]
