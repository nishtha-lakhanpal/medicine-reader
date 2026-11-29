"""
Patient-profile warnings: "this medicine needs care if you have condition X".

Deterministic rules (no LLM), written conservatively. They never say a medicine is safe;
they only add warnings. Sources: AGS Beers Criteria 2023 for the 65+ rules, and standard
contraindications printed on drug labels for the rest. Review against the original
sources before relying on them.

Use:
    from profile_rules import profile_warnings
    warnings = profile_warnings(checker_report, ["kidney", "age65"])
"""

import re

from drug_classes import DRUG_CLASSES

# key -> label shown in the app
CONDITIONS = {
    "pregnant": "Pregnant or trying to get pregnant",
    "kidney": "Kidney disease",
    "liver": "Liver disease",
    "age65": "Age 65 or older",
    "asthma": "Asthma",
    "ulcer": "Stomach ulcer or past stomach bleeding",
    "heart": "Heart disease or high blood pressure",
}
LABEL_TO_KEY = {v: k for k, v in CONDITIONS.items()}

AVOID = "Avoid unless your doctor has said it is OK"
ASK = "Check with your doctor or pharmacist first"

NSAIDS = DRUG_CLASSES["NSAID painkillers"]["members"]
OPIOIDS = DRUG_CLASSES["Opioid painkillers"]["members"]
BENZOS = DRUG_CLASSES["Benzodiazepine sedatives"]["members"]
QUINOLONES = DRUG_CLASSES["Fluoroquinolone antibiotics"]["members"]
SULFONYLUREAS = DRUG_CLASSES["Sulfonylureas (diabetes)"]["members"]
THINNERS = DRUG_CLASSES["Blood thinners (bleeding risk)"]["members"]
FIRST_GEN_ANTIHISTAMINES = {"chlorpheniramine", "chlorphenamine", "diphenhydramine", "promethazine",
                            "hydroxyzine", "cyproheptadine", "pheniramine", "triprolidine", "doxylamine"}
ACE_ARB = {"ramipril", "enalapril", "lisinopril", "perindopril", "captopril", "telmisartan", "losartan",
           "olmesartan", "valsartan", "irbesartan", "candesartan"}
STATINS = {"atorvastatin", "rosuvastatin", "simvastatin", "pravastatin"}
RELAXANTS = {"chlorzoxazone", "methocarbamol", "cyclobenzaprine", "carisoprodol", "orphenadrine", "metaxalone"}
DECONGESTANTS = {"phenylephrine", "pseudoephedrine"}

# (drugs, condition, level, reason, basis)
RULES = [
    (NSAIDS, "kidney", AVOID, "NSAID painkillers can make kidney damage worse.", "drug label"),
    (NSAIDS, "ulcer", AVOID, "NSAID painkillers can cause stomach bleeding.", "drug label"),
    (NSAIDS, "heart", ASK, "NSAID painkillers can raise blood pressure and heart-attack risk.", "drug label"),
    (NSAIDS, "asthma", ASK, "NSAID painkillers can trigger asthma attacks in some people.", "drug label"),
    (NSAIDS, "pregnant", AVOID, "NSAID painkillers can harm the baby, especially after 20 weeks.", "drug label"),
    (NSAIDS, "age65", ASK, "Higher risk of stomach bleeding and kidney injury in older adults.", "Beers 2023"),
    ({"aspirin"}, "ulcer", AVOID, "Aspirin can cause stomach bleeding.", "drug label"),
    ({"aspirin"}, "asthma", ASK, "Aspirin can trigger asthma attacks in some people.", "drug label"),
    (THINNERS - {"aspirin"}, "ulcer", ASK, "Blood thinners raise the risk of bleeding from an ulcer.", "drug label"),
    ({"warfarin", "acenocoumarol"}, "pregnant", AVOID, "Can cause birth defects and bleeding in the baby.", "drug label"),
    ({"paracetamol", "acetaminophen"}, "liver", ASK, "Paracetamol is processed by the liver; liver disease raises the risk of damage.", "drug label"),
    ({"nimesulide"}, "liver", AVOID, "Nimesulide has been linked to liver injury.", "drug label"),
    (OPIOIDS, "age65", ASK, "Opioids cause drowsiness, confusion and falls in older adults.", "drug label"),
    (OPIOIDS, "pregnant", ASK, "Opioids in pregnancy can affect the baby.", "drug label"),
    (BENZOS, "age65", AVOID, "Sedatives raise the risk of confusion, falls and fractures in older adults.", "Beers 2023"),
    (BENZOS, "pregnant", ASK, "Sedatives in pregnancy can affect the baby.", "drug label"),
    (FIRST_GEN_ANTIHISTAMINES, "age65", ASK, "Drowsy-type antihistamines can cause confusion and constipation in older adults.", "Beers 2023"),
    (QUINOLONES, "age65", ASK, "Higher risk of tendon rupture in older adults.", "drug label"),
    (QUINOLONES, "pregnant", ASK, "These antibiotics are usually avoided in pregnancy.", "drug label"),
    (SULFONYLUREAS, "age65", ASK, "Higher risk of dangerously low blood sugar in older adults.", "Beers 2023"),
    (SULFONYLUREAS, "kidney", ASK, "Kidney disease raises the risk of low blood sugar.", "drug label"),
    ({"metformin"}, "kidney", ASK, "Metformin builds up when kidneys are weak.", "drug label"),
    ({"domperidone"}, "heart", ASK, "Domperidone can affect heart rhythm.", "drug label"),
    ({"metoclopramide"}, "age65", ASK, "Can cause movement problems, more often in older adults.", "Beers 2023"),
    (RELAXANTS, "age65", ASK, "Muscle relaxants cause drowsiness and falls in older adults.", "Beers 2023"),
    (ACE_ARB, "pregnant", AVOID, "These blood-pressure medicines can seriously harm the baby.", "drug label"),
    (STATINS, "pregnant", AVOID, "Cholesterol medicines are not used in pregnancy.", "drug label"),
    (STATINS, "liver", ASK, "Statins can affect the liver.", "drug label"),
    ({"isotretinoin"}, "pregnant", AVOID, "Causes severe birth defects.", "drug label"),
    ({"doxycycline", "tetracycline", "minocycline"}, "pregnant", AVOID, "Can affect the baby's teeth and bones.", "drug label"),
    ({"propranolol"}, "asthma", AVOID, "Can tighten the airways.", "drug label"),
    (DECONGESTANTS, "heart", ASK, "Decongestants can raise blood pressure.", "drug label"),
]


def _keys(conditions):
    """Accept keys ('kidney') or app labels ('Kidney disease')."""
    out = []
    for c in conditions or []:
        k = c if c in CONDITIONS else LABEL_TO_KEY.get(c)
        if k and k not in out:
            out.append(k)
    return out


def _matches(salt, drugs):
    """'escitalopram oxalate' matches 'escitalopram'; 'paracetamol' does not match 'para'."""
    s = salt.lower()
    return any(re.search(rf"\b{re.escape(d)}\b", s) for d in drugs)


def profile_warnings(report, conditions):
    """List of {medicine, salt, condition, level, reason, basis} for identified medicines."""
    keys = _keys(conditions)
    if not report or not keys:
        return []
    out, seen = [], set()
    for m in report["medicines"]:
        if m["status"] != "ok":
            continue
        for salt in m["salts"]:
            for drugs, cond, level, reason, basis in RULES:
                if cond in keys and _matches(salt, drugs) and (m["brand"], cond, reason) not in seen:
                    seen.add((m["brand"], cond, reason))
                    out.append({"medicine": m["brand"], "salt": salt, "condition": CONDITIONS[cond],
                                "level": level, "reason": reason, "basis": basis})
    out.sort(key=lambda w: w["level"] != AVOID)  # strongest first
    return out


def to_markdown(warnings, conditions):
    if not _keys(conditions):
        return ""
    lines = ["### For your health conditions"]
    if not warnings:
        lines.append("- No condition-specific warnings in our rules. This does **not** mean it is safe for "
                     "you: tell your doctor or pharmacist about your conditions.")
    for w in warnings:
        icon = "🔴" if w["level"] == AVOID else "🟠"
        lines.append(f"- {icon} **{w['medicine']}** ({w['salt']}) with *{w['condition'].lower()}*: "
                     f"{w['level']}. {w['reason']} _({w['basis']})_")
    return "\n".join(lines)
