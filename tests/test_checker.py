"""
Safety regression tests: known dangerous combinations the checker MUST catch.

Run from the repo root (after build_data.py and match_salts.py):
    pip install pytest
    pytest -v

If a test fails after a change, you broke something. If a test fails the first time,
read the message: it may be a real gap in the data (put it in your README).
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from checker import Checker  # noqa: E402


@pytest.fixture(scope="module")
def chk():
    return Checker()


def levels(result):
    return {i["level"] for i in result["interactions"]}


def has_pair(result, s1, s2):
    for i in result["interactions"]:
        text = (i["a"] + " " + i["b"]).lower()
        if s1 in text and s2 in text:
            return i["level"]
    return None


# ---------- Known pair interactions (should come from DDInter) ----------
KNOWN_PAIRS = [
    # (medicine 1, medicine 2, salt 1, salt 2, acceptable levels)
    ("warfarin", "aspirin", "warfarin", "aspirin", {"Major", "Moderate"}),
    ("ibuprofen", "aspirin", "ibuprofen", "aspirin", {"Major", "Moderate"}),
    ("sildenafil", "nitroglycerin", "sildenafil", "nitroglycerin", {"Major"}),
    ("simvastatin", "clarithromycin", "simvastatin", "clarithromycin", {"Major", "Moderate"}),
    ("clopidogrel", "omeprazole", "clopidogrel", "omeprazole", {"Major", "Moderate"}),
    ("tramadol", "escitalopram", "tramadol", "escitalopram", {"Major", "Moderate"}),
]


@pytest.mark.parametrize("m1,m2,s1,s2,ok_levels", KNOWN_PAIRS)
def test_known_interaction(chk, m1, m2, s1, s2, ok_levels):
    r = chk.check([m1, m2])
    lvl = has_pair(r, s1, s2)
    assert lvl is not None, f"MISSED: {s1} + {s2} produced no interaction"
    assert lvl in ok_levels, f"{s1} + {s2} came out as {lvl}, expected one of {ok_levels}"


# ---------- Duplicate salt ----------
def test_duplicate_paracetamol(chk):
    r = chk.check(["Dolo 650", "Combiflam"])
    assert "paracetamol" in r["duplicates"]


# ---------- Same drug class (works even without DDInter data) ----------
@pytest.mark.parametrize("m1,m2,cls", [
    ("ibuprofen", "aceclofenac", "NSAID painkillers"),
    ("nimesulide", "diclofenac", "NSAID painkillers"),
    ("domperidone", "levosulpiride", "Dopamine-blocking anti-vomiting / gut drugs"),
    ("alprazolam", "clonazepam", "Benzodiazepine sedatives"),
    ("pantoprazole", "rabeprazole", "Proton-pump inhibitors (acidity)"),
])
def test_same_class(chk, m1, m2, cls):
    r = chk.check([m1, m2])
    classes = {c["class"] for c in r["class_duplicates"]}
    assert cls in classes, f"{m1} + {m2} should be flagged as {cls}, got {classes}"


# ---------- Safety behaviour ----------
def test_never_calls_missing_drug_safe(chk):
    r = chk.check(["aceclofenac", "paracetamol"])
    assert "aceclofenac" in r["no_interaction_data"]


def test_abstains_on_gibberish(chk):
    r = chk.check(["xqzvbnmkl"])
    assert r["medicines"][0]["status"] == "abstain"


def test_abstention_gives_suggestions(chk):
    r = chk.check(["Ibofofen"])
    m = r["medicines"][0]
    assert m["status"] == "abstain"
    assert "ibuprofen" in m.get("suggestions", [])


def test_single_medicine_has_no_interactions(chk):
    r = chk.check(["Dolo 650"])
    assert r["interactions"] == [] and r["duplicates"] == {} and r["class_duplicates"] == []
