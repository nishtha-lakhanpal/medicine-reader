"""Patient-profile warning tests. Run: pytest tests/"""
import os
import sys
 
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from profile_rules import AVOID, profile_warnings  # noqa: E402
 
 
def report(*meds):
    return {"medicines": [{"status": "ok", "brand": b, "salts": list(s)} for b, s in meds]}
 
 
def conds(ws):
    return {(w["medicine"], w["condition"]) for w in ws}
 
 
def test_no_conditions_no_warnings():
    assert profile_warnings(report(("Combiflam", ["ibuprofen", "paracetamol"])), []) == []
 
 
def test_nsaid_kidney_is_avoid():
    ws = profile_warnings(report(("Combiflam", ["ibuprofen", "paracetamol"])), ["kidney"])
    assert ws and ws[0]["level"] == AVOID and ws[0]["salt"] == "ibuprofen"
 
 
def test_app_labels_accepted():
    ws = profile_warnings(report(("Dolo 650", ["paracetamol"])), ["Liver disease"])
    assert conds(ws) == {("Dolo 650", "Liver disease")}
 
 
def test_salt_suffix_still_matches():
    ws = profile_warnings(report(("Nexito 10", ["escitalopram oxalate"]), ("Alprax", ["alprazolam"])), ["age65"])
    assert ("Alprax", "Age 65 or older") in conds(ws)
 
 
def test_word_boundary():
    # 'aspirin' rule must not fire on an unrelated salt that merely contains letters of another drug
    assert profile_warnings(report(("X", ["paracetamolx"])), ["liver"]) == []
 
 
def test_pregnancy_ace_arb():
    ws = profile_warnings(report(("Telma 40", ["telmisartan"])), ["pregnant"])
    assert ws and ws[0]["level"] == AVOID
 
 
def test_unidentified_medicine_ignored():
    r = {"medicines": [{"status": "unknown", "input": "xyz"}]}
    assert profile_warnings(r, ["kidney"]) == []
 