"""Regression tests for finding medicine names inside a question. Run: pytest tests/"""
import os
import sys
import types
 
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from assistant import extract_medicines  # noqa: E402
 
# Tiny fake checker: 'back' and 'alcohol' are real product names in the Indian dataset
CK = types.SimpleNamespace(norm_index={"back": 1, "back 10mg": 1, "alcohol": 1, "dolo 650": 1, "combiflam": 1},
                           generic_index={"aceclofenac": 1, "paracetamol": 1},
                           generic_keys=["aceclofenac", "paracetamol"])
 
 
def test_back_pain_is_not_a_brand():  # found by eval: "back pain" became the brand Back 10mg (baclofen)
    assert extract_medicines(CK, "Can I take both for back pain?") == []
 
 
def test_alcohol_is_not_a_medicine():  # found by eval: answered about "alcohol" instead of asking
    assert extract_medicines(CK, "Is it safe to take painkillers with alcohol?") == []
 
 
def test_real_names_still_found():
    assert extract_medicines(CK, "kya mai dolo 650 lelu") == ["dolo 650"]
    assert set(extract_medicines(CK, "Can I take acelofenac with Combiflam?")) == {"combiflam", "aceclofenac"}
    assert extract_medicines(CK, "paracetamol for back pain") == ["paracetamol"]
 