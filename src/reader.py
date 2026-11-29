"""
Read medicine names from a photo of a strip, box or prescription, using Gemini (vision).

Setup (once):
    pip install google-genai pillow
    Get a free API key at https://aistudio.google.com/apikey
    Create a file named .env in the medicine-reader folder with one line:
        GEMINI_API_KEY=your-key-here
    (.env is in .gitignore, so the key never goes to GitHub)

Try it:
    python src/reader.py path\\to\\photo.jpg

The model only READS text. It does not decide which medicine it is: the checker does that,
with its own confidence threshold and abstention. Keeping these two steps separate means
you can measure each one on its own (read accuracy vs linking accuracy).

Note: photos are sent to Google's API. Don't upload photos showing a patient's name.
"""

import json
import os
import re
import sys

DEFAULT_MODEL = "gemini-3.5-flash"
# Tried in order if a model times out (504) or is unavailable (404). The first one that works is kept.
FALLBACK_MODELS = ["gemini-3.5-flash", "gemini-3.1-flash-lite", "gemini-3.8-flash", "gemini-3.5-flash-lite"]
_WORKING_MODEL = None
TIMEOUT_MS = 60_000  # give up on a request after 60 s instead of hanging forever

PROMPT = """You are reading a photo of Indian medicines: a tablet strip, a medicine box,
a bottle label, or a doctor's prescription.

List every MEDICINE BRAND NAME you can read, exactly as printed (for example "Dolo 650",
"Pan 40", "Augmentin 625 Duo"). Include the strength number if it is part of the name.
If the generic/salt name is printed (for example "Paracetamol Tablets IP 650 mg"), give it too.

Rules:
- Only report text you can actually see. Never guess or fill in a name from memory.
- If a name is partly unreadable, still report what you can read and set "legible" to false.
- If an expiry date (EXP / Expiry / Use before) is printed for that medicine, copy it exactly as
  printed into "expiry" (e.g. "08/2027", "AUG 2027"); otherwise null. Never guess a date.
- Ignore manufacturer names, addresses, batch numbers and prices.

Return ONLY JSON, no other text, in this format:
{"medicines": [{"brand": "...", "generic": "... or null", "expiry": "... or null", "legible": true}]}
If no medicine name is visible, return {"medicines": []}."""


def _dotenv():
    """Read KEY=value lines from .env in the repo root (never commit .env)."""
    vals = {}
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    for path in (os.path.join(root, ".env"), os.path.join(os.getcwd(), ".env")):
        if os.path.exists(path):
            with open(path, encoding="utf-8-sig") as f:
                for line in f:
                    if "=" in line and not line.strip().startswith("#"):
                        k, v = line.split("=", 1)
                        vals.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    return vals


def _load_key():
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if key:
        return key.strip().strip('"').strip("'")
    env = _dotenv()
    return env.get("GEMINI_API_KEY") or env.get("GOOGLE_API_KEY")


def _model():
    """Model name: GEMINI_MODEL in the terminal or in .env, else the default."""
    return _WORKING_MODEL or os.environ.get("GEMINI_MODEL") or _dotenv().get("GEMINI_MODEL") or DEFAULT_MODEL


def _generate(contents, config=None):
    """Call Gemini, falling back to the next model on timeouts / unavailable models."""
    global _WORKING_MODEL
    candidates = [_model()] + [m for m in FALLBACK_MODELS if m != _model()]
    last = None
    for m in candidates:
        try:
            r = None
            for attempt in range(3):  # free tier: wait and retry on per-minute quota (429)
                try:
                    r = _client().models.generate_content(model=m, contents=contents, config=config)
                    break
                except Exception as e:
                    if ("429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)) and attempt < 2:
                        import time
                        print(f"[reader] quota hit, waiting 30 s (attempt {attempt + 1}/3)")
                        time.sleep(30)
                        continue
                    raise
            if _WORKING_MODEL != m:
                _WORKING_MODEL = m
                print(f"[reader] using model {m}")
            return r
        except Exception as e:
            msg = str(e)
            if any(code in msg for code in ("504", "DEADLINE", "404", "NOT_FOUND", "503", "UNAVAILABLE")):
                print(f"[reader] {m} failed ({msg[:40]}...), trying the next model")
                last = e
                continue
            raise  # bad key, bad request etc.: don't hide it
    raise last


_CLIENT = None


def _client():
    """One shared client for the whole run. (A temporary client gets garbage-collected
    and closed before the request is sent: 'the client has been closed' error.)"""
    global _CLIENT
    if _CLIENT is not None:
        return _CLIENT
    from google import genai  # imported here so the rest of the app works without it

    key = _load_key()
    if not key:
        raise RuntimeError("No API key found. Create a file named .env in the medicine-reader folder "
                           "containing one line:  GEMINI_API_KEY=your-key")
    _CLIENT = genai.Client(api_key=key, http_options={"timeout": TIMEOUT_MS})
    return _CLIENT


def _parse(text):
    """Pull the JSON object out of the model's reply, even if it adds ``` fences."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {"medicines": []}
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"medicines": []}
    meds = []
    for x in data.get("medicines", []):
        brand = (x.get("brand") or "").strip()
        if brand:
            meds.append({"brand": brand,
                         "generic": (x.get("generic") or None),
                         "expiry": (x.get("expiry") or None),
                         "legible": bool(x.get("legible", True))})
    return {"medicines": meds}


def read_image(path):
    """Return {"medicines": [{"brand", "generic", "legible"}, ...]} for one photo."""
    from PIL import Image

    img = Image.open(path)
    img.thumbnail((1600, 1600))  # smaller upload, still sharp enough to read
    resp = _generate([PROMPT, img], {"response_mime_type": "application/json", "temperature": 0})
    return _parse(resp.text or "")


MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def parse_expiry(text):
    """'08/2027', '8/27', 'AUG 2027', 'Aug-27', '2027-08' -> (2027, 8); unreadable -> None."""
    if not text:
        return None
    t = str(text).strip().lower()
    m = re.search(r"\b(0?[1-9]|1[0-2])\s*[/\-.]\s*(\d{4}|\d{2})\b", t)
    if m:
        y = int(m.group(2))
        return (2000 + y if y < 100 else y, int(m.group(1)))
    m = re.search(r"(\d{4})\s*[/\-.]\s*(0?[1-9]|1[0-2])\b", t)
    if m:
        return (int(m.group(1)), int(m.group(2)))
    m = re.search(r"\b([a-z]{3})[a-z]*\.?\s*[\-/ ]?\s*(\d{4}|\d{2})\b", t)
    if m and m.group(1) in MONTHS:
        y = int(m.group(2))
        return (2000 + y if y < 100 else y, MONTHS[m.group(1)])
    return None


def expiry_status(text, today=None):
    """'expired' / 'expires soon' (within 60 days) / 'ok' / 'unreadable' / None (no date printed).
    Medicines are usable until the END of the printed month."""
    import calendar
    import datetime as dt
    if not text:
        return None
    ym = parse_expiry(text)
    if not ym:
        return "unreadable"
    today = today or dt.date.today()
    last_day = dt.date(ym[0], ym[1], calendar.monthrange(ym[0], ym[1])[1])
    if last_day < today:
        return "expired"
    if (last_day - today).days <= 60:
        return "expires soon"
    return "ok"


def names_for_checker(read_result):
    """Names to send to the checker: the brand, or the generic if the brand looks unreadable."""
    out = []
    for m in read_result["medicines"]:
        out.append(m["brand"] if m["legible"] or not m["generic"] else m["generic"])
    return out


def check_key():
    """Print where the key comes from (masked) and test it with one tiny request."""
    src = "terminal variable" if (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")) else ".env file"
    k = _load_key()
    if not k:
        print("No key found. Create .env in the medicine-reader folder with: GEMINI_API_KEY=your-key")
        return
    print(f"Key source: {src}")
    print(f"Key looks like: {k[:4]}...{k[-4:]}  (length {len(k)})")
    if len(k) < 20 or " " in k or "your" in k.lower():
        print("WARNING: this does not look like a real key (too short, has spaces, or is a placeholder).")
    if src == "terminal variable":
        print("NOTE: a terminal variable overrides .env. To clear it:  set GEMINI_API_KEY=")
    try:
        import time
        print(f"Sending a test request to {_model()} (up to {TIMEOUT_MS // 1000} s)...")
        t = time.time()
        r = _generate("Reply with the word OK.")
        print(f"Test request: SUCCESS ({(r.text or '').strip()[:20]}) in {time.time() - t:.1f} s "
              f"with {_model()}. Put GEMINI_MODEL={_model()} in .env to always use it.")
    except Exception as e:
        print(f"Test request FAILED: {str(e)[:200]}")


def list_models():
    """Print the models your key can use for generateContent, flash/lite ones first."""
    names = []
    for m in _client().models.list():
        actions = getattr(m, "supported_actions", None) or []
        if not actions or "generateContent" in actions:
            names.append(m.name.replace("models/", ""))
    names.sort(key=lambda n: (not ("flash" in n or "lite" in n), n))
    print("Models you can use (put one in .env as GEMINI_MODEL=...):")
    for n in names:
        print("  " + n)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--models":
        list_models()
        sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "--check":
        check_key()
        sys.exit()
    if len(sys.argv) < 2:
        sys.exit("Usage: python src/reader.py photo.jpg [more photos...]")
    for p in sys.argv[1:]:
        r = read_image(p)
        print(f"\n{p}")
        for m in r["medicines"]:
            flag = "" if m["legible"] else "  (partly unreadable)"
            gen = f"  [generic: {m['generic']}]" if m["generic"] else ""
            print(f"  - {m['brand']}{gen}{flag}")
        if not r["medicines"]:
            print("  (no medicine names found)")
