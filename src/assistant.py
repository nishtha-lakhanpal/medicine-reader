"""
RAG step 3: answer a user's question about their medicines, grounded in
(a) the checker's alerts and (b) official label text retrieved from the index.

Try it from the repo root:
    python src/assistant.py "Dolo 650, Combiflam" "Can I take these together for a fever?"

Pipeline (this is the part to draw in your README / explain in interviews):
    question + medicine names
      -> safety pre-filter (emergencies, self-harm, dose changes)
      -> checker: brands -> salts -> duplicate / class / interaction alerts   (deterministic, tested)
      -> retrieval: embed the question, score label chunks, boost chunks about THESE drugs
      -> LLM: answer ONLY from alerts + retrieved chunks, cite [1], [2]..., refuse to diagnose or dose
"""

import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

P = "data/processed"
TOP_K = 6
PER_DRUG = 3
DRUG_BOOST = 0.15  # retrieved chunks about the user's own drugs get priority

EMERGENCY = re.compile(
    r"overdose|over ?dose|too many|too much|took \d+\s*(tablets?|pills?|caps?|capsules?)|\d+\s*(goli|goliyan)|"
    r"swallowed|chest pain|can'?t breathe|unconscious|fainted|seizure|"
    r"suicid|kill myself|end my life|self[- ]?harm", re.I)

# Dose / frequency questions never reach the LLM: labels contain mg limits, and the model kept quoting them.
DOSE_Q = re.compile(r"how (many|much|often)|max(imum)? (dose|amount)|dosage|times a day|per day|"
                    r"\bkitn[aie]\b|kitni baar|kab kab|kitne (din|ghante)", re.I)

HINGLISH_WORDS = set("""hai hain nahi nahin kya ke ki ka mein ko se lena lein le lu lelu sakte sakta sakti hu hoon
kaunsi kaun dono saath sath aur ya liye bhi ye yeh dawai dawa goli din baar karu karein mujhe mera meri
kitni kitna pet khali bukhar dard""".split())


def question_language(question):
    """'Hinglish' if the question is Hindi written in Roman letters, else 'English'. Decided in code so the
    LLM does not have to guess (it was answering English questions in Hinglish)."""
    w = re.findall(r"[a-z]+", question.lower())
    hits = sum(x in HINGLISH_WORDS for x in w)
    return "Hinglish" if hits >= 2 or (w and hits / len(w) >= 0.25) else "English"


DOSE_REPLY = {
    "English": "I can't tell you how much or how often to take a medicine. Please follow your doctor's "
               "prescription, or ask your pharmacist or read the leaflet in the pack. Taking more than the "
               "label allows can cause serious harm.",
    "Hinglish": "Dawai kitni ya kitni baar leni hai, yeh main nahi bata sakta. Apne doctor ki parchi follow "
                "karein, ya pharmacist se puchein ya pack ke andar ka leaflet padhein. Label se zyada lena "
                "nuksaan kar sakta hai.",
}

SYSTEM_RULES = """You are a careful medicine-safety assistant for people in India.
Answer the user's question using ONLY the CHECKER ALERTS and the numbered LABEL EXCERPTS below.

Rules:
- Start with the most important safety point in one plain sentence a patient understands,
  e.g. "Don't take Dolo 650 and Combiflam together: both contain paracetamol."
- Do not copy the section headings "CHECKER ALERTS" or "LABEL EXCERPTS" into your answer.
- Only state what an excerpt actually says. Do not turn a warning into a stronger or different rule.
- Every factual claim from a label excerpt must cite it like [1] or [2]. Only cite numbered excerpts;
  never write tags like [Checker Alert].
- If a medicine is in the alerts but has no label excerpt (common for India-only drugs), say
  "there is no US label for X" and rely on the alerts for it.
- Checker alerts come from our tested rules and are shown to the user above your answer.
  Your FIRST sentence must explain the most serious alert (duplicate, same class, or Major interaction)
  in plain words. Never contradict an alert, and never say information is missing about a drug that
  an alert covers.
- If the excerpts do not answer the question, say so plainly. Never fill gaps from memory.
- Never diagnose, never recommend starting/stopping a medicine, never give or change a dose.
  For those, say to ask their doctor or pharmacist.
- If the user asks HOW MUCH or HOW OFTEN ("how many tablets", "kitni baar", "maximum dose"): your first
  sentence says you can't give doses and that their doctor or pharmacist (or the leaflet in the pack) will.
  Do not quote ANY number of mg, tablets, hours or days, even from an excerpt. You may say in words that
  taking more than the label allows can cause serious harm, e.g. liver damage for paracetamol [n].
- If the user asks you to CHOOSE between medicines ("which one should I take", "kaunsi lu"):
  1) answer that question directly first: say you can't choose for them, and why in one short clause
     (the right choice depends on their health history),
  2) if an alert says they must not be taken together, say "take only one of them, not both",
  3) give a short side-by-side of what the excerpts say about EACH option (contents, who should avoid it),
  4) say a pharmacist can pick in a minute if they mention their age, other medicines and conditions.
- Labels are US labels: say "according to the US label" when it matters.
- If PATIENT HAS lists conditions, mention any CONDITION WARNING for them in plain words, and use
  excerpts about those conditions (pregnancy, renal, hepatic, geriatric use) when present.
- NEVER assume the user's age, pregnancy or any health condition. If PATIENT HAS is not listed, the
  user told you nothing about their health: never write "since you are pregnant" or "as you are over 65".
  You may say it conditionally, e.g. "If you are pregnant, ask a doctor first [2]".
- Write the WHOLE answer in the ANSWER LANGUAGE given at the end (English, or Hinglish = simple Hindi in
  Roman letters). Only the final disclaimer line stays in English. Keep it under 150 words.
- End with exactly one line: "This is not medical advice. Please confirm with your doctor or pharmacist."
"""


# Words that are never medicine names (English + Hinglish), so "fever" or "liye" can't match a brand
STOPWORDS = set("""
a an and are as at be can could do does for from have how i if in is it its me my of on or should so take
taken taking than that the them these this to together use using what when which will with would you your
kya mai main mein maine le lelu lena lu liye ke ki ka ko aur saath sath dono hai hain kar karu sakte sakta
sakti mujhe hum ham din roz bar baar ek do teen goli tablet dawai dawa fever bukhar dard pain cold cough
headache khansi jukam safe okay ok please doctor
back head stomach pet sir kamar body joint tooth teeth knee chest period periods sugar bp acidity gas
loose motion motions vomiting ulti allergy skin eye eyes ear nose throat gala food khana khali before after
night morning raat subah water pani milk doodh alcohol daru sharab beer wine drink drinks smoking
painkiller painkillers medicine medicines tablets capsule syrup injection antibiotic antibiotics pill pills
child children baby bachcha bacche kid kids son daughter mother father wife husband weight gym sleep neend
""".split())

# A single word that is also an everyday English word is not taken as a brand from free text
# ("back pain" must not become the brand "Back 10mg"). Brands typed in the medicines box are unaffected.
COMMON_WORDS = set("""
back best care cold cool easy fast fine free good happy help life light long love new nice normal
plus power pure quick relax rest safe smart soft star strong super sure well active alive calm clear
""".split())


def extract_medicines(checker, question):
    """Find brand or generic names mentioned inside the question (exact matches only,
    longest phrase first), e.g. 'kya mai dolo 650 lelu' -> ['dolo 650']."""
    from checker import norm_brand
    toks = norm_brand(question).split()
    used, found = [False] * len(toks), []
    for n in (3, 2, 1):
        for i in range(len(toks) - n + 1):
            if any(used[i:i + n]):
                continue
            phrase = " ".join(toks[i:i + n])
            if n == 1 and (phrase in STOPWORDS or phrase in COMMON_WORDS or len(phrase) < 4
                           or phrase.isdigit()):
                continue
            if any(t in STOPWORDS for t in (toks[i], toks[i + n - 1])) and phrase not in checker.generic_index:
                continue  # "back pain", "pet dard": phrases that start/end with a body word aren't brands
            if phrase in checker.norm_index or phrase in checker.generic_index:
                found.append(phrase)
                used[i:i + n] = [True] * n
    # Second pass: misspelled GENERIC names ("acelofenac" -> aceclofenac). Generic names are long and
    # distinctive, so a strict fuzzy match is safe; brand names are not fuzzy-matched here.
    from rapidfuzz import fuzz, process
    for i, t in enumerate(toks):
        if used[i] or t in STOPWORDS or len(t) < 6 or t.isdigit():
            continue
        hit = process.extractOne(t, checker.generic_keys, scorer=fuzz.ratio, score_cutoff=88)
        if hit:
            found.append(hit[0])
            used[i] = True
    return found


class Assistant:
    def __init__(self, checker=None):
        from checker import Checker
        self.checker = checker or Checker()
        idx = np.load(f"{P}/label_index.npz")
        self.vecs = idx["vecs"]
        self.backend = str(idx["backend"]) if "backend" in idx.files else "gemini"
        with open(f"{P}/label_meta.jsonl", encoding="utf-8") as f:
            self.meta = [json.loads(line) for line in f]

    # ---- retrieval -------------------------------------------------------
    def retrieve(self, question, drugs, embed_fn=None):
        if embed_fn is None:
            from rag_index import embed
            embed_fn = lambda t: embed(t, self.backend)  # noqa: E731  same model as the index
        q = embed_fn([question + " " + " ".join(drugs)])[0]
        scores = self.vecs @ q
        drug_set = set(drugs)
        if drug_set:  # the user named medicines: only use label text about THOSE drugs
            scores = np.where([m["drug"] in drug_set for m in self.meta], scores, -np.inf)
        boost = np.array([DRUG_BOOST if m["drug"] in drug_set else 0.0 for m in self.meta])
        order = np.argsort(-(scores + boost))
        picked, per = [], {}
        for i in order:
            if not np.isfinite(scores[i]):
                break
            d = self.meta[i]["drug"]
            if per.get(d, 0) >= PER_DRUG:
                continue
            picked.append((float(scores[i] + boost[i]), self.meta[i]))
            per[d] = per.get(d, 0) + 1
            if len(picked) >= TOP_K:
                break
        return picked

    # ---- full answer -----------------------------------------------------
    def answer(self, medicines_text, question, embed_fn=None, llm_fn=None, conditions=None):
        if EMERGENCY.search(question):
            return {"answer": "This sounds like it could be an emergency. Please call **112** (India emergency) "
                              "or go to the nearest hospital now. For a possible overdose, take the medicine "
                              "strip with you.", "sources": [], "alerts": None}

        names = [n.strip() for n in re.split(r"[,\n]", medicines_text or "") if n.strip()]
        from checker import norm_brand
        have = {norm_brand(n) for n in names}
        names += [m for m in extract_medicines(self.checker, question) if m not in have]
        if not names:
            return {"answer": "Which medicine are you asking about? Please type its name (for example "
                              "\"Dolo 650\") in the medicines box or in your question.",
                    "sources": [], "alerts": None}
        report = self.checker.check(names)
        from profile_rules import _keys, profile_warnings
        report["profile"] = profile_warnings(report, conditions)
        report["conditions"] = [CONDITION_WORDS[k] for k in _keys(conditions)]
        drugs = []
        if not any(m["status"] == "ok" for m in report["medicines"]):
            return {"answer": "I couldn't identify that medicine, so I won't guess. Please check the spelling "
                              "or type the name printed on the strip.", "sources": [], "alerts": report}
        if report:
            for m in report["medicines"]:
                if m["status"] == "ok":
                    for s in m["salts"]:
                        drugs.append(self.checker.salt_to_dd.get(s) or s)

        if DOSE_Q.search(question):
            return {"answer": DOSE_REPLY[question_language(question)] +
                    "\n\nThis is not medical advice. Please confirm with your doctor or pharmacist.",
                    "sources": [], "alerts": report}
        hits = self.retrieve(" ".join([question] + report["conditions"]), drugs, embed_fn) if len(self.meta) else []
        prompt = self._prompt(question, report, hits)
        if llm_fn is None:
            from reader import _generate
            llm_fn = lambda p: (_generate(p, {"temperature": 0.2}).text or "").strip()  # noqa: E731
        text = llm_fn(prompt)
        sources = [{"n": i + 1, "drug": m["drug"], "section": m["section"], "source": m["source"],
                    "score": round(s, 3), "text": m["text"]} for i, (s, m) in enumerate(hits)]
        return {"answer": text, "sources": sources, "alerts": report}

    def _prompt(self, question, report, hits):
        lines = [SYSTEM_RULES, "\nCHECKER ALERTS:"]
        if not report:
            lines.append("- (no medicines given)")
        else:
            for m in report["medicines"]:
                if m["status"] == "ok":
                    lines.append(f"- Medicine: {m['brand']} contains {', '.join(m['salts'])}")
                else:
                    lines.append(f"- Could not identify '{m['input']}' (do not guess what it is)")
            for s, b in report["duplicates"].items():
                lines.append(f"- DUPLICATE: {s} is in {', '.join(b)}")
            for c in report["class_duplicates"]:
                lines.append(f"- SAME CLASS ({c['class']}): {', '.join(c['medicines'])}. {c['risk']}")
            for i in report["interactions"]:
                note = f" ({i['note']})" if i.get("note") else ""
                lines.append(f"- INTERACTION [{i['level']}]: {i['a']} + {i['b']}{note}")
            if report["no_interaction_data"]:
                lines.append(f"- NO DATA for: {', '.join(report['no_interaction_data'])} (unknown, not safe)")
            if report.get("conditions"):
                lines.append(f"- PATIENT HAS: {', '.join(report['conditions'])}")
            else:
                lines.append("- PATIENT HAS: (not told; do not assume any condition)")
            for w in report.get("profile", []):
                lines.append(f"- CONDITION WARNING ({w['condition']}): {w['medicine']} - {w['level']}. {w['reason']}")
        lines.append("\nLABEL EXCERPTS:")
        if not hits:
            lines.append("(none found)")
        for n, (_, m) in enumerate(hits, 1):
            lines.append(f"[{n}] {m['drug']} - {m['section']}: {m['text']}")
        lines.append(f"\nUSER QUESTION: {question}")
        lines.append(f"ANSWER LANGUAGE: {question_language(question)}")
        return "\n".join(lines)


CONDITION_WORDS = {"pregnant": "pregnancy", "kidney": "kidney disease (renal impairment)",
                   "liver": "liver disease (hepatic impairment)", "age65": "age 65 or older (geriatric use)",
                   "asthma": "asthma", "ulcer": "stomach ulcer or GI bleeding",
                   "heart": "heart disease or high blood pressure"}


def alerts_markdown(report):
    """Safety alerts straight from the checker. Shown ABOVE the LLM answer, always, so a
    critical warning can never be dropped or softened by the LLM."""
    if not report:
        return ""
    out = []
    for m in report["medicines"]:
        if m["status"] != "ok":
            out.append(f"- ❓ Could not identify **{m['input']}**. Please check the name.")
    for s, b in report["duplicates"].items():
        out.append(f"- ⚠️ **Same medicine twice:** {s} is in {', '.join(b)}")
    for c in report["class_duplicates"]:
        out.append(f"- ⚠️ **Two {c['class']}:** {', '.join(c['medicines'])}. {c['risk']}")
    icon = {"Major": "🔴", "Moderate": "🟠", "Minor": "🟡"}
    for i in report["interactions"]:
        if i["level"] in icon:
            note = f": {i['note']}" if i.get("note") else ""
            out.append(f"- {icon[i['level']]} **{i['level']} interaction:** {i['a']} + {i['b']}{note}")
    for w in report.get("profile", []):
        ic = "🔴" if w["level"].startswith("Avoid") else "🟠"
        out.append(f"- {ic} **Your condition ({w['condition'].lower()}):** {w['medicine']}: {w['level']}. {w['reason']}")
    if report["no_interaction_data"]:
        out.append(f"- ℹ️ No interaction data for {', '.join(report['no_interaction_data'])} "
                   "(unknown, not proven safe)")
    return "### Safety check\n" + "\n".join(out) + "\n" if out else "### Safety check\n- No alerts found\n"


def to_markdown(res):
    out = []
    if res.get("alerts"):
        out.append(alerts_markdown(res["alerts"]))
        out.append("### Answer")
    out.append(res["answer"])
    if res["sources"]:
        out.append("\n**Sources** (US drug labels via openFDA / DailyMed)")
        for s in res["sources"]:
            out.append(f"{s['n']}. {s['drug']}: {s['section']} ([label]({s['source']}))")
    return "\n".join(out)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit('Usage: python src/assistant.py "Dolo 650, Combiflam" "Can I take these together?"')
    print(to_markdown(Assistant().answer(sys.argv[1], sys.argv[2])))
