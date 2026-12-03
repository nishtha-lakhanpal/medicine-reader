"""
Web app for the medicine checker.
 
Run from the repo root:
    pip install gradio
    python app/app.py
Then open the link it prints (http://127.0.0.1:7860).
"""
 
import os
import sys
 
import gradio as gr
 
HERE = os.path.dirname(os.path.abspath(__file__))
# Works both locally (app/app.py) and on Hugging Face Spaces (app.py at the repo root)
for p in (os.path.join(HERE, "..", "src"), os.path.join(HERE, "src")):
    sys.path.insert(0, p)
from checker import Checker  # noqa: E402
 
print("Loading data (a few seconds)...")
CHECKER = Checker()
 
LEVEL_ICON = {"Major": "🔴 Major", "Moderate": "🟠 Moderate", "Minor": "🟡 Minor"}
 
 
def read_photo(image_path):
    """Returns (names, markdown lines) from a photo, or ([], [error line])."""
    try:
        from reader import names_for_checker, read_image
        res = read_image(image_path)
    except Exception as e:
        return [], [f"### Read from photo\n- ⚠️ Could not read the photo: {e}"]
    lines = ["### Read from photo"]
    if not res["medicines"]:
        lines.append("- No medicine names found. Try a sharper, closer photo of the name.")
    from reader import expiry_status
    for m in res["medicines"]:
        flag = "" if m["legible"] else " *(partly unreadable)*"
        st = expiry_status(m.get("expiry"))
        exp = {"expired": f" · 🔴 **EXPIRED** ({m.get('expiry')}): do not use",
               "expires soon": f" · 🟠 expires soon ({m.get('expiry')})",
               "ok": f" · expiry {m.get('expiry')}",
               "unreadable": " · expiry date unclear, check the strip"}.get(st, "")
        lines.append(f"- {m['brand']}{flag}{exp}")
    return names_for_checker(res), lines
 
 
_ALTS = "not loaded"
 
 
def alternatives_markdown(medicines):
    """Cheaper same-composition products for each identified brand ('' if none / not built)."""
    global _ALTS
    if _ALTS == "not loaded":
        try:
            from alternatives import Alternatives
            _ALTS = Alternatives()
        except FileNotFoundError:
            _ALTS = None
            print("products.csv missing: run `python src/alternatives.py --build` to enable price comparison")
    if _ALTS is None:
        return ""
    from alternatives import to_markdown as alt_md
    parts = []
    for m in medicines:
        if m["status"] != "ok":
            continue
        res = _ALTS.find(m["brand"], k=3)
        if res and res["alternatives"]:
            parts.append(alt_md(res).split("\n\n*Same salts")[0])
    if not parts:
        return ""
    return "\n\n".join(parts) + ("\n\n*Same salts, strengths and form. Ask your pharmacist before "
                                  "switching: release type and inactive ingredients can differ.*")
 
 
def run(text, image=None, conditions=None):
    names = [line.strip() for line in (text or "").replace(",", "\n").splitlines() if line.strip()]
    photo_lines = []
    if image:
        photo_names, photo_lines = read_photo(image)
        names += photo_names
    if len(names) < 1:
        return "\n".join(photo_lines + ["Enter a medicine name or upload a photo."])
    r = CHECKER.check(names)
    out = photo_lines + ["\n### Medicines"]
    for m in r["medicines"]:
        if m["status"] == "ok":
            out.append(f"- **{m['input']}** → {m['brand']} · {', '.join(m['salts'])}")
        else:
            sug = m.get("suggestions")
            hint = f" Did you mean: {', '.join(sug)}?" if sug else " Please check the spelling."
            out.append(f"- **{m['input']}** → ⚠️ Not sure which medicine this is.{hint}")
 
    serious = [i for i in r["interactions"] if i["level"] in LEVEL_ICON]
    unknown = [i for i in r["interactions"] if i["level"] not in LEVEL_ICON]
 
    out.append("\n### Same medicine taken twice")
    if r["duplicates"]:
        for s, brands in r["duplicates"].items():
            out.append(f"- ⚠️ **{s}** is in {', '.join(brands)}")
    else:
        out.append("- None found")
 
    out.append("\n### Same type of drug")
    if r["class_duplicates"]:
        for c in r["class_duplicates"]:
            out.append(f"- ⚠️ **{c['class']}**: {', '.join(c['medicines'])}. {c['risk']}")
    else:
        out.append("- None found")
 
    out.append("\n### Interactions")
    if serious:
        for i in serious:
            note = f" — {i['note']}" if i.get("note") else ""
            out.append(f"- {LEVEL_ICON[i['level']]}: {i['a']} + {i['b']}{note}")
    else:
        out.append("- No known Major, Moderate or Minor interactions found")
 
    if unknown:
        pairs = sorted({f"{i['a'].split(' (')[-1].rstrip(')')} + {i['b'].split(' (')[-1].rstrip(')')}"
                        for i in unknown})
        out.append("\n### Ask a pharmacist (severity unknown)")
        out.append(f"- Our interaction database lists these pairs without a severity: {'; '.join(pairs)}. "
                   "Mention them to your pharmacist.")
 
    if r["no_interaction_data"]:
        out.append(f"\n### No interaction data\n- {', '.join(r['no_interaction_data'])}: "
                   "not in our database. This does **not** mean they are safe together.")
 
    from profile_rules import profile_warnings, to_markdown as profile_md
    prof = profile_md(profile_warnings(r, conditions), conditions)
    if prof:
        out.append("\n" + prof)
 
    alt = alternatives_markdown(r["medicines"])
    if alt:
        out.append("\n### Cheaper exact equivalents\n" + alt)
 
    out.append("\n---\n*Learning project, not medical advice. Always check with a doctor or pharmacist.*")
    return "\n".join(out)
 
 
_ASSISTANT = None
 
 
def ask(medicines, question, conditions=None):
    """RAG tab: answer a question grounded in checker alerts + retrieved label text."""
    global _ASSISTANT
    if not (question or "").strip():
        return "Type a question, e.g. *Can I take these together for a fever?*"
    try:
        from assistant import Assistant, to_markdown
        if _ASSISTANT is None:
            _ASSISTANT = Assistant(checker=CHECKER)
        return to_markdown(_ASSISTANT.answer(medicines, question, conditions=conditions))
    except FileNotFoundError:
        return ("The label index is not built yet. Run `python src/rag_fetch.py` and "
                "`python src/rag_index.py` first.")
    except Exception as e:
        return f"Sorry, something went wrong: {e}"
 
 
from profile_rules import CONDITIONS  # noqa: E402
 
 
def PROFILE_BOX():
    return gr.CheckboxGroup(list(CONDITIONS.values()), label="Your health conditions (optional)",
                            info="Used only to add warnings. Nothing is saved.")
 
 
check_tab = gr.Interface(
    fn=run,
    inputs=[
        gr.Textbox(lines=6, label="Medicine names (one per line)",
                   placeholder="Dolo 650\nCombiflam\nEcosprin 75"),
        gr.Image(type="filepath", label="Or upload a photo of a strip, box or prescription"),
        PROFILE_BOX(),
    ],
    outputs=gr.Markdown(),
    title="Medicine Interaction Checker (India)",
    description="Type the brand names, or upload a photo of your medicine strips. The checker finds the active salts, "
                "warns if the same salt appears twice, and flags known drug interactions.",
    examples=[["Dolo 650\nCombiflam\nEcosprin 75", None, []],
              ["Combiflam", None, [CONDITIONS["kidney"], CONDITIONS["age65"]]]],
    flagging_mode="never",
)
 
ask_tab = gr.Interface(
    fn=ask,
    inputs=[
        gr.Textbox(lines=3, label="Your medicines (comma or one per line)", placeholder="Dolo 650, Combiflam"),
        gr.Textbox(lines=2, label="Your question (English or Hinglish)",
                   placeholder="Can I take these together for a fever?"),
        PROFILE_BOX(),
    ],
    outputs=gr.Markdown(),
    title="Ask about your medicines",
    description="Answers use our safety checks plus official drug-label text, with sources. "
                "It will not diagnose or suggest doses.",
    examples=[["Dolo 650, Combiflam", "Can I take these together for a fever?", []],
              ["Ecosprin 75, Combiflam", "Kya ye dono saath mein le sakte hain?", []],
              ["Combiflam", "Can I take this for back pain?", [CONDITIONS["pregnant"]]]],
    flagging_mode="never",
)
 
demo = gr.TabbedInterface([check_tab, ask_tab], ["Check medicines", "Ask a question"],
                          title="Medicine Safety Checker (India)")
 
if __name__ == "__main__":
    demo.launch()
 