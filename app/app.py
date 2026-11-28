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


def run(text):
    names = [line.strip() for line in text.replace(",", "\n").splitlines() if line.strip()]
    if len(names) < 1:
        return "Enter at least one medicine name."
    r = CHECKER.check(names)
    out = ["### Medicines"]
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
        out.append("\n### Ask a pharmacist (severity unknown)")
        for i in unknown:
            out.append(f"- {i['a']} + {i['b']}")

    if r["no_interaction_data"]:
        out.append(f"\n### No interaction data\n- {', '.join(r['no_interaction_data'])}: "
                   "not in our database. This does **not** mean they are safe together.")

    out.append("\n---\n*Learning project, not medical advice. Always check with a doctor or pharmacist.*")
    return "\n".join(out)


demo = gr.Interface(
    fn=run,
    inputs=gr.Textbox(lines=6, label="Medicine names (one per line)",
                      placeholder="Dolo 650\nCombiflam\nEcosprin 75"),
    outputs=gr.Markdown(),
    title="Medicine Interaction Checker (India)",
    description="Type the brand names from your medicine strips. The checker finds the active salts, "
                "warns if the same salt appears twice, and flags known drug interactions.",
    examples=[["Dolo 650\nCombiflam\nEcosprin 75"]],
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
