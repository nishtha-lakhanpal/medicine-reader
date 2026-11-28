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
    for m in res["medicines"]:
        flag = "" if m["legible"] else " *(partly unreadable)*"
        lines.append(f"- {m['brand']}{flag}")
    return names_for_checker(res), lines


def run(text, image=None):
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
    inputs=[
        gr.Textbox(lines=6, label="Medicine names (one per line)",
                   placeholder="Dolo 650\nCombiflam\nEcosprin 75"),
        gr.Image(type="filepath", label="Or upload a photo of a strip, box or prescription"),
    ],
    outputs=gr.Markdown(),
    title="Medicine Interaction Checker (India)",
    description="Type the brand names, or upload a photo of your medicine strips. The checker finds the active salts, "
                "warns if the same salt appears twice, and flags known drug interactions.",
    examples=[["Dolo 650\nCombiflam\nEcosprin 75", None]],
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
