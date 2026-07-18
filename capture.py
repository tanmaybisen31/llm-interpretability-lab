"""
capture.py — Run the logit lens on the preset questions and bake the results
into index.html so the page is fully self-contained (opens by double-click).

For LIVE custom text instead, run:  python server.py
"""

import json
import re
import lens

# The four questions, each chosen to exercise a different KIND of cognition.
# 'answer' is the expected word the UI highlights in green.
QUESTIONS = [
    {"prompt": "The capital of France is", "type": "factual recall",        "answer": "Paris"},
    {"prompt": "2 + 2 = ",                 "type": "arithmetic",            "answer": "4"},
    {"prompt": "The opposite of hot is",   "type": "semantic relation",     "answer": "cold"},
    {"prompt": "She put on her coat because it was very",
                                           "type": "common-sense reasoning", "answer": "cold"},
]


def main():
    print("Loading models (cached after first run)...")
    bundles = lens.load_models()

    data = {"models": {}}
    for key, bundle in bundles.items():
        print(f"\n=== {bundle['name']} ===")
        questions_out = []
        num_layers = None
        for q in QUESTIONS:
            res = lens.logit_lens(bundle, q["prompt"])
            num_layers = res["num_layers"]
            winner = res["layers"][-1]["top"][0]["token"].strip()
            print(f"  [{q['type']:<22}] {q['prompt']!r:50} -> {winner!r}")
            questions_out.append({**q, "layers": res["layers"]})
        data["models"][key] = {"name": bundle["name"], "num_layers": num_layers,
                               "questions": questions_out}

    # Canonical, human-readable copy.
    with open("flow_data.json", "w") as f:
        json.dump(data, f, indent=2)

    # Bake the data INTO index.html between the marker comments, so the page is
    # self-contained (browsers block loading sibling files from file://).
    payload = json.dumps(data).replace("</", "<\\/")        # can't terminate </script>
    payload = payload.replace(" ", "\\u2028").replace(" ", "\\u2029")
    block = "/*FLOW_DATA_START*/\nwindow.FLOW_DATA = " + payload + ";\n/*FLOW_DATA_END*/"
    html = open("index.html").read()
    html = re.sub(r"/\*FLOW_DATA_START\*/.*?/\*FLOW_DATA_END\*/", lambda _: block, html, flags=re.S)
    with open("index.html", "w") as f:
        f.write(html)

    print("\nWrote flow_data.json and embedded data into index.html")


if __name__ == "__main__":
    main()
