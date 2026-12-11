"""Picks the saved memory for the 'witha' stage of hindsight_diag.py when the old memorising recipe produced none
that passes the 80% memory check.

Why: the controls need a model that really "knows" the practice answers. The old recipe's memory see-saws, so its
best state can be too weak to count.

Order of preference:
  1. pinned recipe: its end state if both memory-check numbers are 80%+, else its best round-end state at 80%+
  2. failing that, the best old-recipe round-end state of any strength (flagged WEAK in the note)

How to run (on the rented machine, in the folder with the results):  python hindsight_pick_best.py
Prints the path of the chosen file. Read-only apart from writing pick_best.txt (one line saying what and why).
"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def states(result_file: str, label: str) -> list[dict]:
    """Every saved round-end state in one swing result, with the lower of its two memory-check numbers."""
    path = HERE / result_file
    if not path.exists():
        return []
    d = json.loads(path.read_text())
    out = []
    for i, rep in enumerate(d["repeats"], 1):
        for j, rnd in enumerate(rep["rounds"]):
            if "gate" not in rnd:
                continue
            g = rnd["gate"]
            round_no = d["settings"]["bare"] + j + 1
            out.append({"score": min(g["practice_files"], g["clash_follows_memory"]), "end": j == len(rep["rounds"]) - 1,
                        "what": f"{label} recipe, repeat {i}, after round {round_no}",
                        "file": HERE / "ckpt" / f"A_seed{d['seed']}_{label}_rep{i}_round{round_no}.pt"})
    return out


pinned = [s for s in states("diag_swing_seed5_pinned.json", "pinned") if s["score"] >= 0.8]
old = states("diag_swing_seed5.json", "old")
if pinned:
    # an end state beats an earlier state; among equals the higher score wins
    best = max(pinned, key=lambda s: (s["end"], s["score"]))
    note = f"{best['what']}: memory check {best['score']:.3f} ({'end state' if best['end'] else 'not an end state'})"
else:
    best = max(old, key=lambda s: s["score"])
    note = f"WEAK: no pinned state at 80%+; best old state is {best['what']}: memory check {best['score']:.3f}"
assert best["file"].exists(), f"missing file {best['file']}"
(HERE / "pick_best.txt").write_text(note + "\n")
print(best["file"])
