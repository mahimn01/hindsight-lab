"""
Idea-loop test: does "show the model what has already been found and ask for
something different" beat the other ways of getting varied correct answers?

WHAT IT DOES
  Same four checkable problems, same model and same budget (96 tries per problem)
  as forced_connection_test.py. The tries come in 12 rounds of 8. After each
  round, every new correct answer goes on a list, and the next round's prompt
  shows that list and asks for an answer that behaves differently from all of
  them. The score is the number of different correct answers found.

WHY
  It tests the "search loop with a checker and a memory" recipe against the
  numbers already measured for plain sampling, prompt hints and internal pushes.

HOW TO RUN
  cd <this folder>
  .venv/bin/python idea_loop_test.py --seed 1

WHAT IT CHANGES
  Writes idea_loop_seedN.json next to this script. Nothing else.
"""

import argparse
import json
import re
from pathlib import Path

import mlx.core as mx
from mlx_lm import load

import forced_connection_test as base

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1)
seed = ap.parse_args().seed

model, tokenizer = load(base.MODEL)
mx.random.seed(seed)
out: dict[str, dict] = {}
for task, spec in base.TASKS.items():
    found: dict[str, str] = {}  # behaviour fingerprint -> the code that produced it
    correct = 0
    for _ in range(12):
        prompt = spec["prompt"]
        if found:
            # Memory step: show every correct answer so far and ask for a new behaviour.
            listing = "\n".join(found.values())
            prompt += (" These correct answers have already been found, so yours must behave "
                       f"differently from every one of them:\n{listing}\n")
        texts = base.generate(model, tokenizer, prompt, 8, base.STEER_TEMP)
        # Checker step: only answers that pass the machine check join the list.
        for text, fp in zip(texts, base.score(task, texts)):
            if fp is None:
                continue
            correct += 1
            m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
            found.setdefault(fp, (m.group(1) if m else text).strip())
    out[task] = {"distinct": len(found), "correct": correct, "answers": list(found.values())}
    print(task, len(found), "distinct /", correct, "correct", flush=True)

out["pooled_distinct_correct"] = sum(v["distinct"] for v in out.values())
(Path(__file__).parent / f"idea_loop_seed{seed}.json").write_text(json.dumps(out, indent=2))
print("pooled", out["pooled_distinct_correct"])
