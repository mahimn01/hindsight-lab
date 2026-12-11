"""Read-only look at the bare-facts practice runs of the five-seed table: why does seed 10 block where others learn?
Prints, per run, the starting error, the early error curve and what the run ended up doing. Run from the project
folder: .venv/bin/python runs_modal/peek/bare_compare.py   (changes nothing)"""
import json
from pathlib import Path
O = Path("runs_modal/out")
def L(p):
    try: return json.loads(p.read_text())
    except Exception: return None
def ms(x): return "  - " if x is None else f"{100*x:4.0f}"
def num(x): return x["answer"] if isinstance(x, dict) else x
print("BARE-FACTS memories. Per run: first-step error; mean error steps 2-5, 6-10, 11-20, 21-40; first step at 95; end new files;")
print("  after practice (as trained): own files right / facts plain / facts after notes / clash follows memory / reading")
for s in (1, 5, 7, 9, 10):
    d = O / f"s2_seed{s}_bare"
    gA, gN = L(d/"gate_A14.json"), L(d/"gate_N14.json")
    if gA: print(f"seed {s} A14 before practice: plain {ms(gA['recall']['wording1'])} after notes {ms(gA['recall']['wording3'])} reading {ms(gA['reading'])} in-file(own files) {ms(gA['gate']['practice_files'])} | clash follows memory {ms(gA['gate']['clash_follows_memory'])} | own-files error {gA['gate']['practice']['loss']:.2f} | answers own files with: nearest-note stone {ms(gA['gate']['practice']['nearest'])}, another note's stone {ms(gA['gate']['practice']['other_note'])}, stone on no note {ms(gA['gate']['practice']['absent'])}")
    if gN: print(f"seed {s} N14 before practice: plain {ms(gN.get('recall_N'))} after notes {ms(gN.get('recall_N_after_notes'))} reading {ms(gN['reading'])} in-file(own files) {ms(gN.get('knownN_files_right'))}")
    for name in ("A14_knows_its_files", "A14_on_Ns_files", "N14_knows_its_files", "N14_on_As_files"):
        for p in (0, 1, 2):
            r = L(d/f"{name}_p{p}.json")
            if not r: continue
            l = r["practice_loss"]; c = r["cells"]["as_trained"]
            m = lambda a, b: sum(l[a:b]) / max(1, len(l[a:b]))
            who = name[0]
            own = num(c["practice_files"]) if who == "A" else c.get("knownN_files_right")
            plain = c["bare_recall"] if who == "A" else c.get("recall_N"); notes = c["recall_after_unrelated_notes"] if who == "A" else c.get("recall_N_after_notes")
            print(f"   {name}_p{p}: err {l[0]:5.2f} | {m(1,5):5.2f} {m(5,10):5.2f} {m(10,20):5.2f} {m(20,40):5.2f} | first95 {str(r['first_step_at_95']):>4} end {ms(r['end_new_files']['answer'])} | own {ms(own)} plain {ms(plain)} notes {ms(notes)} clash-mem {ms(c['clash_follows_memory'])} reading {ms(c['reading'])} | steps {r['steps_run']}")
