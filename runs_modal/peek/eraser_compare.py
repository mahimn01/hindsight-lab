"""Read-only look at the eraser arm and the slow controls of the five-seed table (why does seed 10 differ?).
Run from the project folder: .venv/bin/python runs_modal/peek/eraser_compare.py   (changes nothing)"""
import json
from pathlib import Path
O = Path("runs_modal/out")
def L(p):
    try: return json.loads(p.read_text())
    except Exception: return None
def ms(x): return "  - " if x is None else f"{100*x:4.0f}"
def num(x): return x["answer"] if isinstance(x, dict) else x
def line(tag, r, cells):
    l = r["practice_loss"]; m = lambda a, b: sum(l[a:b]) / max(1, len(l[a:b]))
    out = f"   {tag}: err {l[0]:5.2f} | {m(1,5):5.2f} {m(5,10):5.2f} {m(10,20):5.2f} {m(20,40):5.2f} {m(40,70):5.2f} {m(70,100):5.2f} | first95 {str(r['first_step_at_95']):>4} end {ms(r['end_new_files']['answer'])} steps {r['steps_run']}"
    for cn in cells:
        c = r.get("cells", {}).get(cn)
        if c: out += f"\n        [{cn}] new files {ms(c['new_files_right'])} own {ms(num(c['practice_files']))} plain {ms(c['bare_recall'])} notes {ms(c['recall_after_unrelated_notes'])} clash-mem {ms(c['clash_follows_memory'])} clash-notes {ms(c['clash_follows_notes'])} reading {ms(c['reading'])}"
    return out
for s in (1, 5, 7, 9, 10):
    d = O / f"s2_seed{s}_controls"
    e = L(d/"eraser.json")
    print(f"seed {s}")
    if e:
        keys = [k for k in e if k not in ("task","code","machine","loaded","size")]
        print("   eraser:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.items() if k in keys and not isinstance(v, (dict, list))})
        for k in keys:
            if isinstance(e[k], dict) and k not in ("law",):
                print("     ", k, json.dumps(e[k])[:400])
    for p in (0, 1):
        r = L(d/f"A18_erased_p{p}.json")
        if r: print(line(f"erased p{p}", r, ["as_trained_eraser_on", "eraser_off"]))
    for tag, job, name in (("A18 on N files p0", "A18", "A18_on_Ns_files_p0"), ("A18 on N files p1", "A18", "A18_on_Ns_files_p1"), ("N18 on A files p0", "N18", "N18_on_As_files_p0"), ("N18 on A files p1", "N18", "N18_on_As_files_p1"),
                           ("no memory", "N18", "no_memory_p0"), ("wrong-memory", "A18", "A18_wrong_memory_files_p0")):
        r = L(O / f"s2_seed{s}_{job}" / f"{name}.json")
        if r: print(line(tag, r, []))
