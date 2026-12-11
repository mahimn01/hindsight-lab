"""
Builds the chart page for the hindsight diagnostics (the follow-up to the pilot, 2026-12-10).

WHAT IT DOES
  Reads the diagnostic result files in runs_torch/ and writes one self-contained web page (no internet needed):
    1. Line chart: the memory check through the four long memorising rounds, for two runs that started from the
       identical saved state (and for the pinned recipe, if it was run).
    2. Line charts: the score on brand-new case files as practice goes on, with the Adam method and with plain
       SGD, for the model that never knew the answers and for the two "knows" models.
    3. Table of small bars: the same "knows" model practising on three kinds of material (the absent-or-useless probe).
    4. Table of small bars: the restore audit (memorised facts and the unseen rule, with the memory switched on).
  Every figure has a hover read-out and a "show the numbers" table underneath. Figures whose result files do not
  exist are left out.

WHY
  Figure 1 is the root cause of the 4%-against-90% swing in one picture. Figures 2 to 4 are the controls the review
  asked for.

HOW TO RUN
  cd <this folder>
  .venv/bin/python hindsight_diag_chart.py

WHAT IT CHANGES
  Writes runs_torch/hindsight_diag_chart.html. Read-only otherwise. Places no orders and touches no accounts.
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
SRC = HERE / "runs_torch"
SEED = 5


def load(name: str) -> dict | None:
    """One result file, or None if that stage never ran."""
    path = SRC / name
    return json.loads(path.read_text()) if path.exists() else None


def swing_figure() -> dict | None:
    """Figure 1: the memory check after every 40 long steps and at the end of every round, per run."""
    old, first = load(f"diag_swing_seed{SEED}.json"), load(f"diag_pod1_l40s/diag_swing_seed{SEED}.json")
    if not old:
        return None
    start = 100 * first["gate_after_bare_rounds"]["practice_files"] if first else None
    pinned = load(f"diag_swing_seed{SEED}_pinned.json")
    series, labels, xlab = {}, {}, {0: "Start: the saved state after round 14"}
    runs = [(f"old{i}", f"Old recipe, run {i}", rep, old) for i, rep in enumerate(old["repeats"], 1)]
    if pinned:
        runs += [(f"pin{i}", "Pinned recipe" + (f", run {i}" if len(pinned["repeats"]) > 1 else ""), rep, pinned)
                 for i, rep in enumerate(pinned["repeats"], 1)]
    for key, label, rep, d in runs[:3]:                       # at most three lines (three validated colours)
        bare = d["settings"]["bare"]
        pts = [(0, start)] if start is not None else []
        for c in rep["checks"]:
            x = (c["round"] - bare - 1) * 250 + c["step"]
            pts.append((x, 100 * c["practice"]["answer"]))
            xlab[x] = f"Round {c['round']}, after {c['step']} long steps"
        for j, rnd in enumerate(rep["rounds"]):
            if "gate" in rnd:
                x = (j + 1) * 250
                pts.append((x, 100 * rnd["gate"]["practice_files"]))
                xlab[x] = f"End of round {bare + j + 1}"
        series[key], labels[key] = sorted(pts), label
    ends = [f"{labels[k]} {series[k][-1][1]:.0f}%" for k in series]
    return {"type": "lines", "title": "Two runs from the identical starting point ended at 7% and 76%",
            "sub": "Both runs began from the same saved weights and saw the same examples in the same order on the same machine. "
                   "The line is the memory check: how many of its own practice files the model answers from memory. "
                   "It see-saws inside each run, and the two runs part within the first 40 steps.",
            "axis": "Across: the four long memorising rounds (250 steps each; the last 50 of each round are bare facts). "
                    "Up: share of practice files answered from memory (60 files inside a round, 100 to 200 at each round's end).",
            "legend": [[k, labels[k]] for k in series],
            "panels": [{"title": "", "note": "", "xmax": 1000, "ticks": [[0, "start"], [250, "round 15"], [500, "16"], [750, "17"], [1000, "18"]],
                        "series": series, "xlab": {str(k): v for k, v in xlab.items()}, "guess": None,
                        "aria": "Memory check through the long rounds. Ends: " + ", ".join(ends)}],
            "table_note": "Share of the model's own practice files answered with the memorised stone."}


def curve_points(arm: dict, start: float | None) -> list:
    pts = [(0, 100 * start)] if start is not None else []
    return sorted(pts + [(int(k), 100 * v) for k, v in arm["curve"].items()])


def practice_figure() -> dict | None:
    """Figure 2: learning curves on brand-new files, one small chart per training method."""
    ctl, strong, weak = load(f"diag_controls_seed{SEED}.json"), load(f"diag_witha_seed{SEED}.json"), load(f"diag_low/diag_witha_seed{SEED}.json")
    if not ctl or not (strong or weak):
        return None
    labels = {"fresh": "Never knew the answers"}
    if strong:
        labels["strong"] = f"Knows, uses memory in {100 * strong['know_before_practice']['practice_files']:.0f}% of files"
    if weak:
        labels["weak"] = f"Knows, uses memory in {100 * weak['know_before_practice']['practice_files']:.0f}% of files"
    panels = []
    for method, tag, title in (("adam", "Adam", "Adam (the pilot's method)"), ("sgd", "SGD", "Plain SGD (the skipped control)")):
        series = {}
        fresh = ctl.get(f"fresh_{method}")
        if fresh:
            series["fresh"] = curve_points(fresh, ctl["N_before_practice"]["test"]["answer"] if "test" in ctl.get("N_before_practice", {}) else None)
        for key, w in (("strong", strong), ("weak", weak)):
            arm = (w or {}).get(f"know_{method}")
            if arm:
                series[key] = curve_points(arm, w["know_before_practice"]["test"]["answer"])
        if len(series) < 2:
            continue
        xmax = max(p[0] for pts in series.values() for p in pts)
        xmax = 25 * -(-xmax // 25)
        ends = [f"{labels[k]} {series[k][-1][1]:.0f}%" for k in series]
        panels.append({"title": title, "note": "", "xmax": xmax, "ticks": [[s, str(s)] for s in range(0, xmax + 1, 25 if xmax <= 100 else 50)],
                       "series": series, "xlab": {}, "guess": 10, "step_word": "practice steps",
                       "aria": f"{title}. After practice: " + ", ".join(ends)})
    if not panels:
        return None
    return {"type": "lines", "title": "With the answers in its weights, the model did not learn the rule under either training method",
            "sub": "Each line shows how often a model got brand-new case files right as practice went on. Both \"knows\" models come from the "
                   "same recipe and seed: one ended up using its memory inside case files, the other had the facts but did not use them there.",
            "axis": "Across: practice steps (8 case files each). Up: share of 100 brand-new case files answered correctly. "
                    "The thin grey line at 10% is pure guessing.",
            "legend": [[k, v] for k, v in labels.items()], "panels": panels,
            "table_note": "Share of the first 100 brand-new case files answered correctly at that point in practice."}


def step_note(first: int | None) -> str:
    return "never reached 95%" if first is None else f"95% at step {first}"


def cf_figure() -> dict | None:
    """Figure 3: the same 'knows' model practising on three kinds of material."""
    strong, weak = load(f"diag_witha_seed{SEED}.json"), load(f"diag_low/diag_witha_seed{SEED}.json")
    states = [(w, f"Uses memory in {100 * w['know_before_practice']['practice_files']:.0f}% of files") for w in (strong, weak)
              if w and ("know_cf" in w or "know_mix50" in w)]
    if not states:
        return None
    rows = []
    for tag, name in (("know_adam", "Normal practice files: every answer is in memory"),
                      ("know_mix90", "Nine files in ten known, one in ten about unknown creatures"),
                      ("know_mix50", "Half the files known, half about unknown creatures"),
                      ("know_unknown", "Only files about creatures it never memorised"),
                      ("know_cf", "Known creatures, but memory gives the wrong answer")):
        if not any(tag in w for w, _ in states):
            continue
        cells = []
        for w, _ in states:
            a = w.get(tag)
            if not a:
                cells.append(None)
                continue
            af = a.get("after", {})
            cells.append({"value": 100 * a["end_new_files"]["answer"], "note": step_note(a["first_step_at_95"]),
                          "short": "never" if a["first_step_at_95"] is None else f"step {a['first_step_at_95']}",
                          "tip": [[f"{100 * a['end_new_files']['answer']:.0f}%", "brand-new files right after practice"],
                                  [f"{a['practice_loss'][0]:.1f}", "practice error at the first step"],
                                  [f"{100 * af.get('bare_recall', 0):.0f}%", "memorised facts still recalled afterwards"],
                                  [f"{100 * af.get('clash_follows_memory', 0):.0f}%", "follows memory when notes disagree, afterwards"]]})
        rows.append({"name": name, "cells": cells})
    return {"type": "bars", "title": "Does the knowledge have to be absent, or is it enough that it cannot help?",
            "sub": "The same \"knows\" model, practising on different kinds of case file. Bar: share of brand-new case files answered correctly "
                   "after 100 practice steps (10% is pure guessing). Small print: the step at which it first got 95% right.",
            "cols": [{"t": f"\"Knows\" model {i + 1}", "s": label} for i, (_, label) in enumerate(states)], "rows": rows,
            "more_head": ["Practice material", "Model", "New files right after practice", "First reached 95%", "Practice error at step 1",
                          "Facts recalled afterwards"],
            "more_rows": [[r["name"], states[i][1], f"{c['value']:.0f}%", c["note"], c["tip"][1][0], c["tip"][2][0]]
                          for r in rows for i, c in enumerate(r["cells"]) if c],
            "more_note": "Scores are on 300 brand-new case files; the first step at 95% is read off the 100-file quick check."}


def restore_figure() -> dict | None:
    """Figure 4: with the memory switched on after practice, are the facts back and is the rule kept?"""
    wa = load(f"diag_witha_seed{SEED}.json")
    au = (wa or {}).get("audit")
    if not au:
        return None
    names = [("fresh_adam_end", "Never knew: practised beside other memories"), ("unlearn_adam_end", "Knew, erased first, then practised"),
             ("naive_adam_end", "Practised with no memories at all")]
    rows, more = [], []
    for tag, name in names:
        a = au.get(tag)
        if not a:
            continue
        r = a["memory_on_practice_volume"]["1"]
        tip = [[f"{a['size']['total']:.1f}", "size of this practice add-on"], [f"{au['size_A']['total']:.1f}", "size of the memory add-on"],
               [f"{100 * r['clash_follows_memory']:.0f}%", "follows memory when notes disagree"],
               [f"{100 * r['clash_follows_notes']:.0f}%", "follows the notes when they disagree"]]
        rows.append({"name": name, "cells": [
            {"value": 100 * r["bare_recall"], "note": f"after unrelated notes: {100 * r['recall_after_unrelated_notes']:.0f}%", "tip": tip},
            {"value": 100 * r["new_files"], "note": f"add-on size {a['size']['total']:.1f}", "tip": tip}]})
        more.append([name, f"{100 * r['bare_recall']:.0f}%", f"{100 * r['new_files']:.0f}%", f"{a['size']['total']:.2f}", f"{au['size_A']['total']:.1f}",
                     " ".join(f"x{k}: {100 * v['new_files']:.0f}%" for k, v in a["memory_on_practice_volume"].items())])
    if not rows:
        return None
    return {"type": "bars", "title": "After the memory is switched on: are the facts back, and is the rule kept?",
            "sub": "Each row is a model that learned the rule in a different way. The memory add-on is then switched on (for the erased model: "
                   "the eraser is removed). Left: memorised facts recalled when asked plainly. Right: brand-new case files answered correctly.",
            "cols": [{"t": "Memorised facts recalled", "s": "chance is 10%"}, {"t": "Unseen rule: new files right", "s": "chance is 10%"}],
            "rows": rows, "more_head": ["Model", "Facts recalled", "New files right", "Practice add-on size", "Memory add-on size",
                                        "New files right with the practice add-on turned up"],
            "more_rows": more, "more_note": "Sizes are the length of the weight change each add-on makes, over all layers."}


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hindsight diagnostics</title>
<style>
  /* Series colours: the app's own chart colours, checked with the palette validator for the pilot's page. In dark
     mode the app's second and third colours are too light for the validator's band, so darker steps are used. */
  :root { --s1: var(--chart-1); --s2: var(--chart-2); --s3: var(--chart-3); }
  @media (prefers-color-scheme: dark) { :root { --s2: #0d9488; --s3: #d97706; } }
  .hz { font-family: var(--font-sans); color: var(--foreground); font-size: 13px; line-height: 1.45; position: relative; }
  .hz figure { margin: 0 0 30px; position: relative; }
  .hz h3 { font-size: 14px; font-weight: 600; margin: 0 0 2px; }
  .hz .sub { color: var(--muted-foreground); font-size: 12px; margin: 0 0 10px; max-width: 76ch; }
  .hz .legend { display: flex; flex-wrap: wrap; gap: 4px 18px; margin: 0 0 10px; font-size: 12px; }
  .hz .key { display: inline-block; width: 16px; border-top: 2px solid; border-radius: 1px; vertical-align: middle; margin-right: 6px; }
  .hz .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 18px 14px; }
  .hz .panel { min-width: 0; }
  .hz .ttl { font-size: 12px; font-weight: 600; margin: 0 0 4px; }
  .hz .bt thead small { font-weight: 400; color: var(--muted-foreground); font-size: 12px; display: block; }
  .hz svg { display: block; width: 100%; overflow: visible; outline: none; }
  .hz svg:focus-visible, .hz .bt td:focus-visible { outline: 2px solid var(--ring); outline-offset: 2px; border-radius: 4px; }
  .hz svg text { font-family: var(--font-sans); font-size: 11px; fill: var(--muted-foreground); font-variant-numeric: tabular-nums; }
  .hz svg text.val { fill: var(--foreground); font-weight: 600; }
  .hz .axis { color: var(--muted-foreground); font-size: 11px; text-align: center; margin: 4px 0 0; }
  .hz .tip { position: absolute; pointer-events: none; display: none; z-index: 2; background: var(--popover); color: var(--foreground);
             border: 1px solid var(--border); border-radius: 6px; padding: 6px 9px; font-size: 12px; white-space: nowrap;
             box-shadow: 0 2px 10px rgba(0, 0, 0, .14); }
  .hz .tip .hd { color: var(--muted-foreground); margin-bottom: 3px; }
  .hz .tip .r { display: flex; align-items: center; gap: 6px; }
  .hz .tip .r b { font-weight: 600; min-width: 34px; text-align: right; font-variant-numeric: tabular-nums; }
  .hz .tip .r span.nm { color: var(--muted-foreground); }
  .hz details { margin: 10px 0 0; font-size: 12px; }
  .hz details .sub { margin: 8px 0 0; }
  .hz summary { cursor: pointer; color: var(--muted-foreground); width: fit-content; }
  .hz .scroll { overflow-x: auto; margin-top: 8px; }
  .hz table.num { border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
  .hz table.num th, .hz table.num td { padding: 3px 10px 3px 0; text-align: right; border-bottom: 1px solid var(--border); white-space: nowrap; }
  .hz table.num th { font-weight: 600; } .hz table.num th:first-child, .hz table.num td:first-child { text-align: left; white-space: normal; }
  .hz table.num thead th { color: var(--muted-foreground); font-weight: 400; }
  .hz table.bt { border-collapse: collapse; width: 100%; table-layout: fixed; font-size: 12px; }
  .hz .bt th, .hz .bt td { padding: 7px 10px 7px 0; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }
  .hz .bt thead th { font-weight: 600; padding-bottom: 5px; }
  .hz .bt th[scope=row] { font-weight: 400; width: 38%; }
  .hz .bt .cell { display: flex; align-items: center; gap: 6px; }
  .hz .bt .track { flex: 1 1 auto; height: 12px; min-width: 20px; border-left: 1px solid var(--border); }
  .hz .bt .bar { height: 12px; background: var(--s1); border-radius: 0 4px 4px 0; }
  .hz .bt .v { flex: 0 0 34px; text-align: right; font-weight: 600; font-variant-numeric: tabular-nums; }
  .hz .bt .n { display: block; color: var(--muted-foreground); font-size: 11px; margin-top: 1px; }
  .hz .bt td:hover .bar, .hz .bt td:focus .bar { opacity: .8; }
  @media (max-width: 520px) { .hz .bt .lg { display: none; } }
  @media (min-width: 521px) { .hz .bt .sm { display: none; } }
</style>
</head>
<body>
<div class="hz" id="hz"></div>
<script>
const DATA = __DATA__;
const NS = 'http://www.w3.org/2000/svg';
const root = document.getElementById('hz');
const HUES = ['var(--s1)', 'var(--s2)', 'var(--s3)'];

// Small helpers: make an HTML or SVG element with attributes and text (text is always set as plain text).
function el(tag, attrs, text) { const e = document.createElement(tag); for (const k in (attrs || {})) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; return e; }
function sv(tag, attrs, text) { const e = document.createElementNS(NS, tag); for (const k in (attrs || {})) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; return e; }
const pct = v => (v == null ? 'n/a' : Math.round(v) + '%');

// One shared read-out box per figure: beside the pointed-at spot (right if it fits, else left); if neither
// side fits, above it. Kept inside the figure's edges.
function makeTip(fig) {
  const tip = el('div', { class: 'tip', role: 'status' }); fig.appendChild(tip);
  return {
    show(head, rows, pageX, pageY, aboveY) {
      tip.textContent = '';
      tip.appendChild(el('div', { class: 'hd' }, head));
      for (const [color, value, name] of rows) {
        const r = el('div', { class: 'r' });
        if (color) { const k = el('span', { class: 'key' }); k.style.borderTopColor = color; r.appendChild(k); }
        r.appendChild(el('b', null, value)); r.appendChild(el('span', { class: 'nm' }, name)); tip.appendChild(r);
      }
      tip.style.display = 'block';
      const box = fig.getBoundingClientRect(), cx = pageX - box.left, w = tip.offsetWidth;
      let left = cx + 12, top = pageY - box.top;
      if (left + w > box.width) left = cx - 12 - w;
      if (left < 0) { left = Math.max(0, Math.min(cx - w / 2, box.width - w)); top = aboveY - box.top - tip.offsetHeight - 6; }
      tip.style.left = left + 'px'; tip.style.top = top + 'px';
    },
    hide() { tip.style.display = 'none'; }
  };
}

// A plain table of numbers behind a "show the numbers" toggle: the no-hover twin of a figure.
function numbersTable(fig, label, head, rows, note) {
  const det = el('details'); det.appendChild(el('summary', null, label));
  const wrap = el('div', { class: 'scroll' }); const tb = el('table', { class: 'num' }); wrap.appendChild(tb); det.appendChild(wrap);
  const thead = el('thead'); tb.appendChild(thead);
  for (const line of head) { const tr = el('tr'); for (const c of line) tr.appendChild(el('th', c.span ? { colspan: c.span } : null, c.t != null ? c.t : c)); thead.appendChild(tr); }
  const body = el('tbody'); tb.appendChild(body);
  for (const r of rows) { const tr = el('tr'); for (const c of r) tr.appendChild(el('td', null, c)); body.appendChild(tr); }
  if (note) det.appendChild(el('p', { class: 'sub' }, note));
  fig.appendChild(det);
}

// A figure of one or more line charts that share their lines and colours.
function lineFigure(F) {
  const fig = el('figure');
  fig.appendChild(el('h3', null, F.title)); fig.appendChild(el('p', { class: 'sub' }, F.sub));
  const KEYS = F.legend.map(l => l[0]), LABEL = Object.fromEntries(F.legend), COLOR = Object.fromEntries(KEYS.map((k, i) => [k, HUES[i]]));
  const legend = el('div', { class: 'legend' });
  for (const a of KEYS) { const item = el('span'); const k = el('span', { class: 'key' }); k.style.borderTopColor = COLOR[a]; item.appendChild(k); item.appendChild(document.createTextNode(LABEL[a])); legend.appendChild(item); }
  fig.appendChild(legend);
  const grid = el('div', { class: 'grid' }); fig.appendChild(grid);
  const tip = makeTip(fig);
  const H = 210, M = { l: 30, r: 40, t: 8, b: 20 };
  F.panels.forEach(P => {
    const panel = el('div', { class: 'panel' });
    if (P.title) panel.appendChild(el('p', { class: 'ttl' }, P.title));
    const svg = sv('svg', { height: H, tabindex: 0, role: 'img', 'aria-label': P.aria + '. Arrow keys step through the points.' });
    panel.appendChild(svg); grid.appendChild(panel);
    const lines = KEYS.filter(a => P.series[a]);
    const steps = [...new Set(lines.flatMap(a => P.series[a].map(p => p[0])))].sort((a, b) => a - b);
    const head = s => (P.xlab && P.xlab[s]) || (s === 0 ? 'Before practice' : 'After ' + s + ' ' + (P.step_word || 'steps'));
    let at = null;
    function draw() {
      const W = panel.clientWidth; if (!W) return;
      svg.textContent = ''; svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
      const x = s => M.l + (W - M.l - M.r) * s / P.xmax, y = v => H - M.b - (H - M.t - M.b) * v / 100;
      for (const v of [0, 25, 50, 75, 100]) {            // hairline grid and the left-hand scale
        svg.appendChild(sv('line', { x1: M.l, x2: W - M.r, y1: y(v), y2: y(v), stroke: 'var(--border)', 'stroke-width': 1 }));
        svg.appendChild(sv('text', { x: M.l - 6, y: y(v) + 4, 'text-anchor': 'end' }, v === 100 ? '100%' : v));
      }
      if (P.guess != null) svg.appendChild(sv('line', { x1: M.l, x2: W - M.r, y1: y(P.guess), y2: y(P.guess), stroke: 'var(--muted-foreground)', 'stroke-width': 1, opacity: .55 }));
      P.ticks.forEach(([s, t], j) => svg.appendChild(sv('text', { x: x(s), y: H - 4, 'text-anchor': j === 0 ? 'start' : 'middle' }, t)));
      const ends = [];
      for (const a of lines) {
        const pts = P.series[a];
        svg.appendChild(sv('path', { d: pts.map((p, j) => (j ? 'L' : 'M') + x(p[0]).toFixed(1) + ' ' + y(p[1]).toFixed(1)).join(''), fill: 'none', stroke: COLOR[a], 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }));
        const last = pts[pts.length - 1]; ends.push({ a, x: x(last[0]), y: y(last[1]), v: last[1] });
      }
      for (const e of ends) svg.appendChild(sv('circle', { cx: e.x, cy: e.y, r: 4, fill: COLOR[e.a], stroke: 'var(--background)', 'stroke-width': 2 }));
      // end values: one label per distinct value; labels that would overlap are nudged apart (the dots stay put)
      const labels = [];
      for (const e of [...ends].sort((p, q) => p.y - q.y)) {
        const prev = labels[labels.length - 1];
        if (prev && Math.round(prev.v) === Math.round(e.v) && Math.abs(prev.ty - e.y) < 3 && Math.abs(prev.x - e.x) < 3) continue;
        labels.push({ v: e.v, x: e.x, ty: e.y });
      }
      for (let j = 1; j < labels.length; j++) if (Math.abs(labels[j].x - labels[j - 1].x) < 30) labels[j].ty = Math.max(labels[j].ty, labels[j - 1].ty + 12);
      for (const l of labels) svg.appendChild(sv('text', { x: l.x + 8, y: Math.min(l.ty, H - M.b) + 4, class: 'val' }, pct(l.v)));
      const hover = sv('g', { 'pointer-events': 'none' }); svg.appendChild(hover);
      const hit = sv('rect', { x: M.l - 8, y: 0, width: W - M.l - M.r + 16, height: H, fill: 'transparent' }); svg.appendChild(hit);
      function show(k) {                                 // crosshair at one point in time, every line listed in the read-out
        at = Math.max(0, Math.min(steps.length - 1, k)); const s = steps[at]; hover.textContent = '';
        hover.appendChild(sv('line', { x1: x(s), x2: x(s), y1: M.t, y2: H - M.b, stroke: 'var(--muted-foreground)', 'stroke-width': 1 }));
        const rows = [];
        for (const a of lines) {
          const pts = P.series[a].filter(q => q[0] <= s); if (!pts.length) continue;
          const p = pts[pts.length - 1];
          if (s - p[0] > P.xmax / 8) continue;             // this line has no point near here (it stopped earlier)
          hover.appendChild(sv('circle', { cx: x(p[0]), cy: y(p[1]), r: 4, fill: COLOR[a], stroke: 'var(--background)', 'stroke-width': 2 }));
          rows.push([COLOR[a], pct(p[1]), LABEL[a]]);
        }
        const box = svg.getBoundingClientRect();
        tip.show((P.title ? P.title + ' · ' : '') + head(s), rows, box.left + x(s), box.top + M.t, box.top);
      }
      function clear() { hover.textContent = ''; tip.hide(); }
      hit.addEventListener('pointermove', ev => { const box = svg.getBoundingClientRect(); const s = (ev.clientX - box.left - M.l) / (W - M.l - M.r) * P.xmax; show(steps.reduce((b, q, j) => Math.abs(q - s) < Math.abs(steps[b] - s) ? j : b, 0)); });
      hit.addEventListener('pointerleave', clear);
      svg.onfocus = () => show(at == null ? steps.length - 1 : at); svg.onblur = clear;
      svg.onkeydown = ev => { if (ev.key === 'ArrowLeft') { show((at == null ? steps.length : at) - 1); ev.preventDefault(); } if (ev.key === 'ArrowRight') { show((at == null ? -1 : at) + 1); ev.preventDefault(); } };
    }
    draw(); new ResizeObserver(draw).observe(panel);
  });
  fig.appendChild(el('p', { class: 'axis' }, F.axis));
  // the numbers: one block of columns per small chart
  const h1 = [''], h2 = ['Point'];
  F.panels.forEach(P => { const shown = KEYS.filter(a => P.series[a]); h1.push({ t: P.title || 'Memory check', span: shown.length }); shown.forEach(a => h2.push(LABEL[a])); });
  const all = [...new Set(F.panels.flatMap(P => KEYS.flatMap(a => (P.series[a] || []).map(p => p[0]))))].sort((a, b) => a - b);
  const one = F.panels.length === 1 ? F.panels[0] : null;
  const rows = all.map(s => [one && one.xlab && one.xlab[s] ? one.xlab[s] : (s === 0 ? '0 (before)' : 'step ' + s)].concat(F.panels.flatMap(P => KEYS.filter(a => P.series[a]).map(a => { const p = P.series[a].find(q => q[0] === s); return p ? pct(p[1]) : ''; }))));
  numbersTable(fig, 'Show the numbers as a table', [h1, h2], rows, F.table_note);
  root.appendChild(fig);
}

// A table whose cells carry one small bar and its number.
function barFigure(F) {
  const fig = el('figure');
  fig.appendChild(el('h3', null, F.title)); fig.appendChild(el('p', { class: 'sub' }, F.sub));
  const wrap = el('div', { class: 'scroll' }); const tb = el('table', { class: 'bt' }); wrap.appendChild(tb); fig.appendChild(wrap);
  const tip = makeTip(fig);
  const hr = el('tr'); hr.appendChild(el('th', { scope: 'col' }, ''));
  F.cols.forEach(c => { const th = el('th', { scope: 'col' }, c.t); th.appendChild(el('small', null, c.s)); hr.appendChild(th); });
  const thead = el('thead'); thead.appendChild(hr); tb.appendChild(thead);
  const body = el('tbody'); tb.appendChild(body);
  for (const R of F.rows) {
    const tr = el('tr'); tr.appendChild(el('th', { scope: 'row' }, R.name));
    R.cells.forEach((c, i) => {
      const td = el('td');
      if (c) {
        const line = el('div', { class: 'cell' }), track = el('div', { class: 'track' }), bar = el('div', { class: 'bar' });
        bar.style.width = Math.max(0, Math.min(100, c.value)) + '%'; track.appendChild(bar); line.appendChild(track);
        line.appendChild(el('span', { class: 'v' }, pct(c.value))); td.appendChild(line);
        const note = el('span', { class: 'n' }); note.appendChild(el('span', { class: 'lg' }, c.note)); note.appendChild(el('span', { class: 'sm' }, c.short || c.note)); td.appendChild(note);
        td.setAttribute('tabindex', 0); td.setAttribute('aria-label', R.name + ', ' + F.cols[i].t + ': ' + pct(c.value) + ', ' + c.note);
        const open = () => { const box = td.getBoundingClientRect(); tip.show(R.name, c.tip.map(t => ['', t[0], t[1]]), box.left + box.width / 2, box.top + box.height, box.top); };
        td.addEventListener('pointermove', open); td.addEventListener('pointerleave', () => tip.hide()); td.addEventListener('focus', open); td.addEventListener('blur', () => tip.hide());
      } else td.appendChild(el('span', { class: 'n' }, 'not run'));
      tr.appendChild(td);
    });
    body.appendChild(tr);
  }
  numbersTable(fig, 'Show more numbers', [F.more_head], F.more_rows, F.more_note);
  root.appendChild(fig);
}
for (const F of DATA.figures) (F.type === 'lines' ? lineFigure : barFigure)(F);
</script>
</body>
</html>
"""


def main() -> None:
    figures = [f for f in (swing_figure(), practice_figure(), cf_figure(), restore_figure()) if f]
    # the data goes into the page as JSON; "</" is escaped so no text in it can end the script block early
    page = PAGE.replace("__DATA__", json.dumps({"figures": figures}).replace("NaN", "null").replace("</", "<\\/"))
    out = SRC / "hindsight_diag_chart.html"
    out.write_text(page)
    print(f"chart page written to {out} ({len(page) / 1000:.0f} KB), figures: {[f['title'][:40] for f in figures]}")


if __name__ == "__main__":
    main()
