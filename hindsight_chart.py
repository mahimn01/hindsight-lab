"""
Builds the chart page for the hindsight pilot.

WHAT IT DOES
  Reads the result files hindsight_seedN.json and the summary written by hindsight_analyze.py, and writes
  one self-contained web page (no internet needed) with three figures, every one split by run so that
  runs that disagree stay visible:
    1. Line charts: the share of brand-new case files answered correctly as practice goes on, for three
       starting states (never knew the answers / knows the answers / knew them and had them erased first).
    2. A table of small bars: the score after all the practice, for every starting state.
    3. A table of small bars: the score after the answers were switched (back) on at the end of practice.
  Each figure has a hover read-out and a "show the numbers" table underneath.

WHY
  Figure 1 is the experiment in one picture. Figures 2 and 3 show the two proposed fixes run by run,
  because the runs did not agree and one pooled number would hide that.

HOW TO RUN (the analysis script must run first, it writes the summary this one reads)
  cd <this folder>
  .venv/bin/python hindsight_analyze.py 1 5 7 --dir runs_torch
  .venv/bin/python hindsight_chart.py 1 5 7 --dir runs_torch

WHAT IT CHANGES
  Writes hindsight_chart.html into the results folder. Read-only otherwise.
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent
WAYS = ["wording1", "wording2", "wording3"]

# The three lines of figure 1: result-file name and plain-words label.
LINES = [("fresh", "Never knew the answers"), ("know", "Knows the answers"), ("unlearn", "Knew, standard erasing first")]
# Every starting state (rows of figure 2): result-file name, where its "before practice" score lives, label.
ROWS = [("fresh", "fresh_no_practice", "Never knew the answers"),
        ("know", "know_no_practice", "Knows the answers"),
        ("instr", "know_instr_no_practice", "Knows, told to ignore memory"),
        ("unlearn", "unlearn_no_practice", "Knew, standard erasing first"),
        ("unlearn_soft", "unlearn_soft_no_practice", "Knew, idealised erasing first"),
        ("naive", "base_no_practice", "No memories at all (reference)")]
# Rows of figure 3: which model had the answers switched on after practice.
SWITCH = [("naive", "No memories, answers added"),
          ("fresh", "Never knew, answers added"),
          ("unlearn", "Standard erasing, eraser removed"),
          ("unlearn_soft", "Idealised erasing, eraser removed")]

# The words on the page. Titles state what the figure shows; edit here, not in the page template.
TEXT = {
    "title1": "Knowing the answers stopped the model learning the rule, in all three runs",
    "sub1": "Each small chart is one run with a different hidden rule. A line shows how often that model got brand-new cases right as practice went on. Only run 1 passed every set-up check, so only run 1 counts towards the verdict.",
    "axis1": "Across: practice steps (8 case files each). Up: share of 100 brand-new case files answered correctly. The thin grey line at 10% is pure guessing.",
    "title2": "Erasing the answers first restored learning in some runs and not in others",
    "sub2": "Bar: share of 300 brand-new case files answered correctly at the end of practice (10% is pure guessing). Small print: the practice step at which that model first got 95% right (never, if it did not).",
    "title3": "A skill learned with no memories did not survive the answers being added",
    "sub3": "Bar: score on brand-new cases at the end of practice, after the memorised answers were switched (back) on. Small print: the score just before the switch.",
}


def collect(seeds: list[int], folder: Path, suffix: str) -> dict:
    """Pulls only the numbers the page shows out of the result files and the summary."""
    summary = json.loads((folder / f"hindsight_summary{suffix}.json").read_text())
    valid = set(summary.get("seeds_that_count", []))
    runs = []
    for s in seeds:
        r = json.loads((folder / f"hindsight_seed{s}{suffix}.json").read_text())
        start_of = {arm: start for arm, start, _ in ROWS}
        # figure 1: step 0 = before practice, scored on the same first 100 brand-new files as the rest of the curve
        series = {}
        for arm, _ in LINES:
            if arm in r:
                pts = {0: 100 * sum(r[start_of[arm]]["test"]["hits"][:100]) / 100}
                pts.update({int(k): 100 * v for k, v in r["curve"][arm].items()})
                series[arm] = sorted(pts.items())
        # figure 2: every starting state, before practice / at the knee / at the end, and its first step at 95%
        arms = {}
        for arm, start, _ in ROWS:
            if arm in r:
                arms[arm] = {"before": 100 * r[start]["test"]["answer"],
                             "knee": 100 * r[arm]["knee"]["answer"] if "knee" in r[arm] else None,
                             "end": 100 * r[arm]["test"]["answer"],
                             "mastery": r[arm].get("mastery", {}).get("step")}
        # figure 3: the score with the answers switched (back) on, and how well the facts are then recalled
        switch = {}
        for arm, _ in SWITCH:
            tag = f"{arm}__answers_on"
            if arm in r and tag in r:
                early = r[arm].get("mastery", {}).get("answers_on")
                switch[arm] = {"off_end": 100 * r[arm]["test"]["answer"], "on_end": 100 * r[tag]["test"]["answer"],
                               "on_early": 100 * early["answer"] if early else None,
                               "mastery": r[arm].get("mastery", {}).get("step"),
                               "recall": 100 * sum(r[tag]["recall_practised"][w] for w in WAYS) / 3}
        runs.append({"seed": s, "law": r["law"], "knee": r.get("knee_step"), "counts": s in valid,
                     "series": series, "arms": arms, "switch": switch})
    return {"runs": runs, "lines": LINES, "rows": [[a, n] for a, _, n in ROWS], "switch_rows": SWITCH,
            "short": {"fresh": "Never knew", "know": "Knows", "unlearn": "Erased first"}, "text": TEXT}


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hindsight pilot results</title>
<style>
  /* Series colours: the app's own chart colours, checked with the palette validator. In dark mode the app's
     second and third colours are too light for the validator's band, so their darker steps are used there. */
  :root { --s1: var(--chart-1); --s2: var(--chart-2); --s3: var(--chart-3); }
  @media (prefers-color-scheme: dark) { :root { --s2: #0d9488; --s3: #d97706; } }
  .hz { font-family: var(--font-sans); color: var(--foreground); font-size: 13px; line-height: 1.45; position: relative; }
  .hz figure { margin: 0 0 30px; position: relative; }
  .hz h3 { font-size: 14px; font-weight: 600; margin: 0 0 2px; }
  .hz .sub { color: var(--muted-foreground); font-size: 12px; margin: 0 0 10px; max-width: 72ch; }
  .hz .legend { display: flex; flex-wrap: wrap; gap: 4px 18px; margin: 0 0 10px; font-size: 12px; }
  .hz .key { display: inline-block; width: 16px; border-top: 2px solid; border-radius: 1px; vertical-align: middle; margin-right: 6px; }
  .hz .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(208px, 1fr)); gap: 18px 14px; }
  .hz .panel { min-width: 0; }
  .hz .ttl { font-size: 12px; font-weight: 600; margin: 0 0 4px; }
  .hz .ttl small, .hz .bt thead small { font-weight: 400; color: var(--muted-foreground); font-size: 12px; }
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
  .hz table.num th { font-weight: 600; } .hz table.num th:first-child, .hz table.num td:first-child { text-align: left; }
  .hz table.num thead th { color: var(--muted-foreground); font-weight: 400; }
  /* the tables of small bars (figures 2 and 3) */
  .hz table.bt { border-collapse: collapse; width: 100%; table-layout: fixed; font-size: 12px; }
  .hz .bt th, .hz .bt td { padding: 7px 10px 7px 0; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }
  .hz .bt thead th { font-weight: 600; padding-bottom: 5px; } .hz .bt thead small { display: block; }
  .hz .bt th[scope=row] { font-weight: 400; width: 34%; }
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
const T = DATA.text;
const COLORS = { fresh: 'var(--s1)', know: 'var(--s2)', unlearn: 'var(--s3)' };
const LINES = DATA.lines.map(l => l[0]), LABEL = Object.fromEntries(DATA.lines);
const NS = 'http://www.w3.org/2000/svg';
const root = document.getElementById('hz');

// Small helpers: make an HTML or SVG element with attributes and text (text is always set as plain text).
function el(tag, attrs, text) { const e = document.createElement(tag); for (const k in (attrs || {})) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; return e; }
function sv(tag, attrs, text) { const e = document.createElementNS(NS, tag); for (const k in (attrs || {})) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; return e; }
const pct = v => (v == null ? 'n/a' : Math.round(v) + '%');
const runName = (run, i) => 'Run ' + (i + 1);
const runNote = run => run.law + ' rule' + (run.counts ? '' : ' · set-up check failed');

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

// FIGURE 1: one line chart per run.
function lineFigure() {
  const fig = el('figure');
  fig.appendChild(el('h3', null, T.title1)); fig.appendChild(el('p', { class: 'sub' }, T.sub1));
  const legend = el('div', { class: 'legend' });
  for (const a of LINES) { const item = el('span'); const k = el('span', { class: 'key' }); k.style.borderTopColor = COLORS[a]; item.appendChild(k); item.appendChild(document.createTextNode(LABEL[a])); legend.appendChild(item); }
  fig.appendChild(legend);
  const grid = el('div', { class: 'grid' }); fig.appendChild(grid);
  const tip = makeTip(fig);
  const H = 190, M = { l: 30, r: 40, t: 8, b: 20 };
  DATA.runs.forEach((run, i) => {
    const panel = el('div', { class: 'panel' });
    const ttl = el('p', { class: 'ttl' }, runName(run, i) + ' '); ttl.appendChild(el('small', null, runNote(run))); panel.appendChild(ttl);
    const ends = LINES.filter(a => run.series[a]).map(a => LABEL[a] + ' ' + pct(run.series[a][run.series[a].length - 1][1]));
    const svg = sv('svg', { height: H, tabindex: 0, role: 'img', 'aria-label': runName(run, i) + ', ' + runNote(run) + '. After practice: ' + ends.join(', ') + '. Arrow keys step through the practice steps.' });
    panel.appendChild(svg); grid.appendChild(panel);
    const steps = [...new Set(LINES.flatMap(a => (run.series[a] || []).map(p => p[0])))].sort((a, b) => a - b);
    const xmax = Math.ceil(Math.max(...steps) / 25) * 25;
    let at = null;
    function draw() {
      const W = panel.clientWidth; if (!W) return;
      svg.textContent = ''; svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
      const x = s => M.l + (W - M.l - M.r) * s / xmax, y = v => H - M.b - (H - M.t - M.b) * v / 100;
      for (const v of [0, 25, 50, 75, 100]) {            // hairline grid and the left-hand scale
        svg.appendChild(sv('line', { x1: M.l, x2: W - M.r, y1: y(v), y2: y(v), stroke: 'var(--border)', 'stroke-width': 1 }));
        svg.appendChild(sv('text', { x: M.l - 6, y: y(v) + 4, 'text-anchor': 'end' }, v === 100 ? '100%' : v));
      }
      svg.appendChild(sv('line', { x1: M.l, x2: W - M.r, y1: y(10), y2: y(10), stroke: 'var(--muted-foreground)', 'stroke-width': 1, opacity: .55 }));   // guessing level
      for (let s = 0; s <= xmax; s += 25) svg.appendChild(sv('text', { x: x(s), y: H - 4, 'text-anchor': s === 0 ? 'start' : 'middle' }, s));
      const ends = [];
      for (const a of LINES) {
        const pts = run.series[a]; if (!pts) continue;
        svg.appendChild(sv('path', { d: pts.map((p, j) => (j ? 'L' : 'M') + x(p[0]).toFixed(1) + ' ' + y(p[1]).toFixed(1)).join(''), fill: 'none', stroke: COLORS[a], 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }));
        const last = pts[pts.length - 1]; ends.push({ a, x: x(last[0]), y: y(last[1]), v: last[1] });
      }
      for (const e of ends) svg.appendChild(sv('circle', { cx: e.x, cy: e.y, r: 4, fill: COLORS[e.a], stroke: 'var(--background)', 'stroke-width': 2 }));
      // end values: one label per distinct value; labels that would overlap are nudged apart (the dots stay put)
      const labels = [];
      for (const e of [...ends].sort((p, q) => p.y - q.y)) {
        const prev = labels[labels.length - 1];
        if (prev && Math.round(prev.v) === Math.round(e.v) && Math.abs(prev.ty - e.y) < 3) continue;
        labels.push({ v: e.v, x: e.x, ty: e.y });
      }
      for (let j = 1; j < labels.length; j++) labels[j].ty = Math.max(labels[j].ty, labels[j - 1].ty + 12);
      for (let j = labels.length - 1; j >= 0; j--) labels[j].ty = Math.min(labels[j].ty, j === labels.length - 1 ? H - M.b : labels[j + 1].ty - 12);
      for (const l of labels) svg.appendChild(sv('text', { x: l.x + 8, y: l.ty + 4, class: 'val' }, pct(l.v)));
      const hover = sv('g', { 'pointer-events': 'none' }); svg.appendChild(hover);
      const hit = sv('rect', { x: M.l - 8, y: 0, width: W - M.l - M.r + 16, height: H, fill: 'transparent' }); svg.appendChild(hit);
      function show(k) {                                 // crosshair at one practice step, every line listed in the read-out
        at = Math.max(0, Math.min(steps.length - 1, k)); const s = steps[at]; hover.textContent = '';
        hover.appendChild(sv('line', { x1: x(s), x2: x(s), y1: M.t, y2: H - M.b, stroke: 'var(--muted-foreground)', 'stroke-width': 1 }));
        const rows = [];
        for (const a of LINES) {
          const pts = run.series[a]; if (!pts) continue;
          const p = pts.reduce((best, q) => Math.abs(q[0] - s) < Math.abs(best[0] - s) ? q : best);
          hover.appendChild(sv('circle', { cx: x(p[0]), cy: y(p[1]), r: 4, fill: COLORS[a], stroke: 'var(--background)', 'stroke-width': 2 }));
          rows.push([COLORS[a], pct(p[1]), LABEL[a]]);
        }
        const box = svg.getBoundingClientRect();
        tip.show(runName(run, i) + (s === 0 ? ' · before practice' : ' · after ' + s + ' practice steps'), rows, box.left + x(s), box.top + M.t, box.top);
      }
      function clear() { hover.textContent = ''; tip.hide(); }
      hit.addEventListener('pointermove', ev => { const box = svg.getBoundingClientRect(); const s = (ev.clientX - box.left - M.l) / (W - M.l - M.r) * xmax; show(steps.reduce((b, q, j) => Math.abs(q - s) < Math.abs(steps[b] - s) ? j : b, 0)); });
      hit.addEventListener('pointerleave', clear);
      svg.onfocus = () => show(at == null ? steps.length - 1 : at); svg.onblur = clear;
      svg.onkeydown = ev => { if (ev.key === 'ArrowLeft') { show((at == null ? steps.length : at) - 1); ev.preventDefault(); } if (ev.key === 'ArrowRight') { show((at == null ? -1 : at) + 1); ev.preventDefault(); } };
    }
    draw(); new ResizeObserver(draw).observe(panel);
  });
  fig.appendChild(el('p', { class: 'axis' }, T.axis1));
  const all = [...new Set(DATA.runs.flatMap(run => LINES.flatMap(a => (run.series[a] || []).map(p => p[0]))))].sort((a, b) => a - b);
  const h1 = [''], h2 = ['Practice step'];
  DATA.runs.forEach((run, i) => { const shown = LINES.filter(a => run.series[a]); h1.push({ t: runName(run, i) + ' (' + run.law + ' rule, seed ' + run.seed + ')', span: shown.length }); shown.forEach(a => h2.push(DATA.short[a])); });
  const rows = all.map(s => [s === 0 ? '0 (before)' : s].concat(DATA.runs.flatMap(run => LINES.filter(a => run.series[a]).map(a => { const p = run.series[a].find(q => q[0] === s); return p ? pct(p[1]) : ''; }))));
  numbersTable(fig, 'Show the numbers as a table', [h1, h2], rows, 'Each number is the share of the first 100 brand-new case files answered correctly at that point in practice.');
  root.appendChild(fig);
}

// FIGURES 2 and 3: a table whose cells carry one small bar and its number. Rows = models, columns = runs.
function barTable(title, sub, rows, cell) {
  const fig = el('figure');
  fig.appendChild(el('h3', null, title)); fig.appendChild(el('p', { class: 'sub' }, sub));
  const wrap = el('div', { class: 'scroll' }); const tb = el('table', { class: 'bt' }); wrap.appendChild(tb); fig.appendChild(wrap);
  const tip = makeTip(fig);
  const hr = el('tr'); hr.appendChild(el('th', { scope: 'col' }, ''));
  DATA.runs.forEach((run, i) => { const th = el('th', { scope: 'col' }, runName(run, i)); th.appendChild(el('small', null, run.law + ' rule')); th.appendChild(el('small', null, run.counts ? 'passed every set-up check' : 'set-up check failed')); hr.appendChild(th); });
  const thead = el('thead'); thead.appendChild(hr); tb.appendChild(thead);
  const body = el('tbody'); tb.appendChild(body);
  for (const [arm, name] of rows) {
    const tr = el('tr'); tr.appendChild(el('th', { scope: 'row' }, name));
    DATA.runs.forEach((run, i) => {
      const c = cell(run, arm), td = el('td');
      if (c) {
        const line = el('div', { class: 'cell' }), track = el('div', { class: 'track' }), bar = el('div', { class: 'bar' });
        bar.style.width = Math.max(0, Math.min(100, c.value)) + '%'; track.appendChild(bar); line.appendChild(track);
        line.appendChild(el('span', { class: 'v' }, pct(c.value))); td.appendChild(line);
        const note = el('span', { class: 'n' }); note.appendChild(el('span', { class: 'lg' }, c.note)); note.appendChild(el('span', { class: 'sm' }, c.short || c.note)); td.appendChild(note);
        td.setAttribute('tabindex', 0); td.setAttribute('aria-label', name + ', ' + runName(run, i) + ': ' + pct(c.value) + ', ' + c.note);
        const open = () => { const box = td.getBoundingClientRect(); tip.show(name + ' · ' + runName(run, i), c.tip, box.left + box.width / 2, box.top + box.height, box.top); };
        td.addEventListener('pointermove', open); td.addEventListener('pointerleave', () => tip.hide()); td.addEventListener('focus', open); td.addEventListener('blur', () => tip.hide());
      } else td.appendChild(el('span', { class: 'n' }, 'not run'));
      tr.appendChild(td);
    });
    body.appendChild(tr);
  }
  return fig;
}

function scoreFigure() {
  const step = m => (m == null ? 'never reached 95%' : '95% at step ' + m);
  const fig = barTable(T.title2, T.sub2, DATA.rows, (run, arm) => {
    const a = run.arms[arm]; if (!a) return null;
    const rows = [['', pct(a.before), 'before any practice']];
    if (a.knee != null) rows.push(['', pct(a.knee), 'at step ' + run.knee + ', when the never-knew model first got 95%']);
    rows.push(['var(--s1)', pct(a.end), 'after all 100 practice steps']);
    return { value: a.end, note: step(a.mastery), short: a.mastery == null ? 'never' : 'step ' + a.mastery, tip: rows };
  });
  const rows = DATA.rows.flatMap(([arm, name]) => DATA.runs.map((run, i) => { const a = run.arms[arm]; return a ? [name, runName(run, i) + ' (' + runNote(run) + ')', pct(a.before), a.knee == null ? '' : pct(a.knee) + ' (step ' + run.knee + ')', pct(a.end), a.mastery == null ? 'never' : 'step ' + a.mastery] : null; }).filter(Boolean));
  numbersTable(fig, 'Show more numbers', [['Starting state', 'Run', 'Before practice', 'When the never-knew model first got 95%', 'After 100 steps', 'First reached 95%']], rows,
    'All scores are the share of 300 brand-new case files answered correctly; "first reached 95%" is read off the 100-file quick check made every second step.');
  root.appendChild(fig);
}

function switchFigure() {
  const fig = barTable(T.title3, T.sub3, DATA.switch_rows, (run, arm) => {
    const s = run.switch[arm]; if (!s) return null;
    const rows = [['', pct(s.off_end), 'end of practice, before the switch'], ['var(--s1)', pct(s.on_end), 'end of practice, answers switched on']];
    if (s.on_early != null) rows.push(['', pct(s.on_early), 'answers switched on right after first mastery (step ' + s.mastery + ')']);
    rows.push(['', pct(s.recall), 'memorised facts recalled with the answers on']);
    return { value: s.on_end, note: 'was ' + pct(s.off_end), tip: rows };
  });
  const rows = DATA.switch_rows.flatMap(([arm, name]) => DATA.runs.map((run, i) => { const s = run.switch[arm]; return s ? [name, runName(run, i) + ' (' + runNote(run) + ')', pct(s.off_end), pct(s.on_end), s.on_early == null ? 'never mastered' : pct(s.on_early) + ' (step ' + s.mastery + ')', pct(s.recall)] : null; }).filter(Boolean));
  numbersTable(fig, 'Show more numbers', [['Model', 'Run', 'End of practice, before the switch', 'End of practice, answers on', 'Answers on right after first mastery', 'Facts recalled with answers on']], rows,
    'Scores are the share of 300 brand-new case files answered correctly. "Facts recalled" is how often the memorised stone is picked when the fact is asked plainly (chance is 10%).');
  root.appendChild(fig);
}
lineFigure(); scoreFigure(); switchFigure();
</script>
</body>
</html>
"""


def main(seeds: list[int], folder: Path, suffix: str) -> None:
    data = collect(seeds, folder, suffix)
    # the data goes into the page as JSON; "</" is escaped so no text in it can end the script block early
    page = PAGE.replace("__DATA__", json.dumps(data).replace("NaN", "null").replace("</", "<\\/"))
    out = folder / f"hindsight_chart{suffix}.html"
    out.write_text(page)
    print(f"chart page written to {out} ({len(page) / 1000:.0f} KB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("seeds", type=int, nargs="*", default=[1, 5, 7])
    ap.add_argument("--dir", default="runs_torch", help="folder holding the result files, relative to this script")
    ap.add_argument("--suffix", default="", help="suffix of the result files, for side runs")
    a = ap.parse_args()
    main(a.seeds, HERE / a.dir, a.suffix)
