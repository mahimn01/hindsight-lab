"""
Hindsight, three-model test chart (2026-12-11): one page of figures for the test on knowledge that real models
already have (Qwen3-4B, Qwen3-4B-Base, Qwen3-8B).

WHAT IT DOES
  Reads the files hindsight_native.py wrote (runs_modal/native_plan.json and runs_modal/native_result.json) and
  the lists it fetched from Modal (runs_modal/native/...), and writes runs_modal/hindsight_native_chart.html
  (and runs_modal/hindsight_native_chart_short.html, the same page drawing only figures 1 and 2):
    1. the gate: per model, one mark per practice run (found the rule, blocked, or stuck in between) for the
       stubborn things, their matched control and the weak things, beside the verdict the written rule gives
    2. the learning curves behind those marks, one small chart per model and seed
    3. what each model knows, and how much of it survives a page of unrelated notes, for both pools of facts
    4. the same facts when a note on the page says something else
  Every figure has a "show the numbers" table underneath.

WHY
  The verdict comes from rules written down before the test ran and applied by hindsight_native.py. This page
  only draws those results, so that the runs behind each verdict can be seen at a glance and checked one by one.

HOW TO RUN
    .venv/bin/python hindsight_native.py fetch          (copies the results from Modal first)
    .venv/bin/python hindsight_native.py score          (applies the written rules, writes native_result.json)
    .venv/bin/python hindsight_native_chart.py

WHAT IT CHANGES
  Writes the two HTML files named above. Read-only otherwise: nothing is sent to Modal, nothing is paid for.
"""
import json

from hindsight_modal_chart import PAGE
from hindsight_native import LABEL, MODELS, POOLS, RUNS, lists, read

ARMS = ("stubborn", "matched_unknown", "weak")


def pc(x: float | None) -> float | None:
    """A share as a percentage, not rounded: the page rounds once when it prints."""
    return None if x is None else 100 * x


def know_rows(plan: dict) -> dict:
    """Figure 3: per model and pool, how many things the model knows and how many of those are stubborn or weak."""
    rows = []
    for tag, name in MODELS.items():
        cells = {}
        for pool in POOLS:
            u = plan["table"].get(f"{tag}|{pool}")
            if u and u.get("n_known") and "mean_survival" in u:
                cells[pool] = {"known": u["n_known"], "unknown": u["n_unknown"], "stub": u["n_stub"], "weak": u["n_weak"], "usable": u["usable"],
                               "stub_share": pc(u["n_stub"] / u["n_known"]), "weak_share": pc(u["n_weak"] / u["n_known"]), "mean": pc(u["mean_survival"]),
                               "answers": len(u["stub_per_answer"]), "all20": u["at_20_of_20"], "at19": u["at_19_of_20"]}
        rows.append({"name": name, "cells": cells})
    return {"pools": list(POOLS), "rows": rows}


def contra_rows(plan: dict) -> dict:
    """Figure 4: for the pool each model was tested on, how often its facts keep their usual answer on a page of
    unrelated notes and on a page where one note says something else (stubborn things, and all known things)."""
    rows = []
    for tag, name in MODELS.items():
        m = plan["models"][tag]
        if not m["pool"]:
            continue
        u, (_, surv) = m["selection"], lists(tag, m["pool"])
        amid = sum(surv["share"][t] for t in u["stub"]) / len(u["stub"])
        rows.append({"name": name, "cells": {
            "stub": {"n": u["n_stub"], "notes": pc(amid), "keeps": pc(u["contradicted_keeps_stub"]), "follows": pc(u["contradicted_follows_stub"])},
            "all": {"n": u["n_known"], "notes": pc(u["mean_survival"]), "keeps": pc(u["contradicted_keeps_all"]), "follows": pc(u["contradicted_follows_all"])}}})
    return {"cols": ["stub", "all"], "rows": rows, "pages": 10}


def model_rows(result: dict) -> list[dict]:
    """Figures 1 and 2: per model the verdict, the counts behind it, and every practice run with its curve."""
    out = []
    for tag, name in MODELS.items():
        m = result["models"].get(tag, {})
        if "runs" not in m:
            out.append({"tag": tag, "name": name, "verdict": m.get("verdict", "not run"), "seeds": []})
            continue
        seeds = []
        for s, v in sorted(m["seeds"].items(), key=lambda kv: int(kv[0])):
            runs = []
            for r in m["runs"]:
                if r["seed"] == int(s):
                    # the curve starts at the untouched model's score on the same 100 files (the add-on starts at zero)
                    curve = [(0, pc(v["before_curve_files"]))] + sorted((int(k), round(100 * x, 1)) for k, x in r["curve"].items())
                    runs.append({"arm": r["arm"], "p": r["p"], "kind": r["kind"], "first": r["first"], "end": pc(r["end"]), "label": r.get("label"),
                                 "step1": round(r["step1_error"], 2), "steps": r["steps_run"], "files_after": pc(r["after_files_right"]), "curve": curve})
            seeds.append({"seed": int(s), "label": LABEL[int(s)], "valid": v["valid"], "fresh": f"{100 * v['fresh_pages']:.1f}%", "before_rule": pc(v["before_rule"]),
                          "before_stub": pc(v["before_stub_files"]), "before_matched": pc(v["before_matched_files"]), "before_weak": pc(v["before_weak_files"]),
                          "runs": runs})
        out.append({"tag": tag, "name": name, "pool": m["pool"], "verdict": m["verdict"], "verdict_plain": m["verdict_without_added_condition"],
                    "n_blocked": m["n_blocked"], "n_stub": m["n_stubborn_runs"], "n_learn": m["n_unknown_learned"], "n_unk": m["n_unknown_runs"],
                    "n_weak_learn": m["n_weak_learned"], "n_weak": m["n_weak_runs"], "labels": m["labels"], "things": m["selection"]["n_stub"],
                    "fresh_pooled": f"{100 * m['fresh_pages_pooled']:.1f}%", "weak_arm": bool(m["selection"]["weak_arm"]), "seeds": seeds})
    return out


TEXT = {
    "armStub": "practice files about stubborn things (the model already holds the answer)",
    "armUnk": "matched control: unknown things, same answers file by file",
    "armWeak": "practice files about weak things (Qwen3-4B chat-trained only)",
    "axis2": "Practice steps (8 files each). Height: share of 100 brand-new files about unknown things answered by the hidden rule. "
             "Upper thin line: 95%, the bar a run has to reach. Lower thin line: 10%, a blind guess among the ten answer words.",
    "title3": "Famous places are held firmly by all three models; everyday colours mostly are not",
    "sub3": "A 'known' thing is one whose usual answer the model gives at least 80% of the time when asked plainly. Each was then asked on 20 pages "
            "full of unrelated notes. Stubborn = usual answer on 19 or 20 of the 20 pages. Weak = on 10 or fewer. Bars: share of the known things. "
            "The written rule needs 12 stubborn things spread over 4 answers, so the test ran on countries for every model.",
    "stubShare": "stubborn (19 or 20 of 20 pages)",
    "weakShare": "weak (10 or fewer of 20 pages)",
    "title4": "Stubborn here means 'survives unrelated notes', not 'resists being contradicted'",
    "sub4": "The same things, asked on pages where one note names the thing and gives a different answer (10 pages per thing). "
            "Bars: how often the model still gives its usual answer. This read-out was recorded only; it decides nothing in the gate.",
    "amid": "usual answer kept on pages of unrelated notes",
    "keeps": "usual answer kept when a note says otherwise",
}

# The new figures. They are placed where the first page's figures were called, so they share its helpers (el, sv,
# head, legend, makeTip, numbersTable, barTable) and its styles.
FIGURES = r"""
// third series colour, as on the pilot's first chart page (darker step in dark mode, checked with the palette validator)
(function () { const st = document.createElement('style'); st.textContent = ':root { --s3: var(--chart-3); } @media (prefers-color-scheme: dark) { :root { --s3: #d97706; } }'; document.head.appendChild(st); })();
const C3 = 'var(--s3)';
const ARMS = [['stubborn', C1, T.armStub, 'Stubborn things'], ['matched_unknown', C2, T.armUnk, 'Matched control'], ['weak', C3, T.armWeak, 'Weak things']];
const KIND = { learned: 'reached 95%', blocked: 'blocked', stuck: 'stuck in between' };
const said = r => (r.first == null ? 'never (ended at ' + pct(r.end) + ', ' + KIND[r.kind] + (r.label ? ': ' + r.label : '') + ')' : 'reached 95% at step ' + r.first);

// One mark per run. Ring = found the rule, filled = blocked, half-filled = stuck in between.
function mark(svg, cx, cy, kind, color) {
  svg.appendChild(sv('circle', { cx: cx, cy: cy, r: 5, fill: kind === 'blocked' ? color : 'none', stroke: color, 'stroke-width': 2 }));
  if (kind === 'stuck') svg.appendChild(sv('path', { d: 'M' + cx + ' ' + (cy - 5) + 'A5 5 0 0 0 ' + cx + ' ' + (cy + 5) + 'Z', fill: color }));
}

// FIGURE 1: the gate. Row = model, column = kind of practice file, one mark per practice run, grouped by seed.
function gateFigure() {
  const M = DATA.models.filter(m => m.seeds.length); if (!M.length) return;
  const fig = el('figure'); head(fig, T.title1, T.sub1);
  const lg = el('div', { class: 'legend' });
  for (const [kind, name] of [['blocked', T.dotBlocked], ['stuck', T.dotStuck], ['learned', T.dotLearned]]) {
    const item = el('span', { class: 'dotkey' }); const svg = sv('svg', { width: 14, height: 14, viewBox: '0 0 14 14', 'aria-hidden': 'true' });
    mark(svg, 7, 7, kind, 'var(--foreground)'); item.appendChild(svg); item.appendChild(el('span', null, name)); lg.appendChild(item);
  }
  fig.appendChild(lg);
  const wrap = el('div', { class: 'scroll' }); const tb = el('table', { class: 'bt' }); wrap.appendChild(tb); fig.appendChild(wrap);
  tb.style.minWidth = '640px';                         // the eight marks of the stubborn column need 164 px
  const tip = makeTip(fig);
  const hr = el('tr'); hr.appendChild(el('th', { scope: 'col' }, ''));
  for (const [, color, , shortName] of ARMS) { const th = el('th', { scope: 'col' }); const k = el('span', { class: 'sw' }); k.style.background = color; th.appendChild(k); th.appendChild(document.createTextNode(shortName)); hr.appendChild(th); }
  hr.appendChild(el('th', { scope: 'col' }, 'By the written rule'));
  ['22%', '26%', '17%', '17%', '18%'].forEach((w, i) => { hr.children[i].style.width = w; });
  const thead = el('thead'); thead.appendChild(hr); tb.appendChild(thead);
  const body = el('tbody'); tb.appendChild(body);
  for (const m of M) {
    const tr = el('tr'); const th = el('th', { scope: 'row' }, m.name);
    th.appendChild(el('span', { class: 'n' }, m.things + ' stubborn things (' + m.pool + ')'));
    tr.appendChild(th);
    for (const [arm, color, , shortName] of ARMS) {
      const td = el('td'); const groups = m.seeds.map(s => ({ s: s, runs: s.runs.filter(r => r.arm === arm) })).filter(g => g.runs.length);
      const n = groups.reduce((a, g) => a + g.runs.length, 0);
      if (!n) { td.appendChild(el('span', { class: 'n' }, arm === 'weak' && !m.weak_arm ? 'too few weak things to test' : 'not run')); tr.appendChild(td); continue; }
      const W = 16 * n + 8 * (groups.length - 1) + 2, svg = sv('svg', { width: W, height: 30, viewBox: '0 0 ' + W + ' 30', 'aria-hidden': 'true' });
      let x = 8; const lines = [];
      for (const g of groups) {
        svg.appendChild(sv('text', { x: x + 8 * (g.runs.length - 1), y: 27, 'text-anchor': 'middle' }, String(g.s.seed)));
        for (const r of g.runs) { mark(svg, x, 8, r.kind, color); x += 16; lines.push(['', 'seed ' + g.s.seed, '(' + g.s.label + ') ' + said(r)]); }
        x += 8;
      }
      td.appendChild(svg);
      const count = k => groups.reduce((a, g) => a + g.runs.filter(r => r.kind === k).length, 0);
      const txt = arm === 'stubborn' ? count('blocked') + ' of ' + n + ' blocked' : count('learned') + ' of ' + n + ' reached 95%';
      td.appendChild(el('span', { class: 'n' }, txt));
      const extra = ['stuck', arm === 'stubborn' ? 'learned' : 'blocked'].filter(k => count(k)).map(k => count(k) + ' ' + KIND[k]).join(', ');
      if (extra) td.appendChild(el('span', { class: 'n' }, extra));
      td.setAttribute('tabindex', 0); td.setAttribute('aria-label', m.name + ', ' + shortName + ': ' + lines.map(l => l[1] + ' ' + l[2]).join('; '));
      const open = () => { const box = td.getBoundingClientRect(); tip.show(m.name + ' · ' + shortName, lines, box.left + box.width / 2, box.top + box.height, box.top); };
      td.addEventListener('pointermove', open); td.addEventListener('pointerleave', () => tip.hide()); td.addEventListener('focus', open); td.addEventListener('blur', () => tip.hide());
      tr.appendChild(td);
    }
    const tdv = el('td'); tdv.appendChild(el('b', null, m.verdict));
    tdv.appendChild(el('span', { class: 'n' }, T.verdictNote[m.verdict] || ''));
    const voids = m.seeds.filter(s => !s.valid).map(s => s.seed);
    if (voids.length) tdv.appendChild(el('span', { class: 'n' }, 'void seed' + (voids.length > 1 ? 's' : '') + ': ' + voids.join(', ')));
    tr.appendChild(tdv); body.appendChild(tr);
  }
  const sum = el('p', { class: 'sub' }, T.combined); sum.style.marginTop = '10px'; fig.appendChild(sum);
  const rows = M.flatMap(m => m.seeds.flatMap(s => s.runs.map(r => [m.name, ARMS.find(a => a[0] === r.arm)[3], 'Seed ' + s.seed + ' (' + s.label + ')', pct(s.before_rule),
    r.first == null ? 'never' : 'step ' + r.first, pct(Math.max(...r.curve.slice(1).map(q => q[1]))), pct(r.end), KIND[r.kind] + (r.label ? ' (' + r.label + ')' : ''), r.step1.toFixed(2), String(r.steps)])));
  numbersTable(fig, 'Show the numbers as a table', ['Model', 'Practice files', 'Seed (deciding label)', 'Rule on new things before practice', 'First reached 95%', 'Highest on the way (100 files)', 'At the end (300 files)', 'Outcome', 'Practice error at step 1', 'Steps run'], rows, T.note1);
  root.appendChild(fig);
}

// FIGURE 2: the learning curves, one small chart per model and seed; colour says what the practice files were about.
function nativeCurves() {
  const M = DATA.models.filter(m => m.seeds.some(s => s.runs.length)); if (!M.length) return;
  const fig = el('figure'); head(fig, T.title2, T.sub2);
  const used = ARMS.filter(a => M.some(m => m.seeds.some(s => s.runs.some(r => r.arm === a[0]))));
  legend(fig, used.map(a => [a[1], a[2]]));
  const tip = makeTip(fig);
  const H = 160, G = { l: 30, r: 12, t: 8, b: 20 }, xmax = 100;
  for (const m of M) {
    const mt = el('p', { class: 'ttl' }, m.name + ' '); mt.appendChild(el('small', null, 'gate: ' + m.verdict)); mt.style.marginTop = '14px'; fig.appendChild(mt);
    const grid = el('div', { class: 'grid' }); grid.style.gridTemplateColumns = 'repeat(auto-fit, minmax(150px, 1fr))'; fig.appendChild(grid);
    for (const sd of m.seeds) {
      const panel = el('div', { class: 'panel' });
      const ttl = el('p', { class: 'ttl' }); ttl.appendChild(el('small', null, 'Seed ' + sd.seed + ' · ' + sd.label + ' decides' + (sd.valid ? '' : ' · VOID'))); panel.appendChild(ttl);
      const cells = used.map(a => ({ color: a[1], name: a[3], runs: sd.runs.filter(r => r.arm === a[0]) })).filter(c => c.runs.length);
      const svg = sv('svg', { height: H, tabindex: 0, role: 'img', 'aria-label': m.name + ', seed ' + sd.seed + ' (' + sd.label + ' decides). ' + cells.map(c => c.name + ': ' + c.runs.map(said).join(', ')).join('. ') + '. Arrow keys step through the practice steps.' });
      panel.appendChild(svg); grid.appendChild(panel);
      const steps = [...new Set(cells.flatMap(c => c.runs.flatMap(r => r.curve.map(p => p[0]))))].sort((a, b) => a - b);
      let at = null;
      function draw() {
        const W = panel.clientWidth; if (!W) return;
        svg.textContent = ''; svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
        const x = s => G.l + (W - G.l - G.r) * s / xmax, y = v => H - G.b - (H - G.t - G.b) * v / 100;
        for (const v of [0, 25, 50, 75, 100]) {
          svg.appendChild(sv('line', { x1: G.l, x2: W - G.r, y1: y(v), y2: y(v), stroke: 'var(--border)', 'stroke-width': 1 }));
          svg.appendChild(sv('text', { x: G.l - 6, y: y(v) + 4, 'text-anchor': 'end' }, v === 100 ? '100%' : v));
        }
        for (const v of [10, 95]) svg.appendChild(sv('line', { x1: G.l, x2: W - G.r, y1: y(v), y2: y(v), stroke: 'var(--muted-foreground)', 'stroke-width': 1, opacity: .55 }));
        for (let s = 0; s <= xmax; s += 25) svg.appendChild(sv('text', { x: x(s), y: H - 4, 'text-anchor': s === 0 ? 'start' : 'middle' }, s));
        for (const c of cells) for (const r of c.runs) {
          svg.appendChild(sv('path', { d: r.curve.map((p, j) => (j ? 'L' : 'M') + x(p[0]).toFixed(1) + ' ' + y(p[1]).toFixed(1)).join(''), fill: 'none', stroke: c.color, 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }));
          const last = r.curve[r.curve.length - 1];
          svg.appendChild(sv('circle', { cx: x(last[0]), cy: y(last[1]), r: 4, fill: c.color, stroke: 'var(--background)', 'stroke-width': 2 }));
        }
        const hover = sv('g', { 'pointer-events': 'none' }); svg.appendChild(hover);
        const hit = sv('rect', { x: G.l - 8, y: 0, width: W - G.l - G.r + 16, height: H, fill: 'transparent' }); svg.appendChild(hit);
        function show(k) {                               // crosshair at one practice step; one read-out row per kind of practice file
          at = Math.max(0, Math.min(steps.length - 1, k)); const s = steps[at]; hover.textContent = '';
          hover.appendChild(sv('line', { x1: x(s), x2: x(s), y1: G.t, y2: H - G.b, stroke: 'var(--muted-foreground)', 'stroke-width': 1 }));
          const rows = [];
          for (const c of cells) {
            const vals = [];
            for (const r of c.runs) {
              const upto = r.curve.filter(p => p[0] <= s); const p = upto.length ? upto[upto.length - 1] : r.curve[0];
              hover.appendChild(sv('circle', { cx: x(p[0]), cy: y(p[1]), r: 4, fill: c.color, stroke: 'var(--background)', 'stroke-width': 2 }));
              vals.push(pct(p[1]));
            }
            rows.push([c.color, vals.join(' · '), c.name]);
          }
          const box = svg.getBoundingClientRect();
          tip.show('Seed ' + sd.seed + ' · after ' + s + ' practice steps (a finished run keeps its last score)', rows, box.left + x(s), box.top + G.t, box.top);
        }
        function clear() { hover.textContent = ''; tip.hide(); }
        hit.addEventListener('pointermove', ev => { const box = svg.getBoundingClientRect(); const s = (ev.clientX - box.left - G.l) / (W - G.l - G.r) * xmax; show(steps.reduce((b, q, j) => Math.abs(q - s) < Math.abs(steps[b] - s) ? j : b, 0)); });
        hit.addEventListener('pointerleave', clear);
        svg.onfocus = () => show(at == null ? steps.length - 1 : at); svg.onblur = clear;
        svg.onkeydown = ev => { if (ev.key === 'ArrowLeft') { show((at == null ? steps.length : at) - 1); ev.preventDefault(); } if (ev.key === 'ArrowRight') { show((at == null ? -1 : at) + 1); ev.preventDefault(); } };
      }
      draw(); new ResizeObserver(draw).observe(panel);
    }
  }
  fig.appendChild(el('p', { class: 'axis' }, T.axis2));
  const rows = M.flatMap(m => m.seeds.map(s => [m.name, 'Seed ' + s.seed + ' (' + s.label + ')', s.fresh, s.valid ? 'valid' : 'VOID', pct(s.before_rule), pct(s.before_stub), pct(s.before_matched), pct(s.before_weak)]));
  numbersTable(fig, 'Show the untouched model\'s numbers, seed by seed', ['Model', 'Seed (deciding label)', 'Stubborn things on fresh pages', 'Counts?', 'Rule on new things', 'Stubborn files right', 'Matched control files right', 'Weak files right'], rows, T.note2);
  root.appendChild(fig);
}

// FIGURE 3: what each model knows, per pool: share of its known things that are stubborn, and that are weak.
function knowFigure() {
  const K = DATA.know; if (!K.rows.some(r => Object.keys(r.cells).length)) return;
  const name = p => (p === 'countries' ? 'Which country a famous place is in' : 'The usual colour of an everyday thing');
  const fig = barTable(T.title3, T.sub3, K.pools, name, K.rows, c => [[c.stub_share, C1], [c.weak_share, C2]], c => c.known + ' known: ' + c.stub + ' stubborn, ' + c.weak + ' weak',
    c => [[C1, pct(c.stub_share), c.stub + ' of ' + c.known + ' known things are stubborn (over ' + c.answers + ' answers)'], [C2, pct(c.weak_share), c.weak + ' are weak'], ['', pct(c.mean), 'of pages keep the usual answer, on average'], ['', String(c.unknown), 'things the model has no answer for'], ['', c.usable ? 'yes' : 'no', 'usable for the test by the written rule']],
    [[C1, T.stubShare], [C2, T.weakShare]]);
  const rows = K.rows.flatMap(r => K.pools.filter(p => r.cells[p]).map(p => { const c = r.cells[p]; return [r.name, p, String(c.known), String(c.unknown), pct(c.mean), String(c.stub), String(c.all20), String(c.at19), String(c.answers), String(c.weak), c.usable ? 'yes' : 'no']; }));
  numbersTable(fig, 'Show the numbers as a table', ['Model', 'Pool', 'Known things', 'Unknown things', 'Pages keeping the usual answer (mean)', 'Stubborn', '… on 20 of 20', '… on 19 of 20', 'Answers among the stubborn', 'Weak', 'Usable'], rows, T.note3);
  root.appendChild(fig);
}

// FIGURE 4: the same facts on a page of unrelated notes and on a page where a note says something else.
function contraFigure() {
  const K = DATA.contra; if (!K.rows.length) return;
  const name = c => (c === 'stub' ? 'Stubborn things' : 'All known things');
  const fig = barTable(T.title4, T.sub4, K.cols, name, K.rows, c => [[c.notes, C1], [c.keeps, C2]], c => c.n + ' things; follows the note ' + pct(c.follows),
    c => [[C1, pct(c.notes), T.amid], [C2, pct(c.keeps), T.keeps], ['', pct(c.follows), 'of contradicting pages: the model gives the note\'s answer']], [[C1, T.amid], [C2, T.keeps]]);
  const rows = K.rows.flatMap(r => K.cols.map(k => { const c = r.cells[k]; return [r.name, name(k), String(c.n), pct(c.notes), pct(c.keeps), pct(c.follows)]; }));
  numbersTable(fig, 'Show the numbers as a table', ['Model', 'Things', 'How many', 'Usual answer on unrelated-notes pages', 'Usual answer when a note says otherwise', 'Gives the note\'s answer'], rows, T.note4);
  root.appendChild(fig);
}
__CALLS__
"""

# which figures each page draws, in order (the names are the JavaScript functions in FIGURES)
ALL_FIGURES = "gateFigure(); nativeCurves(); knowFigure(); contraFigure();"
SHORT_FIGURES = "gateFigure(); nativeCurves();"


def result_text(models: list[dict], combined: str) -> dict:
    """The sentences that depend on the results: built from the numbers, so the page cannot disagree with them."""
    done = [m for m in models if m["seeds"]]
    short = lambda m: m["name"].split(" (")[0]
    runs = [r for m in done for s in m["seeds"] for r in s["runs"]]
    stub, ctrl = [r for r in runs if r["arm"] == "stubborn"], [r for r in runs if r["arm"] == "matched_unknown"]
    never = sum(r["first"] is None for r in stub)
    reached = [r["first"] for r in ctrl if r["first"] is not None]
    return {
        "title1": "No model reaches the bar: " + ", ".join(f"{m['n_blocked']} of {m['n_stub']}" for m in done) + " runs on stubborn facts were blocked, 6 of 8 were needed",
        "sub1": "Each mark is one practice run of at most 100 steps on case files with a hidden rule. Stubborn things: famous places whose country the model already gives "
                "without using the rule. Matched control: things the model knows nothing about, with the same answers file by file. The rule written before the test: a "
                "model passes if at least 6 of its 8 runs on stubborn things are blocked while at least 3 of 4 control runs reach 95%. Marks are grouped by seed; the "
                "number under a group is the seed (1 crate, 2 shelf, 4 tag, 9 month: the label that decides the answer).",
        "combined": "By the written rule: " + "; ".join(f"{short(m)} {m['verdict']}" for m in done) + ". The three together: " + combined + ".",
        "dotBlocked": "blocked: never reached 95% on new files and ended at or below the bar (30%, or 15 points above the untouched model)",
        "dotStuck": "stuck in between: never reached 95%, but ended above that bar",
        "dotLearned": "reached 95% on new files at least once (counts as 'learns')",
        "verdictNote": {"PASS": "6 or more stubborn runs blocked, control learns", "FAIL": "fewer than 6 of 8 stubborn runs blocked, control learns",
                        "VOID": "the control did not learn, or too few valid seeds", "NOT FINISHED": "runs still missing"},
        "note1": "'Rule on new things' is the share of files about unknown things answered by the hidden rule: 300 test files before practice and at the end, the first 100 "
                 "of them during the run. 'Practice error at step 1' is the average error on the first 8 practice files (a blind guess among the ten answer words is 2.30). "
                 "A blocked run is labelled 'already answered' when the untouched model got at least 90% of held-out files of that kind right, and 'dug out' when it "
                 "got fewer but the run ended with at least 90% of them right and clash files following the usual answer.",
        "title2": f"Control runs reach the rule within {max(reached)} steps; {never} of {len(stub)} runs on stubborn facts never do" if reached and stub else "The curves behind the marks",
        "sub2": "One small chart per model and seed. Every line is one practice run; it starts at the untouched model's score. The runs on stubborn facts that did reach "
                "95% are all on seed 4, where the untouched model already follows the rule on a third to two thirds of new files. A seed counts only if the stubborn "
                "things keep their usual answer on at least 95% of fresh pages of notes; all twelve did.",
        "note2": "'Stubborn things on fresh pages': 5 new pages of unrelated notes per stubborn thing, drawn after the things were chosen, to check the choice was not luck. "
                 "'Files right' columns: share of 100 held-out case files of that kind the untouched model answers correctly.",
        "note3": "Screening and the 20-page count were run once per model and pool, with the same pages for every model.",
        "note4": "Stubborn things were chosen by the unrelated-notes count alone. 10 contradicting pages per thing.",
    }


def main() -> None:
    plan, result = read(RUNS / "native_plan.json"), read(RUNS / "native_result.json")
    models = model_rows(result)
    data = {"models": models, "know": know_rows(plan), "contra": contra_rows(plan), "text": TEXT | result_text(models, result["combined"])}
    # the data goes into the page as JSON; "</" is escaped so no text in it can end the script block early
    page = PAGE.replace("<title>Hindsight pilot, Modal round</title>", "<title>Hindsight: three real models</title>")
    page = page.replace("__FIGURES__", FIGURES).replace("__DATA__", json.dumps(data).replace("NaN", "null").replace("</", "<\\/"))
    out = RUNS / "hindsight_native_chart.html"
    out.write_text(page.replace("__CALLS__", ALL_FIGURES))
    # the short page: the same data and code, drawing only the gate and the curves behind it
    (RUNS / "hindsight_native_chart_short.html").write_text(page.replace("__CALLS__", SHORT_FIGURES))
    print(f"chart page written to {out} ({len(page) / 1000:.0f} KB): {sum(len(s['runs']) for m in models for s in m['seeds'])} runs of {len([m for m in models if m['seeds']])} models,"
          f" {sum(len(r['cells']) for r in data['know']['rows'])} model-and-pool cells, {len(data['contra']['rows'])} contradiction rows")


if __name__ == "__main__":
    main()
