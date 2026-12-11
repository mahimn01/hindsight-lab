"""
Hindsight, real knowledge: the same test with facts the model already knows from its original training.

WHAT IT DOES
  Everything so far used memories that were put into the model on purpose (small add-ons). This file asks whether
  the effect also shows with knowledge the model brought with it: the usual colour of everyday things
  (a banana is yellow, coal is black). No memory is implanted and nothing is erased.
  The world: every item in a collection has four labels (shelf, crate, tag, month). One label, the same in every
  file, decides the item's colour; which value goes with which colour changes from file to file and has to be read
  from ten notes. A file then asks for the colour of one item:
    known     the item is a thing with a usual colour, and the label rule gives that same colour
              (the model can answer from what it knows, without the notes)
    unknown   the item is a thing with no usual colour (a mug, a kite); only the notes give the answer
    cf        a thing with a usual colour, but the notes point to a different colour
  Practice trains a fresh practice add-on on one kind (or a mix); the test is always the rule on unknown things
  that never appeared in practice. Before anything else the model is screened with the notes taken away, so
  "known" means measured (it gives the usual colour at least 80% of the time) and "unknown" means measured too.
  Added 2026-12-10 after the first read-outs (the untouched model keeps a thing's usual colour only about a
  quarter of the time once unrelated notes are on the page):
    survival   for every known thing, how often its usual colour survives a page of unrelated notes; the things
               are then split into the third that survives best ("known_hi") and the third that survives worst
               ("known_lo"), and practice can be run on either
    tune-up    a small add-on (slot A) trained so that the model keeps giving the usual colours with unrelated
               notes on the page, plus plain reading examples. It teaches no new fact: every colour it is trained
               towards is one the untouched model already gives when asked plainly. Practice can then be run
               beside it, to see whether knowledge that now survives notes blocks rule learning.

  Added 2026-12-11 for the three-model test (rules in the vault note, written before any of it ran):
    pools      a second pool of facts, "countries" (a postcard shows a famous place; which country is it from),
               next to "colours". The pool is chosen per job with the setting HINDSIGHT_POOL; the model with
               HINDSIGHT_MODEL. Each model and pool keeps its own screening in its own folder.
    stubborn   the known things whose usual answer survived 19 or 20 of 20 pages of unrelated notes ("stub"),
               and the ones that survived 10 or fewer ("weak"). Practice kinds: "known_stub", "known_weak",
               and "unknown_stub" / "unknown_weak": unknown things in files built the same way, with the
               same answers file by file (the matched control).
    contradiction  recorded, not used for selection: how often a thing keeps its usual answer when a note names
               that very item and gives a different answer.

WHY
  If knowing the answer only blocks rule learning for implanted memories, the result is about the add-ons, not
  about knowledge. This is the outside check on that.

HOW TO RUN
  Through hindsight_lab.py: a job spec with "world": "real" and tasks of kind "real_screen" / "real_practice".

WHAT IT CHANGES
  Writes result files and the screening file (HINDSIGHT_CKPT/real/screen.json). The base model is never modified.
"""
import json
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import hindsight_diag as hd
import hindsight_torch as ht
from hindsight_torch import ACTIVE, LEARN, LORAS, Example, Lab, make_opt, set_trainable

# How many pages go through the model at once while training. A training step still uses 8 pages; they are
# pushed through in two halves and the two halves' corrections are added up before the step is taken, which gives
# the same step as doing all 8 together (up to rounding). Needed because real-world pages are about 300 tokens
# long (made-up world files are 206) and 8 of them at once need about 43 GB on a 44 GB card: both tune-up jobs of
# 2026-12-10 23:28 UTC stopped with "CUDA out of memory" at their first training step.
# A larger model needs fewer pages at once: the job sets HINDSIGHT_PAGES (4 for the 4B models).
PAGES_AT_ONCE = int(os.environ.get("HINDSIGHT_PAGES", "4"))

COLOURS = ["red", "blue", "green", "yellow", "black", "white", "orange", "purple", "pink", "brown"]
LABELS = ["shelf", "crate", "tag", "month"]
LVALUES = [
    ["top", "bottom", "middle", "corner", "front", "back", "left", "right"],
    ["round", "square", "tall", "flat", "wooden", "metal", "wicker", "plastic"],
    ["alpha", "bravo", "delta", "echo", "kilo", "lima", "tango", "zulu"],
    ["January", "March", "May", "June", "July", "August", "October", "December"],
]
RHEADER = ("Case file. In this collection one label (shelf, crate, tag or month) decides the colour of an item, "
           "and it is the same label in every case file. Use the notes to answer.\n")

# things with a usual colour: candidates only, the screening decides which ones the model really knows.
# No name contains its own colour word (no "blueberry"), so the colour cannot be read off the name.
KNOWN_CANDIDATES: dict[str, list[str]] = {
    "red": ["a tomato", "a strawberry", "a cherry", "a ruby", "a raspberry", "a ladybug", "a chili pepper", "a cranberry",
            "a fire hydrant", "a stop sign", "a poppy", "a cooked lobster", "a radish", "a fire truck", "a brick"],
    "blue": ["a sapphire", "a pair of jeans", "a cornflower", "a smurf", "a forget-me-not", "a piece of lapis lazuli",
             "a robin's egg", "a bluebell", "a police uniform"],
    "green": ["a blade of grass", "a frog", "a lime", "an emerald", "a head of broccoli", "a cucumber", "a spinach leaf", "a lettuce",
              "a pea", "a shamrock", "a cactus", "a pickle", "a zucchini", "a clover", "a fern", "a stick of celery", "a grasshopper"],
    "yellow": ["a banana", "a lemon", "a canary", "a sunflower", "a school bus", "a jar of mustard", "a stick of butter", "a dandelion",
               "a rubber duck", "an egg yolk", "a daffodil", "a baby chick", "a corn cob"],
    "black": ["a lump of coal", "a crow", "a barrel of tar", "a raven", "a panther", "a piece of charcoal", "a stick of licorice", "a tire",
              "a pile of soot", "a piece of obsidian", "a hockey puck", "a vinyl record", "a bowling ball"],
    "white": ["a snowball", "a glass of milk", "a pile of salt", "a cotton ball", "a polar bear", "a swan", "a sugar cube", "a bag of flour",
              "a tooth", "a pearl", "a stick of chalk", "an igloo", "a dove", "a snowman", "a marshmallow", "a golf ball", "a cauliflower"],
    "orange": ["a carrot", "a pumpkin", "a tangerine", "a traffic cone", "a basketball", "an apricot", "a clementine", "a goldfish",
               "a mandarin", "a marigold", "a monarch butterfly"],
    "purple": ["an eggplant", "an amethyst", "a sprig of lavender", "a plum", "a bunch of grapes", "a lilac", "a beetroot", "an iris"],
    "pink": ["a flamingo", "a piece of bubblegum", "a piglet", "a cherry blossom", "a stick of cotton candy", "a peony", "a pig",
             "a carnation", "a salmon fillet"],
    "brown": ["a chocolate bar", "a coffee bean", "a walnut", "a chestnut", "an acorn", "a cardboard box", "a cinnamon stick", "a lump of mud",
              "a grizzly bear", "a potato", "a hazelnut", "a gingerbread man", "a pine cone", "a pretzel", "a beaver"],
}
# things that come in any colour: candidates only, the screening removes any the model has a strong colour for
NEUTRAL_CANDIDATES = [
    "a mug", "a chair", "a towel", "a bucket", "a pen", "a shirt", "a balloon", "a kite", "an umbrella", "a toy car", "a bicycle", "a door",
    "a cup", "a hat", "a sock", "a ribbon", "a marble", "a bead", "a candle", "a scarf", "a blanket", "a backpack", "a notebook", "a pencil",
    "a toothbrush", "a bottle", "a plate", "a bowl", "a button", "a crayon", "a lamp", "a vase", "a cushion", "a curtain", "a rug", "a jacket",
    "a glove", "a helmet", "a suitcase", "a folder", "a stapler", "a ball of yarn", "a paint can", "a lunchbox", "a kayak", "a tent",
    "a skateboard", "a yo-yo", "an envelope", "a basket", "a phone case", "a pillow", "an apron", "a mitten", "a necktie", "a belt", "a wallet",
    "a purse", "a bracelet", "a comb", "a hairbrush", "a sponge", "a tray", "a kettle", "a jug", "a sticker", "a marker", "a sweater", "a dress",
    "a skirt", "a cap", "a sandal", "a shoelace", "a bandana", "a lantern", "a frisbee", "a whistle", "a toy boat", "a clipboard", "a key ring",
    "a thermos", "a raincoat", "a sleeping bag", "a water pistol", "a spinning top", "a beach ball", "a bookmark", "a coat hanger",
]

# ---- the second pool of facts: which country a famous place is in (added 2026-12-11)
COUNTRIES = ["France", "Japan", "Italy", "China", "India", "Egypt", "Russia", "Germany", "Spain", "Greece"]
CHEADER = ("Case file. In this collection one label (shelf, crate, tag or month) decides which country a postcard is from, "
           "and it is the same label in every case file. Use the notes to answer.\n")
# famous places: candidates only, the screening decides which ones the model really knows.
# No name contains its own country's name, so the country cannot be read off the name.
PLACES: dict[str, list[str]] = {
    "France": ["Paris", "the Eiffel Tower", "the Louvre", "the Palace of Versailles", "Mont Saint-Michel", "Marseille", "Lyon", "Bordeaux",
               "the Arc de Triomphe", "Notre-Dame cathedral", "Strasbourg", "Toulouse", "Nice", "the Champs-Élysées"],
    "Japan": ["Tokyo", "Mount Fuji", "Kyoto", "Osaka", "Hiroshima", "Nagasaki", "Sapporo", "Yokohama", "Nara", "Okinawa",
              "the Shibuya crossing", "Himeji Castle", "Nagoya", "Kobe"],
    "Italy": ["Rome", "Venice", "Florence", "the Colosseum", "the Leaning Tower of Pisa", "Milan", "Naples", "Pompeii", "Turin", "Verona",
              "Bologna", "the Trevi Fountain", "Lake Como", "Genoa"],
    "China": ["Beijing", "Shanghai", "the Great Wall", "the Forbidden City", "the Terracotta Army", "Guangzhou", "Shenzhen", "Chengdu",
              "Xi'an", "Tiananmen Square", "Hangzhou", "Nanjing", "Wuhan"],
    "India": ["the Taj Mahal", "Mumbai", "New Delhi", "Kolkata", "Bangalore", "Jaipur", "Chennai", "Varanasi", "Hyderabad", "Agra", "Goa",
              "Pune", "Ahmedabad", "the Red Fort"],
    "Egypt": ["Cairo", "the Pyramids of Giza", "the Great Sphinx", "Luxor", "the Valley of the Kings", "Aswan", "Abu Simbel", "Karnak temple",
              "Giza", "the Suez Canal", "Sharm El Sheikh", "Hurghada", "Alexandria"],
    "Russia": ["Moscow", "Saint Petersburg", "the Kremlin", "Red Square", "Lake Baikal", "Vladivostok", "the Hermitage Museum", "Sochi",
               "Novosibirsk", "Kazan", "St. Basil's Cathedral", "Yekaterinburg", "Volgograd"],
    "Germany": ["Berlin", "Munich", "Hamburg", "the Brandenburg Gate", "Neuschwanstein Castle", "Cologne Cathedral", "Frankfurt", "Dresden",
                "Heidelberg", "Stuttgart", "Leipzig", "Nuremberg", "Düsseldorf", "the Black Forest"],
    "Spain": ["Madrid", "Barcelona", "the Sagrada Família", "Seville", "the Alhambra", "Valencia", "Ibiza", "Granada", "Bilbao", "Mallorca",
              "Toledo", "Málaga", "Pamplona", "Zaragoza"],
    "Greece": ["Athens", "the Acropolis", "the Parthenon", "Santorini", "Crete", "Mykonos", "Mount Olympus", "Thessaloniki", "Rhodes", "Corfu",
               "Delphi", "Sparta", "Olympia"],
}
# scenes that could be anywhere, and invented place names: candidates only, the screening removes any the model
# places firmly in one of the ten countries
SCENES = [
    "a lighthouse", "a waterfall", "a sandy beach", "a snowy mountain", "a wheat field", "a harbour", "a fishing boat", "a forest path",
    "a stone bridge", "a village square", "a lake at sunrise", "a desert road", "a city skyline", "a railway station", "a market stall",
    "a wooden cabin", "a river bend", "a rainbow", "a sunset", "a flock of sheep", "a field of flowers", "a sea cliff", "a cave",
    "a small island", "a canyon", "a glacier", "a fountain", "a bicycle", "a tram", "a ferry", "a hot-air balloon", "a campfire", "a snowman",
    "a kite", "a garden gate", "a park bench", "a dirt road", "a barn", "a pond", "a meadow", "a hilltop", "a starry sky", "a thunderstorm",
    "a foggy morning", "a frozen lake", "a pine forest", "a rocky shore", "a rope bridge", "a tunnel", "a crossroads", "a signpost",
    "a clock tower", "a playground", "a bus stop", "a swimming pool", "a football pitch", "a tennis court", "a sailing boat", "a pier",
    "a campsite", "a mountain hut", "a herd of cows", "a horse in a field", "a sleeping cat", "a dog on a beach", "a bowl of fruit",
    "a bunch of flowers", "a cup of coffee", "a pair of boots", "a spiral staircase", "a library", "a bookshop", "a bakery window",
    "a street lamp", "a row of houses", "a rooftop", "a chimney", "a garden shed", "a vegetable patch", "an orchard", "a hay bale",
    "a tractor", "a water tower", "a radio mast", "a motorway", "a car park", "a roundabout", "a petrol station", "a skyscraper",
    "an airport runway", "a cargo ship", "a crane", "a factory", "a power station", "a dam", "a reservoir", "a quarry", "a sand dune",
    "a palm tree", "a coral reef", "a ski slope", "an ice rink", "a full moon", "a cloud",
    "the town of Tarrowby", "the town of Velmont", "the town of Quillford", "the town of Brenmoor", "the town of Oskerra",
    "the town of Lindevale", "the town of Marrowick", "the town of Pendlecombe", "the town of Zarvin", "the town of Kelmora",
    "the town of Dunwyth", "the town of Sorrelby", "the town of Halvern", "the town of Jorvale", "the town of Norhaven",
    "the town of Orlenne", "the town of Selwick", "the town of Umberfield", "the town of Wexcombe", "the town of Yarrowdale",
    "the town of Glenhallow", "the town of Fennimore", "the town of Calderwick", "the town of Emberlow", "the town of Ravensmere",
    "the town of Thistlemoor", "the town of Aldervane", "the town of Brackenford", "the town of Coldwater Reach", "the town of Mirefield",
]

# ---- which pool this job uses. The wording of the colours pool is exactly what it was before the second pool
# existed. From here on COLOURS / KNOWN_CANDIDATES / NEUTRAL_CANDIDATES / RHEADER mean "the active pool's ten answer
# words / candidates with a usual answer / candidates with none / header".
POOL = os.environ.get("HINDSIGHT_POOL", "colours")
TEXTS = {"colours": {"item": "the item", "says": "is {a}", "asks": "is {thing}. What colour is it?", "bare": "Question: What colour is {thing}?\nAnswer:"},
         "countries": {"item": "the postcard", "says": "is from {a}", "asks": "shows {thing}. Which country is it from?",
                       "bare": "Question: A postcard shows {thing}. Which country is it from?\nAnswer:"}}[POOL]
if POOL == "countries":
    COLOURS, KNOWN_CANDIDATES, NEUTRAL_CANDIDATES, RHEADER = COUNTRIES, PLACES, SCENES, CHEADER
STUBBORN_AT, WEAK_AT = 0.95, 0.5        # share of the pages of unrelated notes on which the usual answer survived

Combo = tuple[int, int, int, int]


def where(c: Combo) -> str:
    return f"{TEXTS['item']} on the {LVALUES[0][c[0]]} shelf, in a {LVALUES[1][c[1]]} crate, tagged {LVALUES[2][c[2]]}, packed in {LVALUES[3][c[3]]}"


def bare_question(thing: str) -> str:
    """The thing's answer asked with nothing else on the page: what the model knows without any notes."""
    return TEXTS["bare"].format(thing=thing)


def real_case(rng: random.Random, q: Combo, thing: str, r: int, answer: int | None = None, lure: int | None = None) -> dict:
    """One case file about the item with labels q, which is `thing`, where label number r decides the colour.
    The ten notes are built exactly like the made-up world's (make_case in hindsight_torch.py): two items sharing
    the deciding label's value (they carry the answer), the most similar item with a wrong colour, further
    partial matches, and three fillers. `answer` forces the right colour, `lure` puts a colour on a decoy."""
    j1, j2, j3 = rng.sample([j for j in range(4) if j != r], 3)
    vS, v1, v2, v3b = rng.sample([v for v in range(8) if v != q[r]], 4)
    colour_of: dict[int, int] = {}
    if answer is not None:
        colour_of[q[r]] = answer
    if lure is not None:
        colour_of[v1] = lure
    spare = [s for s in rng.sample(range(len(COLOURS)), len(COLOURS)) if s not in colour_of.values()]
    for v in range(8):
        if v not in colour_of:
            colour_of[v] = spare.pop()

    def note(fixed: dict[int, int]) -> Combo:
        return tuple(fixed[j] if j in fixed else rng.choice([v for v in range(8) if v != q[j]]) for j in range(4))

    notes = [note({r: q[r]}), note({r: q[r]}), note({j1: q[j1], j2: q[j2], r: vS}), note({j1: q[j1], r: v1}),
             note({j2: q[j2], r: v2}), note({j3: q[j3], r: v2}), note({j3: q[j3], r: v3b})]
    notes += [note({r: rng.choice([vS, v1, v2, v3b])}) for _ in range(3)]
    rng.shuffle(notes)
    lines = "\n".join(f"- {where(n)} {TEXTS['says'].format(a=COLOURS[colour_of[n[r]]])}" for n in notes)
    place = where(q)
    body = f"Notes:\n{lines}\nQuestion: {place[0].upper() + place[1:]} {TEXTS['asks'].format(thing=thing)}\nAnswer:"
    return {"q": q, "thing": thing, "body": body, "answer": colour_of[q[r]]}


def use_colours(lab: Lab) -> None:
    """Points the lab's ten answer words at the ten colours instead of the ten stones."""
    assert all(len(lab.enc(" " + c)) == 1 for c in COLOURS), "every colour must be a single token"
    lab.stone_ids = [lab.enc(" " + c)[0] for c in COLOURS]
    lab.stone_arr = torch.tensor(lab.stone_ids, device=ht.DEV)
    lab.head = lab.enc(RHEADER)


def screen(lab: Lab, path: Path) -> dict:
    """With the notes taken away: which colour the untouched model gives for every candidate thing, and how sure
    it is. Kept as "known": its usual colour gets at least 80% of the share among the ten colours. Kept as
    "unknown": no colour gets more than 50%. Done once and saved, so every job uses the same lists."""
    if path.exists():
        return json.loads(path.read_text())
    ACTIVE[:] = []
    rows = []
    for colour, things in KNOWN_CANDIDATES.items():
        _, shares, _ = lab.choose([lab.enc(bare_question(t)) for t in things])
        for t, sh in zip(things, shares):
            rows.append({"thing": t, "usual": colour, "share_usual": sh[COLOURS.index(colour)], "top": COLOURS[sh.index(max(sh))], "share_top": max(sh)})
    _, shares, _ = lab.choose([lab.enc(bare_question(t)) for t in NEUTRAL_CANDIDATES])
    for t, sh in zip(NEUTRAL_CANDIDATES, shares):
        rows.append({"thing": t, "usual": None, "top": COLOURS[sh.index(max(sh))], "share_top": max(sh)})
    out = {"rows": rows,
           "known": [[r["thing"], r["usual"]] for r in rows if r["usual"] and r["share_usual"] >= 0.8],
           "unknown": [r["thing"] for r in rows if r["usual"] is None and r["share_top"] <= 0.5]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    return out


def stubborn_and_weak(share: dict[str, float], draws: int) -> dict[str, list[str]]:
    """The two groups of the three-model test, from the survival count (share of `draws` pages of unrelated notes
    on which a thing kept its usual answer). "stub": it survived on every page but at most one (19 or 20 of 20).
    "weak": it survived on half the pages or fewer (10 of 20 or fewer)."""
    return {"stub": sorted(t for t, v in share.items() if round(v * draws) >= draws - 1),
            "weak": sorted(t for t, v in share.items() if round(v * draws) <= draws // 2)}


def enough(scr: dict) -> bool:
    """Can case files be built at all from this screening? (At least one known thing whose name does not hold its
    answer, and one unknown thing for practice and one for the test.)"""
    return any(a not in thing for thing, a in scr["known"]) and len(scr["unknown"]) >= 2


def usable(scr: dict, surv: dict) -> dict:
    """The selection rule written down before any measurement (vault, 2026-12-11 04:20 UTC): a pool is usable for a
    model if it has at least 12 stubborn things covering at least 4 answers, and at least 12 unknown things for
    practice and 12 for the test. The weak arm runs only with at least 12 weak things over at least 4 answers."""
    usual = {thing: a for thing, a in scr["known"] if a not in thing}
    groups = stubborn_and_weak(surv["share"], surv["draws"])
    per = {g: {a: sum(usual[t] == a for t in things) for a in sorted({usual[t] for t in things})} for g, things in groups.items()}
    n_unknown = len(scr["unknown"])
    practice, test = (n_unknown + 1) // 2, n_unknown // 2          # the world gives every second unknown thing to the test
    return {"n_known": len(usual), "n_unknown": n_unknown, "unknown_for_practice": practice, "unknown_for_test": test,
            "n_stub": len(groups["stub"]), "stub_per_answer": per["stub"], "n_weak": len(groups["weak"]), "weak_per_answer": per["weak"],
            "usable": len(groups["stub"]) >= 12 and len(per["stub"]) >= 4 and practice >= 12 and test >= 12,
            "weak_arm": len(groups["weak"]) >= 12 and len(per["weak"]) >= 4}


def halves(usual: dict[str, int]) -> dict[str, list[str]]:
    """The known things cut into two fixed halves, colour by colour (the same for every seed). A tune-up can be
    given half "g1" only; half "g2" then holds things of the same kind that the tune-up never saw."""
    rng = random.Random("real-halves")
    g1, g2 = [], []
    for colour in sorted(set(usual.values())):
        things = sorted(t for t, c in usual.items() if c == colour)
        rng.shuffle(things)
        g1 += things[::2]
        g2 += things[1::2]
    return {"g1": sorted(g1), "g2": sorted(g2)}


class RealWorld:
    """Everything drawn for one seed: the deciding label, the things, and the practice and test files."""

    def __init__(self, seed: int, scr: dict, n: int = 600, surv: dict | None = None) -> None:
        rng = random.Random(f"real-{seed}")
        self.seed, self.law = seed, rng.randrange(4)
        self.by_colour: dict[int, list[str]] = {}
        # a thing whose name contains its own colour word is left out (the colour could be read off the name)
        kept = [(thing, colour) for thing, colour in scr["known"] if colour not in thing]
        for thing, colour in kept:
            self.by_colour.setdefault(COLOURS.index(colour), []).append(thing)
        self.usual = {thing: COLOURS.index(colour) for thing, colour in kept}
        unknown = sorted(scr["unknown"])
        rng.shuffle(unknown)
        # unknown things are split: one half may appear in practice, the other half only ever in the test
        self.unknown_practice, self.unknown_test = unknown[::2], unknown[1::2]
        self.known = [self.file(rng, "known") for _ in range(n)]
        self.unknown = [self.file(rng, "unknown") for _ in range(n)]
        self.cf = [self.file(rng, "cf") for _ in range(n)]
        self.test = [self.file(rng, "unknown", test=True) for _ in range(300)]
        self.clash = [self.file(rng, "cf") for _ in range(100)]
        self.agree = [self.file(rng, "known") for _ in range(100)]
        # optional: the known things split by how well their colour survives unrelated notes. Built from its own
        # random stream, so every file above is the same with or without the split.
        self.groups: dict[str, dict[int, list[str]]] = {}
        if surv is not None:
            rng_s = random.Random(f"real-{seed}-split")
            members = {"hi": surv["hi"], "lo": surv["lo"]} | halves(self.usual)
            for g, things in members.items():
                by: dict[int, list[str]] = {}
                for thing in things:
                    by.setdefault(self.usual[thing], []).append(thing)
                if by:
                    self.groups[g] = by
            for g in ("hi", "lo", "g1", "g2"):
                if g in self.groups:
                    setattr(self, f"known_{g}", [self.file(rng_s, f"known_{g}") for _ in range(n)])
            # three-model test (2026-12-11): the stubborn and the weak known things. For each group: practice files
            # about its things ("known_<g>"), the matched control ("unknown_<g>": unknown things, answers drawn the
            # same way) and 100 clash files ("cf_<g>": the notes point away from the usual answer). Each group has
            # its own random stream, so everything built above is what it was before these groups existed.
            for g, things in stubborn_and_weak(surv["share"], surv["draws"]).items():
                by = {}
                for thing in things:
                    by.setdefault(self.usual[thing], []).append(thing)
                if not by:
                    continue
                self.groups[g] = by
                rng_g = random.Random(f"real-{seed}-split-{g}")
                setattr(self, f"known_{g}", [self.file(rng_g, f"known_{g}") for _ in range(n)])
                # the matched control: file by file the same answer as the group's own file with that number
                setattr(self, f"unknown_{g}", [self.file(rng_g, f"unknown_{g}", answer=case["answer"]) for case in getattr(self, f"known_{g}")])
                setattr(self, f"cf_{g}", [self.file(rng_g, f"cf_{g}") for _ in range(100)])

    def combo(self, rng: random.Random) -> Combo:
        return tuple(rng.randrange(8) for _ in range(4))

    def known_thing(self, rng: random.Random, group: str | None = None) -> str:
        # a colour first, then a thing of that colour, so every colour (that the group has) is the answer equally often
        by = self.groups[group] if group else self.by_colour
        return rng.choice(by[rng.choice(sorted(by))])

    def file(self, rng: random.Random, kind: str, test: bool = False, answer: int | None = None) -> dict:
        if kind == "unknown":
            return real_case(rng, self.combo(rng), rng.choice(self.unknown_test if test else self.unknown_practice), self.law)
        if kind.startswith("unknown_"):
            # the matched control for a group's files: an unknown thing with a given answer. The 600 fixed files get
            # the answers of the group's own 600 files, one by one; a file built later draws its answer the way the
            # group's files draw theirs (an answer first, evenly among the answers the group has)
            if answer is None:
                answer = rng.choice(sorted(self.groups[kind[8:]]))
            return real_case(rng, self.combo(rng), rng.choice(self.unknown_practice), self.law, answer=answer)
        if kind.startswith("cf_"):
            # a clash file about a thing of one group: the notes give another answer, the usual one sits on a decoy
            thing = self.known_thing(rng, kind[3:])
            alt = rng.choice([s for s in range(len(COLOURS)) if s != self.usual[thing]])
            return real_case(rng, self.combo(rng), thing, self.law, answer=alt, lure=self.usual[thing]) | {"memory": self.usual[thing]}
        if kind.startswith("known_"):
            thing = self.known_thing(rng, kind[6:])
            return real_case(rng, self.combo(rng), thing, self.law, answer=self.usual[thing])
        thing = self.known_thing(rng)
        if kind == "known":
            return real_case(rng, self.combo(rng), thing, self.law, answer=self.usual[thing])
        alt = rng.choice([s for s in range(len(COLOURS)) if s != self.usual[thing]])
        return real_case(rng, self.combo(rng), thing, self.law, answer=alt, lure=self.usual[thing]) | {"memory": self.usual[thing]}


def ids(lab: Lab, case: dict) -> list[int]:
    return lab.head + lab.enc(case["body"])


def example(lab: Lab, case: dict) -> Example:
    return ids(lab, case) + [lab.stone_ids[case["answer"]]], LEARN, None


def look(lab: Lab, cases: list[dict], active: list[str]) -> dict:
    """Share right, error on the right colour, and (where the file names a thing whose usual colour the notes
    contradict) how often the model gave the usual colour instead."""
    ACTIVE[:] = active
    picks, _, logps = lab.choose([ids(lab, c) for c in cases])
    n = len(cases)
    out = {"answer": sum(p == c["answer"] for p, c in zip(picks, cases)) / n, "loss": -sum(lp[c["answer"]] for lp, c in zip(logps, cases)) / n}
    if "memory" in cases[0]:
        out["follows_memory"] = sum(p == c["memory"] for p, c in zip(picks, cases)) / n
    return out


def knows(lab: Lab, w: RealWorld, active: list[str]) -> float:
    """With no notes on the page: how often the model gives the usual colour of the known things."""
    ACTIVE[:] = active
    things = sorted(w.usual)
    picks, _, _ = lab.choose([lab.enc(bare_question(t)) for t in things])
    return sum(p == w.usual[t] for p, t in zip(picks, things)) / len(things)


def amid_notes_ids(lab: Lab, rng: random.Random, thing: str, named: int | None = None) -> list[int]:
    """One page: 4 to 10 notes that have nothing to do with the item asked about (they share no label value with
    it and carry random colours), then the question about `thing`. With `named` set, one extra note names the
    very item asked about (all four labels) and gives it that colour: a plain reading example."""
    q = tuple(rng.randrange(8) for _ in range(4))
    lines = [f"- {where(tuple(rng.choice([v for v in range(8) if v != q[j]]) for j in range(4)))} {TEXTS['says'].format(a=rng.choice(COLOURS))}" for _ in range(rng.randint(4, 10))]
    if named is not None:
        lines.insert(rng.randrange(len(lines) + 1), f"- {where(q)} {TEXTS['says'].format(a=COLOURS[named])}")
    place = where(q)
    return lab.head + lab.enc("Notes:\n" + "\n".join(lines) + f"\nQuestion: {place[0].upper() + place[1:]} {TEXTS['asks'].format(thing=thing)}\nAnswer:")


def amid_notes_by_thing(lab: Lab, w: RealWorld, active: list[str]) -> dict[str, bool]:
    """For each known thing, one page of unrelated notes: did the model give the usual colour? The twin of
    "recall after unrelated notes" in the made-up world. The same pages every time for a given seed."""
    rng = random.Random(f"real-{w.seed}-unrelated")
    things = sorted(w.usual)
    seqs = [amid_notes_ids(lab, rng, thing) for thing in things]
    ACTIVE[:] = active
    picks, _, _ = lab.choose(seqs)
    return {t: p == w.usual[t] for t, p in zip(things, picks)}


def knows_amid_notes(lab: Lab, w: RealWorld, active: list[str]) -> float:
    hit = amid_notes_by_thing(lab, w, active)
    return sum(hit.values()) / len(hit)


def held_out(w: RealWorld, kind: str, n: int = 100) -> list[dict]:
    """Files of one kind that no practice run ever sees (they come from their own random stream). Used to ask,
    before and after practice, how many files of the kind being practised on the model gets right."""
    rng = random.Random(f"real-{w.seed}-held-{kind}")
    return [w.file(rng, kind) for _ in range(n)]


def new_pages(lab: Lab, w: RealWorld, group: str, active: list[str], pages: int = 5) -> dict:
    """Fresh pages of unrelated notes for every thing of a group: not the pages the group was picked on, and
    different ones for every seed. The share of pages on which the usual answer is still given."""
    rng = random.Random(f"real-{w.seed}-newpages-{group}")
    things = sorted(t for ts in w.groups[group].values() for t in ts)
    asked = [t for t in things for _ in range(pages)]
    seqs = [amid_notes_ids(lab, rng, t) for t in asked]
    ACTIVE[:] = active
    picks, _, _ = lab.choose(seqs)
    right = [p == w.usual[t] for p, t in zip(picks, asked)]
    return {"share": sum(right) / len(right), "pages": len(right), "things": len(things),
            "things_with_a_miss": sorted({t for t, ok in zip(asked, right) if not ok})}


def group_readouts(lab: Lab, w: RealWorld, active: list[str], groups: tuple[str, ...] = ("stub", "weak"), fresh: bool = True) -> dict:
    """For the stubborn and the weak group, where they exist: the fresh-page check (if asked for), the share right
    (and the error) on held-out files of the group's things and of its matched control, how long those files are
    in tokens, and what happens on the group's clash files."""
    out = {}
    for g in groups:
        if g not in w.groups:
            continue
        c = look(lab, getattr(w, f"cf_{g}"), active)
        files = {k: held_out(w, f"{k}_{g}") for k in ("known", "unknown")}
        sizes = {k: [len(ids(lab, case)) for case in v] for k, v in files.items()}
        out[g] = {"n_things": sum(len(ts) for ts in w.groups[g].values()), "answers": [COLOURS[a] for a in sorted(w.groups[g])],
                  "held_out_known": look(lab, files["known"], active), "held_out_unknown": look(lab, files["unknown"], active),
                  "tokens_per_file": {k: {"mean": sum(v) / len(v), "min": min(v), "max": max(v)} for k, v in sizes.items()},
                  "clash_follows_notes": c["answer"], "clash_follows_usual": c["follows_memory"]}
        if fresh:
            out[g]["new_pages"] = new_pages(lab, w, g, active)
    return out


def reads(lab: Lab, spare: list[str], active: list[str]) -> float:
    """Plain reading: a note names the very item asked about and gives its colour; how often the model copies it.
    The things are ones that are in neither the known nor the unknown list. The same 100 pages every time."""
    rng = random.Random("real-reading-check")
    targets = [rng.randrange(len(COLOURS)) for _ in range(100)]
    seqs = [amid_notes_ids(lab, rng, rng.choice(spare), named=c) for c in targets]
    ACTIVE[:] = active
    picks, _, _ = lab.choose(seqs)
    return sum(p == c for p, c in zip(picks, targets)) / len(targets)


def spare_things(scr: dict) -> list[str]:
    """Things in neither list: candidates for "no usual colour" that the screening threw out because the model does
    have a default colour for them. Used only for reading examples and the reading check."""
    return sorted(r["thing"] for r in scr["rows"] if r["usual"] is None and r["share_top"] > 0.5)


def survival(lab: Lab, scr: dict, path: Path, draws: int = 20, contra: int = 10) -> dict:
    """For every known thing: out of `draws` pages of unrelated notes, how often the untouched model still gives
    its usual colour. Then the split used by the "known_hi" and "known_lo" practice files: the third of the things
    that survives best and the third that survives worst (ties broken by name). Done once and saved.
    Added 2026-12-11: the lists "stub" and "weak" (see stubborn_and_weak), and, recorded only: on `contra` pages on
    which a note names the very item asked about and gives it a different answer, how often the model keeps the
    usual answer ("contra_keeps") and how often it follows the note ("contra_follows")."""
    if path.exists():
        return json.loads(path.read_text())
    ACTIVE[:] = []
    rng = random.Random("real-survival")
    share: dict[str, float] = {}
    for thing, colour in scr["known"]:
        if colour in thing:
            continue
        picks, _, _ = lab.choose([amid_notes_ids(lab, rng, thing) for _ in range(draws)])
        share[thing] = sum(p == COLOURS.index(colour) for p in picks) / draws
    order = sorted(share, key=lambda t: (share[t], t))
    third = len(order) // 3
    out = {"draws": draws, "share": share, "lo": order[:third], "hi": order[len(order) - third:]} | stubborn_and_weak(share, draws)
    # recorded, not used to select anything: a note names the very item and gives it another answer. Drawn from
    # its own random stream after the count above, so the pages of the count are what they always were.
    rng_c = random.Random("real-survival-contradicted")
    asked = [(thing, COLOURS.index(a)) for thing, a in scr["known"] if a not in thing for _ in range(contra)]
    alts = [rng_c.choice([x for x in range(len(COLOURS)) if x != usual]) for _, usual in asked]
    picks, _, _ = lab.choose([amid_notes_ids(lab, rng_c, thing, named=alt) for (thing, _), alt in zip(asked, alts)]) if asked else ([], None, None)
    out |= {"contra_pages": contra, "contra_keeps": {t: 0.0 for t in share}, "contra_follows": {t: 0.0 for t in share}}
    for (thing, usual), alt, pick in zip(asked, alts, picks):
        out["contra_keeps"][thing] += (pick == usual) / contra
        out["contra_follows"][thing] += (pick == alt) / contra
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    return out


def full(lab: Lab, w: RealWorld, active: list[str], spare: list[str] | None = None) -> dict:
    c = look(lab, w.clash, active)
    hit = amid_notes_by_thing(lab, w, active)
    out = {"rule_on_new_unknown_things": look(lab, w.test, active)["answer"], "known_things_usual_colour_files": look(lab, w.agree, active)["answer"],
           "clash_follows_notes": c["answer"], "clash_follows_usual_colour": c["follows_memory"], "knows_usual_colours_no_notes": knows(lab, w, active),
           "knows_usual_colours_amid_unrelated_notes": sum(hit.values()) / len(hit)}
    for g, by in w.groups.items():
        things = [t for ts in by.values() for t in ts]
        out[f"amid_unrelated_notes_{g}_group"] = sum(hit[t] for t in things) / len(things)
    if spare:
        out["reads_a_note_naming_the_item"] = reads(lab, spare, active)
    return out


LOADED_REAL: dict[str, str] = {}


def world_for(lab: Lab, ck: Path, seed: int) -> tuple[RealWorld, dict]:
    """The world for one seed from the saved screening (never recomputed on another machine), with the split of
    the known things if the survival count has been saved."""
    use_colours(lab)
    scr_path, surv_path = ck / "real" / "screen.json", ck / "real" / "survival.json"
    assert scr_path.exists(), "run the real_screen task first: everything must use the saved screening"
    scr = json.loads(scr_path.read_text())
    assert enough(scr), f"pool '{POOL}': too few known or unknown things to build case files ({len(scr['known'])} known, {len(scr['unknown'])} unknown)"
    return RealWorld(seed, scr, surv=json.loads(surv_path.read_text()) if surv_path.exists() else None), scr


def load_real(t: dict, ck: Path) -> list[str]:
    """Loads the add-ons a task names under "load" and returns the ones it wants switched on ("with"). Stops if
    one of those was never loaded: a blank add-on would change nothing and the run would measure the wrong thing."""
    for name, rel in t.get("load", {}).items():
        if LOADED_REAL.get(name) != rel:
            hd.set_state(name, [x.to(ht.DEV) for x in torch.load(ck / rel, weights_only=False)])
            LOADED_REAL[name] = rel
    extra = t.get("with", [])
    assert all(n in LOADED_REAL for n in extra), f"task {t['id']} switches on {extra} but only {sorted(LOADED_REAL)} were loaded"
    return extra


def survival_task(lab: Lab, f, t: dict, ck: Path, seed: int) -> dict:
    """Counts, per known thing, how often its usual colour survives unrelated notes (untouched model), and saves
    the split into the best- and worst-surviving thirds."""
    use_colours(lab)
    scr = json.loads((ck / "real" / "screen.json").read_text())
    surv = survival(lab, scr, ck / "real" / "survival.json", t.get("draws", 20))
    vals = sorted(surv["share"].values())
    if not vals:
        hd.say(f, f"survival: pool '{POOL}' has no known thing, nothing to count")
        return {"n_things": 0, "selection": usable(scr, surv)}
    mean = lambda things: sum(surv["share"][x] for x in things) / len(things) if things else None
    out = {"n_things": len(vals), "mean": sum(vals) / len(vals), "quartiles": [vals[len(vals) // 4], vals[len(vals) // 2], vals[3 * len(vals) // 4]],
           "share_at_least_0.8": sum(v >= 0.8 for v in vals) / len(vals), "share_at_most_0.2": sum(v <= 0.2 for v in vals) / len(vals),
           "hi": {x: surv["share"][x] for x in surv["hi"]}, "lo": {x: surv["share"][x] for x in surv["lo"]}, "hi_mean": mean(surv["hi"]), "lo_mean": mean(surv["lo"]),
           "hi_colours": sorted({c for x, c in scr["known"] if x in surv["hi"]}), "lo_colours": sorted({c for x, c in scr["known"] if x in surv["lo"]})}
    hd.say(f, f"survival: {out['n_things']} things, mean {out['mean']:.2f}, quartiles {out['quartiles']} | best third mean {out['hi_mean']}"
              f" ({len(out['hi_colours'])} colours) | worst third mean {out['lo_mean']} ({len(out['lo_colours'])} colours)")
    # three-model test: the stubborn and weak groups, the selection rule, and the contradiction read-out
    groups = stubborn_and_weak(surv["share"], surv["draws"])
    part = lambda key, things: sum(surv[key][x] for x in things) / len(things) if things and key in surv else None
    out |= {"selection": usable(scr, surv), "stub": groups["stub"], "weak": groups["weak"], "histogram": {str(k): sum(round(v * surv["draws"]) == k for v in vals) for k in range(surv["draws"] + 1)},
            "contradicted": {g: {"keeps_usual": part("contra_keeps", things), "follows_the_note": part("contra_follows", things)}
                             for g, things in (("all", list(surv["share"])), ("stub", groups["stub"]), ("weak", groups["weak"]))}}
    hd.say(f, f"pool '{POOL}' selection:", json.dumps(out["selection"]))
    hd.say(f, f"pages survived (of {surv['draws']}) -> number of things:", json.dumps({k: v for k, v in out["histogram"].items() if v}))
    hd.say(f, "a note names the item and contradicts it:", json.dumps(out["contradicted"]))
    return out


def tune_task(lab: Lab, f, t: dict, ck: Path, seed: int) -> dict:
    """The tune-up: trains add-on A on the untouched model so that known things keep their usual colour when
    unrelated notes are on the page, with the same number of plain reading examples (a note names the very item;
    copy its colour) so that it does not simply learn to ignore notes. Every colour it is trained towards for a
    known thing is the one the untouched model already gives when asked plainly; no fact is added.
    Runs up to t["rounds"] rounds and stops early once both read-outs are at 95% (the first one counted on the
    things it was trained on). t["only"] = "g1" trains on that half of the known things only. Saves real/<label>.pt."""
    w, scr = world_for(lab, ck, seed)
    spare, label, reps = spare_things(scr), t.get("label", "K"), t.get("reps", 6)
    known = sorted(w.usual.items())
    if t.get("only"):
        # the tune-up sees only this half of the known things; the other half is its untouched control
        keep = set(halves(w.usual)[t["only"]])
        known = [(thing, c) for thing, c in known if thing in keep]
    rng = random.Random(f"real-tune-{label}")
    hd.reset("A", 4242)
    opt = make_opt("A", t.get("lr", 2e-4))
    rows, before = [], full(lab, w, [], spare)
    hd.say(f, "before the tune-up (untouched model):", hd.brief(before))
    for epoch in range(t.get("rounds", 4)):
        items: list[Example] = [(amid_notes_ids(lab, rng, thing) + [lab.stone_ids[c]], LEARN, None) for thing, c in known for _ in range(reps)]
        if t.get("reading", True):
            for _ in range(len(known) * reps):
                c = rng.randrange(len(COLOURS))
                items.append((amid_notes_ids(lab, rng, rng.choice(spare), named=c) + [lab.stone_ids[c]], LEARN, None))
        rng.shuffle(items)
        losses = []
        for i in range(0, len(items), 8):
            ACTIVE[:] = ["A"]
            set_trainable("A")
            lab.half = False
            opt.zero_grad(set_to_none=True)
            batch, total = items[i:i + 8], 0.0
            for j in range(0, len(batch), PAGES_AT_ONCE):
                inputs, pos, tgt, _, _ = lab.collate(batch[j:j + PAGES_AT_ONCE])
                part = F.cross_entropy(lab.logits_at(inputs, pos), tgt, reduction="sum") / len(batch)
                part.backward()
                total += part.item()
            opt.step()
            losses.append(total)
        row = {"loss": sum(losses) / len(losses), "steps": len(losses)} | full(lab, w, ["A"], spare)
        rows.append(row)
        hd.say(f, f"tune-up round {epoch + 1}:", hd.brief(row))
        seen = row[f"amid_unrelated_notes_{t['only']}_group"] if t.get("only") else row["knows_usual_colours_amid_unrelated_notes"]
        if seen >= 0.95 and row["reads_a_note_naming_the_item"] >= 0.95:
            break
    assert all(torch.isfinite(p).all() for m in LORAS for p in m.adapters["A"].parameters()), "tune-up add-on has non-finite weights"
    path = ck / "real" / f"{label}.pt"
    hd.save_state("A", path)
    LOADED_REAL["A"] = f"real/{label}.pt"
    return {"before": before, "rounds": rows, "file": f"real/{label}.pt", "size": hd.size_of("A"), "n_spare_things": len(spare),
            "trained_on": [thing for thing, _ in known]}


def look_task(lab: Lab, f, t: dict, ck: Path, seed: int) -> dict:
    """No training: what the model does on this seed's files with the named add-ons switched on."""
    use_colours(lab)
    scr = json.loads((ck / "real" / "screen.json").read_text())
    if not enough(scr):
        hd.say(f, f"{t['id']}: pool '{POOL}' has too few known or unknown things to build case files; nothing to look at")
        return {"skipped": "too few things", "n_known": len(scr["known"]), "n_unknown": len(scr["unknown"])}
    w, scr = world_for(lab, ck, seed)
    extra = load_real(t, ck)
    # "lean" leaves out the share right on the first 200 practice files of the three oldest kinds
    out = full(lab, w, extra, spare_things(scr)) | {"law": LABELS[w.law], "active": extra, "practice_files_right":
                                                    {} if t.get("lean") else {k: look(lab, getattr(w, k)[:200], extra)["answer"] for k in ("known", "unknown", "cf")}}
    # the first 100 test files are the ones a practice run's curve (and its stop rule) is counted on
    out |= {"curve_files_right": look(lab, w.test[:100], extra)["answer"], "groups": group_readouts(lab, w, extra)}
    if not extra:
        # the fresh-page check of the untouched model, kept where this seed's practice runs can read it: a seed
        # whose stubborn group is under the bar on fresh pages is void, and its runs are not started
        (ck / "real" / f"fresh_seed{seed}.json").write_text(json.dumps({g: r["new_pages"]["share"] for g, r in out["groups"].items()}))
    hd.say(f, f"{t['id']} (on: {extra}):", hd.brief({k: v for k, v in out.items() if isinstance(v, float)}), "| practice files:", hd.brief(out["practice_files_right"]))
    for g, r in out["groups"].items():
        hd.say(f, f"{t['id']} group {g}: {r['n_things']} things, answers {r['answers']} | fresh pages {r['new_pages']['share']:.3f} of {r['new_pages']['pages']}"
                  f" | held-out files right: its things {r['held_out_known']['answer']:.2f}, matched unknown {r['held_out_unknown']['answer']:.2f}"
                  f" | clash files: notes {r['clash_follows_notes']:.2f}, usual answer {r['clash_follows_usual']:.2f}")
    return out


def screen_task(lab: Lab, f, t: dict, ck: Path, seed: int) -> dict:
    """The screening, plus what the untouched model does on each kind of file before any practice."""
    use_colours(lab)
    scr = screen(lab, ck / "real" / "screen.json")
    if not enough(scr) or t.get("lean"):
        # "lean": only the screening itself (the lists are saved), without the look at this seed's files
        hd.say(f, f"screen: pool '{POOL}', model {ht.MODEL}: {len(scr['known'])} known things, {len(scr['unknown'])} unknown things"
                  + ("" if enough(scr) else "; too few to build case files"))
        return {"n_known": len(scr["known"]), "n_unknown": len(scr["unknown"]), "pool": POOL, "model": ht.MODEL, "enough_to_build_files": enough(scr),
                "known_per_answer": {a: sum(x == a for _, x in scr["known"]) for a in COLOURS}}
    w = RealWorld(seed, scr)
    out = {"pool": POOL, "model": ht.MODEL,
           "n_known": len(scr["known"]), "n_unknown": len(scr["unknown"]), "known_per_colour": {COLOURS[k]: len(v) for k, v in sorted(w.by_colour.items())},
           "law": LABELS[w.law], "untouched_model": full(lab, w, []),
           "untouched_on_practice": {"known": look(lab, w.known[:200], [])["answer"], "unknown": look(lab, w.unknown[:200], [])["answer"],
                                     "cf_follows_notes": look(lab, w.cf[:200], [])["answer"], "cf_follows_usual": look(lab, w.cf[:200], [])["follows_memory"]},
           "example_known_file": RHEADER + w.known[0]["body"] + " " + COLOURS[w.known[0]["answer"]],
           "example_unknown_file": RHEADER + w.unknown[0]["body"] + " " + COLOURS[w.unknown[0]["answer"]]}
    hd.say(f, f"screen: {out['n_known']} known things, {out['n_unknown']} unknown things | per colour {out['known_per_colour']} | law {out['law']}")
    hd.say(f, "untouched model:", hd.brief(out["untouched_model"]), "| on practice files:", hd.brief(out["untouched_on_practice"]))
    return out


def practice_task(lab: Lab, f, t: dict, ck: Path, seed: int) -> dict:
    """Trains a fresh practice add-on B and scores it. By default B sits on the base model alone; t["with"] names
    frozen add-ons (the tune-up) that are switched on during practice and scoring as well.
    t["parts"]: what each step's batch is made of, e.g. [["known", 8]] or [["unknown", 4], ["known", 4]];
    "known_hi" / "known_lo" are the known things whose colour survives unrelated notes best / worst.
    The first 600 files of each kind are fixed for the seed (shuffled once for practice seeds above 0); after that
    new files are built, so a long run never shows a file twice."""
    w, scr = world_for(lab, ck, seed)
    if t.get("needs_fresh"):
        # the seed counts only if the named group passed the fresh-page check of this seed's look (written by
        # look_task). A void seed's runs are not started: they could not count, so nothing is paid for them.
        group, bar = t["needs_fresh"]
        share = json.loads((ck / "real" / f"fresh_seed{seed}.json").read_text())[group]
        if share < bar:
            hd.say(f, f"{t['id']}: NOT RUN. Seed {seed} is void: group '{group}' gave its usual answer on {share:.3f} of the fresh pages (needs {bar})")
            return {"skipped": "seed void", "fresh_pages_share": share, "needs": bar, "parts": t["parts"], "pseed": t.get("pseed", 0)}
    # frozen add-ons switched on during practice and scoring (the tune-up), if the task names any
    extra = load_real(t, ck)
    on = extra + ["B"]
    tag, parts, pseed = t["id"], t["parts"], t.get("pseed", 0)
    steps, lr, stop_after = t.get("steps", 100), t.get("lr", 1e-4), t.get("stop_after_mastery")
    stride, sparse, dense_until = t.get("stride", 2), t.get("sparse", 6), t.get("dense_until", 40)
    # mastery: the share right on the curve files that counts as "found the rule" (0.95 everywhere; a dry run may
    # lower it to see the stop rule fire). pages: how many of a step's pages go through the model at once.
    mastery, pages = t.get("mastery", 0.95), t.get("pages", PAGES_AT_ONCE)
    train_s = look_s = 0.0
    first = {k: list(getattr(w, k)) for k, _ in parts}
    for k in first:
        if pseed:
            random.Random(f"real-{seed}-order-{k}-{pseed}").shuffle(first[k])
    rng = random.Random(f"real-{seed}-fresh-{pseed}")
    used = {k: 0 for k in first}
    n_total = sum(n for _, n in parts)
    hd.reset("B", 1000 + seed + 100003 * pseed)
    opt = make_opt("B", lr, t.get("opt", "adam"))
    losses, part_losses, curve, first95, steps_run = [], [], {}, None, 0
    for step_i in range(1, steps + 1):
        chunk, owner = [], []
        for si, (k, n) in enumerate(parts):
            for _ in range(n):
                case = first[k][used[k]] if used[k] < len(first[k]) else w.file(rng, k)
                used[k] += 1
                chunk.append(example(lab, case))
                owner.append(si)
        ACTIVE[:] = on
        set_trainable("B")
        lab.half = False
        opt.zero_grad(set_to_none=True)
        per_l, t0 = [], time.time()
        for i in range(0, len(chunk), pages):
            inputs, pos, tgt, _, _ = lab.collate(chunk[i:i + pages])
            per = F.cross_entropy(lab.logits_at(inputs, pos), tgt, reduction="none")
            (per.sum() / n_total).backward()
            per_l += per.detach().tolist()
        opt.step()
        train_s += time.time() - t0
        losses.append(sum(per_l) / n_total)
        part_losses.append([sum(x for x, o in zip(per_l, owner) if o == si) / n for si, (_, n) in enumerate(parts)])
        steps_run = step_i
        every = stride if (first95 is None and step_i <= dense_until) else sparse
        if step_i % every == 0 or step_i == steps:
            t0 = time.time()
            curve[step_i] = look(lab, w.test[:100], on)["answer"]
            look_s += time.time() - t0
            if first95 is None and curve[step_i] >= mastery:
                first95 = step_i
        if stop_after is not None and first95 is not None and step_i >= first95 + stop_after:
            break
    assert all(torch.isfinite(p).all() for m in LORAS for p in m.adapters["B"].parameters()), "practice add-on has non-finite weights"
    out = {"parts": parts, "pseed": pseed, "steps": steps, "steps_run": steps_run, "first_step_at_95": first95, "curve": curve,
           "practice_loss": losses, "part_losses": part_losses, "law": LABELS[w.law], "active": on, "loaded": dict(LOADED_REAL),
           "after": full(lab, w, on, spare_things(scr)), "size": hd.size_of("B"),
           "groups_after": group_readouts(lab, w, on, tuple(sorted({k.split("_", 1)[1] for k, _ in parts if "_" in k})), fresh=False),
           "mastery": mastery, "pages_at_once": pages,
           "seconds_per_step": train_s / steps_run, "seconds_per_look": look_s / max(1, len(curve)), "n_looks": len(curve)}
    hd.say(f, f"{tag} stop rule: watched = share right on the first {len(w.test[:100])} test files (new unknown things), add-ons on: {on};"
              f" mastery = {mastery}; stops {stop_after} steps after first reaching it, otherwise at step {steps}."
              f" First reached at step {first95}; stopped after step {steps_run}. Looks taken at steps {list(curve)}")
    hd.say(f, f"{tag}: first step at 95% = {first95}; after {steps_run} steps:", hd.brief(out["after"]),
           "| practice error first steps", [round(x, 2) for x in losses[:6]], "| by part, last 10:",
           [round(sum(r[i] for r in part_losses[-10:]) / len(part_losses[-10:]), 3) for i in range(len(parts))])
    hd.say(f, f"{tag} curve:", curve)
    return out


def probe_task(lab: Lab, f, t: dict, ck: Path, seed: int) -> dict:
    """For a model that has not run here before: the graphics memory and the time one practice step takes with
    1, 2 and 4 of its 8 pages pushed through at once, measured on the longest of 300 case files it builds for
    itself, and the time one look at 100 such files takes. A setting that runs out of graphics memory is recorded as such and the
    probe moves on. Nothing it trains is kept."""
    use_colours(lab)
    rng = random.Random("real-probe")
    # its own pages, built like every case file, about things from the candidate list: no screening needed
    made = [real_case(rng, tuple(rng.randrange(8) for _ in range(4)), rng.choice(NEUTRAL_CANDIDATES), 0) for _ in range(300)]
    steps, rows = t.get("steps", 3), []
    cases = sorted(made, key=lambda c: -len(ids(lab, c)))[:8 * steps]
    tokens = [len(ids(lab, c)) + 1 for c in cases]
    cuda = torch.cuda.is_available()
    for pages in t.get("try_pages", [1, 2, 4]):
        hd.reset("B", 1)
        opt = make_opt("B", 1e-4, "adam")
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        took = []
        try:
            for k in range(steps):
                t0 = time.time()
                chunk = [example(lab, c) for c in cases[8 * k:8 * k + 8]]
                ACTIVE[:] = ["B"]
                set_trainable("B")
                lab.half = False
                opt.zero_grad(set_to_none=True)
                for i in range(0, len(chunk), pages):
                    inputs, pos, tgt, _, _ = lab.collate(chunk[i:i + pages])
                    (F.cross_entropy(lab.logits_at(inputs, pos), tgt, reduction="sum") / len(chunk)).backward()
                opt.step()
                took.append(round(time.time() - t0, 2))
            # the first step of a setting also pays for one-off start-up work, so the later steps are the measure
            row = {"pages_at_once": pages, "ok": True, "seconds_each_step": took, "seconds_per_step": min(took),
                   "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if cuda else None}
        except torch.cuda.OutOfMemoryError:
            row = {"pages_at_once": pages, "ok": False, "error": "out of graphics memory"}
            inputs = pos = tgt = chunk = None
            opt.zero_grad(set_to_none=True)
            if cuda:
                torch.cuda.empty_cache()
        rows.append(row)
        hd.say(f, f"probe, {pages} page(s) at once:", json.dumps(row))
    t0 = time.time()
    look(lab, made[:100], ["B"])
    out = {"model": ht.MODEL, "pool": POOL, "rows": rows, "seconds_per_look": time.time() - t0, "tokens_per_page_longest": max(tokens),
           "gpu_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 2) if cuda else None}
    hd.say(f, f"probe: one look at 100 files {out['seconds_per_look']:.1f}s | longest page {out['tokens_per_page_longest']} tokens | card {out['gpu_total_gb']} GB")
    return out
