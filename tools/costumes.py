"""Writes crates/app/assets/costumes.json: the archetypes and costumes of Identity Forge by
EnragedAntelope (MIT). Its files are only read as data, never run.

    git clone https://github.com/EnragedAntelope/comfyui-identity-forge
    python3 -I tools/costumes.py comfyui-identity-forge

Whoever wears one is an adult here. Costumes of characters who are children in their story
are left out when they show much skin, and so are bodies that nobody can wear.
"""
import ast
import json
import re
import sys
from pathlib import Path

root = Path(sys.argv[1]) / "data"


def read(file, *names):
    found = {}
    for node in ast.parse((root / file).read_text(encoding="utf-8")).body:
        target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0] if isinstance(node, ast.Assign) else None
        if isinstance(target, ast.Name) and target.id in names:
            value = node.value.args[0] if isinstance(node.value, ast.Call) else node.value
            found[target.id] = ast.literal_eval(value)
    return [found[n] for n in names]


slots, archetypes, costumes = read("templates.py", "COSTUME_SLOTS", "ARCHETYPES", "_COSTUMES")
players, groups = read("cosplayers.py", "COSPLAYERS", "_CATEGORY_FRANCHISES")
(ages,) = read("cosplay_ages.py", "AGE_GROUPS")
children = set(ages["MINOR"])
SKIN = re.compile(r"bikini|swimsuit|lingerie|cleavage|midriff|thigh|\bbare\b|barefoot|leotard|bodysuit|corset|mini ?skirt|short [\w\- ]*(skirt|dress|shorts)|crop|sheer|low-cut|strapless|bodice|bustier|loincloth|skin-?tight|form-fitting|bra\b", re.I)
GONE = {"Metrosexual"}
# Neither schoolgirls nor the bodies of children, whoever it is.
NEVER = re.compile(r"school.*(skirt|kilt|tights)|(skirt|kilt).*school|toddler|child-si|schoolgirl", re.I | re.S)


def many(value):
    return [value] if isinstance(value, str) else list(value or [])


KEEP = set("""ER DJ Roman Egyptian Greek Victorian French Viking Renaissance Hollywood Y2K McBling Bollywood K-Pop Parisian Italian
Scandi Rio Gibson Dia Muertos Mardi Gras Oktoberfest Regency Kabuki Buddhist Andean Tuareg Maasai Sami Ukrainian Mongolian Korean
Wild West Vietnamese Ao Dai Visual Kei Filipiniana Aso-Ebi Chinese Irish RCMP Hanfu Yukata Muay Thai American Rococo Ottoman Heian Aztec Swiss
Peking Byzantine Puritan West Highland E-Girl E-Boy B-Boy B-Girl Morris""".split())
AN = re.compile(r"[aeiou]|ER |RCMP|E-", re.I)


def said(name):
    """As it stands in a sentence: `a swashbuckling pirate`."""
    words = " ".join(w if w in KEEP else w.lower() for w in name.split())
    return ("an " if AN.match(words) and not words.lower().startswith("uk") else "a ") + words


who = {"Male": "m", "Female": "f"}
out = {"slots": slots, "groups": [*groups], "archetypes": [], "cosplay": []}
for name, a in archetypes.items():
    if name in GONE:
        continue
    wears, whose = many(costumes.get(name) or a.get("outfit_description")), []
    if not wears:
        for sex, v in (a.get("variants") or {}).items():
            for w in many(v.get("outfit_description")):
                wears.append(w)
                whose.append(who.get(sex, ""))
            a = {**v, **a}
    if not wears:
        # The name says it, and models know these.
        extra = [w for w in many(a.get("accessories")) if not w.startswith("no ")][:1]
        wears = [", ".join([f"the typical outfit of {said(name)}", *extra])]
    out["archetypes"].append({
        "name": name, "said": said(name), "who": who.get(a.get("gender"), ""), **({"whose": whose} if whose else {}), "wears": wears,
        **({"holds": a["held_item"]} if isinstance(a.get("held_item"), str) and a["held_item"] != "nothing" else {}),
        **{new: many(a[old]) for new, old in (("place", "location"), ("light", "lighting"), ("mood", "mood")) if a.get(old)},
    })
# Those that it leaves open, in our words.
OURS = {
    "Corporate Executive": "a tailored {dark_color} suit over a crisp white shirt, polished leather shoes and a steel wristwatch",
    "Teacher": "a {color} cardigan over a checked shirt, corduroy trousers, round reading glasses and chalk dust on the sleeves",
    "Athlete": "a fitted {color} running vest with a race number, running shorts, a sweatband and running shoes",
    "Musician": "a worn leather jacket over a {color} band shirt, dark jeans and boots, with a guitar on a strap",
    "Artist": "a linen smock covered in paint, rolled-up sleeves, loose trousers and a brush behind the ear",
    "Software Developer": "a {color} hoodie, jeans, sneakers and large headphones around the neck",
    "Skateboarder": "an oversized {color} T-shirt, baggy trousers, a beanie and scuffed skate shoes",
}
for a in out["archetypes"]:
    if "typical outfit" in a["wears"][0]:
        a["wears"] = [OURS[a["name"]]]
of = {f: i for i, fs in enumerate(groups.values()) for f in fs}
rest = list(groups).index("Movies & TV")
for name, c in players.items():
    if c.get("body_plan"):
        continue
    looks = [("", c["costume"])] + [("", v if isinstance(v, str) else v["costume"]) for v in c.get("costumes", []) if isinstance(v, str) or "costume" in v]
    looks = [l for l in looks if not NEVER.search(l[1])]
    if name in children:
        looks = [l for l in looks if not SKIN.search(l[1])]
    if not looks:
        continue
    s = c.get("signature") or {}
    hair = " ".join(str(s[k]) for k in ("hair_color",) if isinstance(s.get(k), str))
    style = ", ".join(str(s[k]) for k in ("hair_length", "hair_style") if isinstance(s.get(k), str))
    out["cosplay"].append({
        "name": name, "from": c["franchise"], "group": of.get(c["franchise"], rest), "who": who.get(c["gender"], ""), "wears": [l[1] for l in looks],
        **({"mask": c["mask"]} if c.get("mask") else {}),
        **({"hair": f"{hair} hair" + (f" ({style})" if style else "")} if hair and not c.get("covers_hair") and not c.get("covers_face") else {}),
        **({"holds": c["prop"]} if c.get("prop") else {}),
    })
file = Path(__file__).parent.parent / "crates/app/assets/costumes.json"
rows = lambda items: "[\n" + ",\n".join(json.dumps(i, ensure_ascii=False) for i in items) + "\n]"
file.write_text('{"slots": %s,\n"groups": %s,\n"archetypes": %s,\n"cosplay": %s}\n' % (json.dumps(out["slots"]), json.dumps(out["groups"]), rows(out["archetypes"]), rows(out["cosplay"])), encoding="utf-8")
print(len(out["archetypes"]), "archetypes,", len(out["cosplay"]), "costumes,", len(children), "children in the story,", file.stat().st_size, "bytes")
print("left out:", [n for n in children if n in players and n not in {c["name"] for c in out["cosplay"]}])
