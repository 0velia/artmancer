"""Writes crates/character/src/tables.json, the words and rules of Character Architect by
InspectaGadget (MIT), and crates/character/tests/cases.json, what it makes of them.

    git clone https://github.com/InspectaGadget/ComfyUI-CharacterArchitect
    python3 tools/character.py ComfyUI-CharacterArchitect [number of cases]

Characters are always adults here: the age "teenager" and the school uniform are left out,
and so are the content rating, the creatures and the values of older versions.
"""
import importlib.util
import json
import random
import sys
from pathlib import Path

root = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("character_architect", root / "node.py")
n = importlib.util.module_from_spec(spec)
spec.loader.exec_module(n)

# The original goes through a set here, so Python's shuffling decides whether the body
# details know their gender. They should.
detail = lambda names: set().union(*(n.BODY_ARCHETYPE_CONFIG[a].get("body_details", ()) for a in names))
men, women = detail(n.MALE_BODY_ARCHETYPE_VALUES), detail(n.FEMALE_BODY_ARCHETYPE_VALUES)
for key in n.BODY_DETAIL_KEYS:
    n.MALE_BODY_VALUES_BY_FIELD[key] = men - women
    n.FEMALE_BODY_VALUES_BY_FIELD[key] = women - men

GONE = {"content_rating", "cleavage_depth", "cleavage_type"}
for item in n.SCHEMA["categories"]:
    left_out = {"origin_age": "teenager", "cosplay_type": "school-uniform"}.get(item["key"])
    before = len(item["values"])
    item["values"][:] = [v for v in item["values"] if not (left_out and left_out in v)]
    assert before - len(item["values"]) == (1 if left_out else 0)
fields = [c for c in n.SCHEMA["categories"] if c["key"] not in GONE]
by_key = {c["key"]: c["values"] for c in fields}

tag = n._gender_tag_for_value
tables = {
    "fields": [{"key": c["key"], "values": c["values"],
                "tags": "".join(tag(c["key"], v)[0] for v in c["values"]) if c["key"] in n.GENDER_TAGGED_FIELDS else ""}
               for c in fields],
    # Lists and sets by name. The order counts in lists only.
    "lists": {name.lower(): (sorted(v) if isinstance(v, (set, frozenset)) else list(v)) for name, v in {
        "EYE_FOCUS": n.EYE_FOCUS_VALUES, "MOUTH": n.MOUTH_EXPRESSION_VALUES,
        "BODY_FEMININE": n.FEMALE_BODY_ARCHETYPE_VALUES, "BODY_MASCULINE": n.MALE_BODY_ARCHETYPE_VALUES,
        "CLOTHES_MASCULINE": n.MALE_CLOTHING_ARCHETYPE_CONFIG,
        "HEIGHTS": n.BODY_HEIGHT_CLASSIC_RANDOM_POOL, "PHYSIQUES": n.BODY_PHYSIQUE_RANDOM_FAMILIES,
        "EFFECTS": n.OPTICAL_EFFECT_RANDOM_POOL, "NECKLINES_MASCULINE": n.MASCULINE_RANDOM_NECKLINES,
        "OUTERWEAR_STYLES": n.OUTERWEAR_WEARING_STYLE_RANDOM_POOL, "SKIN_NEUTRAL": n.NEUTRAL_SKIN_FINISH_POOL,
        "GUIDED_SILENT": n.ETHNICITY_GUIDED_SUPPRESS_RANDOM, "BODY_CONTROLS": n.BODY_ARCHETYPE_CONTROL_FIELDS,
        "BODY_PROFILE_FIELDS": n.BODY_GENDER_PROFILE_FIELDS, "CLOTHES_PROFILE_FIELDS": n.CLOTHING_GENDER_PROFILE_FIELDS,
        "ONE_PIECE": n.FULL_BODY_ONE_PIECE_BOTTOM_TYPES, "TROUSERS": n.TROUSER_BOTTOM_TYPES,
        "OUTFIT_WITH_LEGS": n.FULL_LEG_COMPLETE_OUTFIT_TYPES, "FIXED_COLOR": n.FIXED_COLOR_GARMENTS,
        "HANDS_COVERED": n.FULL_HAND_COVERING_MARKERS, "HANDS_FREE": n.FULL_HAND_COVERING_EXCLUSIONS,
        "FRAMING": n.DEFAULT_RANDOM_FRAMING_POOL, "FRAMING_RIDE": n.VEHICLE_MOUNT_RANDOM_FRAMING_POOL,
        "RIDES": n.VEHICLE_OR_MOUNT_SCENARIOS, "CAR": [n.CAR_DRIVING_SCENARIO],
        "POSES_FULL": n.FULL_SCENE_POSES, "POSES_UPPER": n.UPPER_BODY_POSES, "POSES_MID": n.MID_BODY_POSES,
        "POSES_SIDE": n.SIDE_ORIENTED_POSES, "POSES_FRONT": n.FRONT_READABLE_POSES, "POSES_MOVING": n.KINETIC_SCENE_POSES,
        "DIRECTIONS": n.DEFAULT_RANDOM_CAMERA_DIRECTIONS, "DIRECTIONS_FRONT": n.FRONT_READABLE_CAMERA_DIRECTIONS,
        "DIRECTIONS_MOVING": n.KINETIC_CAMERA_DIRECTIONS, "DIRECTIONS_SIDE": n.SIDE_ORIENTED_CAMERA_DIRECTIONS,
        "DIRECTIONS_CAR": n.CAR_SCENARIO_CAMERA_DIRECTIONS, "ANGLES": n.DEFAULT_RANDOM_CAMERA_ANGLES,
        "ANGLES_RIDE": n.VEHICLE_MOUNT_RANDOM_CAMERA_ANGLES, "ANGLES_CLOSE": n.CLOSE_RANDOM_CAMERA_ANGLES,
        "ANGLES_HIGH": n.HIGH_CAMERA_ANGLES, "ANGLES_LOW": n.LOW_CAMERA_ANGLES,
        "NATURAL_CAPTURES": n.NATURAL_CAPTURE_STYLES, "NATURAL_LIGHT": n.NATURAL_CAPTURE_LIGHTING,
        "SIMPLE_LIGHT": n.SIMPLE_PHOTO_LIGHTING, "OUTSIDE_LIGHT": n.EXTERIOR_NATURAL_LIGHTING, "WINDOW_LIGHT": n.WINDOW_DEPENDENT_LIGHTING,
        "SHOES_SEEN": n.FOOTWEAR_HIGH_VISIBILITY_POSES, "SHOES_HALF_SEEN": n.FOOTWEAR_MEDIUM_VISIBILITY_POSES,
    }.items()},
    # Lists for each value of something.
    "by": {
        "physique": n.BODY_PHYSIQUE_RANDOM_VALUES, "mouth": n.MOUTH_EXPRESSION_POOLS, "bottom_length": n.BOTTOM_LENGTH_POOLS,
        "capture_framing": n.CAPTURE_FRAMING_POOLS, "capture_composition": n.CAPTURE_COMPOSITION_POOLS, "capture_lens": n.CAPTURE_LENS_POOLS,
        "sleeves": {v: n.compatible_sleeve_lengths(v) for v in [""] + by_key["top_type"]},
        "media_style": {k: v["style"] for k, v in n.MEDIA_TYPE_PRESETS.items() if v.get("style")},
    },
    "word": {
        "anatomy": n.ANATOMY_PROFILE_BY_GENDER, "wardrobe": n.WARDROBE_PROFILE_BY_GENDER, "body_axis": n.BODY_DETAIL_AXES,
        "subject": n.SPECIES_MODE_SUBJECT_MAP["Human"], "ethnicity": n.ETHNICITY_PROMPTS, "garment": n.CULTURAL_GARMENT_EXPANSIONS,
        "media": {k: v["intro"] for k, v in n.MEDIA_TYPE_PRESETS.items()},
        "place": {v: n.environment_family(setting=v) for v in by_key["setting"]} | {v: n.environment_family(scenario=v) for v in by_key["scene_scenario"]},
        "realism": {"natural": n.NATURAL_REALISM_SUFFIX, "directed": n.DIRECTED_REALISM_SUFFIX},
    },
    "shoes": n.FOOTWEAR_FRAMING_PRESENCE_PERCENT,
    "shoes_usual": n.DEFAULT_FOOTWEAR_RANDOM_PRESENCE_PERCENT,
    "body": n.BODY_ARCHETYPE_CONFIG,
    "clothes": n.CLOTHING_ARCHETYPE_CONFIG,
    "composition": n.COMPOSITION_ARCHETYPE_CONFIG,
    "ethnicity": n.ETHNICITY_RANDOM_POOLS,
}
assert not n.FOOTWEAR_LOW_VISIBILITY_POSES
assert all(tables["by"]["physique"])
to = Path(__file__).parent.parent / "crates/character"
text = json.dumps(tables, ensure_ascii=False, separators=(",", ":"))
assert "teenager" not in text and "school" not in text.replace("old-school", "")
(to / "src/tables.json").write_text(text + "\n", encoding="utf-8")
print(len(fields), "fields,", sum(map(len, by_key.values())), "values,", len(text), "bytes")

# What it writes for all kinds of choices.
dice, node, cases = random.Random(7), n.CharacterArchitectNode(), []
extra = {"eye_focus": n.EYE_FOCUS_VALUES, "mouth_expression": n.MOUTH_EXPRESSION_VALUES}
for i in range(int(sys.argv[2]) if len(sys.argv) > 2 else 120):
    seed, share = dice.getrandbits(63), dice.random()
    given = {}
    for key, values in (by_key | extra).items():
        if dice.random() < share:
            given[key] = "Random" if dice.random() < (1.0 if i % 3 == 0 else 0.6) else dice.choice(values)
    text = "She laughs, hard" if i % 4 == 1 else ""
    guided, real = i % 2 == 1, i % 5 == 0
    prompt = node.build_prompt(seed=seed, free_prompt=text, ethnicity_guidance=guided, enhance_realism=real, **given)[0]
    cases.append({"seed": seed, "given": given, "text": text, "guided": guided, "real": real, "prompt": prompt})
name = to / "tests/cases.json" if len(sys.argv) < 4 else Path(sys.argv[3])
name.write_text("[\n" + ",\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n]\n", encoding="utf-8")
print(len(cases), "cases")
