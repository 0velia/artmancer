"""Writes crates/app/assets/styles.json and styles.bin: the styles that can be picked, with
their example images, from Prompt Presets in ComfyUI-Pixaroma (MIT).

    git clone https://github.com/pixaroma/ComfyUI-Pixaroma
    python3 tools/styles.py ComfyUI-Pixaroma

Only those that Pixaroma marked as working with Krea 2. Needs Pillow with AVIF.
"""
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

SIDE = 256


def small(file):
    out = io.BytesIO()
    Image.open(file).convert("RGB").resize((SIDE, SIDE), Image.LANCZOS).save(out, "WEBP", quality=78, method=6)
    return out.getvalue()


def main(root):
    source = Path(root) / "assets/prompt_presets"
    data = json.loads((source / "presets.json").read_text(encoding="utf-8"))
    groups = [c for c in data["categories"] if c["group"] != "Edit prompts"]
    picks = next(c["members"] for c in groups if c["id"] == "pixa-favorites")
    groups = {c["id"]: c for c in groups if c["id"] != "pixa-favorites"}
    chosen = [p for p in data["presets"] if p["cat"] in groups and p["tested"]["krea2"]["t2i"] == "works"]
    with ThreadPoolExecutor() as pool:
        pictures = list(pool.map(lambda p: small(source / "pictures" / p["picture"]), chosen))
    names, styles, at = list(groups), [], 0
    for p, picture in zip(chosen, pictures):
        text = p.get("text", {}).get("t2i") or groups[p["cat"]]["templates"]["t2i"]
        text = text.replace("{style}", p["style"])
        assert text.count("{subject}") == 1 and text.count("{") == 1, p["id"]
        styles.append({
            "id": p["id"], "name": p["name"], "group": names.index(p["cat"]), "pick": p["id"] in picks,
            "text": text[0].upper() + text[1:], "picture": [at, len(picture)],
        })
        at += len(picture)
    to = Path(__file__).parent.parent / "crates/app/assets"
    (to / "styles.bin").write_bytes(b"".join(pictures))
    lines = ",\n".join(json.dumps(s, ensure_ascii=False) for s in styles)
    title = json.dumps([groups[n]["name"] for n in names], ensure_ascii=False)
    (to / "styles.json").write_text(f'{{"groups": {title}, "styles": [\n{lines}\n]}}\n', encoding="utf-8")
    print(len(styles), "styles,", at, "bytes of pictures")


main(sys.argv[1])
