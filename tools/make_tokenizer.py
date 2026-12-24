"""Makes the tokenizer file built into the app, and tokens of some prompts for the tests.

    python tools/make_tokenizer.py <ComfyUI>/comfy/text_encoders

ComfyUI uses qwen25_tokenizer for Qwen3-VL too. The word lists are Qwen's (Apache-2.0).
"""
import json
import pathlib
import sys

from transformers import AutoTokenizer

here = pathlib.Path(__file__).parent.parent / "crates/krea2"
(here / "assets").mkdir(exist_ok=True)
prompts = [
    "A tiny harvest mouse clinging to a thin branch among green leaves, soft natural light, macro photograph",
    "Seorang gadis duduk di tepi sungai saat matahari terbenam, gaya lukisan cat air",
    "a sign that says \"OPEN 24/7\" -- neon, 35mm film,  two  spaces\nand a new line",
    "夜の東京、雨に濡れた街 🌧️ café naïve",
    "(masterpiece:1.2), don't, it's",
]
for folder, name, tests in [("qwen25_tokenizer", "qwen-tokenizer", "tokens"), ("qwen35_tokenizer", "qwen35-tokenizer", "tokens-qwen35")]:
    t = AutoTokenizer.from_pretrained(f"{sys.argv[1]}/{folder}", use_fast=True)
    whole = json.loads(t.backend_tokenizer.to_str())
    (here / f"assets/{name}.json").write_text(json.dumps(whole, ensure_ascii=False, separators=(",", ":")), encoding="utf-8", newline="\n")
    tokens = [{"prompt": p, "ids": t(p, add_special_tokens=False)["input_ids"]} for p in prompts]
    (here / f"tests/data/{tests}.json").write_text(json.dumps(tokens, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(type(t).__name__, whole["normalizer"], len(whole["model"]["vocab"]), t("<|im_start|><think>\n\n</think>\n\n")["input_ids"])
