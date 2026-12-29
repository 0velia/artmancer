"""Writes docs/rust-packages-licences.txt: whose Rust packages are in the program, and their licences.

Run it after Cargo.lock changes: python3 -I tools/licences.py
"""
import collections
import json
import pathlib
import re
import subprocess

HERE = pathlib.Path(__file__).resolve().parent.parent
NAMES = ("LICEN", "COPYING", "NOTICE", "UNLICENSE")
MIT = """Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""


def cargo(*args):
    return subprocess.run(["cargo", *args], cwd=HERE, check=True, capture_output=True, text=True).stdout


def main():
    target = "x86_64-pc-windows-msvc"
    tree = cargo("tree", "--offline", "--locked", "-p", "app", "--features", "cuda", "--target", target, "-e", "normal", "--prefix", "none", "-f", "{p}")
    used = {tuple(line.split()[:2]) for line in tree.splitlines() if line.strip()}
    packages = json.loads(cargo("metadata", "--offline", "--locked", "--format-version", "1", "--features", "app/cuda", "--filter-platform", target))["packages"]
    packages = [p for p in packages if p["source"] and (p["name"], "v" + p["version"]) in used]
    packages.sort(key=lambda p: (p["name"], p["version"]))

    texts = collections.OrderedDict()
    apache = None
    bare = []
    for p in packages:
        folder = pathlib.Path(p["manifest_path"]).parent
        files = sorted(f for f in folder.iterdir() if f.is_file() and f.name.upper().startswith(NAMES))
        # epaint_default_fonts keeps them beside its fonts.
        files += sorted((folder / "fonts").glob("*.txt"))
        for f in files:
            text = f.read_text("utf-8", errors="replace").replace("\r\n", "\n").strip()
            key = re.sub(r"\s+", " ", text)
            if "TERMS AND CONDITIONS FOR USE, REPRODUCTION" in key and "APPENDIX" in key and apache is None:
                apache = key
            texts.setdefault(key, (text, []))[1].append(p)
        if not files:
            bare.append(p)
    if apache is None:
        raise SystemExit("no package has the whole Apache licence")

    lines = ["The Rust packages in this program, and their licences", "", f"{len(packages)} packages. Where a package may be used under one licence or another, both are here.", ""]
    for p in packages:
        lines.append(f"{p['name']} {p['version']}: {p['license']}  {p['repository'] or ''}".rstrip())
    known = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSL-1.0", "OFL-1.1", "Ubuntu-font-1.0"}
    rule = "=" * 80
    for text, who in texts.values():
        lines += ["", rule, "For: " + ", ".join(sorted({p["name"] for p in who})), rule, "", text]
    lines += ["", rule, "These packages name their licence, but bring no text of it along:", rule, ""]
    for p in bare:
        names = set(re.findall(r"[A-Za-z][\w.-]*", p["license"])) - {"OR", "AND"}
        if names - known:
            raise SystemExit(f"{p['name']}: look up {p['license']}")
        by = ", ".join(re.sub(r"\s*<.*?>", "", a) for a in p["authors"]) or f"the {p['name']} contributors"
        lines.append(f"{p['name']} {p['version']}: {p['license']}. Copyright (c) {by}")
    lines += ["", "The Apache licence is above. The MIT licence:", "", MIT]
    out = HERE / "docs" / "rust-packages-licences.txt"
    out.write_text("\n".join(lines), "utf-8")
    print(len(packages), "packages,", len(texts), "texts,", out.stat().st_size // 1024, "kB; without a text:", [(p["name"], p["license"]) for p in bare])


main()
