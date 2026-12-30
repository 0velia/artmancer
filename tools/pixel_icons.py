"""Writes crates/app/src/icons.rs from the SVG files of Pixelarticons (MIT).

    npm pack pixelarticons && tar xf pixelarticons-*.tgz
    python3 tools/pixel_icons.py package/svg

Every icon is drawn on a grid of 24 x 24, so a bit for each spot says it all.
"""
import re
import sys
from pathlib import Path

ICONS = {
    "GALLERY": "images-sharp", "SETTINGS": "sliders-horizontal", "LOAD": "image-2-plus-sharp", "WRITE": "zap",
    "PREVIEW": "zoom-in", "SAVE": "download-sharp", "LEFT": "arrow-bar-left", "RIGHT": "arrow-bar-right",
    "DOWN": "arrow-bar-down", "UP": "arrow-bar-up", "MENU": "chevron-down", "MENU_OPEN": "chevron-up", "STAR": "star",
    "SHUFFLE": "shuffle-sharp", "COPY": "copy-sharp", "PASTE": "clipboard-sharp", "CHECK": "check", "INFO": "info-box-sharp", "TRASH": "trash-sharp", "UNDO": "undo-sharp", "FOLDER": "folder-sharp",
    "CLOSE": "close", "MINIMISE": "minus", "MAXIMISE": "square-sharp", "FULL": "scale", "RELOAD": "reload-sharp", "IMAGE": "image-sharp", "WORDS": "text-start-t",
    "BRUSH": "brush-sharp", "ERASER": "eraser", "LASSO": "lasso", "INVERT": "invert-sharp", "REDO": "redo-sharp",
    "LOCK": "lock-sharp", "UNLOCK": "unlock-sharp", "PLAY": "play", "PAUSE": "pause", "VOLUME": "volume-2", "MUTE": "volume-x",
    "EYE": "eye", "EYE_OFF": "eye-off", "SCISSORS": "scissors-sharp", "FLIP": "flip-horizontal-2", "PLUS": "plus", "FILE": "file-sharp", "HUMAN": "human",
}


def outlines(d):
    """The closed outlines of a path that has only straight lines."""
    parts = re.findall(r"[a-zA-Z]|-?\d*\.?\d+", d)
    out, x, y, i, op = [], 0.0, 0.0, 0, None
    while i < len(parts):
        if parts[i].isalpha():
            op, i = parts[i], i + 1
            if op in "zZ":
                x, y = out[-1][0]
                continue
        near = op.islower()
        if op in "hH":
            x, i = float(parts[i]) + x * near, i + 1
        elif op in "vV":
            y, i = float(parts[i]) + y * near, i + 1
        elif op in "mMlL":
            x, y, i = float(parts[i]) + x * near, float(parts[i + 1]) + y * near, i + 2
        else:
            raise ValueError(f"a curve in {d}")
        if op in "mM":
            out.append([])
            op = "l" if near else "L"
        out[-1].append((x, y))
    return out


def turns(x, y, outline):
    """How often an outline goes around a point."""
    n = 0
    for (ax, ay), (bx, by) in zip(outline, outline[1:] + outline[:1]):
        if (ay <= y) != (by <= y) and ax + (y - ay) / (by - ay) * (bx - ax) > x:
            n += 1 if by > ay else -1
    return n


def rows(svg):
    paths = [outlines(d) for d in re.findall(r'\sd="([^"]+)"', svg)]
    inside = lambda x, y: any(sum(turns(x, y, o) for o in p) for p in paths)
    return [sum(1 << x for x in range(24) if inside(x + 0.5, y + 0.5)) for y in range(24)]


def dice():
    """A square with five spots."""
    edge, spots = (2, 3, 20, 21), [(7, 7), (7, 15), (11, 11), (15, 7), (15, 15)]
    on = lambda x, y: (x in edge or y in edge) and 2 <= min(x, y) and max(x, y) <= 21 or any(x - a in (0, 1) and y - b in (0, 1) for a, b in spots)
    return [sum(1 << x for x in range(24) if on(x, y)) for y in range(24)]


def pencil():
    """A pencil, leaning from the bottom left to the top right, on 2 x 2 spots."""
    def on(x, y):
        u, p = x - y, x + y - 11
        if -8 <= u <= -5:  # the tip
            return abs(p) <= (0 if u == -8 else 1)
        if -4 <= u <= 3:  # the body
            return abs(p) <= 1
        return 5 <= u <= 8 and abs(p) <= 1  # the eraser, after a gap
    rows = []
    for y in range(12):
        bits = sum(3 << (2 * x) for x in range(12) if on(x, y))
        rows += [bits, bits]
    return rows


def main(folder):
    text = ["//! Icons from Pixelarticons by Gerrit Halfmann (MIT, see assets), a bit for each spot of", "//! their 24 x 24 grid. Written by `tools/pixel_icons.py`.", "", "pub type Icon = [u32; 24];", ""]
    for name, file in ICONS.items():
        bits = rows((Path(folder) / f"{file}.svg").read_text())
        assert any(bits), file
        text.append(f"pub const {name}: Icon = [{', '.join(f'{b:#x}' for b in bits)}];")
    text += ["// Ours, on the same grid: the set has none.", f"pub const DICE: Icon = [{', '.join(f'{b:#x}' for b in dice())}];", f"pub const PENCIL: Icon = [{', '.join(f'{b:#x}' for b in pencil())}];"]
    (Path(__file__).parent.parent / "crates/app/src/icons.rs").write_text("\n".join(text) + "\n")


main(sys.argv[1])
