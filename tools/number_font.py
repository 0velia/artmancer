"""Draws the digits of the large counts, and makes them a font: Artmancer-Numbers.ttf.

Our own drawing: squared, all equally wide, one thickness, with a slashed zero.
Needs fonttools and shapely.
"""
import math
import sys

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from shapely.geometry import LineString, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

WIDE, HIGH, THICK, GAP = 720, 1000, 144, 76
L, R, B, T = THICK / 2, WIDE - THICK / 2, THICK / 2, HIGH - THICK / 2
ROUND = 84


def line(*points, thick=THICK):
    """A stroke through (x, y) points; a third number rounds that corner."""
    path = []
    for i, (x, y, *r) in enumerate(points):
        if not r:
            path.append((x, y))
            continue
        ends = []
        for near in (points[i - 1], points[i + 1]):
            far = math.dist((x, y), near[:2])
            ends.append((x + (near[0] - x) * r[0] / far, y + (near[1] - y) * r[0] / far))
        (ax, ay), (bx, by) = ends
        for k in range(17):
            a = k / 16 * math.pi / 2
            u, v = 1 - math.sin(a), 1 - math.cos(a)
            path.append((x + (ax - x) * u + (bx - x) * v, y + (ay - y) * u + (by - y) * v))
    return LineString(path).buffer(thick / 2, cap_style='flat', join_style='mitre', mitre_limit=2)


def ring(l, b, r, t, round=ROUND, thick=THICK):
    m = (l + r) / 2
    return line((m, t), (r, t, round), (r, b, round), (l, b, round), (l, t, round), (m, t), thick=thick).union(line((m - 40, t), (m + 40, t), thick=thick))


def six():
    return [line((R, 730), (R, T, ROUND), (L, T, ROUND), (L, B, ROUND), (R, B, ROUND), (R, 560, ROUND), (L, 560))]


DIGITS = {
    'zero': [ring(L, B, R, T), line((L, 790), (R, 210), thick=130)],
    'one': [line((130, 700), (396, T + 40)).intersection(box(0, 0, 468, HIGH)), line((396, 0), (396, HIGH)), line((L, B), (WIDE, B))],
    'two': [line((L, 700), (L, T, ROUND), (R, T, ROUND), (R, 610), (L, 270), (L, 0)), line((0, B), (WIDE, B))],
    'three': [line((L, 740), (L, T, ROUND), (R, T, ROUND), (R, 510, 60), (220, 510)), line((220, 510), (R, 510, 60), (R, B, ROUND), (L, B, ROUND), (L, 260))],
    'four': [line((L, HIGH), (L, 300), (WIDE, 300)), line((530, 640), (530, 0))],
    'five': [line((WIDE, T), (L, T), (L, 570), (R, 570, ROUND), (R, B, ROUND), (L, B, ROUND), (L, 260))],
    'six': six(),
    'seven': [line((0, T), (R, T, 30), (R, 720), (240, 270), (240, 0))],
    'eight': [ring(L, B, R, 520), ring(L, 520, R, T)],
    'nine': None,
    'percent': [ring(56, 610, 330, HIGH - 56, 56, 112), ring(WIDE - 330 + 140, 56, WIDE - 56 + 140, 390, 56, 112), line((100, -50), (760, HIGH + 50), thick=118).intersection(box(0, 0, 999, HIGH))],
}


def glyph(parts, turn=False):
    pen = TTGlyphPen(None)
    shape = unary_union(parts).simplify(0.05)
    for part in getattr(shape, 'geoms', [shape]):
        part = orient(part, -1)
        for edge in (part.exterior, *part.interiors):
            points = [(round(x), round(y)) for x, y in edge.coords[:-1]]
            if turn:
                points = [(WIDE - x, HIGH - y) for x, y in points]
            pen.moveTo((points[0][0] + GAP // 2, points[0][1]))
            for x, y in points[1:]:
                pen.lineTo((x + GAP // 2, y))
            pen.closePath()
    return pen.glyph()


glyphs = {n: glyph(p) if p else glyph(six(), True) for n, p in DIGITS.items()}
empty = TTGlyphPen(None).glyph()
order = ['.notdef', *glyphs]
font = FontBuilder(1000, isTTF=True)
font.setupGlyphOrder(order)
font.setupCharacterMap({ord('0') + i: n for i, n in enumerate(list(DIGITS)[:10])} | {ord('%'): 'percent'})
font.setupGlyf({'.notdef': empty, **glyphs})
wide = {n: WIDE + GAP + (140 if n == 'percent' else 0) for n in order}
font.setupHorizontalMetrics({n: (w, font.font['glyf'][n].xMin if n != '.notdef' else 0) for n, w in wide.items()})
font.setupHorizontalHeader(ascent=1000, descent=-200)
font.setupNameTable({'familyName': 'Artmancer Numbers', 'styleName': 'Regular'})
font.setupOS2(sTypoAscender=1000, sTypoDescender=-200, usWinAscent=1000, usWinDescent=200)
font.setupPost()
font.save(sys.argv[1] if len(sys.argv) > 1 else 'Artmancer-Numbers.ttf')
