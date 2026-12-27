#!/usr/bin/env python3
"""Makes body.bin from MakeHuman's body, its skeleton and its shapes, all CC0:
https://github.com/makehumancommunity/makehuman (makehuman/data). Usage: body.py FOLDER OUT
FOLDER holds base.obj, default.mhskel, default_weights.mhw and targets/macrodetails/*.target."""
import json, os, struct, sys
import numpy as np

folder, out = sys.argv[1:]
read = lambda name: open(os.path.join(folder, name), encoding="utf-8")

points, faces, group = [], [], ""
for line in read("base.obj"):
    p = line.split()
    if not p:
        continue
    if p[0] == "v":
        points.append([float(v) for v in p[1:4]])
    elif p[0] == "g":
        group = p[1]
    elif p[0] == "f" and group in ("body", "helper-l-eye", "helper-r-eye"):
        faces.append(([int(v.split("/")[0]) - 1 for v in p[1:]], group != "body"))
points = np.array(points)
n = len(points)

def target(name):
    d = np.zeros((n, 3))
    for line in read(name + ".target"):
        p = line.split()
        if len(p) == 4 and p[0] != "#":
            d[int(p[0])] = [float(v) for v in p[1:]]
    return d

PEOPLE = ("african", "asian", "caucasian")
def full(sexes, age):
    return np.mean([target(f"{p}-{s}-{age}") for p in PEOPLE for s in sexes], axis=0)
def weight(sexes, age, w):
    return np.mean([target(f"universal-{s}-{age}-averagemuscle-{w}weight") for s in sexes], axis=0)
def muscle(sex, m):
    return target(f"universal-{sex}-young-{m}muscle-averageweight") - target(f"universal-{sex}-young-averagemuscle-averageweight")
# Children are neither: man, woman, child, small child. Each is whole, then slim, then heavy.
# Then what muscles change: a man with few and many, a woman with few and many.
both = ("female", "male")
def three(sexes, age):
    usual = weight(sexes, age, "average")
    return np.array([points + full(sexes, age) + usual, weight(sexes, age, "min") - usual, weight(sexes, age, "max") - usual])
child = three(both, "child")
shapes = [*three(("male",), "young"), *three(("female",), "young"), *child, *(0.55 * child + 0.45 * three(both, "baby"))]
shapes += [muscle(s, m) for s in ("male", "female") for m in ("min", "max")]

# The skeleton. Where a joint is, the middle of a few corners says.
skeleton = json.load(read("default.mhskel"))
joints = skeleton["joints"]
at = lambda bone, end="head": joints[skeleton["bones"][bone][end]]
SIDES = ".L", ".R"
marks = [at(f"spine0{i}") for i in (5, 4, 3, 2, 1)] + [at("neck01"), at("neck02"), at("neck03"), at("head")]
for s in SIDES:
    marks += [at("upperarm01" + s), at("lowerarm01" + s), at("wrist" + s), at("upperleg01" + s), at("lowerleg01" + s), at("foot" + s), at("toe2-1" + s)]
    marks += [at(f"finger{f}-{k}{s}") for f in range(1, 6) for k in (1, 2, 3)]
eyes = [sorted({v for f, e in faces if e for v in f if (points[v][0] > 0) == left}) for left in (True, False)]
marks += eyes

# Bones as the app knows them, in the order of `Bone` there.
names = ["hips", "s5", "s4", "s3", "s2", "chest", "n1", "n2", "n3", "head"]
for s in SIDES:
    names += [b + s for b in ("shoulder", "arm1", "arm2", "fore1", "fore2", "hand", "leg1", "leg2", "shin", "foot")] + [f"f{f}{k}{s}" for f in range(1, 6) for k in (1, 2, 3)]
number = {b: i for i, b in enumerate(names)}
def bone(b):
    base, side = (b[:-2], b[-2:]) if b[-2:] in SIDES else (b, "")
    fixed = {"root": "hips", "pelvis": "hips", "spine05": "s5", "spine04": "s4", "spine03": "s3", "spine02": "s2", "spine01": "chest", "breast": "s2", "clavicle": "chest",
             "neck01": "n1", "neck02": "n2", "neck03": "n3"}
    if base in fixed:
        return number[fixed[base]]
    limbs = {"shoulder01": "shoulder", "upperarm01": "arm1", "upperarm02": "arm2", "lowerarm01": "fore1", "lowerarm02": "fore2", "wrist": "hand",
             "upperleg01": "leg1", "upperleg02": "leg2", "lowerleg01": "shin", "lowerleg02": "shin", "foot": "foot"}
    if base in limbs:
        return number[limbs[base] + side]
    if base.startswith("metacarpal"):
        return number["hand" + side]
    if base.startswith("toe"):
        return number["foot" + side]
    if base.startswith("finger"):
        return number[f"f{base[6]}{base[8]}{side}"]
    return number["head"]
W = np.zeros((n, len(names)))
for b, list_ in json.load(read("default_weights.mhw"))["weights"].items():
    for v, w in list_:
        W[v, bone(b)] += w
W /= W.sum(1, keepdims=True).clip(1e-6)
for e in eyes:
    W[e] = 0
    W[e, number["head"]] = 1

# A mannequin, not a nude: the trunk is smoothed like under a suit. The same way for all shapes.
near = [set() for _ in range(n)]
for f, eye in faces:
    if not eye:
        for i, v in enumerate(f):
            near[v] |= {f[i - 1], f[(i + 1) % len(f)]}
trunk = W[:, [number[b] for b in ("hips", "s5", "s4", "s3", "s2", "chest")]].sum(1) + 0.6 * W[:, [number[b] for b in ("leg1.L", "leg1.R")]].sum(1)
soft = np.clip(trunk, 0, 1) * np.array([bool(x) for x in near])
body = shapes[0]
hip = np.mean([body[joints[skeleton["bones"]["upperleg01" + s]["head"]]].mean(0) for s in SIDES], axis=0)
behind = np.exp(-((body[:, 0] / 0.45) ** 2) - ((body[:, 1] - hip[1] + 0.2) / 0.9) ** 2) * (body[:, 2] < -0.2)
between = np.maximum(behind * 0.8, np.exp(-((body[:, 0] / 0.5) ** 2) - ((body[:, 1] - hip[1] + 0.7) / 0.8) ** 2)) * soft
ring = [np.array(sorted(x)) for x in near]
def smooth(p, times, much):
    p = p.copy()
    who = np.nonzero(much > 0.01)[0]
    for _ in range(times):
        middle = np.array([p[ring[v]].mean(0) for v in who])
        p[who] += (middle - p[who]) * much[who, None]
    return p
chest = np.zeros(n)
for s in SIDES:
    for v, w in json.load(read("default_weights.mhw"))["weights"]["breast" + s]:
        chest[v] = min(1, w * 6)
for _ in range(6):
    chest = np.array([max(c, chest[list(x)].mean()) if x else 0 for c, x in zip(chest, near)])
def flat(p, inside):
    """Every corner inside comes to the middle of its neighbours, like a skin over a ring."""
    who = np.nonzero(inside)[0]
    row = {v: i for i, v in enumerate(who)}
    a, b = np.eye(len(who)), np.zeros((len(who), 3))
    for v, i in row.items():
        for u in ring[v]:
            if u in row:
                a[i, row[u]] -= 1 / len(ring[v])
            else:
                b[i] += p[u] / len(ring[v])
    p = p.copy()
    p[who] = np.linalg.solve(a, b)
    return p
woman = shapes[3]
tips = [max((v for v in range(n) if chest[v] > 0.99 and woman[v, 0] * side > 0), key=lambda v: woman[v, 2]) for side in (1, -1)]
tip = np.min([np.linalg.norm(woman - woman[t], axis=1) for t in tips], axis=0)
def suited(s, i):
    s = smooth(smooth(s, 3, 0.6 * soft), 40, 0.9 * between)
    if 6 <= i < 12:  # Children.
        return smooth(flat(s, chest > 0.3), 10, 0.8 * soft)
    return smooth(flat(s, tip < 0.36), 12, 0.9 * np.exp(-((tip / 0.6) ** 2)) * (chest > 0))
spots = [suited(s, i) for i, s in enumerate(shapes)]
marked = [np.array([s[m].mean(0) for m in marks]) for s in shapes]

used = sorted({v for f, _ in faces for v in f})
new = {v: i for i, v in enumerate(used)}
tri = [[new[f[0]], new[f[i]], new[f[i + 1]]] for f, _ in faces for i in range(1, len(f) - 1)]
# A short suit, half way down the upper arms and the thighs: 0 none, 255 there.
suit = W[:, [i for i, b in enumerate(names) if b in ("hips", "s5", "s4", "s3", "s2", "chest") or b[:-2] in ("shoulder", "arm1", "leg1")]].sum(1)
kind = np.zeros(n)
for e in eyes:
    kind[e] = 1

step = lambda p: np.round(np.asarray(p) * 0.1 * 20000).astype("<i2")
with open(out, "wb") as f:
    f.write(struct.pack("<4I", len(used), len(tri), len(marks), len(shapes)))
    f.write(np.array(tri, dtype="<u2").tobytes())
    best = np.argsort(-W, axis=1)[:, :4]
    amount = np.take_along_axis(W, best, 1)
    amount = np.round(amount / amount.sum(1, keepdims=True).clip(1e-6) * 255)
    f.write(best[used].astype("u1").tobytes() + amount[used].astype("u1").tobytes())
    f.write(np.round(suit[used] * 255).astype("u1").tobytes() + kind[used].astype("u1").tobytes())
    for s, m in zip(spots, marked):
        assert abs(s[used]).max() * 0.1 * 20000 < 32767
        f.write(step(s[used]).tobytes() + step(m).tobytes())
print(len(used), "corners", len(tri), "triangles", len(marks), "marks", len(names), "bones", os.path.getsize(out), "bytes")
for i in (0, 3, 6, 9):
    s = spots[i][used] * 0.1
    print("height", round(float(np.ptp(s[:, 1])), 3), "marks", {k: (marked[i][j] * 0.1).round(3).tolist() for k, j in (("spine05", 0), ("neck", 5), ("head", 8), ("shoulder", 9), ("elbow", 10), ("wrist", 11), ("hip", 12), ("knee", 13), ("ankle", 14), ("toe", 15), ("f1", 16), ("f2", 19), ("f5", 28), ("eye", 53))})
