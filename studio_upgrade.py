# -*- coding: utf-8 -*-
"""
studio_upgrade.py  -  add-on for Money Plot Twist. Put it next to anime_studio.py and install it LAST:

    import studio_upgrade
    studio_upgrade.install(globals())

 1. NEWS FIRST   : no more old fables. Reads the source article; every scene is about the real news.
 2. CAST         : new hero / friend / mascot every episode (face, hair, clothes, colours, voices).
 3. ACTING       : humans AND animals share one puppet rig: walk, jump, point, cheer, think, wave, blink, talk.
 4. BOARD        : candlestick chart or key-fact card in its own zone ABOVE the characters (no overlap).
 5. SETS         : detailed animated backgrounds picked from each scene (village, market, bank, tea room, harbour, alley, festival).

Preview without any API key:   python studio_upgrade.py   (writes upgrade_preview.png)
"""
from __future__ import annotations

import html
import math
import random
import re
import sys

import cv2
import numpy as np
import requests

INK = (34, 30, 32)
W, H = 720, 1280

# screen zones (share of height): headline/caption < 0.31 | board 0.325-0.50 | characters 0.525-0.85
BOARD_TOP, BOARD_BOT, CAST_TOP, FEET = 0.320, 0.490, 0.505, 0.878

SPECIES = ["rabbit", "fox", "panda", "cat", "tiger", "bear", "monkey"]
FUR = {"rabbit": (240, 240, 244), "fox": (40, 118, 232), "panda": (244, 244, 244), "cat": (175, 205, 235),
       "tiger": (35, 140, 242), "bear": (62, 92, 135), "monkey": (70, 110, 160)}
SKINS = [(186, 214, 247), (160, 194, 238), (120, 164, 218), (90, 134, 192), (200, 224, 250)]
HAIRS = [(30, 28, 34), (38, 52, 92), (40, 70, 150), (205, 205, 212), (48, 40, 110)]
CLOTH = [(130, 70, 45), (60, 120, 60), (55, 60, 190), (140, 120, 40), (120, 60, 130), (50, 140, 220),
         (90, 90, 90), (170, 110, 190), (40, 90, 150), (190, 150, 60)]
MALE_HAIR = ["spiky", "bowl", "topknot", "short", "side"]
FEMALE_HAIR = ["long", "buns", "braid", "bob", "ponytail"]
OUTFITS = ["kimono", "hanfu", "happi", "vest", "tunic"]
MALE_VOICES = ["Achird", "Puck", "Iapetus", "Charon", "Zubenelgenubi"]
FEMALE_VOICES = ["Leda", "Kore", "Aoede"]

CAST: dict = {}


def make_character(rng, female, used_outfit=(), used_hair=()):
    hair = rng.choice([h for h in (FEMALE_HAIR if female else MALE_HAIR) if h not in used_hair])
    c1, c2 = rng.sample(CLOTH, 2)
    return {"kind": "human", "female": female, "hair": hair, "hair_col": rng.choice(HAIRS), "skin": rng.choice(SKINS),
            "outfit": rng.choice([o for o in OUTFITS if o not in used_outfit]), "c1": c1, "c2": c2,
            "face": rng.choice([(1.0, 1.0), (1.09, 0.95), (0.93, 1.05)]), "eye": rng.choice([0.85, 1.0, 1.18]),
            "acc": rng.choice(["none", "glasses", "hat", "scarf", "none"])}


def make_animal(rng, species=None):
    species = species or rng.choice(SPECIES)
    c1, c2 = rng.sample(CLOTH, 2)
    return {"kind": species, "female": False, "skin": FUR[species], "outfit": rng.choice(OUTFITS), "c1": c1, "c2": c2,
            "face": (1.12, 0.96), "eye": 1.0, "acc": rng.choice(["none", "scarf", "none"]), "hair": "", "hair_col": INK}


def new_cast(episode):
    rng = random.Random(episode * 7919 + 17)
    prev = random.Random((episode - 1) * 7919 + 17)
    last_outfit, last_hair = prev.choice(OUTFITS), prev.choice(MALE_HAIR)
    hero = make_character(rng, False, (last_outfit,), (last_hair,))
    friend = make_character(rng, True, (hero["outfit"],))
    CAST.clear()
    CAST.update(hero=hero, mei=friend, mascot=make_animal(rng, SPECIES[episode % len(SPECIES)]),
                style="chinese" if episode % 2 else "japanese", episode=episode,
                voices=(MALE_VOICES[episode % len(MALE_VOICES)], FEMALE_VOICES[episode % len(FEMALE_VOICES)]))
    return CAST


def other_character(name):
    if name in CAST:
        return CAST[name]
    rng = random.Random(CAST.get("episode", 0) * 101 + sum(map(ord, name)))
    ch = make_character(rng, name in ("friend", "grandma", "lady"))
    if name == "scammer":
        ch.update(outfit="tunic", c1=(48, 40, 44), c2=(40, 40, 120), hair="short", acc="hat")
    if name in ("grandma", "sage"):
        ch["hair_col"] = (215, 215, 220)
    CAST[name] = ch
    return ch


# ------------------------------------------------------------------ puppet rig (HD: smooth shapes, cel shading, rim light)
SS = 2  # supersampling


def _tone(col, k):
    if k < 1:  # shadows lean cool
        return (int(min(255, col[0] * (k + .07))), int(col[1] * k), int(col[2] * k))
    return tuple(int(c + (255 - c) * (k - 1)) for c in col)


def _spline(pts, n=7):
    """Closed Catmull-Rom curve through the control points."""
    P = np.array(pts, np.float32)
    t = np.linspace(0, 1, n, endpoint=False, dtype=np.float32)[:, None]
    out = []
    for i in range(len(P)):
        a, b, c, d = P[i - 1], P[i], P[(i + 1) % len(P)], P[(i + 2) % len(P)]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.vstack(out)


class _Pen:
    def __init__(self, s, w, h):
        self.s = s
        self.c = np.zeros((h, w, 3), np.uint8)
        self.a = np.zeros((h, w), np.uint8)
        self.ox, self.oy = w / 2, h - 8 * s
        self.tilt = None  # (cos, sin, cx, cy) for the head

    def pts(self, P):
        P = np.array(P, np.float32)
        if self.tilt:
            c, sn, cx, cy = self.tilt
            d = P - (cx, cy)
            P = np.stack([d[:, 0] * c - d[:, 1] * sn + cx, d[:, 0] * sn + d[:, 1] * c + cy], 1)
        return np.round(P * self.s + (self.ox, self.oy)).astype(np.int32)

    def part(self, P, col, shade=True, ol=1.0, smooth=True, pattern=None):
        """One filled shape with shadow side, light rim, optional fabric pattern and coloured line art."""
        p = self.pts(_spline(P) if smooth else P)
        x, y, w, h = cv2.boundingRect(p)
        pad = 6
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(self.c.shape[1], x + w + pad), min(self.c.shape[0], y + h + pad)
        if x1 <= x0 or y1 <= y0:
            return
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [p - (x0, y0)], 255, cv2.LINE_AA)
        fill = np.empty((y1 - y0, x1 - x0, 3), np.float32)
        fill[:] = col
        if shade:
            g = np.linspace(1.08, 0.90, y1 - y0, dtype=np.float32)[:, None, None]
            fill *= g
            d = max(3, int(min(w, h) * 0.16))
            lit = np.zeros_like(m)
            lit[:-d, :-d] = m[d:, d:]
            sh = cv2.GaussianBlur(cv2.subtract(m, lit), (0, 0), 1.2).astype(np.float32)[..., None] / 255.0
            fill = fill * (1 - sh) + np.array(_tone(col, .72), np.float32) * sh
            e = max(2, d // 3)
            back = np.zeros_like(m)
            back[e:, e:] = m[:-e, :-e]
            rim = cv2.subtract(m, back).astype(np.float32)[..., None] / 255.0
            fill = fill * (1 - rim * .8) + np.array(_tone(col, 1.35), np.float32) * rim * .8
        if pattern:
            kind, pc = pattern
            layer = np.clip(fill, 0, 255).astype(np.uint8)
            step = max(10, int(34 * self.s))
            for j, yy in enumerate(range(step // 2, y1 - y0, step)):
                for xx in range((j % 2) * step // 2, x1 - x0, step):
                    r = max(2, int(5 * self.s))
                    if kind == "flower":
                        for k in range(5):
                            an = k * 2 * math.pi / 5
                            cv2.circle(layer, (int(xx + r * math.cos(an)), int(yy + r * math.sin(an))), max(1, int(r * .6)), pc, -1, cv2.LINE_AA)
                        cv2.circle(layer, (xx, yy), max(1, r // 3), (90, 200, 250), -1, cv2.LINE_AA)
                    elif kind == "wave":
                        for rr in (r * 2, r):
                            cv2.ellipse(layer, (xx, yy), (rr, rr), 0, 180, 360, pc, max(1, int(1.4 * self.s)), cv2.LINE_AA)
                    else:
                        cv2.line(layer, (xx - r, yy - r), (xx + r, yy + r), pc, max(1, int(1.6 * self.s)), cv2.LINE_AA)
                        cv2.line(layer, (xx - r, yy + r), (xx + r, yy - r), pc, max(1, int(1.6 * self.s)), cv2.LINE_AA)
            fill = layer.astype(np.float32)
        al = m.astype(np.float32)[..., None] / 255.0
        roi = self.c[y0:y1, x0:x1]
        roi[:] = np.clip(roi * (1 - al) + fill * al, 0, 255).astype(np.uint8)
        np.maximum(self.a[y0:y1, x0:x1], m, out=self.a[y0:y1, x0:x1])
        if ol:
            th = max(1, int(round(2.3 * ol * self.s)))
            line = _tone(col, .34)
            cv2.polylines(self.c, [p], True, line, th, cv2.LINE_AA)
            cv2.polylines(self.a, [p], True, 255, th, cv2.LINE_AA)

    def ell(self, x, y, rx, ry, col, shade=False, ol=0.0, ang=0):
        a = math.radians(ang)
        t = np.linspace(0, 2 * math.pi, 28, endpoint=False)
        ex, ey = rx * np.cos(t), ry * np.sin(t)
        P = np.stack([x + ex * math.cos(a) - ey * math.sin(a), y + ex * math.sin(a) + ey * math.cos(a)], 1)
        self.part(P, col, shade, ol, smooth=False)

    def glow(self, x, y, rx, ry, col, strength):
        """Soft blush / light, painted only on the character."""
        (cx, cy) = self.pts([(x, y)])[0]
        rx, ry = int(rx * self.s), int(ry * self.s)
        x0, y0, x1, y1 = max(0, cx - rx), max(0, cy - ry), min(self.c.shape[1], cx + rx), min(self.c.shape[0], cy + ry)
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        al = np.clip(1 - ((xx - cx) / rx) ** 2 - ((yy - cy) / ry) ** 2, 0, 1)[..., None] * strength
        roi = self.c[y0:y1, x0:x1]
        roi[:] = np.clip(roi * (1 - al) + np.array(col, np.float32) * al, 0, 255).astype(np.uint8)

    def stroke(self, P, col, th):
        p = self.pts(P)
        t = max(1, int(round(th * self.s)))
        cv2.polylines(self.c, [p], False, col, t, cv2.LINE_AA)
        cv2.polylines(self.a, [p], False, 255, t, cv2.LINE_AA)

    def limb(self, joints, widths, col, ol=1.0, pattern=None):
        """Tapered, smooth arm / leg / tail."""
        J = np.array(joints, np.float32)
        if len(J) == 3:  # curve through the middle joint
            q = 2 * J[1] - (J[0] + J[2]) / 2
            t = np.linspace(0, 1, 12)[:, None]
            J = (1 - t) ** 2 * J[0] + 2 * (1 - t) * t * q + t ** 2 * J[2]
        w = np.interp(np.linspace(0, 1, len(J)), np.linspace(0, 1, len(widths)), widths) / 2
        d = np.gradient(J, axis=0)
        n = np.stack([-d[:, 1], d[:, 0]], 1) / (np.linalg.norm(d, axis=1)[:, None] + 1e-6)
        P = np.vstack([J + n * w[:, None], (J - n * w[:, None])[::-1]])
        self.part(P, col, True, ol, smooth=False, pattern=pattern)


HAPPY = {"happy", "laughing", "excited", "proud", "wink", "smirk"}
WIDE = {"shocked", "gasp", "surprised", "panic", "scared"}
SAD = {"sad", "crying", "worried"}
MAD = {"angry", "determined", "serious", "evil", "suspicious"}


def _ease(u):
    u = min(max(u, 0.0), 1.0)
    return 1 + 2.4 * (u - 1) ** 3 + 1.4 * (u - 1) ** 2  # small overshoot


def _arms(gesture, t, walking, gt=None, prev="none"):
    """Hand targets (left, right) relative to the shoulders, eased in from rest."""
    wag = math.sin(t * 7)
    rest = ((-24 - 3 * math.sin(t * 2), 90), (24 + 3 * math.sin(t * 2), 90))
    if walking:
        return (-22 + 28 * math.sin(t * 8), 84), (22 + 28 * math.sin(t * 8), 84)
    goals = {
        "cheer": ((-52, -86 - 10 * abs(wag)), (52, -86 - 10 * abs(wag))),
        "wave": (rest[0], (60 + 16 * wag, -48)),
        "point": (rest[0], (58 + 3 * math.sin(t * 5), -78)),
        "think": ((12, 62), (-30, -6 + 3 * wag)),
        "open": ((-72, 30 + 7 * wag), (72, 30 - 7 * wag)),
        "stop": (rest[0], (52, -8 + 3 * wag)),
        "cheek": ((2, -24), (-2, -24)),
        "facepalm": (rest[0], (-38, -52)),
        "none": rest,
    }
    talk = ((-34, 80 + 6 * wag), (40, 58 - 14 * math.sin(t * 3.2)))
    goal, start = goals.get(gesture, talk), goals.get(prev, talk)
    k = _ease(((t - 0.15) if gt is None else gt) / 0.55)
    return tuple((r[0] + (g[0] - r[0]) * k, r[1] + (g[1] - r[1]) * k) for r, g in zip(start, goal))


def _hand(p, x, y, side, skin, mode, paw):
    if paw:
        p.ell(x, y, 15, 14, skin, True, 1)
        for dx in (-5, 3):
            p.stroke([(x + dx, y + 5), (x + dx + 1, y + 13)], _tone(skin, .4), 1.8)
        return
    if mode in ("open", "wave", "stop", "cheer"):
        for i, an in enumerate((-124, -102, -80, -58)):
            a = math.radians(an)
            p.limb([(x + 5 * math.cos(a), y + 5 * math.sin(a)), (x + 22 * math.cos(a), y + 22 * math.sin(a))], [8, 6], skin, .7)
        p.limb([(x - side * 6, y), (x - side * 19, y - 8)], [9, 6], skin, .7)
    elif mode == "point":
        p.limb([(x, y - 4), (x + 25, y - 16)], [9, 6], skin, .8)
    p.ell(x, y, 11, 12, skin, True, .8)
    if mode not in ("open", "wave", "stop", "cheer"):
        for k in (-4, 2):
            p.stroke([(x + k, y + 3), (x + k + 1, y + 10)], _tone(skin, .5), 1.3)


def _eye(p, ex, ey, side, size, emotion, closed, look, iris, skin, female):
    w, h = 15 * size, 13.5 * size
    if emotion in WIDE:
        h *= 1.25
    if emotion in ("deadpan", "suspicious", "smirk"):
        h *= .62
    if emotion in ("angry", "determined", "serious", "evil"):
        h *= .80
    lash = (38, 24, 40)
    if closed > .75 or emotion == "laughing":
        sign = -1 if emotion in HAPPY else 1
        p.stroke([(ex - w, ey + 2), (ex - w * .5, ey + 2 + sign * 6), (ex, ey + 2 + sign * 8), (ex + w * .5, ey + 2 + sign * 6), (ex + w, ey + 2)], lash, 4.2)
        return
    h *= 1 - closed
    white = [(ex - w, ey), (ex - w * .6, ey - h * .85), (ex + w * .25, ey - h), (ex + w, ey - h * .25),
             (ex + w * .7, ey + h * .7), (ex - w * .1, ey + h), (ex - w * .75, ey + h * .6)]
    p.part(white, (250, 248, 250), False, 0)
    ix, iy = ex + look, ey + 1
    r = 9.2 * size * (.72 if emotion in ("shocked", "panic") else 1)
    ry = min(r * 1.2, h * .98)
    p.ell(ix, iy, r, ry, _tone(iris, .55))
    p.ell(ix, iy + ry * .25, r * .80, ry * .68, iris)
    p.ell(ix, iy + ry * .55, r * .55, ry * .30, _tone(iris, 1.45))
    p.ell(ix, iy, r * .40, ry * .42, (24, 16, 26))
    p.ell(ix + r * .35, iy - ry * .40, r * .34, ry * .28, (255, 255, 255))
    p.ell(ix - r * .40, iy + ry * .35, r * .15, ry * .13, (255, 255, 255))
    p.stroke([(ex - w - 1, ey + 1), (ex - w * .6, ey - h * .9), (ex + w * .2, ey - h - 1), (ex + w + 1, ey - h * .25)], lash, 4.4)
    if female:
        p.stroke([(ex + side * w * .95, ey - h * .35), (ex + side * (w + 7), ey - h * .8)], lash, 2.6)
    p.stroke([(ex - w * .35, ey + h + 1), (ex + w * .45, ey + h)], _tone(skin, .45), 1.4)
    p.stroke([(ex - w * .6, ey - h - 6), (ex + w * .5, ey - h - 7)], _tone(skin, .72), 1.2)  # lid crease


def _prop(p, kind, x, y, t):
    """Item in the hand that fits the topic."""
    if kind == "phone":
        p.part([(x - 15, y - 36), (x + 13, y - 40), (x + 18, y + 8), (x - 10, y + 12)], (60, 48, 46), True, 1, smooth=False)
        p.part([(x - 10, y - 31), (x + 9, y - 34), (x + 13, y + 1), (x - 6, y + 4)], (240, 205, 140), False, 0, smooth=False)
        if int(t * 3) % 2:
            p.ell(x + 16, y - 40, 7, 7, (50, 50, 235), True, .7)
    elif kind == "coins":
        p.part([(x - 20, y - 4), (x - 8, y - 22), (x + 8, y - 22), (x + 20, y - 4), (x + 16, y + 16), (x - 16, y + 16)], (70, 120, 170), True, 1)
        p.limb([(x - 11, y - 20), (x + 11, y - 20)], [6, 6], (50, 55, 190), .7)
        for dx, dy in ((-7, -29), (6, -32), (1, -24)):
            p.ell(x + dx, y + dy, 8, 8, (60, 195, 245), True, .8)
    elif kind == "scroll":
        p.part([(x - 20, y - 38), (x + 20, y - 38), (x + 20, y + 10), (x - 20, y + 10)], (215, 236, 246), True, .9, smooth=False)
        for yy in (-40, 12):
            p.limb([(x - 25, y + yy), (x + 25, y + yy)], [9, 9], (50, 80, 135), .8)
        for k in range(4):
            p.stroke([(x - 13, y - 28 + k * 9), (x + 13 - (k % 2) * 9, y - 28 + k * 9)], (70, 60, 70), 2)
    elif kind == "ledger":
        p.part([(x - 24, y - 32), (x + 20, y - 36), (x + 24, y + 12), (x - 20, y + 16)], (55, 60, 160), True, 1, smooth=False)
        p.part([(x - 8, y - 24), (x + 9, y - 26), (x + 11, y - 10), (x - 6, y - 8)], (225, 238, 246), False, .6, smooth=False)


def puppet(ch, emotion="neutral", gesture="none", t=0.0, mouth=0, blink=False, walking=False, height=420, flip=False,
           gaze=(0.0, 0.0), nod=0.0, hold=None, gt=None, prev="none"):
    """One actor. Returns (bgr, alpha) with the feet at the bottom centre."""
    s = height / 392.0 * SS
    gx = -gaze[0] if flip else gaze[0]
    gy = gaze[1]
    W0, H0 = int(340 * s) + 8, int(398 * s)
    p = _Pen(s, W0, H0)
    kind, skin, c1, c2 = ch["kind"], ch["skin"], ch["c1"], ch["c2"]
    animal = kind != "human"
    female = ch.get("female", False)
    breathe = math.sin(t * 2.4)
    bob = 2.2 * breathe + (6 * abs(math.sin(t * 8)) if walking or emotion in ("laughing", "excited") else 0)
    droop = 9 if emotion in ("sad", "crying", "worried") else 0
    shake = 2.5 * math.sin(t * 38) if emotion in ("scared", "panic") else 0
    swing = 20 * math.sin(t * 8) if walking else 0
    sy = -182 - bob - 1.5 * breathe + droop  # shoulder line
    hx = 2.5 * math.sin(t * 1.2) + shake
    hy = -244 - bob + droop + nod
    tilt = {"thinking": 9, "suspicious": -7, "sad": 8, "worried": 6, "happy": -5, "excited": -4, "wink": -9,
            "smirk": 7, "proud": -6, "surprised": -3}.get(emotion, 0) + 2.2 * math.sin(t * 1.5) + (3 * math.sin(t * 6) if mouth else 0)
    ta = math.radians(tilt)
    head_tf = (math.cos(ta), math.sin(ta), hx, hy + 50)
    hc = ch["hair_col"]
    rx, ry = 56 * ch["face"][0], 55 * ch["face"][1]

    # ---- behind the body: tail and long hair
    if kind in ("fox", "cat", "tiger", "monkey"):
        wg = 20 * math.sin(t * 2.8)
        tail = [(-28, -92), (-104, -74 + wg * .3), (-100 - wg * .4, -156 + wg)]
        p.limb(tail, [22, 46, 8] if kind == "fox" else [18, 17, 13], skin)
        if kind == "fox":
            p.ell(tail[2][0] + 4, tail[2][1] + 13, 11, 17, (240, 244, 248), True, .6, 20)
        if kind == "tiger":
            for dx, dy in ((-62, -82), (-84, -94), (-95, -116)):
                p.stroke([(dx - 5, dy - 9), (dx + 6, dy + 8)], (40, 30, 34), 5)
    if not animal and ch["hair"] in ("long", "braid", "ponytail"):
        p.tilt = head_tf
        sw = 6 * math.sin(t * 1.9)
        if ch["hair"] == "long":
            p.part([(hx - 56, hy - 30), (hx + 56, hy - 30), (hx + 70, hy + 45), (hx + 66 + sw, hy + 112), (hx + 38 + sw, hy + 94),
                    (hx + 14 + sw, hy + 118), (hx - 20 + sw, hy + 96), (hx - 48 + sw, hy + 116), (hx - 70 + sw, hy + 82), (hx - 68, hy + 20)], hc)
            for dx in (-46, -20, 16, 44):
                p.stroke([(hx + dx, hy + 30), (hx + dx * 1.15 + sw * .6, hy + 92)], _tone(hc, 1.3), 1.6)
        else:
            path = [(hx + 34, hy - 30), (hx + 92 + sw, hy + 8), (hx + 68 + sw * 2, hy + 104)]
            p.limb(path, [34, 34, 8], hc)
            if ch["hair"] == "braid":
                for i in range(1, 6):
                    u = i / 6
                    q = [(1 - u) ** 2 * path[0][k] + 2 * (1 - u) * u * (2 * path[1][k] - (path[0][k] + path[2][k]) / 2) + u * u * path[2][k] for k in (0, 1)]
                    p.stroke([(q[0] - 14, q[1] - 6), (q[0], q[1] + 5), (q[0] + 13, q[1] - 6)], _tone(hc, .45), 2.6)
        p.tilt = None

    # ---- legs and shoes
    long_robe = ch["outfit"] in ("kimono", "hanfu")
    leg = skin if animal and ch["outfit"] in ("happi", "vest") else _tone(c2, .5)
    for side, sw in ((-1, swing), (1, -swing)):
        lift = max(0, -side * swing) * .45
        fx = side * 24 + sw
        p.limb([(side * 21, -100), (side * 22 + sw * .5, -56 - lift), (fx, -18 - lift)], [31, 25, 19], leg)
        if animal:
            p.part([(fx - 17, -3 - lift), (fx - 16, -17 - lift), (fx, -23 - lift), (fx + 19 + side * 5, -13 - lift), (fx + 18 + side * 5, -2 - lift)], skin)
            for dx in (3, 11):
                p.stroke([(fx + side * dx, -12 - lift), (fx + side * (dx + 2), -3 - lift)], _tone(skin, .4), 1.8)
        else:
            p.part([(fx - 14, -22 - lift), (fx + 8, -23 - lift), (fx + side * 4 + 19, -12 - lift), (fx + side * 4 + 19, -4 - lift), (fx - 15, -3 - lift)], (48, 60, 98))
            p.stroke([(fx - 14, -5 - lift), (fx + side * 4 + 19, -5 - lift)], (190, 212, 232), 3)

    # ---- torso and outfit
    flare = 3 * math.sin(t * 2.4) + swing * .25
    hem = -46 if long_robe else -82
    hw = 66 if long_robe else 52
    body = [(-20, sy - 8), (20, sy - 8), (43, sy + 6), (34, sy + 56), (38, -116), (hw + flare, hem), (hw * .4, hem + 5), (0, hem + 1),
            (-hw * .5, hem + 6), (-hw + flare, hem), (-38, -116), (-34, sy + 56), (-43, sy + 6)]
    pat = {"kimono": ("flower", _tone(c1, 1.55)), "hanfu": ("wave", _tone(c1, 1.45)), "happi": ("cross", _tone(c1, 1.4))}.get(ch["outfit"])
    p.part(body, c1, True, 1.1, pattern=pat)
    for fx in (-22, 8, 30):  # fabric folds
        p.stroke([(fx * .5, -104), (fx + flare * .4, (hem - 104) / 2), (fx * 1.35 + flare, hem - 8)], _tone(c1, .62), 2.2)
    V = [(-22, sy - 6), (22, sy - 6), (2, sy + 34)]
    if ch["outfit"] in ("kimono", "hanfu"):
        p.part(V, (232, 240, 246), False, .7, smooth=False)
        p.limb([(-25, sy - 6), (-4, sy + 30), (26, sy + 62)], [15, 13, 12], c2, .8)
        p.limb([(25, sy - 6), (12, sy + 17), (1, sy + 34)], [14, 12, 10], c2, .8)
        p.part([(-40, -130), (40, -130), (42, -104), (-42, -104)], c2, True, 1, pattern=("cross", _tone(c2, 1.5)))
        p.stroke([(-41, -117), (41, -117)], (90, 200, 245), 3.4)
        p.part([(-4, -121), (10, -125), (13, -111), (-1, -108)], (70, 180, 235), True, .7)
        sw = 4 * math.sin(t * 2.1)
        p.limb([(2, -110), (-2 + sw, -86), (2 + sw * 1.6, -62)], [10, 11, 12], _tone(c2, .85), .7)
        p.limb([(10, -110), (19 + sw, -88), (17 + sw * 1.6, -68)], [10, 10, 11], c2, .7)
        p.stroke([(-hw + 6 + flare, hem - 9), (0, hem - 6), (hw - 6 + flare, hem - 9)], c2, 6)
    elif ch["outfit"] == "happi":
        p.part(V, (232, 238, 244), False, .7, smooth=False)
        for x in (-1, 1):
            p.limb([(x * 22, sy - 5), (x * 17, -130), (x * 23, hem - 3)], [14, 14, 15], (228, 236, 244), .8)
            for yy in (-140, -118, -98):
                p.ell(x * 19, yy, 3, 6, c2)
        p.ell(31, sy + 34, 10, 10, (230, 238, 244), False, 1)
        p.ell(31, sy + 34, 5, 5, c2)
        p.limb([(-40, -112), (40, -112)], [13, 13], c2, .8)
    elif ch["outfit"] == "vest":
        p.part([(-19, sy - 7), (19, sy - 7), (13, -110), (15, hem - 2), (-15, hem - 2), (-13, -110)], (228, 238, 246), True, .8)
        for x in (-1, 1):
            p.part([(x * 19, sy - 7), (x * 4, sy + 46), (x * 24, sy + 30)], _tone(c1, 1.2), False, .9, smooth=False)
            p.part([(x * 21, -110), (x * 37, -110), (x * 36, -96), (x * 22, -96)], _tone(c1, .85), False, .8, smooth=False)
        p.part([(-6, sy - 4), (6, sy - 4), (8, sy + 40), (0, sy + 52), (-8, sy + 40)], c2, True, .8, smooth=False)
        for yy in (-118, -98):
            p.ell(0, yy, 4, 4, (80, 190, 240), True, .7)
    else:
        p.part(V, (226, 236, 244), False, .7, smooth=False)
        p.limb([(-43, -112), (43, -112)], [14, 14], c2, .9)
        p.ell(0, -112, 8, 8, (80, 190, 240), True, .8)
        p.limb([(32, sy + 4), (-34, -112)], [8, 8], (50, 82, 128), .8)
        p.part([(-48, -112), (-24, -114), (-22, -88), (-46, -86)], (60, 100, 150), True, .9)

    # ---- neck
    p.limb([(hx * .4, sy - 4), (hx, hy + 40)], [28, 24], _tone(skin, .84), 0)
    if ch["acc"] == "scarf":
        p.limb([(-28, sy - 6), (0, sy + 8), (28, sy - 6)], [18, 22, 18], c2)
        p.limb([(18, sy + 6), (30 + 5 * math.sin(t * 3), sy + 36), (28 + 9 * math.sin(t * 3), sy + 68)], [17, 16, 14], c2)

    # ---- arms, sleeves, hands
    hands = list(_arms(gesture, t, walking, gt, prev))
    if hold and not walking and gesture not in ("cheer", "open", "cheek"):
        hands[0] = (-20, 44 + 3 * math.sin(t * 2.2))
    front = []
    for side, (dx, dy) in zip((-1, 1), hands):
        sh = (side * 37, sy + 14)
        hand = (sh[0] + dx + shake, sh[1] + dy)
        elbow = ((sh[0] + hand[0]) / 2 + side * 19, (sh[1] + hand[1]) / 2 + 13)
        front.append((side, sh, elbow, hand))
    mode_of = lambda side: gesture if (side == 1 or gesture in ("cheer", "open")) else "rest"

    def arm(side, sh, elbow, hand):
        wrist = (hand[0] * .86 + elbow[0] * .14, hand[1] * .86 + elbow[1] * .14)
        wide = {"kimono": 40, "hanfu": 46, "happi": 32}.get(ch["outfit"], 20)
        p.limb([sh, elbow, wrist], [27, 25, wide], c1, 1.0, pat)
        if wide > 20:  # trimmed sleeve cuff
            p.limb([(wrist[0] * .72 + elbow[0] * .28, wrist[1] * .72 + elbow[1] * .28), wrist], [wide * .86, wide], c2, .7)
        _hand(p, hand[0], hand[1], side, skin, mode_of(side), animal)

    for a in front:
        if a[3][1] > sy + 6:  # low hands are drawn before the head
            arm(*a)

    if hold and not walking and gesture not in ("cheer", "open", "cheek"):
        side, sh, elbow, hand = front[0]
        _prop(p, hold, hand[0], hand[1], t)
        _hand(p, hand[0] - 2, hand[1] + 6, side, skin, "rest", animal)

    # ---- head
    p.tilt = head_tf
    perk = 6 * math.sin(t * 3.1) - (18 if emotion in SAD else 0) + (10 if emotion in WIDE else 0)
    if kind == "rabbit":
        for side in (-1, 1):
            tip = (hx + side * (34 + (26 if emotion in SAD else 0)) + perk * side * .4, hy - 108 - perk * .4)
            p.limb([(hx + side * 22, hy - 34), (hx + side * 34, hy - 78), tip], [28, 34, 16], skin)
            p.limb([(hx + side * 25, hy - 48), (hx + side * 34, hy - 78), (tip[0] - side * 1, tip[1] + 14)], [9, 16, 6], (178, 170, 240), 0)
    elif kind in ("fox", "cat", "tiger"):
        for side in (-1, 1):
            p.part([(hx + side * 12, hy - 40), (hx + side * 44, hy - 84 - perk * .4), (hx + side * (54 + perk * .3), hy - 94 - perk * .4),
                    (hx + side * 58, hy - 56), (hx + side * 55, hy - 14)], skin)
            p.part([(hx + side * 26, hy - 42), (hx + side * 49, hy - 78 - perk * .35), (hx + side * 49, hy - 32)], (180, 176, 238), True, .5)
    elif kind in ("panda", "bear", "monkey"):
        ear = (40, 34, 42) if kind == "panda" else skin
        for side in (-1, 1):
            yy = hy - (2 if kind == "monkey" else 42)
            p.ell(hx + side * 49, yy, 23, 23, ear, True, 1)
            p.ell(hx + side * 49, yy + 2, 12, 12, (158, 188, 236) if kind != "panda" else (74, 66, 76))
    if animal:  # fluffy cheeks
        head = [(hx, hy - ry), (hx + rx * .72, hy - ry * .76), (hx + rx, hy - 8), (hx + rx * 1.02, hy + 14), (hx + rx * 1.17, hy + 28),
                (hx + rx * .86, hy + 31), (hx + rx * .80, hy + 45), (hx + rx * .42, hy + ry * .96), (hx, hy + ry), (hx - rx * .42, hy + ry * .96),
                (hx - rx * .80, hy + 45), (hx - rx * .86, hy + 31), (hx - rx * 1.17, hy + 28), (hx - rx * 1.02, hy + 14), (hx - rx, hy - 8), (hx - rx * .72, hy - ry * .76)]
    else:
        jaw = .50 if female else .60
        head = [(hx, hy - ry), (hx + rx * .76, hy - ry * .72), (hx + rx, hy - 2), (hx + rx * .92, hy + ry * .42), (hx + rx * jaw, hy + ry * .83),
                (hx, hy + ry * 1.04), (hx - rx * jaw, hy + ry * .83), (hx - rx * .92, hy + ry * .42), (hx - rx, hy - 2), (hx - rx * .76, hy - ry * .72)]
        for side in (-1, 1):
            p.ell(hx + side * rx * .99, hy + 8, 11, 15, skin, True, 1)
            p.stroke([(hx + side * (rx + 1), hy + 2), (hx + side * (rx + 4), hy + 10), (hx + side * rx, hy + 15)], _tone(skin, .6), 1.6)
            if female:
                p.ell(hx + side * (rx + 2), hy + 24, 4, 5, (80, 200, 250), True, .7)
    p.part(head, skin, True, 1.1)
    light = (236, 243, 248)
    if kind in ("fox", "cat", "tiger", "bear", "rabbit"):
        p.part([(hx - 38, hy + 24), (hx - 13, hy + 9), (hx, hy + 16), (hx + 13, hy + 9), (hx + 38, hy + 24), (hx + 22, hy + 46), (hx, hy + 52), (hx - 22, hy + 46)],
               light if kind != "bear" else _tone(skin, 1.45), False, 0)
    if kind == "monkey":
        p.part([(hx, hy - 24), (hx + 22, hy - 30), (hx + 42, hy - 4), (hx + 38, hy + 36), (hx, hy + 52), (hx - 38, hy + 36), (hx - 42, hy - 4), (hx - 22, hy - 30)], (168, 204, 242), False, .5)
    if kind == "panda":
        for side in (-1, 1):
            p.ell(hx + side * 24, hy + 1, 19, 23, (44, 38, 46), True, 0, side * -22)
    if kind == "tiger":
        for dx, ln in ((-17, 17), (0, 24), (17, 17)):
            p.part([(hx + dx - 5, hy - ry + 3), (hx + dx + 5, hy - ry + 3), (hx + dx * .8, hy - ry + ln)], (38, 30, 36), False, 0, smooth=False)
        for side in (-1, 1):
            for yy in (6, 20):
                p.part([(hx + side * rx, hy + yy - 5), (hx + side * (rx - 20), hy + yy), (hx + side * rx, hy + yy + 4)], (38, 30, 36), False, 0, smooth=False)
    # face
    hx += gx * 7
    hy += gy * 4
    es = ch["eye"] * (1.04 if female else 1.0)
    cyc = (t + (ch.get("c1", (0,))[0] % 7) * .37) % 3.4
    closed = 1.0 if blink else max(0.0, 1 - abs(cyc - 3.25) / .12)
    look = gx * 4.5 + 1.0 * math.sin(t * .8) + (3 if emotion in ("suspicious", "smirk") else 0)
    iris = {"rabbit": (80, 60, 190), "cat": (60, 170, 110), "fox": (30, 140, 200), "tiger": (40, 160, 190)}.get(kind) or \
        [(60, 90, 140), (150, 100, 50), (80, 130, 70), (110, 60, 120)][sum(c1) % 4]
    for side in (-1, 1):
        ex, ey = hx + side * 25, hy + 1 + gy * 1.5
        _eye(p, ex, ey, side, es, emotion, 1.0 if (emotion == "wink" and side == -1) else closed, look, iris, (60, 50, 66) if kind == "panda" else skin, female)
        inner, outer = ex - side * 13, ex + side * 15
        lift = -7 if emotion in WIDE else (-4 if emotion in HAPPY else 0)
        di = -9 if emotion in SAD | {"scared", "panic"} else (8 if emotion in {"angry", "determined", "serious", "evil"} else 0)
        if emotion in ("thinking", "suspicious", "smirk") and side == 1:
            lift -= 7
        by = ey - 27 + lift
        bc = _tone(hc if not animal else skin, .55)
        p.part([(inner, by + di - 2), ((inner + outer) / 2, by - 6 + di * .3), (outer, by - 1), ((inner + outer) / 2, by - 1 + di * .3), (inner, by + di + 3)], bc, False, 0)
        if emotion in HAPPY | {"neutral", "surprised"} or female:
            p.glow(hx + side * 37, hy + 24, 17, 9, (130, 120, 245), .55 if emotion in HAPPY else .32)
    if animal:
        p.part([(hx - 8, hy + 17), (hx, hy + 14), (hx + 8, hy + 17), (hx, hy + 25)], (96, 82, 205) if kind in ("rabbit", "cat") else (40, 34, 46), True, .6)
        p.ell(hx - 2, hy + 17, 2.5, 1.6, (235, 235, 245))
        if kind in ("rabbit", "cat", "fox", "tiger"):
            tw = 2 * math.sin(t * 5)
            for side in (-1, 1):
                for dy in (-4, 4):
                    p.stroke([(hx + side * 26, hy + 29 + dy * .6), (hx + side * 68, hy + 24 + dy * 2 + tw)], _tone(skin, .5), 1.3)
    else:
        p.stroke([(hx + 1, hy + 15), (hx + 5, hy + 22), (hx, hy + 24)], _tone(skin, .62), 2.2)
    my = hy + 36
    dark, tongue, lip = (50, 36, 110), (110, 110, 232), _tone(skin, .45)
    if mouth > 0:
        op = min(15, 3 + mouth * 3.4) + 1.5 * math.sin(t * 23)
        wd = 14 if op < 10 else 11
        p.part([(hx - wd, my - 3), (hx, my - 5), (hx + wd, my - 3), (hx + wd * .55, my + op), (hx, my + op + 2), (hx - wd * .55, my + op)], dark, False, .7)
        if op > 7:
            p.ell(hx, my + op - 2, wd * .55, 3.5, tongue)
    elif emotion in ("shocked", "gasp", "panic", "surprised", "scared"):
        p.ell(hx, my + 4, 9, 13 if emotion != "surprised" else 9, dark, False, .7)
        p.ell(hx, my + 11, 5, 3, tongue)
    elif emotion in ("happy", "laughing", "excited", "wink", "proud"):
        d = 17 if emotion in ("laughing", "excited") else 12
        p.part([(hx - 19, my - 6), (hx - 7, my - 3), (hx + 7, my - 3), (hx + 19, my - 6), (hx + 12, my + d - 5), (hx, my + d), (hx - 12, my + d - 5)], dark, False, .8)
        p.part([(hx - 14, my - 3), (hx + 14, my - 3), (hx + 11, my + 1), (hx - 11, my + 1)], (248, 248, 252), False, 0, smooth=False)
        p.ell(hx, my + d - 4, 8, 3.5, tongue)
    elif emotion in SAD:
        p.stroke([(hx - 13, my + 5), (hx - 6, my), (hx, my - 1), (hx + 6, my), (hx + 13, my + 5)], lip, 3)
    elif emotion == "smirk":
        p.stroke([(hx - 11, my + 2), (hx + 2, my + 2), (hx + 13, my - 6)], lip, 3)
    elif emotion in ("angry", "determined"):
        p.stroke([(hx - 11, my + 3), (hx, my - 1), (hx + 11, my + 3)], lip, 3.4)
    else:
        p.stroke([(hx - 10, my), (hx - 3, my + 3), (hx + 4, my + 3), (hx + 10, my - 1)], lip, 2.8)
    hx -= gx * 7
    hy -= gy * 4
    # hair on top: many pointed locks, light band, strands
    if not animal:
        h = ch["hair"]
        sw = 1.6 * math.sin(t * 2.2)
        top = [(hx - rx - 7, hy + 8), (hx - rx - 8, hy - 30), (hx - rx * .66, hy - ry - 7), (hx, hy - ry - 15), (hx + rx * .66, hy - ry - 7), (hx + rx + 8, hy - 30), (hx + rx + 7, hy + 8)]
        fr = {"spiky": [(48, -24), (44, -3), (27, -28), (14, -5), (2, -32), (-15, -8), (-24, -33), (-42, -5), (-47, -26)],
              "bowl": [(50, -10), (36, -20), (22, -15), (8, -21), (-8, -15), (-22, -21), (-36, -14), (-50, -10)],
              "side": [(48, -2), (40, -30), (14, -36), (-8, -20), (-30, -8), (-52, 0)],
              "topknot": [(50, -12), (32, -38), (6, -44), (0, -36), (-6, -44), (-32, -38), (-50, -12)],
              "short": [(48, -14), (34, -32), (20, -24), (6, -36), (-12, -26), (-28, -35), (-48, -14)]}.get(
                  h, [(50, 4), (38, -26), (24, -10), (10, -32), (-2, -12), (-16, -34), (-28, -13), (-42, -28), (-51, 4)])
        if h == "spiky":
            for i in range(6):
                x = hx - 48 + i * 19
                p.part([(x - 8, hy - ry + 4), (x + 8 + sw, hy - ry - 30 + abs(i - 2.5) * 6), (x + 22, hy - ry + 8), (x + 6, hy - ry + 8)], hc, True, .8, smooth=False)
        p.part(top + [(hx + x + sw, hy + y) for x, y in fr], hc, True, 1.1)
        if h in ("long", "bob", "braid", "ponytail", "buns"):
            for side in (-1, 1):
                long = hy + (78 if h in ("long", "braid") else 50)
                p.part([(hx + side * (rx - 10), hy - 30), (hx + side * (rx + 9), hy - 8), (hx + side * (rx + 8 + (8 if h == "bob" else 0)), long - 22),
                        (hx + side * (rx - 1) + sw, long), (hx + side * (rx - 9), long - 26), (hx + side * (rx - 14), hy - 2)], hc)
        if h == "topknot":
            p.ell(hx, hy - ry - 25, 21, 18, hc, True, 1)
            p.limb([(hx - 16, hy - ry - 11), (hx + 16, hy - ry - 11)], [9, 9], c2, .8)
            p.stroke([(hx - 34, hy - ry - 30), (hx + 34, hy - ry - 14)], (80, 190, 240), 4)
        if h == "buns":
            for side in (-1, 1):
                bx = hx + side * 45
                p.ell(bx, hy - ry + 2, 23, 23, hc, True, 1)
                p.stroke([(bx - 11, hy - ry - 2), (bx, hy - ry - 11), (bx + 11, hy - ry - 2), (bx, hy - ry + 7)], _tone(hc, 1.4), 2)
                p.ell(bx + side * 8, hy - ry + 20, 6, 6, (120, 100, 240), True, .8)
        for x0, x1 in ((-36, -18), (-10, 2), (16, 28)):  # shine band
            p.part([(hx + x0, hy - ry + 6), (hx + (x0 + x1) / 2, hy - ry - 1), (hx + x1, hy - ry + 4), (hx + (x0 + x1) / 2, hy - ry + 6)], _tone(hc, 1.5), False, 0)
        for x0, x1, y1 in ((-30, -44, -18), (-6, -14, -24), (14, 12, -28), (32, 46, -16)):
            p.stroke([(hx + x0 * .3, hy - ry - 8), (hx + x0, hy - ry + 10), (hx + x1 + sw, hy + y1)], _tone(hc, .55), 1.5)
        if female:
            fx0, fy0 = hx + rx * .68, hy - ry + 12
            for k in range(5):
                an = k * 2 * math.pi / 5 + .3
                p.ell(fx0 + 8 * math.cos(an), fy0 + 8 * math.sin(an), 7, 7, (190, 160, 250), True, .6)
            p.ell(fx0, fy0, 4.5, 4.5, (80, 200, 250), False, .6)
    if ch["acc"] == "glasses":
        for side in (-1, 1):
            ring = [(hx + side * 25 + 20 * math.cos(a), hy + 2 + 18 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 26)]
            p.stroke(ring, (50, 70, 110), 2.8)
            p.stroke([(hx + side * 33, hy - 11), (hx + side * 40, hy - 4)], (255, 255, 255), 2)
        p.stroke([(hx - 5, hy), (hx, hy - 3), (hx + 5, hy)], (50, 70, 110), 2.8)
    if ch["acc"] == "hat" and not animal:
        p.part([(hx - 92, hy - 34), (hx - 40, hy - 66), (hx, hy - 98), (hx + 40, hy - 66), (hx + 92, hy - 34), (hx + 46, hy - 40), (hx, hy - 43), (hx - 46, hy - 40)], (100, 172, 214))
        for dx in (-64, -34, -10, 14, 38, 64):
            p.stroke([(hx, hy - 95), (hx + dx, hy - 41)], (60, 112, 158), 1.6)
        p.stroke([(hx - rx + 6, hy - 36), (hx - 30, hy + 30), (hx, hy + ry + 6)], (50, 50, 150), 2)
    # emotion effects
    if emotion in ("scared", "panic", "worried", "shocked"):
        dy = (t * 26) % 20
        p.part([(hx + rx - 6, hy - 40 + dy), (hx + rx + 2, hy - 26 + dy), (hx + rx - 6, hy - 18 + dy), (hx + rx - 14, hy - 26 + dy)], (245, 214, 150), True, .7)
    if emotion == "crying":
        for side in (-1, 1):
            p.limb([(hx + side * 30, hy + 14), (hx + side * 36, hy + 34), (hx + side * 33, hy + 52)], [4, 7, 9], (245, 214, 150), 0)
            p.ell(hx + side * 34, hy + 50 + (t * 40) % 22, 4, 6, (245, 214, 150), False, .6)
    if emotion == "angry":
        ax, ay = hx + rx * .62, hy - ry * .55
        for dx, dy2 in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            p.stroke([(ax + dx * 3, ay + dy2 * 12), (ax + dx * 4, ay + dy2 * 4), (ax + dx * 12, ay + dy2 * 3)], (50, 40, 220), 3.4)
    p.tilt = None
    if emotion in ("excited", "proud"):
        for k, (x, y) in enumerate(((-96, -300), (98, -312), (112, -220), (-112, -228))):
            r = 11 * max(0, math.sin(t * 5 + k * 1.7))
            if r > 2:
                p.part([(x, y - r), (x + r * .25, y - r * .25), (x + r, y), (x + r * .25, y + r * .25), (x, y + r), (x - r * .25, y + r * .25), (x - r, y), (x - r * .25, y - r * .25)],
                       (90, 215, 255), False, .5, smooth=False)
    for a in front:
        if a[3][1] <= sy + 6:  # raised hands go in front of the face
            arm(*a)

    out = (W0 // SS, H0 // SS)
    a = cv2.resize(p.a, out, interpolation=cv2.INTER_AREA)
    pre = cv2.resize((p.c.astype(np.float32) * (p.a[..., None] / 255.0)).astype(np.float32), out, interpolation=cv2.INTER_AREA)
    c = np.clip(pre / (np.maximum(a, 1)[..., None] / 255.0), 0, 255).astype(np.uint8)
    if flip:
        return c[:, ::-1].copy(), a[:, ::-1].copy()
    return c, a


class Sprite(np.ndarray):
    pass


def paste(img, col, a, cx, fy):
    """Alpha blend with the feet at (cx, fy)."""
    h, w = a.shape
    if h > 250:  # soft contact shadow under the actors
        sw, sh = int(h * .23), int(h * .045)
        bx0, by0 = max(0, int(cx) - sw), max(0, int(fy) - sh)
        bx1, by1 = min(img.shape[1], int(cx) + sw), min(img.shape[0], int(fy) + sh)
        if bx1 > bx0 and by1 > by0:
            yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
            sa = np.clip(1 - ((xx - cx) / sw) ** 2 - ((yy - fy) / sh) ** 2, 0, 1)[..., None] * .5
            img[by0:by1, bx0:bx1] = (img[by0:by1, bx0:bx1] * (1 - sa)).astype(np.uint8)
    x, y = int(cx - w / 2), int(fy - h + 4)
    x0, y0, x1, y1 = max(0, x), max(0, y), min(img.shape[1], x + w), min(img.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    al = a[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32)[..., None] / 255.0
    roi = img[y0:y1, x0:x1].astype(np.float32)
    src = np.asarray(col[y0 - y:y1 - y, x0 - x:x1 - x], np.float32)
    img[y0:y1, x0:x1] = np.clip(roi * (1 - al) + src * al, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ staging
def slots(sc):
    """(hero x, other x): always on opposite halves, so bodies never overlap."""
    left = sc.get("position") != "right"
    return (0.28, 0.74) if left else (0.72, 0.26)


def _walk_x(sc, x, t):
    if sc.get("action") != "walk" or t >= 1.6:
        return x, False
    k = t / 1.6
    start = -0.12 if x < 0.5 else 1.12
    return start + (x - start) * k * k * (3 - 2 * k), True


BAD = r"\b(scam|fraud|lost|loses?|loss|fell|falls?|drop\w*|sank|crash\w*|debt|warn\w*|risk|danger|layoffs?|stolen|penalt\w+)\b"
GOOD = r"\b(rose|rises?|gain\w*|record|jump\w*|surg\w+|profit|save[ds]?|safe|protect\w*|win\w*)\b"


def direct(sc, role, t, talking):
    """Emotion, gesture, gaze, nod and hand item for one actor at time t."""
    text = (sc.get("narration") or "").lower()
    emo = sc.get("emotion", "neutral")
    bad, good = bool(re.search(BAD, text)), bool(re.search(GOOD, text))
    if bad and not good and emo in HAPPY:
        emo = "serious"  # never smile over bad news
    elif good and not bad and emo in SAD:
        emo = "happy"
    left = sc.get("position") != "right"
    hero_side = -1 if left else 1
    me = hero_side if role == "hero" else -hero_side
    toward = -me  # the other actor, and the middle of the board
    speaker = "hero" if sc.get("speaker", "haru") == "haru" else "other"
    speaking = (role == speaker) or sc.get("companion", "none") == "none" and role == "hero"
    board = sc.get("board")
    cyc = t % 4.2
    gaze, nod, hold = (0.0, 0.0), 0.0, None
    gt, prev = None, "none"
    if speaking:
        main = sc.get("gesture", "none")
        if main in ("none", ""):
            main = "facepalm" if emo == "sad" else "stop" if bad else "open"
        if emo not in SAD | WIDE and main == "cheer" and bad:
            main = "stop"
        second = "point" if board else "think" if "?" in text else "stop" if bad else "open"
        gesture = main
        if t > 2.2 and second != main:
            gesture, gt, prev = second, t - 2.2, main
        if gesture == "point":
            gaze = (toward * .9, -1.0) if cyc < 1.8 else (0.0, 0.0)  # look at the board, then at the viewer
        elif gesture == "think":
            gaze = (-toward * .6, -.8)
        elif 2.8 < cyc < 3.6:
            gaze = (toward * .8, 0.0)
        hold = {"night_alley": "phone", "bank_hall": "coins", "festival": "scroll", "tea_room": "ledger"}.get(sc.get("set")) if role == "hero" else None
    else:  # listener: watches the speaker, reacts a moment later, nods
        gaze = (toward * 1.0, -.6 if board and cyc < 1.2 else 0.0)
        if t < 0.7:
            emo, gesture = "neutral", "none"
        else:
            emo = {"shocked": "surprised", "serious": "worried", "proud": "happy", "angry": "worried", "laughing": "laughing"}.get(emo, emo)
            gesture = "cheek" if emo in WIDE else "think" if emo in SAD | MAD else "none"
            gt = t - 0.7
            if talking:
                gesture, gt = "open", None
        if 1.6 < cyc < 2.4 and emo not in WIDE:
            nod = 6 * abs(math.sin((cyc - 1.6) * math.pi / .4))
    return {"emotion": emo, "gesture": gesture, "gaze": gaze, "nod": nod, "hold": hold, "gt": gt, "prev": prev}


def _actor(sc, ch, x, t, mouth, blink, act, flip, scale=1.0):
    emotion = act["emotion"]
    xx, walking = _walk_x(sc, x, t)
    full = (FEET - CAST_TOP) * H
    col, a = puppet(ch, mouth=mouth, blink=blink, t=t, walking=walking, height=full * scale, flip=flip, **act)
    jump = 0.0
    if sc.get("action") == "jump":
        jump = max(0.0, math.sin(t * 4.0)) * min(H * 0.022, full * (1 - scale) + H * 0.012)
    return col, a, xx * W, FEET * H - jump, jump


def character_state(sc, k, nf, t, mouth, blink):
    hx, _ = slots(sc)
    act = direct(sc, "hero", t, mouth > 0)
    col, a, cx, fy, lift = _actor(sc, CAST["hero"], hx, t, int(mouth), blink, act, hx > 0.5, 0.94)
    return col.view(Sprite), a, cx, fy, a.shape[0], lift


def companion_state(sc, k, nf, t, blink, mouth_lv=0):
    _, ox = slots(sc)
    act = direct(sc, "other", t, mouth_lv > 0)
    col, a, cx, fy, _ = _actor(sc, other_character(sc.get("companion", "mei")), ox, t + 0.0, int(mouth_lv), blink, act, ox > 0.5, 0.88)
    return col.view(Sprite), a, cx, fy, a.shape[0]


HABIT = {"rabbit": "cheek", "panda": "think", "bear": "cheer", "cat": "wave", "fox": "think", "tiger": "stop", "monkey": "facepalm"}


def draw_mascot(img, sc, t):
    """The animal listens and reacts, with a small habit of its own."""
    _, ox = slots(sc)
    ch = CAST["mascot"]
    act = direct(sc, "other", t, False)
    if 2.9 < t % 5.0 < 4.2:
        act.update(gesture=HABIT[ch["kind"]], gt=t % 5.0 - 2.9, prev=act["gesture"])
    if ch["kind"] == "fox" and act["emotion"] in ("neutral", "happy"):
        act["emotion"] = "smirk"
    hop = abs(math.sin(t * 7)) * H * 0.014 if ch["kind"] == "rabbit" and act["emotion"] in HAPPY else 0
    col, a = puppet(ch, t=t + 1.3, height=(FEET - CAST_TOP) * H * 0.76, flip=ox > 0.5, **act)
    xx, _w = _walk_x(sc, ox, max(0.0, t - 0.3))
    paste(img, col, a, xx * W, FEET * H - hop)


# ------------------------------------------------------------------ board: candles / facts
def _text(img, s, x, y, size, col, th=2, maxw=None):
    s = s.encode("ascii", "replace").decode()
    (tw, _), _b = cv2.getTextSize(s, cv2.FONT_HERSHEY_DUPLEX, size, th)
    if maxw and tw > maxw:
        size *= maxw / tw
    cv2.putText(img, s, (int(x), int(y)), cv2.FONT_HERSHEY_DUPLEX, size, col, th, cv2.LINE_AA)


def draw_board(img, sc, t):
    b = sc.get("board") or {}
    if not b:
        return
    pop = min(1.0, t / 0.35)
    x0, x1 = int(W * 0.07), int(W * 0.93)
    y0, y1 = int(H * BOARD_TOP), int(H * BOARD_BOT)
    y0 += int((1 - pop) * 16)
    cv2.rectangle(img, (x0, y0), (x1, y1), (222, 238, 247), -1)
    cv2.rectangle(img, (x0, y0), (x1, y1), INK, 3, cv2.LINE_AA)
    for y in (y0, y1):
        cv2.line(img, (x0 - 14, y), (x1 + 14, y), (40, 62, 100), 11, cv2.LINE_AA)
    _text(img, b.get("title", "").upper(), x0 + 18, y0 + 40, 0.85, (30, 45, 150), 2, x1 - x0 - 36)
    if b.get("type") == "candles":
        rng = random.Random(b.get("seed", 3))
        drift = {"up": 1.1, "down": -1.1}.get(b.get("trend"), 0.0)
        price, bars = 50.0, []
        for _i in range(18):
            o = price
            price = o + drift + rng.uniform(-4, 4)
            bars.append((o, price, max(o, price) + rng.uniform(.4, 3), min(o, price) - rng.uniform(.4, 3)))
        lo, hi = min(v[3] for v in bars), max(v[2] for v in bars)
        top, bot = y0 + 56, y1 - 30
        yy = lambda v: int(bot - (v - lo) / (hi - lo) * (bot - top))
        for g in range(4):
            gy = int(top + (bot - top) * g / 3)
            cv2.line(img, (x0 + 16, gy), (x1 - 16, gy), (190, 208, 218), 1)
        step = (x1 - x0 - 44) / len(bars)
        n = 1 + int(min(1.0, t / 2.2) * (len(bars) - 1))
        for i, (o, c, h, l) in enumerate(bars[:n]):
            if i == len(bars) - 1:
                c += 0.8 * math.sin(t * 5)
            cx = int(x0 + 22 + step * (i + 0.5))
            col = (70, 160, 40) if c >= o else (50, 55, 215)
            cv2.line(img, (cx, yy(h)), (cx, yy(l)), col, 2, cv2.LINE_AA)
            a, z = sorted((yy(o), yy(c)))
            cv2.rectangle(img, (int(cx - step * 0.33), a), (int(cx + step * 0.33), max(z, a + 2)), col, -1)
        _text(img, "ILLUSTRATION - not real price data", x0 + 18, y1 - 11, 0.45, (110, 110, 120), 1)
    else:
        lines = b.get("lines", [])[:3]
        for i, line in enumerate(lines):
            if t < 0.3 + 0.5 * i:
                break
            y = y0 + 90 + i * 52
            cv2.circle(img, (x0 + 30, y - 9), 7, (45, 60, 205), -1, cv2.LINE_AA)
            _text(img, line, x0 + 50, y, 0.82, INK, 1, x1 - x0 - 70)


def _wrap(text, n=34):
    out, cur = [], ""
    for w in text.split():
        if cur and len(cur) + len(w) + 1 > n:
            out.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    return out + [cur]


def build_boards(story, raw, facts):
    """Attach a board to each scene. Numbers on a board must appear in the news facts."""
    known = set(re.findall(r"\d+(?:\.\d+)?", facts.replace(",", "")))
    n = len(story["scenes"])
    for i, sc in enumerate(story["scenes"]):
        rs = raw[i] if i < len(raw) else {}
        b = rs.get("board") if isinstance(rs.get("board"), dict) else {}
        text = (sc.get("narration") or "").lower()
        kind = str(b.get("type", "")).lower()
        lines = [str(x).strip()[:40] for x in (b.get("lines") or []) if str(x).strip()]
        lines = [x for x in lines if set(re.findall(r"\d+(?:\.\d+)?", x.replace(",", ""))) <= known]
        chart_words = re.search(r"\b(stocks?|shares?|price|market|index|nasdaq|dow|rally|selloff|yields?)\b", text)
        if kind == "candles" or (not lines and chart_words and i % 2 == 1):
            trend = b.get("trend") or ("down" if re.search(r"\b(fell|fall|drop|sank|slid|down|loss)", text)
                                       else "up" if re.search(r"\b(rose|rise|jump|gain|surge|up|rally)", text) else "flat")
            sc["board"] = {"type": "candles", "trend": trend, "title": str(b.get("title") or "How the price moves"), "seed": i + 3}
        elif lines:
            sc["board"] = {"type": "facts", "title": str(b.get("title") or "The news"), "lines": lines}
        elif i in (1, 2) and sc.get("caption"):
            sc["board"] = {"type": "facts", "title": "The news", "lines": _wrap(sc["caption"])[:3]}
        else:
            sc["board"] = None
        sc["crowd"] = False
        # free every second narrator scene from the villager, so the animal mascot gets to act
        if i % 2 == 0 and sc.get("speaker") != "mei" and sc.get("companion") != "scammer":
            sc["companion"] = "none"
        if i == n - 1:
            sc["board"] = None
    rotate = ["village", "market", "festival", "tea_room", "harbour", "bank_hall"]
    last, run = None, 0
    for i, sc in enumerate(story["scenes"]):
        kind = pick_set(sc)
        run = run + 1 if kind == last else 1
        last = kind
        if run > 2:  # never the same place three scenes in a row
            kind = next(k for k in rotate[i % len(rotate):] + rotate if k != last)
            last, run = kind, 1
        sc["set"] = kind
    return story


# ------------------------------------------------------------------ story-based painted sets
SETS = {
    "night_alley": r"\b(scam|fraud|phishing|fake|steal|stolen|hack|password|code|impersonat)",
    "bank_hall": r"\b(bank|loan|mortgage|credit|interest|rate|fed|federal|debt|apr)",
    "tea_room": r"\b(budget|sav\w+|retire\w*|401|paycheck|rent|subscription|fees?|household|family)",
    "harbour": r"\b(oil|trade|tariff|ship\w*|export|import|supply|global|china)",
    "festival": r"\b(ipo|listing|debut|public offering|launch|first day|record)",
    "market": r"\b(price|shop\w*|store|retail|food|inflation|sales|company|earnings|revenue)",
}


def pick_set(sc):
    blob = " ".join([sc.get("narration", ""), sc.get("caption", ""), sc.get("stock_query", "")]).lower()
    scores = {k: len(re.findall(v, blob)) for k, v in SETS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] else "village"


class VillageScene:
    """Painted background chosen from what the scene says: village, market, bank hall, tea room, harbour, night alley, festival."""

    def __init__(self, sc, seed, w, h):
        self.w, self.h = w, h
        self.style = CAST.get("style", "japanese")
        self.cn = self.style == "chinese"
        self.kind = sc.get("set") or pick_set(sc)
        self.night = self.kind == "night_alley" or sc.get("music") == "tense"
        self.rng = random.Random(CAST.get("episode", 0) * 37 + sum(map(ord, self.kind)))
        self.u = w / 936.0
        self.lanterns, self.smoke, self.water, self.walkers = [], [], None, []
        self.base = np.zeros((h, w, 3), np.uint8)
        getattr(self, "_" + self.kind)()
        self.clutter()
        self._finish()
        self.dust = [(self.rng.random() * w, self.rng.random() * h, self.rng.random() * 6) for _ in range(30)]
        self._wc = {}

    # ---- brushes (coordinates are shares of width / height)
    def P(self, x, y):
        return (int(x * self.w), int(y * self.h))

    def vgrad(self, y0, y1, top, bot):
        a, b = int(y0 * self.h), int(y1 * self.h)
        f = np.linspace(0, 1, b - a, dtype=np.float32)[:, None, None]
        self.base[a:b] = (np.array(top, np.float32) * (1 - f) + np.array(bot, np.float32) * f).astype(np.uint8)

    def poly(self, pts, col, line=True, th=2):
        p = np.array([self.P(*q) for q in pts], np.int32)
        cv2.fillPoly(self.base, [p], col, cv2.LINE_AA)
        if line:
            cv2.polylines(self.base, [p], True, _tone(col, .45), max(1, int(th * self.u)), cv2.LINE_AA)

    def rect(self, x0, y0, x1, y1, col, line=True):
        self.poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], col, line)

    def seg(self, a, b, col, th):
        cv2.line(self.base, self.P(*a), self.P(*b), col, max(1, int(th * self.u)), cv2.LINE_AA)

    def dot(self, x, y, r, col):
        cv2.circle(self.base, self.P(x, y), max(1, int(r * self.u)), col, -1, cv2.LINE_AA)

    def light(self, x, y, r, col, a):
        cx, cy = self.P(x, y)
        r = int(r * self.w)
        x0, y0, x1, y1 = max(0, cx - r), max(0, cy - r), min(self.w, cx + r), min(self.h, cy + r)
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        al = np.clip(1 - ((xx - cx) ** 2 + (yy - cy) ** 2) / (r * r), 0, 1)[..., None] ** 2 * a
        roi = self.base[y0:y1, x0:x1]
        roi[:] = np.clip(roi + np.array(col, np.float32) * al, 0, 255).astype(np.uint8)

    def grain(self, x0, y0, x1, y1, col, n):
        for _ in range(n):
            x, y = self.rng.uniform(x0, x1), self.rng.uniform(y0, y1)
            self.seg((x, y), (x + self.rng.uniform(.008, .03), y + self.rng.uniform(-.001, .001)), _tone(col, self.rng.choice([.82, 1.12])), 1.4)

    def roof(self, cx, y, half, rise, col):
        cn = self.cn
        up = rise * (.42 if cn else .2)
        out = [(cx - half * 1.2, y - up), (cx - half, y + rise * .06), (cx - half * .5, y + rise * .13), (cx, y + rise * .15),
               (cx + half * .5, y + rise * .13), (cx + half, y + rise * .06), (cx + half * 1.2, y - up),
               (cx + half * .74, y - rise * .48), (cx + half * .5, y - rise), (cx - half * .5, y - rise), (cx - half * .74, y - rise * .48)]
        self.poly(out, col, True, 2.5)
        rows, cols = 6, 17
        for r in range(rows):
            f = (r + .5) / rows
            yy = y - rise + rise * 1.05 * f
            hw = half * (.5 + .48 * f)
            for i in range(cols):
                x = cx - hw + 2 * hw * (i + .5 * (r % 2)) / cols
                c = self.P(x, yy)
                ax = (max(2, int(hw * self.w / cols)), max(2, int(rise * self.h / rows * .5)))
                cv2.ellipse(self.base, c, ax, 0, 0, 180, _tone(col, .6), max(1, int(1.6 * self.u)), cv2.LINE_AA)
                cv2.ellipse(self.base, (c[0], c[1] - 2), ax, 0, 20, 90, _tone(col, 1.25), 1, cv2.LINE_AA)
        self.seg((cx - half * .52, y - rise), (cx + half * .52, y - rise), _tone(col, .5), 9)
        for s in (-1, 1):
            self.dot(cx + s * half * .53, y - rise - .002, 7, _tone(col, .7))

    def window(self, x0, y0, x1, y1, wood, lit=(150, 215, 250)):
        self.rect(x0 - .006, y0 - .004, x1 + .006, y1 + .004, wood)
        self.rect(x0, y0, x1, y1, lit, False)
        self.light((x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * .9, (30, 80, 110), .5 if self.night else .2)
        for i in range(1, 4):
            x = x0 + (x1 - x0) * i / 4
            self.seg((x, y0), (x, y1), wood, 2.2)
        for f in (.34, .67):
            y = y0 + (y1 - y0) * f
            self.seg((x0, y), (x1, y), wood, 2.2)

    def lantern(self, x, y, r):
        self.lanterns.append((x * self.w, y * self.h, r * self.u, self.rng.random() * 6))

    def house(self, cx, y, k):
        wd, ht = .12 * k, .085 * k
        wall = self.rng.choice([(206, 228, 240), (188, 214, 232), (220, 232, 236), (150, 192, 220)])
        wood = (48, 48, 150) if self.cn else (46, 70, 108)
        roof = self.rng.choice([(82, 70, 64), (96, 102, 78), (66, 60, 72), (60, 66, 110)])
        self.rect(cx - wd, y - ht, cx + wd, y, wall)
        self.grain(cx - wd, y - ht, cx + wd, y, wall, 30)
        for f in (-1, -.36, .36, 1):
            self.rect(cx + f * wd - .006 * k, y - ht, cx + f * wd + .006 * k, y, wood, False)
        self.rect(cx - wd, y - ht * .2, cx + wd, y - ht * .14, wood, False)
        self.rect(cx - wd * .3, y - ht * .72, cx + wd * .3, y, (44, 52, 72))
        cloth = self.rng.choice([(60, 55, 185), (130, 72, 44), (80, 110, 60)])
        for i in range(4):
            x = cx - wd * .3 + i * wd * .15
            self.poly([(x, y - ht * .74), (x + wd * .14, y - ht * .74), (x + wd * .135, y - ht * .46), (x + wd * .07, y - ht * .43), (x + .002, y - ht * .46)], cloth)
        for f in (-.68, .68):
            self.window(cx + wd * f - wd * .2, y - ht * .7, cx + wd * f + wd * .2, y - ht * .3, wood)
        self.roof(cx, y - ht, wd * 1.02, ht * .55, roof)
        self.rect(cx - wd * .62, y - ht * 1.95, cx + wd * .62, y - ht * 1.53, wall)
        for f in (-.3, .3):
            self.window(cx + wd * f - wd * .17, y - ht * 1.85, cx + wd * f + wd * .17, y - ht * 1.62, wood)
        self.roof(cx, y - ht * 1.94, wd * .72, ht * .42, roof)
        for f in (-.45, .45):
            self.lantern(cx + wd * f, y - ht * .93, 12 * k)
        if 0 < cx < 1 and self.rng.random() < .45 and not self.night:
            self.smoke.append((cx + wd * .4, y - ht * 2.35, self.rng.random()))

    def sky(self, night=False):
        if night:
            self.vgrad(0, .66, (62, 32, 22), (128, 90, 82))
            for _ in range(130):
                self.dot(self.rng.random(), self.rng.uniform(0, .4), self.rng.uniform(.8, 2.2), (235, 235, 245))
            self.light(.76, .24, .34, (80, 90, 100), .9)
            self.dot(.76, .24, 50, (222, 240, 248))
            for dx, dy, r in ((-14, -6, 12), (12, 10, 9), (6, -18, 7)):
                self.dot(.76 + dx / 936, .24 + dy / 1664, r, (196, 220, 232))
        else:
            self.vgrad(0, .66, (226, 176, 118) if not self.cn else (214, 188, 140), (182, 218, 252))
            self.light(.7, .34, .55, (20, 80, 130), .8)
            self.dot(.7, .34, 46, (190, 236, 255))
        soft = self.base.copy()
        for _ in range(9):
            cx, cy = self.rng.random(), self.rng.uniform(.12, .42)
            for _i in range(14):
                cv2.ellipse(soft, self.P(cx + self.rng.gauss(0, .07), cy + self.rng.gauss(0, .008)), (int(self.rng.uniform(30, 90) * self.u), int(self.rng.uniform(8, 22) * self.u)),
                            0, 0, 360, (150, 112, 108) if night else (238, 242, 252), -1, cv2.LINE_AA)
        soft = cv2.GaussianBlur(soft, (0, 0), 7 * self.u)
        cv2.addWeighted(soft, .6, self.base, .4, 0, self.base)

    def mountains(self, night=False):
        for i, (base, col) in enumerate(((.50, (188, 164, 150)), (.545, (150, 138, 112)), (.59, (112, 124, 90)))):
            if night:
                col = _tone(col, .5)
            pts = [(0, .75)]
            x, ph = -.05, self.rng.random() * 9
            while x <= 1.07:
                pts.append((x, base - abs(math.sin(x * (5 + i * 2) + ph)) * (.11 - i * .025) - self.rng.uniform(0, .012)))
                x += .03
            self.poly(pts + [(1.05, .75)], col, False)
            for q in pts[1:-1]:
                for _ in range(3 + i * 3):
                    px, py = q[0] + self.rng.uniform(-.02, .02), q[1] + self.rng.uniform(.012, .08)
                    self.poly([(px - .007, py), (px, py - .016), (px + .007, py)], _tone(col, self.rng.uniform(.74, .9)), False)
            mist = self.base.copy()
            cv2.rectangle(mist, self.P(0, base - .015), self.P(1, base + .02), _tone(col, 1.5), -1)
            mist = cv2.GaussianBlur(mist, (0, 0), 24 * self.u)
            cv2.addWeighted(mist, .4, self.base, .6, 0, self.base)

    def pagoda(self, cx, y, k):
        for i in range(5):
            half = (.10 - i * .013) * k
            yy = y - i * .048 * k
            self.rect(cx - half * .6, yy - .034 * k, cx + half * .6, yy, (168, 196, 226))
            self.window(cx - half * .2, yy - .027 * k, cx + half * .2, yy - .006 * k, (50, 50, 140))
            self.roof(cx, yy - .03 * k, half, .022 * k, (62, 66, 150) if self.cn else (86, 74, 68))
        self.seg((cx, y - .26 * k), (cx, y - .30 * k), (60, 150, 210), 6)
        for j in range(4):
            self.dot(cx, y - (.265 + j * .009) * k, 7 - j, (80, 185, 240))

    def tree(self, x, y, k, blossom=True):
        trunk = (52, 68, 98)
        self.poly([(x - .022 * k, y), (x - .008 * k, y - .07 * k), (x - .016 * k, y - .13 * k), (x + .004 * k, y - .12 * k), (x + .012 * k, y - .06 * k), (x + .026 * k, y)], trunk)
        for dx, dy in ((-.07, -.17), (.06, -.18), (0, -.21)):
            self.seg((x, y - .09 * k), (x + dx * k, y + dy * k), trunk, 9 * k)
        cols = [(178, 150, 232), (198, 176, 248), (220, 205, 253), (240, 232, 255)] if blossom else [(48, 96, 56), (66, 124, 72), (88, 150, 90), (112, 174, 116)]
        for i, col in enumerate(cols):
            for _ in range(150 - i * 25):
                px = x + self.rng.gauss(-.008 * i, .048) * k
                py = y - (.185 + .011 * i) * k + self.rng.gauss(0, .024) * k
                cv2.ellipse(self.base, self.P(px, py), (max(2, int(self.rng.uniform(5, 11) * self.u * k)), max(2, int(self.rng.uniform(3, 7) * self.u * k))),
                            self.rng.uniform(0, 180), 0, 360, col, -1, cv2.LINE_AA)

    def paving(self, y0, col, cols=9):
        """Stone floor in perspective."""
        self.vgrad(y0, 1.0, _tone(col, .86), col)
        y, step = y0, .006
        row = 0
        while y < 1.0:
            sc = .25 + (y - y0) / (1 - y0) * 1.1
            wd = 1.0 / cols * sc * 1.5
            x = -.1 + (row % 2) * wd / 2 + self.rng.uniform(-.01, .01)
            while x < 1.1:
                shade = self.rng.uniform(.9, 1.1)
                g = .0018
                self.poly([(x + g, y + g), (x + wd * .5, y), (x + wd - g, y + g), (x + wd - g, y + step - g), (x + wd * .5, y + step), (x + g, y + step - g)],
                          _tone(col, shade), True, 1)
                x += wd
            y += step
            step *= 1.17
            row += 1

    def townsfolk(self, y, size, n=3):
        for i in range(n):
            self.walkers.append((self.rng.random(), self.rng.choice([-1, 1]) * self.rng.uniform(.018, .034),
                                 make_character(self.rng, self.rng.random() < .5), y + .008 * i, size))

    # ---- sets
    def _village(self):
        self.sky()
        self.mountains()
        self.pagoda(self.rng.choice([.2, .8]), .63, 1.0)
        self.paving(.64, (146, 176, 196))
        for x in (.12, .38, .64, .9):
            self.house(x + self.rng.uniform(-.02, .02), .665, .72)
        self.house(.03, .76, 1.22)
        self.house(.98, .76, 1.22)
        self.tree(.22, .755, .95, not self.cn)
        self.tree(.80, .752, .85, True)
        self.townsfolk(.69, .062)

    def stall(self, cx, y, k, cloth):
        wd = .15 * k
        for f in (-1, 1):
            self.rect(cx + f * wd - .006, y - .14 * k, cx + f * wd + .006, y, (50, 78, 116))
        for i in range(8):
            x = cx - wd * 1.15 + i * wd * 2.3 / 8
            col = cloth if i % 2 == 0 else (222, 236, 244)
            d = wd * 2.3 / 8
            self.poly([(cx - wd * .85 + i * wd * 1.7 / 8, y - .175 * k), (cx - wd * .85 + (i + 1) * wd * 1.7 / 8, y - .175 * k),
                       (x + d, y - .128 * k), (x + d * .5, y - .116 * k), (x, y - .128 * k)], col)
        self.rect(cx - wd, y - .05 * k, cx + wd, y, (76, 116, 160))
        self.grain(cx - wd, y - .05 * k, cx + wd, y, (76, 116, 160), 40)
        for j, col in enumerate(((50, 120, 235), (60, 70, 200), (70, 170, 100), (80, 195, 240))):
            bx = cx - wd * .75 + j * wd * .5
            for r in range(3):
                for i in range(4 - r):
                    self.dot(bx - .018 * k + i * .012 * k + r * .006 * k, y - (.058 + r * .008) * k, 7 * k, col)
                    self.dot(bx - .020 * k + i * .012 * k + r * .006 * k, y - (.060 + r * .008) * k, 2 * k, _tone(col, 1.5))
            self.poly([(bx - .03 * k, y - .052 * k), (bx + .03 * k, y - .052 * k), (bx + .022 * k, y - .03 * k), (bx - .022 * k, y - .03 * k)], (80, 140, 190))
        self.lantern(cx - wd * .8, y - .11 * k, 13 * k)
        self.lantern(cx + wd * .8, y - .11 * k, 13 * k)

    def _market(self):
        self.sky()
        self.mountains()
        self.paving(.64, (140, 170, 192))
        for x in (.1, .37, .63, .9):
            self.house(x, .655, .76)
        self.stall(.14, .752, 1.05, (55, 60, 190))
        self.stall(.86, .752, 1.05, (140, 100, 40))
        self.stall(.5, .69, .62, (70, 130, 70))
        self.townsfolk(.715, .07, 4)

    def _night_alley(self):
        self.sky(True)
        self.mountains(True)
        self.paving(.64, (110, 100, 100))
        for x, k, y in ((.33, .68, .655), (.67, .68, .655), (.08, 1.0, .72), (.92, 1.0, .72), (-.03, 1.35, .80), (1.03, 1.35, .80)):
            self.house(x, y, k)
        for x in (.3, .5, .7):
            self.light(x, .82 + .03 * (x == .5), .13, (30, 90, 160), .55)

    def _festival(self):
        self.sky()
        self.mountains()
        self.pagoda(.5, .625, .9)
        self.paving(.64, (150, 178, 200))
        for i in range(8):
            y = .63 + i * .007
            self.rect(.30 - i * .012, y, .70 + i * .012, y + .007, (176, 196, 210))
        red = (48, 56, 200)
        for f in (.26, .74):
            self.rect(f - .022, .43, f + .022, .735, red)
            self.seg((f - .009, .44), (f - .009, .73), _tone(red, 1.3), 4)
            self.rect(f - .032, .72, f + .032, .74, (60, 60, 70))
        self.rect(.2, .47, .8, .488, red)
        self.poly([(.13, .405), (.3, .422), (.5, .427), (.7, .422), (.87, .405), (.83, .448), (.17, .448)], (58, 48, 62))
        self.rect(.47, .448, .53, .47, (70, 180, 236))
        for y0, sag in ((.40, .05), (.485, .035)):
            pts = [(x, y0 + sag * math.sin(math.pi * x)) for x in np.linspace(0, 1, 11)]
            for a, b in zip(pts, pts[1:]):
                self.seg(a, b, (50, 50, 60), 2.5)
            for x, y in pts[1:-1]:
                self.lantern(x, y, 14)
        for x in (.05, .95):
            self.tree(x, .76, 1.15, True)
        self.stall(.09, .73, .8, (140, 100, 40))
        self.stall(.91, .73, .8, (55, 60, 190))
        self.townsfolk(.70, .064, 4)

    def _harbour(self):
        self.sky()
        self.mountains()
        for x in (.1, .26, .76, .92):
            self.house(x, .628, .46)
        self.pagoda(.6, .628, .55)
        self.vgrad(.628, .80, (188, 160, 120), (130, 98, 62))
        self.water = (.64, .755)
        for cx, y, k in ((.3, .685, 1.0), (.72, .66, .65)):
            self.seg((cx, y), (cx, y - .20 * k), (46, 66, 100), 8 * k)
            sail = [(cx + .008, y - .19 * k), (cx + .12 * k, y - .12 * k), (cx + .14 * k, y - .04 * k), (cx + .01, y - .035 * k)]
            self.poly(sail, (190, 222, 240))
            for f in (.16, .13, .10, .07):
                self.seg((cx + .008, y - f * k), (cx + .13 * k, y - (f - .045) * k), (120, 160, 190), 2)
            self.poly([(cx - .14 * k, y - .025 * k), (cx + .17 * k, y - .03 * k), (cx + .11 * k, y + .025 * k), (cx - .09 * k, y + .025 * k)], (52, 78, 120))
            self.seg((cx - .13 * k, y - .012 * k), (cx + .15 * k, y - .016 * k), (80, 185, 235), 4)
            self.light(cx, y + .045 * k, .12 * k, (30, 50, 70), .4)
        self.rect(0, .762, 1, 1, (84, 122, 164))
        x = 0.0
        while x < 1:
            col = _tone((84, 122, 164), self.rng.uniform(.88, 1.12))
            self.poly([(.5 + (x - .5) * .7, .762), (.5 + (x + .07 - .5) * .7, .762), (.5 + (x + .07 - .5) * 1.7, 1), (.5 + (x - .5) * 1.7, 1)], col)
            x += .07
        self.grain(0, .77, 1, .99, (84, 122, 164), 220)
        for x in (.02, .2, .8, .98):
            self.rect(x - .014, .715, x + .014, .775, (56, 84, 122))
            self.dot(x, .715, 14, (90, 130, 172))

    def _interior(self, wall, wood, floor):
        self.vgrad(0, .66, _tone(wall, .8), wall)
        self.grain(0, .1, 1, .65, wall, 260)
        self.vgrad(.66, 1.0, _tone(floor, .75), floor)
        for x in np.linspace(-.6, 1.6, 17):
            self.seg((.5 + (x - .5) * .45, .66), (.5 + (x - .5) * 1.9, 1.0), _tone(floor, .66), 3)
        self.grain(0, .67, 1, .99, floor, 300)
        for y in (.05, .275):
            self.rect(0, y, 1, y + .022, wood)
            self.grain(0, y, 1, y + .02, wood, 50)
        for x in (.0, .25, .75, 1.0):
            self.rect(x - .022, 0, x + .022, .662, wood)
            self.seg((x - .008, 0), (x - .008, .66), _tone(wood, 1.25), 3)
        self.rect(0, .648, 1, .668, _tone(wood, .8))

    def _bank_hall(self):
        wood = (44, 66, 108) if not self.cn else (40, 44, 130)
        self._interior((172, 204, 224), wood, (78, 118, 164))
        for f in (.13, .87):
            self.window(f - .085, .09, f + .085, .25, wood, (235, 226, 196))
            self.light(f, .27, .26, (40, 80, 100), .5)
        for x0 in (.035, .785):  # ledger shelves
            self.rect(x0, .33, x0 + .18, .63, (38, 54, 86))
            for r in range(5):
                y = .385 + r * .058
                x = x0 + .008
                while x < x0 + .165:
                    bw = self.rng.uniform(.010, .02)
                    col = self.rng.choice([(60, 60, 170), (130, 88, 50), (80, 120, 70), (170, 205, 225), (70, 140, 200)])
                    top = y - self.rng.uniform(.032, .044)
                    self.rect(x, top, x + bw, y, col)
                    self.seg((x + .002, top + .009), (x + bw - .002, top + .009), (90, 200, 240), 2)
                    x += bw + .003
                self.rect(x0, y, x0 + .18, y + .008, (60, 92, 138))
        self.rect(.27, .545, .73, .66, (58, 90, 140))
        self.rect(.255, .532, .745, .552, (88, 132, 188))
        for i in range(4):
            self.rect(.29 + i * .111, .568, .378 + i * .111, .645, (46, 72, 116))
            self.dot(.334 + i * .111, .606, 12, (80, 185, 232))
        for x in np.linspace(.31, .69, 12):
            self.seg((x, .45), (x, .53), (70, 150, 200), 4)
        self.rect(.30, .443, .70, .456, (70, 150, 200))
        for x in (.34, .66):
            for j in range(6):
                cv2.ellipse(self.base, self.P(x, .528 - j * .006), (int(22 * self.u), int(8 * self.u)), 0, 0, 360, (70, 190, 245), -1, cv2.LINE_AA)
                cv2.ellipse(self.base, self.P(x, .528 - j * .006), (int(22 * self.u), int(8 * self.u)), 0, 0, 360, (30, 100, 160), 1, cv2.LINE_AA)
        for x in (.33, .67):
            self.lantern(x, .325, 22)

    def _tea_room(self):
        wood = (52, 82, 120) if not self.cn else (40, 48, 124)
        self._interior((188, 214, 228), wood, (104, 172, 180) if not self.cn else (76, 116, 168))
        self.vgrad(.31, .645, (232, 204, 156), (196, 232, 246))  # garden through the open doors
        keep = self.base[int(.31 * self.h):int(.645 * self.h), int(.273 * self.w):int(.727 * self.w)].copy()
        self._interior((188, 214, 228), wood, (104, 172, 180) if not self.cn else (76, 116, 168))
        self.base[int(.31 * self.h):int(.645 * self.h), int(.273 * self.w):int(.727 * self.w)] = keep
        for base, col in ((.56, (168, 160, 132)), (.59, (112, 148, 104))):
            self.poly([(.273, .645), (.273, base)] + [(x, base - abs(math.sin(x * 11)) * .045) for x in np.linspace(.29, .71, 14)] + [(.727, base), (.727, .645)], col, False)
        self.rect(.273, .60, .727, .645, (98, 150, 116), False)
        self.pagoda(.58, .585, .42)
        self.tree(.34, .64, .9, True)
        for _ in range(26):
            self.dot(self.rng.uniform(.3, .7), self.rng.uniform(.62, .642), self.rng.uniform(5, 14), (126, 140, 146))
        for x0 in (.04, .80):  # paper screens
            self.window(x0, .31, x0 + .16, .62, wood, (210, 234, 244))
        self.rect(.855, .34, .905, .55, (220, 238, 246))
        for i, y in enumerate(np.linspace(.37, .51, 6)):
            self.seg((.868 + .012 * (i % 2), y), (.892 - .008 * (i % 3), y + .012), (40, 36, 46), 5)
        self.rect(.855, .332, .905, .342, (46, 60, 150))
        for x in (.27, .73):
            self.rect(x - .012, .30, x + .012, .655, wood)
        self.lantern(.30, .31, 24)
        self.lantern(.70, .31, 24)

    def jar(self, x, y, k, col):
        c = self.P(x, y)
        r = int(34 * k * self.u)
        cv2.ellipse(self.base, c, (r, int(r * 1.15)), 0, 0, 360, col, -1, cv2.LINE_AA)
        cv2.ellipse(self.base, (c[0] - r // 3, c[1] - r // 3), (r // 5, r // 2), 20, 0, 360, _tone(col, 1.4), -1, cv2.LINE_AA)
        cv2.ellipse(self.base, (c[0], c[1] - int(r * 1.1)), (int(r * .6), int(r * .2)), 0, 0, 360, _tone(col, .6), -1, cv2.LINE_AA)
        cv2.ellipse(self.base, c, (r, int(r * 1.15)), 0, 0, 360, _tone(col, .45), 2, cv2.LINE_AA)

    def crate(self, x, y, k):
        wd, ht = .05 * k, .034 * k
        self.rect(x - wd, y - ht, x + wd, y, (80, 126, 172))
        for f in (.3, .65):
            self.seg((x - wd, y - ht * f), (x + wd, y - ht * f), (52, 84, 122), 3)
        self.seg((x - wd, y), (x + wd, y - ht), (60, 98, 140), 6 * k)

    def clutter(self):
        if self.kind in ("village", "market", "night_alley", "festival", "harbour"):
            y = .80 if self.kind == "harbour" else .785
            self.crate(.04, y, 1.1)
            self.crate(.06, y - .037, .8)
            self.jar(.95, y - .018, 1.0, (66, 92, 140))
            self.jar(.885, y - .004, .7, (110, 120, 90))
        else:
            for x, k in ((.06, 1.3), (.94, 1.1)):
                self.jar(x, .725, k, (160, 120, 90))
                for i in range(14):
                    self.seg((x, .70), (x + self.rng.uniform(-.06, .06), self.rng.uniform(.60, .66)), (70, 120, 76), 3)
                    self.dot(x + self.rng.uniform(-.055, .055), self.rng.uniform(.60, .665), 9, self.rng.choice([(90, 150, 90), (180, 160, 240)]))

    def life(self, out, pt, t):
        for x, y, ph in self.smoke:
            for i in range(4):
                q = (t * .22 + i / 4 + ph) % 1
                c = pt(x * self.w + (18 * q + 7 * math.sin(q * 7)) * self.u, y * self.h - 95 * q * self.u)
                r = int(5 + 11 * q)
                x0, y0 = max(0, c[0] - r), max(0, c[1] - r)
                roi = out[y0:c[1] + r, x0:c[0] + r]
                if roi.size:
                    m = np.zeros(roi.shape[:2], np.uint8)
                    cv2.circle(m, (c[0] - x0, c[1] - y0), r, 255, -1, cv2.LINE_AA)
                    al = cv2.GaussianBlur(m, (0, 0), 3).astype(np.float32)[..., None] / 255 * .55 * (1 - q)
                    roi[:] = (roi * (1 - al) + 232 * al).astype(np.uint8)
        if self.kind not in ("bank_hall", "tea_room", "night_alley"):
            for i in range(4):
                x = ((t * .035 + i * .06) % 1.3 - .1) * out.shape[1]
                y = out.shape[0] * (.17 + .025 * (i % 3)) + 7 * math.sin(t * 2 + i)
                flap = 8 * math.sin(t * 9 + i * 2)
                wing = np.array([(x - 13, y - flap), (x - 5, y - 2 - flap * .3), (x, y + 2), (x + 5, y - 2 - flap * .3), (x + 13, y - flap)], np.int32)
                cv2.polylines(out, [wing], False, (70, 56, 60), 2, cv2.LINE_AA)

    def _finish(self):
        img = self.base
        sharp = img[int(.66 * self.h):].copy()
        blur = cv2.GaussianBlur(img, (0, 0), 1.6 * self.u)  # depth of field: far things soft
        img[:] = blur
        a, b = int(.62 * self.h), int(.66 * self.h)
        img[b:] = sharp
        noise = np.random.default_rng(5).normal(0, 3.2, (self.h // 2, self.w // 2)).astype(np.float32)
        noise = cv2.resize(noise, (self.w, self.h))[..., None]
        yy, xx = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        vig = 1 - .26 * np.clip(((xx / self.w - .5) * 1.7) ** 2 + ((yy / self.h - .55) * 1.4) ** 2 - .15, 0, 1)
        self.base = np.clip(img.astype(np.float32) * vig[..., None] + noise, 0, 255).astype(np.uint8)

    def still(self):
        return self.base.copy()

    def frame(self, move, u, t, shake, W_, H_, boost):
        s, fx, fy, rot, _e, _s0 = boost.camera_params(move, u)
        s = max(1.0, min(1.3, 1.08 + (s - 1.0) * 0.45))
        vw, vh = min(W_ * s, self.w), min(H_ * s, self.h)
        cx = vw / 2 + (0.5 + (fx - 0.5) * 0.6) * (self.w - vw) + 2 * math.sin(t)
        cy = vh / 2 + (0.5 + (fy - 0.5) * 0.4) * (self.h - vh)
        kx, ky = W_ / vw, H_ / vh
        M = np.array([[kx, 0, W_ / 2 - kx * cx], [0, ky, H_ / 2 - ky * cy]], np.float32)
        out = cv2.warpAffine(self.base, M, (W_, H_), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        pt = lambda x, y: (int(kx * x + M[0, 2]), int(ky * y + M[1, 2]))
        over = out.copy()
        if self.water:
            y0, y1 = self.water
            for j in range(70):
                x = (j * 137 + t * (20 + j % 5 * 6)) % self.w
                y = self.h * (y0 + (y1 - y0) * ((j * 0.618) % 1))
                cv2.line(over, pt(x, y), pt(x + 16 + 12 * math.sin(t * 2 + j), y), (250, 240, 220), 2, cv2.LINE_AA)
        for x, y, r, ph in self.lanterns:
            a = math.sin(t * 1.8 + ph) * .22
            top, c = pt(x, y), pt(x + math.sin(a) * r * 2.3, y + math.cos(a) * r * 2.3)
            R = max(3, int(r * kx))
            cv2.line(over, top, c, (40, 40, 48), 2, cv2.LINE_AA)
            cv2.circle(over, c, int(R * 2.1), (90, 170, 250), -1, cv2.LINE_AA)
        glow = cv2.GaussianBlur(over, (0, 0), 8)
        cv2.addWeighted(glow, .28 if not self.night else .45, out, .72 if not self.night else .55, 0, out)
        for x, y, r, ph in self.lanterns:
            a = math.sin(t * 1.8 + ph) * .22
            top, c = pt(x, y), pt(x + math.sin(a) * r * 2.3, y + math.cos(a) * r * 2.3)
            R = max(3, int(r * kx))
            cv2.line(out, top, c, (40, 40, 48), 1, cv2.LINE_AA)
            cv2.ellipse(out, c, (int(R * .86), R), 0, 0, 360, (46, 62, 214), -1, cv2.LINE_AA)
            cv2.ellipse(out, (c[0] - R // 5, c[1]), (int(R * .48), int(R * .82)), 0, 0, 360, (66, 112, 245), -1, cv2.LINE_AA)
            cv2.ellipse(out, c, (int(R * .42), R), 0, 0, 360, (36, 44, 160), 1, cv2.LINE_AA)
            for dy in (-R, R):
                cv2.rectangle(out, (c[0] - R // 2, c[1] + dy - 2), (c[0] + R // 2, c[1] + dy + 2), (60, 150, 215), -1)
            cv2.line(out, (c[0], c[1] + R), (c[0] + int(3 * math.sin(t * 3 + ph)), c[1] + int(R * 1.8)), (70, 180, 240), 2, cv2.LINE_AA)
        for i, (x0, sp, ch, y, size) in enumerate(self.walkers):
            key = (i, int(t * 8) % 8)
            if key not in self._wc:
                col, al = puppet(ch, "happy", "none", key[1] * math.pi / 32, walking=True, height=self.h * size, flip=sp < 0)
                self._wc[key] = (cv2.addWeighted(col, .84, np.full_like(col, (200, 200, 210)), .16, 0), al)
            col, al = self._wc[key]
            px, py = pt(((x0 + sp * t) % 1.2 - .1) * self.w, self.h * y)
            paste(out, col, al, px, py)
        self.life(out, pt, t)
        indoor = self.kind in ("bank_hall", "tea_room")
        for j, (x, y, ph) in enumerate(self.dust):
            q = pt((x + (8 if indoor else 30) * t + 20 * math.sin(t + ph)) % self.w, (y + (-10 if indoor or self.night else 42) * t) % self.h)
            if indoor or self.night:
                cv2.circle(out, q, 2, (170, 230, 255), -1, cv2.LINE_AA)
            elif self.kind != "harbour":
                cv2.ellipse(out, q, (6, 3), int(ph * 60 + t * 90) % 360, 0, 360, (96, 170, 120) if self.cn and j % 2 else (206, 188, 250), -1, cv2.LINE_AA)
        return out


# ------------------------------------------------------------------ news first
NEWS_RULES = (
    "\nCHANNEL RULES (mandatory):\n"
    "- The video is ABOUT THE REAL NEWS. No fables, no old tales, no animal parables, no riddles about unrelated things.\n"
    "- Every scene must mention or directly explain a fact, name, number or consequence from the supplied facts.\n"
    "- Cover the core: WHO did WHAT, WHEN, HOW MUCH (only if supplied), WHY, who is affected, what happens next.\n"
    "- Never invent figures, dates or quotes. Use your own words. Name the source once. No buy or sell advice.\n"
    "- $hero is a storyteller, not an adviser. Mei asks what the viewer is thinking in about one scene in three; set 'speaker' to haru or mei.\n"
    "- EVERY scene object also has \"board\": {\"type\":\"facts\"|\"candles\"|\"none\",\"title\":\"max 22 chars\","
    "\"lines\":[up to 3 short key facts, max 32 chars each],\"trend\":\"up\"|\"down\"|\"flat\"}. Use facts for names and numbers, "
    "candles only when the scene is about a price or market move.\n"
)
NEWS_SPINES = [
    ("HEADLINE", "For about $seconds seconds: 1 the most surprising fact from the news; 2 exactly what happened (who, what, when); "
                 "3 the key numbers or terms; 4 why it happened; 5 who it affects; 6 what is still unknown; 7 one thing to check and a question."),
    ("QA", "For about $seconds seconds: Mei asks five sharp questions about THIS news (what happened, how big, why, so what for me, what next) "
           "and $hero answers each with supplied facts. Open with the biggest fact and end with one thing to check."),
    ("MYTH", "For about $seconds seconds: state what the headline makes people think, then test it against the supplied facts one by one, "
             "explain the mechanism in plain words, and end with what is true, what is unknown and one thing to check."),
]


def article_text(sources, limit=2200):
    """Best effort: read the first source page that opens. Returns '' if none does."""
    for src in sources or []:
        url = src.get("url", "")
        if not url or "news.google.com" in url:
            continue
        try:
            r = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            body = re.sub(r"(?is)<(script|style|nav|footer|aside)\b.*?</\1>", " ", r.text)
            paras = [html.unescape(re.sub(r"<[^>]+>", "", p)).strip() for p in re.findall(r"(?is)<p\b[^>]*>(.*?)</p>", body)]
            text = " ".join(p for p in paras if len(p) > 60)
            if len(text) > 300:
                return text[:limit]
        except Exception:  # noqa: BLE001
            continue
    return ""


def coverage(story, brief):
    keys = {w for w in re.findall(r"[a-z0-9]{4,}", (brief.get("topic", "") + " " + " ".join(brief.get("facts", [])[:2])).lower())}
    said = " ".join(s.get("narration", "") for s in story.get("scenes", [])).lower()
    return sum(k in said for k in keys) / max(1, len(keys))


def install(g):
    global W, H
    sb = sys.modules["studio_boost"]
    world = sys.modules.get("studio_world")
    W, H = g["W"], g["H"]
    cfg, log = g["CFG"], g["log"]
    run = {"facts": ""}

    if world is not None:
        world.SPINES[:] = NEWS_SPINES
        world.COMMON = NEWS_RULES
        cfg.setdefault("world", {})["broll_clips"] = 0  # stock clips break the village look
        world.WorldScene = VillageScene

    prev_brief = g["get_brief"]

    def get_brief(state):
        brief = prev_brief(state)
        new_cast(int(state.get("episode", 0)))
        cfg["voices"]["en"], cfg["voices"]["guest"] = CAST["voices"]
        angle = re.sub(r"(?:TALE CAST|VISUAL MASCOTS).*?(?=ENDING for|SOLO EPISODE|Build the episode|$)", "", brief.get("angle", ""), flags=re.S)
        brief["angle"] = angle + NEWS_RULES.replace("$hero", cfg.get("character_name", "Haru"))
        text = article_text(brief.get("sources"))
        if text:
            brief["facts"] = list(brief.get("facts", [])) + ["SOURCE ARTICLE (use its facts, never copy its sentences): " + text]
        log(f"  article text read: {len(text)} characters; style: {CAST['style']}; mascot: {CAST['mascot']['kind']}")
        run["facts"] = " ".join([brief.get("topic", "")] + [str(f) for f in brief.get("facts", [])])
        return brief

    g["get_brief"] = get_brief

    prev_clean = g["clean_story"]

    def clean_story(d):
        story = prev_clean(d)
        raw = [x for x in (d.get("scenes") or []) if str(x.get("narration", "")).strip()]
        return build_boards(story, raw, run["facts"])

    g["clean_story"] = clean_story

    prev_make = g["make_story"]

    def make_story(lang, brief, used_titles):
        story = prev_make(lang, brief, used_titles)
        score = coverage(story, brief)
        log(f"  news coverage: {score:.0%}")
        if score < 0.45:
            retry = dict(brief, angle=brief["angle"] + " The last draft drifted off the news. Stay strictly on: " + brief["topic"])
            second = prev_make(lang, retry, used_titles)
            if coverage(second, brief) > score:
                story = second
        return story

    g["make_story"] = make_story

    def layout_props(sc, hero_x, comp_x):
        out = []
        if sc.get("board"):
            out.append(("@board", 0, 0, 1.0, 0.0, True))
        if comp_x is None:
            out.append(("@mascot", 0, 0, 1.0, 0.0, True))
        for i, item in enumerate(out):  # keep each token tied to its own scene
            out[i] = (item[0] + ":" + str(id(sc)),) + item[1:]
        _SCENES[str(id(sc))] = sc
        return out

    prev_draw, prev_paste = sb.draw_prop, sb.paste_sprite

    def draw_prop(img, name, px, py, ps, t, u, delay, *rest):
        if not str(name).startswith("@"):
            return prev_draw(img, name, px, py, ps, t, u, delay, *rest)
        kind, key = name.split(":")
        sc = _SCENES.get(key)
        if sc is not None:
            (draw_board if kind == "@board" else draw_mascot)(img, sc, t)

    def paste_sprite(img, col, msk, cx, fy):
        if isinstance(col, Sprite):
            return paste(img, col, msk, cx, fy)
        return prev_paste(img, col, msk, cx, fy)

    sb.layout_props = layout_props
    sb.draw_prop = draw_prop
    sb.paste_sprite = paste_sprite
    sb.character_state = character_state
    sb.companion_state = companion_state
    sb._COMP_MOUTH = True
    sb.ground_shadow = lambda *a, **k: None  # paste() draws the shadow exactly under the feet

    def make_thumbnail(story, bgs, thumb_path, seed):
        sc = dict(story["scenes"][0], position="left", action="none", emotion="surprised", gesture="point")
        img = VillageScene(sc, seed, int(W * 1.3), int(H * 1.3)).frame("zoom_in", 0.6, 1.0, 0, W, H, sb)
        col, a = puppet(CAST["hero"], "surprised", "point", 1.0, 2, height=H * 0.46)
        paste(img, col, a, W * 0.34, H * 0.95)
        col, a = puppet(CAST["mascot"], "shocked", "cheek", 1.0, height=H * 0.34, flip=True)
        paste(img, col, a, W * 0.76, H * 0.95)
        banner = sb.make_title_banner(story.get("banner") or story.get("title", ""), seed)
        if banner:
            sb.blend_rgba(img, banner["bgr"], banner["a"], (W - banner["w"]) // 2, int(H * 0.06))
        out = cv2.resize(img, (g["R"]["out_width"], g["R"]["out_height"]), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(thumb_path), out, [cv2.IMWRITE_JPEG_QUALITY, 92])

    sb.make_thumbnail = make_thumbnail
    new_cast(0)
    log("studio_upgrade installed: news-first story, new cast per episode, acting animals, chart zone, village")


_SCENES: dict = {}


def preview(path="upgrade_preview.png", video="upgrade_preview.mp4"):
    """Sample frames (all sets) and a short clip, with no API keys."""
    import subprocess

    class Cam:
        @staticmethod
        def camera_params(move, u):
            return 1.0 + .12 * (1 - u), 0.5, 0.5, 0.0, u, 1.0

    cases = [(1, "market", "surprised", "open", "none", {"type": "candles", "trend": "down", "title": "How the price moved"}, "haru", "Sample: the price fell sharply today."),
             (2, "tea_room", "happy", "open", "mei", {"type": "facts", "title": "Sample fact card", "lines": ["Sample line one", "Sample line two"]}, "mei", "Sample: how much can you save?"),
             (3, "bank_hall", "thinking", "think", "none", None, "haru", "Sample: what does this rate mean?"),
             (4, "night_alley", "scared", "stop", "mei", None, "haru", "Sample: this scam asks for your code."),
             (5, "festival", "excited", "cheer", "none", None, "haru", "Sample: a record first day."),
             (6, "harbour", "proud", "open", "mei", None, "haru", "Sample: trade rose again."),
             (7, "village", "laughing", "open", "none", None, "haru", "Sample: a happy ending."),
             (8, "village", "sad", "facepalm", "mei", None, "haru", "Sample: many people lost money.")]
    frames, scenes = [], []
    for ep, kind, emo, gest, comp, board, who, line in cases:
        new_cast(ep)
        sc = {"set": kind, "emotion": emo, "gesture": gest, "position": "left" if ep % 2 else "right", "companion": comp, "board": board, "speaker": who, "narration": line}
        bg = VillageScene(sc, ep, int(W * 1.3), int(H * 1.3))
        scenes.append((ep, sc, bg))

    def shot(ep, sc, bg, t, talk):
        new_cast(ep)
        img = bg.frame("zoom_in", min(1, t / 3), t, 0, W, H, Cam)
        draw_board(img, sc, t + .4)
        if sc["companion"] == "none":
            draw_mascot(img, sc, t)
        else:
            c, a, cx, fy, _h = companion_state(sc, 0, 1, t, False, talk if sc["speaker"] == "mei" else 0)
            paste(img, c, a, cx, fy)
        c, a, cx, fy, _h, _l = character_state(sc, 0, 1, t, talk if sc["speaker"] == "haru" else 0, False)
        paste(img, c, a, cx, fy)
        return img

    for ep, sc, bg in scenes:
        frames.append(shot(ep, sc, bg, 1.6, 0))
    cv2.imwrite(path, np.vstack([np.hstack(frames[:4]), np.hstack(frames[4:])]))
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "24", "-i", "-",
                             "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", video], stdin=subprocess.PIPE)
    for ep, sc, bg in scenes[:5]:
        for k in range(108):
            proc.stdin.write(shot(ep, sc, bg, k / 24, 1 + (k // 3) % 3 if 14 < k < 92 and k % 30 < 24 else 0).tobytes())
    proc.stdin.close()
    proc.wait()


if __name__ == "__main__":
    preview()
