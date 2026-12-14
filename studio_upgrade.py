# -*- coding: utf-8 -*-
"""
studio_upgrade.py  -  add-on for Money Plot Twist. Put it next to anime_studio.py and install it LAST:

    import studio_upgrade
    studio_upgrade.install(globals())

 1. NEWS FIRST   : no more old fables. Reads the source article; every scene is about the real news.
 2. CAST         : new hero / friend / mascot every episode (face, hair, clothes, colours, voices).
 3. ACTING       : humans AND animals share one puppet rig: walk, jump, point, cheer, think, wave, blink, talk.
 4. BOARD        : candlestick chart or key-fact card in its own zone ABOVE the characters (no overlap).
 5. VILLAGE      : animated Japanese / Chinese village background.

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
BOARD_TOP, BOARD_BOT, CAST_TOP, FEET = 0.325, 0.500, 0.525, 0.848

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


# ------------------------------------------------------------------ puppet rig
class _Pen:
    def __init__(self, s, w, h):
        self.s = s
        self.c = np.zeros((h, w, 3), np.uint8)
        self.a = np.zeros((h, w), np.uint8)
        self.ox, self.oy = w / 2, h - 6 * s

    def pt(self, x, y):
        return (int(round(self.ox + x * self.s)), int(round(self.oy + y * self.s)))

    def poly(self, pts, col, ol=3.0):
        p = np.array([self.pt(x, y) for x, y in pts], np.int32)
        for img, c in ((self.c, col), (self.a, 255)):
            cv2.fillPoly(img, [p], c, cv2.LINE_AA)
        if ol:
            th = max(1, int(round(ol * self.s)))
            cv2.polylines(self.c, [p], True, INK, th, cv2.LINE_AA)
            cv2.polylines(self.a, [p], True, 255, th, cv2.LINE_AA)

    def ell(self, x, y, rx, ry, col, ol=3.0, ang=0):
        pts = cv2.ellipse2Poly((int(x * 10), int(y * 10)), (max(1, int(rx * 10)), max(1, int(ry * 10))), int(ang), 0, 360, 8)
        self.poly([(px / 10, py / 10) for px, py in pts], col, ol)

    def line(self, pts, col, th, outline=False):
        p = np.array([self.pt(x, y) for x, y in pts], np.int32)
        if outline:
            t2 = max(1, int(round((th + 6) * self.s)))
            cv2.polylines(self.c, [p], False, INK, t2, cv2.LINE_AA)
            cv2.polylines(self.a, [p], False, 255, t2, cv2.LINE_AA)
        t = max(1, int(round(th * self.s)))
        cv2.polylines(self.c, [p], False, col, t, cv2.LINE_AA)
        cv2.polylines(self.a, [p], False, 255, t, cv2.LINE_AA)


HAPPY = {"happy", "laughing", "excited", "proud", "wink", "smirk"}
WIDE = {"shocked", "gasp", "surprised", "panic", "scared"}
SAD = {"sad", "crying", "worried"}
MAD = {"angry", "determined", "serious", "evil", "suspicious"}


def _arms(gesture, t, walking):
    """Hand positions (left, right) relative to the shoulders."""
    wag = math.sin(t * 7)
    rest_l, rest_r = (-28 - 3 * math.sin(t * 2), 92), (28 + 3 * math.sin(t * 2), 92)
    if walking:
        return (-26 + 30 * wag, 86), (26 + 30 * wag, 86)
    return {
        "cheer": ((-58, -82 - 12 * abs(wag)), (58, -82 - 12 * abs(wag))),
        "wave": (rest_l, (66 + 18 * wag, -52)),
        "point": (rest_l, (86 + 4 * wag, -46)),
        "think": ((-10, 70), (-20, -4 + 3 * wag)),
        "open": ((-78, 30 + 7 * wag), (78, 30 - 7 * wag)),
        "stop": (rest_l, (62, -14 + 3 * wag)),
        "cheek": ((-4, -20), (4, -20)),
        "facepalm": (rest_l, (-34, -50)),
    }.get(gesture, ((rest_l[0] - 10, 82 + 6 * wag), (rest_r[0] + 14, 66 - 12 * wag)))


def puppet(ch, emotion="neutral", gesture="none", t=0.0, mouth=0, blink=False, walking=False, height=420, flip=False):
    """One actor. Returns (bgr, alpha) with the feet at the bottom centre."""
    s = height / 390.0
    p = _Pen(s, int(300 * s) + 8, int(height + 12 * s))
    kind, skin, c1, c2 = ch["kind"], ch["skin"], ch["c1"], ch["c2"]
    animal = kind != "human"
    bob = 3.0 * math.sin(t * 2.6) + (5 * abs(math.sin(t * 8)) if walking or emotion in ("laughing", "excited") else 0)
    breathe = 1 + 0.012 * math.sin(t * 2.6)
    swing = 20 * math.sin(t * 8) if walking else 0
    hx = 3 * math.sin(t * 1.3) + (4 * math.sin(t * 14) if emotion in ("scared", "panic") else 0)
    hy = -238 - bob
    # tail and back hair
    if kind in ("fox", "cat", "tiger", "monkey"):
        wg = 22 * math.sin(t * 3)
        p.line([(-30, -90), (-82, -95 + wg * 0.4), (-98, -140 + wg)], skin, 30 if kind == "fox" else 14, True)
    if not animal and ch["hair"] in ("long", "braid", "ponytail"):
        sway = 6 * math.sin(t * 2)
        if ch["hair"] == "long":
            p.poly([(hx - 62, hy), (hx + 62, hy), (hx + 70 + sway, hy + 112), (hx - 70 + sway, hy + 112)], ch["hair_col"])
        else:
            p.line([(hx + 40, hy - 20), (hx + 78 + sway, hy + 30), (hx + 68 + sway * 2, hy + 100)], ch["hair_col"], 26, True)
    # legs and feet
    leg = skin if animal and ch["outfit"] in ("happi", "vest") else (52, 46, 58)
    for side, sw in ((-1, swing), (1, -swing)):
        fx, lift = side * 24 + sw, max(0, -side * swing) * 0.4
        p.line([(side * 22, -92), (fx, -18 - lift)], leg, 23, True)
        p.ell(fx + side * 6, -10 - lift, 22, 11, skin if animal else (50, 64, 96))
    # body and outfit
    sy = -185 * breathe - bob
    long_robe = ch["outfit"] in ("kimono", "hanfu")
    hem, hw = (-48, 66) if long_robe else (-82, 52)
    p.poly([(-42, sy), (42, sy), (hw, hem), (-hw, hem)], c1)
    p.poly([(14, sy), (42, sy), (hw, hem), (24, hem)], tuple(int(v * 0.8) for v in c1), 0)
    if ch["outfit"] == "kimono":
        p.line([(-26, sy), (16, sy + 50)], c2, 11)
        p.line([(26, sy), (-2, sy + 28)], c2, 11)
        p.poly([(-49, -124), (49, -124), (53, -100), (-53, -100)], c2)
    elif ch["outfit"] == "hanfu":
        p.line([(-28, sy + 2), (10, sy + 34), (34, sy + 78)], (230, 238, 244), 12)
        p.line([(-50, -122), (50, -122)], c2, 14)
        p.line([(6, -116), (12 + 4 * math.sin(t * 2), -66)], c2, 9)
    elif ch["outfit"] == "happi":
        for x in (-19, 19):
            p.line([(x, sy + 2), (x * 1.2, hem - 3)], (232, 238, 244), 13)
        p.ell(30, -140, 9, 9, c2, 2)
    elif ch["outfit"] == "vest":
        p.poly([(-20, sy), (20, sy), (12, hem), (-12, hem)], (225, 236, 244), 2)
        for y in (-158, -134, -110):
            p.ell(0, y, 4, 4, c2, 1.5)
    else:
        p.line([(-51, -112), (51, -112)], c2, 12)
        p.line([(0, sy), (0, sy + 36)], c2, 7)
    if ch["acc"] == "scarf":
        p.line([(-32, sy + 4), (32, sy + 4)], c2, 18, True)
        p.line([(18, sy + 8), (32 + 7 * math.sin(t * 3), sy + 60)], c2, 14, True)
    # arms
    hands = _arms(gesture, t, walking)
    for side, (dx, dy) in zip((-1, 1), hands):
        sh = (side * 40, sy + 12)
        hand = (sh[0] + dx, sh[1] + dy)
        elbow = ((sh[0] + hand[0]) / 2 + side * 18, (sh[1] + hand[1]) / 2 + 12)
        p.line([sh, elbow, hand], c1, 25, True)
        p.ell(hand[0], hand[1], 13, 13, skin)
        if gesture == "point" and side == 1:
            p.line([hand, (hand[0] + 16, hand[1] - 15)], skin, 7, True)
    # head
    fw, fh = ch["face"]
    rx, ry = 56 * fw, 54 * fh
    perk = 7 * math.sin(t * 3.4) - (16 if emotion in SAD else 0)
    if kind == "rabbit":
        for side in (-1, 1):
            tip = hx + side * 30 + (side * 24 if emotion in SAD else perk * side)
            p.line([(hx + side * 22, hy - 30), (tip, hy - 116 - perk)], skin, 24, True)
            p.line([(hx + side * 23, hy - 50), (tip, hy - 108 - perk)], (180, 172, 238), 9)
    elif kind in ("fox", "cat", "tiger"):
        for side in (-1, 1):
            p.poly([(hx + side * 16, hy - 40), (hx + side * (50 + perk * 0.4), hy - 92 - perk * 0.5), (hx + side * 56, hy - 18)], skin)
    elif kind in ("panda", "bear", "monkey"):
        ear = (34, 30, 34) if kind == "panda" else skin
        for side in (-1, 1):
            p.ell(hx + side * 47, hy - (4 if kind == "monkey" else 42), 21, 21, ear)
    p.ell(hx, hy, rx, ry, skin)
    if kind in ("fox", "cat", "tiger", "bear", "rabbit"):
        p.ell(hx, hy + 24, 31, 22, (232, 240, 246), 0)
    if kind == "monkey":
        p.ell(hx, hy + 8, 40, 36, (160, 200, 240), 0)
    if kind == "panda":
        for side in (-1, 1):
            p.ell(hx + side * 22, hy - 2, 17, 20, (40, 36, 42), 0, side * -20)
    if kind == "tiger":
        for dx in (-18, 0, 18):
            p.line([(hx + dx, hy - 52), (hx + dx * 0.8, hy - 34)], INK, 7)
    if not animal:
        hc, h = ch["hair_col"], ch["hair"]
        cap = [(hx + rx * 1.04 * math.cos(a), hy + ry * 1.08 * math.sin(a)) for a in np.linspace(math.pi, 2 * math.pi, 18)]
        fringe = {"spiky": [(34, -16), (20, -34), (6, -12), (-10, -34), (-26, -14), (-40, -32)],
                  "bowl": [(48, -12), (-48, -12)], "side": [(40, -8), (6, -30), (-48, -24)]}.get(h, [(36, -22), (0, -34), (-36, -22)])
        p.poly(cap + [(hx + x, hy + y) for x, y in fringe], hc)
        if h == "spiky":
            for i in range(5):
                x = hx - 40 + i * 20
                p.poly([(x - 14, hy - 46), (x + 4, hy - 82 + abs(i - 2) * 6), (x + 16, hy - 46)], hc, 0)
        if h == "topknot":
            p.ell(hx, hy - 68, 20, 17, hc)
        if h == "buns":
            for side in (-1, 1):
                p.ell(hx + side * 44, hy - 46, 23, 23, hc)
        if h == "bob":
            for side in (-1, 1):
                p.ell(hx + side * 52, hy + 14, 15, 38, hc)
    if ch["acc"] == "hat" and not animal:
        p.poly([(hx - 80, hy - 36), (hx, hy - 90), (hx + 80, hy - 36)], (110, 176, 214))
    # face
    closed = blink or (emotion == "laughing")
    ey, es = hy - 2, ch["eye"]
    for side in (-1, 1):
        ex = hx + side * 22
        if closed or (emotion == "wink" and side == -1):
            p.line([(ex - 10, ey + 2), (ex, ey - 6), (ex + 10, ey + 2)], INK, 4.5)
        else:
            big = 1.3 if emotion in WIDE else 1.0
            p.ell(ex, ey, 10 * es * big, 12 * es * big, (252, 252, 252), 2.4)
            look = math.sin(t * 0.9) * 2.5
            p.ell(ex + look, ey + 1, 6 * es, 7.5 * es, (40, 40, 70), 0)
            p.ell(ex + look + 2, ey - 3, 2.4, 2.4, (255, 255, 255), 0)
        tilt = 8 if emotion in SAD | WIDE else (-8 if emotion in MAD else 0)
        lift = -8 if emotion in WIDE | HAPPY else 0
        p.line([(ex - 12 * side, ey - 21 - tilt + lift), (ex + 12 * side, ey - 21 + tilt * 0.4 + lift)], INK, 4)
        if emotion in HAPPY:
            p.ell(hx + side * 36, hy + 18, 10, 5, (150, 140, 240), 0)
    if animal:
        p.ell(hx, hy + 14, 8, 6, (90, 80, 200) if kind in ("rabbit", "cat") else INK, 0)
    else:
        p.line([(hx, hy + 9), (hx + 4, hy + 15)], INK, 2.5)
    my = hy + 30
    if mouth > 0:
        p.ell(hx, my, 9 + mouth, 3 + 4 * min(mouth, 3), (60, 50, 150))
    elif emotion in WIDE:
        p.ell(hx, my + 2, 9, 12, (60, 50, 150))
    elif emotion in HAPPY:
        p.poly([(hx - 16, my - 4), (hx + 16, my - 4), (hx + 8, my + 9), (hx - 8, my + 9)], (70, 60, 170))
    elif emotion in SAD:
        p.line([(hx - 12, my + 5), (hx, my - 2), (hx + 12, my + 5)], INK, 3.5)
    else:
        p.line([(hx - 11, my), (hx, my + 3), (hx + 11, my - 1)], INK, 3.5)
    if ch["acc"] == "glasses":
        for side in (-1, 1):
            cv2.circle(p.c, p.pt(hx + side * 22, ey), int(17 * s), INK, max(1, int(3 * s)), cv2.LINE_AA)
        p.line([(hx - 5, ey), (hx + 5, ey)], INK, 3)
    if emotion == "crying":
        for side in (-1, 1):
            p.ell(hx + side * 26, hy + 20 + (t * 50) % 24, 4, 6, (240, 214, 150), 1)
    if flip:
        return p.c[:, ::-1].copy(), p.a[:, ::-1].copy()
    return p.c, p.a


class Sprite(np.ndarray):
    pass


def paste(img, col, a, cx, fy):
    """Alpha blend with the feet at (cx, fy)."""
    h, w = a.shape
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


def _actor(sc, ch, x, t, mouth, blink, emotion, gesture, flip, scale=1.0):
    xx, walking = _walk_x(sc, x, t)
    full = (FEET - CAST_TOP) * H
    col, a = puppet(ch, emotion, gesture, t, mouth, blink, walking, full * scale, flip)
    jump = 0.0
    if sc.get("action") == "jump":
        jump = max(0.0, math.sin(t * 4.0)) * min(H * 0.022, full * (1 - scale) + H * 0.012)
    return col, a, xx * W, FEET * H - jump, jump


def character_state(sc, k, nf, t, mouth, blink):
    hx, _ = slots(sc)
    col, a, cx, fy, lift = _actor(sc, CAST["hero"], hx, t, int(mouth), blink, sc.get("emotion", "neutral"),
                                  sc.get("gesture", "none"), hx > 0.5, 0.94)
    return col.view(Sprite), a, cx, fy, a.shape[0], lift


def companion_state(sc, k, nf, t, blink, mouth_lv=0):
    _, ox = slots(sc)
    emo = sc.get("emotion", "neutral")
    emo = {"shocked": "surprised", "proud": "happy", "angry": "worried"}.get(emo, emo)
    gest = "open" if mouth_lv else ("think" if sc.get("gesture") == "point" else "wave" if emo in HAPPY else "none")
    col, a, cx, fy, _ = _actor(sc, other_character(sc.get("companion", "mei")), ox, t + 0.7, int(mouth_lv), blink,
                               emo, gest, ox > 0.5, 0.88)
    return col.view(Sprite), a, cx, fy, a.shape[0]


def draw_mascot(img, sc, t):
    _, ox = slots(sc)
    emo = sc.get("emotion", "neutral")
    gest = "cheer" if emo in HAPPY else "cheek" if emo in WIDE else "think" if emo in SAD | MAD else "wave"
    hop = abs(math.sin(t * 5)) * H * 0.012 if emo in HAPPY else 0
    col, a = puppet(CAST["mascot"], emo, gest, t + 1.3, 0, (t % 3.1) < 0.12, False, (FEET - CAST_TOP) * H * 0.76, ox > 0.5)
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
    return story


# ------------------------------------------------------------------ village
class VillageScene:
    def __init__(self, sc, seed, w, h):
        self.w, self.h = w, h
        self.style = CAST.get("style", "japanese")
        self.night = sc.get("music") in ("tense", "mystery")
        rng = random.Random(CAST.get("episode", 0) * 37 + seed % 3)
        cn = self.style == "chinese"
        top, hor = ((74, 46, 36), (110, 100, 170)) if self.night else (((235, 196, 140), (190, 224, 250)) if not cn else ((220, 205, 160), (170, 210, 250)))
        f = np.clip(np.linspace(0, 1, h) / 0.6, 0, 1)[:, None, None]
        img = (np.array(top, np.float32) * (1 - f) + np.array(hor, np.float32) * f) * np.ones((1, w, 1), np.float32)
        img = np.ascontiguousarray(img.astype(np.uint8))
        cv2.circle(img, (int(w * rng.uniform(.2, .8)), int(h * .30)), int(w * .075),
                   (215, 235, 245) if self.night else (120, 200, 255), -1, cv2.LINE_AA)
        for base, col in ((0.50, (176, 160, 150)), (0.55, (130, 128, 108))):
            pts = [(0, h)] + [(int(w * i / 9), int(h * (base - rng.uniform(0, .13 if i % 2 else .03)))) for i in range(10)] + [(w, h)]
            cv2.fillPoly(img, [np.array(pts, np.int32)], col, cv2.LINE_AA)
        u = w / 936.0
        cv2.rectangle(img, (0, int(h * .60)), (w, h), (108, 150, 128), -1)
        self._pagoda(img, w * rng.choice([.2, .8]), h * .615, u * 1.0)
        self.lanterns, self.smoke = [], []
        for y, sc_, xs in ((.645, .72, (.06, .29, .50, .72, .95)), (.715, 1.0, (.04, .29, .74, .97)), (.80, 1.28, (.0, 1.0))):
            for x in xs:
                self._house(img, w * (x + rng.uniform(-.02, .02)), h * y, u * sc_, rng)
        road = np.array([(w * .43, h * .63), (w * .57, h * .63), (w * .97, h), (w * .03, h)], np.int32)
        cv2.fillPoly(img, [road], (150, 180, 198), cv2.LINE_AA)
        for k in range(14):
            y = h * (.645 + .355 * (k / 14) ** 1.3)
            half = w * (.07 + .40 * (y / h - .63) / .37)
            for j in range(-3, 4):
                cx = int(w / 2 + j * half / 3.5 + rng.uniform(-8, 8) * u)
                cv2.ellipse(img, (cx, int(y)), (max(3, int(half / 9)), max(2, int(half / 26))), 0, 0, 360, (128, 156, 172), -1, cv2.LINE_AA)
        for x in (.14, .87):  # blossom (japanese) or willow-green (chinese) trees
            bx, by = int(w * x), int(h * .755)
            cv2.line(img, (bx, by), (bx, int(by - 110 * u)), (44, 62, 90), int(13 * u), cv2.LINE_AA)
            for _i in range(55):
                col = rng.choice([(96, 160, 90), (80, 140, 70)] if cn else [(200, 180, 250), (180, 160, 240), (220, 205, 252)])
                cv2.circle(img, (int(bx + rng.gauss(0, 34) * u), int(by - 145 * u + rng.gauss(0, 24) * u)), int(rng.uniform(9, 17) * u), col, -1, cv2.LINE_AA)
        if self.night:
            img = cv2.convertScaleAbs(img, alpha=0.72, beta=4)
        self.base = img
        self.petals = [(rng.random() * w, rng.random() * h, rng.random() * 6) for _ in range(26)]
        self.walkers = [(rng.random(), sp, make_character(rng, rng.random() < .5)) for sp in (.035, -.028, .022)]
        self._wc = {}

    def _roof(self, img, x, y, half, rise, col):
        cn = self.style == "chinese"
        up = rise * (0.55 if cn else 0.25)
        pts = [(x - half * 1.18, y - up), (x - half * .85, y + 3), (x + half * .85, y + 3), (x + half * 1.18, y - up),
               (x + half * .55, y - rise * .72), (x + half * .42, y - rise), (x - half * .42, y - rise), (x - half * .55, y - rise * .72)]
        p = np.array(pts, np.int32)
        cv2.fillPoly(img, [p], col, cv2.LINE_AA)
        cv2.polylines(img, [p], True, INK, 2, cv2.LINE_AA)
        for i in range(-5, 6):
            cv2.line(img, (int(x + half * .075 * i), int(y - rise + 4)), (int(x + half * .16 * i), int(y)), tuple(int(c * .7) for c in col), 2, cv2.LINE_AA)

    def _house(self, img, x, y, k, rng):
        cn = self.style == "chinese"
        half, hh = 82 * k, 92 * k
        wall = rng.choice([(215, 232, 240), (200, 222, 236), (228, 236, 240)] if cn else [(150, 196, 222), (205, 228, 238), (120, 165, 200)])
        wood = (50, 52, 160) if cn else (48, 72, 108)
        roof = rng.choice([(78, 66, 60), (92, 96, 70), (60, 60, 68)])
        P = lambda dx, dy: (int(x + dx * half), int(y - dy * hh))
        cv2.rectangle(img, P(-.9, 1), P(.9, 0), wall, -1)
        for dx in (-.9, -.3, .3, .9):
            cv2.line(img, P(dx, 1), P(dx, 0), wood, max(2, int(6 * k)))
        cv2.rectangle(img, P(-.2, .62), P(.2, 0), (40, 45, 60), -1)
        for dx in (-.6, .6):
            cv2.rectangle(img, P(dx - .2, .7), P(dx + .2, .32), (110, 205, 250), -1)
            for g in (-.07, .07):
                cv2.line(img, P(dx + g, .7), P(dx + g, .32), wood, 2)
            cv2.line(img, P(dx - .2, .51), P(dx + .2, .51), wood, 2)
        for i in range(4):  # noren curtain over the door
            cv2.rectangle(img, P(-.2 + i * .1, .66), P(-.11 + i * .1, .46), (50, 55, 190) if cn else (125, 70, 45), -1)
        self._roof(img, x, y - hh, half, 56 * k, roof)
        cv2.rectangle(img, P(-.55, 1.92), P(.55, 1.55), wall, -1)
        cv2.rectangle(img, P(-.15, 1.83), P(.15, 1.62), (110, 205, 250), -1)
        self._roof(img, x, y - hh * 1.9, half * .66, 42 * k, roof)
        self.lanterns.append((x + .42 * half, y - hh * .96, 13 * k, rng.random() * 6))
        if rng.random() < .4:
            self.smoke.append((x - .4 * half, y - hh * 2.0, rng.random()))

    def _pagoda(self, img, x, y, u):
        for i in range(4):
            half, yy = (74 - i * 12) * u, y - i * 62 * u
            cv2.rectangle(img, (int(x - half * .6), int(yy - 44 * u)), (int(x + half * .6), int(yy)), (170, 196, 225), -1)
            self._roof(img, x, yy - 40 * u, half, 30 * u, (70, 70, 165) if self.style == "chinese" else (90, 76, 68))
        cv2.line(img, (int(x), int(y - 270 * u)), (int(x), int(y - 310 * u)), INK, max(2, int(4 * u)))

    def still(self):
        return self.base.copy()

    def frame(self, move, u, t, shake, W_, H_, boost):
        s, fx, fy, rot, _e, _s0 = boost.camera_params(move, u)
        s = max(1.0, min(1.3, 1.08 + (s - 1.0) * 0.45))
        vw, vh = min(W_ * s, self.w), min(H_ * s, self.h)
        cx = vw / 2 + (0.5 + (fx - 0.5) * 0.6) * (self.w - vw) + 2 * math.sin(t)
        cy = vh / 2 + (0.5 + (fy - 0.5) * 0.4) * (self.h - vh)
        k = W_ / vw
        M = np.array([[k, 0, W_ / 2 - k * cx], [0, H_ / vh, H_ / 2 - H_ / vh * cy]], np.float32)
        out = cv2.warpAffine(self.base, M, (W_, H_), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        pt = lambda x, y: (int(M[0, 0] * x + M[0, 2]), int(M[1, 1] * y + M[1, 2]))
        for x, y, ph in self.smoke:
            for i in range(4):
                q = (t * .25 + i / 4 + ph) % 1
                cv2.circle(out, pt(x + 20 * q + 8 * math.sin(q * 7), y - 90 * q), int(3 + 7 * q), (228, 228, 232), -1, cv2.LINE_AA)
        for x, y, r, ph in self.lanterns:
            a = math.sin(t * 2 + ph) * .3
            top, c = pt(x, y), pt(x + math.sin(a) * r * 2.2, y + math.cos(a) * r * 2.2)
            cv2.line(out, top, c, INK, 1, cv2.LINE_AA)
            cv2.ellipse(out, c, (max(2, int(r * .75 * k)), max(3, int(r * k))), 0, 0, 360, (45, 70, 225), -1, cv2.LINE_AA)
            cv2.ellipse(out, c, (max(1, int(r * .3 * k)), max(3, int(r * k))), 0, 0, 360, (50, 160, 250), 1, cv2.LINE_AA)
        for i, (x0, sp, ch) in enumerate(self.walkers):
            key = (i, int(t * 8) % 8)
            if key not in self._wc:
                self._wc[key] = puppet(ch, "happy", "none", key[1] * math.pi / 32 * 4, walking=True, height=self.h * .066, flip=sp < 0)
            col, al = self._wc[key]
            xx = ((x0 + sp * t) % 1.2 - .1) * self.w
            px, py = pt(xx, self.h * (.66 + .012 * i))
            paste(out, col, al, px, py)
        for x, y, ph in self.petals:
            q = pt((x + 30 * t + 25 * math.sin(t + ph)) % self.w, (y + 45 * t) % self.h)
            cv2.ellipse(out, q, (6, 3), int(ph * 60 + t * 90) % 360, 0, 360,
                        (80, 160, 110) if self.style == "chinese" else (205, 185, 250), -1, cv2.LINE_AA)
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
        log(f"  article text read: {len(text)} characters; village: {CAST['style']}; mascot: {CAST['mascot']['kind']}")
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


def preview(path="upgrade_preview.png"):
    """Three sample frames with no API keys."""
    class Cam:
        @staticmethod
        def camera_params(move, u):
            return 1.0, 0.5, 0.5, 0.0, u, 1.0

    frames = []
    cases = [(1, {"emotion": "surprised", "gesture": "point", "position": "left", "companion": "none",
                  "board": {"type": "candles", "trend": "down", "title": "How the price moved"}}),
             (2, {"emotion": "happy", "gesture": "wave", "position": "left", "companion": "mei",
                  "board": {"type": "facts", "title": "Sample fact card", "lines": ["Sample line one", "Sample line two"]}}),
             (5, {"emotion": "excited", "gesture": "cheer", "position": "right", "companion": "none", "board": None})]
    for ep, sc in cases:
        new_cast(ep)
        img = VillageScene(sc, ep, int(W * 1.3), int(H * 1.3)).frame("zoom_in", 0.5, 2.6, 0, W, H, Cam)
        draw_board(img, sc, 3.0)
        if sc["companion"] == "none":
            draw_mascot(img, sc, 2.6)
        else:
            c, a, cx, fy, _h = companion_state(sc, 0, 1, 2.6, False, 0)
            paste(img, c, a, cx, fy)
        c, a, cx, fy, _h, _l = character_state(sc, 0, 1, 2.6, 2, False)
        paste(img, c, a, cx, fy)
        frames.append(img)
    cv2.imwrite(path, np.hstack(frames))


if __name__ == "__main__":
    preview()
