# -*- coding: utf-8 -*-
"""
studio_boost.py  -  upgrade pack for anime_studio.py  (Money Plot Twist)   [ONE FILE, v3]

anime_studio.py already ends with:   import studio_boost ; studio_boost.install(globals())   -> nothing to change there.

WHAT IT CHANGES
  1. Props never overlap: collision-aware layout with a guaranteed gap.
  2. Pictures: a real Japanese / Chinese PAINTING of each scene's subject (free Pollinations model), museum art,
     topic photos as ink paintings, drawn fallback. NO FACES: any picture that shows a human face is rejected.
  3. Camera: 13 director-style moves, emotion-matched, never repeated twice in a row.
  4. Animation: parallax, ink transitions, mood grading, impact flash, speed lines, particles, hanko seal.
  5. ACTING (v3): balanced emotions in every story - at most 3 fear scenes, at least 4 happy-side scenes
     (happy, laughing, excited, proud, wink, smirk), warm proud ending. Checked in code, not only asked from Gemini.
  6. JOY ANIMATION (v3): happy scenes get a bounce-in, a warm golden glow and twinkling gold sparkles.
  7. NO POP WORDS (v3): the GASP! / PSST / WHAT?! stickers are gone from the video (and the thumbnail bubble).
  8. STORYTELLING (v3): a 7-beat story spine that fully explains the point (what happened, why it matters to you,
     how it works, what to check, takeaway) inside about 50 seconds, with smooth bridges between scenes.
  9. THUMBNAIL: Haru big with a white sticker outline, sunburst rays, stylish tilted gradient headline, round badge.
 10. TAGS: content-based tags for every video (+ per-video hashtags).
 11. UPLOAD: tags, thumbnail with retries, SRT captions, and PLAYLISTS: each NEW video goes into ONE playlist only:
     Scam Alerts, IPO Watch, Market News, Stock Watch or Everyday Money (made once if missing, nothing else is created).
 12. SUBTITLES: NOT burned into the video. An .srt file is saved next to the mp4 and uploaded as captions.
"""
from __future__ import annotations

import bisect
import math
import os
import random
import re
import time
from collections import Counter
from datetime import datetime
from string import Template

import cv2
import numpy as np
import requests
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ---------------------------------------------------------------------------
# 1. CAMERA
# ---------------------------------------------------------------------------
CAMERAS_B = ["zoom_in", "zoom_out", "pan_up", "pan_down", "drift_left", "drift_right",
             "punch_in", "dutch_in", "dutch_out", "orbit_left", "orbit_right", "crane_up", "crane_down"]
EFFECTS_B = ["none", "mist", "petals", "rain", "snow", "coins", "fireflies", "lanterns", "leaves", "embers", "ink_dust"]

# (scale, fx, fy, rotation_deg) start -> end, easing.  scale>1 = wider view; fx/fy = position in the allowed range
CAM_B = {
    "zoom_in": ((1.22, 0.5, 0.5, 0.0), (1.0, 0.5, 0.45, 0.0), "smooth"),
    "zoom_out": ((1.0, 0.5, 0.5, 0.0), (1.22, 0.5, 0.55, 0.0), "smooth"),
    "pan_up": ((1.1, 0.5, 1.0, 0.0), (1.1, 0.5, 0.0, 0.0), "smooth"),
    "pan_down": ((1.1, 0.5, 0.0, 0.0), (1.1, 0.5, 1.0, 0.0), "smooth"),
    "drift_left": ((1.1, 1.0, 0.5, 0.0), (1.1, 0.0, 0.5, 0.0), "smooth"),
    "drift_right": ((1.1, 0.0, 0.5, 0.0), (1.1, 1.0, 0.5, 0.0), "smooth"),
    "punch_in": ((1.30, 0.5, 0.5, 0.0), (1.0, 0.5, 0.45, 0.0), "out"),
    "dutch_in": ((1.20, 0.5, 0.5, 3.0), (1.02, 0.5, 0.45, -1.2), "smooth"),
    "dutch_out": ((1.02, 0.5, 0.5, -2.0), (1.22, 0.5, 0.5, 2.2), "smooth"),
    "orbit_left": ((1.14, 1.0, 0.5, -2.2), (1.14, 0.0, 0.5, 2.2), "smooth"),
    "orbit_right": ((1.14, 0.0, 0.5, 2.2), (1.14, 1.0, 0.5, -2.2), "smooth"),
    "crane_up": ((1.22, 0.5, 1.0, 0.0), (1.0, 0.5, 0.15, 0.0), "smooth"),
    "crane_down": ((1.0, 0.5, 0.1, 0.0), (1.22, 0.5, 1.0, 0.0), "smooth"),
}

CAM_BY_EMOTION = {
    "shocked": ["punch_in", "zoom_in", "dutch_in"], "scared": ["dutch_in", "zoom_in", "dutch_out"],
    "angry": ["punch_in", "dutch_in", "zoom_in"], "surprised": ["zoom_in", "crane_down", "punch_in"],
    "worried": ["dutch_in", "zoom_in", "drift_left"], "suspicious": ["orbit_left", "orbit_right", "drift_right"],
    "thinking": ["pan_down", "orbit_left", "drift_left"], "sad": ["zoom_out", "crane_down", "pan_down"],
    "happy": ["pan_up", "crane_up", "drift_right"], "laughing": ["crane_up", "pan_up", "zoom_out"],
    "determined": ["zoom_in", "drift_right", "punch_in"], "neutral": ["drift_left", "drift_right", "zoom_out", "pan_up"],
}
SHAKE_BY_EMOTION = {"shocked": 10.0, "angry": 5.0, "scared": 4.0, "surprised": 4.0}
TRANSITIONS_DEFAULT = ["bleed", "wipe_lr", "circle", "wipe_up", "bleed", "wipe_rl", "diag", "wipe_down"]


def _ease_b(kind, u):
    u = min(max(u, 0.0), 1.0)
    return 1 - (1 - u) ** 3 if kind == "out" else u * u * (3 - 2 * u)


def camera_params(move, u):
    (s0, x0, y0, r0), (s1, x1, y1, r1), ease = CAM_B.get(move, CAM_B["zoom_in"])
    e = _ease_b(ease, u)
    return s0 + (s1 - s0) * e, x0 + (x1 - x0) * e, y0 + (y1 - y0) * e, r0 + (r1 - r0) * e, e, s0


def camera_frame(bg, move, u, t, shake=0.0):
    """Virtual camera: zoom / pan / tilt (rotation) / hand-held breathing / shake."""
    Hb, Wb = bg.shape[:2]
    s, fx, fy, rot, _e, _s0 = camera_params(move, u)
    vw, vh = min(W * s, Wb), min(H * s, Hb)
    cx = vw / 2 + fx * (Wb - vw) + 2.5 * np.sin(t * 0.9)
    cy = vh / 2 + fy * (Hb - vh) + 2.5 * np.cos(t * 0.7)
    if shake > 0:
        d = shake * np.exp(-t * 2.6)
        cx += d * np.sin(t * 37.0)
        cy += d * np.cos(t * 31.0)
    kx, ky = W / vw, H / vh
    th = np.radians(rot)
    c, sn = np.cos(th), np.sin(th)
    M = np.array([[kx * c, kx * sn, W / 2 - kx * (c * cx + sn * cy)],
                  [-ky * sn, ky * c, H / 2 - ky * (-sn * cx + c * cy)]], np.float32)
    return cv2.warpAffine(bg, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def assign_cameras(scenes):
    """Director pass: cameras that fit the emotion, no repeats, tracking shots for walking, strong open and close."""
    rnd = random.Random(sum(len(s.get("narration", "")) for s in scenes) + 13 * len(scenes))
    prev, n = None, len(scenes)
    for i, sc in enumerate(scenes):
        cam = sc.get("camera")
        if sc.get("action") == "walk":
            cam = "drift_right" if sc.get("position") != "right" else "drift_left"  # follow the walker
        else:
            pool = CAM_BY_EMOTION.get(sc.get("emotion", "neutral"), CAMERAS_B)
            bad = cam not in CAM_B or cam == prev
            if i == 0 and cam not in ("punch_in", "zoom_in", "dutch_in"):
                bad, pool = True, ["punch_in", "zoom_in", "dutch_in"]
            if i == n - 1 and i > 0 and cam not in ("zoom_out", "pan_up", "crane_up"):
                bad, pool = True, ["zoom_out", "pan_up", "crane_up"]
            if bad:
                opts = [c for c in pool if c != prev]
                cam = rnd.choice(opts or pool)
        sc["camera"] = cam
        prev = cam
    return scenes


# ---------------------------------------------------------------------------
# 1b. ACTING BALANCE (v3): not every scene shocked - fun, friendly, warm ending
# ---------------------------------------------------------------------------
FEAR = {"shocked", "scared", "panic", "gasp", "crying", "angry", "evil"}
JOY = {"happy", "laughing", "excited", "proud", "wink", "smirk"}
SOFTEN = {"shocked": "surprised", "gasp": "surprised", "scared": "worried", "panic": "worried",
          "crying": "sad", "angry": "serious", "evil": "suspicious"}
JOY_CYCLE = ["happy", "smirk", "excited", "wink", "laughing", "proud"]
MILD_CYCLE = ["surprised", "worried", "suspicious", "thinking", "serious", "determined"]
WARM_ENDS = ("proud", "happy", "excited", "laughing")


def _alt(group, avoid):
    for e in group:
        if e not in avoid:
            return e
    return group[0]


def balance_emotions(scenes):
    """Max N fear scenes (hook + climax kept), never two fear scenes in a row, at least M happy-side scenes, warm ending."""
    n = len(scenes)
    if n < 3:
        return scenes
    dc = CFG.get("drama", {})
    max_fear = int(dc.get("max_fear_scenes", 3))
    min_joy = min(n - 2, max(int(dc.get("min_happy_scenes", 4)), round(n * 0.35)))
    orig = [s.get("emotion", "neutral") for s in scenes]
    em = list(orig)
    for i, s in enumerate(scenes):
        if em[i] == "evil" and s.get("companion") != "scammer":
            em[i] = "suspicious"
    if em[-1] not in WARM_ENDS:
        em[-1] = "proud"
    if em[-2] in FEAR:
        em[-2] = "determined"
    fear = [i for i in range(n) if em[i] in FEAR]
    mid = n / 2
    keep = ([0] if 0 in fear else []) + sorted([i for i in fear if i != 0], key=lambda i: abs(i - mid))
    keep = set(keep[:max_fear])
    for i in fear:
        if i not in keep:
            em[i] = SOFTEN.get(em[i], "worried")
    for i in range(1, n):
        if em[i] in FEAR and em[i - 1] in FEAR:
            em[i] = SOFTEN.get(em[i], "worried")
    joy = sum(1 for e in em if e in JOY)
    k = 0
    for i in range(n - 2, 0, -1):  # relief and 'aha' live in the second half: fill from the back
        if joy >= min_joy:
            break
        if em[i] in JOY or em[i] in FEAR:
            continue
        nb = {em[i - 1], em[i + 1] if i + 1 < n else None}
        e = JOY_CYCLE[k % len(JOY_CYCLE)]
        if e in nb:
            e = _alt(JOY_CYCLE, nb)
        em[i] = e
        joy += 1
        k += 1
    for i in range(1, n):  # never the same face twice in a row
        if em[i] == em[i - 1]:
            grp = JOY_CYCLE if em[i] in JOY else MILD_CYCLE
            em[i] = _alt(grp, {em[i - 1], em[i + 1] if i + 1 < n else None})
    changed = 0
    for i, s in enumerate(scenes):
        if em[i] != orig[i]:
            s["emotion"] = em[i]
            s["camera"] = None  # re-picked by assign_cameras to match the new emotion
            changed += 1
            if em[i] in JOY and s.get("music") in ("tense", "sad"):
                s["music"] = "hopeful"
        if s["emotion"] in JOY and s.get("gesture") in ("cheek", "stop", "facepalm"):
            s["gesture"] = "cheer" if s["emotion"] in ("excited", "proud") else "open"
    if scenes[-1].get("gesture") not in ("cheer", "wave", "open", "point"):
        scenes[-1]["gesture"] = "cheer"
    log(f"  acting balanced: {changed} scene(s) adjusted; emotions: " + ", ".join(s["emotion"] for s in scenes))
    return scenes


# ---------------------------------------------------------------------------
# 2. PROP LAYOUT WITHOUT OVERLAP
# ---------------------------------------------------------------------------
PROP_EXT = {
    "coin_jar": (82, 260, 4), "coin_stack": (42, 200, 4), "piggy_bank": (120, 200, 4), "tea_stall": (141, 272, 4),
    "shop": (170, 262, 4), "wallet": (64, 100, 4), "sapling": (72, 300, 4), "umbrella": (150, 260, 20),
    "house": (118, 198, 4), "phone": (52, 102, 102), "calendar": (86, 94, 94), "graph_up": (114, 90, 90),
    "graph_down": (114, 90, 90), "lantern": (62, 142, 114), "clock": (78, 78, 78), "shield": (80, 102, 102),
    "money_coin": (94, 94, 94), "rupee_sign": (94, 94, 94), "warning_sign": (96, 100, 70),
    "envelope": (108, 64, 126), "credit_card": (102, 72, 72), "lock": (58, 80, 78), "magnifier": (100, 72, 104),
    "bank": (162, 272, 4),
}
BIG_GROUND = ("tea_stall", "shop", "bank")


def _prop_box(name, x, y, k):
    hw, up, dn = PROP_EXT.get(name, (100, 100, 100))
    return (x - (hw * 1.12 + 8) * k, y - (up * 1.12 + 8) * k, x + (hw * 1.12 + 8) * k, y + (dn * 1.12 + 8) * k)


def layout_props(sc, hero_x, comp_x):
    """Returns [(name, cx, cy, size, delay, is_ground)] with a guaranteed gap between every icon and the cast."""
    names = [n for n in sc.get("props", []) if n in PROPS]
    ground = [n for n in names if PROPS[n][1]][:2]
    floating = [n for n in names if not PROPS[n][1]][:2]
    sk = H / 1280.0
    gap = 26 * sk
    free = 0.5 if comp_x is not None else (0.74 if hero_x < 0.55 else 0.26)
    walk, jump = sc.get("action") == "walk", sc.get("action") == "jump"
    cap_bottom = H * (0.31 if len(sc.get("caption", "")) > 30 else 0.265)
    hero_top = H * (0.46 if jump else 0.52)
    occ = [(0.0, 0.0, float(W), cap_bottom)]
    if walk:
        occ.append((W * 0.15, hero_top, W * 0.85, H * 0.965))
    else:
        occ.append((W * hero_x - 105, hero_top, W * hero_x + 105, H * 0.965))
    if comp_x is not None:
        occ.append((W * comp_x - 105, H * 0.52, W * comp_x + 105, H * 0.965))

    def fits(b):
        if b[0] < W * 0.03 or b[2] > W * 0.97 or b[3] > H * 0.975 or b[1] < 0:
            return False
        return all(not (b[0] < o[2] + gap and b[2] > o[0] - gap and b[1] < o[3] + gap and b[3] > o[1] - gap) for o in occ)

    def place(name, pref, ys, base, mults):
        xs = sorted(np.arange(0.10, 0.905, 0.02), key=lambda v: abs(v - pref))
        for m in mults:
            k = base * m * sk
            for x in xs:
                for yy in ys:
                    b = _prop_box(name, W * x, H * yy, k)
                    if fits(b):
                        occ.append(b)
                        return W * x, H * yy, base * m
        return None

    out = []
    G_YS, F_YS = [0.925, 0.89], [0.40, 0.46, 0.36, 0.43]
    for i, n in enumerate(ground):
        base = 0.82 if comp_x is not None else (1.30 if i == 0 else 0.80)
        if n in BIG_GROUND:
            base *= 0.62 if comp_x is not None else 0.80
        got = place(n, free, G_YS, base, (1.0, 0.85, 0.72, 0.6, 0.5))
        if got is None:  # no floor space left: show it small, like a thought bubble above the heads
            got = place(n, free, F_YS, base * 0.6, (1.0, 0.85, 0.7))
            is_g = False
        else:
            is_g = True
        if got:
            out.append((n, got[0], got[1], got[2], 0.25 + 0.3 * i, is_g))
    for i, n in enumerate(floating):
        pref = free if i == 0 else 0.5 + (0.5 - free) * 0.6
        base = 0.78 if len(floating) > 1 else 0.9
        got = place(n, pref, F_YS, base, (1.0, 0.85, 0.72, 0.6))
        if got:
            out.append((n, got[0], got[1], got[2], 0.4 + 0.3 * i, False))
    return out


# ---------------------------------------------------------------------------
# 3. TRANSITIONS, DEPTH PARALLAX, GRADING, SPEED LINES, SEAL
# ---------------------------------------------------------------------------
def reveal_field(rng, style="bleed"):
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)

    def noise(hh, ww):
        n = cv2.resize(rng.random((hh, ww)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
        return (n - n.min()) / (n.max() - n.min() + 1e-6)

    if style == "bleed":
        cy, cx = rng.uniform(0.3, 0.7) * H, rng.uniform(0.3, 0.7) * W
        d = np.sqrt((Y - cy) ** 2 + (X - cx) ** 2)
        d /= d.max()
        return 0.55 * d + 0.45 * noise(H // 28 + 2, W // 28 + 2)
    if style == "circle":
        d = np.sqrt((Y - H * 0.55) ** 2 + (X - W * 0.5) ** 2)
        d /= d.max()
        return 0.80 * d + 0.20 * noise(H // 30 + 2, W // 30 + 2)
    if style in ("wipe_lr", "wipe_rl"):
        f = X / W if style == "wipe_lr" else 1 - X / W
        return 0.74 * f + 0.26 * noise(H // 9 + 2, 4)
    if style in ("wipe_up", "wipe_down"):
        f = 1 - Y / H if style == "wipe_up" else Y / H
        return 0.74 * f + 0.26 * noise(4, W // 9 + 2)
    f = (X / W + Y / H) / 2  # diag
    return 0.74 * f + 0.26 * noise(H // 24 + 2, W // 24 + 2)


def make_depth(frame):
    """Pseudo depth map in screen space (-1 far ... +1 near): lower in the picture and darker = nearer."""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gb = cv2.GaussianBlur(g, (0, 0), 30)
    yy = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    d = 0.6 * yy + 0.4 * (1 - gb)
    d = (d - d.min()) / (d.max() - d.min() + 1e-6)
    return np.ascontiguousarray((d * 2 - 1).astype(np.float32))


def apply_parallax(cur, dep, bx, by, move, u, amp, zamp):
    s, fx, fy, _r, _e, s0 = camera_params(move, u)
    dx = amp * (fx - 0.5) * 2.0
    dy = amp * 0.5 * (fy - 0.5) * 2.0
    z = zamp * (s0 - s)
    mx = bx + dep * dx - (bx - W / 2) * dep * z
    my = by + dep * dy - (by - H / 2) * dep * z
    return cv2.remap(cur, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


GRADES = {  # B, G, R gain, contrast, brightness
    "tense": (1.05, 0.98, 0.92, 1.08, -4), "mystery": (1.07, 1.0, 0.94, 1.02, -6), "sad": (1.06, 1.0, 0.90, 0.95, -2),
    "hopeful": (0.93, 1.0, 1.07, 1.02, 6), "upbeat": (0.95, 1.02, 1.06, 1.05, 4), "triumphant": (0.90, 1.0, 1.10, 1.06, 6),
    "calm": (1.0, 1.0, 1.0, 1.0, 0),
}


def make_grade_lut(mood):
    b, g, r, con, br = GRADES.get(mood, GRADES["calm"])
    x = np.arange(256, dtype=np.float32)
    base = (x - 128) * con + 128 + br
    lut = np.stack([np.clip(base * b, 0, 255), np.clip(base * g, 0, 255), np.clip(base * r, 0, 255)], axis=1)
    return lut.astype(np.uint8).reshape(256, 1, 3)


def make_speed_lines(seed):
    """Manga-style radial lines as a multiplier image (255 = unchanged)."""
    r = np.random.default_rng(seed)
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = W / 2, H * 0.55
    ang = np.arctan2(Y - cy, X - cx)
    n = 110
    spokes = r.random(n) > 0.55
    idx = ((ang + np.pi) / (2 * np.pi) * n).astype(np.int32) % n
    dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2) / np.sqrt(cx ** 2 + cy ** 2)
    m = np.clip((dist - 0.45) / 0.35, 0, 1) * spokes[idx]
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.2)
    mult = (255 - m * 190).astype(np.uint8)
    return np.ascontiguousarray(np.repeat(mult[..., None], 3, axis=2))


def make_seal(name, lang):
    letters = "".join(w[0].upper() for w in re.findall(r"[A-Za-z0-9]+", name))[:4] or "MP"
    size = 132
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((4, 4, size - 5, size - 5), radius=18, fill=(205, 52, 45, 236))
    d.rounded_rectangle((12, 12, size - 13, size - 13), radius=12, outline=(250, 236, 226, 255), width=3)
    font = font_for("en", 50)
    rows = [letters[:2], letters[2:]] if len(letters) > 2 else [letters]
    lh = 56
    y0 = (size - lh * len(rows)) / 2 + 2
    for i, row in enumerate(rows):
        try:
            tw = d.textlength(row, font=font)
        except Exception:  # noqa: BLE001
            tw = 30 * len(row)
        d.text(((size - tw) / 2, y0 + i * lh), row, font=font, fill=(250, 236, 226, 255))
    img = img.rotate(8, resample=Image.BICUBIC, expand=True)
    arr = np.asarray(img).astype(np.float32) / 255.0
    return {"bgr": (arr[..., 2::-1] * 255).astype(np.uint8).copy(), "a": arr[..., 3].copy()}


def blend_rgba(dst, bgr, a, x, y):
    h, w = a.shape
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    aa = a[y0 - y:y1 - y, x0 - x:x1 - x][..., None]
    roi = dst[y0:y1, x0:x1].astype(np.float32)
    dst[y0:y1, x0:x1] = np.clip(roi * (1 - aa) + bgr[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32) * aa, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 4. PARTICLES (adds embers and ink dust)
# ---------------------------------------------------------------------------
class Particles:
    ALPHA = {"petals": 0.92, "snow": 0.85, "rain": 0.45, "coins": 0.95, "fireflies": 0.85, "lanterns": 0.62,
             "leaves": 0.92, "embers": 0.90, "ink_dust": 0.55}
    COUNT = {"petals": 48, "snow": 110, "rain": 150, "coins": 26, "fireflies": 40, "lanterns": 7, "leaves": 36,
             "embers": 46, "ink_dust": 70}

    def __init__(self, kind, seed):
        self.kind = kind
        self.n = self.COUNT.get(kind, 0)
        r = np.random.default_rng(seed)
        self.x, self.y = r.random(self.n) * W, r.random(self.n) * H
        self.s, self.ph = r.uniform(0.6, 1.4, self.n), r.random(self.n) * 6.28

    def draw(self, frame, t):
        if not self.n:
            return
        ov = frame.copy()
        for i in range(self.n):
            s, ph = self.s[i], self.ph[i]
            k = self.kind
            if k == "petals":
                x = (self.x[i] + 26 * t + 34 * np.sin(t * 1.3 + ph)) % W
                y = (self.y[i] + 44 * s * t) % H
                cv2.ellipse(ov, (int(x), int(y)), (int(10 * s), int(5 * s)), float(np.degrees(ph + t * 1.6)), 0, 360, (206, 186, 246), -1, cv2.LINE_AA)
            elif k == "snow":
                x = (self.x[i] + 16 * np.sin(t * 0.8 + ph)) % W
                y = (self.y[i] + 58 * s * t) % H
                cv2.circle(ov, (int(x), int(y)), max(1, int(3 * s)), (255, 255, 255), -1, cv2.LINE_AA)
            elif k == "coins":
                x = (self.x[i] + 20 * np.sin(t * 0.9 + ph)) % W
                y = (self.y[i] + 95 * s * t) % H
                rx = max(1.5, 9 * s * abs(np.cos(ph + t * 4.2)))
                cv2.ellipse(ov, (int(x), int(y)), (int(rx), int(9 * s)), 0, 0, 360, GOLD, -1, cv2.LINE_AA)
                cv2.ellipse(ov, (int(x), int(y)), (int(rx), int(9 * s)), 0, 0, 360, (30, 90, 140), 1, cv2.LINE_AA)
            elif k == "fireflies":
                x = (self.x[i] + 34 * np.sin(t * 0.7 + ph)) % W
                y = (self.y[i] + 26 * np.cos(t * 0.9 + ph * 1.3)) % H
                br = 0.5 + 0.5 * np.sin(t * 2.4 + ph * 3)
                cv2.circle(ov, (int(x), int(y)), int(2 + 2 * br * s), (int(150 + 100 * br), 240, 255), -1, cv2.LINE_AA)
                cv2.circle(ov, (int(x), int(y)), int(7 + 5 * br), (110, 200, 240), 1, cv2.LINE_AA)
            elif k == "lanterns":
                x = (self.x[i] + 22 * np.sin(t * 0.5 + ph)) % W
                y = (self.y[i] - 46 * s * t) % (H + 160) - 80
                r0 = int(16 * s + 6)
                cv2.circle(ov, (int(x), int(y)), int(r0 * 1.5), (150, 215, 250), -1, cv2.LINE_AA)
                cv2.ellipse(ov, (int(x), int(y)), (r0, int(r0 * 1.3)), 0, 0, 360, (56, 66, 222), -1, cv2.LINE_AA)
                cv2.ellipse(ov, (int(x), int(y)), (r0, int(r0 * 1.3)), 0, 0, 360, INK, 1, cv2.LINE_AA)
            elif k == "leaves":
                x = (self.x[i] + 40 * t + 46 * np.sin(t * 1.1 + ph)) % W
                y = (self.y[i] + 38 * s * t + 14 * np.sin(t * 2 + ph)) % H
                colr = ((72, 150, 84), (52, 140, 200), (60, 170, 220))[i % 3]
                cv2.ellipse(ov, (int(x), int(y)), (int(11 * s), int(5 * s)), float(np.degrees(ph + t * 2.2)), 0, 360, colr, -1, cv2.LINE_AA)
            elif k == "embers":  # glowing sparks rising from below
                x = (self.x[i] + 30 * np.sin(t * 1.1 + ph)) % W
                y = (self.y[i] - 80 * s * t) % H
                fl = 0.6 + 0.4 * np.sin(t * 9 + ph * 5)
                cv2.circle(ov, (int(x), int(y)), int(2 + 2.5 * s * fl), (60, int(130 + 80 * fl), 255), -1, cv2.LINE_AA)
                cv2.circle(ov, (int(x), int(y)), int(6 + 4 * fl), (40, 90, 220), 1, cv2.LINE_AA)
            elif k == "ink_dust":  # slow drifting ink specks
                x = (self.x[i] + 14 * np.sin(t * 0.5 + ph) + 9 * t) % W
                y = (self.y[i] + 10 * np.cos(t * 0.4 + ph) - 7 * s * t) % H
                cv2.circle(ov, (int(x), int(y)), max(1, int(2.2 * s)), (52, 48, 46), -1, cv2.LINE_AA)
            else:  # rain
                x = (self.x[i] - 120 * t) % W
                y = (self.y[i] + 900 * s * t) % H
                cv2.line(ov, (int(x), int(y)), (int(x - 15), int(y + 34 * s)), (214, 214, 214), 1, cv2.LINE_AA)
        a = self.ALPHA.get(self.kind, 0.8)
        cv2.addWeighted(ov, a, frame, 1 - a, 0, frame)


# ---------------------------------------------------------------------------
# 5. PICTURES: museum art for every scene, topic photos, no repeats
# ---------------------------------------------------------------------------
MOTIFS = [
    (("bank", "vault", "branch", "lobby", "teller"), ["castle gate", "storehouse", "merchant house"]),
    (("scam", "fraud", "fake", "phishing", "trick", "spoof", "impersonat", "identity", "scammer"), ["fox", "mask", "night mist"]),
    (("urgent", "urgency", "panic", "rush", "deadline", "clock", "pressure", "hurry"), ["storm", "bridge in rain", "waves"]),
    (("coin", "money", "cash", "dollar", "price", "cost", "fee", "paycheck", "wallet"), ["merchant", "rice market", "coins"]),
    (("stock", "market", "trading", "exchange", "share", "index", "earnings", "ipo", "listing", "prospectus"), ["market", "harbor boats", "merchant ships"]),
    (("loss", "drop", "fall", "selloff", "debt", "interest", "balance", "crash"), ["waterfall", "autumn leaves", "sinking boat"]),
    (("save", "saving", "budget", "plan", "growth", "retire", "goal"), ["sunrise", "cherry blossom", "spring mountain"]),
    (("phone", "text", "message", "email", "call", "link"), ["messenger", "letter", "bridge in rain"]),
    (("check", "verify", "protect", "security", "lock", "safe", "shield"), ["castle gate", "temple gate", "lantern"]),
    (("crowd", "street", "mall", "subway", "city"), ["festival", "street", "ferry"]),
    (("secret", "hidden", "nobody", "truth", "twist"), ["moon", "lantern", "mist"]),
    (("warning", "danger", "risk", "red flag", "alert"), ["tiger", "thunder", "dragon"]),
]


def motif_queries(sc):
    blob = " ".join([sc.get("stock_query", ""), " ".join(sc.get("keywords", [])), sc.get("caption", ""), sc.get("narration", "")]).lower()
    out = []
    for words, motifs in MOTIFS:
        if any(w in blob for w in words):
            out += [m for m in motifs if m not in out]
        if len(out) >= 5:
            break
    return out[:5]


def b_dhash(img):
    small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).flatten()


def b_is_dup(img, hashes, thr=8):
    h = b_dhash(img)
    return any(np.count_nonzero(h != o) <= thr for o in hashes), h


_OV_TOKEN = {"t": None, "exp": 0.0}
_PH_FAILS: dict = {}
import sys as _sys
_THIS = _sys.modules[__name__]
_COMP_MOUTH = False  # True when studio_world lets the speaking companion move the mouth
CLIPS_REF: dict = {}   # id(scene) -> list of restyled video frames (filled by studio_world)
_WORLD = None         # the studio_world module (set in install)
_ART_DEADLINE = 0.0
ART_SRC_B = ["aic", "cleveland", "met", "commons", "openverse"]


def _ov_headers():
    h = dict(UA)
    cid, sec = os.environ.get("OPENVERSE_CLIENT_ID"), os.environ.get("OPENVERSE_CLIENT_SECRET")
    if cid and sec:  # optional free key: much higher rate limit than anonymous
        if not _OV_TOKEN["t"] or time.time() > _OV_TOKEN["exp"]:
            r = requests.post("https://api.openverse.org/v1/auth_tokens/token/", timeout=20,
                              data={"grant_type": "client_credentials", "client_id": cid, "client_secret": sec})
            r.raise_for_status()
            j = r.json()
            _OV_TOKEN.update(t=j["access_token"], exp=time.time() + int(j.get("expires_in", 3600)) - 60)
        h["Authorization"] = "Bearer " + _OV_TOKEN["t"]
    return h


def _ov_search(q, category):
    r = requests.get("https://api.openverse.org/v1/images/", headers=_ov_headers(), timeout=20,
                     params={"q": q, "category": category, "license": "cc0,pdm,by", "page_size": 20, "mature": "false"})
    r.raise_for_status()
    out = []
    for d in r.json().get("results", []):
        if not d.get("url"):
            continue
        who = d.get("creator") or "Unknown"
        lic = (d.get("license") or "").upper() + " " + (d.get("license_version") or "")
        credit = f"{(d.get('title') or 'Image')[:70]} - {who}, via Openverse ({lic.strip()}) {d.get('foreign_landing_url') or ''}".strip()
        out.append({"uid": f"ov:{d.get('id')}", "url": d["url"], "alt": [d.get("thumbnail")], "w": d.get("width") or 0,
                    "h": d.get("height") or 0, "credit": credit})
    return out


def _cands_openverse(q, style):
    kw = {"japanese": "ukiyo-e", "chinese": "chinese painting", "any": "painting"}.get(style, "painting")
    return _ov_search(f"{q} {kw}", "digitized_artwork")


def _cands_commons_b(q, style):
    kws = {"japanese": ["ukiyo-e", "Hiroshige", "Hokusai"], "chinese": ["Chinese ink painting", "Chinese landscape scroll"], "any": ["painting", "ukiyo-e"]}
    pool = kws.get(style, kws["any"])
    kw = pool[sum(map(ord, q)) % len(pool)]
    r = requests.get("https://commons.wikimedia.org/w/api.php", headers=UA, timeout=15, params={
        "action": "query", "format": "json", "generator": "search", "gsrnamespace": 6, "gsrlimit": 30,
        "gsrsearch": f"{kw} {q} filetype:bitmap", "prop": "imageinfo", "iiprop": "url|extmetadata|size|mime", "iiurlwidth": 1200})
    r.raise_for_status()
    out = []
    for pg in sorted((r.json().get("query") or {}).get("pages", {}).values(), key=lambda p: p.get("index", 0)):
        ii = (pg.get("imageinfo") or [{}])[0]
        md = ii.get("extmetadata") or {}
        lic = ((md.get("LicenseShortName") or {}).get("value") or "").lower()
        if ii.get("mime") == "image/jpeg" and (ii.get("width") or 0) >= 900 and ii.get("thumburl") and ("public domain" in lic or "cc0" in lic or lic.startswith("pd")):
            who = re.sub(r"<[^>]+>", "", (md.get("Artist") or {}).get("value", "") or "Unknown artist").strip()[:60]
            title = re.sub(r"^File:|\.\w+$", "", pg.get("title", "artwork"))[:70]
            out.append({"uid": f"wc:{pg.get('pageid')}", "url": ii["thumburl"], "w": ii.get("thumbwidth") or 0, "h": ii.get("thumbheight") or 0,
                        "credit": f"{title} - {who}, Wikimedia Commons (public domain) {ii.get('descriptionurl', '')}".strip()})
    return out


_BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "image/avif,image/webp,image/jpeg,image/*;q=0.8,*/*;q=0.5",
    "Referer": "https://www.artic.edu/",
}


def _dl_aic(url):
    """The Art Institute image server (Cloudflare) refuses many datacenter / bot requests: send browser-like headers, try a smaller size."""
    last = None
    for u in (url, url.replace("/full/843,/", "/full/600,/")):
        r = requests.get(u, headers=_BROWSER_HEADERS, timeout=40)
        if r.status_code == 200:
            return r.content
        last = RuntimeError(f"{r.status_code} for {u[:70]}")
    raise last


def _download_cand(c):
    if c.get("oid"):
        return _art_download(c)
    last = None
    for u in [c.get("url")] + list(c.get("alt") or []):
        if not u:
            continue
        try:
            data = _dl_aic(u) if "artic.edu" in u else _dl(u)
            time.sleep(0.3)
            return data, c["credit"]
        except Exception as e:  # noqa: BLE001
            last = e
    raise last or RuntimeError("no downloadable url")


def pick_art(si, sc, used, seed, hashes=None):
    """Museum painting for a scene: Gemini motifs -> finance-to-classical motifs -> mood motifs -> safe generic subject."""
    style = sc.get("art_style") if sc.get("art_style") in STYLE_WORD else "any"
    queries = list(sc.get("art_queries") or []) + motif_queries(sc) + MOOD_MOTIFS.get(sc.get("music", "calm"), []) + [MET_GENERIC[(seed + si) % len(MET_GENERIC)]]
    queries = list(dict.fromkeys(q for q in queries if q))[:8]
    for qi, q in enumerate(queries):
        if time.time() > _ART_DEADLINE:
            log("  museum search time budget used up")
            return None
        k = (seed + si + qi) % len(ART_SRC_B)
        for src in ART_SRC_B[k:] + ART_SRC_B[:k]:
            if SRC_FAILS.get(src, 0) >= 3:
                continue
            try:
                cands = [c for c in CAND_FUNCS[src](q, style) if c["uid"] not in used]
            except Exception as e:  # noqa: BLE001
                SRC_FAILS[src] = SRC_FAILS.get(src, 0) + 1
                log(f"  {src} search failed for '{q}': {str(e)[:90]}")
                continue
            if not cands:
                continue
            cands.sort(key=lambda c: 0 if (c["h"] and c["w"] and c["h"] >= c["w"] * 0.95) else 1)
            top = cands[:6]
            off = (seed + si) % len(top)
            for c in (top[off:] + top[:off])[:2]:
                try:
                    data, credit = _download_cand(c)
                except Exception as e:  # noqa: BLE001
                    log(f"  {src} download failed: {str(e)[:90]}")
                    SRC_FAILS[src] = SRC_FAILS.get(src, 0) + (3 if "403" in str(e) else 1)  # blocked source: skip it for the rest of the run
                    continue
                return data, credit, c["uid"], src, q
    return None


# ---- topic photos (any free source) -> ink painting ----
def _ph_pexels(q, seed):
    key = os.environ.get("PEXELS_API_KEY")
    if not key:
        return []
    r = requests.get("https://api.pexels.com/v1/search", headers={"Authorization": key}, timeout=25,
                     params={"query": q, "orientation": "portrait", "per_page": 15})
    r.raise_for_status()
    return [{"uid": f"pex:{p['id']}", "url": p["src"].get("large2x") or p["src"]["large"],
             "credit": f"Photo by {p.get('photographer', 'Pexels')} on Pexels ({p.get('url', '')})"} for p in r.json().get("photos", [])]


def _ph_pixabay(q, seed):
    key = os.environ.get("PIXABAY_API_KEY")
    if not key:
        return []
    r = requests.get("https://pixabay.com/api/", timeout=25, headers=UA,
                     params={"key": key, "q": q, "image_type": "photo", "orientation": "vertical", "safesearch": "true", "per_page": 30, "min_width": 700})
    r.raise_for_status()
    return [{"uid": f"pxb:{h['id']}", "url": h.get("largeImageURL") or h.get("webformatURL"),
             "credit": f"Photo by {h.get('user', 'Pixabay')} on Pixabay ({h.get('pageURL', '')})"} for h in r.json().get("hits", [])]


def _ph_unsplash(q, seed):
    key = os.environ.get("UNSPLASH_ACCESS_KEY")
    if not key:
        return []
    r = requests.get("https://api.unsplash.com/search/photos", timeout=25, headers={"Authorization": f"Client-ID {key}", **UA},
                     params={"query": q, "orientation": "portrait", "per_page": 20})
    r.raise_for_status()
    return [{"uid": f"uns:{p['id']}", "url": p["urls"].get("regular"),
             "credit": f"Photo by {(p.get('user') or {}).get('name', 'Unsplash')} on Unsplash ({(p.get('links') or {}).get('html', '')})"} for p in r.json().get("results", [])]


def _ph_openverse(q, seed):
    return _ov_search(q, "photograph")


def _ph_commons(q, seed):
    got = fetch_commons(q, seed)
    return [] if not got else [{"uid": f"wcp:{hash(got[1]) & 0xffffff}", "_data": got[0], "credit": got[1]}]


PHOTO_PROVIDERS = {"pexels": _ph_pexels, "pixabay": _ph_pixabay, "unsplash": _ph_unsplash, "openverse": _ph_openverse, "commons": _ph_commons}


def _ink_sumi(img):
    """Photograph -> sumi-e (Chinese ink wash) style: washed tones, brush-line edges, soft colour, rice paper."""
    h, w = img.shape[:2]
    s = 1100 / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
    st = cv2.stylization(img, sigma_s=50, sigma_r=0.30)
    g = cv2.cvtColor(st, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    wash = cv2.GaussianBlur(np.floor(cv2.GaussianBlur(g, (0, 0), 3) * 6) / 6 + 1 / 12, (0, 0), 2.2)
    dog = cv2.GaussianBlur(g, (0, 0), 1.0) - cv2.GaussianBlur(g, (0, 0), 2.6)
    lines = np.clip(-dog * 14.0, 0, 1)[..., None]
    hsv = cv2.cvtColor(st, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= 0.38
    soft = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32) / 255.0
    gray3 = wash[..., None] * np.array([0.95, 0.97, 1.0], np.float32)
    out = 0.58 * soft + 0.42 * gray3
    out = out * (1 - 0.55 * lines)
    out = 0.12 + 0.88 * out
    out *= PAPER
    out *= paper_texture(w, h, 11)
    return np.clip(out * 255, 0, 255).astype(np.uint8)


def _ink_woodblock(img):
    """Photograph -> Japanese woodblock (ukiyo-e) style: flat muted colour blocks, bold dark outlines, indigo sky, paper and wood grain."""
    h, w = img.shape[:2]
    s = 900 / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
    sm = cv2.pyrMeanShiftFiltering(img, 10, 26)
    small = cv2.resize(sm, (160, max(8, int(160 * h / w))), interpolation=cv2.INTER_AREA)
    Z = small.reshape(-1, 3).astype(np.float32)
    _, _, centers = cv2.kmeans(Z, 7, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0), 2, cv2.KMEANS_PP_CENTERS)
    full = sm.reshape(-1, 3).astype(np.float32)
    dist = np.stack([((full - c) ** 2).sum(1) for c in centers], axis=1)
    q = centers[dist.argmin(1)].reshape(h, w, 3).astype(np.uint8)
    hsv = cv2.cvtColor(q, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= 0.66
    out = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32) / 255.0
    out = out * 0.86 + PAPER * 0.14
    g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    dog = cv2.GaussianBlur(g, (0, 0), 1.2) - cv2.GaussianBlur(g, (0, 0), 3.0)
    lines = np.clip(-dog * 11.0, 0, 1)[..., None]
    out = out * (1 - 0.70 * lines) + np.array([0.10, 0.08, 0.07], np.float32) * 0.70 * lines
    gh = int(h * 0.30)  # bokashi: indigo gradient in the sky
    grad = np.linspace(0.26, 0.0, gh, dtype=np.float32)[:, None, None]
    out[:gh] = out[:gh] * (1 - grad) + np.array([0.47, 0.27, 0.17], np.float32) * grad
    rn = np.random.default_rng(5).random((h, w)).astype(np.float32)
    grain = 1 + 0.05 * (cv2.GaussianBlur(rn, (0, 0), sigmaX=18, sigmaY=0.8) - 0.5) * 4
    out *= paper_texture(w, h, 11) * grain[..., None]
    return np.clip(out * 255, 0, 255).astype(np.uint8)


def ink_paint(img, style=None):
    """style 'japanese' = woodblock print, anything else = Chinese ink wash."""
    if style == "japanese":
        try:
            return _ink_woodblock(img)
        except Exception as e:  # noqa: BLE001
            log(f"  woodblock style failed, using ink wash: {str(e)[:80]}")
    return _ink_sumi(img)


def _topic_photo(sc, seed, hashes, style=None):
    src_cfg = CFG["image_sources"]
    queries = [q for q in (sc.get("stock_query"), " ".join(sc.get("keywords", [])[:2])) if q]
    for q in queries:
        for prov in ("pexels", "pixabay", "unsplash", "openverse", "commons"):
            if not src_cfg.get(prov) or _PH_FAILS.get(prov, 0) >= 3:
                continue
            try:
                cands = PHOTO_PROVIDERS[prov](q, seed)
            except Exception as e:  # noqa: BLE001
                _PH_FAILS[prov] = _PH_FAILS.get(prov, 0) + 1
                log(f"  {prov} failed for '{q}': {str(e)[:100]}")
                continue
            if not cands:
                continue
            off = seed % len(cands)
            for c in (cands[off:] + cands[:off])[:3]:
                try:
                    data = c.get("_data") or _dl(c["url"])
                except Exception as e:  # noqa: BLE001
                    log(f"  {prov} download failed: {str(e)[:80]}")
                    continue
                dec = decode(data)
                if dec is None:
                    continue
                st_ = style if style in ("japanese", "chinese") else ("japanese" if seed % 2 else "chinese")
                img = ink_paint(dec, st_)
                dup, hh = b_is_dup(img, hashes)
                if dup:
                    continue
                return img, hh, c["credit"], prov
    return None

# ---- painted subject: an actual Japanese / Chinese PAINTING of the scene's subject (bank, phone, card...), not a photo ----
_PAINT_DEADLINE = 0.0
STYLE_JP = ("Japanese ukiyo-e woodblock print in the style of Hiroshige and Hokusai, flat colour blocks, bold dark outlines, "
            "washi paper texture, muted indigo, ochre and vermilion palette, hand-carved look")
STYLE_CN = ("Chinese ink wash painting (shuimohua) on aged silk, soft brush strokes, drifting mist, restrained palette of black ink "
            "with pale blue-grey and one small red seal")
SUBJECT_ART = [
    (("bank", "vault", "branch", "teller", "lobby"), "a grand bank building with stone columns, a heavy iron vault door and a coin-marked signboard"),
    (("phone", "text", "sms", "message", "call", "app", "smartphone"), "a smartphone glowing with an alert on a wooden table, a paper lantern beside it"),
    (("credit", "card", "debit", "payment"), "a credit card lying on a lacquer tray beside a small abacus"),
    (("laptop", "computer", "website", "email", "online", "password", "login"), "a laptop with a glowing screen on a low desk, a paper lantern and a teacup"),
    (("stock", "exchange", "trading", "market", "chart", "shares", "earnings", "index"), "a bustling rice-exchange hall with tall wooden scoreboards, charts drawn on hanging scrolls, no people"),
    (("ipo", "prospectus", "filing", "listing", "document", "contract"), "a thick stack of bound documents with a red wax seal on a writing desk beside an ink stone"),
    (("wallet", "cash", "money", "coin", "dollar", "paycheck", "salary", "savings", "budget"), "a cloth purse spilling gold coins on a lacquer table, an abacus and a ledger beside it"),
    (("loan", "debt", "bill", "invoice", "interest", "mortgage", "rent"), "a ledger book and a stack of bills weighed down by a stone seal, a brush and ink stone"),
    (("scam", "fraud", "fake", "phishing", "trick", "spoof"), "a fox mask resting on a smartphone on a dark wooden table lit by a single paper lantern, mist in the background"),
    (("lock", "security", "safe", "shield", "protect", "verify"), "a heavy wooden gate with a large iron lock and a lantern, a samurai-style shield leaning beside it"),
    (("house", "home", "apartment", "kitchen"), "a traditional house with warm lit windows at dusk and a laptop glimpsed on a desk inside"),
    (("clock", "deadline", "urgent", "time"), "a large temple water-clock and an hourglass beside a burning incense stick"),
    (("insurance", "retire", "pension", "401"), "a sturdy pine tree sheltering a small house under a big paper umbrella"),
]


def _subject_for(sc):
    blob = " ".join([sc.get("stock_query", ""), " ".join(sc.get("keywords", [])), sc.get("caption", "")]).lower()
    for words, desc in SUBJECT_ART:
        if any(w in blob for w in words):
            return desc
    return (sc.get("stock_query") or "a quiet street at dusk") + ", drawn as a traditional East Asian scene"


SUMI_PREMIUM = ("Cinematic Japanese sumi-e ink-wash landscape painting with manga-inspired environmental detailing. Dramatic black ink brush-painted mountains, "
                "traditional monochrome Japanese architectural details, atmospheric white mist and fog between distant mountains, deep charcoal shadows and expressive "
                "black brush strokes, rich amber, burnt orange and golden sunset clouds, selective orange highlights against predominantly black and white artwork, "
                "traditional rice-paper texture and hand-painted watercolor details, strong foreground, middle-ground and distant background separation, "
                "dramatic cinematic lighting, atmospheric perspective, high contrast professional editorial illustration")
MOOD_SKY_WORDS = {"tense": "stormy deep burnt-orange sky", "mystery": "pale moonlit amber glow", "sad": "cold grey sky with one faint orange sun",
                  "hopeful": "bright golden sunrise", "upbeat": "warm golden afternoon", "triumphant": "glorious blazing orange sunset", "calm": "soft amber dusk"}


def _paint_prompt(sc, style):
    if CFG.get("world", {}).get("premium_prompt", True):
        return (f"{SUMI_PREMIUM}. {MOOD_SKY_WORDS.get(sc.get('music') or 'calm', 'soft amber dusk')}. Scene focus: {_subject_for(sc)}, placed small in the middle ground "
                "of the landscape. Vertical 9:16 composition with an open flat misty ground area across the lower third. "
                "NO people, NO faces, NO text, NO letters, NO logos, NO watermark.")
    base = STYLE_JP if style == "japanese" else STYLE_CN
    return (f"{base}. Subject: {_subject_for(sc)}. The subject must be clearly recognisable. Atmosphere: {sc.get('music') or 'calm'} mood. "
            "Vertical 9:16 composition with an open flat ground area across the lower third. NO people, NO faces, NO text, NO letters, NO logos, NO watermark.")


def _ai_painting(sc, seed, hashes, style, idx):
    """A fresh painting of the scene subject (free Pollinations image model). Faces are rejected by decode(). None if it fails."""
    if time.time() > _PAINT_DEADLINE or _PH_FAILS.get("pollinations", 0) >= 3:
        return None
    st_ = style if style in ("japanese", "chinese") else ("japanese" if idx % 2 == 0 else "chinese")
    prompt = _paint_prompt(sc, st_)
    for attempt in range(2):
        try:
            data = with_deadline(85, lambda: _pollinations(prompt, seed + attempt * 7919))
        except Exception as e:  # noqa: BLE001
            _PH_FAILS["pollinations"] = _PH_FAILS.get("pollinations", 0) + 1
            log(f"  painting service failed: {str(e)[:100]}")
            return None
        dec = decode(data)  # returns None when a face is found
        if dec is None:
            continue
        cand = smart_cover(art_grade(dec, seed), int(W * 1.3), int(H * 1.3))
        dup, hh = b_is_dup(cand, hashes)
        if dup:
            continue
        return cand, hh
    return None


def get_backgrounds(story, seed, demo, have_gemini, used_art=None):
    global _ART_DEADLINE, _ILLUS_DEADLINE, _PAINT_DEADLINE
    _PAINT_DEADLINE = time.time() + float(CFG.get("boost", {}).get("painting_time_budget_s", 600))
    _ART_DEADLINE = time.time() + float(CFG.get("art_time_budget_s", 240))
    _ILLUS_DEADLINE = time.time() + float(CFG.get("illustrated_time_budget_s", 480))
    illus = bool(CFG.get("boost", {}).get("illustrated_mode", False))
    ai_left = int(CFG.get("illustrated_max_images", 10))
    scenes = story["scenes"]
    rng = random.Random(seed)
    src_cfg = CFG["image_sources"]
    art_all = bool(CFG.get("boost", {}).get("art_for_all_scenes", True))
    related_first = bool(CFG.get("boost", {}).get("related_first", False))  # real photos painted over: OFF
    subject_paint = bool(CFG.get("boost", {}).get("subject_painting", True))
    paint_left = int(CFG.get("boost", {}).get("painting_max_images", 13))
    used = set(used_art or set())
    new_ids, credits, bgs, hashes = [], [], [], []
    for i, sc in enumerate(scenes):
        img, src, kind = None, "procedural", scene_kind(sc)
        if not demo:
            a = find_asset(sc["keywords"])
            if a is not None:
                img, src = cv2.imread(str(a)), "asset"
            if img is None and illus and ai_left > 0:
                got = _ai_illustration(sc, seed + i * 13, hashes)
                if got:
                    img, hh = got
                    src, sc["_ai"] = "AI illustration", True
                    hashes.append(hh)
                    ai_left -= 1
            wmode = CFG.get("world", {}).get("mode", "world")  # animated layered sumi-e world: world = every scene, mix = 2 of 3, art = pictures only
            if img is None and _WORLD is not None and wmode in ("world", "mix") and not (wmode == "mix" and i % int(CFG.get("world", {}).get("mix_every", 2)) == int(CFG.get("world", {}).get("mix_every", 2)) - 1):
                try:
                    img = _WORLD.world_background(sc, seed + i * 17, int(W * 1.3), int(H * 1.3))
                    sc["_world"], sc["_wseed"] = True, int(seed + i * 17)
                    src = "animated sumi world"
                except Exception as e:  # noqa: BLE001
                    log(f"  world background failed: {str(e)[:100]}")
                    img = None
            if img is None and subject_paint and paint_left > 0:  # a real painting of the subject (bank, phone, card...)
                got = _ai_painting(sc, seed + i * 31, hashes, sc.get("art_style"), i)
                if got:
                    img, hh = got
                    src = "painted subject"
                    hashes.append(hh)
                    paint_left -= 1
            tried_photo = False
            if img is None and related_first and kind != "nature":  # the real subject (bank, phone, card...) painted as ukiyo-e / ink wash
                tried_photo = True
                got = _topic_photo(sc, seed + i, hashes, sc.get("art_style"))
                if got:
                    img, hh, credit, prov = got
                    src = f"related photo {prov} -> painting"
                    hashes.append(hh)
                    credits.append(credit)
            if img is None and src_cfg.get("art", False) and (art_all or kind == "nature"):
                for _attempt in range(3):  # museum painting that no earlier scene already shows
                    got = pick_art(i, sc, used, seed, hashes)
                    if not got:
                        break
                    data, credit, uid, sname, q = got
                    used.add(uid)
                    dec = decode(data)
                    if dec is None:
                        continue
                    cand = smart_cover(art_grade(dec, seed + i), int(W * 1.3), int(H * 1.3))
                    dup, hh = b_is_dup(cand, hashes)
                    if dup:
                        continue
                    img, src = cand, f"art {sname} '{q}'"
                    hashes.append(hh)
                    new_ids.append(uid)
                    credits.append(credit)
                    break
            if img is None and not tried_photo:  # no museum picture: a topic photo painted in ink
                got = _topic_photo(sc, seed + i, hashes, sc.get("art_style"))
                if got:
                    img, hh, credit, prov = got
                    src = f"photo {prov} -> ink"
                    hashes.append(hh)
                    credits.append(credit)
            if img is None and kind != "finance":
                a = any_asset(rng)
                if a is not None:
                    img, src = cv2.imread(str(a)), "asset"
        if img is None and _WORLD is not None and not demo:  # last resort before the plain drawn fallbacks
            try:
                img = _WORLD.world_background(sc, seed + i * 17, int(W * 1.3), int(H * 1.3))
                sc["_world"], sc["_wseed"], src = True, int(seed + i * 17), "animated sumi world (fallback)"
            except Exception as e:  # noqa: BLE001
                log(f"  world fallback failed: {str(e)[:100]}")
        if img is None:
            if kind == "finance" and not demo:
                img, src = procedural_finance_scene(sc, seed * 31 + i, int(W * 1.4), int(H * 1.4)), "procedural finance"
            elif kind != "nature" and not demo:
                dark = "night" in (sc.get("stock_query", "") + " " + sc.get("image_prompt", "")).lower()
                img, src = procedural_town(kind, seed * 31 + i, int(W * 1.4), int(H * 1.4), dark), f"procedural {kind}"
            else:
                img, src = procedural_landscape(seed * 31 + i, int(W * 1.4), int(H * 1.4)), "procedural"
        log(f"  scene {i + 1}: picture from {src}")
        bgs.append(fit_cover(img, int(W * 1.3), int(H * 1.3)))
    return bgs, [c for c in dict.fromkeys(credits) if c], new_ids


# ---------------------------------------------------------------------------
# 6. RENDERER
# ---------------------------------------------------------------------------
def render(story, lang, bgs, bounds, total, audio, out_mp4, thumb, seed, voice_wav):
    proc = start_ffmpeg(audio, out_mp4, total)
    bc = CFG.get("boost", {})
    par_amp = float(bc.get("parallax_px", 16)) if bc.get("parallax", True) else 0.0
    trans = bc.get("transitions") or TRANSITIONS_DEFAULT
    rev_sec = float(bc.get("transition_seconds", 1.1))
    rng = np.random.default_rng(seed)
    tex = paper_texture(W, H, 3)
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    bx, by = np.ascontiguousarray(X), np.ascontiguousarray(Y)
    vig = 1.0 - 0.22 * (((X - W / 2) / (W / 2)) ** 2 + ((Y - H / 2) / (H / 2)) ** 2) ** 1.2
    base_tex = (tex * vig[..., None]).astype(np.float32)
    combos = []
    for _ in range(4):
        g = 1 + cv2.GaussianBlur(rng.normal(0, 0.018, (H, W)).astype(np.float32), (0, 0), 0.8)
        c = np.clip(base_tex * g[..., None] * 1.02, 0, 1)
        combos.append(np.ascontiguousarray(np.repeat((c * 255).astype(np.uint8), 3, axis=2)))
    mist, rays, dvig = Mist(seed), make_rays(), make_danger_vig()
    badge = make_badge(BADGES.get(story.get("story_type", ""), ""), lang) if story.get("story_type") in BADGES else None
    speed = [make_speed_lines(seed + j) for j in range(3)] if bc.get("speed_lines", True) else []
    white = np.full((H, W, 3), 255, np.uint8)
    seal = make_seal(CFG.get("channel_name", "Money Plot Twist"), lang) if bc.get("seal", True) else None
    banner = make_title_banner(story.get("banner") or "", seed) if bc.get("title_banner", True) else None
    if banner is not None:
        badge = None  # the big headline replaces the small tag
    banner_dur = 3.6
    rh_badge = make_badge(bc.get("rehook_text", "PLOT TWIST"), lang) if bc.get("rehook", True) else None
    fg_kinds = ["bamboo", "branch", "grass", "lanterns"]
    prev = (np.ones((H, W, 3), np.float32) * PAPER * 255).astype(np.uint8)
    total_frames = int(round(total * FPS))
    mouth = mouth_levels(voice_wav, total_frames)
    blink_frames: set = set()
    rb, bf = random.Random(seed), int(FPS * 2.0)
    while bf < total_frames:
        blink_frames.update({bf, bf + 1})
        bf += int(FPS * rb.uniform(2.5, 5.0))
    written, thumb_done, t_start = 0, False, time.time()
    n_sc = len(story["scenes"])
    final = prev

    for si, sc in enumerate(story["scenes"]):
        f0 = int(round(bounds[si][0] * FPS))
        f1 = total_frames if si == n_sc - 1 else int(round(bounds[si][1] * FPS))
        nf = max(1, f1 - f0)
        dur = nf / FPS
        ill = bool(sc.get("_ai"))
        clip = CLIPS_REF.get(id(sc))
        world = None
        if sc.get("_world") and _WORLD is not None and not clip:
            try:
                world = _WORLD.WorldScene(sc, sc["_wseed"], int(W * 1.3), int(H * 1.3))
            except Exception as e:  # noqa: BLE001
                log(f"  world layers failed for scene {si + 1}: {str(e)[:100]}")
        cap = make_caption(sc["caption"], lang)
        parts = Particles(sc["effect"], seed + si)
        field = reveal_field(rng, trans[(si + seed) % len(trans)])
        comp = sc.get("companion", "none")
        hero_x = {"left": 0.30, "center": 0.50, "right": 0.70}[sc["position"]]
        comp_x = (0.74 if hero_x < 0.5 else 0.26) if comp != "none" else None
        props = [] if ill else layout_props(sc, hero_x, comp_x)
        fg = make_foreground(fg_kinds[(si + seed) % len(fg_kinds)], seed + si * 17)
        fg_dir = 1 if si % 2 == 0 else -1
        bg = bgs[si] if ill else cv2.GaussianBlur(bgs[si], (0, 0), 1.3)
        birds = si % 2 == 0 and sc["effect"] in ("mist", "none", "petals", "leaves") and not sc.get("crowd") and not ill
        crowd = Crowd(seed + si * 7) if (sc.get("crowd") and not ill) else None
        danger = (comp == "scammer" or sc["emotion"] in ("worried", "scared", "shocked", "angry")) and not ill
        rev_frames = 0 if si == 0 else max(2, min(int(rev_sec * FPS), nf // 2))  # scene 1 is visible from the very first frame
        last = prev
        lut = make_grade_lut(sc.get("music", "calm")) if bc.get("grade", True) else None
        dep = make_depth(camera_frame(bg, sc["camera"], 0.5, 0.0)) if (par_amp > 0 and world is None) else None
        rehook = bool(sc.get("rehook")) and rh_badge is not None
        comp_speaks = bool(_COMP_MOUTH and comp != "none" and sc.get("speaker") == comp)
        shake = SHAKE_BY_EMOTION.get(sc["emotion"], 0.0) + (6.0 if sc["camera"] == "punch_in" else 0.0) + (5.0 if rehook else 0.0)
        flash = bc.get("flash", True) and (sc["emotion"] == "shocked" or any(x in (sc.get("sfx") or []) for x in ("gong", "taiko")) or rehook or si == 0)
        lines_on = bool(speed) and (sc["emotion"] in ("shocked", "scared", "angry") or rehook)
        for k in range(nf):
            t = k / FPS
            u = k / max(1, nf - 1)
            if world is not None:  # layered world: every layer moves by its own amount
                cur = world.frame(sc["camera"], u, t, shake, W, H, _THIS)
            else:
                if clip:  # real video behind the cast, ping-pong loop so there is never a jump
                    m_ = len(clip)
                    j_ = k % (2 * m_ - 2) if m_ > 1 else 0
                    src_bg = clip[j_ if j_ < m_ else 2 * m_ - 2 - j_]
                else:
                    src_bg = bg
                cur = camera_frame(src_bg, sc["camera"], u, t, shake)
            if dep is not None:
                cur = apply_parallax(cur, dep, bx, by, sc["camera"], u, par_amp, 0.25)
            if ill:
                cur = _talk_pulse(cur, int(mouth[min(f0 + k, total_frames - 1)]))
            else:
                cur = cv2.add(cur, cv2.convertScaleAbs(rays, alpha=0.20 + 0.14 * np.sin(t * 0.55 + si)))
            if danger:
                cur = cv2.convertScaleAbs(cur, alpha=0.80, beta=-6)
            if lut is not None:
                cur = cv2.LUT(cur, lut)
            if sc["effect"] == "mist":
                cur = mist.apply(cur, t + si * 3)
            if crowd is not None:
                crowd.draw(cur, t)
            if birds:
                draw_birds(cur, t + si * 5, seed + si)
            gf = min(f0 + k, total_frames - 1)
            for (pn, px, py, ps, pd, pg) in props:
                if pg:
                    draw_prop(cur, pn, px, py, ps, t, u, pd)
            if comp != "none" and not ill:
                if _COMP_MOUTH:
                    ccol, cmsk, ccx, cfy, cch = companion_state(sc, k, nf, t, (f0 + k + 9) in blink_frames, int(mouth[gf]) if comp_speaks else 0)
                else:
                    ccol, cmsk, ccx, cfy, cch = companion_state(sc, k, nf, t, (f0 + k + 9) in blink_frames)
                ground_shadow(cur, ccx, H * 0.915, cch * 0.5)
                paste_sprite(cur, ccol, cmsk, ccx, cfy)
            if not ill:
                col, msk, hcx, hfy, hch, lift = character_state(sc, k, nf, t, 0 if comp_speaks else int(mouth[gf]), (f0 + k) in blink_frames)
                ground_shadow(cur, hcx, H * 0.93, hch * 0.55 * (1 - 0.5 * min(1.0, lift / (H * 0.06))))
                paste_sprite(cur, col, msk, hcx, hfy)
            for (pn, px, py, ps, pd, pg) in props:
                if not pg:
                    draw_prop(cur, pn, px, py, ps, t, u, pd)
            if not ill:
                cur = apply_foreground(cur, fg, u, t, fg_dir)
            parts.draw(cur, t)
            fr = cur.astype(np.float32)
            if k < rev_frames:  # ink transition over the previous scene
                p = (k + 1) / rev_frames
                m = np.clip((p * 1.35 - field) / 0.30, 0, 1)[..., None]
                fr = last.astype(np.float32) * (1 - m) + fr * m
                fr *= 1 - 0.28 * 4 * m * (1 - m)
            out_u8 = np.clip(fr, 0, 255).astype(np.uint8)
            if k == nf - 1:
                prev = out_u8.copy()
            if lines_on and t < 0.9:  # manga speed lines at the shock
                a = smooth((0.9 - t) / 0.5) * 0.9
                mult = cv2.addWeighted(speed[(k // 2) % 3], a, white, 1 - a, 0)
                out_u8 = cv2.multiply(out_u8, mult, scale=1 / 255.0)
            if flash and t < 0.28:  # impact flash
                v = int(95 * np.exp(-t * 14))
                if v > 0:
                    out_u8 = cv2.add(out_u8, (v, v, v, 0))
            if cap is not None:
                a_in = smooth((t - ((banner_dur - 0.2) if (si == 0 and banner is not None) else (0.0 if si == 0 else 0.45))) / (0.4 if si == 0 else 0.5))
                a_out = smooth((dur - t) / 0.4)
                fa = min(a_in, a_out)
                if fa > 0.01:
                    x, cw, ch = cap["x"], cap["w"], cap["h"]
                    y = min(cap["y"] + int((1 - a_in) * 22), H - ch - 30)  # slides up while fading in
                    roi = out_u8[y:y + ch, x:x + cw].astype(np.float32)
                    al = cap["a"] * fa
                    out_u8[y:y + ch, x:x + cw] = np.clip(roi * (1 - al) + cap["rgb"] * 255 * al, 0, 255).astype(np.uint8)
                    grow = smooth((t - 0.6) / 0.7) * fa
                    if grow > 0.02:
                        ly = y + ch + 16
                        half = int(cw * 0.5 * grow)
                        cv2.line(out_u8, (W // 2 - half, ly), (W // 2 + half, ly), VERMILION, 4, cv2.LINE_AA)
            if banner is not None and si == 0 and t < banner_dur:  # huge headline, fully visible from frame 0
                ba = smooth((banner_dur - t) / 0.4)
                pop = 1.0 + 0.10 * np.exp(-t * 8.0) * abs(np.cos(t * 12.0))
                bw_, bh_ = int(banner["w"] * pop), int(banner["h"] * pop)
                b_bgr = cv2.resize(banner["bgr"], (bw_, bh_), interpolation=cv2.INTER_LINEAR)
                b_a = cv2.resize(banner["a"], (bw_, bh_), interpolation=cv2.INTER_LINEAR) * ba
                blend_rgba(out_u8, b_bgr, b_a, (W - bw_) // 2, int(H * 0.06 - (bh_ - banner["h"]) / 2))
            if badge is not None and si == 0 and t < 3.8:
                ba = smooth(t / 0.25) * smooth((3.8 - t) / 0.4)
                bxx, byy = 36, int(H * 0.045)
                roi = out_u8[byy:byy + badge["h"], bxx:bxx + badge["w"]].astype(np.float32)
                al = badge["a"] * ba
                out_u8[byy:byy + badge["h"], bxx:bxx + badge["w"]] = np.clip(roi * (1 - al) + badge["rgb"] * 255 * al, 0, 255).astype(np.uint8)
            if rehook and t < 2.4:  # PLOT TWIST sticker for the re-hook
                ra = smooth(t / 0.2) * smooth((2.4 - t) / 0.4)
                rx, ry = 36, int(H * 0.045)
                roi = out_u8[ry:ry + rh_badge["h"], rx:rx + rh_badge["w"]].astype(np.float32)
                al = rh_badge["a"] * ra
                out_u8[ry:ry + rh_badge["h"], rx:rx + rh_badge["w"]] = np.clip(roi * (1 - al) + rh_badge["rgb"] * 255 * al, 0, 255).astype(np.uint8)
            if seal is not None and si == n_sc - 1 and dur - t < 2.4:  # hanko seal stamped at the end
                te = 2.4 - (dur - t)
                p = smooth(te / 0.25)
                sc_f = 1.7 - 0.7 * p
                sw = max(8, int(seal["a"].shape[1] * 0.72 * sc_f))
                sh = max(8, int(seal["a"].shape[0] * 0.72 * sc_f))
                bgr = cv2.resize(seal["bgr"], (sw, sh), interpolation=cv2.INTER_AREA)
                al = cv2.resize(seal["a"], (sw, sh), interpolation=cv2.INTER_AREA) * p
                blend_rgba(out_u8, bgr, al, W - 40 - sw, int(H * 0.045))
            if comp == "scammer":
                out_u8 = cv2.add(out_u8, cv2.convertScaleAbs(dvig, alpha=0.35 + 0.30 * np.sin(t * 5)))
            final = cv2.multiply(out_u8, combos[written % 4], scale=1 / 255.0)
            if bc.get("progress_bar", True):
                cv2.rectangle(final, (0, 0), (max(1, int(W * (written + 1) / total_frames)), 5), VERMILION, -1)
            if not thumb_done and si == 0 and k >= min(3, nf - 1):  # temporary thumbnail (replaced by the designed one after the render)
                cv2.imwrite(str(thumb), cv2.resize(final, (R["out_width"], R["out_height"]), interpolation=cv2.INTER_CUBIC), [cv2.IMWRITE_JPEG_QUALITY, 90])
                thumb_done = True
            proc.stdin.write(final.tobytes())
            written += 1
    while written < total_frames:
        proc.stdin.write(final.tobytes())
        written += 1
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with code {rc}")
    log(f"  rendered {written} frames in {time.time() - t_start:.1f}s")



# ---------------------------------------------------------------------------
# 8. NEWS ENGINE: fresh, never-repeated stories, different angle every episode
# ---------------------------------------------------------------------------
_STOP = set("the a an and or of to in on for with at by from as is are was were be been it its this that these those after before over under into amid "
            "new says say said will could may might what why how who you your their they his her our can not than more most less about down out off via per "
            "here there when where which while just also have has had into onto upon than then them".split())


def _tok(s):
    return {w for w in re.findall(r"[a-z0-9&]+", (s or "").lower()) if len(w) >= 4 and w not in _STOP}


def _similar(a, b, min_inter=3, ratio=0.6):
    if not a or not b:
        return False
    i = len(a & b)
    return i >= min_inter and i / min(len(a), len(b)) >= ratio


FORMATS = {
    "ipo_watch": [
        "Timeline story: walk through filing, pricing, first trade and lock-up, using this news as the example",
        "Myth vs fact: bust one popular IPO myth that this news makes relevant",
        "Headline vs filing: what the headline says, what the offering documents show, and the one line to look for",
        "Three questions to ask before caring about any IPO: who is selling, what is the money for, what can the first price hide",
        "Insiders vs the public: who usually gets shares first and why the first trade can differ from the offer price",
        "Imagined first-day story from a fictional investor's point of view, ending with the lesson (say 'imagine')",
        "Countdown: five things that happen between 'files to go public' and the first trade",
        "The quiet part: lock-ups, dilution and use of proceeds explained simply, with this news as the hook",
    ],
    "market_news": [
        "Decode the headline: the one number everyone quotes and what it leaves out",
        "Three possible reasons the market moved, with the reminder that nobody knows the single cause",
        "Zoom out: how one day looks inside a longer time frame (conceptual, no invented figures)",
        "What this can mean for someone with a 401(k) or index fund: calm, educational, no advice",
        "Behind the scenes: follow one headline from newswire to price move in plain steps",
        "Bull reading vs bear reading, presented neutrally, then the question viewers should ask",
        "Myth vs fact about market drops or rallies, anchored to this news",
        "Rate watch: how interest rates or bond yields connect to this move for borrowers and savers",
    ],
    "stock_watch": [
        "Earnings decoder: revenue vs profit vs guidance, and why a stock can fall on good news",
        "Tell the company news as a story: the business is the hero, there is a problem and a twist (supplied facts only)",
        "What shareholders actually look at: three things to check when a company reports, no recommendation",
        "Headline risk: why a dramatic price move is not the same as a change in the business",
        "Buybacks, dividends and stock splits explained through this news",
        "Read the risk factors: how to find what a company itself says could go wrong",
        "Price vs value: a falling share price is not always a falling business, neutral",
        "The retail-investor trap: why chasing a trending stock is a behaviour story, and the one habit that helps",
    ],
    "personal_finance": [
        "A day in the life of a budget: follow one imagined household dollar by dollar (say 'imagine')",
        "Myth vs fact about everyday money, anchored to this news",
        "The hidden cost: show the full price of something that looks cheap",
        "Decision tree: if this happens, do that, in three simple branches",
        "Before and after: one small habit change and what it can do to a monthly picture (imagined numbers)",
        "What the fine print really says, translated into plain words",
        "Three questions to ask your bank, lender or employer about this",
        "Two imagined neighbours make different choices; compare calmly",
    ],
    "scam_alert": [
        "Red-flag checklist: the three signs that give this trick away",
        "The scammer's script: the psychological levers (urgency, fear, authority, secrecy) in order",
        "Imagined victim timeline, minute by minute, and the exact moment to stop",
        "Real vs fake side by side: what a genuine message does differently",
        "The one question that breaks the scam, and why it works",
        "Why smart people fall for it: the brain science in plain words",
        "What to do in the first 10 minutes if you already clicked or paid",
        "The family safe-word style defence: one simple habit that blocks this trick",
    ],
}
FORMATS["latest_money_news"] = FORMATS["market_news"]
LENSES = ["an everyday saver", "a 401(k) investor", "a small-business owner", "a recent graduate", "a retiree", "a first-time investor",
          "a skeptical friend", "a busy parent", "a renter", "a homeowner"]
FALLBACK_ALIAS = {"market_news": "stock_market", "stock_watch": "stock_market", "latest_money_news": "latest_money_news"}


def _pick_format(pid, state, ep):
    pool = FORMATS.get(pid) or FORMATS["market_news"]
    recent = set(state.get("formats", [])[-6:])
    fresh = [f for f in pool if f not in recent] or pool
    rnd = random.Random(ep * 131 + sum(map(ord, pid)))
    fmt = rnd.choice(fresh)
    lens = random.Random(ep * 17 + 5).choice(LENSES)
    state["formats"] = (state.get("formats", []) + [fmt])[-30:]
    return fmt, lens


def _gather_all():
    """Fetch every configured feed once (newest first). Google News items get their real outlet name."""
    from datetime import datetime, timezone
    cfg = CFG.get("news", {})
    items, seen = [], set()
    for name, url in cfg.get("feeds", []):
        try:
            got = retry(lambda: fetch_feed(name, url), tries=1, base=3, deadline=20)
        except Exception as e:  # noqa: BLE001
            log(f"  feed {name} failed: {str(e)[:80]}")
            continue
        n = 0
        for it in got[:30]:
            it["feed"] = name
            if name.startswith("Google News") and " - " in it["title"]:
                head, outlet = it["title"].rsplit(" - ", 1)
                it["title"], it["publisher"] = head.strip(), outlet.strip()
            key = re.sub(r"\W+", "", it["title"].lower())[:60]
            if key in seen:
                continue
            seen.add(key)
            it["_d"] = _parse_date(it.get("date", ""))
            items.append(it)
            n += 1
        log(f"  feed {name}: {n} headlines")
    items.sort(key=lambda x: x["_d"] or datetime(2000, 1, 1, tzinfo=timezone.utc), reverse=True)
    return items[:int(cfg.get("max_headlines", 120))]


def _fresh_for(pillar, items, used_urls, used_tok):
    from datetime import datetime, timedelta, timezone
    pid = pillar.get("id")
    cfg = CFG.get("news", {})
    days = int((cfg.get("max_age_days_by_pillar") or {}).get(pid, cfg.get("max_age_days", 4)))
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    tags, kws = cfg.get("feed_tags", {}), pillar.get("keywords", [])
    out = []
    for it in items:
        d = it.get("_d")
        if d is not None and d < cutoff:
            continue
        if it.get("url") and it["url"] in used_urls:
            continue
        tk = _tok(it["title"])
        if any(_similar(tk, u) for u in used_tok):
            continue
        sc = _headline_score(it, kws) + (3 if pid in tags.get(it.get("feed", ""), []) else 0)
        if sc <= 0 and pid != "latest_money_news":
            continue
        it["_tok"], it["_score"] = tk, sc
        out.append(it)
    return out


def _cluster(items):
    """Group headlines about the same event; stories seen by several outlets are safer and stronger."""
    from datetime import datetime, timezone
    clusters = []
    for it in items:
        for c in clusters:
            if _similar(it["_tok"], c["tok"], 2, 0.6):
                c["items"].append(it)
                c["pubs"].add(it.get("publisher", ""))
                c["tok"] |= it["_tok"]
                break
        else:
            clusters.append({"items": [it], "pubs": {it.get("publisher", "")}, "tok": set(it["_tok"])})
    now = datetime.now(timezone.utc)
    for c in clusters:
        d = c["items"][0].get("_d")
        age_days = (now - d).total_seconds() / 86400 if d else 5
        c["score"] = 3 * len(c["pubs"]) + max(it["_score"] for it in c["items"]) + max(0.0, 3 - age_days)
    clusters.sort(key=lambda c: c["score"], reverse=True)
    return clusters


def _brief_from_cluster(c, pillar, fmt, lens):
    lead = c["items"][0]
    facts = []
    for it in c["items"][:3]:
        facts.append(it["title"])
        if it.get("summary") and len(it["summary"]) > 40:
            facts.append(it["summary"][:200])
    pid = pillar.get("id")
    return {
        "topic": lead["title"], "story_type": "scam" if pid == "scam_alert" else ("secret" if pid == "personal_finance" else "news"),
        "angle": f"Explain the confirmed details through the lens of {lens}. STORY FORMAT (follow it): {fmt}.",
        "hook": "This headline has a detail most people skip.", "facts": facts[:5],
        "action": "Check the original source and the official details before making any financial decision.",
        "sources": [{"publisher": it.get("publisher", ""), "title": it["title"], "url": it.get("url", "")} for it in c["items"][:3]],
        "pillar_id": pid, "pillar_label": pillar.get("label", pid),
    }


def _editor_pick(clusters, pillar, used, fmt, lens):
    from datetime import date
    try:
        from google.genai import types
    except Exception as e:  # noqa: BLE001
        log(f"  Gemini SDK unavailable, using the best-scored story: {str(e)[:80]}")
        return None
    top = clusters[:14]
    lines = []
    for i, c in enumerate(top):
        lead = c["items"][0]
        extra = "; ".join(x["title"][:90] for x in c["items"][1:3])
        lines.append(f"[{i}] {len(c['pubs'])} outlet(s) | {str(lead.get('date', ''))[:16]} | {lead['title']}" + (f" | same story: {extra}" if extra else "") +
                     (f" - {lead['summary']}" if lead.get("summary") else ""))
    prompt = EDITOR_PROMPT.safe_substitute(channel=CFG["channel_name"], today=date.today().isoformat(), used=used, items="\n".join(lines))
    prompt += (f"\n\nMANDATORY PILLAR: {pillar.get('label')}. Choose only an item that fits this pillar. Prefer stories reported by several outlets and "
               "stories ordinary viewers would genuinely search for. Use ONLY facts stated in the listed headlines/summaries; never invent figures, dates, company details, "
               f"market moves or policy changes. Give a FRESH angle: write the 'angle' field as one sentence that fits this story format: {fmt}, seen through {lens}. "
               "source_ids are the numbers in square brackets.")
    t_start = time.time()
    for model in CFG["models"]["text"]:
        if time.time() - t_start > float(CFG.get("editor_step_budget_s", 300)):
            log("  editor step budget used; using the best-scored story")
            break
        try:
            r = retry(lambda: gemini().models.generate_content(
                model=model, contents=prompt, config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.6)))
            d = parse_json(r.text)
            if not d.get("topic"):
                continue
            ids = [int(i) for i in (d.get("source_ids") or []) if str(i).isdigit() and int(i) < len(top)][:1] or [0]
            c = top[ids[0]]
            pid = pillar.get("id")
            return {
                "topic": str(d["topic"]), "story_type": "scam" if pid == "scam_alert" else ("secret" if pid == "personal_finance" else "news"),
                "angle": f"{str(d.get('angle', '')).strip()} STORY FORMAT (follow it): {fmt}. Lens: {lens}.",
                "hook": str(d.get("hook", "")), "facts": [str(f) for f in (d.get("facts") or [])][:5], "action": str(d.get("action", "")),
                "sources": [{"publisher": it.get("publisher", ""), "title": it["title"], "url": it.get("url", "")} for it in c["items"][:3]],
                "pillar_id": pid, "pillar_label": pillar.get("label", pid),
            }, c
        except Exception as e:  # noqa: BLE001
            log(f"  editor model {model} failed: {str(e)[:120]}")
    return None


def get_brief(state):
    """Pick today's story: scheduled pillar first, never a headline or event used before, different format and lens every time."""
    rotation = CFG.get("content_rotation") or []
    ep = int(state.get("episode", 0))
    hist = list(state.get("pillar_history", []))
    used_titles = list(state.get("titles", [])) + list(state.get("topics", []))
    used_heads = list(state.get("used_headlines", []))
    used_urls = set(state.get("used_urls", []))
    used_tok = [t for t in (_tok(x) for x in used_titles[-40:] + used_heads[-160:]) if t]
    used_txt = "; ".join(used_titles[-25:]) or "none"
    items = _gather_all()
    order, seen = [], set()
    for k in range(len(rotation)):
        p = rotation[(ep + k) % len(rotation)]
        if p["id"] not in seen:
            seen.add(p["id"])
            order.append((k, p))
    log(f"  scheduled pillar: {order[0][1].get('label')}")
    for k, pillar in order:
        pid = pillar["id"]
        if pid == "scam_alert" and k > 0:
            continue  # a scam story only when it is the scheduled one, never as a stand-in
        fresh = _fresh_for(pillar, items, used_urls, used_tok)
        if not fresh:
            log(f"  no fresh unused headline for {pillar.get('label')}" + (": trying the next pillar" if k == 0 else ""))
            continue
        clusters = _cluster(fresh)
        fmt, lens = _pick_format(pid, state, ep)
        got = _editor_pick(clusters, pillar, used_txt, fmt, lens)
        if got:
            brief, c = got
        else:
            c = clusters[0]
            brief = _brief_from_cluster(c, pillar, fmt, lens)
        state["used_headlines"] = (used_heads + [it["title"] for it in c["items"]])[-200:]
        state["used_urls"] = (list(used_urls) + [it["url"] for it in c["items"] if it.get("url")])[-300:]
        log(f"  selected [{pillar.get('label')}] {len(c['pubs'])} outlet(s), format: {fmt[:60]}")
        log(f"  topic: {brief['topic'][:120]}")
        return brief
    # nothing fresh anywhere: an evergreen explainer on the scheduled pillar, never one already used
    pillar = order[0][1]
    pid = pillar["id"]
    topics = pillar.get("fallback_topics") or CFG.get("topics", [])
    unused = [t for t in topics if not any(_similar(_tok(t), u, 3, 0.6) for u in used_tok)]
    topic = (unused or topics or ["a practical money lesson"])[(ep // max(1, len(rotation))) % max(1, len(unused or topics or [1]))]
    fmt, lens = _pick_format(pid, state, ep)
    log(f"  no fresh headlines: evergreen topic: {topic[:100]}")
    return {
        "topic": topic, "story_type": "scam" if pid == "scam_alert" else ("secret" if pid == "personal_finance" else "news"),
        "angle": f"Explain the overlooked detail through the lens of {lens}. STORY FORMAT (follow it): {fmt}.",
        "hook": "The detail most people miss can change the whole decision.", "facts": [],
        "action": "Check the official source and your own situation before acting.", "sources": [],
        "pillar_id": pid, "pillar_label": pillar.get("label", pid),
    }



# ---------------------------------------------------------------------------
# 9. EXPRESSIONS (serious, smirk, deadpan, excited, wink) + RE-HOOK + VOICE FALLBACK
# ---------------------------------------------------------------------------
NEW_EMOTIONS = ["serious", "smirk", "deadpan", "excited", "wink"]
_BASE_EMO = {"serious": "determined", "smirk": "happy", "deadpan": "neutral", "excited": "happy", "wink": "happy"}
_CUR = {"e": "neutral"}
_ORIG = {}
CAM_BY_EMOTION.update({"serious": ["zoom_in", "drift_left", "orbit_left"], "smirk": ["orbit_right", "drift_right", "pan_up"],
                       "deadpan": ["punch_in", "zoom_in", "orbit_left"], "excited": ["crane_up", "punch_in", "pan_up"],
                       "wink": ["orbit_right", "pan_up", "drift_right"]})


def _brows_b(sp, hx, hy, emotion):
    if emotion not in NEW_EMOTIONS:
        return _ORIG["brows"](sp, hx, hy, emotion)
    by = 164 + hy - 32
    for side, cx in ((0, 140 + hx), (1, 200 + hx)):
        if emotion == "serious":
            pts = [(cx - 18, by - 1), (cx + 18, by + 5)] if side == 0 else [(cx - 18, by + 5), (cx + 18, by - 1)]
        elif emotion == "smirk":
            pts = [(cx - 18, by - 14), (cx, by - 20), (cx + 18, by - 12)] if side == 0 else [(cx - 18, by + 2), (cx + 18, by - 2)]
        elif emotion == "deadpan":
            pts = [(cx - 18, by + 2), (cx + 18, by + 2)]
        elif emotion == "excited":
            pts = [(cx - 18, by - 6), (cx, by - 20), (cx + 18, by - 6)]
        else:  # wink: one brow up
            pts = [(cx - 18, by + 4), (cx + 18, by + 2)] if side == 0 else [(cx - 18, by - 8), (cx, by - 16), (cx + 18, by - 8)]
        sp.line(pts, HAIR, 4.0)


def _mouth_b(sp, hx, hy, emotion, level):
    if emotion not in NEW_EMOTIONS:
        return _ORIG["mouth"](sp, hx, hy, emotion, level)
    if level > 0:
        return _ORIG["mouth"](sp, hx, hy, _BASE_EMO[emotion], level)
    mx, my = 170 + hx, 216 + hy
    if emotion == "serious":
        sp.line([(mx - 14, my + 2), (mx + 14, my + 2)], INK, 3.6)
    elif emotion == "smirk":
        sp.line([(mx - 13, my + 3), (mx + 2, my + 3), (mx + 15, my - 5)], INK, 3.2)
        sp.line([(mx + 15, my - 5), (mx + 19, my - 9)], INK, 2.4)
    elif emotion == "deadpan":
        sp.line([(mx - 10, my + 2), (mx + 10, my + 2)], INK, 3.0)
    elif emotion == "excited":
        sp.ellipse((mx, my + 3), (17, 12), MOUTH_IN, True, 2.6)
        sp.ellipse((mx, my + 9), (9, 4), (120, 130, 228), False)
    else:
        sp.arc((mx, my - 8), (22, 14), 25, 155, INK, 3.4)


def _eye_b(sp, cx, cy, state, look, side):
    e = _CUR["e"]
    if e in NEW_EMOTIONS and state == "open":
        if e == "wink":
            return _ORIG["eye"](sp, cx, cy, "closed" if side == 0 else "open", look, side)
        if e == "excited":
            return _ORIG["eye"](sp, cx, cy, "wide", look, side)
        if e == "deadpan":  # half-closed, unimpressed eyelids
            _ORIG["eye"](sp, cx, cy, "open", look, side)
            sp.poly([(cx - 20, cy - 24), (cx + 20, cy - 24), (cx + 20, cy - 4), (cx - 20, cy - 4)], SKIN, False)
            sp.line([(cx - 20, cy - 4), (cx + 20, cy - 4)], INK, 3.4)
            return None
    return _ORIG["eye"](sp, cx, cy, state, look, side)


def _star(sp, x, y, r, col):
    sp.line([(x - r, y), (x + r, y)], col, 3.0)
    sp.line([(x, y - r), (x, y + r)], col, 3.0)
    sp.line([(x - r * 0.6, y - r * 0.6), (x + r * 0.6, y + r * 0.6)], col, 2.0)
    sp.line([(x - r * 0.6, y + r * 0.6), (x + r * 0.6, y - r * 0.6)], col, 2.0)


def draw_person(st, emotion="neutral", mouth=0, blink=False, arm_deg=8.0, coin=False, point=False, sway=0.0, hx=0.0, hy=0.0, step=0.0, look=(0.0, 0.0), pose=None):
    _CUR["e"] = emotion
    sp = _ORIG["draw_person"](st, emotion, mouth, blink, arm_deg, coin, point, sway, hx, hy, step, look, pose)
    if emotion == "serious":  # gloom lines on the cheeks
        for dx in (0, 10, 20):
            sp.line([(112 + dx + hx, 178 + hy), (112 + dx + hx, 204 + hy)], (110, 100, 130), 2.2)
            sp.line([(228 - dx + hx, 178 + hy), (228 - dx + hx, 204 + hy)], (110, 100, 130), 2.2)
    elif emotion == "deadpan":  # "..." and a tiny sweat drop
        for k in range(3):
            sp.ellipse((236 + hx + k * 16, 78 + hy), (4, 4), INK, False)
        sp.poly([(120 + hx, 98 + hy), (113 + hx, 112 + hy), (127 + hx, 112 + hy)], (240, 222, 176), True, 1.6)
    elif emotion == "smirk":  # "heh" marks
        sp.line([(224 + hx, 194 + hy), (233 + hx, 188 + hy)], INK, 2.4)
        sp.line([(226 + hx, 203 + hy), (237 + hx, 201 + hy)], INK, 2.4)
    elif emotion == "excited":
        for (x, y, r) in ((92, 84, 9), (246, 78, 11), (264, 150, 8), (78, 148, 8)):
            _star(sp, x + hx, y + hy, r, GOLD)
    elif emotion == "wink":
        _star(sp, 110 + hx, 150 + hy, 9, GOLD)
    return sp


def reaction_b(emotion, t, pos_x):
    if emotion == "excited":
        return 0.0, H * 0.022 * abs(np.sin(t * 8)), 0.0, 1.5 * abs(np.sin(t * 10)), 1.0
    return _ORIG["reaction"](emotion, t, pos_x)


def emotion_look_b(emotion, t):
    if emotion == "serious":
        return (0.0, 0.0)
    if emotion == "smirk":
        return (0.8, 0.0)
    if emotion == "deadpan":
        return (float(np.sign(np.sin(t * 0.9))) * 0.9, 0.0)
    return _ORIG["look"](emotion, t)


def mark_rehook(story, bounds, cfg):
    """Second hook at about 20 s: the scene starting nearest that time gets the PLOT TWIST sticker, a drum hit and a punch-in."""
    scenes = story["scenes"]
    if not cfg.get("rehook", True) or len(scenes) < 6:
        return
    target = float(cfg.get("rehook_second", 20))
    cand = [i for i in range(2, len(scenes) - 1) if 11.0 <= bounds[i][0] <= 30.0]
    if not cand:
        return
    i = min(cand, key=lambda k: abs(bounds[k][0] - target))
    sc = scenes[i]
    sc["rehook"] = True
    if "taiko" not in (sc.get("sfx") or []):
        sc["sfx"] = ((sc.get("sfx") or []) + ["taiko"])[-2:]
    if scenes[i - 1].get("camera") != "punch_in":
        sc["camera"] = "punch_in"
    log(f"  re-hook set on scene {i + 1} (starts at {bounds[i][0]:.1f}s)")



# ---------------------------------------------------------------------------
# 10. TITLE BANNER + ILLUSTRATED MODE (kept for compatibility; illustrated mode is OFF in studio.json)
# ---------------------------------------------------------------------------
def _bold_font(size):
    cands = [str(ROOT / "assets" / "fonts" / "banner.ttf"),
             "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf",
             "/usr/share/fonts/truetype/liberation2/LiberationSansNarrow-Bold.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf",
             "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
    for c in cands:
        if Path(c).exists():
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


BANNER_ACCENTS = [(255, 196, 40), (236, 54, 46), (255, 255, 255)]


def make_title_banner(text, seed=0):
    """Huge ALL-CAPS headline (max 2 lines, outlined, shadowed, one accent-coloured line). Returns {'bgr','a','w','h'}."""
    text = re.sub(r"[^\w\s$%!?'.,&-]", "", (text or "").upper()).strip()
    words = text.split()
    if not words:
        return None
    lines = [text]
    if len(words) >= 2 and (len(words) >= 3 or len(text) > 12):  # best balanced 2-line split
        best = min(range(1, len(words)), key=lambda k: max(len(" ".join(words[:k])), len(" ".join(words[k:]))))
        lines = [" ".join(words[:best]), " ".join(words[best:])]
    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    max_w, max_h = int(W * 0.94), int(H * 0.25)
    size = int(W * 0.46)
    while size > 30:
        f = _bold_font(size)
        sw = max(3, int(size * 0.07))
        widths = [probe.textlength(l, font=f) + 2 * sw for l in lines]
        lh = int(size * 1.02)
        if max(widths) <= max_w and lh * len(lines) + 2 * sw <= max_h:
            break
        size -= 4
    f = _bold_font(size)
    sw = max(3, int(size * 0.07))
    lh = int(size * 1.02)
    bw, bh = int(max_w), lh * len(lines) + 2 * sw + 10
    img = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    accent = BANNER_ACCENTS[seed % 2]
    for i, line in enumerate(lines):
        col = (255, 255, 255) if (len(lines) > 1 and i == 0) else accent
        tw = probe.textlength(line, font=f)
        x, y = (bw - tw) / 2, sw + 4 + i * lh
        d.text((x + 4, y + 6), line, font=f, fill=(0, 0, 0, 120), stroke_width=sw, stroke_fill=(0, 0, 0, 120))  # drop shadow
        d.text((x, y), line, font=f, fill=col + (255,), stroke_width=sw, stroke_fill=(24, 18, 16, 255))
    arr = np.asarray(img).astype(np.float32) / 255.0
    return {"bgr": (arr[..., 2::-1] * 255).astype(np.uint8).copy(), "a": arr[..., 3].copy(), "w": bw, "h": bh}


def _banner_text(d, story):
    b = re.sub(r"\s+", " ", str(d.get("banner") or "")).strip()
    if not b:
        b = " ".join((story["scenes"][0].get("caption") or story.get("title", "")).split()[:4])
    return b.upper()[:28]


def _talk_pulse(cur, m):
    """Illustrations 'speak': a tiny zoom pulse that follows the loudness of the voice."""
    if m <= 0:
        return cur
    M = cv2.getRotationMatrix2D((W / 2, H * 0.42), 0, 1.0 + 0.005 * m)
    return cv2.warpAffine(cur, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


EMO_WORDS = {
    "shocked": "eyes wide open, jaw dropped in shock", "scared": "terrified, wide eyes, sweating", "angry": "furious, furrowed brows, clenched teeth",
    "sad": "sad, teary eyes, drooping brows", "happy": "warm happy smile", "laughing": "laughing out loud, eyes squeezed shut",
    "worried": "worried, raised inner brows, tight mouth", "surprised": "surprised, raised brows, small open mouth", "suspicious": "suspicious sideways glance, one brow raised",
    "thinking": "thoughtful, hand on chin, looking up", "determined": "determined, steady gaze, firm jaw", "serious": "very serious, flat stare, no smile",
    "smirk": "sly smirk, one brow raised", "deadpan": "deadpan, half-lidded unimpressed eyes", "excited": "wildly excited, huge open smile", "wink": "playful wink and grin",
    "neutral": "calm neutral expression",
}
_ILLUS_DEADLINE = 0.0


def _illus_prompt(sc):
    style = CFG.get("illustration_style", "Modern editorial vector cartoon illustration, bold flat shapes, exaggerated expressive faces, warm cinematic lighting")
    sheet = CFG.get("character_sheet", "")
    emo = EMO_WORDS.get(sc.get("emotion", "neutral"), sc.get("emotion", ""))
    return f"{style}. {sheet} {sc.get('image_prompt', '')} Facial expression: {emo}. Vertical 9:16 close-up portrait framing, no text, no letters, no watermark."


def _pollinations(prompt, seed):
    from urllib.parse import quote
    url = ("https://image.pollinations.ai/prompt/" + quote(prompt[:1400], safe="") +
           f"?width=864&height=1536&seed={int(seed) % 99999}&model=flux&nologo=true&private=true")
    headers = dict(UA)
    key = os.environ.get("POLLINATIONS_API_KEY")
    if key:
        headers["Authorization"] = "Bearer " + key
    last = None
    for attempt in range(2):
        r = requests.get(url, headers=headers, timeout=150)
        if r.status_code == 200 and "image" in r.headers.get("content-type", "") and len(r.content) > 5000:
            return r.content
        last = RuntimeError(f"{r.status_code} {r.text[:80]!r}")
        if r.status_code in (401, 402, 403):
            break
        time.sleep(6)
    raise last


def _ai_illustration(sc, seed, hashes):
    """One cartoon-portrait picture for the scene (only used when illustrated_mode is on; it is OFF now)."""
    if time.time() > _ILLUS_DEADLINE:
        return None
    data = None
    if CFG.get("use_gemini_images"):
        old = CFG.get("style_prompt", "")
        CFG["style_prompt"] = CFG.get("illustration_style", old) + " " + CFG.get("character_sheet", "")
        try:
            data = fetch_ai(sc.get("image_prompt", "") + " Facial expression: " + EMO_WORDS.get(sc.get("emotion", "neutral"), ""))
        except Exception as e:  # noqa: BLE001
            log(f"  gemini illustration failed: {str(e)[:100]}")
        finally:
            CFG["style_prompt"] = old
    if data is None and CFG["image_sources"].get("pollinations") and _PH_FAILS.get("pollinations", 0) < 3:
        try:
            data = _pollinations(_illus_prompt(sc), seed)
        except Exception as e:  # noqa: BLE001
            _PH_FAILS["pollinations"] = _PH_FAILS.get("pollinations", 0) + 1
            log(f"  pollinations failed: {str(e)[:100]}")
    if data is None:
        return None
    img = decode(data)
    if img is None:
        return None
    dup, hh = b_is_dup(img, hashes)
    return None if dup else (img, hh)


# ---------------------------------------------------------------------------
# 11. DRAMA PACK: no faces, more acting, tension + JOY FX, thumbnail, tags, SRT captions, playlists
# ---------------------------------------------------------------------------
DRAMA = ["crying", "panic", "evil", "gasp", "proud"]
D_BASE = {"crying": "sad", "panic": "scared", "evil": "suspicious", "gasp": "shocked", "proud": "happy"}
_D = {"e": "neutral"}
_P = {}
_CASC = None


def has_face(img):
    """True if a human face is found (Haar cascades; tiny figures in paintings are allowed)."""
    global _CASC
    try:
        if _CASC is None:
            base = cv2.data.haarcascades
            _CASC = [(cv2.CascadeClassifier(base + n), nb) for n, nb in (
                ("haarcascade_frontalface_default.xml", 6),
                ("haarcascade_frontalface_alt2.xml", 6),
                ("haarcascade_profileface.xml", 8))]
        h, w = img.shape[:2]
        s = 640.0 / max(h, w)
        small = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
        g = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        ms = max(24, int(min(g.shape[:2]) * 0.07))
        for c, nb in _CASC:
            if c.empty():
                continue
            if len(c.detectMultiScale(g, 1.1, nb, minSize=(ms, ms))):
                return True
    except Exception:  # noqa: BLE001
        return False
    return False


def _brows_d(sp, hx, hy, emotion):
    e = _D["e"]
    if e not in DRAMA:
        return _P["brows"](sp, hx, hy, emotion)
    by = 164 + hy - 32
    for side, cx in ((0, 140 + hx), (1, 200 + hx)):
        if e == "crying":
            pts = [(cx - 18, by + 6), (cx + 18, by - 8)] if side == 0 else [(cx - 18, by - 8), (cx + 18, by + 6)]
        elif e == "panic":
            pts = [(cx - 18, by - 2), (cx + 18, by - 18)] if side == 0 else [(cx - 18, by - 18), (cx + 18, by - 2)]
        elif e == "evil":
            pts = [(cx - 18, by - 6), (cx + 18, by + 8)] if side == 0 else [(cx - 18, by + 8), (cx + 18, by - 6)]
        elif e == "gasp":
            pts = [(cx - 18, by - 10), (cx, by - 18), (cx + 18, by - 10)]
        else:  # proud
            pts = [(cx - 18, by - 2), (cx, by - 9), (cx + 18, by - 2)]
        sp.line(pts, HAIR, 4.0)


def _mouth_d(sp, hx, hy, emotion, level):
    e = _D["e"]
    if e not in DRAMA:
        return _P["mouth"](sp, hx, hy, emotion, level)
    if level > 0:  # talking: base mouth so lip-sync still works
        return _P["mouth"](sp, hx, hy, D_BASE[e], level)
    mx, my = 170 + hx, 216 + hy
    if e == "crying":
        sp.ellipse((mx, my + 6), (15, 11), MOUTH_IN, True, 2.8)
        sp.arc((mx, my + 2), (22, 10), 205, 335, INK, 3.2)
    elif e == "panic":
        sp.ellipse((mx, my + 5), (13, 18), MOUTH_IN, True, 2.8)
    elif e == "evil":
        sp.arc((mx, my - 6), (27, 16), 15, 165, INK, 3.6)
        sp.poly([(mx - 12, my + 4), (mx - 6, my + 4), (mx - 9, my + 12)], (250, 245, 240), True, 1.4)
        sp.poly([(mx + 6, my + 4), (mx + 12, my + 4), (mx + 9, my + 12)], (250, 245, 240), True, 1.4)
    elif e == "gasp":
        sp.ellipse((mx, my + 4), (10, 14), MOUTH_IN, True, 2.8)
    else:  # proud
        sp.arc((mx, my - 6), (18, 10), 30, 150, INK, 3.2)


def _eye_d(sp, cx, cy, state, look, side):
    e = _D["e"]
    if e in DRAMA and state == "open":
        if e == "crying":
            return _P["eye"](sp, cx, cy, "closed", look, side)
        if e in ("panic", "gasp"):
            return _P["eye"](sp, cx, cy, "wide", look, side)
        if e == "proud":
            sp.arc((cx, cy + 4), (18, 10), 200, 340, INK, 3.6)
            return None
    return _P["eye"](sp, cx, cy, state, look, side)


def _draw_person_d(st, emotion="neutral", mouth=0, blink=False, arm_deg=8.0, coin=False, point=False, sway=0.0,
                   hx=0.0, hy=0.0, step=0.0, look=(0.0, 0.0), pose=None):
    _D["e"] = emotion
    sp = _P["draw_person"](st, D_BASE.get(emotion, emotion), mouth, blink, arm_deg, coin, point, sway, hx, hy, step, look, pose)
    tear = (240, 222, 176)
    if emotion == "crying":
        for cx in (140 + hx, 200 + hx):
            sp.line([(cx, 178 + hy), (cx - 5, 202 + hy), (cx, 228 + hy)], tear, 5.0)
            sp.ellipse((cx, 236 + hy), (5, 7), tear, False)
    elif emotion == "panic":
        for (x, y) in ((236, 104), (104, 116)):
            sp.poly([(x + hx, y + hy - 14), (x + hx - 8, y + hy + 4), (x + hx + 8, y + hy + 4)], tear, True, 1.6)
        for (x0, y0, x1, y1) in ((84, 130, 66, 122), (84, 160, 64, 160), (256, 130, 274, 122), (256, 160, 276, 160)):
            sp.line([(x0 + hx, y0 + hy), (x1 + hx, y1 + hy)], INK, 3.2)
    elif emotion == "evil":
        sp.line([(122 + hx, 188 + hy), (158 + hx, 192 + hy)], (90, 70, 110), 2.4)
        sp.line([(182 + hx, 192 + hy), (218 + hx, 188 + hy)], (90, 70, 110), 2.4)
    elif emotion == "gasp":
        for (x0, y0, x1, y1) in ((170, 52, 170, 26), (128, 60, 108, 38), (212, 60, 232, 38)):
            sp.line([(x0 + hx, y0 + hy), (x1 + hx, y1 + hy)], INK, 3.6)
    elif emotion == "proud":
        _star(sp, 252 + hx, 96 + hy, 10, GOLD)
        _star(sp, 96 + hx, 112 + hy, 7, GOLD)
    return sp


POP = {
    "shocked": ["WHAT?!", "NO WAY!"], "scared": ["NO NO NO", "UH OH"], "angry": ["ENOUGH!", "NOT OK!"],
    "surprised": ["WAIT!", "HUH?!"], "suspicious": ["HMMM...", "SUS"], "smirk": ["HEH", "GOTCHA"],
    "excited": ["YES!", "BOOM!"], "crying": ["WAAAH", "OUCH"], "panic": ["HELP!", "PANIC!"],
    "evil": ["MWAHAHA", "TRAP!"], "gasp": ["GASP!", "OH NO!"], "proud": ["NICE!", "SMART!"],
    "deadpan": ["REALLY?", "..."], "wink": ["PSST", "SECRET"], "worried": ["UH OH", "HOLD ON"],
}
POP_COL = {  # burst colour (BGR)
    "shocked": (40, 50, 235), "scared": (120, 70, 160), "angry": (40, 50, 235), "surprised": (40, 190, 250),
    "suspicious": (90, 120, 40), "smirk": (60, 160, 250), "excited": (60, 200, 250), "crying": (200, 150, 70),
    "panic": (40, 50, 235), "evil": (130, 50, 140), "gasp": (40, 120, 245), "proud": (80, 190, 90),
    "deadpan": (150, 150, 150), "wink": (170, 90, 230), "worried": (60, 140, 240),
}
TENSION = {"shocked", "scared", "panic", "evil", "angry", "gasp"}
PUNCH = {"shocked", "gasp", "panic", "surprised", "angry"}
THUMB_PRIORITY = ["shocked", "panic", "gasp", "scared", "angry", "evil", "crying", "surprised", "suspicious", "worried"]
THUMB_GESTURE = {"shocked": "cheek", "gasp": "cheek", "surprised": "cheek", "panic": "stop", "scared": "stop", "angry": "stop",
                 "crying": "facepalm", "suspicious": "think", "worried": "think", "evil": "point"}
BADGE_WORD = {"scam_alert": "SCAM!", "ipo_watch": "IPO", "market_news": "MARKET", "stock_watch": "STOCKS", "personal_finance": "MONEY"}
BADGE_PROP = {"scam_alert": "warning_sign", "ipo_watch": "graph_up", "market_news": "graph_down", "stock_watch": "graph_up", "personal_finance": "money_coin"}


def _sticker(text, width, fill, stroke, burst=None, angle=0.0, seed=0):
    """Comic burst with a short word. burst colour is BGR; fill / stroke are plain RGB (white / black)."""
    w0 = h0 = int(width)
    img = Image.new("RGBA", (w0, h0), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    rnd = random.Random(seed)
    n, cx, cy, ro = 14, w0 / 2, h0 / 2, w0 / 2 - 6
    pts = []
    for k in range(n * 2):
        r = ro if k % 2 == 0 else ro * rnd.uniform(0.70, 0.80)
        a = math.pi * k / n
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    d.polygon(pts, fill=tuple((burst or (40, 50, 235))[::-1]) + (255,))
    d.line(pts + [pts[0]], fill=(20, 16, 16, 255), width=5)
    avail = w0 * 0.66
    size = int(h0 * 0.30)
    while size > 14:
        if d.textlength(text, font=_bold_font(size)) <= avail:
            break
        size -= 3
    f = _bold_font(size)
    sw = max(3, int(size * 0.10))
    tw = d.textlength(text, font=f)
    d.text(((w0 - tw) / 2, (h0 - size) / 2 - size * 0.08), text, font=f, fill=tuple(fill) + (255,), stroke_width=sw, stroke_fill=tuple(stroke) + (255,))
    if angle:
        img = img.rotate(angle, resample=Image.BICUBIC, expand=True)
    arr = np.asarray(img).astype(np.float32) / 255.0
    return (arr[..., 2::-1] * 255).astype(np.uint8).copy(), arr[..., 3].copy()


class _Fx:
    """Per-render effects: red tension pulse, heartbeat zoom, shock punch, whip blur,
    JOY effects for happy scenes (bounce-in, warm golden glow, twinkling sparkles).
    Pop words (GASP!, PSST ...) are OFF by default (drama.pop_words)."""

    def __init__(self, story, bounds, total, seed, cfg):
        self.cfg = cfg
        self.seed = seed
        self.scenes = story["scenes"]
        self.n = len(self.scenes)
        self.starts = [b[0] for b in bounds]
        self.emos = [s.get("emotion", "neutral") for s in self.scenes]
        rnd = random.Random(seed * 7 + 3)
        self.pops, last_word = {}, None
        for i, sc in enumerate(self.scenes):
            e = self.emos[i]
            if i == 0 or sc.get("rehook") or e not in POP or not cfg.get("pop_words", False):
                continue
            if self.emos[i - 1] == e and e not in TENSION:
                continue
            word = rnd.choice([w for w in POP[e] if w != last_word] or POP[e])
            last_word = word
            self.pops[i] = (word, rnd.uniform(-9, 9))
        self._stick, self._vmask, self.warned = {}, None, False
        self.joy_on = bool(cfg.get("joy_effects", True))
        self._warm = None
        rs = random.Random(seed * 13 + 5)
        self._spark = [[(rs.uniform(0.10, 0.90) * W, rs.uniform(0.22, 0.48) * H, rs.uniform(7, 15), rs.uniform(0, 6.28)) for _ in range(10)]
                       for _ in range(self.n)]

    def _scene(self, t):
        return max(0, min(self.n - 1, bisect.bisect_right(self.starts, t) - 1))

    def _pulse(self, fr, age):
        if self._vmask is None:
            Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
            rv = ((X - W / 2) / (W / 2)) ** 2 + ((Y - H / 2) / (H / 2)) ** 2
            self._vmask = np.clip((rv - 0.45) / 0.9, 0, 1)[..., None]
        s = (0.45 + 0.35 * math.sin(age * 5.5)) * min(1.0, age / 0.3)
        f = fr.astype(np.float32)
        f *= 1 - 0.34 * s * self._vmask
        f[..., 2] += 60 * s * self._vmask[..., 0]
        return np.clip(f, 0, 255).astype(np.uint8)

    def _joy(self, fr, si, age):
        """Happy scene: little bounce as it starts, warm golden glow, gold sparkles drifting up for ~2 s."""
        if self._warm is None:
            Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
            g = np.exp(-(((X - W / 2) / (W * 0.55)) ** 2 + ((Y - H * 0.60) / (H * 0.40)) ** 2))
            self._warm = np.ascontiguousarray(np.stack([g * 40, g * 150, g * 255], axis=2).astype(np.uint8))
        if si > 0 and age < 0.6:
            z = 1.0 + 0.045 * math.exp(-age * 6) * abs(math.cos(age * 13))
            M = cv2.getRotationMatrix2D((W / 2, H * 0.60), 0, z)
            fr = cv2.warpAffine(fr, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        s = (0.11 + 0.04 * math.sin(age * 3.0)) * min(1.0, age / 0.4)
        fr = cv2.add(fr, cv2.convertScaleAbs(self._warm, alpha=s))
        if age < 2.4:
            fade = min(1.0, (2.4 - age) / 0.5)
            for (x, y, r0, ph) in self._spark[si]:
                tw = max(0.0, math.sin(age * 5 + ph))
                rr = r0 * tw * fade
                if rr < 2:
                    continue
                yy = y - 18 * age
                p1, p2 = (int(x - rr), int(yy)), (int(x + rr), int(yy))
                cv2.line(fr, p1, p2, (120, 230, 255), 2, cv2.LINE_AA)
                cv2.line(fr, (int(x), int(yy - rr)), (int(x), int(yy + rr)), (120, 230, 255), 2, cv2.LINE_AA)
                cv2.circle(fr, (int(x), int(yy)), max(1, int(rr * 0.25)), (255, 255, 255), -1, cv2.LINE_AA)
        return fr

    def process(self, fr, i):
        t = i / FPS
        si = self._scene(t)
        age = max(0.0, t - self.starts[si])
        e = self.emos[si]
        if self.cfg.get("tension_effects", True):
            zoom = 1.0
            if e in TENSION:
                fr = self._pulse(fr, age)
                zoom += 0.012 * max(0.0, math.sin(2 * math.pi * 1.1 * age)) ** 6  # heartbeat
            if si > 0 and e in PUNCH and age < 0.4:
                zoom += 0.10 * math.exp(-age * 9)  # shock punch-in
            if zoom > 1.0005:
                M = cv2.getRotationMatrix2D((W / 2, H * 0.45), 0, zoom)
                fr = cv2.warpAffine(fr, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            if si > 0 and e in PUNCH | TENSION and age < 0.22:  # whip blur
                kk = int(27 * (1 - age / 0.22)) | 1
                if kk >= 3:
                    fr = cv2.blur(fr, (kk, 1))
        if self.joy_on and e in JOY:
            fr = self._joy(fr, si, age)
        pop = self.pops.get(si)
        if pop and 0.25 <= age <= 1.45:
            word, ang = pop
            if word not in self._stick:
                self._stick[word] = _sticker(word, int(W * 0.44), (255, 255, 255), (20, 16, 16), burst=POP_COL.get(e, (40, 50, 235)), angle=ang, seed=self.seed)
            bgr0, a0 = self._stick[word]
            ta = age - 0.25
            scl = min(1.0, 0.35 + ta / 0.14 * 0.65) * (1 + 0.05 * math.sin(ta * 16))
            fade = min(1.0, (1.45 - age) / 0.25)
            pw, ph = max(8, int(bgr0.shape[1] * scl)), max(8, int(bgr0.shape[0] * scl))
            bgr = cv2.resize(bgr0, (pw, ph), interpolation=cv2.INTER_LINEAR)
            a = cv2.resize(a0, (pw, ph), interpolation=cv2.INTER_LINEAR) * fade
            pos = self.scenes[si].get("position", "center")
            cx = W * 0.76 if pos == "left" else (W * 0.24 if pos == "right" else (W * 0.74 if si % 2 else W * 0.26))
            blend_rgba(fr, bgr, a, int(cx - pw / 2), int(H * 0.40 - ph / 2))
        return fr


class _Stdin:
    def __init__(self, real, fx):
        self.real, self.fx, self.i = real, fx, 0

    def write(self, b):
        try:
            a = np.frombuffer(b, np.uint8)
            if a.size == W * H * 3:
                fr = self.fx.process(a.reshape(H, W, 3).copy(), self.i)
                b = np.ascontiguousarray(fr).tobytes()
        except Exception as e:  # noqa: BLE001
            if not self.fx.warned:
                self.fx.warned = True
                log(f"  (drama) effects skipped: {str(e)[:100]}")
        self.i += 1
        return self.real.write(b)

    def close(self):
        return self.real.close()

    def flush(self):
        return self.real.flush()

    def __getattr__(self, n):
        return getattr(self.real, n)


class _Proc:
    def __init__(self, proc, fx):
        self._p = proc
        self.stdin = _Stdin(proc.stdin, fx)

    def __getattr__(self, n):
        return getattr(self._p, n)


# ---- designed thumbnail: Haru big, sticker outline, sunburst, stylish tilted headline, round badge ----
def _to_bgr_a(img):
    arr = np.asarray(img).astype(np.float32) / 255.0
    return (arr[..., 2::-1] * 255).astype(np.uint8).copy(), arr[..., 3].copy()


def _style_text(lines, max_w, seed):
    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    size = int(W * 0.30)
    while size > 36:
        f = _bold_font(size)
        sw = max(4, int(size * 0.09))
        if max(probe.textlength(l, font=f) for l in lines) + 2 * (sw + 14) <= max_w:
            break
        size -= 4
    f = _bold_font(size)
    sw = max(4, int(size * 0.09))
    pad = sw + 14
    lh = int(size * 1.05)
    cw = int(max(probe.textlength(l, font=f) for l in lines) + 2 * pad + 12)
    ch = lh * len(lines) + 2 * pad + 10
    out = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    shadow = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    for i, line in enumerate(lines):
        x, y = (cw - probe.textlength(line, font=f)) / 2, pad + i * lh
        sd.text((x + 6, y + 10), line, font=f, fill=(0, 0, 0, 210), stroke_width=sw + 8, stroke_fill=(0, 0, 0, 210))
    out = Image.alpha_composite(out, shadow.filter(ImageFilter.GaussianBlur(5)))
    accents = [((255, 244, 110), (255, 150, 20)), ((255, 120, 100), (225, 25, 45)), ((140, 240, 255), (30, 160, 255))]
    acc, plain = accents[seed % 3], ((255, 255, 255), (205, 215, 235))
    for i, line in enumerate(lines):
        x, y = (cw - probe.textlength(line, font=f)) / 2, pad + i * lh
        for stroke_w, colr in ((sw + 7, (255, 255, 255, 255)), (sw, (18, 14, 14, 255))):  # white sticker rim, then black outline
            layer = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
            ImageDraw.Draw(layer).text((x, y), line, font=f, fill=colr, stroke_width=stroke_w, stroke_fill=colr)
            out = Image.alpha_composite(out, layer)
        mask = Image.new("L", (cw, ch), 0)
        ImageDraw.Draw(mask).text((x, y), line, font=f, fill=255)
        top, bot = acc if (len(lines) == 1 or i > 0) else plain
        ys = np.clip((np.arange(ch) - y) / max(1, lh), 0, 1)[:, None]
        grad = np.zeros((ch, cw, 4), np.uint8)
        for c in range(3):
            grad[..., c] = (top[c] * (1 - ys) + bot[c] * ys).astype(np.uint8)
        grad[..., 3] = 255
        fill = Image.fromarray(grad, "RGBA")
        fill.putalpha(mask)
        out = Image.alpha_composite(out, fill)
    out = out.rotate(-5 if seed % 2 == 0 else 5, resample=Image.BICUBIC, expand=True)
    return _to_bgr_a(out)


def _round_badge(text, d, seed):
    img = Image.new("RGBA", (d, d), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    cx = cy = d / 2
    ro, n = d / 2 - 4, 22
    pts = [(cx + (ro if k % 2 == 0 else ro * 0.86) * math.cos(math.pi * k / n), cy + (ro if k % 2 == 0 else ro * 0.86) * math.sin(math.pi * k / n)) for k in range(2 * n)]
    dr.polygon(pts, fill=(235, 40, 45, 255))
    dr.line(pts + [pts[0]], fill=(20, 16, 16, 255), width=5)
    dr.ellipse((d * 0.12, d * 0.12, d * 0.88, d * 0.88), fill=(255, 226, 60, 255), outline=(20, 16, 16, 255), width=6)
    size = int(d * 0.30)
    while size > 14 and dr.textlength(text, font=_bold_font(size)) > d * 0.62:
        size -= 3
    f = _bold_font(size)
    tw = dr.textlength(text, font=f)
    dr.text(((d - tw) / 2, (d - size) / 2 - size * 0.08), text, font=f, fill=(200, 24, 36, 255), stroke_width=max(3, int(size * 0.09)), stroke_fill=(255, 255, 255, 255))
    img = img.rotate(10 if seed % 2 == 0 else -10, resample=Image.BICUBIC, expand=True)
    return _to_bgr_a(img)


def _bubble(text, w):
    h = int(w * 0.42)
    tail = int(h * 0.38)
    img = Image.new("RGBA", (w, h + tail), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    dr.polygon([(w * 0.62, h - 6), (w * 0.82, h - 6), (w * 0.86, h + tail)], fill=(255, 255, 255, 255))
    dr.line([(w * 0.62, h - 4), (w * 0.86, h + tail), (w * 0.82, h - 4)], fill=(20, 16, 16, 255), width=6)
    dr.rounded_rectangle((3, 3, w - 4, h), radius=int(h * 0.42), fill=(255, 255, 255, 255), outline=(20, 16, 16, 255), width=6)
    dr.line([(w * 0.64, h), (w * 0.80, h)], fill=(255, 255, 255, 255), width=8)
    size = int(h * 0.52)
    while size > 14 and dr.textlength(text, font=_bold_font(size)) > w * 0.80:
        size -= 3
    f = _bold_font(size)
    tw = dr.textlength(text, font=f)
    dr.text(((w - tw) / 2, (h - size) / 2 - size * 0.10), text, font=f, fill=(20, 16, 16, 255))
    return _to_bgr_a(img)


def make_thumbnail(story, bgs, thumb_path, seed):
    scenes, n = story["scenes"], len(story["scenes"])
    best, rank = (1 if n > 1 else 0), 99
    for i in range(1, n):
        e = scenes[i].get("emotion")
        r = THUMB_PRIORITY.index(e) if e in THUMB_PRIORITY else 50
        if r < rank:
            best, rank = i, r
    emo = scenes[best].get("emotion", "shocked")
    if emo not in THUMB_PRIORITY:
        emo = "shocked"
    pid = story.get("pillar_id") or _guess_pillar(" ".join(s.get("narration", "") for s in scenes))
    villain = any(s.get("companion") == "scammer" for s in scenes) or pid == "scam_alert"

    base = camera_frame(cv2.GaussianBlur(bgs[best], (0, 0), 2.0), "zoom_out", 0.35, 0.0)
    hsv = cv2.cvtColor(base, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.45, 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * 0.80, 0, 255)
    img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    cy0 = H * 0.62
    ang = np.arctan2(Y - cy0, X - W / 2)
    rays = (np.sin(ang * 14 + seed) > 0).astype(np.float32) * np.clip(1.15 - np.hypot(X - W / 2, Y - cy0) / (H * 0.75), 0, 1) * 0.30
    img = img * (1 - rays[..., None]) + np.array([150, 235, 255], np.float32) * rays[..., None]
    glow = np.exp(-(((X - W / 2) / (W * 0.45)) ** 2 + ((Y - H * 0.66) / (H * 0.30)) ** 2))[..., None] * 0.30
    img = img * (1 - glow) + np.array([120, 215, 255], np.float32) * glow
    rv = ((X - W / 2) / (W / 2)) ** 2 + ((Y - H / 2) / (H / 2)) ** 2
    img *= (1 - 0.35 * np.clip(rv - 0.3, 0, 1))[..., None]
    gh = int(H * 0.30)
    grad = np.linspace(0.88, 0.0, gh, dtype=np.float32)[:, None, None]
    img[:gh] = img[:gh] * (1 - grad) + np.array([30, 20, 24], np.float32) * grad
    img = np.ascontiguousarray(np.clip(img, 0, 255).astype(np.uint8))

    def put_char(sp, cx, ch_h, flip):
        col, msk = sp.finish(ch_h / SPRITE_H, flip, 1.0)
        dil = cv2.GaussianBlur(cv2.dilate(msk, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))), (0, 0), 1.2)
        ground_shadow(img, cx, H * 0.975, ch_h * 0.55)
        paste_sprite(img, cv2.merge([dil, dil, dil]), dil, cx, H * 0.975)  # white sticker outline
        paste_sprite(img, col, msk, cx, H * 0.975)

    hero_ch, hero_cx = (H * 0.56, W * 0.31) if villain else (H * 0.60, W * 0.43)
    if not villain:
        draw_prop(img, BADGE_PROP.get(pid, "money_coin"), W * 0.83, H * 0.50, 0.9, 1.0, 0.7, 0.0)
    gest = THUMB_GESTURE.get(emo, "cheek")
    pose = pose_for(gest, 1.0, 0.0, 0.0, 0.0) if gest in IK_GESTURES else None
    put_char(draw_haru(emo, 2, False, 100.0 if gest == "point" else 8.0, False, gest == "point", 0.0, 0.0, 0.0, 0.0, (0.0, 0.0), pose), hero_cx, hero_ch, False)
    if villain:
        put_char(draw_person(STYLES["scammer"], "determined", 0, False, 8.0, False, False, 0.0, 0.0, 0.0, 0.0, (0.7, 0.0)), W * 0.75, H * 0.48, True)

    head = re.sub(r"[^\w\s$%!?'.,&-]", "", (story.get("banner") or story.get("title", "")).upper()).strip()
    words = head.split() or ["WATCH", "THIS"]
    lines = [head]
    if len(words) >= 2:
        k = min(range(1, len(words)), key=lambda q: max(len(" ".join(words[:q])), len(" ".join(words[q:]))))
        lines = [" ".join(words[:k]), " ".join(words[k:])]
    hb, ha = _style_text(lines, int(W * 0.94), seed)
    blend_rgba(img, hb, ha, (W - ha.shape[1]) // 2, int(H * 0.02))
    bb, ba = _round_badge(BADGE_WORD.get(pid, "MONEY"), int(W * 0.30), seed)
    blend_rgba(img, bb, ba, int(W * 0.68), int(H * 0.285))
    if CFG.get("drama", {}).get("thumb_speech_bubble", False):  # OFF by default (no WAIT! / GASP! words)
        word = POP.get(emo, ["WAIT!"])[seed % len(POP.get(emo, ["WAIT!"]))]
        sb_, sa = _bubble(word, int(W * 0.52))
        blend_rgba(img, sb_, sa, int(W * 0.04), int(H * 0.285))
    cv2.rectangle(img, (0, 0), (W - 1, H - 1), (40, 50, 225), 14)
    out = cv2.resize(img, (R["out_width"], R["out_height"]), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(str(thumb_path), out, [cv2.IMWRITE_JPEG_QUALITY, 92])
    log("  thumbnail designed")


# ---- content-based tags ----
_GEN = set("the this that here what when why how you your they their there with from into over about after before more most just very one two three "
           "first last and but for are was were not can will new now all any each every still even also then than only some such".split())
PILLAR_TAGS = {
    "scam_alert": ["scam alert", "fraud warning", "how to avoid scams", "scam prevention tips", "phishing awareness"],
    "ipo_watch": ["ipo news", "ipo explained", "how ipos work", "new ipo", "ipo investing basics"],
    "market_news": ["stock market today", "market news explained", "wall street news", "stock market news"],
    "stock_watch": ["stock news", "earnings explained", "investing for beginners", "stock market basics"],
    "personal_finance": ["money tips", "personal finance tips", "save money", "financial literacy"],
}


def _guess_pillar(blob):
    b = (blob or "").lower()
    for pid, words in (("scam_alert", ("scam", "fraud", "phishing", "fake")), ("ipo_watch", ("ipo", "prospectus", "lock-up", "listing")),
                       ("stock_watch", ("earnings", "shares", "dividend", "buyback")), ("market_news", ("market", "fed", "yield", "inflation"))):
        if any(w in b for w in words):
            return pid
    return "personal_finance"


def clean_tags(tags, max_total=400, max_tags=25):
    """YouTube-safe tags: letters, digits, spaces and hyphens only, 3-30 chars, unique, short total."""
    out, seen, used = [], set(), 0
    for t in tags or []:
        t = re.sub(r"[^A-Za-z0-9 \-]", " ", str(t))
        t = re.sub(r"\s+", " ", t).strip(" -")
        key = t.lower()
        if len(t) < 3 or len(t) > 30 or key in seen:
            continue
        cost = len(t) + (2 if " " in t else 0) + 1
        if used + cost > max_total or len(out) >= max_tags:
            continue
        seen.add(key)
        out.append(t)
        used += cost
    return out


def dynamic_tags(story, max_total=330):
    scenes = story.get("scenes", [])
    topic = (story.get("topic", "") or "").split(" :: ")[0]
    head = " ".join([story.get("title", ""), story.get("banner", ""), topic])
    narr = " ".join(s.get("narration", "") for s in scenes)
    blob = head + " " + narr
    pid = story.get("pillar_id") or _guess_pillar(blob)
    ents = Counter()
    for m in re.findall(r"\b(?:[A-Z]{2,6}|[A-Z][a-z]{2,}(?:\s[A-Z][a-z]{2,})?)\b", blob):
        if m.lower() not in _GEN and not all(p.lower() in _GEN for p in m.split()):
            ents[m.lower()] += 1
    head_l = head.lower()
    top_ents = [e for e, c in ents.most_common(14) if 3 <= len(e) <= 28 and (c >= 2 or e in head_l)][:6]
    phrases = []
    for text in (story.get("banner", ""), story.get("title", ""), topic):
        words = [w.strip(".,!?'\"").lower() for w in re.findall(r"[A-Za-z0-9$%&'-]+", text)]
        for n in (3, 2):
            for k in range(len(words) - n + 1):
                seg = words[k:k + n]
                if seg[0] in _GEN or seg[-1] in _GEN:
                    continue
                p = " ".join(seg)
                if 6 <= len(p) <= 28 and p not in phrases:
                    phrases.append(p)
    kws = []
    for s in scenes:
        for k in s.get("keywords", []) or []:
            k = str(k).lower().strip()
            if 3 <= len(k) <= 28 and k not in kws and k not in _GEN:
                kws.append(k)
    base = [x for x in (phrases[:1] + top_ents[:1] + phrases[1:3]) if len(x.split()) >= 2 or x in top_ents]
    derived = [f"{x} scam" if pid == "scam_alert" else f"{x} explained" for x in (phrases[:2] + top_ents[:1])]
    year = datetime.now().year
    cand = (base[:2] + ["Shorts"] + list(story.get("tags") or []) + top_ents + phrases[:5] + kws[:8] + derived +
            PILLAR_TAGS.get(pid, []) + [f"{PILLAR_TAGS.get(pid, ['money tips'])[0]} {year}"])
    return clean_tags(cand, max_total=max_total, max_tags=24)


# ---- subtitles as a file (NOT burned into the video) ----
def build_srt(story, bounds, total):
    def ts(x):
        ms = int(round(max(0.0, x) * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"

    cues, idx = [], 1
    n = len(story["scenes"])
    for si, sc in enumerate(story["scenes"]):
        words = re.findall(r"\S+", sc.get("narration", "") or "")
        if not words:
            continue
        s0 = bounds[si][0] + (0.35 if si == 0 else 0.1)
        e0 = max(s0 + 0.6, (total if si == n - 1 else bounds[si][1]) - 0.1)
        groups, cur = [], []
        for w in words:
            cur.append(w)
            if len(cur) >= 8 or len(" ".join(cur)) >= 38 or re.search(r"[.!?]$", w):
                groups.append(cur)
                cur = []
        if cur:
            groups.append(cur)
        weights = [len(" ".join(g)) + 4 for g in groups]
        tot, t0 = float(sum(weights)), s0
        for g, wt in zip(groups, weights):
            t1 = t0 + (e0 - s0) * wt / tot
            txt = " ".join(g)
            if len(txt) > 24:  # two balanced lines
                half = len(g) // 2
                txt = " ".join(g[:half]) + "\n" + " ".join(g[half:])
            cues.append(f"{idx}\n{ts(t0)} --> {ts(t1)}\n{txt}\n")
            idx += 1
            t0 = t1
    return "\n".join(cues)


# ---- playlists: ONLY the 5 content-pillar playlists; each NEW video goes into its own pillar playlist ----
PLAYLIST_NAMES = {
    "scam_alert": "Scam Alerts", "ipo_watch": "IPO Watch", "market_news": "Market News",
    "stock_watch": "Stock Watch", "personal_finance": "Everyday Money",
}
PLAYLIST_DESC = {
    "scam_alert": "How today's scams really work, the red flags, and the one step that protects your money.",
    "ipo_watch": "New listings explained in plain words: filings, pricing, lock-ups and what to check.",
    "market_news": "Today's market headlines decoded: what moved, why it matters, and what it means for everyday investors.",
    "stock_watch": "Earnings, buybacks, splits and company news explained simply. Education only, never buy or sell tips.",
    "personal_finance": "Credit cards, budgets, savings, 401(k) and the hidden costs nobody mentions.",
}
PLAYLIST_ALIAS = {"latest_money_news": "market_news", "stock_market": "market_news"}
_PL_CACHE: dict = {}


def _norm(s):
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def _playlist_cfg():
    user = CFG.get("youtube", {}).get("playlists") or {}
    pc = {"enabled": True, "privacy": "public", "newest_first": True, "create_missing": True, "rename_to_exact": True}
    pc.update({k: v for k, v in user.items() if k in pc})
    ub = user.get("by_pillar") or {}
    pc["by_pillar"] = {}
    for key, name in PLAYLIST_NAMES.items():  # only these 5, nothing else is ever created
        u = ub.get(key) or {}
        pc["by_pillar"][key] = {"title": (u.get("title") or name).strip(), "description": u.get("description") or PLAYLIST_DESC[key],
                                "id": str(u.get("id") or "").strip()}
    return pc


def _http_reason(e):
    """Readable YouTube error: status, reason code and message."""
    try:
        import json as _json
        err = _json.loads(e.content.decode("utf-8", "ignore")).get("error", {})
        reasons = ",".join(x.get("reason", "") for x in err.get("errors", []))
        return f"{getattr(e.resp, 'status', '?')} {reasons} - {err.get('message', '')}".strip()
    except Exception:  # noqa: BLE001
        return str(e)[:300]


def _my_playlists(yt):
    if "list" not in _PL_CACHE:
        out, page = [], None
        for _ in range(20):
            r = yt.playlists().list(part="snippet", mine=True, maxResults=50, pageToken=page).execute()
            out += [(it["id"], it.get("snippet", {}).get("title", ""), it.get("snippet", {}).get("description", "")) for it in r.get("items", [])]
            page = r.get("nextPageToken")
            if not page:
                break
        _PL_CACHE["list"] = out
        log(f"  channel playlists found: {', '.join(x[1] for x in out) or 'none'}")
    return _PL_CACHE["list"]


def _resolve_playlist(yt, p, pc, lang):
    """Fixed id from studio.json > existing playlist with the same (or longer) name > create it once."""
    if p["id"]:
        return p["id"]
    want = _norm(p["title"])
    mine = _my_playlists(yt)
    exact = [x for x in mine if _norm(x[1]) == want]
    loose = [x for x in mine if _norm(x[1]).startswith(want + " ")]  # e.g. an older 'Scam Alerts | Spot the Trick'
    hit = (exact or loose or [None])[0]
    if hit:
        if not exact and pc["rename_to_exact"]:
            try:
                yt.playlists().update(part="snippet", body={"id": hit[0], "snippet": {"title": p["title"], "description": hit[2] or p["description"]}}).execute()
                log(f"  playlist renamed: '{hit[1]}' -> '{p['title']}'")
            except Exception as e:  # noqa: BLE001
                log(f"  playlist rename skipped: {str(e)[:150]}")
        return hit[0]
    if not pc["create_missing"]:
        log(f"  playlist '{p['title']}' not found on the channel and create_missing is off")
        return None
    body = {"snippet": {"title": p["title"][:150], "description": p["description"][:4900], "defaultLanguage": lang},
            "status": {"privacyStatus": pc["privacy"]}}
    pid = yt.playlists().insert(part="snippet,status", body=body).execute()["id"]
    _PL_CACHE["list"].append((pid, p["title"], p["description"]))
    log(f"  playlist created: {p['title']}")
    return pid


def add_to_playlists(yt, vid, story, lang="en"):
    """Adds ONLY the newly uploaded video to its ONE pillar playlist (Scam Alerts, IPO Watch, Market News, Stock Watch, Everyday Money)."""
    from googleapiclient.errors import HttpError
    pc = _playlist_cfg()
    if not pc.get("enabled", True):
        log("  playlists off in studio.json")
        return
    blob = " ".join(s.get("narration", "") for s in story.get("scenes", []))
    key = PLAYLIST_ALIAS.get(story.get("pillar_id") or "", story.get("pillar_id") or "")
    if key not in pc["by_pillar"]:
        key = _guess_pillar(blob)
    p = pc["by_pillar"][key]
    log(f"  playlist for this video: {p['title']} (pillar: {key})")
    try:
        plid = _resolve_playlist(yt, p, pc, lang)
    except HttpError as e:
        reason = _http_reason(e)
        log(f"  playlist lookup failed: {reason}")
        if "insufficient" in reason.lower() or reason.startswith("403"):
            log("  -> the token used here has no youtube.force-ssl scope (see the 'YouTube token' line above)")
        return
    if not plid:
        return
    body = {"snippet": {"playlistId": plid, "resourceId": {"kind": "youtube#video", "videoId": vid}}}
    if pc.get("newest_first", True):
        body["snippet"]["position"] = 0
    for attempt in range(8):
        try:
            yt.playlistItems().insert(part="snippet", body=body).execute()
            log(f"  added to playlist: {p['title']}")
            return
        except HttpError as e:
            code, reason = getattr(e.resp, "status", 0), _http_reason(e)
            if code == 400 and "position" in body["snippet"]:  # playlist is auto-sorted: add without a position
                body["snippet"].pop("position")
                continue
            if code in (404, 409, 429, 500, 503) or "videoNotFound" in reason:  # brand-new video not visible yet: wait and retry
                log(f"  playlist add try {attempt + 1}: {reason[:160]} (waiting 15 s)")
                time.sleep(15)
                continue
            log(f"  playlist add failed: {reason}")
            if code == 403:
                log("  -> 403: token scope missing, or the playlist belongs to another channel / Brand account")
            return
    log("  playlist add gave up after retries")


def upload_youtube_v2(video, story, lang, credits, privacy, thumb=None):
    """Upload + tags + thumbnail (retried) + captions + playlists. Always returns the video id."""
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError
    from googleapiclient.http import MediaFileUpload, MediaInMemoryUpload

    # no 'scopes' here on purpose: the access token then carries every scope the refresh token was granted
    creds = Credentials(None, refresh_token=env("YOUTUBE_REFRESH_TOKEN", "YT_REFRESH_TOKEN"),
                        client_id=env("YOUTUBE_CLIENT_ID", "YT_CLIENT_ID"), client_secret=env("YOUTUBE_CLIENT_SECRET", "YT_CLIENT_SECRET"),
                        token_uri="https://oauth2.googleapis.com/token")
    tok_var = "YOUTUBE_REFRESH_TOKEN" if os.environ.get("YOUTUBE_REFRESH_TOKEN") else "YT_REFRESH_TOKEN"
    try:  # show which secret is used and what it may do (playlists + captions need youtube.force-ssl)
        from google.auth.transport.requests import Request
        creds.refresh(Request())
        sc = requests.get("https://oauth2.googleapis.com/tokeninfo", params={"access_token": creds.token}, timeout=15).json().get("scope", "")
        log(f"  YouTube token from secret {tok_var}; scopes: {sc or 'unknown'}")
        if not any(x.endswith("/youtube") or x.endswith("youtube.force-ssl") for x in sc.split()):
            log(f"  !! secret {tok_var} has NO youtube.force-ssl scope: playlists and captions will fail. Put the NEW refresh token in {tok_var}"
                + (" (YOUTUBE_REFRESH_TOKEN is used before YT_REFRESH_TOKEN)" if tok_var == "YOUTUBE_REFRESH_TOKEN" else ""))
    except Exception as e:  # noqa: BLE001
        log(f"  token check skipped: {str(e)[:150]}")
    yt = build("youtube", "v3", credentials=creds, cache_discovery=False)
    yc = CFG["youtube"]
    own = clean_tags(story.get("tags") or [], max_total=330, max_tags=24)
    tags = clean_tags(own + list(yc.get("extra_tags", [])), max_total=440, max_tags=32) or ["money tips", "personal finance", "Shorts"]
    log("  tags for upload: " + ", ".join(tags))
    hash_src = [t for t in own if t.lower() != "shorts"][:2]
    hashtags = " ".join(["#" + re.sub(r"\W+", "", t.title()) for t in hash_src if re.sub(r"\W+", "", t)] + ["#Shorts"])
    desc = story["description"].strip()
    if story.get("sources"):
        desc += "\n\nSources:\n" + "\n".join(f"- {x['publisher']}: {x['title']}" + (f" {x['url']}" if x.get("url") else "") for x in story["sources"][:4])
    desc += "\n\n" + hashtags
    if credits:
        desc += "\n\nImage credits:\n" + "\n".join(credits)
    desc += "\n\nEducational content only, not financial, legal or tax advice. Story, images and voice created with AI. Characters and examples are fictional."

    def insert(tag_list):
        body = {
            "snippet": {"title": story["title"][:100], "description": desc[:4900], "tags": tag_list, "categoryId": yc["category_id"],
                        "defaultLanguage": lang, "defaultAudioLanguage": lang},
            "status": {"privacyStatus": privacy, "selfDeclaredMadeForKids": bool(yc["made_for_kids"]),
                       "containsSyntheticMedia": bool(yc["contains_synthetic_media"])},
        }
        media = MediaFileUpload(str(video), mimetype="video/mp4", resumable=True, chunksize=8 * 1024 * 1024)
        req = yt.videos().insert(part="snippet,status", body=body, media_body=media)
        resp = None
        while resp is None:
            status, resp = req.next_chunk(num_retries=5)
            if status:
                log(f"  upload {int(status.progress() * 100)}%")
        return resp["id"]

    try:
        vid = insert(tags)
    except HttpError as e:
        if "invalidTags" not in str(e):
            raise
        log("  YouTube rejected the tags, retrying with safe tags")
        vid = insert(["money tips", "personal finance", "Shorts"])
    log(f"  uploaded: https://youtu.be/{vid}  (privacy: {privacy})")

    if thumb is not None and Path(thumb).is_file():
        tp = Path(thumb)
        if tp.stat().st_size > 1_900_000:  # YouTube limit is 2 MB
            im = cv2.imread(str(tp))
            cv2.imwrite(str(tp), im, [cv2.IMWRITE_JPEG_QUALITY, 82])
        for attempt in range(6):
            try:
                yt.thumbnails().set(videoId=vid, media_body=MediaFileUpload(str(tp), mimetype="image/jpeg")).execute()
                log("  thumbnail set on YouTube")
                break
            except HttpError as e:
                code = getattr(e.resp, "status", 0)
                log(f"  thumbnail try {attempt + 1} failed ({code}): {str(e)[:260]}")
                if code in (401, 403):
                    log("  -> a 403 here means the channel is not verified for custom thumbnails (verify at youtube.com/verify) or the token lacks permission")
                    break
                time.sleep(10)
            except Exception as e:  # noqa: BLE001
                log(f"  thumbnail try {attempt + 1} failed: {str(e)[:200]}")
                time.sleep(10)

    srt = story.get("srt")
    if srt and CFG.get("drama", {}).get("captions_srt", True):
        try:
            yt.captions().insert(
                part="snippet",
                body={"snippet": {"videoId": vid, "language": lang, "name": "English" if lang == "en" else lang, "isDraft": False}},
                media_body=MediaInMemoryUpload(srt.encode("utf-8"), mimetype="application/octet-stream")).execute()
            log("  captions uploaded to YouTube")
        except Exception as e:  # noqa: BLE001
            log(f"  captions NOT uploaded: {str(e)[:300]}")
            log("  -> captions need a refresh token that includes the youtube.force-ssl scope; the .srt file is saved in the output folder")

    try:
        add_to_playlists(yt, vid, story, lang)
    except Exception as e:  # noqa: BLE001
        log(f"  playlists skipped: {str(e)[:200]}")
    return vid


# ---------------------------------------------------------------------------
# 7. GEMINI PROMPT UPGRADE + INSTALL
# ---------------------------------------------------------------------------
def _patch(text, old, new):
    if old not in text:
        log(f"  (boost) prompt anchor not found, skipped: {old[:50]!r}")
        return text
    return text.replace(old, new, 1)


STORY_SPINE = (
    "STORY SPINE for about $seconds seconds (the whole explanation MUST be finished inside this time; never leave the viewer "
    "without the answer, the impact and the action):\n"
    "  Beat 1, HOOK (0 to 3 s): one surprising concrete fact or a relatable 'you' moment. Curiosity first, not fear.\n"
    "  Beat 2, WHAT HAPPENED (3 to 10 s): the news or situation in one or two plain sentences, naming the source once.\n"
    "  Beat 3, WHY IT MATTERS TO YOU (10 to 20 s): the real effect on a viewer's money, with ONE small imagined example in simple dollar numbers (say 'imagine').\n"
    "  Beat 4, RE-HOOK (about 20 s): 'But here's the part most people miss...' or a direct question.\n"
    "  Beat 5, HOW IT WORKS / THE TWIST (20 to 35 s): the mechanism in 2 or 3 short steps, like explaining to a friend over coffee.\n"
    "  Beat 6, WHAT TO CHECK (35 to 45 s): exactly two concrete checks or one action viewers can do today, and where to check it (official app, statement, filing, the number on the card).\n"
    "  Beat 7, PAYOFF (45 s to the end): a one-sentence takeaway that answers the hook, a warm confident line from $hero, then the one-word comment question.\n"
    "Every scene does ONE job from this list. Each scene starts where the previous one ended, using natural bridges "
    "('so', 'but', 'here's why', 'that's where it gets interesting', 'and the fix?'). Cut filler, never repeat a point, every sentence must earn its place."
)

DRAMA_RULES = (
    "STORY AND ACTING RULES (very important): make it feel like a fun, friendly mini movie, not a lecture and not a horror trailer. "
    "$hero is the viewer's smart, upbeat friend: curious, witty, calm, always on the viewer's side. "
    "(a) Emotional arc: curiosity -> concern -> 'aha!' -> relief -> confidence. "
    "(b) Change $hero's emotion in EVERY scene and never repeat one in two scenes in a row. Use AT MOST three fear emotions in the whole story "
    "(shocked, scared, panic, gasp, crying, angry), never two of them in a row. Use AT LEAST four happy-side emotions "
    "(happy, laughing, excited, proud, wink, smirk), and the last two scenes are always happy-side (proud, happy, excited or laughing). "
    "Other good choices: surprised, curious-looking suspicious, thinking, serious, deadpan, determined. evil only for the scammer's trick moment. "
    "(c) Give EVERY scene a different gesture: cheer, wave or open for good moments, think for working it out, point for the key fact, stop for a real warning. "
    "Use action jump for the 'aha' and for relief, and walk for investigating scenes. "
    "(d) Use a companion in 4 to 6 scenes: the scammer only in trick scenes, Maya (friend) asks the question the viewer is thinking, "
    "the banker or Grandma Rose gives the safe advice. "
    "(e) Put one light comedy beat (smirk, deadpan, wink or laughing at a dry joke) in the first half and one clear 'aha!' moment in the second half. "
    "(f) The last narration line echoes the hook so the video loops, then asks a one-word question viewers can answer in the comments "
    "(for example: comment CHECKED if you looked at your statement today). "
    "(g) NEVER show or describe a human face, portrait or close-up of a person in image_prompt, art_queries or stock_query: objects, places and scenery only. "
)
TAG_TEXT = ("tags (15 to 20 specific lowercase tags built from THIS video's own content: the exact scam, company, event or product names that appear in the supplied facts, "
            "the mechanism, plain phrases people type into search such as how to ..., is ... a scam, ... explained, and 3 broad tags; no # sign, each under 30 characters, "
            "never tags that belong to a different topic)")


def upgrade_prompt(tpl):
    t = tpl.template
    t = _patch(t, "- camera: one of $cams",
               "- camera: one of $cams. Direct it like a film director: punch_in = fast shocking push-in (hook and big reveals); "
               "zoom_in = slow tension build; dutch_in = tilted unsettling push-in for danger or a trick; dutch_out = tilted pull-back when the trap springs; "
               "zoom_out = reveal or relief; pan_up = hope or rising numbers; pan_down = loss or studying details; crane_up / crane_down = rising or sinking feeling; "
               "drift_left / drift_right = calm travelling shot or walking; orbit_left / orbit_right = suspicion, investigating, weighing two options. "
               "Never use the same camera in two scenes in a row. Open with punch_in or zoom_in and end with zoom_out or pan_up.")
    t = _patch(t, "SCENES: split the story into $n_min to $n_max scenes",
               STORY_SPINE + "\n\nSCENES: split the story into 10 to 12 scenes (a new picture every 4 to 5 seconds keeps people watching)")
    t = _patch(t, "1. HOOK, first 3 seconds: a shocking line or a question that opens a curiosity gap.",
               "1. HOOK, first 3 seconds: a surprising concrete fact, a relatable 'you' moment or a question that opens a curiosity gap, ending with an open loop "
               "that promises a payoff later (for example: and the last step takes ten seconds).")
    t = _patch(t, "3. SUSPENSE: build tension.",
               "2b. RE-HOOK at about 20 seconds: the scene that begins after roughly 45 spoken words MUST open with a pattern interrupt that re-opens curiosity, "
               "for example 'But here is the part most people miss.', 'Okay, plot twist.' or a direct question that promises a reveal in the next few seconds. "
               "3. SUSPENSE: build light tension.")
    t = _patch(t, "Style: short punchy spoken sentences,",
               "Voice: write exactly how a friendly, witty, upbeat 25-year-old would say it out loud to a friend: contractions, 'you', one idea per sentence, light humour, "
               "no jargon or stiff words (explain any money term in five words or less), and one or two comedy beats (a dry joke or playful exaggeration that never distorts a fact). "
               "Leave the viewer feeling smarter and in control, not scared. Style: short punchy spoken sentences,")
    t = _patch(t, "Use the stronger ones (shocked, scared, angry, laughing, sad) at the real turning points.",
               "Keep it fun: fear emotions (shocked, scared, angry) only at one or two real turning points, and plenty of happy ones "
               "(happy, laughing, excited, proud, wink, smirk), especially for the 'aha' and the ending.")
    t = _patch(t, "Acting: change $hero's emotion",
               "Acting range: besides the basic emotions use serious (facts and warnings), deadpan or smirk (dry jokes and sarcasm), excited or laughing (fun moments and the 'aha'), "
               "proud (the smart move), wink (a sly aside to the viewer). Put at least one comedy beat (deadpan, smirk, laughing or wink) in the middle of the story. "
               "Acting: change $hero's emotion")
    t = _patch(t, "- effect: one of $effs",
               "- effect: one of $effs (embers = rising danger or heat, ink_dust = quiet mystery, rain = sadness or panic, coins = money moments, "
               "petals, lanterns or fireflies = hope, relief and happy endings)")
    if CFG.get("boost", {}).get("illustrated_mode"):
        sheet = CFG.get("character_sheet", "").replace("$", "")
        t = _patch(t, "Keep a flat open ground area across the lower third where the characters will stand.",
                   "Frame it as a bust or close-up portrait where the face fills the middle of the picture.")
        t = _patch(t, "No people, no text or letters.",
                   "Show ONE clearly drawn main person (bust or close-up) whose exaggerated facial expression matches the emotion of the scene, plus one or two story objects. "
                   "Describe recurring people exactly like this every time: " + sheet + " Never put text or letters in the picture. "
                   "Every scene must be a visibly different place, person pose and colour mood so no two pictures look alike.")
    else:
        t = _patch(t, "No people, no text or letters.",
                   "No people, no faces, no text or letters. State the camera angle that matches the scene's camera (low angle, high angle, wide establishing shot, close-up on one object) "
                   "and keep the look classical sumi-e or ukiyo-e. Every scene must be a visibly different place, object and colour mood so no two pictures look alike. "
                   "Happy scenes get warm golden light; warning scenes get cool blue dusk.")
    t = _patch(t, 'Return ONLY valid JSON in this shape:\n{"title":"","description":"","tags":[]',
               'Return ONLY valid JSON in this shape:\n{"title":"","banner":"","description":"","tags":[]')
    t = _patch(t, "Also give: title (max 60 characters",
               "Also give: banner (2 to 4 words, ALL CAPS, max 24 characters: a punchy headline for the huge on-screen title and the thumbnail, in the style of THE IPO TRAP, "
               "CHECK THIS FIRST or FAKE TEXT ALERT; no quotation marks), title (max 60 characters")
    t = _patch(t, "tags (12 to 15 short tags about personal finance, scams, money news and this topic, no # sign)", TAG_TEXT)
    t = _patch(t, "Make the 3 terms different and ordered from best match to safest.",
               "Make the 3 terms different and ordered from best match to safest: the first is the best classical motif, the second a broader related subject, "
               "the third a very common subject (mountain, river, boat, bamboo, moon, village) that museums always have, so a search never comes back empty.")
    t = _patch(t, "The angle nobody talks about: $angle",
               "Angle, story format and viewer lens (follow ALL of them so this episode is clearly different from earlier ones): $angle")
    t = _patch(t, "HOW TO WRITE IT (about $words words, spoken in about $seconds seconds)",
               "HOW TO WRITE IT (about $words words, spoken in about $seconds seconds; finish the full explanation within this length). "
               "Open with the most surprising concrete fact from the supplied facts. "
               "For IPO, market and stock stories explain the mechanism (why it matters, what to check) without naming what to buy or sell")
    t = _patch(t, "Return ONLY valid JSON in this shape:", DRAMA_RULES + "\n\nReturn ONLY valid JSON in this shape:")
    return Template(t)


EXPORTS = ["get_brief", "camera_frame", "reveal_field", "layout_props", "Particles", "get_backgrounds", "ink_paint", "render", "pick_art"]


def install(g):
    """Called from anime_studio.py:  studio_boost.install(globals())"""
    CFG_ = g["CFG"]
    dcfg = CFG_.setdefault("drama", {})
    dcfg.setdefault("pop_words", False)
    dcfg.setdefault("thumb_speech_bubble", False)
    dcfg.setdefault("joy_effects", True)
    if dcfg.get("no_faces", True):  # no AI cartoon portraits, no face pictures anywhere
        CFG_.setdefault("boost", {})["illustrated_mode"] = False
        CFG_.setdefault("image_sources", {})["pollinations"] = False
        CFG_["use_gemini_images"] = False
    for k, v in g.items():  # borrow everything we do not define ourselves (W, H, CFG, PROPS, draw_prop ...)
        if not k.startswith("__") and k not in globals():
            globals()[k] = v
    orig_clean = g["clean_story"]

    def clean_story_b(d):
        story = orig_clean(d)
        try:
            balance_emotions(story["scenes"])
        except Exception as e:  # noqa: BLE001
            log(f"  (acting) balance skipped: {str(e)[:100]}")
        assign_cameras(story["scenes"])
        story["banner"] = _banner_text(d, story)
        return story

    orig_make, orig_fallback = g["make_story"], g["fallback_story"]

    def make_story_b(lang, brief, used_titles):
        story = orig_make(lang, brief, used_titles)
        srcs = brief.get("sources") or []
        story["topic"] = (brief["topic"] + (" :: " + "; ".join(x["title"][:90] for x in srcs) if srcs else ""))[:400]
        if CFG.get("drama", {}).get("dynamic_tags", True):
            try:  # tags are built here, after title, banner and headline are all known
                story["tags"] = dynamic_tags(story)
                log("  tags: " + ", ".join(story["tags"][:10]))
            except Exception as e:  # noqa: BLE001
                log(f"  (drama) tags skipped: {str(e)[:100]}")
        return story

    def fallback_story_b(brief, lang):
        b = dict(brief)
        real = b.get("pillar_id", "personal_finance")
        b["pillar_id"] = FALLBACK_ALIAS.get(real, real)
        story = orig_fallback(b, lang)
        story["pillar_id"] = real
        return story

    g["make_story"], g["fallback_story"] = make_story_b, fallback_story_b

    # expressions
    _ORIG.update(brows=g["_brows"], mouth=g["_mouth"], eye=g["_eye"], draw_person=g["draw_person"], reaction=g["reaction"], look=g["emotion_look"])
    g["_brows"], g["_mouth"], g["_eye"] = _brows_b, _mouth_b, _eye_b
    g["draw_person"], g["reaction"], g["emotion_look"] = draw_person, reaction_b, emotion_look_b
    g["EMOTIONS"].extend(e for e in NEW_EMOTIONS if e not in g["EMOTIONS"])
    g["COMP_EMO"].update({"serious": "worried", "smirk": "happy", "deadpan": "neutral", "excited": "happy", "wink": "happy"})
    if "DEMO_ACT" in g:  # --demo now shows the new expressions
        g["DEMO_ACT"][:] = [("shocked", "cheek"), ("serious", "none"), ("suspicious", "open"), ("scared", "stop"),
                            ("deadpan", "think"), ("smirk", "open"), ("excited", "cheer"), ("wink", "point")]

    # re-hook tagging happens once the scene times are known (before the audio mix and the render)
    orig_mix = g["make_mix"]

    def make_mix_b(voice_wav, out_wav, seed, story=None, bounds=None):
        if story is not None and bounds is not None:
            try:
                mark_rehook(story, bounds, CFG.get("boost", {}))
            except Exception as e:  # noqa: BLE001
                log(f"  re-hook skipped: {str(e)[:100]}")
        return orig_mix(voice_wav, out_wav, seed, story, bounds)

    # voice: try the configured voice, then the fallbacks, and only then the robotic offline voice
    orig_voice = g["make_voice"]

    def make_voice_b(story, lang, out_wav):
        primary = CFG["voices"][lang]
        order = [primary] + [v for v in (CFG.get("voice_candidates") or {}).get(lang, []) if v != primary]
        allow = CFG.get("allow_offline_tts_fallback", False)
        CFG["allow_offline_tts_fallback"] = False
        try:
            for v in order:
                CFG["voices"][lang] = v
                try:
                    orig_voice(story, lang, out_wav)
                    log(f"  voice used: {v}")
                    return
                except Exception as e:  # noqa: BLE001
                    log(f"  voice {v} failed: {str(e)[:120]}")
        finally:
            CFG["voices"][lang] = primary
            CFG["allow_offline_tts_fallback"] = allow
        orig_voice(story, lang, out_wav)  # original behaviour, including the offline fallback

    g["make_mix"], g["make_voice"] = make_mix_b, make_voice_b
    g["CAMERAS"][:] = CAMERAS_B
    g["EFFECTS"][:] = EFFECTS_B
    for name in EXPORTS:
        g[name] = globals()[name]
    g["clean_story"] = clean_story_b
    g["CAND_FUNCS"]["commons"] = _cands_commons_b
    g["CAND_FUNCS"]["openverse"] = _cands_openverse
    g["STORY_PROMPT"] = upgrade_prompt(g["STORY_PROMPT"])

    # ---------------- drama pack ----------------
    if dcfg.get("no_faces", True):
        orig_decode = g["decode"]

        def decode_nf(data):
            img = orig_decode(data)
            if img is None:
                return None
            if has_face(img):
                log("  skipped a picture with a face")
                return None
            return img

        globals()["decode"] = decode_nf  # used by the museum / photo pickers in this file

    for e in DRAMA:
        if e not in g["EMOTIONS"]:
            g["EMOTIONS"].append(e)
    g["COMP_EMO"].update({"crying": "sad", "panic": "scared", "evil": "suspicious", "gasp": "surprised", "proud": "happy"})
    CAM_BY_EMOTION.update({"crying": ["zoom_out", "crane_down", "pan_down"], "panic": ["dutch_in", "punch_in", "zoom_in"],
                           "evil": ["orbit_left", "dutch_in", "zoom_in"], "gasp": ["punch_in", "crane_down", "zoom_in"],
                           "proud": ["crane_up", "pan_up", "zoom_out"]})
    SHAKE_BY_EMOTION.update({"panic": 7.0, "gasp": 9.0, "crying": 2.0, "evil": 3.0, "scared": 5.0})
    _P.update(brows=g["_brows"], mouth=g["_mouth"], eye=g["_eye"], draw_person=g["draw_person"], reaction=g["reaction"], look=g["emotion_look"])
    g["_brows"], g["_mouth"], g["_eye"], g["draw_person"] = _brows_d, _mouth_d, _eye_d, _draw_person_d
    g["reaction"] = lambda emotion, t, pos_x: _P["reaction"](D_BASE.get(emotion, emotion), t, pos_x)
    g["emotion_look"] = lambda emotion, t: _P["look"](D_BASE.get(emotion, emotion), t)

    prev_render = g["render"]

    def render_d(story, lang, bgs, bounds, total, audio, out_mp4, thumb, seed, voice_wav):
        fx = _Fx(story, bounds, total, seed, dcfg)
        orig_sf = globals()["start_ffmpeg"]
        globals()["start_ffmpeg"] = lambda *a, **k: _Proc(orig_sf(*a, **k), fx)
        try:
            prev_render(story, lang, bgs, bounds, total, audio, out_mp4, thumb, seed, voice_wav)
        finally:
            globals()["start_ffmpeg"] = orig_sf
        if dcfg.get("thumbnail", True):
            try:
                make_thumbnail(story, bgs, thumb, seed)
            except Exception as e:  # noqa: BLE001
                log(f"  (drama) thumbnail kept simple: {str(e)[:100]}")
        if dcfg.get("captions_srt", True):
            try:
                story["srt"] = build_srt(story, bounds, total)
                Path(out_mp4).with_suffix(".srt").write_text(story["srt"], encoding="utf-8")
            except Exception as e:  # noqa: BLE001
                log(f"  (drama) srt skipped: {str(e)[:100]}")

    g["render"] = render_d

    g["upload_youtube"] = upload_youtube_v2
    try:  # world pack: fable storytelling, new animal / temple assets, sumi world backgrounds, real video b-roll
        import studio_world
        globals()["_WORLD"] = studio_world
        studio_world.install(g)
    except Exception as ex:  # noqa: BLE001
        g["log"](f"  (world) pack not loaded: {str(ex)[:160]}")
    g["log"]("studio_boost v3 installed: balanced happy acting, joy FX, no pop words, story spine, playlists, no faces, SRT captions")
