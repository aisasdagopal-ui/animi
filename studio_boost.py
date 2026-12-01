# -*- coding: utf-8 -*-
"""
studio_boost.py  -  upgrade pack for anime_studio.py  (Money Plot Twist)

HOW IT PLUGS IN
  Put this file next to anime_studio.py and add these two lines to anime_studio.py,
  just ABOVE the final   if __name__ == "__main__":   line:

      import studio_boost
      studio_boost.install(globals())

WHAT IT CHANGES
  1. Props never overlap: collision-aware layout with a guaranteed gap (clock, calendar, ...).
  2. Pictures: a different image for every scene (perceptual-hash de-duplication), museum art
     for ALL scenes (motif translation finance -> classical East Asian art), then topic photos
     from Pexels / Pixabay / Unsplash / Openverse / Commons turned into ink paintings,
     then a drawn fallback.  Pexels is now optional: Openverse + Commons need no key.
  3. Camera: 13 director-style moves (punch-in, dutch tilt, orbit, crane ...), picked to match the
     emotion, never repeated twice in a row, tracking shots for walking scenes, shake on shocks.
  4. Animation: 2.5D depth parallax, 7 ink transitions, mood colour grading, impact flash,
     manga speed lines, embers / ink-dust particles, caption slide-up, progress bar, hanko seal.
  5. Gemini prompt: camera-direction guide, camera angle in image prompts, safer art_queries.
"""
from __future__ import annotations

import os
import random
import re
import time
from string import Template

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw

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
# 2. PROP LAYOUT WITHOUT OVERLAP
# ---------------------------------------------------------------------------
# half-width, height above the anchor, depth below the anchor (local prop units, incl. animated parts)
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
    if style in ("wipe_lr", "wipe_rl"):  # horizontal brush strokes sweeping across
        f = X / W if style == "wipe_lr" else 1 - X / W
        return 0.74 * f + 0.26 * noise(H // 9 + 2, 4)
    if style in ("wipe_up", "wipe_down"):  # vertical strokes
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


def ink_paint(img):
    """Photograph -> sumi-e style: washed tones, brush-line edges, soft colour, rice paper."""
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


def _topic_photo(sc, seed, hashes):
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
                img = ink_paint(dec)
                dup, hh = b_is_dup(img, hashes)
                if dup:
                    continue
                return img, hh, c["credit"], prov
    return None


def get_backgrounds(story, seed, demo, have_gemini, used_art=None):
    global _ART_DEADLINE
    _ART_DEADLINE = time.time() + float(CFG.get("art_time_budget_s", 240))
    scenes = story["scenes"]
    rng = random.Random(seed)
    src_cfg = CFG["image_sources"]
    art_all = bool(CFG.get("boost", {}).get("art_for_all_scenes", True))
    used = set(used_art or set())
    new_ids, credits, bgs, hashes = [], [], [], []
    for i, sc in enumerate(scenes):
        img, src, kind = None, "procedural", scene_kind(sc)
        if not demo:
            a = find_asset(sc["keywords"])
            if a is not None:
                img, src = cv2.imread(str(a)), "asset"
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
            if img is None:  # no museum picture: a topic photo painted in ink
                got = _topic_photo(sc, seed + i, hashes)
                if got:
                    img, hh, credit, prov = got
                    src = f"photo {prov} -> ink"
                    hashes.append(hh)
                    credits.append(credit)
            if img is None and kind != "finance":
                a = any_asset(rng)
                if a is not None:
                    img, src = cv2.imread(str(a)), "asset"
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
        cap = make_caption(sc["caption"], lang)
        parts = Particles(sc["effect"], seed + si)
        field = reveal_field(rng, trans[(si + seed) % len(trans)])
        comp = sc.get("companion", "none")
        hero_x = {"left": 0.30, "center": 0.50, "right": 0.70}[sc["position"]]
        comp_x = (0.74 if hero_x < 0.5 else 0.26) if comp != "none" else None
        props = layout_props(sc, hero_x, comp_x)
        fg = make_foreground(fg_kinds[(si + seed) % len(fg_kinds)], seed + si * 17)
        fg_dir = 1 if si % 2 == 0 else -1
        bg = cv2.GaussianBlur(bgs[si], (0, 0), 1.3)
        birds = si % 2 == 0 and sc["effect"] in ("mist", "none", "petals", "leaves") and not sc.get("crowd")
        crowd = Crowd(seed + si * 7) if sc.get("crowd") else None
        danger = comp == "scammer" or sc["emotion"] in ("worried", "scared", "shocked", "angry")
        rev_frames = max(2, min(int(rev_sec * FPS), nf // 2))
        last = prev
        lut = make_grade_lut(sc.get("music", "calm")) if bc.get("grade", True) else None
        dep = make_depth(camera_frame(bg, sc["camera"], 0.5, 0.0)) if par_amp > 0 else None
        shake = SHAKE_BY_EMOTION.get(sc["emotion"], 0.0) + (6.0 if sc["camera"] == "punch_in" else 0.0)
        flash = bc.get("flash", True) and (sc["emotion"] == "shocked" or any(x in (sc.get("sfx") or []) for x in ("gong", "taiko")))
        lines_on = bool(speed) and sc["emotion"] in ("shocked", "scared", "angry")
        for k in range(nf):
            t = k / FPS
            u = k / max(1, nf - 1)
            cur = camera_frame(bg, sc["camera"], u, t, shake)
            if dep is not None:
                cur = apply_parallax(cur, dep, bx, by, sc["camera"], u, par_amp, 0.25)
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
            if comp != "none":
                ccol, cmsk, ccx, cfy, cch = companion_state(sc, k, nf, t, (f0 + k + 9) in blink_frames)
                ground_shadow(cur, ccx, H * 0.915, cch * 0.5)
                paste_sprite(cur, ccol, cmsk, ccx, cfy)
            col, msk, hcx, hfy, hch, lift = character_state(sc, k, nf, t, int(mouth[gf]), (f0 + k) in blink_frames)
            ground_shadow(cur, hcx, H * 0.93, hch * 0.55 * (1 - 0.5 * min(1.0, lift / (H * 0.06))))
            paste_sprite(cur, col, msk, hcx, hfy)
            for (pn, px, py, ps, pd, pg) in props:
                if not pg:
                    draw_prop(cur, pn, px, py, ps, t, u, pd)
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
                a_in = smooth((t - 0.45) / 0.5)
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
            if badge is not None and si == 0 and t < 3.8:
                ba = smooth(t / 0.25) * smooth((3.8 - t) / 0.4)
                bxx, byy = 36, int(H * 0.045)
                roi = out_u8[byy:byy + badge["h"], bxx:bxx + badge["w"]].astype(np.float32)
                al = badge["a"] * ba
                out_u8[byy:byy + badge["h"], bxx:bxx + badge["w"]] = np.clip(roi * (1 - al) + badge["rgb"] * 255 * al, 0, 255).astype(np.uint8)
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
            if not thumb_done and si == min(1, n_sc - 1) and k >= nf * 0.6:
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
# 7. GEMINI PROMPT UPGRADE + INSTALL
# ---------------------------------------------------------------------------
def _patch(text, old, new):
    if old not in text:
        log(f"  (boost) prompt anchor not found, skipped: {old[:50]!r}")
        return text
    return text.replace(old, new, 1)


def upgrade_prompt(tpl):
    t = tpl.template
    t = _patch(t, "- camera: one of $cams",
               "- camera: one of $cams. Direct it like a film director: punch_in = fast shocking push-in (hook and big reveals); "
               "zoom_in = slow tension build; dutch_in = tilted unsettling push-in for danger or a trick; dutch_out = tilted pull-back when the trap springs; "
               "zoom_out = reveal or relief; pan_up = hope or rising numbers; pan_down = loss or studying details; crane_up / crane_down = rising or sinking feeling; "
               "drift_left / drift_right = calm travelling shot or walking; orbit_left / orbit_right = suspicion, investigating, weighing two options. "
               "Never use the same camera in two scenes in a row. Open with punch_in or zoom_in and end with zoom_out or pan_up.")
    t = _patch(t, "- effect: one of $effs",
               "- effect: one of $effs (embers = rising danger or heat, ink_dust = quiet mystery, rain = sadness or panic, coins = money moments, petals or lanterns = hope)")
    t = _patch(t, "No people, no text or letters.",
               "No people, no text or letters. State the camera angle that matches the scene's camera (low angle, high angle, wide establishing shot, close-up on one object) "
               "and keep the look classical sumi-e or ukiyo-e. Every scene must be a visibly different place, object and colour mood so no two pictures look alike.")
    t = _patch(t, "Make the 3 terms different and ordered from best match to safest.",
               "Make the 3 terms different and ordered from best match to safest: the first is the best classical motif, the second a broader related subject, "
               "the third a very common subject (mountain, river, boat, bamboo, moon, village) that museums always have, so a search never comes back empty.")
    t = _patch(t, "The angle nobody talks about: $angle",
               "Angle, story format and viewer lens (follow ALL of them so this episode is clearly different from earlier ones): $angle")
    t = _patch(t, "HOW TO WRITE IT (about $words words, spoken in about $seconds seconds)",
               "HOW TO WRITE IT (about $words words, spoken in about $seconds seconds). Open with the most surprising concrete fact from the supplied facts. "
               "For IPO, market and stock stories explain the mechanism (why it matters, what to check) without naming what to buy or sell")
    return Template(t)


EXPORTS = ["get_brief", "camera_frame", "reveal_field", "layout_props", "Particles", "get_backgrounds", "ink_paint", "render", "pick_art"]


def install(g):
    """Called from anime_studio.py:  studio_boost.install(globals())"""
    for k, v in g.items():  # borrow everything we do not define ourselves (W, H, CFG, PROPS, draw_prop ...)
        if not k.startswith("__") and k not in globals():
            globals()[k] = v
    orig_clean = g["clean_story"]

    def clean_story_b(d):
        story = orig_clean(d)
        assign_cameras(story["scenes"])
        return story

    orig_make, orig_fallback = g["make_story"], g["fallback_story"]

    def make_story_b(lang, brief, used_titles):
        story = orig_make(lang, brief, used_titles)
        srcs = brief.get("sources") or []
        story["topic"] = (brief["topic"] + (" :: " + "; ".join(x["title"][:90] for x in srcs) if srcs else ""))[:400]
        return story

    def fallback_story_b(brief, lang):
        b = dict(brief)
        real = b.get("pillar_id", "personal_finance")
        b["pillar_id"] = FALLBACK_ALIAS.get(real, real)
        story = orig_fallback(b, lang)
        story["pillar_id"] = real
        return story

    g["make_story"], g["fallback_story"] = make_story_b, fallback_story_b
    g["CAMERAS"][:] = CAMERAS_B
    g["EFFECTS"][:] = EFFECTS_B
    for name in EXPORTS:
        g[name] = globals()[name]
    g["clean_story"] = clean_story_b
    g["CAND_FUNCS"]["commons"] = _cands_commons_b
    g["CAND_FUNCS"]["openverse"] = _cands_openverse
    g["STORY_PROMPT"] = upgrade_prompt(g["STORY_PROMPT"])
    g["log"]("studio_boost installed: no-overlap props, unique museum/topic images, new cameras, parallax, transitions")
