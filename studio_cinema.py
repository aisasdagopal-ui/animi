# -*- coding: utf-8 -*-
"""
studio_cinema.py - 3D story worlds, a real camera director and story sound for Money Plot Twist.
Install it AFTER studio_upgrade:

    import studio_upgrade
    studio_upgrade.install(globals())
    import studio_cinema
    studio_cinema.install(globals())

 * A small software 3D engine (pure numpy + OpenCV, no extra packages): perspective camera, depth sorting, lighting, fog,
   textured signs. Your 2D characters stand inside the 3D world, in front of and behind real objects.
 * Worlds picked from the story: train tracks, street with traffic, shopping mall, bank vault, canyon bridge, financial city,
   harbour. Moving trains, cars, ships, a turning vault wheel, steam.
 * Camera director: every scene is cut into shots (wide, low, orbit, close-ups, high crane, dutch tilt, environment shot) that move.
 * Sound for each world: train, traffic, wind, crowd, water, vault, whoosh on every cut.
 * Optional word-by-word captions (off by default): CFG["cinema"]["captions"] = true.

Preview with no keys:  python studio_cinema.py   (writes cinema_preview.png / cinema_preview.mp4)
"""
from __future__ import annotations

import math
import time
import os
import random
import re
import sys
import wave

import cv2
import numpy as np

W, H = 720, 1280
NEAR = 0.2
UP = np.array([0.0, 1.0, 0.0], np.float32)

TOD = {  # time of day: sky top, horizon, fog, sun direction, sun colour, ambient, lamps on   (BGR)
    "day": dict(top=(235, 196, 140), hor=(250, 238, 214), fog=(236, 226, 205), sun=(.35, .55, .76), sc=(.96, .98, 1.0), amb=.60, lamps=False),
    "sunset": dict(top=(150, 92, 112), hor=(110, 168, 250), fog=(150, 178, 232), sun=(.45, .28, .85), sc=(.55, .80, 1.0), amb=.50, lamps=True),
    "night": dict(top=(52, 30, 24), hor=(112, 72, 60), fog=(76, 52, 44), sun=(-.3, .6, .5), sc=(.95, .75, .55), amb=.40, lamps=True),
}


# ------------------------------------------------------------------ mesh builder
class Mesh:
    def __init__(self):
        self.F = []  # (verts, colour, normal, emissive, two_sided, texture)

    def quad(self, pts, col, n=None, emis=False, two=False, tex=None):
        P = np.array(pts, np.float32)
        if n is None:
            n = np.cross(P[1] - P[0], P[2] - P[0])
            ln = float(np.linalg.norm(n))
            n = n / ln if ln > 1e-6 else UP
        self.F.append((P, col, np.asarray(n, np.float32), emis, two, tex))

    def box(self, cx, y0, cz, sx, sy, sz, col, emis_sides=False, top=None):
        x0, x1, z0, z1, y1 = cx - sx / 2, cx + sx / 2, cz - sz / 2, cz + sz / 2, y0 + sy
        tc = top or col
        self.quad([(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)], tc, (0, 1, 0))
        self.quad([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], col, (0, 0, -1), emis_sides)
        self.quad([(x1, y0, z1), (x0, y0, z1), (x0, y1, z1), (x1, y1, z1)], col, (0, 0, 1), emis_sides)
        self.quad([(x0, y0, z1), (x0, y0, z0), (x0, y1, z0), (x0, y1, z1)], col, (-1, 0, 0), emis_sides)
        self.quad([(x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0)], col, (1, 0, 0), emis_sides)

    def disc(self, c, r, axis, col, n=10, emis=False, rot=0.0):
        pts = []
        for i in range(n):
            a = rot + 2 * math.pi * i / n
            ca, sa = r * math.cos(a), r * math.sin(a)
            pts.append((c[0], c[1] + ca, c[2] + sa) if axis == "x" else (c[0] + ca, c[1] + sa, c[2]) if axis == "z" else (c[0] + ca, c[1], c[2] + sa))
        nrm = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[axis]
        self.quad(pts, col, nrm, emis, True)

    def prism_z(self, cx, cy, z0, z1, r, col, n=8):
        ring = [(cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n)) for i in range(n + 1)]
        for (xa, ya), (xb, yb) in zip(ring, ring[1:]):
            nx, ny = (xa + xb) / 2 - cx, (ya + yb) / 2 - cy
            self.quad([(xa, ya, z0), (xb, yb, z0), (xb, yb, z1), (xa, ya, z1)], col, (nx, ny, 0))

    def ground(self, x0, x1, z0, z1, col, y=0.0, tile=12.0, alt=None):
        xs, zs = np.arange(x0, x1, tile), np.arange(z0, z1, tile)
        for i, a in enumerate(xs):
            for j, b in enumerate(zs):
                c = alt if (alt is not None and (i + j) % 2) else col
                self.quad([(a, y, b), (min(a + tile, x1), y, b), (min(a + tile, x1), y, min(b + tile, z1)), (a, y, min(b + tile, z1))], c, (0, 1, 0))

    def extend(self, other):
        self.F += other.F


def pack(meshes):
    faces = [f for m in meshes for f in m.F]
    n = len(faces)
    V = np.zeros((n, 16, 3), np.float32)
    cnt = np.zeros(n, np.int32)
    for i, f in enumerate(faces):
        k = min(16, len(f[0]))
        V[i, :k] = f[0][:k]
        V[i, k:] = f[0][k - 1]
        cnt[i] = k
    return dict(V=V, cnt=cnt, C=np.array([f[1] for f in faces], np.float32).reshape(-1, 3), N=np.array([f[2] for f in faces], np.float32).reshape(-1, 3),
                E=np.array([f[3] for f in faces], bool), T=np.array([f[4] for f in faces], bool), tex=[f[5] for f in faces], n=n)


# ------------------------------------------------------------------ camera + renderer
class Cam:
    def __init__(self, pos, target, fov=55.0, roll=0.0):
        self.pos, self.target, self.fov, self.roll = np.array(pos, np.float32), np.array(target, np.float32), fov, roll
        f = self.target - self.pos
        self.fwd = f / (np.linalg.norm(f) + 1e-9)
        r = np.cross(UP, self.fwd)
        self.right = r / (np.linalg.norm(r) + 1e-9)
        self.up = np.cross(self.fwd, self.right)

    def fpx(self, h):
        return (h / 2) / math.tan(math.radians(self.fov) / 2)

    def to_cam(self, P):
        d = P - self.pos
        return d @ self.right, d @ self.up, d @ self.fwd


def _clip_near(pc):
    """Sutherland-Hodgman against z = NEAR for one polygon in camera space (n,3)."""
    out = []
    for i in range(len(pc)):
        a, b = pc[i], pc[(i + 1) % len(pc)]
        ina, inb = a[2] >= NEAR, b[2] >= NEAR
        if ina:
            out.append(a)
        if ina != inb:
            t = (NEAR - a[2]) / (b[2] - a[2])
            out.append(a + (b - a) * t)
    return np.array(out, np.float32)


def _draw_tex(img, quad2d, tex, light):
    h, w = tex.shape[:2]
    src = np.array([(0, h), (w, h), (w, 0), (0, 0)], np.float32)  # quad order: bottom-left, bottom-right, top-right, top-left
    x, y, bw, bh = cv2.boundingRect(quad2d.astype(np.int32))
    x0, y0, x1, y1 = max(0, x), max(0, y), min(img.shape[1], x + bw), min(img.shape[0], y + bh)
    if x1 <= x0 or y1 <= y0 or bw > 6000 or bh > 6000:
        return
    M = cv2.getPerspectiveTransform(src, (quad2d - (x0, y0)).astype(np.float32))
    warp = cv2.warpPerspective(tex, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
    al = (mask.astype(np.float32) / 255.0)[..., None]
    roi = img[y0:y1, x0:x1]
    roi[:] = np.clip(roi * (1 - al) + warp.astype(np.float32) * light * al, 0, 255).astype(np.uint8)


def render(env, dyn, cam, Wd, Hd, sprites, shake=0.0):
    """Draw sky, all faces far to near and the sprites (actors, steam) in between. Returns BGR."""
    tod = env.tod
    fpx = cam.fpx(Hd)
    img = np.empty((Hd, Wd, 3), np.uint8)
    pitch = math.asin(float(np.clip(cam.fwd[1], -1, 1)))
    yh = int(Hd / 2 + fpx * math.tan(pitch))
    ys = np.arange(Hd, dtype=np.float32)
    f = np.clip(ys / max(1, yh), 0, 1)[:, None] ** 0.75
    top, hor = np.array(tod["top"], np.float32), np.array(tod["hor"], np.float32)
    col = top[None] * (1 - f) + hor[None] * f
    img[:] = np.clip(col, 0, 255).astype(np.uint8)[:, None, :]
    sun = np.array(tod["sun"], np.float32)
    sun /= np.linalg.norm(sun)
    sp = cam.pos + sun * 900
    sx, sy, sz = cam.to_cam(sp[None])
    if sz[0] > 1:
        px, py = int(Wd / 2 + fpx * sx[0] / sz[0]), int(Hd / 2 - fpx * sy[0] / sz[0])
        sm = np.zeros((Hd // 8, Wd // 8, 3), np.float32)
        cv2.circle(sm, (px // 8, py // 8), max(2, int(Hd * .16 / 8)), (200, 230, 255), -1, cv2.LINE_AA)
        sm = cv2.GaussianBlur(sm, (0, 0), max(2, Hd * .05 / 8))
        gl = cv2.resize(sm, (Wd, Hd), interpolation=cv2.INTER_LINEAR)
        img[:] = np.clip(img.astype(np.float32) + gl * .28, 0, 255).astype(np.uint8)
        cv2.circle(img, (px, py), int(Hd * .028), (235, 248, 255) if env.tod_name != "night" else (225, 240, 245), -1, cv2.LINE_AA)
    parts = [env.static, dyn]
    V = np.concatenate([p["V"] for p in parts if p["n"]])
    cnt = np.concatenate([p["cnt"] for p in parts if p["n"]])
    C = np.concatenate([p["C"] for p in parts if p["n"]])
    N = np.concatenate([p["N"] for p in parts if p["n"]])
    E = np.concatenate([p["E"] for p in parts if p["n"]])
    T = np.concatenate([p["T"] for p in parts if p["n"]])
    tex = sum([p["tex"] for p in parts if p["n"]], [])
    nF = len(V)
    rel = V - cam.pos
    xc, yc, zc = rel @ cam.right, rel @ cam.up, rel @ cam.fwd
    mask = (np.arange(16)[None, :] < cnt[:, None])
    wgt = mask[..., None].astype(np.float32)
    cen = (V * wgt).sum(1) / cnt[:, None]
    view = cam.pos - cen
    dist = np.linalg.norm(view, axis=1) + 1e-6
    facing = (N * view).sum(1) / dist
    keep = (zc.max(1) > NEAR) & (T | (facing > -0.02))
    light = np.array(tod.get("light", (-.4, .75, -.5)), np.float32)
    light /= np.linalg.norm(light)
    lam = np.einsum("ij,j->i", N, light)
    lam = np.where(T, np.abs(lam), np.maximum(lam, 0))
    amb = tod["amb"]
    sc = np.array(tod["sc"], np.float32)
    lit = amb + (1 - amb) * lam[:, None] * sc[None]
    shade = np.where(E[:, None], 1.0, lit)
    colr = C * shade
    ff = (1 - np.exp(-(dist / env.fog_dist) ** 1.5))[:, None] * np.where(E[:, None], .35, 1.0)
    colr = colr * (1 - ff) + np.array(tod["fog"], np.float32)[None] * ff
    colr = np.clip(colr, 0, 255)
    zmean = (zc * mask).sum(1) / cnt
    zfar = np.where(mask, zc, -1e9).max(1)
    extent = (np.where(mask[..., None], V, -1e9).max(1) - np.where(mask[..., None], V, 1e9).min(1)).max(1)
    zk = np.where(extent > 8.0, zfar, zmean)  # big planes (ground, walls, ceilings) act as backdrops
    zs = np.maximum(zc, NEAR)
    SX = (Wd / 2 + fpx * xc / zs)
    SY = (Hd / 2 - fpx * yc / zs)
    P2 = np.stack([SX, SY], -1)
    onscreen = (P2[..., 0].max(1) > -50) & (P2[..., 0].min(1) < Wd + 50) & (P2[..., 1].max(1) > -50) & (P2[..., 1].min(1) < Hd + 50)
    idx = np.nonzero(keep & onscreen)[0]
    idx = idx[np.argsort(-zk[idx])]
    sprites = sorted(sprites, key=lambda s: -s[0])
    si = 0
    near_cross = zc.min(1) < NEAR
    for i in idx:
        while si < len(sprites) and sprites[si][0] > zk[i]:
            sprites[si][1](img)
            si += 1
        k = cnt[i]
        if near_cross[i]:
            poly = _clip_near(np.stack([xc[i, :k], yc[i, :k], zc[i, :k]], 1))
            if len(poly) < 3:
                continue
            pts = np.stack([Wd / 2 + fpx * poly[:, 0] / poly[:, 2], Hd / 2 - fpx * poly[:, 1] / poly[:, 2]], 1)
        else:
            pts = P2[i, :k]
        p = np.round(pts).astype(np.int32)
        if tex[i] is not None:
            if not near_cross[i] and k == 4:
                _draw_tex(img, pts, tex[i], float(shade[i].mean()) if not E[i] else 1.0)
            continue
        c = (int(colr[i, 0]), int(colr[i, 1]), int(colr[i, 2]))
        cv2.fillPoly(img, [p], c, cv2.LINE_AA)
        cv2.polylines(img, [p], True, c, 1, cv2.LINE_AA)
    while si < len(sprites):
        sprites[si][1](img)
        si += 1
    if abs(cam.roll) > .15:
        M = cv2.getRotationMatrix2D((Wd / 2, Hd / 2), cam.roll, 1.0 + abs(cam.roll) * .018)
        img = cv2.warpAffine(img, M, (Wd, Hd), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    yy, xx = np.mgrid[0:Hd:4, 0:Wd:4].astype(np.float32)
    vig = 1 - .30 * np.clip(((xx / Wd - .5) * 1.7) ** 2 + ((yy / Hd - .52) * 1.45) ** 2 - .12, 0, 1)
    vig = cv2.resize(vig, (Wd, Hd), interpolation=cv2.INTER_LINEAR)
    out = np.clip(img.astype(np.float32) * vig[..., None], 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
    hsv[..., 1] = np.minimum(255, hsv[..., 1].astype(np.uint16) * 118 // 100).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def project(cam, p, Wd, Hd):
    x, y, z = cam.to_cam(np.array([p], np.float32))
    if z[0] < NEAR:
        return None
    f = cam.fpx(Hd)
    return Wd / 2 + f * x[0] / z[0], Hd / 2 - f * y[0] / z[0], float(z[0])


# ------------------------------------------------------------------ textures
_FONT = [None]


def _font(px):
    from PIL import ImageFont
    for f in ("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(f):
            return ImageFont.truetype(f, px)
    return ImageFont.load_default()


def sign_tex(text, bg, fg, w=512, h=128, border=None):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (w, h), tuple(bg[::-1]))
    d = ImageDraw.Draw(im)
    if border:
        d.rectangle((4, 4, w - 5, h - 5), outline=tuple(border[::-1]), width=6)
    px = int(h * .56)
    while px > 10 and d.textlength(text, font=_font(px)) > w * .90:
        px -= 3
    f = _font(px)
    d.text((w / 2, h / 2), text, font=f, fill=tuple(fg[::-1]), anchor="mm")
    return np.asarray(im)[..., ::-1].copy()


def grid_tex(w=512, h=256, cols=12, rows=6):
    img = np.full((h, w, 3), (88, 82, 76), np.uint8)
    for r in range(rows):
        for c in range(cols):
            x0, y0 = int(c * w / cols) + 3, int(r * h / rows) + 3
            x1, y1 = int((c + 1) * w / cols) - 3, int((r + 1) * h / rows) - 3
            cv2.rectangle(img, (x0, y0), (x1, y1), (150, 146, 140), -1)
            cv2.rectangle(img, (x0, y0), (x1, y1), (60, 56, 52), 2)
            cv2.circle(img, ((x0 + x1) // 2, (y0 + y1) // 2), 4, (30, 30, 34), -1)
    return img


def ticker_tex(t, w=512, h=160):
    img = np.full((h, w, 3), (30, 24, 22), np.uint8)
    words = ["MARKET", "STOCKS", "TRADE", "SHARES", "INDEX"]
    off = int(t * 90) % 320
    for i in range(-1, 4):
        x = i * 320 - off
        up = i % 2 == 0
        col = (90, 210, 80) if up else (70, 80, 235)
        cv2.putText(img, words[i % 5], (x + 10, 100), cv2.FONT_HERSHEY_DUPLEX, 1.4, (235, 238, 242), 2, cv2.LINE_AA)
        tri = np.array([(x + 250, 100 if up else 64), (x + 290, 100 if up else 64), (x + 270, 60 if up else 104)], np.int32)
        cv2.fillPoly(img, [tri], col, cv2.LINE_AA)
    return img


# ------------------------------------------------------------------ props
def car(m, x, z, col, d, taxi=False):
    """d = +1 heading to +z. Body, cabin with windows, wheels, lights."""
    m.box(x, .38, z, 1.9, .65, 4.4, col)
    m.box(x, 1.03, z - .25 * d, 1.7, .56, 2.2, _mix(col, (235, 235, 240), .25), top=_mix(col, (255, 255, 255), .15))
    for sx in (-1, 1):
        m.quad([(x + sx * .86, 1.12, z - .25 * d - 1.0), (x + sx * .86, 1.12, z - .25 * d + 1.0), (x + sx * .86, 1.52, z - .25 * d + .8), (x + sx * .86, 1.52, z - .25 * d - .8)],
               (70, 60, 50), (sx, 0, 0), False, True)
        for dz in (-1.4, 1.4):
            m.disc((x + sx * .97, .36, z + dz), .37, "x", (30, 30, 34), 8)
            m.disc((x + sx * .98, .36, z + dz), .18, "x", (170, 170, 176), 8)
    m.quad([(x - .6, 1.12, z - .25 * d + 1.1 * d), (x + .6, 1.12, z - .25 * d + 1.1 * d), (x + .55, 1.52, z - .25 * d + .8 * d), (x - .55, 1.52, z - .25 * d + .8 * d)], (80, 70, 60), (0, 0, d), False, True)
    for sx in (-.65, .65):
        m.quad([(x + sx - .17, .62, z + 2.21 * d), (x + sx + .17, .62, z + 2.21 * d), (x + sx + .17, .82, z + 2.21 * d), (x + sx - .17, .82, z + 2.21 * d)], (190, 245, 255), (0, 0, d), True, True)
        m.quad([(x + sx - .17, .62, z - 2.21 * d), (x + sx + .17, .62, z - 2.21 * d), (x + sx + .17, .8, z - 2.21 * d), (x + sx - .17, .8, z - 2.21 * d)], (40, 40, 220), (0, 0, -d), True, True)
    if taxi:
        m.box(x, 1.59, z - .25 * d, .7, .22, .3, (230, 245, 250), emis_sides=True)


def _mix(a, b, k):
    return tuple(a[i] * (1 - k) + b[i] * k for i in range(3))


def building(m, cx, cz, w, d, h, col, rng, face, lit, tod_lamps):
    m.box(cx, 0, cz, w, h, d, col, top=_mix(col, (200, 200, 205), .3))
    rows, cols_ = max(1, int(h / 3.2)), max(1, int((d if face in ("x+", "x-") else w) / 3.0))
    for r in range(rows):
        for c in range(cols_):
            on = rng.random() < lit
            wc = (120, 210, 250) if (on and tod_lamps) else ((200, 190, 170) if not tod_lamps else (70, 60, 56)) if on else (96, 84, 70)
            y0 = 1.4 + r * 3.2
            if y0 + 1.6 > h:
                continue
            if face == "x+":
                z0 = cz - d / 2 + (c + .5) * d / cols_
                m.quad([(cx + w / 2 + .02, y0, z0 - .6), (cx + w / 2 + .02, y0, z0 + .6), (cx + w / 2 + .02, y0 + 1.6, z0 + .6), (cx + w / 2 + .02, y0 + 1.6, z0 - .6)], wc, (1, 0, 0), on and tod_lamps)
            elif face == "x-":
                z0 = cz - d / 2 + (c + .5) * d / cols_
                m.quad([(cx - w / 2 - .02, y0, z0 + .6), (cx - w / 2 - .02, y0, z0 - .6), (cx - w / 2 - .02, y0 + 1.6, z0 - .6), (cx - w / 2 - .02, y0 + 1.6, z0 + .6)], wc, (-1, 0, 0), on and tod_lamps)
            else:
                x0 = cx - w / 2 + (c + .5) * w / cols_
                m.quad([(x0 + .6, y0, cz - d / 2 - .02), (x0 - .6, y0, cz - d / 2 - .02), (x0 - .6, y0 + 1.6, cz - d / 2 - .02), (x0 + .6, y0 + 1.6, cz - d / 2 - .02)], wc, (0, 0, -1), on and tod_lamps)


def lamp(m, x, z, h=5.2, side=1, lamps=False):
    m.box(x, 0, z, .16, h, .16, (70, 70, 76))
    m.box(x - side * .5, h - .1, z, 1.0, .12, .22, (70, 70, 76))
    m.box(x - side * 1.0, h - .32, z, .5, .22, .3, (200, 245, 255) if lamps else (170, 190, 200), emis_sides=lamps)


def tree(m, x, z, s=1.0):
    m.box(x, 0, z, .35 * s, 2.0 * s, .35 * s, (40, 70, 100))
    m.box(x, 1.7 * s, z, 2.2 * s, 1.7 * s, 2.2 * s, (70, 140, 80), top=(90, 170, 100))
    m.box(x, 3.0 * s, z, 1.4 * s, 1.2 * s, 1.4 * s, (84, 156, 92), top=(104, 184, 112))


def wheel_spokes(m, c, r, ang, col):
    for k in range(3):
        a = ang + k * math.pi / 3
        dy, dz = r * math.cos(a), r * math.sin(a)
        w = .05
        m.quad([(c[0], c[1] - dy - w, c[2] - dz), (c[0], c[1] + dy - w, c[2] + dz), (c[0], c[1] + dy + w, c[2] + dz), (c[0], c[1] - dy + w, c[2] - dz)], col, (1, 0, 0), False, True)


def train(m, x, zf, d, ncar, t, cols=((50, 60, 200), (60, 170, 80), (60, 180, 240), (200, 120, 60), (90, 90, 200))):
    """d = -1 means the train drives toward the camera (toward -z). zf = z of the locomotive front."""
    z = zf
    # locomotive: boiler, smokebox, cab, chimney, cowcatcher, wheels with turning spokes
    zb = z - d * 3.0
    m.prism_z(x, 1.95, min(z, z - d * 5.6), max(z, z - d * 5.6), 1.0, (40, 44, 52), 8)
    m.prism_z(x, 1.95, min(z, z - d * .5), max(z, z - d * .5), 1.06, (30, 30, 36), 8)
    m.box(x, 1.5, z - d * 6.3, 2.5, 1.9, 2.3, (50, 52, 190))
    m.box(x, 3.4, z - d * 6.3, 2.8, .18, 2.6, (40, 40, 48))
    m.box(x, 2.95, z - d * 1.0, .55, 1.0, .55, (30, 30, 36))
    m.box(x, 3.7, z - d * 1.0, .85, .3, .85, (30, 30, 36))
    m.box(x, 2.9, z - d * 3.4, .7, .5, .7, (60, 170, 220))
    m.quad([(x - 1.0, .35, z + d * .9), (x + 1.0, .35, z + d * .9), (x + .8, 1.2, z), (x - .8, 1.2, z)], (60, 60, 66), (0, 0, d), False, True)
    m.quad([(x - .55, 2.05, z + d * .02), (x + .55, 2.05, z + d * .02), (x + .55, 2.55, z + d * .02), (x - .55, 2.55, z + d * .02)], (190, 245, 255), (0, 0, d), True, True)
    for dz in (-1.6, -3.1, -4.6):
        for sx in (-1, 1):
            zz = z + d * dz
            m.disc((x + sx * 1.1, .72, zz), .72, "x", (28, 28, 34), 10)
            m.disc((x + sx * 1.12, .72, zz), .56, "x", (190, 190, 200), 10)
            wheel_spokes(m, (x + sx * 1.14, .72, zz), .56, -d * t * 7 + dz, (60, 60, 70))
    for sx in (-1, 1):
        m.box(x + sx * 1.16, .72 + .22 * math.sin(-d * t * 7), z - d * 3.1, .1, .12, 3.3, (210, 200, 120))
        m.quad([(x + sx * 1.26, 1.2, z - d * 1.0), (x + sx * 1.26, 1.2, z - d * 5.0), (x + sx * 1.26, .9, z - d * 5.0), (x + sx * 1.26, .9, z - d * 1.0)], (50, 50, 190), (sx, 0, 0), False, True)
    zc = z - d * 8.0
    for i in range(ncar):
        col = cols[i % len(cols)]
        zc0 = zc - d * 4.6
        m.box(x, .65, zc0, 2.9, 2.6, 9.2, col, top=_mix(col, (40, 40, 40), .5))
        for sx in (-1, 1):
            for wz in np.linspace(-3.6, 3.6, 7):
                m.quad([(x + sx * 1.46, 1.55, zc0 + wz - .45), (x + sx * 1.46, 1.55, zc0 + wz + .45), (x + sx * 1.46, 2.5, zc0 + wz + .45), (x + sx * 1.46, 2.5, zc0 + wz - .45)],
                       (235, 220, 150) if i % 2 else (210, 235, 250), (sx, 0, 0), True, True)
            for wz in (-3.0, 3.0):
                m.disc((x + sx * 1.0, .45, zc0 + wz), .45, "x", (28, 28, 34), 8)
        zc = zc0 - d * 4.6 - d * .45
    return zc


def rails(m, x, z0, z1, gauge=1.435):
    z = z0
    while z < z1:
        step = 10.0
        for sx in (-1, 1):
            m.box(x + sx * gauge / 2, .12, z + step / 2, .12, .18, step, (150, 150, 158), top=(190, 190, 200))
        z += step
    z = z0
    gap = .65
    while z < z1:
        g = gap * (1 + max(0, (z - z0 - 40) / 60))
        m.quad([(x - 1.35, .1, z), (x + 1.35, .1, z), (x + 1.35, .1, z + .3), (x - 1.35, .1, z + .3)], (46, 62, 90), (0, 1, 0))
        z += g




# ------------------------------------------------------------------ worlds
class Env3D:
    """One story world: static scenery, animated parts, where the actors stand, and a signature camera shot."""

    def __init__(self, kind, tod="day", seed=0, text="", sc=None, spec=None):
        self.spec = spec or {}
        self.kind, self.tod_name = kind, tod
        self.tod = dict(TOD[tod])
        self.cars, self.turbines, self.smoke, self.conv = [], [], [], (0, 0)
        self.rng = random.Random(seed * 131 + sum(map(ord, kind)))
        self.text = (text or "").upper()[:26]
        self.fog_dist = 160.0
        self.show_sun = True
        self.extras = []  # walking background people: (x, z, speed_x, speed_z, character)
        self.stage_c = (0.0, 0.0)
        m = Mesh()
        self.models_used = False
        getattr(self, "_" + kind)(m)
        self._tagsign(m)
        self._dress(m)
        self.static = pack([m])
        self.lamps = self.tod["lamps"]

    # --- helpers
    def lampcol(self, on=True):
        return (190, 240, 255) if (self.tod["lamps"] and on) else (150, 170, 180)

    def scatter(self, m, xr, zr, n, grass=True):
        """Small rocks, bushes and flower dots so the ground near the actors is not empty."""
        for _ in range(n):
            x, z = self.rng.uniform(*xr), self.rng.uniform(*zr)
            if abs(x - self.stage_c[0]) < 4.2 and -7.5 < z - self.stage_c[1] < 2.5:
                continue  # keep the actors' area and the camera path clear
            r = self.rng.random()
            if r < .45:
                s = self.rng.uniform(.25, .9)
                m.box(x, 0, z, s, s * .6, s * .8, self.rng.choice([(140, 140, 146), (120, 126, 134), (160, 160, 164)]))
            elif r < .8 and grass:
                s = self.rng.uniform(.5, 1.3)
                m.box(x, 0, z, s, s * .8, s, (70, 130, 76), top=(90, 160, 96))
            else:
                m.box(x, 0, z, .12, .35, .12, (60, 150, 70))
                m.box(x, .3, z, .22, .12, .22, self.rng.choice([(70, 90, 240), (80, 200, 250), (230, 230, 240), (200, 120, 230)]))

    # --- worlds
    def _tracks(self, m):
        self.stage_c = (-1.6, 0.0)
        self.fog_dist = 220
        m.ground(-120, 120, -30, 400, (86, 150, 100), tile=30, alt=(78, 140, 92))
        m.quad([(.4, .05, -30), (6.0, .05, -30), (6.0, .05, 400), (.4, .05, 400)], (130, 138, 142), (0, 1, 0))
        m.quad([(6.0, .05, -30), (11, -.4, -30), (11, -.4, 400), (6.0, .05, 400)], (96, 124, 150), (0, 1, 0))
        rails(m, 3.2, -30, 400)
        for z in range(-20, 400, 28):
            m.box(-7.5, 0, z, .3, 9.0, .3, (60, 80, 110))
            m.box(-7.5, 8.2, z, 2.6, .18, .18, (60, 80, 110))
            for k in (-1, 0, 1):
                m.box(-7.5 + k * 1.1, 8.5, z, .1, .3, .1, (210, 220, 220))
        for i in range(10):
            x, z = self.rng.choice([-1, 1]) * self.rng.uniform(14, 55), self.rng.uniform(5, 200)
            tree(m, x, z, self.rng.uniform(1.4, 2.4))
        for i in range(7):
            z = 140 + i * 55
            col = self.rng.choice([(160, 126, 150), (120, 120, 170), (150, 160, 190)])
            m.quad([(-260 + i * 70, 0, 380), (-200 + i * 70, 70, 380), (-130 + i * 70, 0, 380)], col, (0, 0, -1), False, True)
        m.box(6.8, 0, 14, .25, 5.2, .25, (60, 60, 66))
        m.box(6.8, 4.6, 14, .7, 1.2, .5, (40, 40, 44))
        m.box(6.8, 5.0, 13.7, .3, .3, .1, (60, 60, 230), emis_sides=True)
        self.scatter(m, (-9, 0), (-8, 40), 60)
        self.scatter(m, (.5, 6), (-8, 40), 25, False)

    def _road(self, m):
        self.stage_c = (-5.0, 0.0)
        self.fog_dist = 190
        m.ground(-120, 120, -30, 360, (150, 154, 156), tile=30)
        m.quad([(-3.2, .03, -30), (5.6, .03, -30), (5.6, .03, 360), (-3.2, .03, 360)], (88, 88, 94), (0, 1, 0))
        for sx0, sx1 in ((-8.0, -3.2), (5.6, 10.4)):
            m.quad([(sx0, .16, -30), (sx1, .16, -30), (sx1, .16, 360), (sx0, .16, 360)], (176, 182, 186), (0, 1, 0))
            m.quad([(sx1 if sx0 < 0 else sx0, .0, -30), (sx1 if sx0 < 0 else sx0, .16, -30), (sx1 if sx0 < 0 else sx0, .16, 360), (sx1 if sx0 < 0 else sx0, .0, 360)], (140, 144, 148), (1, 0, 0), False, True)
        for z in np.arange(-26, 300, 6.0):
            m.quad([(1.1, .05, z), (1.35, .05, z), (1.35, .05, z + 3), (1.1, .05, z + 3)], (235, 235, 240), (0, 1, 0))
        for z in np.arange(8, 11.2, .8):
            m.quad([(-3.2, .06, z), (5.6, .06, z), (5.6, .06, z + .4), (-3.2, .06, z + .4)], (240, 240, 244), (0, 1, 0))
        z = -18.0
        while z < 220:
            w, d, h = self.rng.uniform(7, 12), self.rng.uniform(10, 18), self.rng.uniform(10, 36)
            col = self.rng.choice([(120, 150, 190), (150, 170, 200), (110, 120, 170), (170, 150, 120), (100, 130, 150)])
            building(m, -13.5 - w / 2, z + d / 2, w, d, h, col, self.rng, "x+", .55, self.tod["lamps"])
            building(m, 15.5 + w / 2, z + d / 2, w, d, h * self.rng.uniform(.8, 1.3), self.rng.choice([(130, 160, 190), (110, 140, 170), (160, 140, 120)]), self.rng, "x-", .55, self.tod["lamps"])
            z += d + 1.5
        for z in range(-12, 200, 18):
            lamp(m, -7.6, z, 5.4, 1, self.tod["lamps"])
            lamp(m, 10.0, z + 9, 5.4, -1, self.tod["lamps"])
            if not (-10 < z + 9 < 5):
                tree(m, -7.2, z + 9, 1.0)
        self.scatter(m, (-7.8, -3.4), (-6, 30), 14, False)
        self.cars = [(self.rng.choice([-1.6, .1]), self.rng.uniform(0, 150), self.rng.uniform(8, 16), -1, self.rng.choice([(60, 60, 200), (200, 120, 60), (230, 230, 235), (70, 150, 70), (60, 190, 240)]), i == 0) for i in range(6)] + \
               [(3.6, self.rng.uniform(0, 150), self.rng.uniform(8, 14), 1, self.rng.choice([(60, 60, 200), (60, 180, 240), (200, 200, 210)]), i == 2) for i in range(4)]
        self.extras = [(-6.8 + self.rng.uniform(0, 1), 8 + i * 4.5, 0, self.rng.choice([-1.3, 1.3]), None) for i in range(5)]

    def _mall(self, m):
        self.stage_c = (0.0, 0.0)
        self.show_sun = False
        self.fog_dist = 90
        self.tod = dict(self.tod, top=(210, 218, 226), hor=(222, 230, 238), fog=(214, 222, 232), amb=.72)
        for i in range(-3, 3):
            for j in range(0, 20):
                c = (232, 226, 216) if (i + j) % 2 else (196, 188, 176)
                m.quad([(i * 3.0, 0, -14 + j * 3.6), (i * 3.0 + 3.0, 0, -14 + j * 3.6), (i * 3.0 + 3.0, 0, -14 + j * 3.6 + 3.6), (i * 3.0, 0, -14 + j * 3.6 + 3.6)], c, (0, 1, 0))
        m.quad([(-9, 10, -14), (9, 10, -14), (9, 10, 60), (-9, 10, 60)], (232, 236, 240), (0, -1, 0), False, True)
        for z in range(-12, 60, 8):
            m.quad([(-3.5, 9.95, z), (3.5, 9.95, z), (3.5, 9.95, z + 5), (-3.5, 9.95, z + 5)], (255, 255, 255), (0, -1, 0), True, True)
            m.box(0, 9.2, z + 6.5, 18, .5, .6, (150, 150, 160))
        for z in range(-8, 60, 12):
            for sx in (-1, 1):
                m.box(sx * 5.2, 0, z, 1.0, 10, 1.0, (200, 196, 190))
        names = ["SALE", "SHOES", "TECH", "CAFE", "BOOKS", "FOOD", "STYLE", "TOYS", "GIFTS", "PHONES"]
        cols = [(60, 60, 200), (60, 160, 230), (190, 130, 50), (80, 150, 80), (170, 90, 150)]
        k = 0
        for z in range(-6, 60, 8):
            for sx in (-1, 1):
                col = cols[k % len(cols)]
                x = sx * 9.0
                m.box(x + sx * .6, 0, z + 3.5, 1.2, 8.5, 7.6, (150, 140, 130))
                m.quad([(x - sx * .02, 0, z + 1.0 + (3.0 if sx < 0 else 0)), (x - sx * .02, 0, z + 6.0), (x - sx * .02, 3.2, z + 6.0), (x - sx * .02, 3.2, z + 1.0)], (130, 215, 250), (-sx, 0, 0), True, True) if False else None
                zz0, zz1 = z + 1.0, z + 6.0
                m.quad([(x - sx * .05, .2, zz0 if sx > 0 else zz1), (x - sx * .05, .2, zz1 if sx > 0 else zz0), (x - sx * .05, 3.4, zz1 if sx > 0 else zz0), (x - sx * .05, 3.4, zz0 if sx > 0 else zz1)], (140, 225, 250), (-sx, 0, 0), True, True)
                tex = sign_tex(names[k % len(names)], col, (255, 255, 255), 384, 96)
                a0, a1 = (z + .8, z + 6.2) if sx < 0 else (z + 6.2, z + .8)
                m.quad([(x - sx * .1, 3.5, a0), (x - sx * .1, 3.5, a1), (x - sx * .1, 4.9, a1), (x - sx * .1, 4.9, a0)], (255, 255, 255), (-sx, 0, 0), True, True, tex)
                m.box(x - sx * .5, 0, z + 3.5, .6, .5, 3, (90, 150, 80))
                k += 1
        banner = sign_tex(self.text or "BIG NEWS", (70, 40, 160), (255, 255, 255), 640, 160, border=(255, 220, 120))
        m.quad([(-5.5, 6.2, 22.0), (5.5, 6.2, 22.0), (5.5, 8.6, 22.0), (-5.5, 8.6, 22.0)], (255, 255, 255), (0, 0, -1), True, True, banner)
        for sx in (-5.5, 5.5):
            m.box(sx, 6.0, 22, .1, 4.2, .1, (60, 60, 66))
        self.extras = [(self.rng.uniform(-6, 6), 10 + i * 3.7, self.rng.uniform(-.3, .3), self.rng.choice([-.9, -.5, .6, 1.0]), None) for i in range(10)]

    def _vault(self, m):
        self.stage_c = (0.0, 5.0)
        self.show_sun = False
        self.fog_dist = 160
        self.tod = dict(self.tod, top=(70, 66, 62), hor=(96, 92, 88), fog=(92, 88, 86), amb=.78)
        for i in range(-6, 6):
            for j in range(0, 14):
                c = (58, 56, 64) if (i + j) % 2 else (72, 70, 80)
                m.quad([(i * 2.0, 0, -12 + j * 2.4), (i * 2.0 + 2.0, 0, -12 + j * 2.4), (i * 2.0 + 2.0, 0, -12 + j * 2.4 + 2.4), (i * 2.0, 0, -12 + j * 2.4 + 2.4)], c, (0, 1, 0))
        m.quad([(-12, 11, -12), (12, 11, -12), (12, 11, 14.5), (-12, 11, 14.5)], (60, 58, 62), (0, -1, 0), False, True)
        m.quad([(-12, 0, 14.5), (12, 0, 14.5), (12, 11, 14.5), (-12, 11, 14.5)], (96, 94, 100), (0, 0, -1), False, True)
        for sx in (-1, 1):
            m.quad([(sx * 12, 0, -12), (sx * 12, 0, 14.5), (sx * 12, 11, 14.5), (sx * 12, 11, -12)], (90, 88, 94), (-sx, 0, 0), False, True)
            m.quad([(sx * 11.9, 1.0, -9), (sx * 11.9, 1.0, 12), (sx * 11.9, 8.0, 12), (sx * 11.9, 8.0, -9)], (255, 255, 255), (-sx, 0, 0), False, True, grid_tex(768, 400, 18, 9))
        for z in range(-8, 14, 6):
            m.quad([(-6, 10.9, z), (6, 10.9, z), (6, 10.9, z + .8), (-6, 10.9, z + .8)], (240, 250, 255), (0, -1, 0), True, True)
        for bx, bz, n in ((-7.5, 5, 4), (7.2, 6, 3), (-6.5, 9, 3)):
            for k in range(n):
                for r in range(n - k):
                    m.box(bx + (r - (n - k) / 2) * 1.05, k * .32, bz, 1.0, .3, .5, (60, 190, 245), emis_sides=True, top=(110, 225, 255))
        for k in range(14):
            a = 2 * math.pi * k / 14
            m.box(-0, 5.3, 14.45, .01, .01, .01, (0, 0, 0)) if False else None

    def _bridge(self, m):
        self.stage_c = (-2.7, 0.0)
        self.fog_dist = 260
        bands = [(70, 90, 190), (60, 120, 220), (90, 120, 205), (110, 150, 235), (80, 100, 175), (70, 135, 215)]
        for sx in (-1, 1):
            for i, y in enumerate(range(-84, 20, 7)):
                x0 = sx * (22 + (i % 3) * 2.5 + (6 if y < -30 else 0))
                m.box(x0 + sx * 30, y, 90, 60, 7.0, 330, bands[i % len(bands)])
                m.box(x0 + sx * 30, y, 90, 60.4, .5, 330, _mix(bands[i % len(bands)], (230, 200, 230), .25)) if False else None
            m.quad([(sx * 22, 20, -40), (sx * 120, 20, -40), (sx * 120, 20, 260), (sx * 22, 20, 260)], (90, 160, 205), (0, 1, 0))
        m.box(0, -84, 270, 140, 110, 6, (80, 110, 190))
        m.quad([(-40, -82, -40), (40, -82, -40), (40, -82, 260), (-40, -82, 260)], (180, 130, 70), (0, 1, 0))
        z = -30.0
        while z < 200:
            m.box(0, -.7, z + 5, 11.0, .7, 10.0, (110, 110, 120), top=(150, 150, 158))
            z += 10
        rails(m, 3.4, -30, 200)
        self.scatter(m, (-4.5, -1), (-6, 20), 4, False)
        for sx in (-1, 1):
            z = -30.0
            while z < 200:
                m.box(sx * 5.3, 0, z + 4, .14, 1.1, .14, (160, 160, 170))
                m.box(sx * 5.3, 1.0, z + 5, .14, .1, 10, (170, 170, 180))
                z += 8
        def arch(zz):
            return -46 + 40 * (1 - ((zz - 85) / 80) ** 2)
        z = 5.0
        while z < 165:
            za, zb = z, z + 10
            for x in (-5.4, 5.4):
                m.quad([(x, arch(za) - .9, za), (x, arch(zb) - .9, zb), (x, arch(zb) + .9, zb), (x, arch(za) + .9, za)], (80, 70, 160), (1, 0, 0), False, True)
                m.quad([(x, arch(za) + .9, za), (x, -.7, za), (x, -.7, za + .5), (x, arch(za) + .9, za + .5)], (100, 92, 180), (1, 0, 0), False, True)
            z += 10

    def _city(self, m):
        self.stage_c = (-1.2, 0.0)
        self.fog_dist = 420
        m.ground(-160, 160, -30, 360, (150, 150, 156), tile=40, alt=(140, 140, 148))
        m.quad([(-20, .03, -30), (20, .03, -30), (20, .03, 80), (-20, .03, 80)], (180, 176, 170), (0, 1, 0))
        m.quad([(-4, .04, 20), (4, .04, 20), (4, .04, 360), (-4, .04, 360)], (80, 80, 86), (0, 1, 0))
        for z in np.arange(24, 300, 8.0):
            m.quad([(-.12, .05, z), (.12, .05, z), (.12, .05, z + 4), (-.12, .05, z + 4)], (230, 230, 236), (0, 1, 0))
        ring = []
        for i in range(26):
            a = math.pi * (.05 + .9 * i / 25)
            r = self.rng.uniform(30, 90)
            x, z = r * math.cos(a) * 1.5, 24 + r * math.sin(a) * 1.5
            ring.append((x, z))
        for x, z in ring:
            h = self.rng.uniform(30, 120)
            col = self.rng.choice([(190, 150, 110), (150, 170, 210), (130, 150, 200), (200, 190, 150), (120, 130, 190), (170, 120, 150)])
            building(m, x, z, self.rng.uniform(10, 20), self.rng.uniform(10, 20), h, col, self.rng, "z-", .6, self.tod["lamps"])
        building(m, 0, 62, 28, 16, 54, (170, 130, 110), self.rng, "z-", .7, self.tod["lamps"])
        self.led = (-13, 12, 53.8)
        for z in range(-4, 44, 12):
            for sx in (-1, 1):
                h = self.rng.uniform(9, 15)
                col = self.rng.choice([(130, 170, 230), (150, 190, 220), (120, 150, 200), (170, 160, 220)])
                m.box(sx * 19, 0, z, 9, h, 10, col, top=_mix(col, (230, 230, 230), .3))
                for r in range(int(h / 3.2)):
                    wz = [(sx * 19 - sx * 4.52, 1.2 + r * 3.2, z - 3.5), (sx * 19 - sx * 4.52, 1.2 + r * 3.2, z - 1.2), (sx * 19 - sx * 4.52, 1.2 + r * 3.2, z + 1.2), (sx * 19 - sx * 4.52, 1.2 + r * 3.2, z + 3.5)]
                    for (wx, wy, wzz) in wz:
                        m.quad([(wx, wy, wzz - .5), (wx, wy, wzz + .5), (wx, wy + 1.5, wzz + .5), (wx, wy + 1.5, wzz - .5)], (120, 210, 250) if self.tod["lamps"] else (170, 150, 120), (-sx, 0, 0), self.tod["lamps"], True)
                tree(m, sx * 12.5, z + 6, 1.1)
        self.scatter(m, (-12, 12), (-6, 30), 25)
        self.bull = (3.4, 4.0)
        bx, bz = self.bull
        bronze = (60, 110, 170)
        m.box(bx, 0, bz, 3.4, .5, 1.8, (120, 120, 128))
        m.box(bx, .5, bz, 2.4, 1.1, 1.0, bronze, top=(90, 150, 210))
        m.box(bx - 1.4, .9, bz, .9, .9, .8, bronze)
        for sz in (-.55, .55):
            m.box(bx - 1.9, 1.7, bz + sz, .1, .35, .1, (210, 228, 238))
        for lx in (-.9, .9):
            for lz in (-.35, .35):
                m.box(bx + lx, .5, bz + lz, .28, .4, .28, bronze)
        for z in range(-10, 60, 14):
            lamp(m, -14, z, 6.0, 1, self.tod["lamps"])
            lamp(m, 14, z, 6.0, -1, self.tod["lamps"])
        self.models_used = _assets_city(self, m)
        self.cars = [(self.rng.choice([-2.0, 2.0]), self.rng.uniform(0, 250), self.rng.uniform(8, 15), self.rng.choice([-1, 1]), self.rng.choice([(60, 60, 200), (230, 230, 235), (60, 190, 240), (80, 80, 90)]), i == 1) for i in range(5)]
        self.extras = [(self.rng.uniform(-9, 9), 3 + i * 3, self.rng.uniform(-.2, .2), self.rng.choice([-1.2, 1.2, .8]), None) for i in range(8)]

    def _port(self, m):
        self.stage_c = (-3.0, 0.0)
        self.fog_dist = 230
        m.ground(-14, 6, -30, 200, (150, 150, 156), tile=20, alt=(140, 140, 148))
        for z in np.arange(-26, 190, 3.0):
            m.quad([(-14, .02, z), (6, .02, z), (6, .02, z + .08), (-14, .02, z + .08)], (118, 118, 126), (0, 1, 0))
        m.quad([(6, -.6, -30), (6, .0, -30), (6, .0, 200), (6, -.6, 200)], (110, 110, 118), (1, 0, 0), False, True)
        m.quad([(6, -.55, -30), (300, -.55, -30), (300, -.55, 400), (6, -.55, 400)], (160, 110, 40), (0, 1, 0))
        for k in range(4):
            for z0 in range(-4, 150, 14):
                col = self.rng.choice([(60, 60, 200), (60, 150, 230), (180, 120, 50), (80, 150, 80), (160, 70, 140), (90, 90, 100)])
                h = self.rng.choice([1, 2, 3])
                for lvl in range(h):
                    m.box(-11.0 + k * 0, lvl * 2.6, z0 + k * 0, 6.2 if k == 0 else 5, 2.55, 2.5, col)
                if z0 > 100:
                    break
            break
        for z0 in range(2, 150, 14):
            for lvl in range(self.rng.choice([1, 2, 3])):
                m.box(-11.2, lvl * 2.6, z0, 6.2, 2.55, 2.5, self.rng.choice([(60, 60, 200), (60, 150, 230), (180, 120, 50), (80, 150, 80), (160, 70, 140), (90, 90, 100)]))
        for z in (30, 60):
            for sx in (-1, 1):
                for sz in (-1, 1):
                    m.box(-2.0 + sx * 3.2, 0, z + sz * 3.2, .5, 16, .5, (50, 50, 190))
            m.box(-2.0, 16, z, 8.4, .6, 8.4, (50, 50, 190))
            m.box(8.0, 16, z, 22, .6, 1.2, (40, 40, 160))
        self.ship_z = 80.0
        self.scatter(m, (-8, 4), (-8, 20), 10, False)
        for z in range(-20, 180, 22):
            m.box(5.2, 0, z, .5, .7, .5, (40, 40, 44))
        for i in range(6):
            m.quad([(-.6 - i * .02, .02, -2 + i * 4), (.6, .02, -2 + i * 4), (.6, .02, -2 + i * 4 + .4), (-.6, .02, -2 + i * 4 + .4)], (90, 200, 240), (0, 1, 0)) if False else None

    # --- animated parts: returns Mesh and a list of world-space blobs (steam, spray)
    def dynamic(self, t, sc=None):
        m = Mesh()
        blobs = []
        k = self.kind
        if k in ("tracks", "bridge"):
            period = 11.0
            zf = 150 - ((t * 24 + 20) % 230) if k == "tracks" else 190 - ((t * 24 + 20) % 260)
            train(m, 3.2 if k == "tracks" else 3.4, zf, -1, 5, t)
            for i in range(7):
                age = (t * 1.4 + i / 7) % 1
                blobs.append(((3.2 if k == "tracks" else 3.4, 4.0 + 5.5 * age, zf - 1.0 + (-1) * -6 * age), .9 + 2.6 * age, .55 * (1 - age)))
        if k in ("road", "city"):
            for x, z0, v, d, col, taxi in self.cars:
                z = (((z0 + d * v * t + 40) % 260) - 40 if d > 0 else 220 - ((220 - z0 + v * t) % 260)) if k == "road" else 24 + ((z0 + d * v * t) % 230)
                car(m, x if k == "road" else x, z, col, d, taxi)
        if k == "vault":
            ang = 0.0 if not sc else min(1.0, max(0.0, ((sc.get("_vt", 0) + t) - 1.0) / 3.5))
            ang = ang * ang * (3 - 2 * ang) * 1.25
            self._vault_door(m, ang, t)
            for z, y in ((3.0, .9), (3.0, 1.6), (6.5, 1.2), (9.5, 2.2), (9.5, 1.0)):
                a = .5 + .5 * math.sin(t * 9 + z + y * 5)
                m.quad([(-11.5, y, z), (11.5, y, z), (11.5, y + .035, z), (-11.5, y + .035, z)], (50, 50, int(190 + 60 * a)), (0, 1, 0), True, True) if False else None
        if k == "port":
            for i in range(60):
                x = 12 + (i * 47) % 200
                z = ((i * 73) % 400) - 30
                x2 = x + 3 + 5 * math.sin(t * 1.2 + i)
                m.quad([(x2, -.5, z), (x2 + 2.5, -.5, z), (x2 + 2.5, -.5, z + .3), (x2, -.5, z + .3)], (230, 200, 140), (0, 1, 0))
            sz = (self.ship_z - t * 2.0) % 300 - 40 + 40
            sx = 22.0
            m.box(sx, -.4, sz, 9, 5.0, 64, (50, 50, 80), top=(60, 60, 200))
            m.box(sx, 4.6, sz, 9.2, .3, 64.5, (70, 70, 190))
            for i in range(6):
                m.box(sx + self.rng.choice([-2, 0, 2]) * 1.0, 4.9, sz - 22 + i * 8, 2.8, 2.4, 6.5, self.rng.choice([(60, 60, 200), (60, 160, 235), (180, 120, 50), (80, 150, 80)]))
            m.box(sx, 4.9, sz + 24, 7, 6.5, 7, (230, 232, 236), top=(200, 200, 208))
            m.box(sx, 11.2, sz + 24, 5, 2, 5, (220, 222, 226))
            m.box(sx, 12.4, sz + 24, 1.4, 3.2, 1.4, (60, 60, 190))
            tx = 8.0 + 6.0 * math.sin(t * .3)
            m.box(tx, 14.6, 30, 1.6, 1.6, 1.8, (50, 50, 190))
            m.box(tx, 8.0, 30, .08, 6.6, .08, (30, 30, 34))
            m.box(tx, 7.4, 30, 2.4, 1.3, 2.4, (60, 160, 230))
        if k == "city":
            self._led_quad(m, t)
        return m, blobs

    def _vault_door(self, m, ang, t):
        hinge = np.array([-4.8, 0, 13.9])
        ca, sa = math.cos(ang), math.sin(ang)

        def rot(p):
            d = np.array(p, np.float32) - hinge
            return tuple(hinge + np.array([d[0] * ca + d[2] * sa, d[1], -d[0] * sa + d[2] * ca], np.float32))

        def tf(pts):
            return [rot(p) for p in pts]

        zf = 13.9
        door = Mesh()
        cx, cy = 0.0, 5.0
        for r, col in ((5.3, (104, 100, 98)), (4.95, (150, 146, 142)), (4.2, (116, 112, 110)), (3.3, (170, 165, 160)), (2.0, (112, 108, 106))):
            door.disc((cx, cy, zf), r, "z", col, 16)
            zf -= .03
        for k in range(14):
            a = 2 * math.pi * k / 14
            door.disc((cx + 4.55 * math.cos(a), cy + 4.55 * math.sin(a), zf), .22, "z", (60, 190, 245), 8)
            zf -= 0.0
        wa = -t * .9 - ang * 2.0
        for k in range(6):
            a = wa + k * math.pi / 3
            dx, dy = 1.9 * math.cos(a), 1.9 * math.sin(a)
            w = .17
            nx, ny = -math.sin(a) * w, math.cos(a) * w
            door.quad([(cx - dx - nx, cy - dy - ny, zf - .05), (cx + dx - nx, cy + dy - ny, zf - .05), (cx + dx + nx, cy + dy + ny, zf - .05), (cx - dx + nx, cy - dy + ny, zf - .05)], (60, 190, 245), (0, 0, -1), False, True)
        door.disc((cx, cy, zf - .06), .55, "z", (60, 190, 245), 10)
        for f in door.F:
            m.F.append((np.array(tf(f[0]), np.float32), f[1], np.array([f[2][0] * ca + f[2][2] * sa, f[2][1], -f[2][0] * sa + f[2][2] * ca], np.float32), f[3], f[4], f[5]))
        m.quad([(-5.4, 0, 14.4), (5.4, 0, 14.4), (5.4, 10.4, 14.4), (-5.4, 10.4, 14.4)], (30, 120, 220) if ang > .15 else (36, 34, 38), (0, 0, -1), ang > .15, True)

    def _led_quad(self, m, t):
        tex = ticker_tex(t)
        x, y, z = self.led
        m.quad([(x, y, z), (x + 24, y, z), (x + 24, y + 7.5, z), (x, y + 7.5, z)], (255, 255, 255), (0, 0, -1), True, True, tex)

    def sprites_extras(self, cam, t, make_sprite):
        out = []
        for i, (x, z, vx, vz, ch) in enumerate(self.extras):
            if ch is None:
                ch = None
            xx = x + vx * t
            zz = z + vz * t
            span = 36.0
            zz = (zz - 6) % span + 6
            out.append((xx, zz, i))
        return out

    def env_shot(self, p, c):
        cx = c[0]
        k = self.kind
        if k == "tracks":
            return Cam((3.2, .5, -9 + 1.5 * p), (3.2, 1.8, 40), 76, -2 + 4 * p)
        if k == "road":
            return Cam((-1.6, .45, -10 + 3 * p), (-1.2, 1.0, 30), 72, 0)
        if k == "mall":
            return Cam((0, 1.65, -12 + 7 * p), (0, 3.2, 30), 70, 0)
        if k == "vault":
            return Cam((0, 1.7, -7.5 + 3 * p), (0, 3.8, 14), 64, 0)
        if k == "bridge":
            return Cam((16 - 5 * p, 7 + 3 * p, -26 + 9 * p), (0, -4, 40), 66, 3 - 5 * p)
        if k == "city":
            return Cam((-1, .7, -9 + 2 * p), (0, 17, 30), 72, 0)
        return Cam((-8 + 3 * p, 2.6, -14), (10, 6, 30), 66, 0)


KINDS = ["tracks", "road", "mall", "vault", "bridge", "city", "port"]


# ------------------------------------------------------------------ more worlds (finance-awareness topics) + a prop kit
def room(m, x0, x1, z0, z1, h, floor_a, floor_b, wall, ceil, tile=2.0, wood=False):
    nx, nz = int((x1 - x0) / tile), int((z1 - z0) / tile)
    for i in range(nx):
        for j in range(nz):
            c = floor_a if (i + j) % 2 == 0 or wood else floor_b
            if wood:
                c = _mix(floor_a, floor_b, ((i * 7 + j * 3) % 5) / 8)
            a, b = x0 + i * tile, z0 + j * tile
            m.quad([(a, 0, b), (a + tile, 0, b), (a + tile, 0, b + tile), (a, 0, b + tile)], c, (0, 1, 0))
    m.quad([(x0, h, z0), (x1, h, z0), (x1, h, z1), (x0, h, z1)], ceil, (0, -1, 0), False, True)
    m.quad([(x0, 0, z1), (x1, 0, z1), (x1, h, z1), (x0, h, z1)], wall, (0, 0, -1), False, True)
    m.quad([(x0, 0, z0), (x0, 0, z1), (x0, h, z1), (x0, h, z0)], wall, (1, 0, 0), False, True)
    m.quad([(x1, 0, z1), (x1, 0, z0), (x1, h, z0), (x1, h, z1)], wall, (-1, 0, 0), False, True)
    m.box((x0 + x1) / 2, 0, z1 - .05, x1 - x0, .25, .1, _mix(wall, (40, 40, 44), .35))


def skyline_tex(night=False, w=512, h=256):
    img = np.zeros((h, w, 3), np.uint8)
    for y in range(h):
        f = y / h
        img[y] = (np.array((235, 205, 150) if not night else (60, 36, 28)) * (1 - f) + np.array((250, 236, 214) if not night else (110, 70, 56)) * f).astype(np.uint8)
    rng = random.Random(4)
    x = 0
    while x < w:
        bw, bh = rng.randint(22, 48), rng.randint(60, 190)
        col = rng.choice([(150, 128, 110), (170, 150, 128), (120, 110, 100)]) if not night else rng.choice([(70, 56, 48), (84, 66, 56)])
        cv2.rectangle(img, (x, h - bh), (x + bw, h), col, -1)
        for wy in range(h - bh + 6, h - 6, 12):
            for wx in range(x + 4, x + bw - 6, 9):
                if rng.random() < .55:
                    cv2.rectangle(img, (wx, wy), (wx + 4, wy + 6), (120, 210, 250) if night else (205, 195, 175), -1)
        x += bw + rng.randint(0, 6)
    return img


def poster_tex(lines, bg=(40, 44, 60), fg=(240, 240, 245), w=384, h=256):
    img = np.full((h, w, 3), bg, np.uint8)
    cv2.rectangle(img, (6, 6), (w - 7, h - 7), (200, 200, 210), 3)
    for i, ln in enumerate(lines[:4]):
        cv2.putText(img, ln, (20, 52 + i * 56), cv2.FONT_HERSHEY_DUPLEX, 1.0, fg, 2, cv2.LINE_AA)
    return img


def chair(m, x, z, col=(60, 60, 70)):
    m.box(x, .45, z, .5, .08, .5, col)
    m.box(x, .5, z + .22, .5, .6, .08, col)
    m.box(x, 0, z, .08, .45, .08, (40, 40, 44))


def desk(m, x, z, rng):
    m.box(x, .72, z, 1.8, .07, .9, (150, 190, 220), top=(180, 215, 238))
    for sx in (-.8, .8):
        m.box(x + sx, 0, z, .07, .72, .8, (90, 110, 130))
    m.box(x, .8, z + .2, .62, .42, .05, (30, 30, 34))
    m.quad([(x - .28, .84, z + .17), (x + .28, .84, z + .17), (x + .28, 1.18, z + .17), (x - .28, 1.18, z + .17)], (140, 215, 120) if rng.random() < .5 else (240, 200, 120), (0, 0, -1), True, True)
    chair(m, x, z - .85)


def shelf(m, x, z, length, rng, face=1):
    m.box(x, 0, z, .9, 2.4, length, (170, 150, 120))
    for lvl in range(4):
        zz = z - length / 2 + .3
        while zz < z + length / 2 - .2:
            col = rng.choice([(60, 60, 210), (60, 170, 240), (90, 190, 90), (210, 130, 60), (180, 90, 170), (230, 230, 235)])
            m.box(x - face * .34, .2 + lvl * .55, zz, .3, rng.uniform(.25, .45), rng.uniform(.18, .3), col)
            zz += .38
    m.quad([(x - face * .46, 2.4, z - length / 2), (x - face * .46, 2.4, z + length / 2), (x - face * .46, 2.0, z + length / 2), (x - face * .46, 2.0, z - length / 2)], (60, 200, 255), (-face, 0, 0), True, True)


def pump(m, x, z, rng):
    m.box(x, 0, z, .8, 1.7, .5, (50, 50, 200), top=(70, 70, 230))
    m.quad([(x - .3, 1.15, z - .26), (x + .3, 1.15, z - .26), (x + .3, 1.55, z - .26), (x - .3, 1.55, z - .26)], (120, 230, 150), (0, 0, -1), True, True)
    m.box(x + .5, 0, z, .1, 1.2, .1, (30, 30, 34))


def coin_stack(m, x, z, n, r=.5):
    for k in range(n):
        m.prism_y(x, z, k * .12, k * .12 + .1, r, (60, 190, 245), 10) if hasattr(m, "prism_y") else m.box(x, k * .12, z, r * 1.6, .1, r * 1.6, (60, 190, 245))


def turbine(m, x, z, t, h=22.0, ph=0.0):
    m.box(x, 0, z, 1.0, h, 1.0, (235, 235, 240))
    m.box(x, h, z, 1.4, 1.2, 2.2, (225, 225, 230))
    a0 = t * 1.1 + ph
    for k in range(3):
        a = a0 + k * 2 * math.pi / 3
        L = 11.0
        dx, dy = -L * math.sin(a), L * math.cos(a)
        w = .55
        m.quad([(x - w, h + .6, z - 1.15), (x + w, h + .6, z - 1.15), (x + dx * .98 + w * .2, h + .6 + dy, z - 1.15), (x + dx, h + .6 + dy, z - 1.15)], (245, 245, 248), (0, 0, -1), False, True)
    return m


def plane(m, x, y, z, ang_pitch=0.0):
    m.prism_z(x, y + 1.7, z - 9, z + 9, 1.6, (235, 235, 240), 10)
    m.quad([(x - 10, y + 1.2, z - 1), (x + 10, y + 1.2, z - 1), (x + 10, y + 1.2, z + 3), (x - 10, y + 1.2, z + 3)], (200, 200, 210), (0, 1, 0), False, True)
    m.box(x, y + 2.2, z - 8.5, .25, 3.2, 2.2, (50, 60, 200))
    m.quad([(x - 3, y + 2.4, z - 9), (x + 3, y + 2.4, z - 9), (x + 3, y + 2.4, z - 7.3), (x - 3, y + 2.4, z - 7.3)], (200, 200, 210), (0, 1, 0), False, True)
    for sx in (-1, 1):
        m.disc((x + sx * 1.62, y + 1.9, z + 3), .22, "x", (240, 245, 250), 8)
        for wz in np.linspace(-6, 5, 10):
            m.quad([(x + sx * 1.63, y + 2.0, z + wz), (x + sx * 1.63, y + 2.0, z + wz + .3), (x + sx * 1.63, y + 2.35, z + wz + .3), (x + sx * 1.63, y + 2.35, z + wz)], (90, 70, 50), (sx, 0, 0), False, True)


def _atm_street(self, m):
    self.stage_c = (0.0, 0.0)
    self.fog_dist = 150
    m.ground(-80, 80, -30, 200, (100, 100, 108), tile=30)
    m.quad([(-8, .03, -30), (8, .03, -30), (8, .03, 200), (-8, .03, 200)], (80, 80, 86), (0, 1, 0))
    for sx in (-1, 1):
        m.quad([(sx * 8, .14, -30), (sx * 14, .14, -30), (sx * 14, .14, 200), (sx * 8, .14, 200)], (170, 172, 178), (0, 1, 0))
    z = -14.0
    while z < 150:
        d = self.rng.uniform(9, 16)
        building(m, -19, z + d / 2, 10, d, self.rng.uniform(12, 30), self.rng.choice([(140, 130, 170), (120, 140, 180), (110, 120, 150)]), self.rng, "x+", .6, self.tod["lamps"])
        building(m, 19, z + d / 2, 10, d, self.rng.uniform(12, 30), self.rng.choice([(150, 140, 120), (130, 150, 170)]), self.rng, "x-", .6, self.tod["lamps"])
        z += d + 1
    m.box(3.8, 0, 4.0, 1.5, 2.3, 1.1, (150, 150, 160))
    m.quad([(3.1, 1.2, 3.44), (4.5, 1.2, 3.44), (4.5, 2.0, 3.44), (3.1, 2.0, 3.44)], (120, 240, 170), (0, 0, -1), True, True)
    m.box(3.8, 0, 3.5, 1.2, .9, .12, (40, 40, 46)) if False else None
    m.quad([(3.1, 2.3, 3.4), (4.5, 2.3, 3.4), (4.5, 2.9, 3.4), (3.1, 2.9, 3.4)], (255, 255, 255), (0, 0, -1), True, True, sign_tex("ATM", (190, 110, 40), (255, 255, 255), 256, 96, border=(255, 230, 150)))
    m.box(-4.6, 0, 8, 2.2, 3.6, .25, (40, 40, 46))
    m.quad([(-5.5, .3, 7.86), (-3.7, .3, 7.86), (-3.7, 3.3, 7.86), (-5.5, 3.3, 7.86)], (255, 255, 255), (0, 0, -1), True, True, poster_tex(["!  ALERT", "CODE?", "NEVER SHARE"], (30, 30, 190), (255, 255, 255)))
    building(m, 0, 60, 24, 14, 40, (150, 120, 100), self.rng, "z-", .6, self.tod["lamps"])
    m.quad([(-8, 20, 52.8), (8, 20, 52.8), (8, 24, 52.8), (-8, 24, 52.8)], (255, 255, 255), (0, 0, -1), True, True, sign_tex("BANK", (90, 60, 30), (90, 210, 245), 512, 128, border=(90, 210, 245)))
    for z in range(-10, 120, 16):
        lamp(m, -7.4, z, 5.6, 1, self.tod["lamps"])
        lamp(m, 7.4, z + 8, 5.6, -1, self.tod["lamps"])
    self.extras = [(self.rng.choice([-6, 6]) + self.rng.uniform(-1, 1), 6 + i * 6, 0, self.rng.choice([-.9, .9]), None) for i in range(5)]


def _office(self, m):
    self.stage_c = (0.0, 3.0)
    self.show_sun = False
    self.fog_dist = 120
    self.tod = dict(self.tod, top=(200, 205, 210), hor=(215, 220, 224), fog=(205, 210, 215), amb=.78)
    room(m, -10, 10, -9, 22, 4.2, (206, 196, 184), (186, 176, 164), (232, 228, 220), (236, 238, 240), 2.0)
    m.quad([(-8, .7, 21.9), (8, .7, 21.9), (8, 3.8, 21.9), (-8, 3.8, 21.9)], (255, 255, 255), (0, 0, -1), True, True, skyline_tex(self.tod_name == "night"))
    for z in (8, 13):
        for x in (-6, -2, 2, 6):
            desk(m, x, z, self.rng)
    for z in (-1,):
        for sx in (-1, 1):
            m.box(sx * 9.4, 0, z + 3, 1.0, 2.0, 5, (190, 160, 120))
    m.quad([(-3, 1.2, 21.88), (3, 1.2, 21.88), (3, 3.0, 21.88), (-3, 3.0, 21.88)], (255, 255, 255), (0, 0, -1), False, True, poster_tex(["QUARTER", "GOALS", "BUDGET"], (235, 235, 240), (60, 60, 160))) if False else None
    for x in (-9.2, 9.2):
        m.box(x, 0, 16, .6, 1.2, .6, (60, 130, 80))
    for x in (-4, 4):
        m.quad([(x - .6, 3.3, 3.9), (x + .6, 3.3, 3.9), (x + .6, 3.45, 3.9), (x - .6, 3.45, 3.9)], (255, 255, 255), (0, -1, 0), True, True)
    self.extras = [(self.rng.uniform(-8, 8), 12, 0, 0, None) for i in range(0)]


def _home(self, m):
    self.stage_c = (0.0, 2.0)
    self.show_sun = False
    self.fog_dist = 80
    self.tod = dict(self.tod, top=(190, 210, 225), hor=(200, 220, 232), fog=(196, 212, 224), amb=.8)
    room(m, -6, 6, -7, 12, 3.2, (110, 150, 200), (96, 134, 184), (190, 215, 235), (232, 238, 242), 1.5, wood=True)
    m.quad([(-3, .9, 11.9), (3, .9, 11.9), (3, 2.7, 11.9), (-3, 2.7, 11.9)], (255, 255, 255), (0, 0, -1), True, True, skyline_tex(self.tod_name == "night"))
    for sx in (-3.3, 3.3):
        m.box(sx, 0, 11.7, .8, 3.0, .15, (70, 90, 190))
    m.box(0, .7, 5.5, 2.6, .08, 1.5, (110, 150, 200), top=(130, 170, 220))
    for sx in (-1.2, 1.2):
        for sz in (-.6, .6):
            m.box(sx, 0, 5.5 + sz, .1, .7, .1, (80, 110, 150))
    for k in range(3):
        m.box(-.6 + k * .5, .78, 5.4 + (k % 2) * .2, .4, .02, .3, (250, 250, 252))
    m.box(.9, .78, 5.6, .5, .3, .35, (190, 120, 240))
    m.box(1.15, 1.0, 5.55, .18, .12, .1, (190, 120, 240))
    m.box(-4.2, 0, 3, 1.2, .5, 3.0, (80, 130, 160))
    m.box(-4.7, .5, 3, .3, .7, 3.0, (80, 130, 160))
    m.box(4.8, 0, 8, 1.2, 2.6, 3, (110, 140, 175))
    for lvl in range(4):
        m.box(4.2, .3 + lvl * .6, 8, .1, .3, 2.6, self.rng.choice([(60, 60, 210), (80, 160, 90), (210, 150, 60)]))
    m.box(-4.4, 1.1, 8, .2, .3, .2, (60, 200, 255), emis_sides=True)
    m.quad([(-1.5, 2.1, 11.88), (-.4, 2.1, 11.88), (-.4, 3.0, 11.88), (-1.5, 3.0, 11.88)], (255, 255, 255), (0, 0, -1), False, True, poster_tex(["MONTHLY", "BUDGET"], (230, 235, 240), (60, 60, 170)))
    m.disc((5.9, 2.4, 6), .5, "x", (240, 245, 250), 12)


def _supermarket(self, m):
    self.stage_c = (0.0, 0.0)
    self.show_sun = False
    self.fog_dist = 70
    self.tod = dict(self.tod, top=(215, 222, 228), hor=(228, 234, 238), fog=(220, 228, 234), amb=.78)
    room(m, -10, 10, -10, 44, 5.0, (226, 220, 206), (196, 190, 176), (236, 232, 226), (238, 240, 242), 3.0)
    for z in range(-6, 40, 11):
        m.quad([(-3, 4.95, z), (3, 4.95, z), (3, 4.95, z + 6), (-3, 4.95, z + 6)], (255, 255, 255), (0, -1, 0), True, True)
    for z in np.arange(4, 40, 4.0):
        shelf(m, -4.2, z, 3.6, self.rng, 1)
        shelf(m, 4.2, z, 3.6, self.rng, -1)
    names = ["FRESH", "DAIRY", "BAKERY", "DRINKS", "PRODUCE"]
    for i, z in enumerate(range(4, 40, 8)):
        cols = [(60, 150, 70), (200, 140, 60), (60, 90, 190), (60, 160, 230), (70, 190, 110)]
        m.quad([(-1.8, 3.8, z + 2), (1.8, 3.8, z + 2), (1.8, 4.7, z + 2), (-1.8, 4.7, z + 2)], (255, 255, 255), (0, 0, -1), True, True, sign_tex(names[i % 5], cols[i % 5], (255, 255, 255), 384, 96))
        m.box(-1.8, 4.5, z + 2, .05, .5, .05, (60, 60, 66))
        m.box(1.8, 4.5, z + 2, .05, .5, .05, (60, 60, 66))
    for x, z in ((1.8, 1.0), (2.5, 1.5)):
        m.box(x, .35, z, .6, .5, .9, (190, 195, 200))
        m.box(x, .9, z - .45, .6, .04, .05, (190, 195, 200))
    m.box(0, 0, 42, 18, 1.0, 1.4, (80, 140, 200))
    self.extras = [(self.rng.uniform(-2, 2), 12 + i * 5, 0, self.rng.choice([-.7, .7]), None) for i in range(5)]


def _gas_station(self, m):
    self.stage_c = (-1.5, -7.0)
    self.fog_dist = 200
    m.ground(-100, 100, -30, 260, (96, 148, 104), tile=40)
    m.quad([(-18, .03, -30), (18, .03, -30), (18, .03, 40), (-18, .03, 40)], (150, 152, 158), (0, 1, 0))
    m.quad([(-6, .04, 36), (6, .04, 36), (6, .04, 260), (-6, .04, 260)], (84, 84, 90), (0, 1, 0))
    for sx in (-7, 7):
        for sz in (4, 14):
            m.box(sx, 0, sz, .6, 5.0, .6, (200, 200, 210))
    m.box(0, 5.0, 9, 17, .6, 14, (60, 60, 210))
    m.quad([(-8.5, 4.98, 2), (8.5, 4.98, 2), (8.5, 4.98, 16), (-8.5, 4.98, 16)], (255, 255, 255), (0, -1, 0), True, True)
    for x in (-4, 0, 4):
        pump(m, x, 9, self.rng)
    m.box(0, 0, 28, 16, 5, 8, (210, 210, 220), top=(190, 190, 200))
    m.quad([(-6, 1.0, 23.9), (6, 1.0, 23.9), (6, 3.8, 23.9), (-6, 3.8, 23.9)], (130, 225, 250), (0, 0, -1), True, True)
    m.box(11, 0, 6, .5, 9, .5, (70, 70, 76))
    m.quad([(9.4, 6.6, 5.7), (12.6, 6.6, 5.7), (12.6, 9.2, 5.7), (9.4, 9.2, 5.7)], (255, 255, 255), (0, 0, -1), True, True, sign_tex("GAS", (60, 60, 200), (255, 255, 255), 256, 192, border=(255, 255, 255)))
    self.cars = [(2.0, 8, 0, 1, (60, 190, 240), True)]
    self.scatter(m, (-15, 15), (-6, 40), 18, False)


def _courthouse(self, m):
    self.stage_c = (0.0, -11.0)
    self.fog_dist = 220
    m.ground(-120, 120, -30, 260, (176, 172, 168), tile=40, alt=(168, 166, 162))
    stone = (205, 215, 225)
    m.box(0, 0, 26, 36, 16, 14, stone, top=(220, 228, 236))
    m.box(0, 16, 22, 36, 1.4, 20, (190, 198, 208))
    for i in range(8):
        m.box(-14 + i * 4, 0, 17.5, 1.6, 15, 1.6, (235, 240, 245))
    m.quad([(-18, 16.8, 17), (18, 16.8, 17), (0, 24, 17)], (205, 215, 225), (0, 0, -1), False, True)
    for k in range(7):
        m.box(0, k * .3, 14 - k * .9, 38 - k * 1.2, .3, 1.4, _mix((190, 198, 206), (240, 244, 248), k / 8))
    m.quad([(-5, 11.6, 16.9), (5, 11.6, 16.9), (5, 15.4, 16.9), (-5, 15.4, 16.9)], (255, 255, 255), (0, 0, -1), False, True, sign_tex("LAW", (200, 210, 220), (60, 60, 90), 384, 128))
    for sx in (-12, 12):
        m.box(sx, 0, 8, .2, 9, .2, (160, 160, 168))
        m.quad([(sx, 8.8, 8), (sx + 3.2, 8.8, 8), (sx + 3.2, 7.2, 8), (sx, 7.2, 8)], (60, 60, 200) if sx < 0 else (60, 150, 230), (0, 0, -1), False, True)
    m.box(7, 0, 4, 1.8, .9, 1.8, (180, 185, 192))
    m.box(7, .9, 4, .2, 3.4, .2, (60, 150, 200))
    m.box(7, 4.2, 4, 3.0, .12, .12, (60, 150, 200))
    for sx in (-1.4, 1.4):
        m.box(7 + sx, 3.2, 4, .8, .06, .8, (60, 190, 245))
    for z in (-6, 10):
        for sx in (-1, 1):
            tree(m, sx * 16, z, 1.4)
    self.extras = [(self.rng.uniform(-10, 10), 6 + i * 4, 0, self.rng.choice([-.8, .8]), None) for i in range(5)]


def _airport(self, m):
    self.stage_c = (-3.0, 0.0)
    self.fog_dist = 360
    m.ground(-200, 200, -30, 600, (120, 124, 128), tile=60)
    m.quad([(10, .03, -30), (34, .03, -30), (34, .03, 600), (10, .03, 600)], (66, 66, 72), (0, 1, 0))
    for z in np.arange(-26, 580, 12.0):
        m.quad([(21.6, .05, z), (22.4, .05, z), (22.4, .05, z + 6), (21.6, .05, z + 6)], (240, 240, 244), (0, 1, 0))
    m.box(-26, 0, 30, 14, 12, 60, (200, 190, 180))
    for z in range(0, 60, 5):
        m.quad([(-18.95, 1.2, z + 2), (-18.95, 1.2, z + 4.2), (-18.95, 9.0, z + 4.2), (-18.95, 9.0, z + 2)], (250, 215, 150), (1, 0, 0), True, True)
    m.box(-26, 12, 30, 15, .6, 61, (60, 60, 200))
    plane(m, 8, 0, 16)
    m.box(-12, 0, 70, 3, 26, 3, (200, 200, 205))
    m.box(-12, 26, 70, 6, 5, 6, (120, 210, 250), emis_sides=True)
    self.scatter(m, (-12, 6), (-8, 30), 8, False)


def _factory(self, m):
    self.stage_c = (0.0, 0.0)
    self.fog_dist = 200
    m.ground(-100, 100, -30, 260, (140, 144, 148), tile=40, alt=(130, 134, 138))
    for k, x in enumerate((-16, 0, 16)):
        m.box(x, 0, 36, 14, 10, 18, (100, 120, 180) if k % 2 else (130, 130, 150), top=(160, 160, 170))
        m.box(x, 10, 36, 14.4, .5, 18.4, (60, 60, 190))
    for x in (-10, 6, 20):
        m.prism_z(0, 0, 0, 0, 0, (0, 0, 0), 3) if False else None
        m.box(x, 0, 48, 2.6, 30, 2.6, (100, 110, 190))
        m.box(x, 28, 48, 3.0, 1.2, 3.0, (60, 60, 190))
    for z in (4, 10, 16):
        m.box(10, 0, z, 6, 2.6, 2.4, self.rng.choice([(60, 60, 200), (60, 160, 230), (190, 130, 60)]))
        m.box(10, 2.6, z, 6, 2.6, 2.4, self.rng.choice([(70, 150, 80), (60, 160, 230)]))
    m.box(-4.5, 0, 14, .4, 2.4, 14, (150, 90, 50))
    for z in np.arange(-4, 28, 3.0):
        m.box(-4.5, 1.0, z, .2, .2, .2, (200, 200, 210))
    self.conv = (-4.5, 1.1)
    self.scatter(m, (-14, 14), (-8, 30), 12, False)
    self.smoke = [(-10, 28, 48), (6, 28, 48), (20, 28, 48)]


def _crypto(self, m):
    self.stage_c = (0.0, 0.0)
    self.show_sun = False
    self.fog_dist = 160
    self.tod = dict(self.tod, top=(50, 14, 40), hor=(150, 50, 160), fog=(110, 34, 100), amb=.45, light=(-.2, .8, -.5), lamps=True)
    m.ground(-120, 120, -30, 300, (40, 22, 30), tile=40)
    for x in range(-60, 60, 6):
        m.quad([(x, .04, -30), (x + .16, .04, -30), (x + .16, .04, 300), (x, .04, 300)], (255, 230, 60), (0, 1, 0), True, True)
    for z in range(-30, 300, 6):
        m.quad([(-60, .04, z), (60, .04, z), (60, .04, z + .16), (-60, .04, z + .16)], (240, 90, 255), (0, 1, 0), True, True)
    for i in range(22):
        x, z = self.rng.choice([-1, 1]) * self.rng.uniform(10, 50), self.rng.uniform(8, 160)
        h = self.rng.uniform(10, 50)
        m.box(x, 0, z, self.rng.uniform(3, 6), h, self.rng.uniform(3, 6), (70, 30, 60))
        for k in range(int(h / 4)):
            m.quad([(x - 1.2, 2 + k * 4, z - 3.1), (x + 1.2, 2 + k * 4, z - 3.1), (x + 1.2, 2.4 + k * 4, z - 3.1), (x - 1.2, 2.4 + k * 4, z - 3.1)], self.rng.choice([(255, 230, 60), (240, 90, 255), (255, 255, 120)]), (0, 0, -1), True, True)
    m.quad([(-8, 6, 40), (8, 6, 40), (8, 14, 40), (-8, 14, 40)], (255, 255, 255), (0, 0, -1), True, True, sign_tex("CRYPTO", (60, 20, 70), (60, 230, 255), 512, 256, border=(240, 90, 255)))


def _beach(self, m):
    self.stage_c = (0.0, 0.0)
    self.fog_dist = 700
    m.ground(-120, 120, -30, 40, (150, 200, 232), tile=30, alt=(144, 192, 224))
    m.quad([(-120, -.02, 40), (120, -.02, 40), (120, -.02, 600), (-120, -.02, 600)], (215, 135, 30), (0, 1, 0))
    for z in np.arange(40, 300, 6.0):
        m.quad([(-100, .0, z), (100, .0, z), (100, .0, z + .25), (-100, .0, z + .25)], (240, 235, 220), (0, 1, 0))
    for sx in (-14, -9, 11, 16):
        z = self.rng.uniform(4, 28)
        m.box(sx, 0, z, .4, 6, .4, (60, 100, 150))
        for k in range(6):
            a = k * math.pi / 3
            m.quad([(sx, 6, z), (sx + 3.5 * math.cos(a), 5.0, z + 3.5 * math.sin(a) - .5), (sx + 3.5 * math.cos(a), 4.6, z + 3.5 * math.sin(a) + .5)], (70, 160, 70), (0, 1, 0), False, True)
    for sx, z in ((6, 4), (-7, 6)):
        m.box(sx, 0, z, .08, 2.3, .08, (200, 200, 210))
        m.disc((sx, 2.3, z), 1.5, "y", (60, 60, 210) if sx > 0 else (60, 190, 245), 12)
        m.box(sx + 1.1, 0, z - .8, .7, .5, 1.7, (240, 240, 245))
    m.box(-2.2, 0, 8, 2.6, .5, .6, (80, 120, 180))
    m.box(-2.2, .5, 8.25, 2.6, .5, .1, (80, 120, 180))
    for i in range(9):
        m.box(self.rng.uniform(-10, 10), 0, self.rng.uniform(-6, 30), .5, .3, .35, self.rng.choice([(180, 190, 220), (140, 170, 210)]))


def _energy(self, m):
    self.stage_c = (0.0, 0.0)
    self.fog_dist = 360
    m.ground(-200, 200, -30, 500, (96, 160, 104), tile=50, alt=(90, 152, 98))
    for row in range(5):
        for k in range(10):
            x = -26 + k * 3.2
            z = 10 + row * 4.2
            m.quad([(x, .8, z), (x + 2.8, .8, z), (x + 2.8, 2.0, z + 2.0), (x, 2.0, z + 2.0)], (150, 70, 40), (0, .8, -.5), False, True)
            m.quad([(x + .08, .85, z + .1), (x + 2.72, .85, z + .1), (x + 2.72, 1.95, z + 1.95), (x + .08, 1.95, z + 1.95)], (160, 90, 60), (0, .8, -.5), False, True)
            m.box(x + 1.4, 0, z + 1.0, .1, .8, .1, (90, 90, 96))
    for sx in range(-1, 2):
        for z in range(0, 120, 18):
            m.box(-9 + sx * 0, 0, z, .3, 9, .3, (70, 70, 80)) if sx == 0 else None
    self.turbines = [(-14, 60), (10, 90), (-6, 120), (24, 150), (-26, 180), (8, 220)]
    for k, (x, z) in enumerate(self.turbines):
        m.box(x, 0, z, 1.0, 22, 1.0, (235, 235, 240))
    self.scatter(m, (-14, 14), (-8, 8), 6, True)


def _exchange(self, m):
    self.stage_c = (0.0, -9.0)
    self.fog_dist = 240
    m.ground(-120, 120, -30, 260, (190, 188, 186), tile=40, alt=(180, 178, 178))
    stone = (225, 232, 238)
    m.box(0, 0, 30, 34, 14, 12, stone, top=(236, 240, 244))
    for i in range(8):
        m.box(-14 + i * 4, 0, 23.0, 1.4, 12, 1.4, (240, 244, 248))
    m.quad([(-17, 13.4, 22.5), (17, 13.4, 22.5), (0, 19.5, 22.5)], stone, (0, 0, -1), False, True)
    for k in range(6):
        m.box(0, k * .28, 19.5 - k * .8, 36 - k * 1.2, .28, 1.2, _mix((200, 206, 214), (244, 246, 250), k / 7))
    m.quad([(-12, 14.2, 22.4), (12, 14.2, 22.4), (12, 18.0, 22.4), (-12, 18.0, 22.4)], (255, 255, 255), (0, 0, -1), True, True, sign_tex("IPO DAY", (60, 40, 150), (255, 255, 255), 640, 200, border=(80, 210, 250)))
    for sx in (-1, 1):
        m.box(sx * 20, 0, 12, .25, 12, .25, (170, 170, 176))
        m.quad([(sx * 20, 11.8, 12), (sx * 20 + 4, 11.8, 12), (sx * 20 + 4, 9.6, 12), (sx * 20, 9.6, 12)], (60, 60, 210) if sx < 0 else (60, 190, 240), (0, 0, -1), False, True)
    bronze = (60, 110, 170)
    m.box(7, 0, 6, 3.4, .5, 1.8, (130, 130, 138))
    m.box(7, .5, 6, 2.4, 1.1, 1.0, bronze, top=(90, 150, 210))
    m.box(5.6, .9, 6, .9, .9, .8, bronze)
    m.box(-7, 0, 8, 1.0, 1.0, 1.0, (130, 130, 138))
    m.box(-7, 1.0, 8, .9, .9, .9, (60, 190, 245))
    self.extras = [(self.rng.uniform(-10, 10), 4 + i * 2.6, 0, self.rng.choice([-1.0, -.6, .8]), None) for i in range(9)]
    self.confetti = True


def _farm(self, m):
    self.stage_c = (-2.0, 0.0)
    self.fog_dist = 320
    m.ground(-200, 200, -30, 500, (96, 160, 104), tile=60)
    for i in range(12):
        c = (80, 180, 190) if i % 2 else (96, 150, 96)
        m.quad([(-70 + i * 5.5, .03, 14), (-66 + i * 5.5, .03, 14), (-66 + i * 5.5, .03, 160), (-70 + i * 5.5, .03, 160)], c, (0, 1, 0))
    m.box(20, 0, 40, 12, 7, 10, (50, 50, 190), top=(40, 40, 160))
    m.quad([(13, 7, 35), (27, 7, 35), (27, 11, 40), (13, 11, 40)], (70, 60, 150), (0, .8, -.5), False, True)
    m.quad([(13, 7, 45), (27, 7, 45), (27, 11, 40), (13, 11, 40)], (70, 60, 150), (0, .8, .5), False, True)
    m.prism_z(0, 0, 0, 0, 0, (0, 0, 0), 3) if False else None
    m.box(34, 0, 44, 3.4, 15, 3.4, (200, 200, 210))
    for z in range(-10, 40, 4):
        m.box(-10, 0, z, .15, 1.3, .15, (110, 80, 60))
        m.box(-10, .9, z + 2, .08, .08, 4, (120, 90, 70))
    for i in range(8):
        tree(m, self.rng.choice([-1, 1]) * self.rng.uniform(14, 40), self.rng.uniform(10, 120), 1.6)
    self.scatter(m, (-10, 6), (-8, 8), 8, True)




GROUNDS = {"grass": ((86, 150, 100), (78, 140, 92)), "asphalt": ((96, 96, 102), (88, 88, 94)), "plaza": ((190, 188, 186), (180, 178, 178)),
           "sand": ((150, 200, 232), (144, 192, 224)), "snow": ((248, 248, 252), (236, 236, 244)), "indoor": ((206, 196, 184), (186, 176, 164))}
PROPSET = ["tree", "house", "building", "lamp", "bench", "coins", "crate", "barrel", "phone", "atm", "sign", "car", "shelf", "desk", "fence", "flag", "turbine", "fountain", "truck", "bank_sign"]


def _prop(self, m, name, x, z):
    r = self.rng
    if name == "tree":
        tree(m, x, z, r.uniform(1.2, 2.0))
    elif name == "house":
        m.box(x, 0, z, 6, 4, 5, r.choice([(190, 210, 235), (170, 200, 230), (150, 180, 220)]))
        m.quad([(x - 3.6, 4, z - 3), (x + 3.6, 4, z - 3), (x + 2, 6.2, z), (x - 2, 6.2, z)], (70, 70, 160), (0, .7, -.7), False, True)
        m.quad([(x - 3.6, 4, z + 3), (x + 3.6, 4, z + 3), (x + 2, 6.2, z), (x - 2, 6.2, z)], (60, 60, 140), (0, .7, .7), False, True)
        m.quad([(x - .6, 0, z - 2.52), (x + .6, 0, z - 2.52), (x + .6, 2.2, z - 2.52), (x - .6, 2.2, z - 2.52)], (50, 70, 120), (0, 0, -1), False, True)
    elif name == "building":
        building(m, x, z, r.uniform(7, 11), r.uniform(7, 11), r.uniform(12, 28), r.choice([(150, 170, 200), (130, 150, 190), (180, 160, 140)]), r, "z-", .6, self.tod["lamps"])
    elif name == "lamp":
        lamp(m, x, z, 5.2, 1 if x < 0 else -1, self.tod["lamps"])
    elif name == "bench":
        m.box(x, .45, z, 2.0, .1, .6, (70, 100, 150))
        m.box(x, .55, z + .3, 2.0, .6, .08, (70, 100, 150))
        for dx in (-.8, .8):
            m.box(x + dx, 0, z, .1, .45, .5, (50, 50, 56))
    elif name == "coins":
        for k in range(5):
            m.box(x, k * .22, z, 1.4 - k * .1, .2, 1.4 - k * .1, (60, 190, 245), top=(110, 225, 255))
    elif name == "crate":
        m.box(x, 0, z, 1.2, 1.2, 1.2, (80, 130, 180))
        m.box(x, 1.2, z, .9, .9, .9, (70, 120, 170))
    elif name == "barrel":
        m.prism_z(x, .55, z - .5, z + .5, .55, (60, 70, 200), 8) if False else m.box(x, 0, z, 1.0, 1.1, 1.0, (60, 70, 200))
    elif name == "phone":
        m.box(x, 0, z, 1.6, 3.0, .2, (40, 40, 46))
        m.quad([(x - .7, .2, z - .12), (x + .7, .2, z - .12), (x + .7, 2.8, z - .12), (x - .7, 2.8, z - .12)], (255, 255, 255), (0, 0, -1), True, True, poster_tex(["!", "ALERT"], (40, 40, 190)))
    elif name == "atm":
        m.box(x, 0, z, 1.5, 2.3, 1.1, (150, 150, 160))
        m.quad([(x - .6, 1.2, z - .56), (x + .6, 1.2, z - .56), (x + .6, 2.0, z - .56), (x - .6, 2.0, z - .56)], (120, 240, 170), (0, 0, -1), True, True)
    elif name == "sign":
        m.box(x, 0, z, .2, 3.2, .2, (60, 60, 66))
        m.quad([(x - 1.3, 2.4, z - .12), (x + 1.3, 2.4, z - .12), (x + 1.3, 3.4, z - .12), (x - 1.3, 3.4, z - .12)], (255, 255, 255), (0, 0, -1), True, True, sign_tex(self.text[:12] or "NEWS", (60, 60, 190), (255, 255, 255), 256, 96))
    elif name == "car":
        car(m, x, z, r.choice([(60, 60, 200), (230, 230, 235), (60, 190, 240), (70, 150, 70)]), r.choice([-1, 1]), r.random() < .3)
    elif name == "truck" and place_model(m, "racing", "vehicle-truck-" + r.choice(["red", "green", "yellow", "purple"]), x, z, 1.8, r.choice([0, math.pi])):
        pass
    elif name == "fountain" and place_model(m, "city", "pavement-fountain", x, z, 3.6, 0):
        pass
    elif name == "shelf":
        shelf(m, x, z, 3.6, r, 1)
    elif name == "desk":
        desk(m, x, z, r)
    elif name == "fence":
        for k in range(6):
            m.box(x + k * 1.2, 0, z, .12, 1.2, .12, (110, 80, 60))
        m.box(x + 3, .8, z, 6.0, .08, .08, (120, 90, 70))
    elif name == "flag":
        m.box(x, 0, z, .15, 7, .15, (170, 170, 176))
        m.quad([(x, 6.8, z), (x + 2.6, 6.8, z), (x + 2.6, 5.4, z), (x, 5.4, z)], r.choice([(60, 60, 210), (60, 190, 240)]), (0, 0, -1), False, True)
    elif name == "turbine":
        m.box(x, 0, z, .8, 16, .8, (235, 235, 240))
    elif name == "bank_sign":
        m.box(x, 0, z, 10, 8, 8, (200, 210, 225))
        m.quad([(x - 4, 6.2, z - 4.05), (x + 4, 6.2, z - 4.05), (x + 4, 7.8, z - 4.05), (x - 4, 7.8, z - 4.05)], (255, 255, 255), (0, 0, -1), True, True, sign_tex("BANK", (90, 60, 30), (90, 210, 245), 384, 96))
    else:
        tree(m, x, z, 1.3)


def _custom(self, m):
    """World composed by Gemini from the prop kit: ground + up to 8 prop kinds placed in the left / right bands and in the distance."""
    spec = self.spec or {}
    g = GROUNDS.get(spec.get("ground"), GROUNDS["plaza"])
    self.stage_c = (0.0, 0.0)
    self.fog_dist = 240
    m.ground(-120, 120, -30, 300, g[0], tile=40, alt=g[1])
    if spec.get("ground") == "asphalt":
        for z in np.arange(-26, 280, 6.0):
            m.quad([(-.12, .05, z), (.12, .05, z), (.12, .05, z + 3), (-.12, .05, z + 3)], (235, 235, 240), (0, 1, 0))
    props = [p for p in (spec.get("props") or []) if p in PROPSET][:8] or ["tree", "building", "lamp"]
    for i in range(34):
        name = props[i % len(props)]
        side = self.rng.choice([-1, 1])
        x = side * self.rng.uniform(6, 30)
        z = self.rng.uniform(-2, 90) if name not in ("building", "bank_sign") else self.rng.uniform(14, 120)
        if name in ("building", "bank_sign"):
            x = side * self.rng.uniform(16, 34)
        _prop(self, m, name, x, z)
    for name in props[:3]:
        _prop(self, m, name, self.rng.choice([-1, 1]) * self.rng.uniform(5, 8), self.rng.uniform(4, 16))
    if spec.get("ground") != "indoor":
        for i in range(6):
            tree(m, self.rng.choice([-1, 1]) * self.rng.uniform(40, 90), self.rng.uniform(10, 200), 2.0)
    self.scatter(m, (-12, 12), (-6, 40), 14, spec.get("ground") == "grass")
    self.extras = [(self.rng.uniform(-8, 8), 6 + i * 5, 0, self.rng.choice([-.9, .9]), None) for i in range(4)]


Env3D._custom = _custom


for _n, _f in (("_atm_street", _atm_street), ("_office", _office), ("_home", _home), ("_supermarket", _supermarket), ("_gas_station", _gas_station),
               ("_courthouse", _courthouse), ("_airport", _airport), ("_factory", _factory), ("_crypto", _crypto), ("_beach", _beach),
               ("_energy", _energy), ("_exchange", _exchange), ("_farm", _farm)):
    setattr(Env3D, _n, _f)


# ---- animated parts for the new worlds
def _dyn_extra(env, m, blobs, t, sc):
    k = env.kind
    if k == "gas_station":
        for x, z0, v, d, col, taxi in env.cars:
            car(m, x, z0, col, d, taxi)
    if k == "airport":
        z = 30 + ((t * 18) % 400)
        y = max(0, (z - 160) * .22)
        plane(m, 22, y, z)
    if k == "energy":
        for i, (x, z) in enumerate(env.turbines):
            turbine(m, x, z, t, 22.0, i * 1.7)
    if k == "factory":
        x, y = env.conv
        for i in range(6):
            z = ((t * 2.4 + i * 4.6) % 26) - 4
            m.box(x, y, z, .9, .7, .9, (60, 190, 245))
        for (cx, cy, cz) in env.smoke:
            for i in range(6):
                age = (t * .5 + i / 6) % 1
                blobs.append(((cx, cy + 2 + 7 * age, cz - 1 + 2 * age), 1.4 + 3.4 * age, .55 * (1 - age)))
    if k == "crypto":
        for i in range(7):
            a = t * .9 + i * 2 * math.pi / 7
            r = 7 + (i % 3)
            cx, cz, cy = 12 * math.cos(a) * .0 + r * math.cos(a), 30 + r * math.sin(a), 3.0 + (i % 4) * 1.6 + .5 * math.sin(t * 2 + i)
            m.disc((cx, cy, cz), 1.1, "x", (60, 200, 255), 12, True, rot=t * 3 + i)
            m.disc((cx, cy, cz), .8, "x", (60, 150, 230), 12, True, rot=-t * 2)
    if k == "farm":
        x = -30 + (t * 2.2) % 60
        z = 24.0
        m.box(x, .9, z, 1.6, 1.3, 2.4, (50, 150, 70))
        m.box(x, 2.2, z + .3, 1.3, 1.0, 1.2, (80, 200, 100))
        for dx, dz, r in ((-.95, .8, .6), (.95, .8, .6), (-.8, -.9, .4), (.8, -.9, .4)):
            m.disc((x + dx, r, z + dz), r, "x", (30, 30, 34), 10)
    if k == "exchange":
        for i in range(24):
            age = (t * .45 + i * .137) % 1
            blobs.append(((-9 + (i * 1.7) % 18, 14 - 12 * age, 4 + (i * 2.9) % 10), .28, .9 * (1 - age * .3)))


_orig_dynamic = Env3D.dynamic


def _dynamic_all(self, t, sc=None):
    m, blobs = _orig_dynamic(self, t, sc)
    _dyn_extra(self, m, blobs, t, sc)
    return m, blobs


Env3D.dynamic = _dynamic_all

KINDS = ["tracks", "road", "mall", "vault", "bridge", "city", "port", "atm_street", "office", "home", "supermarket", "gas_station", "courthouse",
         "airport", "factory", "crypto", "beach", "energy", "exchange", "farm"]

_ENV_CAMS = {
    "atm_street": lambda p, c: Cam((c[0] + 6 - 3 * p, 1.6, -9), (c[0] + 2, 1.5, 12), 66, 0),
    "office": lambda p, c: Cam((0, 1.7, -7 + 3 * p), (0, 2.0, 20), 68, 0),
    "home": lambda p, c: Cam((-4.2 + 2 * p, 1.5, -4.5), (0, 1.0, 8), 70, 0),
    "supermarket": lambda p, c: Cam((0, 1.6, -9 + 5 * p), (0, 1.9, 34), 70, 0),
    "gas_station": lambda p, c: Cam((-8 + 3 * p, 1.3, -10), (0, 2.5, 20), 64, 0),
    "courthouse": lambda p, c: Cam((0, .6, -9 + 2 * p), (0, 12, 20), 72, 0),
    "airport": lambda p, c: Cam((16, .6, -8 + 2 * p), (20, 4, 60), 74, 3 - 4 * p),
    "factory": lambda p, c: Cam((-9 + 3 * p, 1.4, -8), (4, 8, 40), 68, 0),
    "crypto": lambda p, c: Cam((0, 1.7, -10 + 3 * p), (0, 5, 40), 70, -3 + 5 * p),
    "beach": lambda p, c: Cam((-6 + 3 * p, 1.2, -8), (6, 2, 40), 66, 0),
    "energy": lambda p, c: Cam((-10 + 4 * p, 1.4, -6), (0, 12, 80), 72, 0),
    "exchange": lambda p, c: Cam((0, .7, -9 + 2 * p), (0, 12, 22), 72, 0),
    "farm": lambda p, c: Cam((-8 + 3 * p, 1.5, -7), (6, 3, 50), 68, 0),
}
_orig_env_shot = Env3D.env_shot


def _env_shot(self, p, c):
    if self.kind in _ENV_CAMS:
        return _ENV_CAMS[self.kind](p, c)
    return _orig_env_shot(self, p, c)


Env3D.env_shot = _env_shot


# ------------------------------------------------------------------ GitHub model packs (CC0 / MIT low-poly kits), downloaded once and cached
PACKS = {
    "city": ("https://codeload.github.com/KenneyNL/Starter-Kit-City-Builder/zip/refs/heads/main", "Starter-Kit-City-Builder-main/models"),
    "racing": ("https://codeload.github.com/KenneyNL/Starter-Kit-Racing/zip/refs/heads/main", "Starter-Kit-Racing-main/models"),
}
_PACK_DIR: dict = {}
_MODELS: dict = {}


def pack_dir(name):
    """Download + unzip a pack (once). Returns the models folder or None when offline / disabled."""
    if name in _PACK_DIR:
        return _PACK_DIR[name]
    out = None
    try:
        if str(os.environ.get("CINEMA_ASSETS", "1")) != "0" and name in PACKS:
            import io
            import zipfile
            root = os.environ.get("CINEMA_ASSET_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets_cache"))
            url, sub = PACKS[name]
            d = os.path.join(root, name)
            if not os.path.isdir(os.path.join(d, sub)):
                import requests
                r = requests.get(url, timeout=40)
                r.raise_for_status()
                zipfile.ZipFile(io.BytesIO(r.content)).extractall(d)
            out = os.path.join(d, sub)
    except Exception:  # noqa: BLE001
        out = None
    _PACK_DIR[name] = out
    return out


def _node_matrix(n):
    M = np.eye(4, dtype=np.float32)
    if "matrix" in n:
        return np.array(n["matrix"], np.float32).reshape(4, 4).T
    S = np.diag([*(n.get("scale") or [1, 1, 1]), 1]).astype(np.float32)
    x, y, z, w = n.get("rotation") or [0, 0, 0, 1]
    R = np.eye(4, dtype=np.float32)
    R[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T = np.eye(4, dtype=np.float32)
    T[:3, 3] = n.get("translation") or [0, 0, 0]
    return T @ R @ S


def load_glb(path):
    """Minimal glTF 2.0 reader: triangles with a flat colour each (palette texture sampled at the triangle's UV)."""
    import json
    import struct
    if path in _MODELS:
        return _MODELS[path]
    tris = []
    try:
        raw = open(path, "rb").read()
        o, chunks = 12, []
        while o < len(raw):
            cl, ct = struct.unpack("<I4s", raw[o:o + 8])
            chunks.append(raw[o + 8:o + 8 + cl])
            o += 8 + cl
        j = json.loads(chunks[0])
        binb = chunks[1] if len(chunks) > 1 else b""
        from PIL import Image
        tex = {}
        for i, im in enumerate(j.get("images", [])):
            if "uri" in im:
                p = os.path.join(os.path.dirname(path), im["uri"])
                tex[i] = np.asarray(Image.open(p).convert("RGB")) if os.path.exists(p) else None
            elif "bufferView" in im:
                import io
                bv = j["bufferViews"][im["bufferView"]]
                tex[i] = np.asarray(Image.open(io.BytesIO(binb[bv.get("byteOffset", 0):bv.get("byteOffset", 0) + bv["byteLength"]])).convert("RGB"))

        def acc(ix):
            a = j["accessors"][ix]
            bv = j["bufferViews"][a["bufferView"]]
            comp = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8}[a["componentType"]]
            n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
            off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
            stride = bv.get("byteStride", 0)
            if stride and stride != n * np.dtype(comp).itemsize:
                arr = np.frombuffer(binb, np.uint8, count=stride * a["count"], offset=off).reshape(a["count"], stride)[:, :n * np.dtype(comp).itemsize].copy().view(comp)
            else:
                arr = np.frombuffer(binb, comp, count=a["count"] * n, offset=off)
            return arr.reshape(a["count"], n) if n > 1 else arr

        def walk(ni, parent):
            node = j["nodes"][ni]
            M = parent @ _node_matrix(node)
            if "mesh" in node:
                for pr in j["meshes"][node["mesh"]]["primitives"]:
                    at = pr["attributes"]
                    P = acc(at["POSITION"]).astype(np.float32)
                    Pw = (np.c_[P, np.ones(len(P), np.float32)] @ M.T)[:, :3]
                    N = acc(at["NORMAL"]).astype(np.float32) if "NORMAL" in at else None
                    Nw = (N @ M[:3, :3].T) if N is not None else None
                    uv = acc(at["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in at else None
                    idx = acc(pr["indices"]).astype(np.int64).reshape(-1, 3) if "indices" in pr else np.arange(len(P)).reshape(-1, 3)
                    mat = j["materials"][pr.get("material", 0)] if j.get("materials") else {}
                    pbr = mat.get("pbrMetallicRoughness", {})
                    base = np.array(pbr.get("baseColorFactor", [1, 1, 1, 1])[:3], np.float32)
                    img = None
                    if "baseColorTexture" in pbr:
                        img = tex.get(j["textures"][pbr["baseColorTexture"]["index"]]["source"])
                    for tri in idx:
                        col = base.copy()
                        if img is not None and uv is not None:
                            u_, v_ = uv[tri].mean(0)
                            h, w = img.shape[:2]
                            col = col * img[min(h - 1, max(0, int(v_ * h))), min(w - 1, max(0, int(u_ * w)))].astype(np.float32) / 255.0
                        V3 = Pw[tri]
                        nn = Nw[tri].mean(0) if Nw is not None else np.cross(V3[1] - V3[0], V3[2] - V3[0])
                        ln = float(np.linalg.norm(nn))
                        tris.append((V3, (col[2] * 255, col[1] * 255, col[0] * 255), nn / ln if ln > 1e-9 else np.array([0, 1, 0], np.float32)))
            for c in node.get("children", []):
                walk(c, M)

        for ni in j["scenes"][j.get("scene", 0)]["nodes"]:
            walk(ni, np.eye(4, dtype=np.float32))
    except Exception:  # noqa: BLE001
        tris = []
    _MODELS[path] = tris
    return tris


def place_model(m, pack, name, x, z, scale=1.0, rot=0.0, y=0.0, tint=None):
    """Put a glTF model into the mesh. glTF faces +z toward the viewer; our camera looks along +z, so the model is mirrored on z."""
    d = pack_dir(pack)
    if not d:
        return False
    tris = load_glb(os.path.join(d, name + ".glb"))
    if not tris:
        return False
    ca, sa = math.cos(rot), math.sin(rot)
    for V3, col, n in tris:
        P = V3 * np.array([1, 1, -1], np.float32)
        P = np.stack([P[:, 0] * ca + P[:, 2] * sa, P[:, 1], -P[:, 0] * sa + P[:, 2] * ca], 1) * scale + np.array([x, y, z], np.float32)
        nn = np.array([n[0], n[1], -n[2]], np.float32)
        nn = np.array([nn[0] * ca + nn[2] * sa, nn[1], -nn[0] * sa + nn[2] * ca], np.float32)
        c = tint if tint else col
        m.F.append((P, c, nn, False, False, None))
    return True


def _assets_city(self, m):
    """City / plaza dressing from the Kenney city kit when it is available. Returns True if used."""
    ok = False
    for i, nm in enumerate(["building-small-a", "building-small-b", "building-small-c", "building-small-d", "building-garage"]):
        for sx in (-1, 1):
            ok |= place_model(m, "city", nm, sx * (27 + 6 * (i % 2)), 12 + i * 9, 5.5, math.pi / 2 * (-sx), 0)
    ok |= place_model(m, "city", "pavement-fountain", 9.5, 14, 4.0, 0)
    for i, x in enumerate((-9, 10, -11, 12)):
        ok |= place_model(m, "city", "grass-trees-tall", x, 14 + i * 7, 4.0, i)
    return ok


def _assets_traffic(self, m, n=4):
    ok = False
    cols = ["red", "green", "yellow", "purple"]
    for i in range(n):
        ok |= place_model(m, "racing", "vehicle-truck-" + cols[i % 4], -1.6 + (i % 2) * 3.6, 10 + i * 9, 1.8, 0 if i % 2 else math.pi)
    return ok


# ------------------------------------------------------------------ camera director
SHOT_LEN = 2.4
STATE = {"frame": 0, "mouth": None}
GOV = {"level": 0, "start": None, "last_eval": 0, "budget": 22 * 60.0}


def govern(gframe):
    """Render-time governor: watches the real pace of the whole render and lowers 3D quality step by step if the time budget would be missed."""
    import time
    now = time.perf_counter()
    if GOV["start"] is None or gframe == 0:
        GOV.update(start=now, last_eval=0, level=0)
    arr = STATE["mouth"]
    total = len(arr) if arr is not None and len(arr) else 0
    if total and gframe - GOV["last_eval"] >= 72 and gframe > 24:
        GOV["last_eval"] = gframe
        el = now - GOV["start"]
        rate = el / gframe
        proj = el + rate * (total - gframe)
        if proj > GOV["budget"] * 1.03 and GOV["level"] < 3:
            GOV["level"] += 1
            print(f"  [render governor] projected {proj / 60:.1f} min > budget {GOV['budget'] / 60:.0f} min -> quality level {GOV['level']}")
        elif gframe % 360 < 72:
            print(f"  [render] frame {gframe}/{total}  elapsed {el / 60:.1f} min  ETA {(rate * (total - gframe)) / 60:.1f} min  level {GOV['level']}")
    return GOV["level"]
CFGC = {"mode": "auto", "min3d": 3, "captions": False}
_ENVS: dict = {}
_PC: dict = {}
_EXTRA: dict = {}


def smooth(p):
    p = min(max(p, 0.0), 1.0)
    return p * p * (3 - 2 * p)


def shot_cam(name, p, env, ah, ao, speaker, hero_left, t):
    c = np.array([env.stage_c[0], 0.0, env.stage_c[1]], np.float32)
    v = lambda x, y, z: np.array([x, y, z], np.float32)
    e = smooth(p)
    if name == "establish":
        cam = Cam(c + v(-1.6 + 1.2 * e, 2.7 - .5 * e, -9.5 + 2.2 * e), c + v(0, 1.8, 3), 58)
    elif name == "wide":
        cam = Cam(c + v(.5 - 1.0 * e, 1.25, -3.7 + .6 * e), c + v(0, 1.05, 0), 70)
    elif name == "low":
        cam = Cam(c + v(-1.5 + .7 * e, .3, -3.1), c + v(0, 1.35, 0), 76)
    elif name == "orbit":
        a = math.radians(-42 + 84 * e)
        cam = Cam(c + v(3.9 * math.sin(a), 1.35, -3.9 * math.cos(a)), c + v(0, 1.1, 0), 66)
    elif name in ("close_speaker", "close_listener"):
        a = speaker if name == "close_speaker" else (ao if speaker is ah else ah)
        sgn = 1 if (a[0] <= c[0]) else -1
        cam = Cam(a + v(.35 * sgn - .12 * sgn * e, 1.5, -3.0 + .3 * e), a + v(-.05 * sgn, 1.36, 0), 45)
    elif name == "close_hero":
        cam = Cam(ah + v(.3, 1.5, -3.0 + .35 * e), ah + v(0, 1.38, 0), 45)
    elif name == "high":
        cam = Cam(c + v(0, 7.6 - 2.6 * e, -5.4), c + v(0, .6, 0), 60)
    elif name == "dutch":
        cam = Cam(c + v(-.6 + 1.2 * e, 1.2, -3.8), c + v(0, 1.1, 0), 68, 7 - 12 * e)
    elif name == "side":
        cam = Cam(c + v(-4.6, 1.35, -4.5 + 5.5 * e), c + v(0, 1.2, .3), 62)
    else:
        cam = env.env_shot(e, c)
    return cam


def make_sequence(sc, env, n=14):
    rng = random.Random(sum(map(ord, (sc.get("narration") or "x")[:40])) * 7 + len(sc.get("narration") or ""))
    pref = sc.get("shot", "wide")
    seq, prev = [], None
    for i in range(n):
        if i == 0:
            name = "close_hero" if sc.get("_hook") else ("establish" if pref == "wide" or rng.random() < .6 else "wide")
        else:
            wts = dict(wide=.14, orbit=.14, low=.11, close_speaker=.17, close_listener=.08, high=.08, dutch=.07, env=.13, side=.09, establish=.05)
            if pref == "closeup":
                wts["close_speaker"] += .15
                wts["close_listener"] += .06
            elif pref == "wide":
                wts["wide"] += .08
                wts["orbit"] += .05
            names = [k for k in wts if k != prev and not (k.startswith("close") and prev and prev.startswith("close"))]
            name = rng.choices(names, [wts[k] for k in names])[0]
        seq.append(name)
        prev = name
    return seq


# ------------------------------------------------------------------ actors in the world
def _tod_pick(sc, ep, idx):
    mood = sc.get("music")
    if mood in ("tense", "mystery"):
        return "night"
    if mood == "sad":
        return "sunset"
    return ("day", "sunset", "day")[(ep + idx) % 3]


def actor_sprite(u, ch, act, t, mouth, hpx, flip, walking):
    tq = int(t * 12) / 12.0
    CAP = 1000 if W <= 800 else 1300
    hb = max(48, int(min(hpx, CAP) / 16) * 16)
    key = (ch.get("kind"), tuple(ch["c1"]), ch["hair"], act["emotion"], act["gesture"], act["prev"], act["hold"], tuple(round(g, 1) for g in act["gaze"]),
           round(act["nod"], 1), None if act["gt"] is None else round(act["gt"], 2), int(tq * 12), mouth, hb, flip, walking)
    if key not in _PC:
        if len(_PC) > 220:
            for k in list(_PC)[:80]:
                _PC.pop(k)
        u.SS = 1 if (hb > 760 or GOV["level"] >= 1) else 2
        a = dict(act)
        _PC[key] = u.puppet(ch, mouth=mouth, t=tq, walking=walking, height=hb, flip=flip, **a)
        u.SS = 2
    col, al = _PC[key]
    k = hpx / hb
    if abs(k - 1) > .02:
        col = cv2.resize(col, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR if k < 1 else cv2.INTER_CUBIC)
        al = cv2.resize(al, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR if k < 1 else cv2.INTER_CUBIC)
    return col, al


def blit(img, col, al, fx, fy, hpx, fogk, fogc, tint, shadow=True):
    h, w = al.shape
    if shadow:
        sw, sh = max(3, int(hpx * .24)), max(2, int(hpx * .032))
        x0, y0, x1, y1 = max(0, int(fx) - sw), max(0, int(fy) - sh), min(img.shape[1], int(fx) + sw), min(img.shape[0], int(fy) + sh)
        if x1 > x0 and y1 > y0:
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            sa = np.clip(1 - ((xx - fx) / sw) ** 2 - ((yy - fy) / sh) ** 2, 0, 1)[..., None] * .5
            img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * (1 - sa)).astype(np.uint8)
    x, y = int(fx - w / 2), int(fy + hpx * 8 / 392 - h)
    x0, y0, x1, y1 = max(0, x), max(0, y), min(img.shape[1], x + w), min(img.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    a = al[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32)[..., None] / 255.0
    src = col[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32) * np.array(tint, np.float32)
    src = src * (1 - fogk) + np.array(fogc, np.float32) * fogk
    roi = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = np.clip(roi * (1 - a) + src * a, 0, 255).astype(np.uint8)


TINTS = {"day": (1.0, 1.0, 1.0), "sunset": (.88, .97, 1.08), "night": (1.08, .94, .80)}


class Scene3D:
    def __init__(self, sc, seed, w, h, kind=None):
        import studio_upgrade as u
        self.u = u
        self.sc = sc
        self.w, self.h = w, h
        self.kind = kind or str(sc.get("set", "3d:city"))[3:]
        ep = u.CAST.get("episode", 0)
        self.tod = _tod_pick(sc, ep, seed % 5)
        text = sc.get("tag") or (sc.get("board") or {}).get("head") or sc.get("caption") or ""
        spec = sc.get("spec")
        if spec and spec.get("tod") in TOD:
            self.tod = spec["tod"]
        key = (self.kind, self.tod, ep % 4, text[:26], repr(spec))
        if key not in _ENVS:
            if len(_ENVS) > 12:
                _ENVS.clear()
            _ENVS[key] = Env3D(self.kind, self.tod, ep % 4 + 1, text, spec=spec)
        self.env = _ENVS[key]
        self.seq = make_sequence(sc, self.env)
        self.rng = random.Random(seed)

    def positions(self, t):
        sc, env = self.sc, self.env
        cx, cz = env.stage_c
        hero_left = sc.get("position") != "right"
        hx, ox = (cx - .95, cx + 1.0) if hero_left else (cx + .95, cx - 1.0)
        zh, zo = cz, cz + .15
        walking = False
        if sc.get("action") in ("walk",) or (sc.get("act") or {}).get("action") == "run":
            dur = 1.5 if sc.get("action") == "walk" else 1.1
            if t < dur:
                k = smooth(t / dur)
                zh, zo = cz + 7.0 * (1 - k), cz + .15 + 7.5 * (1 - k)
                walking = True
        return np.array([hx, 0, zh], np.float32), np.array([ox, 0, zo], np.float32), hero_left, walking

    def still(self):
        cam = Cam((self.env.stage_c[0] + .3, 1.5, self.env.stage_c[1] - 6), (self.env.stage_c[0], 1.2, self.env.stage_c[1]), 62)
        dyn, _ = self.env.dynamic(2.0, self.sc)
        return render(self.env, pack([dyn]), cam, self.w, self.h, [])

    def frame(self, move, uu, t, shake, Wd, Hd, boost):
        u, sc, env = self.u, self.sc, self.env
        gframe = STATE["frame"]
        lvl = govern(gframe)
        if lvl >= 3 and gframe % 2 == 1 and STATE.get("last") is not None and STATE.get("last_scene") is id(sc):
            return STATE["last"]
        if lvl >= 2 and Wd > 200:
            sc_ = .68
            small = self._frame(move, uu, t, shake, int(Wd * sc_), int(Hd * sc_), boost, gframe, lvl)
            img = cv2.resize(small, (Wd, Hd), interpolation=cv2.INTER_CUBIC)
        else:
            img = self._frame(move, uu, t, shake, Wd, Hd, boost, gframe, lvl)
        STATE["last"], STATE["last_scene"] = img, id(sc)
        return img

    def _frame(self, move, uu, t, shake, Wd, Hd, boost, gframe, lvl):
        u, sc, env = self.u, self.sc, self.env
        arr = STATE["mouth"]
        mlev = int(arr[min(gframe, len(arr) - 1)]) if arr is not None and len(arr) else 0
        sc["_vt"] = 0.0
        ah, ao, hero_left, walking = self.positions(t)
        idx = min(int(t / SHOT_LEN), len(self.seq) - 1)
        p = (t - idx * SHOT_LEN) / SHOT_LEN
        speaker_hero = sc.get("speaker", "haru") == "haru" or sc.get("companion", "none") == "none"
        cam = shot_cam(self.seq[idx], p, env, ah, ao, ah if speaker_hero else ao, hero_left, t)
        hand = np.array([.035 * math.sin(t * 1.3), .028 * math.sin(t * 1.7 + 1), 0], np.float32) + shake * .004 * np.array([math.sin(t * 37), math.cos(t * 31), 0], np.float32)
        cam = Cam(cam.pos + hand, cam.target + hand * .5, cam.fov, cam.roll)
        dyn, blobs = env.dynamic(t, sc)
        fpx = cam.fpx(Hd)
        fogc = np.array(env.tod["fog"], np.float32)
        tint = TINTS.get(self.tod, (1, 1, 1))
        sprites = []

        def add_actor(pos, ch, act, mouth, hw, flip, walk):
            pr = project(cam, pos, Wd, Hd)
            if pr is None:
                return
            sx, sy, z = pr
            hpx = hw * fpx / z
            if hpx < 14 or hpx > Hd * 1.9:
                return
            dist = float(np.linalg.norm(pos - cam.pos))
            ff = float(1 - math.exp(-(dist / env.fog_dist) ** 1.5)) * .6
            col, al = actor_sprite(u, ch, act, t, mouth, hpx, flip, walk)
            sprites.append((z, lambda img, col=col, al=al, sx=sx, sy=sy, hpx=hpx, ff=ff: blit(img, col, al, sx, sy, hpx, ff, fogc, tint)))

        tq = int(t * 12) / 12.0
        hero_mouth = mlev if speaker_hero else 0
        oth_mouth = 0 if speaker_hero else mlev
        add_actor(ah, u.CAST["hero"], u.direct(sc, "hero", tq, hero_mouth > 0), hero_mouth, 1.7, not hero_left, walking)
        if sc.get("companion", "none") != "none":
            add_actor(ao, u.other_character(sc.get("companion", "mei")), u.direct(sc, "other", tq, oth_mouth > 0), oth_mouth, 1.58, hero_left, walking)
        elif not (sc.get("_hook") and t < 2.2):
            ch = u.CAST["mascot"]
            trend = (sc.get("board") or {}).get("trend")
            if trend in ("up", "down"):
                ch = u.CAST.setdefault(trend, u.make_animal(random.Random(u.CAST.get("episode", 0) + len(trend)), "bull" if trend == "up" else "bear"))
            act = u.direct(sc, "other", tq, False)
            if 2.9 < t % 5.0 < 4.2:
                act.update(gesture=u.HABIT.get(ch["kind"], "wave"), gt=t % 5.0 - 2.9, prev=act["gesture"])
            add_actor(ao, ch, act, 0, 1.25, hero_left, walking)
        for (x, z, i) in env.sprites_extras(cam, t, None)[:(99 if lvl < 1 else 3)]:
            key = (self.kind, i)
            if key not in _EXTRA:
                _EXTRA[key] = u.make_character(random.Random(i * 31 + 5), i % 2 == 0)
            pos = np.array([x, 0, z], np.float32)
            add_actor(pos, _EXTRA[key], {"emotion": "happy", "gesture": "none", "gaze": (0.0, 0.0), "nod": 0.0, "hold": None, "gt": None, "prev": "none"}, 0, 1.65, False, True)
        for (pw, r, a) in blobs:
            pr = project(cam, pw, Wd, Hd)
            if pr is None:
                continue
            bx, by, bz = pr
            rr = max(3, int(r * fpx / bz))

            def steam(img, bx=bx, by=by, rr=rr, a=a):
                x0, y0, x1, y1 = max(0, int(bx) - rr), max(0, int(by) - rr), min(img.shape[1], int(bx) + rr), min(img.shape[0], int(by) + rr)
                if x1 <= x0 or y1 <= y0:
                    return
                yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
                al = np.clip(1 - ((xx - bx) ** 2 + (yy - by) ** 2) / (rr * rr), 0, 1)[..., None] ** 1.3 * a
                img[y0:y1, x0:x1] = np.clip(img[y0:y1, x0:x1] * (1 - al) + 245 * al, 0, 255).astype(np.uint8)
            sprites.append((bz, steam))
        img = render(env, pack([dyn]), cam, Wd, Hd, sprites)
        age = t - idx * SHOT_LEN
        if idx > 0 and age < .14:  # whip blur on every cut
            kk = int(Wd * .05 * (1 - age / .14)) | 1
            if kk >= 3:
                img = cv2.blur(img, (kk, 1))
        return img


# ------------------------------------------------------------------ sound
def _lp(x, hz, sr):
    k = max(1, int(sr / hz))
    c = np.cumsum(np.concatenate([np.zeros(k), x]))
    return ((c[k:] - c[:-k]) / k).astype(np.float32)


def _env(n, sr, at, width):
    t = np.arange(n) / sr
    return np.exp(-((t - at) / width) ** 2).astype(np.float32)


def scene_sound(kind, dur, sr, shot_len, rng):
    n = int(dur * sr)
    t = np.arange(n) / sr
    noise = lambda: rng.normal(0, 1, n).astype(np.float32)
    out = np.zeros(n, np.float32)

    def tone(f, d, dec=3.0, vib=0.0):
        tt = np.arange(int(d * sr)) / sr
        return (np.sin(2 * np.pi * f * tt + vib * np.sin(2 * np.pi * 6 * tt)) * np.exp(-tt * dec)).astype(np.float32)

    def put(at, sig, vol):
        i = int(at * sr)
        if 0 <= i < n:
            m = min(len(sig), n - i)
            out[i:i + m] += sig[:m] * vol

    def train_pass(tp, whistle=True):
        rumble = _lp(noise(), 140, sr) * (.2 + .8 * (np.sin(2 * np.pi * 7.5 * t) > 0))
        amp = np.where(t < tp, np.exp(-((tp - t) / 2.2)), np.exp(-((t - tp) / 3.0)))
        out[:] += rumble * amp * 5.0
        out[:] += _lp(noise(), 2200, sr) * _env(n, sr, tp, .55) * 1.6
        if whistle and tp - 1.9 > 0:
            put(tp - 1.9, (tone(540, 1.1, 1.2, 4) + tone(680, 1.1, 1.2, 4)) * .5, .5)

    if kind in ("tracks", "bridge"):
        out += _lp(noise(), 260, sr) * (.6 + .4 * np.sin(2 * np.pi * .21 * t)) * (1.2 if kind == "bridge" else .6)
        for k in range(int(dur / 1.9)):
            put(rng.uniform(0, max(.1, dur - .3)), tone(rng.uniform(2600, 3600), .12, 22), .05)
        tp0, per = (5.4, 9.58) if kind == "tracks" else (7.08, 10.83)
        for k in range(-1, int(dur / per) + 2):
            train_pass(tp0 + k * per)
    elif kind in ("road", "city"):
        out += _lp(noise(), 320, sr) * 1.1
        out += _lp(noise(), 1500, sr) * .25 * (.5 + .5 * np.sin(2 * np.pi * .5 * t))
        for k in range(int(dur / 2.1)):
            at = rng.uniform(.3, max(.4, dur - .5))
            out += _lp(noise(), 900, sr) * _env(n, sr, at, .35) * 1.4
        put(min(dur - .6, 2.0), (tone(420, .4, 2) + tone(520, .4, 2)) * .6, .4)
    elif kind == "mall":
        out += _lp(noise(), 1600, sr) * (.8 + .5 * np.sin(2 * np.pi * .35 * t)) * 1.4
        out += _lp(noise(), 400, sr) * .5
        put(min(dur - .8, 1.2), np.concatenate([tone(880, .35, 5), tone(660, .5, 4)]), .4)
        for k in range(int(dur / .55)):
            put(.2 + k * .55 + rng.uniform(0, .1), _lp(noise()[:int(.05 * sr)], 600, sr) * np.exp(-np.linspace(0, 6, int(.05 * sr))), .12)
    elif kind == "vault":
        out += (np.sin(2 * np.pi * 55 * t) * .5 + np.sin(2 * np.pi * 110.5 * t) * .25) * .8 + _lp(noise(), 200, sr) * .4
        clank = lambda: (_lp(rng.normal(0, 1, int(.5 * sr)).astype(np.float32), 3000, sr) + tone(190, .5, 7) * 2) * np.exp(-np.linspace(0, 7, int(.5 * sr))).astype(np.float32)
        put(1.2, clank(), 1.1)
        put(min(dur - .6, 4.3), clank(), 1.3)
        grind = _lp(noise(), 600, sr) * (np.sin(2 * np.pi * 9 * t) > -.3) * ((t > 1.5) & (t < 4.3))
        out += grind * 1.6
    else:  # port
        out += _lp(noise(), 380, sr) * (.5 + .5 * np.sin(2 * np.pi * .16 * t + 1)) * 1.4
        for k in range(int(dur / 2.6)):
            at = rng.uniform(.2, max(.3, dur - .6))
            put(at, tone(2300, .3, 6, 12) * np.linspace(1, .3, int(.3 * sr)).astype(np.float32), .12)
        put(min(dur - 1.5, 2.2), (tone(110, 1.4, 1.5) + tone(165, 1.4, 1.5) * .7), .55)
        for k in range(int(dur / 1.1)):
            put(.4 + k * 1.1, _lp(rng.normal(0, 1, int(.06 * sr)).astype(np.float32), 1800, sr) * np.exp(-np.linspace(0, 5, int(.06 * sr))), .1)
    for k in range(1, int(dur / shot_len) + 1):  # whoosh on every camera cut
        at = k * shot_len - .05
        sw = _lp(rng.normal(0, 1, int(.3 * sr)).astype(np.float32), 1200, sr) * np.hanning(int(.3 * sr)).astype(np.float32)
        put(at, sw, .55)
    return np.clip(out, -3, 3) * 0.045


def add_scene_sound(path, story, bounds):
    with wave.open(str(path), "rb") as w:
        pr = w.getparams()
        if pr.sampwidth != 2:
            return False
        data = np.frombuffer(w.readframes(pr.nframes), "<i2").astype(np.float32).reshape(-1, pr.nchannels) / 32768.0
    sr, n = pr.framerate, len(data)
    out = np.zeros(n, np.float32)
    rng = np.random.default_rng(7)
    for sc, (a, b) in zip(story["scenes"], bounds):
        if not sc.get("_3d"):
            continue
        i0, i1 = int(a * sr), min(n, int(b * sr))
        if i1 <= i0 + sr // 2:
            continue
        s = scene_sound(str(sc["set"])[3:], (i1 - i0) / sr, sr, SHOT_LEN, rng)
        fade = np.minimum(1, np.minimum(np.arange(len(s)), np.arange(len(s))[::-1]) / (.25 * sr)).astype(np.float32)
        out[i0:i0 + len(s)] += s[:i1 - i0] * fade[:i1 - i0]
    data = np.clip(data + out[:, None], -.98, .98)
    with wave.open(str(path), "wb") as w:
        w.setparams(pr)
        w.writeframes((data * 32767).astype("<i2").tobytes())
    return True


# ------------------------------------------------------------------ install
PICK3 = {
    "atm_street": r"\b(atms?|pin|otp|phishing|scam\w*|fraud\w*|debit|password|hack\w*|upi|cvv|identity theft|impersonat\w*)\b",
    "gas_station": r"\b(gas(?:oline)?|petrol|diesel|fuel|oil prices?|pumps?)\b",
    "supermarket": r"\b(grocer\w*|supermarket|food prices?|inflation|milk|eggs|bread|cost of living|vegetables?)\b",
    "airport": r"\b(airlines?|flights?|airports?|travel|planes?|aviation|tourism)\b",
    "exchange": r"\b(ipo|listing|debut|public offering|stock exchange|bell|goes? public|first day)\b",
    "crypto": r"\b(crypto\w*|bitcoin|blockchain|tokens?|nft|web3|digital (?:asset|currency)|ai|artificial intelligence|tech)\b",
    "energy": r"\b(energy|solar|wind|electric\w*|renewable|batter\w+|ev|climate)\b",
    "farm": r"\b(farm\w*|crops?|harvest|wheat|corn|commodit\w+|agricultur\w+|drought)\b",
    "factory": r"\b(factory|factories|manufactur\w+|production|industr\w+|plant|steel|automaker)\b",
    "courthouse": r"\b(tax\w*|irs|court|laws?|regulat\w*|sec|fines?|penalt\w+|compliance|government|policy|rules?)\b",
    "beach": r"\b(retire\w*|pensions?|401|ira|social security|golden years|vacation)\b",
    "home": r"\b(budget\w*|rent|household|family|bills?|subscriptions?|expenses?|emergency fund|kids?|monthly)\b",
    "office": r"\b(salary|salaries|jobs?|workers?|employ\w*|boss|office|resume|layoffs?|career|income|startups?)\b",
    "tracks": r"\b(trains?|rail\w*|tracks?|locomotive|commut\w+|subway|station|schedule)\b",
    "road": r"\b(cars?|taxi|cab|traffic|driv\w+|highway|roads?|trucks?|auto\w*|insurance|vehicles?)\b",
    "mall": r"\b(malls?|shopping|retail\w*|stores?|shops?|consumers?|customers?|black friday|discounts?|sales?|prices?|spending)\b",
    "vault": r"\b(vaults?|banks?|banking|savings?|deposits?|gold|cash|safe|loans?|mortgages?|credit|debt|interest)\b",
    "bridge": r"\b(bridge|canyon|infrastructure|construction|build\w*|projects?|growth|crossing|connect\w*)\b",
    "city": r"\b(stocks?|shares?|wall street|nasdaq|dow|s&p|investors?|traders?|earnings|compan(?:y|ies)|economy|markets?)\b",
    "port": r"\b(ports?|ships?|shipping|cargo|exports?|imports?|tariffs?|trade|supply chain|containers?)\b",
}
FALLBACK3 = ["city", "mall", "office", "vault", "home", "road", "supermarket", "bridge", "exchange", "tracks", "courthouse", "port", "beach", "atm_street"]
GROUND_NAMES = ("grass", "asphalt", "plaza", "sand", "snow", "indoor")


def pick3(sc, raw_place, spec=None):
    if spec:
        return "custom"
    if raw_place in KINDS:
        return raw_place
    blob = " ".join([sc.get("narration", ""), sc.get("caption", "")]).lower()
    scores = {k: len(re.findall(v, blob)) for k, v in PICK3.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] else None


def clean_spec(d):
    if not isinstance(d, dict):
        return None
    g = str(d.get("ground", "")).lower()
    props = [str(p).lower() for p in (d.get("props") or []) if str(p).lower() in PROPSET][:8]
    if g not in GROUND_NAMES or not props:
        return None
    tod = str(d.get("tod", "")).lower()
    return {"ground": g, "props": props, "tod": tod if tod in TOD else None}


def skip_sprite(u):
    s = np.zeros((2, 2, 3), np.uint8).view(u.Sprite)
    s.skip = True
    return s


def draw_words(img, sc, age, dur):
    """Optional word-by-word captions in the centre, bold white with a black outline."""
    from PIL import Image, ImageDraw
    words = (sc.get("narration") or "").split()
    if not words or dur <= 0:
        return
    i = min(len(words) - 1, int(age / dur * len(words)))
    txt = " ".join(words[i:i + 2]).strip(".,!?")
    px = int(H * .05)
    f = _font(px)
    pil = Image.fromarray(np.ascontiguousarray(img[..., ::-1]))
    d = ImageDraw.Draw(pil)
    d.text((W / 2, H * .60), txt.upper(), font=f, fill=(255, 255, 255), anchor="mm", stroke_width=max(2, px // 9), stroke_fill=(0, 0, 0))
    img[:] = np.asarray(pil)[..., ::-1]


def install(g):
    global W, H
    u = sys.modules["studio_upgrade"]
    sb = sys.modules["studio_boost"]
    world = sys.modules.get("studio_world")
    W, H = g["W"], g["H"]
    cfg, log = g["CFG"], g["log"]
    CFGC.update(cfg.setdefault("cinema", {}))
    cfg["cinema"] = CFGC
    GOV["budget"] = float(CFGC.get("render_budget_min", 22)) * 60.0

    def router(sc, seed, w, h):
        if str(sc.get("set", "")).startswith("3d:"):
            return Scene3D(sc, seed, w, h)
        return u.VillageScene(sc, seed, w, h)

    if world is not None:
        world.WorldScene = router

    prev_assign = u.assign_places

    def assign_places(story, raw, episode):
        story = prev_assign(story, raw, episode)
        scenes = story["scenes"]
        n = len(scenes)
        for i, sc in enumerate(scenes):
            rp = str((raw[i] if i < len(raw) else {}).get("place", "")).lower()
            spec = clean_spec((raw[i] if i < len(raw) else {}).get("scene_spec"))
            sc["spec"] = spec
            k = pick3(sc, rp, spec)
            if not k and CFGC.get("mode") == "mostly":
                k = FALLBACK3[(episode + i) % len(FALLBACK3)]
            sc["_3d"] = bool(k)
            if k:
                sc["set"] = "3d:" + k
        need = int(CFGC.get("min3d", 3)) - sum(1 for s in scenes if s["_3d"])
        for i in sorted({0, n // 3, n // 2, (2 * n) // 3}):
            if need <= 0:
                break
            if not scenes[i]["_3d"]:
                scenes[i]["_3d"] = True
                scenes[i]["set"] = "3d:" + FALLBACK3[(episode + i) % len(FALLBACK3)]
                need -= 1
        run, last = 0, None
        for i, sc in enumerate(scenes):  # never the same 3D world three scenes in a row
            if sc["_3d"]:
                run = run + 1 if sc["set"] == last else 1
                if run > 2:
                    alt = [k for k in KINDS if "3d:" + k != last][(episode + i) % (len(KINDS) - 1)]
                    sc["set"], run = "3d:" + alt, 1
                last = sc["set"]
            else:
                last, run = None, 0
        log("  3D worlds: " + ", ".join(str(s["set"]) for s in scenes))
        return story

    u.assign_places = assign_places

    prev_char, prev_comp = sb.character_state, sb.companion_state

    def character_state(sc, k, nf, t, mouth, blink):
        if sc.get("_3d"):
            STATE["frame"] += 1
            return skip_sprite(u), np.zeros((2, 2), np.uint8), W / 2, H * .8, 10, 0.0
        STATE["in3d"] = False
        STATE["frame"] += 1
        return prev_char(sc, k, nf, t, mouth, blink)

    def companion_state(sc, k, nf, t, blink, mouth_lv=0):
        if sc.get("_3d"):
            return skip_sprite(u), np.zeros((2, 2), np.uint8), W / 2, H * .8, 10
        return prev_comp(sc, k, nf, t, blink, mouth_lv)

    sb.character_state, sb.companion_state = character_state, companion_state
    prev_mascot = u.draw_mascot
    u.draw_mascot = lambda img, sc, t: None if sc.get("_3d") else prev_mascot(img, sc, t)
    prev_paste = u.paste

    def paste(img, col, a, cx, fy):
        if getattr(col, "skip", False):
            return
        return prev_paste(img, col, a, cx, fy)

    u.paste = paste
    prev_fg = sb.apply_foreground

    def apply_foreground(cur, fg, uu, t, d):
        return cur if STATE.get("in3d") else prev_fg(cur, fg, uu, t, d)

    sb.apply_foreground = apply_foreground
    prev_ml = sb.mouth_levels

    def mouth_levels(voice_wav, total_frames):
        STATE["mouth"] = prev_ml(voice_wav, total_frames)
        return STATE["mouth"]

    sb.mouth_levels = mouth_levels
    prev_render = g["render"]

    def render_all(*a, **k):
        STATE["frame"] = 0
        return prev_render(*a, **k)

    g["render"] = render_all

    prev_mix = g["make_mix"]

    def make_mix(voice_wav, out_wav, seed, story=None, bounds=None):
        res = prev_mix(voice_wav, out_wav, seed, story, bounds)
        if story is not None and bounds is not None:
            try:
                if not add_audio(out_wav, voice_wav, story, bounds):
                    log("  music / effects skipped: WAV is not 16-bit")
            except Exception as e:  # noqa: BLE001
                log(f"  3D scene sound skipped: {str(e)[:100]}")
        return res

    g["make_mix"] = make_mix
    prev_brief = g["get_brief"]
    names = ", ".join(KINDS)
    PLACE_TEXT = ("- 3D WORLDS: a scene's \"place\" can be any of: " + names + ". Pick the one the narration is about (scams/PINs -> atm_street, salary/jobs -> office, "
                  "budget/bills -> home, food prices -> supermarket, fuel -> gas_station, taxes/law -> courthouse, retirement -> beach, IPO -> exchange, crypto/tech -> crypto, "
                  "energy -> energy, farming -> farm, factories -> factory, trade/oil/ships -> port, stocks/companies -> city, banks/savings/loans -> vault, shops/prices -> mall). "
                  "If NONE fits, invent a world with \"scene_spec\": {\"ground\": grass|asphalt|plaza|sand|snow|indoor, \"props\": up to 8 of " + "|".join(PROPSET) + ", \"tod\": day|sunset|night}. "
                  "Change the place at least every second scene.\n"
                  "- TELL IT AS A STORY: every scene must SHOW something new happening (a train arrives, a vault opens, a crowd rushes in, a car speeds past), "
                  "not just talk. Each scene starts where the last one ended.\n")
    OLD_TEXT = ("- 3D WORLDS: a scene's \"place\" may also be tracks|road|mall|vault|bridge|city|port: tracks for trains, commuting and schedules; road for cars, driving, "
                  "fuel and insurance; mall for shops, prices and consumers; vault for banks, savings, gold and loans; bridge for building, growth and projects; "
                  "city for stocks, companies and investors; port for trade, oil, shipping and tariffs. Use the one the narration is about.\n"
                  "- TELL IT AS A STORY: every scene must SHOW something new happening (a train arrives, a vault opens, a crowd rushes in, a car speeds past), "
                  "not just talk. Each scene starts where the last one ended.\n")

    def get_brief(state):
        b = prev_brief(state)
        b["angle"] = b.get("angle", "") + " " + PLACE_TEXT
        return b

    g["get_brief"] = get_brief
    if CFGC.get("captions"):
        prev_proc = sb._Fx.process

        def process(self, fr, i):
            fr = prev_proc(self, fr, i)
            t = i / g["FPS"]
            si = self._scene(t)
            nxt = self.starts[si + 1] if si + 1 < len(self.starts) else self.starts[si] + 5.0
            draw_words(fr, self.scenes[si], t - self.starts[si], nxt - self.starts[si])
            return fr

        sb._Fx.process = process
    install_story(g, u, sb, world)
    log("studio_cinema installed: 3D worlds, director pass, board templates, single voice, music + effects" + (", word captions" if CFGC.get("captions") else ""))


# ================================================================== STORY PACK, DIRECTOR PASS, BOARD TEMPLATES, MUSIC + SFX
VOICE = "Algieba"
VOICE_FALLBACKS = ["Charon", "Gacrux", "Orus", "Sadaltager"]
VOICE_STYLE = ("Narrate like a thriller-documentary voice that is also a trusted money educator. Low, warm, smooth and controlled, with calm intensity. "
               "Speak slightly slower than normal conversation. Let a short silence hang before every reveal, and let the voice drop and soften on the key line. "
               "Emotional and human, never shouting, never robotic, never a news-anchor tone, never salesy. Facts are steady and clear, the twist is quiet and strong. "
               "Natural breaths. Leave a short pause between paragraphs:")

MOODS = ("tense", "mystery", "sad", "hopeful", "upbeat", "triumphant", "calm")
SFX_NAMES = ["whoosh", "hit", "riser", "coin", "ding", "alarm", "lock", "vault_open", "heartbeat", "camera", "typing", "phone", "cash_register", "glitch", "crowd", "bell"]
EVENT_SFX = {"vault_opens": ("vault_open", 1.0), "crowd_rushes": ("crowd", .3), "bell_rings": ("bell", .6), "scam_call": ("phone", .4), "money_moves": ("coin", .8),
             "alarm": ("alarm", .3), "lock_closes": ("lock", 1.2), "reveal": ("hit", .2), "train_arrives": (None, 0), "car_passes": (None, 0), "none": (None, 0)}
BOARD_TYPES = ("none", "notepad", "callout", "alert", "versus", "candles")

STORY_RULES = (
    "\nCHANNEL RULES (mandatory, they protect the channel):\n"
    "- ONE narrator only: $hero, an animated storyteller, never an expert or adviser. Set \"speaker\":\"haru\" in EVERY scene. No dialogue and no second voice; "
    "a friend may stand on screen but never speaks. Never tell anyone what to buy, sell or invest in.\n"
    "- VOICE: thriller documentary with a money-educator heart. Calm, low, smooth, controlled intensity. Short sentences, one idea each. Use '...' for a beat before a reveal. "
    "Emotional and human, never shouting, no fear-bait, no fake urgency, no shock-clickbait.\n"
    "- FACTS: for real events use ONLY the supplied facts and source article; name the source once; never invent figures, dates or quotes. "
    "Anything imagined starts with 'imagine'. Put one ORIGINAL insight beat in (a comparison, a simple calculation with round imagined numbers, or what the headline does not tell you).\n"
    "- COVER THE CORE OF THE NEWS: who did what, when, how much (only if supplied), why, who is affected, what is still unknown, what to check next. Every scene must touch the news.\n"
    "- STORY ENGINE: every scene is one VISUAL BEAT. Say what the viewer SEES (a train arrives, a vault opens, a crowd rushes in), then what it means. "
    "Each scene starts where the last ended. Cut filler; never repeat a point.\n"
    "- WORLDS: every scene gets a \"place\" (a 3D world). Change place at least every second scene. If nothing fits, invent one with \"scene_spec\".\n"
    "- Also give each scene a \"tag\": 2 to 3 words in ALL CAPS, max 16 characters, shown on a sign inside the 3D world (for example HIDDEN FEES).\n"
    "- Camera, acting, boards and sound are decided by the director afterwards, so keep the narration clean: no stage directions inside it.\n"
)

STORY_SPINES = [
    ("THRILLER",
     "STORY SPINE for about $seconds seconds (finish the whole explanation inside this time):\n"
     "  0-6%: HOOK, the single most surprising supplied fact in under 12 words, then a question the viewer cannot ignore.\n"
     "  6-20%: THE SETUP, what happened in plain words (who, what, when), source named once.\n"
     "  20-32%: THE STAKES, who is affected and what it can mean in real life, with one imagined everyday example in round numbers.\n"
     "  32-38%: THE TURN, 'But here is what the headline leaves out...' (this is also the re-hook).\n"
     "  38-62%: HOW IT WORKS, three visual steps, one scene each, each with a small surprise.\n"
     "  62-76%: THE ORIGINAL INSIGHT, the comparison or calculation nobody showed.\n"
     "  76-92%: WHAT TO CHECK, exactly two concrete checks and where to find them (official site, statement, filing).\n"
     "  92-100%: PAYOFF, one calm line that answers the hook, then a quiet closing question."),
    ("CASEFILE",
     "STORY SPINE for about $seconds seconds, told like a calm detective case file:\n"
     "  0-6%: HOOK, the strangest detail of the case.\n  6-18%: THE CASE, the facts as evidence, source named once.\n"
     "  18-50%: THREE CLUES, each clue is one scene in a different place, each explained simply.\n"
     "  50-62%: THE TWIST, what changes when you connect the clues (original insight).\n"
     "  62-80%: WHAT THIS MEANS for an ordinary person, one imagined example.\n  80-94%: TWO THINGS TO CHECK and where.\n  94-100%: CASE CLOSED line, callback to the hook."),
    ("COUNTDOWN",
     "STORY SPINE for about $seconds seconds, as a countdown of five things:\n"
     "  0-6%: HOOK with the number five and the biggest fact.\n  6-14%: THE NEWS in plain words, source named once.\n"
     "  14-80%: FIVE POINTS counting down, one or two scenes each, every point tied to the news, point three carries the original insight.\n"
     "  80-94%: THE ONE CHECK that matters most.\n  94-100%: PAYOFF and a quiet closing question."),
]


# ------------------------------------------------------------------ board templates (only where they help)
def _card_base(w, h, c0, c1):
    g = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    return np.clip(np.array(c0, np.float32) * (1 - g) + np.array(c1, np.float32) * g, 0, 255).astype(np.uint8) * np.ones((1, w, 1), np.uint8)


def _txt_fit(img, s, cx, cy, px, col, maxw, stroke=0, scol=(0, 0, 0)):
    from PIL import Image, ImageDraw
    f = _font(px)
    d0 = ImageDraw.Draw(Image.new("L", (4, 4)))
    tw = d0.textlength(s, font=f)
    if tw > maxw:
        px = px * maxw / tw
        f = _font(px)
        tw = maxw
    x0, y0 = int(cx - tw / 2 - 12), int(cy - px)
    x1, y1 = int(cx + tw / 2 + 12), int(cy + px)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(img.shape[1], x1), min(img.shape[0], y1)
    if x1 <= x0 or y1 <= y0:
        return
    roi = Image.fromarray(np.ascontiguousarray(img[y0:y1, x0:x1][..., ::-1]))
    ImageDraw.Draw(roi).text((cx - x0, cy - y0), s, font=f, fill=tuple(col[::-1]), anchor="mm", stroke_width=stroke, stroke_fill=tuple(scol[::-1]))
    img[y0:y1, x0:x1] = np.asarray(roi)[..., ::-1]


def _card(b, t, w, h):
    k = h / 256.0
    typ = b.get("type")
    if typ == "callout":
        c = _card_base(w, h, (52, 34, 28), (98, 52, 64))
        cv2.rectangle(c, (int(8 * k), int(8 * k)), (w - int(9 * k), h - int(9 * k)), (80, 200, 250), max(2, int(4 * k)), cv2.LINE_AA)
        _txt_fit(c, str(b.get("label", "")).upper(), w / 2, h * .17, h * .105, (80, 200, 250), w * .86)
        pulse = 1 + .025 * math.sin(t * 5)
        _txt_fit(c, str(b.get("big", "")), w / 2, h * .54, h * .40 * pulse, (255, 255, 255), w * .84, stroke=max(2, int(h * .012)), scol=(30, 20, 20))
        if b.get("sub"):
            _txt_fit(c, str(b["sub"]), w / 2, h * .87, h * .085, (225, 215, 235), w * .86)
        return c
    if typ == "alert":
        c = np.full((h, w, 3), (46, 50, 214), np.uint8)
        band = int(h * .13)
        for y0 in (0, h - band):
            strip = np.full((band, w, 3), (30, 210, 250), np.uint8)
            for x in range(-band, w, int(band * 1.6)):
                cv2.fillPoly(strip, [np.array([(x, band), (x + band * .8, band), (x + band * 1.5, 0), (x + band * .7, 0)], np.int32)], (30, 30, 30), cv2.LINE_AA)
            c[y0:y0 + band] = strip
        tri = np.array([(w * .09, h * .66), (w * .17, h * .30), (w * .25, h * .66)], np.int32)
        cv2.fillPoly(c, [tri], (30, 210, 250), cv2.LINE_AA)
        _txt_fit(c, "!", w * .17, h * .55, h * .30, (30, 30, 30), w * .1)
        _txt_fit(c, str(b.get("text", "")).upper(), w * .62, h * (.42 if b.get("sub") else .52), h * .24, (255, 255, 255), w * .66, stroke=max(2, int(h * .008)), scol=(20, 20, 120))
        if b.get("sub"):
            _txt_fit(c, str(b["sub"]), w * .62, h * .70, h * .11, (235, 235, 255), w * .66)
        return c
    c = np.zeros((h, w, 3), np.uint8)  # versus
    half = w // 2
    c[:, :half] = _card_base(half, h, (140, 90, 40), (190, 130, 60))
    c[:, half:] = _card_base(w - half, h, (50, 110, 220), (70, 150, 245))
    for side, key, cx in ((0, "left", w * .25), (1, "right", w * .75)):
        d = b.get(key) or {}
        _txt_fit(c, str(d.get("title", "")).upper(), cx, h * .30, h * .20, (255, 255, 255), w * .42, stroke=max(2, int(h * .008)), scol=(40, 30, 30))
        lines = str(d.get("line", "")).split()
        half_n = (len(lines) + 1) // 2
        _txt_fit(c, " ".join(lines[:half_n]), cx, h * .60, h * .11, (255, 255, 255), w * .44)
        _txt_fit(c, " ".join(lines[half_n:]), cx, h * .76, h * .11, (255, 255, 255), w * .44)
    cv2.circle(c, (half, h // 2), int(h * .17), (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(c, (half, h // 2), int(h * .17), (40, 40, 60), max(2, int(5 * k)), cv2.LINE_AA)
    _txt_fit(c, "VS", half, h // 2, h * .17, (40, 40, 60), h * .30)
    return c


def _present(img, card, t, shake=0.0):
    """Slide-in, soft shadow and a little tilt, like the notepad."""
    k = K()
    h, w = card.shape[:2]
    pop = 1 - (1 - min(1.0, t / .45)) ** 3
    pad = int(26 * k)
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (0, 0), (w - 1, h - 1), 255, -1)
    m = cv2.GaussianBlur(m, (0, 0), 1.0)
    big = np.zeros((h + 2 * pad, w + 2 * pad, 3), np.uint8)
    am = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
    big[pad:pad + h, pad:pad + w] = card
    am[pad:pad + h, pad:pad + w] = m
    Mx = cv2.getRotationMatrix2D(((w + 2 * pad) / 2, (h + 2 * pad) / 2), 1.1, 1.0)
    big = cv2.warpAffine(big, Mx, (w + 2 * pad, h + 2 * pad), flags=cv2.INTER_LINEAR)
    am = cv2.warpAffine(am, Mx, (w + 2 * pad, h + 2 * pad), flags=cv2.INTER_LINEAR)
    sh = cv2.GaussianBlur(np.roll(np.roll(am, int(8 * k), 0), int(5 * k), 1), (0, 0), 9 * k).astype(np.float32) / 255 * .4
    x = int((W - (w + 2 * pad)) / 2 + shake)
    y = int(H * BOARD_TOP_) - pad + int((1 - pop) * -50 * k)
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w + 2 * pad), min(H, y + h + 2 * pad)
    if x1 <= x0 or y1 <= y0:
        return
    sl = (slice(y0 - y, y1 - y), slice(x0 - x, x1 - x))
    roi = img[y0:y1, x0:x1].astype(np.float32) * (1 - sh[sl])[..., None]
    al = (am[sl].astype(np.float32) / 255 * pop)[..., None]
    img[y0:y1, x0:x1] = np.clip(roi * (1 - al) + big[sl].astype(np.float32) * al, 0, 255).astype(np.uint8)


BOARD_TOP_, BOARD_BOT_ = 0.145, 0.345


def draw_board2(img, sc, t, orig=None):
    b = sc.get("board") or {}
    if not b or (sc.get("_hook") and t < 3.7):
        return
    if b.get("type") in ("notepad", "candles"):
        return orig(img, sc, t)
    w, h = int(W * .88), int((BOARD_BOT_ - BOARD_TOP_) * H)
    shake = 4 * K() * math.sin(t * 46) * max(0.0, 1 - t / .7) if b.get("type") == "alert" else 0.0
    _present(img, _card(b, t, w, h), t, shake)


def _nums_ok(txt, facts):
    known = set(re.findall(r"\d+(?:\.\d+)?", facts.replace(",", "")))
    return set(re.findall(r"\d+(?:\.\d+)?", str(txt).replace(",", ""))) <= known


def decide_boards(story, raw, facts, orig_boards):
    """Boards only where they help: at most ~28% of the scenes, never two in a row, never decoration."""
    scenes = story["scenes"]
    n = len(scenes)
    cap = max(3, round(n * .28))
    used, last = 0, -9
    have_types = any(isinstance(r.get("board"), dict) and str(r["board"].get("type", "")).lower() in BOARD_TYPES[1:] for r in raw)
    for i, sc in enumerate(scenes):
        rs = raw[i] if i < len(raw) else {}
        b = rs.get("board") if isinstance(rs.get("board"), dict) else {}
        typ = str(b.get("type", "")).lower()
        text = sc.get("narration") or ""
        if not have_types:  # the director gave nothing: light automatic fallback
            if re.search(r"\b(check|steps?|first|second|third|two things|three things)\b", text, re.I) and used < 2:
                typ = "notepad"
            elif re.search(r"\b\d[\d,.]*\s?(%|percent|dollars|million|billion|times)\b", text, re.I) and used < 3:
                typ = "callout"
        cand = None
        if typ == "candles" and (orig_boards[i] or {}).get("type") == "candles":
            cand = orig_boards[i]
        elif typ == "notepad":
            ob = orig_boards[i] or {}
            items = [str(x)[:30] for x in (b.get("items") or ob.get("items") or []) if str(x).strip()][:3]
            head = str(b.get("head") or ob.get("head") or "")[:58]
            if len(items) >= 2 and head and _nums_ok(head + " ".join(items), facts):
                cand = {"type": "notepad", "head": head, "items": items}
        elif typ == "callout":
            big = str(b.get("big", "")).strip()[:14]
            if not big and have_types is False:
                m = re.search(r"\d[\d,.]*\s?(%|percent|dollars|million|billion|times)?", text, re.I)
                big = m.group(0).strip()[:14] if m else ""
            if big and _nums_ok(big, facts):
                cand = {"type": "callout", "big": big, "label": str(b.get("label") or b.get("head") or "THE NUMBER")[:34], "sub": str(b.get("sub", ""))[:46]}
        elif typ == "alert":
            tx = str(b.get("text") or b.get("head") or "")[:40]
            if tx and _nums_ok(tx, facts):
                cand = {"type": "alert", "text": tx, "sub": str(b.get("sub", ""))[:46]}
        elif typ == "versus":
            L, R = b.get("left") or {}, b.get("right") or {}
            if L.get("title") and R.get("title") and _nums_ok(str(L) + str(R), facts):
                cand = {"type": "versus", "left": {"title": str(L["title"])[:14], "line": str(L.get("line", ""))[:34]},
                        "right": {"title": str(R["title"])[:14], "line": str(R.get("line", ""))[:34]}}
        if cand and used < cap and i - last > 1:
            sc["board"] = cand
            used += 1
            last = i
        else:
            sc["board"] = None
    return story


def K():
    return H / 1280.0


# ------------------------------------------------------------------ director pass (Gemini does the directing)
DIRECTOR_PROMPT = """You are the DIRECTOR of a 3D animated finance-awareness YouTube Short. The writer already wrote the narration. Do NOT rewrite it.
For every scene decide how to film it, so the picture tells the story and the camera, acting, sound and graphics all support the words.

TOPIC: {topic}
SUPPLIED FACTS (the only facts that may appear on screen): {facts}

SCENES (index | seconds | narration):
{scenes}

PLACES you may use: {places}.
If none fits a scene, give "scene_spec": {{"ground": one of {grounds}, "props": up to 8 of {props}, "tod": "day"|"sunset"|"night"}} instead of a place.
Change the place at least every second scene; use at least four different places in the video.

Return ONLY JSON: {{"scenes": [ ...exactly {n} items, in order... ]}}. Each item:
{{"place": "...", "scene_spec": null, "tag": "2-3 WORDS ALL CAPS max 16 chars, a sign inside the world",
 "mood": one of {moods},
 "shot": "wide"|"medium"|"closeup"|"board",
 "act": {{"emotion": one of {emotions}, "gesture": one of {gestures}, "look": "viewer"|"board"|"friend", "friend_emotion": ..., "friend_gesture": ..., "action": one of {actions}}},
 "board": {{"type": "none"|"notepad"|"callout"|"alert"|"versus"|"candles", ...fields below...}},
 "event": one of {events},
 "sfx": [{{"name": one of {sfx}, "at": seconds from scene start}}]}}

BOARD RULES (important): most scenes have NO board. Use a board in at most {cap} scenes, never two in a row, only when it really helps the viewer:
 notepad  = a checklist of 2-3 things to check: {{"type":"notepad","head":"max 55 chars","items":["max 28 chars", ...]}}
 callout  = ONE big number or word taken from the facts: {{"type":"callout","big":"max 12 chars","label":"max 30 chars","sub":"optional"}}
 alert    = a warning stamp: {{"type":"alert","text":"max 36 chars","sub":"optional"}}
 versus   = two options compared: {{"type":"versus","left":{{"title":"max 12","line":"max 30"}},"right":{{"title":"max 12","line":"max 30"}}}}
 candles  = a share price move, at most once: {{"type":"candles","company":"name exactly as in the facts","ticker":"US symbol","trend":"up"|"down"|"flat"}}
Never put a number on a board that is not in the facts.
ACTING: the acting must match the words (count for listed points, point for a number, stop for a warning, never smile at bad news). The narrator is the only voice.
SHOTS: closeup for emotion, board when a board is shown, wide to show the place. SFX: 0-2 per scene, only when something happens (a vault opens, a phone rings, coins move, an alarm). Scene 1 is the hook: end it with a "hit" sfx.
"""


def director_pass(g, story, brief, facts_text):
    """Second Gemini call that directs every scene. Returns a list of raw dicts (same shape the builders read), or [] on any failure."""
    try:
        from google.genai import types
    except Exception:  # noqa: BLE001
        return []
    import studio_upgrade as u
    scenes = story["scenes"]
    n = len(scenes)
    wps = float(g["CFG"].get("words_per_second", {}).get("en", 2.4))
    lines = "\n".join(f"{i} | {max(2.0, len(str(s.get('narration', '')).split()) / wps):.1f}s | {s.get('narration', '')}" for i, s in enumerate(scenes))
    prompt = DIRECTOR_PROMPT.format(topic=brief.get("topic", ""), facts=" ".join(str(f) for f in brief.get("facts", []))[:2500], scenes=lines, places=", ".join(KINDS),
                                    grounds="|".join(GROUND_NAMES), props="|".join(PROPSET), moods="|".join(MOODS), emotions="|".join(u.EMOTIONS if hasattr(u, "EMOTIONS") else []),
                                    gestures="|".join(u.GESTURES), actions="|".join(u.ACTIONS), events="|".join(EVENT_SFX), sfx="|".join(SFX_NAMES), n=n, cap=max(3, round(n * .28)))
    for model in g["CFG"]["models"]["text"]:
        try:
            r = g["retry"](lambda: g["gemini"]().models.generate_content(model=model, contents=prompt,
                                                                          config=types.GenerateContentConfig(response_mime_type="application/json", temperature=.55)))
            d = g["parse_json"](r.text)
            arr = d.get("scenes") if isinstance(d, dict) else d
            if isinstance(arr, list) and len(arr) >= max(3, n - 2):
                arr = (arr + [{}] * n)[:n]
                g["log"](f"  director pass done with {model}: {sum(1 for a in arr if isinstance(a.get('board'), dict) and str(a['board'].get('type', 'none')).lower() != 'none')} boards")
                return [a if isinstance(a, dict) else {} for a in arr]
        except Exception as e:  # noqa: BLE001
            g["log"](f"  director pass {model} failed: {str(e)[:120]}")
    return []


def apply_director(story, raw):
    for i, sc in enumerate(story["scenes"]):
        d = raw[i] if i < len(raw) else {}
        tag = re.sub(r"[^A-Z0-9 !?$%&'-]", "", str(d.get("tag", "")).upper()).strip()[:16]
        if tag:
            sc["tag"] = tag
        if str(d.get("mood", "")).lower() in MOODS:
            sc["music"] = str(d["mood"]).lower()
        cues = []
        for c in d.get("sfx") or []:
            try:
                nm, at = str(c.get("name", "")).lower(), float(c.get("at", 0))
            except Exception:  # noqa: BLE001
                continue
            if nm in SFX_NAMES:
                cues.append((nm, max(0.0, min(at, 12.0))))
        ev = EVENT_SFX.get(str(d.get("event", "none")).lower(), (None, 0))
        if ev[0] and not any(c[0] == ev[0] for c in cues):
            cues.append((ev[0], ev[1]))
        sc["sfx_cues"] = cues[:3]
    return story


# ------------------------------------------------------------------ music + sound effects (numpy synthesis, ducked under the voice)
def _midi(n):
    return 440.0 * 2 ** ((n - 69) / 12.0)


CHORDS = [(45, 48, 52), (41, 45, 48), (48, 52, 55), (43, 47, 50)]  # Am F C G
INTENSITY = {"tense": .95, "mystery": .75, "sad": .5, "hopeful": .65, "upbeat": .75, "triumphant": .9, "calm": .5}


def _env_ad(n, a, d):
    t = np.arange(n, dtype=np.float32)
    e = np.minimum(1, t / max(1, a)) * np.exp(-t / max(1, d))
    return e.astype(np.float32)


def sfx_array(name, sr, rng):
    def tone(f, d, dec=6.0, vib=0.0):
        n = int(d * sr)
        t = np.arange(n) / sr
        return (np.sin(2 * np.pi * f * t + vib * np.sin(2 * np.pi * 6 * t)) * np.exp(-t * dec)).astype(np.float32)

    def noise(d):
        return rng.normal(0, 1, int(d * sr)).astype(np.float32)

    if name == "whoosh":
        n = noise(.55)
        return _lp(n, 1600, sr) * np.hanning(len(n)).astype(np.float32) * 1.4
    if name == "hit":
        t = np.arange(int(1.4 * sr)) / sr
        boom = np.sin(2 * np.pi * (70 - 38 * np.minimum(t, .4) / .4) * t) * np.exp(-t * 3.2)
        return (boom * 1.4 + _lp(noise(1.4), 600, sr) * np.exp(-t * 5)).astype(np.float32)
    if name == "riser":
        n = noise(2.2)
        sw = _lp(n, 1500, sr) * np.linspace(0, 1, len(n)) ** 2
        return sw.astype(np.float32) * 2.0
    if name == "coin":
        return (tone(2700, .35, 9) + tone(3900, .35, 11) * .6)
    if name == "ding":
        return tone(1320, .9, 4) + tone(1980, .9, 6) * .4
    if name == "bell":
        return tone(660, 1.6, 2.2) + tone(990, 1.6, 3) * .6 + tone(1650, 1.6, 4) * .3
    if name == "alarm":
        one = np.concatenate([tone(880, .18, 1.5), tone(660, .18, 1.5)])
        return np.tile(one, 3)
    if name == "lock":
        return np.concatenate([_lp(noise(.03), 4000, sr), np.zeros(int(.12 * sr), np.float32), tone(180, .3, 14) * 1.5 + _lp(noise(.3), 900, sr) * np.exp(-np.linspace(0, 12, int(.3 * sr)))])
    if name == "vault_open":
        t = np.arange(int(2.6 * sr)) / sr
        grind = _lp(noise(2.6), 500, sr) * (np.sin(2 * np.pi * 8 * t) > -.4) * np.minimum(1, t / .3)
        thud = tone(60, 1.0, 3.5)
        out = grind * 1.2
        out[int(1.5 * sr):int(1.5 * sr) + len(thud)] += thud[:len(out) - int(1.5 * sr)] * 1.6
        return out.astype(np.float32)
    if name == "heartbeat":
        one = tone(55, .22, 14) * 1.5
        z = np.zeros(int(.8 * sr), np.float32)
        z[:len(one)] += one
        z[int(.22 * sr):int(.22 * sr) + len(one)] += one * .7
        return np.tile(z, 2)
    if name == "camera":
        return np.concatenate([_lp(noise(.02), 6000, sr), np.zeros(int(.04 * sr), np.float32), _lp(noise(.03), 3000, sr) * .8])
    if name == "typing":
        out = np.zeros(int(1.2 * sr), np.float32)
        for i in range(14):
            k = int(rng.uniform(.03, 1.1) * sr)
            c = _lp(noise(.02), 5000, sr) * 1.1
            out[k:k + len(c)] += c[:len(out) - k]
        return out
    if name == "phone":
        t = np.arange(int(1.6 * sr)) / sr
        ring = (np.sin(2 * np.pi * 440 * t) + np.sin(2 * np.pi * 480 * t)) * ((t % .8) < .4)
        return (ring * .5).astype(np.float32)
    if name == "cash_register":
        return np.concatenate([_lp(noise(.05), 3000, sr), np.zeros(int(.08 * sr), np.float32), tone(1760, .8, 4) + tone(2349, .8, 5) * .5])
    if name == "glitch":
        out = np.zeros(int(.5 * sr), np.float32)
        for _ in range(6):
            k = int(rng.uniform(0, .4) * sr)
            seg = np.sign(np.sin(2 * np.pi * rng.uniform(200, 2000) * np.arange(int(.04 * sr)) / sr)).astype(np.float32) * .5
            out[k:k + len(seg)] += seg[:len(out) - k]
        return out
    if name == "crowd":
        n = noise(1.8)
        return _lp(n, 1800, sr) * np.hanning(len(n)).astype(np.float32) * 1.3
    return tone(800, .2, 10)


def score_track(story, bounds, n, sr, rng):
    """Cinematic bed: pads and arpeggios for calm moods, pulse + heartbeat kick for tension, hits at mood changes, a resolved ending."""
    out = np.zeros(n, np.float32)
    total = n / sr
    bpm = 84.0
    beat = 60 / bpm
    bar = beat * 4

    def add(at, sig, vol=1.0):
        i = int(at * sr)
        if i < 0 or i >= n:
            return
        m = min(len(sig), n - i)
        out[i:i + m] += sig[:m] * vol

    def mood_at(t):
        for sc, (a, b) in zip(story["scenes"], bounds):
            if a <= t < b:
                return sc.get("music") if sc.get("music") in MOODS else "calm"
        return "calm"

    def pad(notes, d, vol):
        t = np.arange(int(d * sr)) / sr
        sig = np.zeros_like(t)
        for nt in notes:
            f = _midi(nt + 12)
            sig += np.sin(2 * np.pi * f * t) + .6 * np.sin(2 * np.pi * f * 1.004 * t) + .25 * np.sin(2 * np.pi * f * 2 * t)
        env = np.minimum(1, t / (d * .35)) * np.minimum(1, (d - t) / (d * .3))
        return (sig * env * vol / max(1, len(notes))).astype(np.float32)

    for b in range(int(total / bar) + 1):
        t0 = b * bar
        mood = mood_at(t0)
        inten = INTENSITY[mood]
        ch = CHORDS[b % 4]
        add(t0, pad(ch, bar * 1.05, .20 * (1.2 if mood in ("tense", "mystery") else 1.0)))
        root = _midi(ch[0] - 12)
        if mood in ("tense", "mystery", "triumphant", "upbeat"):
            for k in range(8):  # pulsing low synth on eighth notes
                tt = np.arange(int(beat / 2 * .9 * sr)) / sr
                s = np.sign(np.sin(2 * np.pi * root * tt)) * .5 + np.sin(2 * np.pi * root * tt)
                add(t0 + k * beat / 2, _lp(s.astype(np.float32), 420, sr) * np.exp(-tt * 5).astype(np.float32), .30 * inten)
        if mood in ("tense", "triumphant", "upbeat"):
            for k in range(4):
                tt = np.arange(int(.28 * sr)) / sr
                kick = np.sin(2 * np.pi * (46 + 90 * np.exp(-tt * 28)) * tt) * np.exp(-tt * 9)
                add(t0 + k * beat, kick.astype(np.float32), .55 * inten * (1 if mood == "tense" else .6))
        if mood in ("upbeat", "triumphant"):
            for k in range(8):
                h = _lp(rng.normal(0, 1, int(.04 * sr)).astype(np.float32), 9000, sr)
                add(t0 + k * beat / 2 + beat / 4, np.diff(h, prepend=0) * np.exp(-np.linspace(0, 7, len(h))).astype(np.float32), .22)
        if mood in ("hopeful", "calm", "upbeat", "sad"):
            for k in range(8):
                nt = ch[k % 3] + 12 + (12 if k % 4 == 3 else 0)
                tt = np.arange(int(.5 * sr)) / sr
                pl = (np.sin(2 * np.pi * _midi(nt) * tt) + .3 * np.sin(2 * np.pi * _midi(nt) * 2 * tt)) * np.exp(-tt * 7)
                add(t0 + k * beat / 2, pl.astype(np.float32), .16 * inten * (.6 if mood == "sad" else 1))
    prev = None
    for sc, (a, b) in zip(story["scenes"], bounds):  # impact where the mood changes into tension / triumph
        mood = sc.get("music") if sc.get("music") in MOODS else "calm"
        if prev is not None and mood != prev and mood in ("tense", "triumphant", "mystery"):
            add(a - .02, sfx_array("hit", sr, rng), .50)
        if prev is not None and mood != prev and mood in ("tense", "mystery") and b - a > 3.0:
            add(max(0, a - 1.4), sfx_array("riser", sr, rng)[:int(1.4 * sr)], .35)
        prev = mood
    add(0.0, sfx_array("hit", sr, rng), .55)  # opening hit
    if bounds:
        last = bounds[-1][0]
        add(last, pad((45, 52, 57, 64), min(4.0, total - last), .26))
        add(last + .1, sfx_array("bell", sr, rng), .16)
    return out


def duck_curve(voice_wav, n, sr):
    """1 when the voice is silent, ~0.3 under the voice."""
    try:
        with wave.open(str(voice_wav), "rb") as w:
            if w.getsampwidth() != 2:
                return None
            vsr, ch = w.getframerate(), w.getnchannels()
            v = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32).reshape(-1, ch).mean(1) / 32768.0
        env = _lp(np.abs(v), 7, vsr)
        env = env / (np.percentile(env, 92) + 1e-6)
        env = np.clip(env, 0, 1)
        env = _lp(np.maximum(env, np.concatenate([[0], env[:-1]]) * .0), 5, vsr)
        idx = np.minimum((np.arange(n) * vsr / sr).astype(int), len(env) - 1)
        return (1 - .70 * np.clip(env[idx] * 1.15, 0, 1)).astype(np.float32)
    except Exception:  # noqa: BLE001
        return None


def add_audio(out_wav, voice_wav, story, bounds):
    """Adds the score, 3D-world ambience and every sound-effect cue to the finished mix, ducked under the narrator."""
    with wave.open(str(out_wav), "rb") as w:
        pr = w.getparams()
        if pr.sampwidth != 2:
            return False
        data = np.frombuffer(w.readframes(pr.nframes), "<i2").astype(np.float32).reshape(-1, pr.nchannels) / 32768.0
    sr, n = pr.framerate, len(data)
    rng = np.random.default_rng(11)
    duck = duck_curve(voice_wav, n, sr) if voice_wav else None
    music = score_track(story, bounds, n, sr, rng) * float(CFGC.get("music_volume", .55))
    amb = np.zeros(n, np.float32)
    sfx = np.zeros(n, np.float32)
    for sc, (a, b) in zip(story["scenes"], bounds):
        i0, i1 = int(a * sr), min(n, int(b * sr))
        if i1 <= i0 + sr // 2:
            continue
        if sc.get("_3d"):
            s = scene_sound(str(sc["set"])[3:], (i1 - i0) / sr, sr, SHOT_LEN, rng)
            fade = np.minimum(1, np.minimum(np.arange(len(s)), np.arange(len(s))[::-1]) / (.25 * sr)).astype(np.float32)
            amb[i0:i0 + len(s)] += (s * fade)[:i1 - i0] * 2.2
        cues = list(sc.get("sfx_cues") or [])
        if sc.get("board"):
            cues.append(("ding", 3.9 if sc.get("_hook") else .35))
        for nm, at in cues:
            sig = sfx_array(nm, sr, rng)
            j = int((a + at) * sr)
            if 0 <= j < n:
                m = min(len(sig), n - j)
                sfx[j:j + m] += sig[:m] * float(CFGC.get("sfx_volume", .5))
    bed = music + amb
    if duck is not None:
        bed = bed * duck
        sfx = sfx * (.55 + .45 * duck)
    mix = np.tanh((data[:, 0] + bed + sfx) * 1.0)
    data = np.repeat(mix[:, None], pr.nchannels, axis=1) if pr.nchannels > 1 else mix[:, None]
    with wave.open(str(out_wav), "wb") as w:
        w.setparams(pr)
        w.writeframes((np.clip(data, -.98, .98) * 32767).astype("<i2").tobytes())
    return True


# ------------------------------------------------------------------ 3D tag signs + broader use of the GitHub model packs
TAGGED = {"tracks": -3.5, "road": -3.5, "bridge": 0.0, "port": 0.0, "gas_station": 0.0, "airport": 0.0, "factory": 0.0, "beach": 0.0, "energy": 0.0,
          "farm": 0.0, "custom": 0.0, "courthouse": 0.0}
SMALLS = ["building-small-a", "building-small-b", "building-small-c", "building-small-d", "building-garage"]
USED_PACKS: set = set()


def _tagsign(self, m):
    """A sign standing in the 3D world with the scene's 2-3 word tag (for example HIDDEN FEES)."""
    if self.kind not in TAGGED or not self.text:
        return
    cx, cz = self.stage_c
    x = cx + TAGGED[self.kind]
    z = cz + 15.0
    for sx in (-4.6, 4.6):
        m.box(x + sx, 0, z, .26, 5.4, .26, (70, 70, 78))
    m.quad([(x - 4.7, 5.0, z - .16), (x + 4.7, 5.0, z - .16), (x + 4.7, 8.0, z - .16), (x - 4.7, 8.0, z - .16)], (255, 255, 255), (0, 0, -1), True, True,
           sign_tex(self.text, (80, 44, 150), (255, 255, 255), 640, 190, border=(80, 210, 250)))
    m.box(x, 4.95, z, 9.6, .16, .3, (60, 60, 68))


def _dress(self, m):
    """Mixes the Kenney city / racing kits (downloaded from GitHub) into the procedural worlds."""
    k, r = self.kind, self.rng
    ok = False
    if k in ("road", "atm_street"):
        for i in range(6):
            for sx in (-1, 1):
                ok |= place_model(m, "city", r.choice(SMALLS), sx * (27 + 3 * (i % 2)), 6 + i * 15, 5.2, math.pi / 2 * (-sx))
        for i, x in enumerate((-12.5, 13.5)):
            ok |= place_model(m, "city", "grass-trees-tall", x, 30 + i * 18, 4.0, i)
    elif k == "gas_station":
        ok |= place_model(m, "racing", "vehicle-truck-yellow", 6.5, 13, 1.9, math.pi * .5)
        ok |= place_model(m, "racing", "vehicle-truck-red", 12, 5, 1.9, math.pi * .5)
        for i, x in enumerate((-16, 16)):
            ok |= place_model(m, "city", "grass-trees-tall", x, 12 + i * 8, 4.0, i)
    elif k in ("exchange", "courthouse"):
        z = 4 if k == "exchange" else 2
        ok |= place_model(m, "city", "pavement-fountain", -9.5, z + 2, 3.6, 0)
        for i, x in enumerate((-17, 17, -21, 21)):
            ok |= place_model(m, "city", "grass-trees-tall", x, z + 3 + i * 3, 4.0, i)
    elif k == "farm":
        ok |= place_model(m, "racing", "vehicle-truck-green", 8, 6, 2.0, math.pi * .3)
        ok |= place_model(m, "city", "grass-trees-tall", -14, 10, 4.0, 0)
    elif k == "factory":
        ok |= place_model(m, "racing", "vehicle-truck-purple", -9, 3, 2.0, math.pi * .5)
        ok |= place_model(m, "racing", "vehicle-truck-red", 13, 24, 2.0, math.pi)
    if ok:
        USED_PACKS.add(k)
    self.models_used = bool(getattr(self, "models_used", False) or ok)


Env3D._tagsign = _tagsign
Env3D._dress = _dress


def install_story(g, u, sb, world):
    """Story pack, single thriller-documentary voice, Gemini director pass, conditional boards, own music, credits."""
    cfg, log = g["CFG"], g["log"]
    u.NEWS_RULES = STORY_RULES
    u.DIRECT_RULES = ""
    if world is not None:
        world.COMMON = STORY_RULES
        world.SPINES[:] = STORY_SPINES
    voice = CFGC.get("voice", VOICE)
    u.MALE_VOICES[:] = [voice]
    cfg.setdefault("voices", {})["en"] = voice
    cfg.setdefault("voice_candidates", {})["en"] = list(CFGC.get("voice_fallbacks", VOICE_FALLBACKS))
    if not CFGC.get("keep_tts_style"):
        cfg.setdefault("tts_style", {})["en"] = VOICE_STYLE
    if CFGC.get("music_mode", "own") == "own":
        mu = cfg.setdefault("music", {})
        mu["volume"] = 0.0
        mu["sfx"] = False
    prev_clean = g["clean_story"]

    def clean_story(d):
        story = prev_clean(d)
        raw = [x for x in (d.get("scenes") or []) if str(x.get("narration", "")).strip()]
        for i, sc in enumerate(story["scenes"]):
            sc["speaker"] = "haru"  # one narrator
            rs = raw[i] if i < len(raw) else {}
            tag = re.sub(r"[^A-Z0-9 !?$%&'-]", "", str(rs.get("tag", "")).upper()).strip()[:16]
            if tag:
                sc["tag"] = tag
        return story

    g["clean_story"] = clean_story
    orig_draw = u.draw_board
    orig_build = u.build_boards

    def build_boards(story, raw, facts):
        story = orig_build(story, raw, facts)
        ob = [sc.get("board") for sc in story["scenes"]]
        return decide_boards(story, raw, facts, ob)

    u.build_boards = build_boards
    u.draw_board = lambda img, sc, t: draw_board2(img, sc, t, orig=orig_draw)
    prev_make = g["make_story"]

    def make_story(lang, brief, used_titles):
        story = prev_make(lang, brief, used_titles)
        for sc in story["scenes"]:
            sc["speaker"] = "haru"
        if CFGC.get("director", True):
            try:
                facts_text = " ".join([brief.get("topic", "")] + [str(f) for f in brief.get("facts", [])])
                raw = director_pass(g, story, brief, facts_text)
                if raw:
                    apply_director(story, raw)
                    u.build_boards(story, raw, facts_text)
                    u.assign_places(story, raw, u.CAST.get("episode", 0))
            except Exception as e:  # noqa: BLE001
                log(f"  director pass skipped: {str(e)[:120]}")
        return story

    g["make_story"] = make_story
    prev_bg = g["get_backgrounds"]

    def get_backgrounds(story, seed, demo, have_gemini, used_art=None):
        bgs, credits, ids = prev_bg(story, seed, demo, have_gemini, used_art)
        if USED_PACKS or any(getattr(e, "models_used", False) for e in _ENVS.values()):
            credits = list(credits) + ["3D models: Kenney (kenney.nl) - Starter Kit City Builder (MIT) and Starter Kit Racing (CC0)"]
        return bgs, credits, ids

    g["get_backgrounds"] = get_backgrounds
    for pk in PACKS:
        d = pack_dir(pk)
        log(f"  3D model pack '{pk}' (Kenney, from GitHub): {'ready at ' + d if d else 'NOT available (offline or blocked) - built-in props are used instead'}")


# ------------------------------------------------------------------ preview + benchmark (no keys needed)
def _mk(kind, extra=None):
    d = {"set": "3d:" + kind, "emotion": "surprised", "gesture": "open", "position": "left", "companion": "mei", "speaker": "haru",
         "narration": "Preview sentence for the " + kind, "shot": "wide", "board": None, "music": "calm"}
    d.update(extra or {})
    return d


def benchmark(res="1080x1920", frames=10):
    """Seconds per frame for every world at the given size, and the estimated time of a 66 s video (1584 frames)."""
    import time
    global W, H
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import studio_upgrade as u
    W, H = [int(x) for x in res.lower().split("x")]
    u.W, u.H = W, H
    u.new_cast(3)
    tot = 0.0
    print(f"benchmark at {W}x{H} (actors + 3D world, one core)")
    for kind in KINDS:
        s = Scene3D(_mk(kind), 1, W, H)
        STATE.update(frame=0, mouth=None)
        s.frame("", .5, .1, 0, W, H, None)
        t0 = time.perf_counter()
        for k in range(frames):
            STATE["frame"] += 1
            s.frame("", .5, 1.0 + k / 24, 0, W, H, None)
        dt = (time.perf_counter() - t0) / frames
        tot += dt
        print(f"  {kind:12s} {dt:5.2f} s/frame")
    avg = tot / len(KINDS)
    print(f"average {avg:.2f} s/frame -> about {avg * 1584 / 60:.1f} min for 1584 frames if every scene were 3D (other work comes on top)")


def boards_and_models_sheets(u, out_boards="cinema_boards.png", out_models="cinema_models.png"):
    boards = [{"type": "notepad", "head": "Two things to check", "items": ["Official website", "Your statement"]},
              {"type": "callout", "big": "8 PERCENT", "label": "ONE DAY DROP", "sub": "supplied fact"},
              {"type": "alert", "text": "NEVER SHARE YOUR CODE", "sub": "banks never ask for it"},
              {"type": "versus", "left": {"title": "PAY NOW", "line": "cheap fee today"}, "right": {"title": "WAIT", "line": "check the source first"}},
              {"type": "candles", "trend": "down", "head": "How the price moved", "seed": 5}]
    kinds = ["atm_street", "mall", "atm_street", "supermarket", "city"]
    tiles = []
    for i, (b, kind) in enumerate(zip(boards, kinds)):
        sc = _mk(kind, {"companion": "mei", "board": b, "shot": "wide"})
        s = Scene3D(sc, i + 3, W, H)
        s.seq = ["wide"] * 14
        im = np.ascontiguousarray(s.frame("", .5, 1.6, 0, W, H, None))
        draw_board2(im, sc, 3.4, orig=u.draw_board)
        tiles.append(im)
    cv2.imwrite(out_boards, np.hstack(tiles))
    ks = ["city", "road", "gas_station", "exchange", "courthouse"]
    tiles = []
    for i, kind in enumerate(ks):
        s = Scene3D(_mk(kind, {"companion": "mei", "tag": "HIDDEN FEES"}), i, W, H)
        s.seq = ["establish" if i % 2 == 0 else "orbit"] * 14
        tiles.append(s.frame("", .5, 1.6, 0, W, H, None))
        print(f"  {kind}: Kenney models used = {s.env.models_used}")
    cv2.imwrite(out_models, np.hstack(tiles))


def preview(png="cinema_preview.png", mp4="cinema_preview.mp4", sheet="cinema_worlds.png"):
    global W, H, SHOT_LEN
    import subprocess
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import studio_upgrade as u
    W, H = 540, 960
    u.W, u.H = W, H
    u.new_cast(3)
    notes = {"tracks": ("A train arrives on time", "Check the schedule", "Read the delay notice"), "road": ("Car costs keep rising", "Compare insurance", "Check fuel use"),
             "mall": ("Prices changed this week", "Compare two prices", "Read the fee line"), "vault": ("Where your savings sit", "Who holds the money", "What is insured"),
             "bridge": ("A big project takes years", "Who pays", "When it opens"), "city": ("A company reported news", "Read the filing", "Check the source"),
             "port": ("Ships carry the trade", "What is shipped", "Why costs move")}
    tiles = []
    for i, kind in enumerate(KINDS[:7]):
        n = notes[kind]
        board = {"type": "notepad", "head": n[0], "items": list(n[1:])}
        s = Scene3D(_mk(kind, {"companion": "mei" if i % 2 == 0 else "none", "board": board}), i, W, H)
        for tt, shot in ((.6, "establish"), (3.7, None)):
            if shot:
                s.seq = [shot] * 14
            im = s.frame("", .5, tt, 0, W, H, None)
            im = np.ascontiguousarray(u.shot_zoom(im, dict(s.sc, shot="wide"), tt))
            u.draw_board(im, s.sc, tt + 2.0)
            tiles.append(im)
    cv2.imwrite(png, np.vstack([np.hstack(tiles[:7]), np.hstack(tiles[7:])]))
    sheet_tiles = []
    for i, kind in enumerate(KINDS):
        s = Scene3D(_mk(kind, {"companion": "mei" if i % 2 == 0 else "none"}), i, W, H)
        s.seq = ["establish" if i % 2 == 0 else "wide"] * 14
        sheet_tiles.append(cv2.resize(s.frame("", .5, 1.2, 0, W, H, None), (270, 480), interpolation=cv2.INTER_AREA))
    while len(sheet_tiles) % 5:
        sheet_tiles.append(np.zeros_like(sheet_tiles[0]))
    cv2.imwrite(sheet, np.vstack([np.hstack(sheet_tiles[r:r + 5]) for r in range(0, len(sheet_tiles), 5)]))
    boards_and_models_sheets(u)
    SHOT_LEN = 1.1
    clips = [("tracks", "excited", "cheer"), ("supermarket", "happy", "open"), ("vault", "shocked", "point"), ("exchange", "proud", "open")]
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "24", "-i", "-",
                             "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", "_v.mp4"], stdin=subprocess.PIPE)
    dur = 3.4
    for i, (kind, emo, ges) in enumerate(clips):
        s = Scene3D(_mk(kind, {"emotion": emo, "gesture": ges, "narration": "Preview " + kind, "_hook": i == 0}), i, W, H)
        STATE["mouth"] = None
        for k in range(int(dur * 24)):
            STATE["frame"] += 1
            proc.stdin.write(s.frame("", .5, k / 24, 0, W, H, None).tobytes())
    proc.stdin.close()
    proc.wait()
    moods = ["tense", "calm", "mystery", "triumphant"]
    cues = [[("hit", .1), ("heartbeat", 1.2)], [("coin", .5), ("cash_register", 1.8)], [("vault_open", 1.0), ("riser", 0.2)], [("bell", .4), ("crowd", .2)]]
    story = {"scenes": [{"_3d": True, "set": "3d:" + k, "music": moods[i], "sfx_cues": cues[i], "board": {"type": "alert"} if i == 2 else None, "_hook": i == 0}
                        for i, (k, _e, _g) in enumerate(clips)]}
    bounds = [(i * dur, (i + 1) * dur) for i in range(len(clips))]
    sr, n = 24000, int(dur * len(clips) * 24000)
    tt = np.arange(n) / sr
    voice = (np.sin(2 * np.pi * 170 * tt) * (np.sin(2 * np.pi * .8 * tt) > -.2) * .5 * 32767).astype("<i2")
    for nm, arr in (("_voice.wav", voice), ("_a.wav", np.zeros(n, "<i2"))):
        with wave.open(nm, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(arr.tobytes())
    add_audio("_a.wav", "_voice.wav", story, bounds)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", "_v.mp4", "-i", "_a.wav", "-c:v", "copy", "-c:a", "aac", "-shortest", mp4])
    # ---- board templates sheet (shown only where they help) and the Kenney model sheet


if __name__ == "__main__":
    if "--bench" in sys.argv:
        i = sys.argv.index("--bench")
        benchmark(sys.argv[i + 1] if len(sys.argv) > i + 1 else "1080x1920")
    else:
        preview()
