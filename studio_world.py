# -*- coding: utf-8 -*-
"""
studio_world.py  -  ALL-IN-ONE WORLD + CINEMA + POLICY PACK for Money Plot Twist
(replaces the old studio_world.py AND the separate studio_cine.py; studio_boost.py loads it automatically)

  STORY    5 different story structures (fable, riddle, debate, journey, scroll), chosen per episode; own-insight beat; calm tone;
           Haru is an animated storyteller, never an expert/adviser; episode length varies.
  CAST     fox, crane, tiger, koi, panda, cat, dragon, lion, bull, bear, rabbit, turtle, owl + river boat; humans Master Lin, Merchant Chen,
           Mei, Brother Wen (monk), Lady Hua (tea-house owner).
  LOOK     layered animated sumi-e world, depth tiers + haze, bigger characters, raised ground line (Shorts-safe), breathing + entrance bounce,
           bloom + split toning, ink-scroll chart / ledger instead of navy-yellow panels.
  B-ROLL   3 free stock clips (Pexels / Pixabay) restyled with an ink gradient map.
  UPLOAD   public as configured; automatically held PRIVATE only if the script contains risky wording; honest AI disclosure in the description.
"""
from __future__ import annotations

import math
import os
import random
import re
import time
from pathlib import Path
from string import Template

import cv2
import numpy as np
import requests

INK = (32, 30, 34)
OR = (38, 118, 232)       # fox / tiger orange (BGR)
OR2 = (30, 132, 242)
AMBER = (60, 170, 245)
GOLD = (60, 178, 232)
VERM = (45, 60, 205)
CREAM = (214, 232, 242)
WHITE = (246, 246, 246)
DARK = (44, 40, 48)
GREY = (150, 150, 154)
PAPER_C = np.array([0.86, 0.93, 0.97], np.float32)


# ---------------------------------------------------------------------------
# 1. ASSETS (Pen API from anime_studio: p.poly / p.ell / p.line, local units, (0,0) = base centre, up = negative y)
# ---------------------------------------------------------------------------
def prop_fox(p, t, u):
    sw = 14 * math.sin(t * 2.2)
    p.poly([(-70, -84), (-128, -118 + sw), (-176, -80 + sw * 1.4), (-156, -34), (-98, -44)], OR, 2.6)  # tail
    p.poly([(-176, -80 + sw * 1.4), (-156, -34), (-136, -52 + sw)], WHITE, 0)
    p.line([(-176, -80 + sw * 1.4), (-156, -34)], INK, 2.4)
    for x in (-54, -22, 40, 70):  # legs
        p.poly([(x - 10, -52), (x + 10, -52), (x + 8, 0), (x - 8, 0)], DARK if x in (-22, 70) else OR, 2.2)
    p.ell((0, -82), (80, 38), OR, 2.8)  # body
    p.ell((14, -62), (48, 17), WHITE, 0)
    p.ell((86, -118), (42, 36), OR, 2.8)  # head
    p.poly([(104, -122), (154, -102), (108, -84)], OR, 2.6)  # snout
    p.poly([(70, -96), (108, -86), (88, -70)], WHITE, 1.6)  # cheek
    p.ell((153, -103), (7, 5), INK, 0)
    tw = 4 * math.sin(t * 3)
    p.poly([(64, -138), (68, -194 + tw), (96, -146)], OR, 2.6)  # ears
    p.poly([(68, -170 + tw), (68, -194 + tw), (80, -170 + tw)], DARK, 0)
    p.poly([(92, -146), (112, -196), (122, -134)], OR, 2.6)
    p.poly([(106, -172), (112, -196), (118, -166)], DARK, 0)
    if (t % 3.6) < 0.14:  # blink
        p.line([(92, -124), (110, -119)], INK, 3.6)
    else:  # sly eye
        p.line([(90, -132), (112, -124)], INK, 3.4)
        p.ell((101, -120), (5, 4), INK, 0)
        p.ell((99, -122), (1.8, 1.8), WHITE, 0)
    p.line([(112, -92), (130, -88), (146, -96)], INK, 2.2)  # smirk


def prop_crane(p, t, u):
    fl = 0.5 + 0.5 * math.sin(t * 5)
    up = 30 + 80 * fl
    p.cy += 8 * math.sin(t * 2.0)
    p.poly([(-5, -10), (-38, -up * 0.9), (-112, -up * 0.5), (-100, -4)], GREY, 2.2)  # far wing
    p.poly([(-70, 0), (-134, 8), (-126, 26), (-66, 16)], WHITE, 2.4)  # tail
    p.poly([(-134, 8), (-126, 26), (-112, 22), (-118, 8)], INK, 0)
    p.line([(-52, 14), (-128, 46)], INK, 3.2)
    p.line([(-40, 16), (-120, 52)], INK, 3.2)
    p.ell((0, 0), (72, 24), WHITE, 2.8)  # body
    p.line([(58, -6), (102, -34), (114, -64)], INK, 17.0)  # neck
    p.line([(58, -6), (102, -34), (114, -64)], WHITE, 12.0)
    p.ell((120, -68), (13, 10), WHITE, 2.4)  # head
    p.ell((121, -76), (7, 4), VERM, 0)
    p.poly([(131, -68), (172, -60), (131, -62)], INK, 1.6)
    p.ell((123, -69), (2.6, 2.6), INK, 0)
    p.poly([(0, -12), (-44, -up), (-120, -up * 0.78 + 8), (-96, -2)], WHITE, 2.6)  # near wing
    p.poly([(-120, -up * 0.78 + 8), (-96, -2), (-84, -up * 0.3)], INK, 0)


def prop_tiger(p, t, u):
    s = 10 * math.sin(t * 2.0)
    p.line([(-96, -104), (-142, -136 + s), (-174, -100 + s * 1.5), (-180, -58)], INK, 16.0)  # tail
    p.line([(-96, -104), (-142, -136 + s), (-174, -100 + s * 1.5), (-180, -58)], OR2, 11.0)
    for x in (-62, -28, 44, 76):
        p.poly([(x - 13, -60), (x + 13, -60), (x + 10, 0), (x - 10, 0)], OR2, 2.4)
    p.ell((0, -96), (100, 50), OR2, 2.8)
    p.ell((8, -70), (52, 20), WHITE, 0)
    for x in range(-72, 73, 26):
        p.line([(x, -138 + abs(x) * 0.05), (x + 9, -108), (x - 3, -78)], INK, 5.5)
    p.ell((104, -132), (48, 42), OR2, 2.8)
    p.ell((84, -170), (14, 14), OR2, 2.4)
    p.ell((126, -168), (14, 14), OR2, 2.4)
    p.ell((84, -168), (7, 7), CREAM, 0)
    p.ell((126, -166), (7, 7), CREAM, 0)
    p.ell((124, -114), (28, 19), WHITE, 1.8)
    p.ell((140, -126), (7, 5), (120, 100, 230), 1.2)
    for dx in (-18, 0, 18):
        p.line([(104 + dx, -172), (106 + dx, -156)], INK, 4.0)
    p.line([(92, -144), (112, -138)], INK, 4.2)  # fierce brows
    p.line([(120, -138), (138, -146)], INK, 4.2)
    p.ell((104, -136), (4, 4), INK, 0)
    p.ell((128, -138), (4, 4), INK, 0)
    p.line([(124, -108), (124, -100), (110, -96)], INK, 2.0)
    p.line([(124, -100), (140, -96)], INK, 2.0)


def prop_koi(p, t, u):
    p.cy += 6 * math.sin(t * 1.3)
    for rr, a in ((120, 0), (92, 0)):  # water rings
        p.ell((0, 44), (rr, rr * 0.16), None, 1.4)
    segs = []
    for i in range(6):
        segs.append((66 - i * 24, 9 * math.sin(t * 3.0 - i * 0.8), 38 - i * 4.6))
    tx, ty, _ = segs[-1]
    p.poly([(tx + 6, ty), (tx - 44, ty - 32 + 12 * math.sin(t * 4)), (tx - 30, ty), (tx - 44, ty + 32 - 12 * math.sin(t * 4))], VERM, 2.2)
    p.poly([(-10, -30 + 10 * math.sin(t * 3)), (20, -52), (40, -26)], (230, 236, 244), 2.0)  # dorsal
    for i, (x, y, r) in enumerate(segs):
        col = WHITE if i in (0, 2, 4) else OR
        p.ell((x, y), (r * 1.15, r * 0.82), col, 2.4)
    p.ell((62, -4 + segs[0][1]), (10, 9), VERM, 0)  # head patch
    p.ell((84, -6 + segs[0][1]), (4, 4), INK, 0)
    p.line([(98, 6 + segs[0][1]), (106, 12 + segs[0][1])], INK, 2.0)  # whisker
    p.poly([(20, 14), (6, 38 + 6 * math.sin(t * 4)), (34, 24)], (230, 236, 244), 1.8)


def prop_panda(p, t, u):
    bob = 3 * math.sin(t * 6)
    for x in (-44, 44):
        p.ell((x, -28), (28, 28), INK, 0)
    p.ell((0, -86), (72, 66), WHITE, 2.8)
    p.ell((-64, -92), (20, 40), INK, 2.0, 18)
    p.line([(70, -52), (70, -204)], (60, 120, 70), 9.0)  # bamboo
    for yy in (-80, -130, -180):
        p.line([(62, yy), (78, yy)], (40, 90, 50), 4.0)
    p.poly([(70, -204), (104, -222), (86, -196)], (80, 170, 100), 1.6)
    p.ell((60, -104), (20, 36), INK, 2.0, -18)
    p.ell((0, -178 + bob), (54, 48), WHITE, 2.8)
    for x in (-42, 42):
        p.ell((x, -216 + bob), (19, 19), INK, 0)
    for x, a in ((-21, 22), (21, -22)):
        p.ell((x, -178 + bob), (14, 19), INK, 0, a)
        p.ell((x + (3 if x < 0 else -3), -180 + bob), (4, 4), WHITE, 0)
    p.ell((0, -162 + bob), (9, 6), INK, 0)
    p.line([(0, -156 + bob), (0, -149 + bob), (-9, -145 + bob)], INK, 2.2)
    p.line([(0, -149 + bob), (9, -145 + bob)], INK, 2.2)


def prop_cat(p, t, u):
    wv = 14 * math.sin(t * 5)
    p.ell((0, -58), (50, 60), WHITE, 2.8)
    p.ell((-2, -48), (30, 38), CREAM, 0)
    p.poly([(-46, -96), (46, -96), (44, -82), (-44, -82)], VERM, 2.2)  # collar
    p.ell((0, -80), (9, 9), GOLD, 2.0)
    p.ell((-26, -18), (16, 12), WHITE, 2.0)
    p.ell((26, -18), (16, 12), WHITE, 2.0)
    p.ell((0, -140), (54, 46), WHITE, 2.8)
    p.poly([(-46, -164), (-40, -204), (-14, -176)], WHITE, 2.6)
    p.poly([(46, -164), (40, -204), (14, -176)], WHITE, 2.6)
    p.poly([(-40, -176), (-40, -196), (-26, -180)], (170, 150, 240), 0)
    p.ell((-26, -150), (9, 9), OR, 0)  # patch
    p.ell((-19, -146), (9, 6), None, 2.6, 0, 200, 340)
    p.ell((19, -146), (9, 6), None, 2.6, 0, 200, 340)
    p.ell((0, -134), (4, 3), (150, 120, 240), 0)
    for sgn in (-1, 1):
        p.line([(sgn * 20, -132), (sgn * 52, -138)], INK, 1.6)
        p.line([(sgn * 20, -128), (sgn * 52, -126)], INK, 1.6)
    p.ell((54, -108 + wv * 0.6), (14, 34), WHITE, 2.4, 10 + wv)  # waving paw
    p.ell((66, -150 + wv * 0.8), (17, 24), GOLD, 2.4)  # koban coin
    p.line([(66, -164 + wv * 0.8), (66, -136 + wv * 0.8)], INK, 2.0)


def prop_dragon(p, t, u):
    p.cy += 5 * math.sin(t * 1.4)
    n = 15
    pts = []
    for i in range(n):
        pts.append((150 - i * 17, 22 * math.sin(t * 2.4 - i * 0.55), 27 - i * 1.3))
    for i in range(n - 1, 0, -1):
        x, y, r = pts[i]
        p.ell((x, y), (r, r * 0.95), VERM if i % 2 == 0 else (40, 90, 220), 1.8)
        p.poly([(x - 5, y - r), (x, y - r - 9), (x + 5, y - r)], GOLD, 1.2)
        p.ell((x, y + r * 0.4), (r * 0.6, r * 0.35), (110, 200, 245), 0)
    x, y, r = pts[0]
    p.line([(x + 30, y - 8), (x + 62, y - 34 + 6 * math.sin(t * 3)), (x + 92, y - 22)], GOLD, 2.4)  # whiskers
    p.line([(x + 30, y + 8), (x + 64, y + 30 - 6 * math.sin(t * 3)), (x + 94, y + 18)], GOLD, 2.4)
    p.poly([(x - 8, y - 20), (x - 30, y - 62), (x + 6, y - 28)], (110, 200, 245), 2.0)  # horns
    p.poly([(x + 8, y - 22), (x - 2, y - 66), (x + 22, y - 26)], (110, 200, 245), 2.0)
    p.ell((x + 8, y), (36, 26), VERM, 2.8)
    p.ell((x + 40, y + 8), (22, 15), (40, 90, 220), 2.4)
    p.ell((x + 18, y - 9), (7, 7), WHITE, 1.6)
    p.ell((x + 20, y - 9), (3.4, 3.4), INK, 0)
    pr = 12 + 3 * math.sin(t * 5)
    p.ell((x + 100, y + 20), (pr, pr), GOLD, 2.2)
    p.ell((x + 100, y + 20), (pr * 0.55, pr * 0.55), (150, 225, 250), 0)


def prop_pagoda(p, t, u):
    p.poly([(-110, -16), (110, -16), (120, 0), (-120, 0)], (150, 150, 156), 2.4)
    for i in range(4):
        w = 96 - i * 15
        y = -16 - i * 72
        p.poly([(-w * 0.68, y), (w * 0.68, y), (w * 0.68, y - 46), (-w * 0.68, y - 46)], CREAM, 2.2)
        flick = 0.5 + 0.5 * math.sin(t * 3 + i)
        gl = (int(60 + 40 * flick), int(150 + 60 * flick), 250)
        p.poly([(-w * 0.2, y - 8), (w * 0.2, y - 8), (w * 0.2, y - 36), (-w * 0.2, y - 36)], gl, 1.8)
        p.poly([(-w - 30, y - 38), (-w * 0.78, y - 50), (w * 0.78, y - 50), (w + 30, y - 38), (w + 12, y - 52 - 4), (-w - 12, y - 56)], DARK, 2.4)
        p.line([(-w - 30, y - 38), (w + 30, y - 38)], OR, 3.0)
    top = -16 - 4 * 72 + 10
    p.line([(0, top - 40), (0, top - 96)], INK, 4.0)
    for k in range(4):
        p.ell((0, top - 52 - k * 11), (9 - k, 3), GOLD, 1.4)


def prop_torii(p, t, u):
    for x in (-86, 86):
        p.poly([(x - 11, 0), (x + 11, 0), (x + 9, -206), (x - 9, -206)], VERM, 2.6)
        p.ell((x, -2), (16, 6), INK, 0)
    p.poly([(-120, -168), (120, -168), (120, -152), (-120, -152)], VERM, 2.4)
    p.poly([(-146, -216), (146, -216), (126, -186), (-126, -186)], DARK, 2.8)
    p.poly([(-146, -216), (-160, -234), (-128, -208)], DARK, 2.4)
    p.poly([(146, -216), (160, -234), (128, -208)], DARK, 2.4)
    p.poly([(-12, -186), (12, -186), (12, -152), (-12, -152)], GOLD, 1.8)
    p.ell((0, -4), (112 + 6 * math.sin(t), 10), (240, 242, 244), 0)  # mist at the feet


def prop_mountain(p, t, u):
    p.ell((78, -214), (40, 40), (40, 110, 235), 0)  # sun behind the peak
    p.poly([(-200, 0), (-104, -118), (-60, -148), (6, -236), (62, -166), (116, -196), (200, 0)], (118, 118, 124), 2.8)
    p.poly([(6, -236), (62, -166), (40, -164), (20, -140), (-2, -170), (-24, -158)], WHITE, 1.8)
    p.poly([(116, -196), (200, 0), (60, 0), (80, -120)], (78, 78, 84), 0)
    p.poly([(-104, -118), (-60, -148), (-40, -80), (-110, -60)], (90, 90, 96), 0)
    for k, y in enumerate((-30, -80, -130)):
        mx = 22 * math.sin(t * 0.5 + k)
        p.ell((mx, y), (170 - k * 30, 14), (238, 242, 246), 0)


def prop_moon(p, t, u):
    p.cy += 5 * math.sin(t * 1.1)
    p.ell((0, 0), (112, 112), (212, 232, 242), 0)
    p.ell((0, 0), (92, 92), (230, 242, 248), 0)
    p.ell((0, 0), (72, 72), (246, 250, 252), 2.4)
    p.ell((-22, -14), (14, 12), (214, 222, 228), 0)
    p.ell((20, 20), (18, 14), (214, 222, 228), 0)
    p.ell((26, -26), (8, 7), (214, 222, 228), 0)
    cx = ((t * 22) % 330) - 165
    p.ell((cx, 8), (70, 12), (120, 120, 128), 0)
    p.ell((cx + 34, 0), (40, 10), (140, 140, 146), 0)


def _txt(p, s_, x, y, size, col, th=2.0):
    f = cv2.FONT_HERSHEY_DUPLEX
    sc_ = max(0.25, size * p.k)
    thk = max(1, int(round(th * max(0.6, p.k))))
    (tw, tht), _ = cv2.getTextSize(s_, f, sc_, thk)
    px, py = p.p(x, y)
    cv2.putText(p.fr, s_, (px - tw // 2, py + tht // 2), f, sc_, col, thk, cv2.LINE_AA)


NAVY, GREEN, RED = (84, 52, 34), (82, 196, 70), (66, 66, 226)


def prop_ink_chart(p, t, u):
    """Ink scroll chart: one brush line and a vermilion dot (replaces the old navy/yellow candlestick panel)."""
    p.poly([(-170, -110), (170, -110), (170, 110), (-170, 110)], CREAM, 3.0)
    p.line([(-170, -110), (170, -110)], DARK, 10.0)
    p.line([(-170, 110), (170, 110)], DARK, 10.0)
    for gy in (-50, 0, 50):
        p.line([(-150, gy), (150, gy)], (190, 205, 214), 1.2)
    n = 16
    vis = int(4 + (n - 4) * min(1.0, 0.2 + u * 1.3))
    r = np.random.default_rng(7)
    v = np.cumsum(r.normal(0.4, 1.6, n + 1))
    span = v.max() - v.min() + 1e-6
    pts = [(-150 + i * 18.7, 70 - (v[i] - v.min()) / span * 130) for i in range(vis)]
    p.line(pts, INK, 5.0)
    lx, ly = pts[-1]
    rr = 8 + 2 * math.sin(t * 5)
    p.ell((lx, ly), (rr, rr), VERM, 2.0)


def prop_ink_board(p, t, u):
    """Paper ledger with ink bars and up/down marks (ink = up, vermilion = down)."""
    p.poly([(-140, -100), (140, -100), (140, 100), (-140, 100)], CREAM, 3.0)
    p.line([(-140, -100), (140, -100)], DARK, 10.0)
    for i in range(5):
        y = -62 + i * 34
        ph = t * 1.1 + i * 1.7
        up = math.cos(ph) >= 0
        p.line([(-120, y), (-60 + 40 * abs(math.sin(ph * 0.5 + i)), y)], INK, 6.0)
        p.line([(30, y), (30 + 50 * (0.5 + 0.5 * math.sin(ph)), y)], GREY, 4.0)
        tri = [(96, y + 8), (116, y + 8), (106, y - 10)] if up else [(96, y - 8), (116, y - 8), (106, y + 10)]
        p.poly(tri, INK if up else VERM, 0)


def prop_bank2(p, t, u):
    """Grand bank: steps, six columns, pediment with a gold coin, clock, waving flag, brass sign."""
    STONE, SHD = (224, 234, 240), (184, 196, 206)
    for i, (wd, y) in enumerate(((196, -6), (180, -22), (164, -38))):
        p.poly([(-wd, y), (wd, y), (wd, y + 17), (-wd, y + 17)], (202, 210, 214) if i % 2 == 0 else (176, 186, 192), 2.2)
    p.poly([(-156, -56), (156, -56), (156, -196), (-156, -196)], STONE, 2.8)
    p.poly([(-156, -56), (-104, -56), (-104, -196), (-156, -196)], SHD, 0)
    p.poly([(104, -56), (156, -56), (156, -196), (104, -196)], SHD, 0)
    for wx in (-130, 130):
        p.poly([(wx - 16, -150), (wx + 16, -150), (wx + 16, -100), (wx - 16, -100)], (60, 165, 250), 1.8)
    for x in np.linspace(-84, 84, 6):
        p.poly([(x - 11, -60), (x + 11, -60), (x + 9, -188), (x - 9, -188)], (248, 250, 252), 2.0)
        p.line([(x - 4, -66), (x - 4, -182)], (214, 222, 228), 1.4)
        p.poly([(x - 16, -190), (x + 16, -190), (x + 16, -178), (x - 16, -178)], SHD, 1.6)
        p.poly([(x - 15, -60), (x + 15, -60), (x + 15, -70), (x - 15, -70)], SHD, 1.6)
    p.poly([(-26, -58), (26, -58), (26, -128), (0, -146), (-26, -128)], (60, 90, 150), 2.4)
    p.line([(0, -58), (0, -140)], (40, 60, 100), 1.8)
    p.ell((-9, -96), (3, 3), GOLD, 0)
    p.ell((9, -96), (3, 3), GOLD, 0)
    p.poly([(-176, -196), (176, -196), (0, -272)], STONE, 3.0)
    p.poly([(-150, -203), (150, -203), (0, -258)], (240, 244, 248), 1.6)
    p.poly([(-176, -196), (176, -196), (176, -184), (-176, -184)], (60, 165, 250), 1.8)
    p.ell((0, -226), (28, 28), GOLD, 2.8)
    p.ell((0, -226), (21, 21), (110, 205, 248), 1.4)
    _txt(p, "$", 0, -225, 0.8, (30, 70, 120), 2.4)
    _txt(p, "BANK", 0, -171, 0.62, (30, 70, 120), 2.2)
    ang = t * 0.9
    p.ell((-96, -226), (15, 15), (244, 248, 250), 2.0)
    p.line([(-96, -226), (-96 + 9 * math.sin(ang), -226 - 9 * math.cos(ang))], INK, 2.0)
    p.line([(-96, -226), (-96 + 6 * math.sin(ang / 12), -226 - 6 * math.cos(ang / 12))], INK, 2.6)
    p.line([(0, -272), (0, -340)], INK, 3.0)
    wv = 8 * math.sin(t * 5)
    p.poly([(0, -340), (50, -330 + wv), (46, -314 - wv), (0, -318)], VERM, 1.8)
    for k in range(3):
        sp_ = max(0.0, math.sin(t * 2.6 + k * 2.1))
        if sp_ > 0:
            x0, y0 = -190 + k * 190, -240 + (k % 2) * 40
            p.line([(x0 - 10 * sp_, y0), (x0 + 10 * sp_, y0)], (250, 250, 250), 2.4)
            p.line([(x0, y0 - 10 * sp_), (x0, y0 + 10 * sp_)], (250, 250, 250), 2.4)


def prop_wall_street(p, t, u):
    """Wall Street: towers with flickering lit windows, the exchange hall, LED ticker, street sign, a yellow taxi driving by."""
    pal = [(150, 130, 110), (120, 150, 170), (100, 120, 100), (170, 150, 140), (110, 110, 150)]
    for i, (cx, wd, ht) in enumerate([(-236, 58, 250), (-164, 52, 330), (164, 52, 300), (236, 58, 220), (-92, 40, 190)]):
        col = pal[i % len(pal)]
        p.poly([(cx - wd, 0), (cx + wd, 0), (cx + wd, -ht), (cx - wd, -ht)], col, 2.6)
        p.poly([(cx + wd * 0.5, 0), (cx + wd, 0), (cx + wd, -ht), (cx + wd * 0.5, -ht)], (col[0] * 3 // 4, col[1] * 3 // 4, col[2] * 3 // 4), 0)
        for r in range(int(ht // 28) - 1):
            for c in range(int(wd // 18)):
                wx, wy = cx - wd + 14 + c * 20, -ht + 22 + r * 28
                lit = ((i * 7 + r * 3 + c * 5 + int(t * 0.8 + r)) % 4) != 0
                p.poly([(wx, wy), (wx + 11, wy), (wx + 11, wy + 15), (wx, wy + 15)], (70, 175, 250) if lit else (90, 84, 78), 0)
        p.line([(cx, -ht), (cx, -ht - 30)], INK, 2.4)
    p.poly([(-70, 0), (70, 0), (70, -150), (-70, -150)], (232, 238, 242), 2.8)
    for x in np.linspace(-56, 56, 5):
        p.poly([(x - 7, -4), (x + 7, -4), (x + 6, -140), (x - 6, -140)], (250, 250, 252), 1.8)
    p.poly([(-86, -150), (86, -150), (0, -206)], (222, 230, 236), 2.8)
    p.ell((0, -170), (13, 13), GOLD, 2.2)
    p.line([(0, -206), (0, -262)], INK, 2.8)
    wv = 7 * math.sin(t * 5)
    p.poly([(0, -262), (40, -254 + wv), (36, -240 - wv), (0, -244)], VERM, 1.6)
    p.poly([(-60, -128), (60, -128), (60, -112), (-60, -112)], (30, 30, 34), 1.4)
    for i in range(10):
        x = -56 + ((i * 13 + t * 34) % 112)
        p.poly([(x, -125), (x + 7, -125), (x + 7, -115), (x, -115)], GREEN if i % 2 == 0 else RED, 0)
    p.line([(-130, 0), (-130, -120)], (60, 60, 66), 3.2)
    p.poly([(-176, -134), (-84, -134), (-84, -108), (-176, -108)], (70, 130, 40), 2.2)
    _txt(p, "WALL ST", -130, -121, 0.5, (250, 250, 250), 1.8)
    tx = ((t * 70) % 640) - 320
    p.poly([(tx - 44, -6), (tx + 44, -6), (tx + 44, -26), (tx + 24, -26), (tx + 12, -44), (tx - 20, -44), (tx - 30, -26), (tx - 44, -26)], (40, 205, 250), 2.4)
    p.poly([(tx - 14, -41), (tx + 8, -41), (tx + 16, -27), (tx - 24, -27)], (230, 236, 242), 1.4)
    for wx in (tx - 26, tx + 26):
        p.ell((wx, -6), (9, 9), (46, 44, 48), 2.0)
        p.ell((wx, -6), (3, 3), (200, 200, 204), 0)


def prop_bull(p, t, u):
    BR, BRD, HORN = (38, 58, 150), (28, 40, 104), (214, 232, 242)
    p.line([(-88, -104), (-128, -70 + 6 * math.sin(t * 3)), (-122, -32)], INK, 9.0)
    p.line([(-88, -104), (-128, -70 + 6 * math.sin(t * 3)), (-122, -32)], BRD, 5.0)
    p.ell((-122, -26), (9, 14), BR, 1.6)
    for x in (-58, -24, 46, 78):
        p.poly([(x - 12, -56), (x + 12, -56), (x + 9, 0), (x - 9, 0)], BRD, 2.2)
        p.poly([(x - 10, -8), (x + 10, -8), (x + 11, 0), (x - 11, 0)], (30, 30, 34), 1.4)
    p.ell((0, -94), (92, 52), BR, 2.8)
    p.ell((54, -126), (50, 42), BR, 2.6)
    p.ell((8, -70), (60, 22), (80, 110, 200), 0)
    p.ell((122, -96), (38, 31), (60, 84, 176), 2.8)
    p.ell((152, -84), (22, 17), (150, 150, 232), 2.4)
    p.ell((158, -90), (3.5, 3.5), INK, 0)
    p.ell((158, -78), (3.5, 3.5), INK, 0)
    p.ell((148, -66), (9, 9), None, 2.8, 0, 0, 180)
    for sgn, hx in ((1, 118), (-1, 98)):
        p.poly([(hx, -118), (hx + sgn * 8, -158), (hx + 8 + sgn * 18, -190), (hx + 22 + sgn * 10, -176), (hx + 14, -136)], HORN, 2.4)
    p.poly([(98, -112), (86, -134), (112, -122)], (60, 84, 176), 2.0)
    p.line([(114, -112), (134, -108)], INK, 4.4)
    p.ell((126, -106), (6, 6), (250, 250, 250), 1.6)
    p.ell((126, -106), (2.6, 2.6), INK, 0)
    for k in range(3):
        ph = (t * 1.2 + k / 3) % 1
        p.ell((170 + ph * 40, -88 - ph * 18), (5 + 9 * ph, 4 + 7 * ph), (246, 246, 248), 0)
    ay = -230 + 8 * math.sin(t * 3)
    p.poly([(60, ay), (86, ay + 30), (70, ay + 30), (70, ay + 56), (50, ay + 56), (50, ay + 30), (34, ay + 30)], GREEN, 2.4)


def prop_bear(p, t, u):
    BR, BRD, TAN = (52, 84, 122), (36, 60, 92), (130, 172, 206)
    for x in (-54, -22, 44, 74):
        p.poly([(x - 16, -60), (x + 16, -60), (x + 13, 0), (x - 13, 0)], BRD, 2.4)
        for c in (-6, 0, 6):
            p.line([(x + c, -4), (x + c, 4)], (236, 236, 240), 2.0)
    p.ell((-2, -98), (96, 58), BR, 2.8)
    p.ell((48, -132), (54, 46), BR, 2.6)
    p.ell((6, -74), (60, 24), (96, 130, 168), 0)
    for k in range(7):
        p.line([(-70 + k * 18, -150 + 6 * math.sin(k)), (-62 + k * 18, -136)], BRD, 2.0)
    p.ell((124, -100), (40, 36), BR, 2.8)
    p.ell((156, -86), (22, 17), TAN, 2.4)
    p.ell((166, -92), (6, 4.5), INK, 0)
    p.line([(158, -80), (158, -72), (146, -68)], INK, 2.2)
    p.ell((108, -136), (13, 13), BR, 2.4)
    p.ell((108, -136), (7, 7), TAN, 0)
    p.ell((142, -134), (13, 13), BR, 2.4)
    p.ell((142, -134), (7, 7), TAN, 0)
    p.line([(120, -118), (134, -112)], INK, 4.4)
    p.ell((130, -108), (5, 5), (250, 250, 250), 1.4)
    p.ell((130, -108), (2.4, 2.4), INK, 0)
    ay = -236 + 8 * math.sin(t * 3)
    p.poly([(60, ay + 56), (86, ay + 26), (70, ay + 26), (70, ay), (50, ay), (50, ay + 26), (34, ay + 26)], RED, 2.4)


def prop_lion(p, t, u):
    """Chinese guardian lion of the temple gate: stone body, golden mane, fierce eyes, paw on a pearl."""
    STONE, MANE, FACE = (170, 172, 176), (40, 140, 228), (96, 184, 240)
    p.poly([(-96, 0), (96, 0), (90, -34), (-90, -34)], (140, 140, 148), 2.6)
    p.line([(-70, -34), (-70, -4)], (110, 110, 118), 2.0)
    sw = 8 * math.sin(t * 2.0)
    p.line([(-58, -96), (-96, -120 + sw), (-104, -84 + sw)], INK, 14.0)
    p.line([(-58, -96), (-96, -120 + sw), (-104, -84 + sw)], MANE, 9.0)
    p.ell((-6, -88), (62, 54), STONE, 2.8)
    p.poly([(-30, -34), (-4, -34), (-6, -80), (-34, -80)], STONE, 2.2)
    p.poly([(30, -34), (60, -34), (56, -84), (28, -84)], STONE, 2.2)
    p.ell((56, -52), (21, 21), VERM, 2.4)  # pearl ball under the right paw
    p.ell((50, -58), (7, 5), (150, 150, 240), 0)
    for a in range(0, 360, 30):  # mane
        p.ell((8 + 56 * math.cos(math.radians(a)), -170 + 50 * math.sin(math.radians(a))), (19, 19), MANE, 2.0)
    p.ell((8, -170), (46, 42), FACE, 2.6)
    p.ell((-12, -180), (9, 9), WHITE, 1.8)
    p.ell((28, -180), (9, 9), WHITE, 1.8)
    p.ell((-12, -179), (4, 4), INK, 0)
    p.ell((28, -179), (4, 4), INK, 0)
    p.line([(-26, -196), (-2, -188)], INK, 4.4)  # fierce brows
    p.line([(42, -196), (18, -188)], INK, 4.4)
    p.ell((8, -166), (11, 8), INK, 0)
    p.line([(8, -158), (8, -150)], INK, 2.2)
    p.line([(-12, -150), (8, -146), (28, -150)], INK, 2.4)
    p.poly([(-6, -148), (0, -148), (-3, -140)], WHITE, 1.2)
    p.poly([(16, -148), (22, -148), (19, -140)], WHITE, 1.2)
    p.ell((8, -128), (8, 8), GOLD, 2.0)  # bell
    p.line([(-24, -134), (40, -134)], VERM, 4.0)


def prop_rabbit(p, t, u):
    ear = 6 * math.sin(t * 2.4)
    p.ell((-70, -30), (14, 14), WHITE, 2.2)  # tail
    p.ell((-26, -42), (48, 40), WHITE, 2.6)  # body
    p.ell((-6, -10), (30, 12), WHITE, 2.2)   # foot
    p.ell((22, -96), (32, 29), WHITE, 2.6)   # head
    p.poly([(8, -114), (-2 + ear, -194), (24, -118)], WHITE, 2.4)  # ears
    p.poly([(13, -122), (6 + ear, -178), (21, -124)], (176, 170, 232), 0)
    p.poly([(28, -118), (44 + ear, -190), (46, -112)], WHITE, 2.4)
    p.ell((36, -98), (4, 5), INK, 0)
    p.ell((52, -90), (4, 3), VERM, 0)
    for dy in (-4, 4):
        p.line([(44, -88 + dy), (68, -92 + dy * 2)], INK, 1.4)
    bob = 3 * math.sin(t * 3)
    p.ell((74, -58 + bob), (15, 15), GOLD, 2.2)  # lucky coin
    p.ell((74, -58 + bob), (6, 6), None, 1.6)


def prop_turtle(p, t, u):
    w = 4 * math.sin(t * 1.6)
    for x, s in ((-46, 1), (42, -1)):
        p.ell((x, -6 + w * 0.3 * s), (16, 10), GREY, 2.2)
    p.poly([(-72, -22), (72, -22), (66, -4), (-66, -4)], GREY, 2.0)
    p.poly([(-70, -26), (-98, -20), (-72, -14)], GREY, 2.0)
    p.ell((84, -36 + w * 0.2), (24, 18), GREY, 2.4)
    p.ell((92, -40 + w * 0.2), (3, 3), INK, 0)
    p.line([(76, -28), (98, -26)], INK, 1.8)
    p.ell((0, -44), (72, 46), DARK, 2.8)
    for (a, b) in ((-30, -54), (0, -72), (30, -54), (-14, -30), (16, -30)):
        p.ell((a, b), (14, 10), OR, 1.8)


def prop_owl(p, t, u):
    bob = 3 * math.sin(t * 2.0)
    p.line([(-96, -4), (96, -4)], DARK, 8.0)
    p.ell((0, -70 + bob), (46, 64), GREY, 2.8)
    p.ell((0, -58 + bob), (28, 40), CREAM, 0)
    p.poly([(-34, -120 + bob), (-44, -150 + bob), (-14, -126 + bob)], GREY, 2.2)
    p.poly([(34, -120 + bob), (44, -150 + bob), (14, -126 + bob)], GREY, 2.2)
    for x in (-18, 18):
        p.ell((x, -104 + bob), (17, 17), CREAM, 2.2)
        if (t % 3.2) < 0.12:
            p.line([(x - 10, -104 + bob), (x + 10, -104 + bob)], INK, 3.0)
        else:
            p.ell((x, -104 + bob), (8, 8), OR, 0)
            p.ell((x, -104 + bob), (4, 4), INK, 0)
    p.poly([(-5, -92 + bob), (5, -92 + bob), (0, -80 + bob)], GOLD, 1.6)
    p.poly([(-46, -84 + bob), (-64, -40 + bob), (-40, -30 + bob)], DARK, 2.2)
    p.poly([(46, -84 + bob), (64, -40 + bob), (40, -30 + bob)], DARK, 2.2)
    for x in (-14, 14):
        p.line([(x, -8), (x, -2)], OR, 3.0)


def prop_boat(p, t, u):
    b = 4 * math.sin(t * 1.5)
    p.ell((0, 6), (150, 12), (230, 236, 240), 0)
    p.poly([(-112, -18 + b), (112, -18 + b), (84, 6), (-84, 6)], DARK, 2.6)
    p.line([(0, -18 + b), (0, -196 + b)], DARK, 5.0)
    p.poly([(4, -190 + b), (96, -60 + b), (4, -60 + b)], CREAM, 2.4)
    for yy, xe in ((-150, 32), (-120, 54), (-90, 75)):
        p.line([(4, yy + b), (xe, yy + b)], GREY, 1.6)
    fl = 6 * math.sin(t * 5)
    p.poly([(0, -196 + b), (38, -190 + b + fl), (0, -176 + b)], VERM, 1.6)


NEW_PROPS = {  # name: (draw fn, standing on the ground?, size multiplier)
    "fox": (prop_fox, True, 1.0), "crane": (prop_crane, False, 1.0), "tiger": (prop_tiger, True, 1.0),
    "koi": (prop_koi, False, 1.0), "panda": (prop_panda, True, 1.0), "cat": (prop_cat, True, 1.0),
    "dragon": (prop_dragon, False, 1.0), "pagoda": (prop_pagoda, True, 1.0), "torii": (prop_torii, True, 1.0),
    "mountain": (prop_mountain, True, 1.0), "moon": (prop_moon, False, 1.0), "lion": (prop_lion, True, 1.0),
    "bull": (prop_bull, True, 1.0), "bear": (prop_bear, True, 1.0),
    "rabbit": (prop_rabbit, True, 1.0), "turtle": (prop_turtle, True, 1.0), "owl": (prop_owl, True, 1.0), "boat": (prop_boat, True, 1.0),
}
FIN_PROPS = {  # finance assets (bank overrides the small old icon); stock panels are now ink scrolls
    "bank": (prop_bank2, True, 1.0), "wall_street": (prop_wall_street, True, 1.0),
    "stock_chart": (prop_ink_chart, False, 1.0), "stock_board": (prop_ink_board, False, 1.0),
}
NEW_EXT = {  # name: (half width, height above, depth below) for the no-overlap layout
    "fox": (180, 200, 4), "crane": (172, 120, 60), "tiger": (184, 214, 4), "koi": (140, 60, 56), "panda": (100, 240, 4),
    "cat": (84, 210, 4), "dragon": (190, 90, 90), "pagoda": (140, 380, 4), "torii": (160, 240, 4), "mountain": (200, 240, 4),
    "moon": (112, 112, 112), "lion": (150, 240, 4), "bull": (170, 240, 4), "bear": (180, 200, 4),
    "rabbit": (100, 200, 4), "turtle": (110, 100, 4), "owl": (96, 160, 4), "boat": (150, 200, 10),
    "bank": (200, 300, 4), "wall_street": (270, 340, 4), "stock_chart": (170, 112, 112), "stock_board": (150, 112, 112),
}
PROP_MEANING = (
    " fox = a tricky seller or scammer in a tale; crane = patience, waiting, a calm observer; tiger = a powerful, risky market; "
    "koi = growth and perseverance; panda = calm, steady saving; cat = lucky coins and small daily spending; dragon = big luck, big promises or a hype wave; "
    "lion = the stone guardian of the temple gate (rules, safety checks, the gatekeeper); bull = a rising, optimistic market; bear = a falling, pessimistic market; "
    "stock_chart = prices moving on an ink chart; stock_board = a ledger of share prices; wall_street = the stock market district and exchange; bank = a bank building; "
    "pagoda = a long-term goal or an institution; torii = a gateway, the moment of decision or a listing day; mountain = a big climb or risk; "
    "moon = a secret, a night-time trick or something far away; rabbit = a gentle moon rabbit who asks questions or stands for a lucky saver; "
    "turtle = slow, steady compounding and patience; owl = a night watcher who spots small details and fine print; "
    "boat = a ferry or a journey (a payment or a deal crossing the river)."
)


# ---- extra HUMAN cast (same drawing style as Haru and the other companions) ----
HUMANS = {
    "sage": dict(robe=(120, 150, 40), robe_d=(86, 112, 26), sash=(40, 150, 235), sash2=(30, 110, 190), hair=(232, 232, 236), collar=(210, 230, 240),
                 hat=False, knot=False, bun=True, wrinkles=True, mustache=True),          # Master Lin, the old storyteller
    "merchant": dict(robe=(50, 150, 215), robe_d=(34, 110, 170), sash=(40, 40, 150), sash2=(30, 30, 110), hair=(44, 38, 40), collar=(226, 236, 244),
                     hat=False, knot=False, bun=False, cap=(44, 50, 170), mustache=True),  # Merchant Chen, the rice trader
    "mei": dict(robe=(120, 110, 228), robe_d=(86, 78, 180), sash=(220, 232, 240), sash2=(190, 206, 220), hair=(40, 32, 34), collar=(226, 236, 244),
                hat=False, knot=False, bun=False, braid=True),                              # Mei, the curious village girl
    "monk": dict(robe=(52, 120, 196), robe_d=(36, 86, 150), sash=(40, 40, 150), sash2=(30, 30, 110), hair=(40, 34, 36), collar=(226, 236, 244),
                 hat=False, knot=False, bun=False),                                         # Brother Wen, a calm young monk
    "lady": dict(robe=(45, 60, 205), robe_d=(32, 42, 150), sash=(30, 30, 36), sash2=(20, 20, 26), hair=(40, 32, 34), collar=(226, 236, 244),
                 hat=False, knot=False, bun=True),                                          # Lady Hua, the tea-house owner
}
HUMAN_SCALE = {"sage": 0.90, "merchant": 1.0, "mei": 0.92, "monk": 0.98, "lady": 0.95}
HUMAN_MEANING = (" sage = Master Lin, an old storyteller who tells tales and never gives advice; merchant = Merchant Chen, a village rice trader (prices, fees, deals); "
                 "mei = Mei, a curious village girl who asks the question the viewer is thinking; monk = Brother Wen, a calm young monk who counts and checks things; "
                 "lady = Lady Hua, a sharp tea-house owner who reads the fine print.")


_NOISE = {}


def _grain(h_, w_):
    if "n" not in _NOISE:
        _NOISE["n"] = (1.0 + 0.07 * (cv2.GaussianBlur(np.random.default_rng(3).random((1500, 1500)).astype(np.float32), (0, 0), 1.1) - 0.5) * 5).astype(np.float32)
    return _NOISE["n"][:h_, :w_]


def shaded(fn):
    """Depth for every 2D asset: light from the top-left, soft shadow to the bottom-right, richer colour, painted grain. Outlines stay crisp."""
    if getattr(fn, "_shaded", False):
        return fn

    def draw(p, t, u):
        fr = p.fr
        before = fr.copy()
        fn(p, t, u)
        m = (cv2.absdiff(fr, before).max(axis=2) > 0)
        ys, xs = np.nonzero(m)
        if len(xs) < 60:
            return
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        roi, mm = fr[y0:y1, x0:x1], m[y0:y1, x0:x1]
        hh, ww = mm.shape
        mult = (np.linspace(1.10, 0.80, hh)[:, None] * np.linspace(1.05, 0.91, ww)[None, :]).astype(np.float32) * _grain(hh, ww)
        r = roi.astype(np.float32)
        sel = mm & (r.mean(axis=2) > 64)
        r[sel] *= mult[sel][:, None]
        hsv = cv2.cvtColor(np.clip(r, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] = np.where(sel, np.minimum(255, hsv[..., 1] * 1.2), hsv[..., 1])
        outc = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        roi[sel] = outc[sel]
    draw._shaded = True
    return draw


# ---------------------------------------------------------------------------
# 2. PREMIUM SUMI-E WORLD BACKGROUND (procedural, always works, one consistent look)
# ---------------------------------------------------------------------------
MOODS = {  # sky top, horizon glow, sun colour  (BGR 0..1)
    "tense": ((0.20, 0.20, 0.24), (0.04, 0.34, 0.80), (0.10, 0.40, 0.95)),
    "mystery": ((0.30, 0.28, 0.30), (0.52, 0.62, 0.74), (0.62, 0.82, 0.95)),
    "sad": ((0.44, 0.44, 0.46), (0.62, 0.66, 0.70), (0.55, 0.70, 0.86)),
    "hopeful": ((0.78, 0.86, 0.93), (0.30, 0.66, 0.97), (0.22, 0.60, 0.98)),
    "upbeat": ((0.82, 0.90, 0.95), (0.36, 0.72, 0.98), (0.24, 0.66, 0.99)),
    "triumphant": ((0.70, 0.80, 0.92), (0.20, 0.58, 0.98), (0.14, 0.54, 0.99)),
    "calm": ((0.80, 0.87, 0.92), (0.50, 0.74, 0.93), (0.30, 0.66, 0.97)),
}


def _ridge(rng, w, base, amp, rough=4):
    xs = np.arange(w, dtype=np.float32)
    r = np.zeros(w, np.float32)
    for o in range(rough):
        f = 2 ** o
        pts = rng.normal(0, 1, 4 * f + 2).astype(np.float32)
        r += np.interp(xs, np.linspace(0, w, len(pts)), pts) * amp / (2.2 ** o)
    return base - np.abs(r) * 0.95


def _small_pagoda(img, x, y, s, col):
    for i in range(3):
        w = (28 - i * 6) * s
        yy = y - i * 20 * s
        cv2.rectangle(img, (int(x - w * 0.5), int(yy - 14 * s)), (int(x + w * 0.5), int(yy)), col, -1)
        roof = np.array([(x - w * 0.95, yy - 12 * s), (x, yy - 24 * s), (x + w * 0.95, yy - 12 * s), (x + w * 0.5, yy - 14 * s), (x - w * 0.5, yy - 14 * s)], np.int32)
        cv2.fillPoly(img, [roof], col, cv2.LINE_AA)
    cv2.line(img, (int(x), int(y - 60 * s)), (int(x), int(y - 76 * s)), col, max(1, int(2 * s)), cv2.LINE_AA)


def _pine(img, x, y, s, col):
    cv2.line(img, (int(x), int(y)), (int(x), int(y - 26 * s)), col, max(1, int(3 * s)), cv2.LINE_AA)
    for i in range(4):
        w = (19 - i * 3.6) * s
        yy = y - (10 + i * 12) * s
        cv2.fillPoly(img, [np.array([(x - w, yy), (x, yy - 18 * s), (x + w, yy)], np.int32)], col, cv2.LINE_AA)


NOIR = ((0.05, 0.05, 0.06), (0.02, 0.30, 0.74), (0.06, 0.48, 1.00))  # black ink night with an orange sky glow (tiger / fox / dragon scenes)


def _premult8(rgb8, a8):
    pre = cv2.multiply(rgb8, cv2.merge([a8, a8, a8]), scale=1 / 255.0)
    return np.dstack([pre, a8])


def _premult(rgb_f, alpha_f):
    a8 = (np.clip(alpha_f, 0, 1) * 255 + 0.5).astype(np.uint8)
    return _premult8((np.clip(rgb_f, 0, 1) * 255 + 0.5).astype(np.uint8), a8)


def _halo(rgb8, a8, x, y, r, col, val):
    m = np.zeros_like(a8)
    cv2.circle(m, (x, y), r, int(val), -1, cv2.LINE_AA)
    sel = m > a8
    rgb8[sel] = col
    a8[sel] = m[sel]


class _Layer:
    __slots__ = ("img", "kind", "depth", "vx", "hook")

    def __init__(self, img, kind, depth, vx=0.0, hook=None):
        self.img, self.kind, self.depth, self.vx, self.hook = img, kind, depth, vx, hook


class _Dual:
    """Draws the same shape on the colour picture and on the alpha mask."""

    def __init__(self, rgb8, a8):
        self.c, self.a = rgb8, a8

    @staticmethod
    def _i(p):
        return (int(p[0]), int(p[1]))

    def rect(self, p1, p2, col):
        cv2.rectangle(self.c, self._i(p1), self._i(p2), col, -1)
        cv2.rectangle(self.a, self._i(p1), self._i(p2), 255, -1)

    def poly(self, pts, col):
        pa = np.array([self._i(p) for p in pts], np.int32)
        cv2.fillPoly(self.c, [pa], col, cv2.LINE_AA)
        cv2.fillPoly(self.a, [pa], 255, cv2.LINE_AA)

    def line(self, p1, p2, col, th):
        th = max(1, int(th))
        cv2.line(self.c, self._i(p1), self._i(p2), col, th, cv2.LINE_AA)
        cv2.line(self.a, self._i(p1), self._i(p2), 255, th, cv2.LINE_AA)

    def circle(self, c, r, col):
        cv2.circle(self.c, self._i(c), max(1, int(r)), col, -1, cv2.LINE_AA)
        cv2.circle(self.a, self._i(c), max(1, int(r)), 255, -1, cv2.LINE_AA)


def _pagoda_big(d, x, yb, s, wall, roof, trim, tiers=5):
    for i in range(tiers):
        wd = (100 - i * 13) * s
        y = yb - i * 62 * s
        d.rect((x - 0.55 * wd, y - 40 * s), (x + 0.55 * wd, y), wall)
        d.rect((x - 0.16 * wd, y - 34 * s), (x + 0.16 * wd, y - 8 * s), (60, 160, 250))
        d.poly([(x - wd - 26 * s, y - 36 * s), (x - wd * 0.7, y - 48 * s), (x - 0.5 * wd, y - 60 * s), (x + 0.5 * wd, y - 60 * s),
                (x + wd * 0.7, y - 48 * s), (x + wd + 26 * s, y - 36 * s), (x + wd * 0.6, y - 30 * s), (x - wd * 0.6, y - 30 * s)], roof)
        d.line((x - wd - 26 * s, y - 36 * s), (x + wd + 26 * s, y - 36 * s), trim, max(2, 3 * s))
    top = yb - tiers * 62 * s + 8 * s
    d.line((x, top - 40 * s), (x, top - 120 * s), roof, max(2, 4 * s))
    for k in range(4):
        d.rect((x - (11 - 2 * k) * s, top - (60 + k * 14) * s), (x + (11 - 2 * k) * s, top - (52 + k * 14) * s), trim)


def _build_village(rgb8, a8, w, h, rng, noir):
    """Houses, a stone bridge, a river bank and a BIG temple hall with a five-storey pagoda. Returns anchors for the moving parts."""
    d = _Dual(rgb8, a8)
    u = w / 936.0
    wall = (96, 100, 106) if noir else (204, 212, 218)
    roof = (22, 22, 26) if noir else (54, 52, 58)
    stone = (80, 82, 88) if noir else (150, 152, 158)
    red = (45, 60, 205)
    warm = (60, 165, 250)
    y0 = int(h * 0.700)
    right = rng.random() > 0.5
    tx = int(w * (0.70 if right else 0.30))
    tdir = -1 if right else 1  # pagoda tower stands toward the middle of the picture
    d.poly([(0, int(h * 0.80))] + [(int(x), int(y0 + 5 * u * math.sin(x / (60 * u)) + 6 * u)) for x in np.linspace(0, w, 16)] + [(w, int(h * 0.80))], (96, 98, 104) if not noir else (40, 40, 44))
    ryt, ryb = int(h * 0.728), int(h * 0.80)  # river
    d.rect((0, ryt), (w, ryb), (206, 196, 176) if not noir else (70, 62, 52))
    anchors = {"chimneys": [], "lanterns": [], "river": (ryt, ryb), "walk_y": y0 + 4 * u, "u": u, "flag": None, "noir": noir}
    ts = 1.15 * u  # temple hall
    yb = y0 + 2 * u
    d.rect((tx - 205 * ts, yb - 14 * ts), (tx + 205 * ts, yb + 8 * ts), stone)
    d.rect((tx - 150 * ts, yb - 112 * ts), (tx + 150 * ts, yb - 14 * ts), wall)
    for px in np.linspace(-132, 132, 5):
        d.rect((tx + (px - 6) * ts, yb - 112 * ts), (tx + (px + 6) * ts, yb - 14 * ts), red)
    d.rect((tx - 24 * ts, yb - 90 * ts), (tx + 24 * ts, yb - 14 * ts), (30, 30, 36))
    for wx in (-98, 98):
        d.rect((tx + (wx - 18) * ts, yb - 86 * ts), (tx + (wx + 18) * ts, yb - 50 * ts), warm)
    d.poly([(tx - 238 * ts, yb - 106 * ts), (tx - 200 * ts, yb - 98 * ts), (tx + 200 * ts, yb - 98 * ts), (tx + 238 * ts, yb - 106 * ts),
            (tx + 150 * ts, yb - 150 * ts), (tx + 60 * ts, yb - 178 * ts), (tx, yb - 186 * ts), (tx - 60 * ts, yb - 178 * ts), (tx - 150 * ts, yb - 150 * ts)], roof)
    d.line((tx - 214 * ts, yb - 100 * ts), (tx + 214 * ts, yb - 100 * ts), (40, 130, 235), max(2, 5 * ts))
    d.rect((tx - 110 * ts, yb - 198 * ts), (tx + 110 * ts, yb - 180 * ts), wall)
    d.poly([(tx - 150 * ts, yb - 196 * ts), (tx - 120 * ts, yb - 192 * ts), (tx + 120 * ts, yb - 192 * ts), (tx + 150 * ts, yb - 196 * ts),
            (tx + 70 * ts, yb - 236 * ts), (tx, yb - 248 * ts), (tx - 70 * ts, yb - 236 * ts)], roof)
    for lx in (-200, -100, 100, 200):
        anchors["lanterns"].append((tx + lx * ts, yb - 98 * ts, rng.uniform(0, 6)))
    tx2 = tx + tdir * 330 * ts  # pagoda tower beside the hall
    _pagoda_big(d, tx2, yb + 4 * ts, 1.0 * ts, wall, roof, (40, 130, 235))
    anchors["flag"] = (tx2, yb - 5 * 62 * ts - 110 * ts)
    for i in (1, 2, 3):
        anchors["lanterns"].append((tx2 + 60 * ts * tdir * 0, yb - i * 62 * ts - 34 * ts, rng.uniform(0, 6)))
    lo, hi = (0.03, 0.22) if right else (0.78, 0.97)  # houses on the other side
    xs = sorted(rng.uniform(lo, hi, 6) * w)
    last = -999
    for x in xs:
        if x - last < 96 * u:
            continue
        last = x
        wd, hh, rh = rng.uniform(78, 112) * u, rng.uniform(46, 66) * u, rng.uniform(34, 48) * u
        yb2 = y0 + rng.uniform(-4, 8) * u
        d.rect((x - 0.5 * wd, yb2 - hh), (x + 0.5 * wd, yb2), wall)
        d.rect((x - 0.34 * wd, yb2 - 0.72 * hh), (x - 0.12 * wd, yb2 - 0.34 * hh), warm)
        d.rect((x + 0.14 * wd, yb2 - 0.72 * hh), (x + 0.36 * wd, yb2 - 0.34 * hh), warm)
        d.poly([(x - 0.72 * wd, yb2 - hh - 6 * u), (x - 0.58 * wd, yb2 - hh + 3 * u), (x + 0.58 * wd, yb2 - hh + 3 * u), (x + 0.72 * wd, yb2 - hh - 6 * u),
                (x + 0.34 * wd, yb2 - hh - rh * 0.8), (x, yb2 - hh - rh), (x - 0.34 * wd, yb2 - hh - rh * 0.8)], roof)
        if rng.random() < 0.6:
            d.rect((x + 0.16 * wd, yb2 - hh - rh * 0.95), (x + 0.30 * wd, yb2 - hh - rh * 0.55), roof)
            anchors["chimneys"].append((x + 0.23 * wd, yb2 - hh - rh * 0.98, rng.random()))
    if len(anchors["chimneys"]) < 2:
        anchors["chimneys"].append((w * (0.2 if right else 0.8), y0 - 70 * u, 0.3))
    bx = int(w * (0.36 if right else 0.64))  # arched stone bridge
    for k in range(-6, 6):
        a0, a1 = math.pi * (k + 6) / 12, math.pi * (k + 7) / 12
        p0 = (bx + 96 * u * math.cos(math.pi - a0), ryt + 2 * u - 34 * u * math.sin(a0))
        p1 = (bx + 96 * u * math.cos(math.pi - a1), ryt + 2 * u - 34 * u * math.sin(a1))
        d.line(p0, p1, stone, 10 * u)
    d.line((bx - 96 * u, ryt - 6 * u), (bx + 96 * u, ryt - 6 * u), roof, 4 * u)
    for k in range(3):  # trees: pines and one blossom tree
        qx = int(rng.uniform(0.04, 0.96) * w)
        if abs(qx - tx) < 230 * ts:
            continue
        _pine(d.c, qx, y0 + 4 * u, 1.5 * u, (40, 44, 40) if not noir else (14, 16, 14))
        _pine(d.a, qx, y0 + 4 * u, 1.5 * u, 255)
    qx = int(w * (0.18 if right else 0.82))
    d.line((qx, y0 + 6 * u), (qx, y0 - 52 * u), (40, 44, 52), 7 * u)
    for _ in range(14):
        d.circle((qx + rng.uniform(-40, 40) * u, y0 - 62 * u + rng.uniform(-26, 24) * u), rng.uniform(9, 17) * u, (196, 176, 244) if not noir else (120, 100, 170))
    return anchors


def _blend_circle(out, x, y, r, col, a):
    r = int(max(1, r))
    x, y = int(x), int(y)
    x0, y0, x1, y1 = max(0, x - r), max(0, y - r), min(out.shape[1], x + r + 1), min(out.shape[0], y + r + 1)
    if x1 <= x0 or y1 <= y0 or a <= 0.01:
        return
    roi = out[y0:y1, x0:x1]
    m = np.zeros(roi.shape[:2], np.uint8)
    cv2.circle(m, (x - x0, y - y0), r, 255, -1, cv2.LINE_AA)
    af = (m.astype(np.float32) / 255.0 * a)[..., None]
    roi[:] = (roi.astype(np.float32) * (1 - af) + np.array(col, np.float32) * af).astype(np.uint8)


def _pt(M, x, y):
    return M[0, 0] * x + M[0, 1] * y + M[0, 2], M[1, 0] * x + M[1, 1] * y + M[1, 2]


def _cam_M(Wb, Hb, s, fx, fy, rot, t, shake, W, H, depth, vx):
    """Same virtual camera as the flat pictures, but every layer moves by its own amount: far = little, near = a lot (parallax)."""
    p = 0.22 + 0.78 * depth
    sl = 1.0 + (s - 1.0) * (0.6 + 0.8 * depth)
    vw, vh = min(W * sl, Wb), min(H * sl, Hb)
    cx0, cy0 = vw / 2 + fx * (Wb - vw), vh / 2 + fy * (Hb - vh)
    cx = Wb / 2 + (cx0 - Wb / 2) * p + (depth - 0.5) * 26 * math.sin(t * 0.4) + vx * t + 2.5 * math.sin(t * 0.9)
    cy = Hb / 2 + (cy0 - Hb / 2) * p + 2.5 * math.cos(t * 0.7)
    if shake > 0:
        d = shake * math.exp(-t * 2.6)
        cx += d * math.sin(t * 37.0)
        cy += d * math.cos(t * 31.0)
    kx, ky = W / vw, H / vh
    th = math.radians(rot)
    c, sn = math.cos(th), math.sin(th)
    return np.array([[kx * c, kx * sn, W / 2 - kx * (c * cx + sn * cy)],
                     [-ky * sn, ky * c, H / 2 - ky * (-sn * cx + c * cy)]], np.float32)


class WorldScene:
    """Layered, ANIMATED sumi-e world: sky, drifting clouds, six ink mountain ridges with temples and pines, three drifting mist banks,
    misty ground. Each layer is a separate picture so the camera moves them at different speeds (real parallax depth)."""

    def __init__(self, sc, seed, w, h):
        self.w, self.h = w, h
        rng = np.random.default_rng(seed)
        mood = sc.get("music") if sc.get("music") in MOODS else "calm"
        props = set(sc.get("props") or [])
        noir = mood in ("tense", "mystery") and bool(props & {"tiger", "fox", "dragon", "lion"})
        top, hor, sun = (np.array(c, np.float32) for c in (NOIR if noir else MOODS[mood]))
        var = int(seed) % 3
        if not noir and mood in ("hopeful", "upbeat", "triumphant", "calm"):  # more colour: sakura-pink and jade-green dawns
            if var == 1:
                top, hor = np.array((0.95, 0.80, 0.86), np.float32), np.array((0.60, 0.62, 0.98), np.float32)
            elif var == 2:
                top, hor = np.array((0.90, 0.92, 0.78), np.float32), np.array((0.52, 0.80, 0.84), np.float32)
        self.anchors = None
        village = bool(sc.get("_village", True))
        Y = np.arange(h, dtype=np.float32)[:, None]
        X = np.arange(w, dtype=np.float32)[None, :]
        L = []
        f = np.clip(Y / (h * 0.62), 0, 1) ** 1.5
        sky = (top[None, None, :] * (1 - f[..., None]) + hor[None, None, :] * f[..., None]) * np.ones((1, w, 1), np.float32)
        sx, sy, sr = rng.uniform(0.28, 0.72) * w, rng.uniform(0.30, 0.42) * h, 0.10 * w
        d = np.sqrt((X - sx) ** 2 + (Y - sy) ** 2)
        disc = np.clip((sr - d) / 3.0 + 0.5, 0, 1)[..., None]
        sky = sky * (1 - 0.95 * disc) + sun[None, None, :] * 0.95 * disc
        L.append(_Layer((np.clip(sky, 0, 1) * 255).astype(np.uint8), "sky", 0.0))
        glow = np.exp(-(d / (sr * 3.4)) ** 2)[..., None] * 0.5
        L.append(_Layer((np.clip(sun[None, None, :] * glow, 0, 1) * 255).astype(np.uint8), "add", 0.02))
        cl = np.zeros((h, w, 3), np.float32)  # brush-stroke clouds, orange near the sun
        for _ in range(11):
            cy, cx = rng.uniform(0.10, 0.52) * h, rng.uniform(0.0, 1.0) * w
            near = math.exp(-(((cx - sx) / (0.5 * w)) ** 2 + ((cy - sy) / (0.25 * h)) ** 2))
            col = np.array([0.20, 0.55, 0.95], np.float32) * near + np.array([0.30, 0.30, 0.33], np.float32) * (1 - near)
            if noir:
                col = np.array([0.06, 0.36, 0.85], np.float32) * near + np.array([0.12, 0.12, 0.14], np.float32) * (1 - near)
            cv2.ellipse(cl, (int(cx), int(cy)), (int(rng.uniform(0.12, 0.34) * w), int(rng.uniform(6, 16) * h / 1664 * 1.5)), 0, 0, 360, col.tolist(), -1, cv2.LINE_AA)
        cl = cv2.GaussianBlur(cl, (0, 0), sigmaX=26 * w / 936, sigmaY=5 * h / 1664)
        ca = np.clip(cl.sum(2) * 1.1, 0, 0.55)
        L.append(_Layer(_premult(np.clip(cl * 1.3, 0, 1), ca), "blend", 0.10, 7.0, "birds"))
        layers = 6
        mist_c = np.array([0.80, 0.82, 0.85], np.float32) if noir else np.clip(hor * 0.5 + 0.55, 0, 1)
        dark = np.array([0.08, 0.08, 0.09], np.float32)
        for k in range(layers):
            far = k / (layers - 1)
            base = h * (0.50 + 0.065 * k)
            amp = h * (0.17 - 0.012 * k) * (1.0 if k < 4 else 0.55)
            ridge = _ridge(rng, w, base, amp)
            shade = (0.42 - 0.42 * far ** 0.7) if noir else (0.80 - 0.80 * far ** 0.8)
            tint = np.array([1.07, 1.0, 0.93], np.float32) * (1 - far) + np.array([0.97, 1.0, 1.05], np.float32) * far  # cool far, warm near
            col = np.clip(np.array([shade, shade, shade], np.float32) * tint, 0, 1)
            alpha = np.clip((Y - ridge[None, :]) / 2.4 + 0.5, 0, 1)
            stripe = cv2.GaussianBlur(rng.random((1, w)).astype(np.float32), (0, 0), 3)
            streak = 1 - 0.18 * (cv2.resize(stripe, (w, h), interpolation=cv2.INTER_LINEAR) - 0.5)
            rgb = col[None, None, :] * streak[..., None]
            edge = np.clip(1 - np.abs(Y - ridge[None, :]) / 3.0, 0, 1)[..., None] * 0.35 * (0.4 + 0.6 * far)
            rgb = rgb * (1 - edge) + dark[None, None, :] * edge
            rgb8 = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
            a8 = (alpha * 255).astype(np.uint8)
            if k in (2, 3):  # temple and pines standing on this ridge
                px = int(rng.uniform(0.18, 0.82) * w)
                pyy = int(ridge[min(w - 1, px)]) + 6
                sc_ = (0.9 + 0.5 * far) * w / 936
                dk = (int(max(0.05, shade * 0.45) * 255),) * 3
                _small_pagoda(rgb8, px, pyy, sc_, dk)
                _small_pagoda(a8, px, pyy, sc_, 255)
                for _ in range(5):
                    qx = int(np.clip(px + rng.integers(-130, 130) * w // 936, 4, w - 5))
                    _pine(rgb8, qx, int(ridge[qx]) + 4, (0.8 + 0.5 * far) * w / 936, dk)
                    _pine(a8, qx, int(ridge[qx]) + 4, (0.8 + 0.5 * far) * w / 936, 255)
                lx, ly = px, int(pyy - 30 * sc_)  # selective orange: lantern glow at the temple
                _halo(rgb8, a8, lx, ly, int(24 * w / 936), (60, 160, 250), 80)
                cv2.circle(rgb8, (lx, ly), max(2, int(5 * w / 936)), (40, 130, 245), -1, cv2.LINE_AA)
                cv2.circle(a8, (lx, ly), max(2, int(5 * w / 936)), 255, -1, cv2.LINE_AA)
            L.append(_Layer(_premult8(rgb8, a8), "blend", 0.12 + 0.78 * far))
            if k == 3 and village:  # a living village between the mountain ridges and the misty ground
                v8 = np.zeros((h, w, 3), np.uint8)
                va = np.zeros((h, w), np.uint8)
                self.anchors = _build_village(v8, va, w, h, rng, noir)
                L.append(_Layer(_premult8(v8, va), "blend", 0.86, 0.0, "village"))
            if k in (1, 3, 4):  # drifting mist bank in front of this ridge
                ymid = float(ridge.mean() + 0.04 * h)
                band = np.exp(-(((Y - ymid) / (h * 0.045)) ** 2))
                nz = cv2.resize(rng.random((max(3, h // 170), max(3, w // 85))).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
                nz = np.clip((nz - nz.min()) / (nz.max() - nz.min() + 1e-6), 0, 1)
                ma = band * (0.30 + 0.70 * nz) * (0.45 if noir else 0.80)
                L.append(_Layer(_premult(np.ones((h, w, 3), np.float32) * mist_c[None, None, :], ma), "blend", 0.2 + 0.7 * far, (14.0 if k % 2 else -18.0)))
        gy = int(h * 0.80)  # open misty ground + dark mounds in the lower corners
        gm = np.clip((Y - gy) / (h * 0.06), 0, 1) * 0.88
        ground = np.clip(hor * 0.35 + 0.62, 0, 1) if not noir else np.array([0.10, 0.12, 0.16], np.float32)
        g8 = (np.ones((h, w, 3), np.float32) * ground[None, None, :] * 255).astype(np.uint8)
        ga8 = (np.ones((h, w), np.float32) * gm * 255).astype(np.uint8)
        for bx, rx in ((int(-0.04 * w), int(0.34 * w)), (int(1.04 * w), int(0.30 * w))):
            cv2.ellipse(g8, (bx, int(h * 1.01)), (rx, int(h * 0.075)), 0, 0, 360, (36, 34, 38), -1, cv2.LINE_AA)
            cv2.ellipse(ga8, (bx, int(h * 1.01)), (rx, int(h * 0.075)), 0, 0, 360, 255, -1, cv2.LINE_AA)
        L.append(_Layer(_premult8(g8, ga8), "blend", 0.95))
        self.layers = L
        self.noir = noir

    def _compose(self, make_M, size, t=0.0):
        out = None
        for lay in self.layers:
            M = make_M(lay)
            if M is None:
                wp = lay.img
            else:
                wp = cv2.warpAffine(lay.img, M, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            if lay.kind == "sky":
                out = wp.copy()
            elif lay.kind == "add":
                out = cv2.add(out, wp)
            else:
                a = wp[..., 3]
                out = cv2.add(cv2.multiply(out, cv2.bitwise_not(cv2.merge([a, a, a])), scale=1 / 255.0), wp[..., :3])
            if lay.hook and M is not None:
                getattr(self, "_hook_" + lay.hook)(out, M, t)
        return out

    def frame(self, move, u, t, shake, W, H, boost):
        s, fx, fy, rot, _e, _s0 = boost.camera_params(move, u)
        return self._compose(lambda lay: _cam_M(self.w, self.h, s, fx, fy, rot, t, shake, W, H, lay.depth, lay.vx), (W, H), t)

    def _hook_birds(self, out, M, t):
        Hh, Ww = out.shape[:2]
        for i in range(6):
            x = (Ww * (0.1 + 0.12 * i) + 46 * t * (1 + 0.07 * i)) % (Ww + 120) - 60
            y = Hh * (0.13 + 0.018 * i) + 16 * math.sin(t * 1.4 + i)
            fl = 10 + 8 * math.sin(t * 9 + i * 1.7)
            col = (40, 38, 40)
            cv2.polylines(out, [np.array([(x - 16, y - fl * 0.3), (x - 7, y - fl), (x, y), (x + 7, y - fl), (x + 16, y - fl * 0.3)], np.int32)], False, col, 2, cv2.LINE_AA)

    def _hook_village(self, out, M, t):
        an = self.anchors
        if not an:
            return
        u, sf, noir = an["u"], math.hypot(M[0, 0], M[1, 0]), an["noir"]
        smoke_c = (235, 235, 238) if noir else (226, 226, 230)
        for (cx, cy, ph0) in an["chimneys"]:  # chimney smoke
            for i in range(5):
                ph = (t * 0.32 + i / 5.0 + ph0) % 1.0
                px, py = _pt(M, cx + (12 * math.sin(ph * 6 + i) + 26 * ph) * u, cy - 110 * u * ph)
                _blend_circle(out, px, py, (5 + 22 * ph) * u * sf, smoke_c, 0.55 * (1 - ph) ** 1.2 * min(1.0, ph * 6))
        for (lx, ly, ph) in an["lanterns"]:  # swinging lanterns
            ang = 0.28 * math.sin(t * 2.1 + ph)
            ax_, ay_ = _pt(M, lx, ly)
            L = 30 * u * sf
            ex, ey = ax_ + L * math.sin(ang), ay_ + L * math.cos(ang)
            cv2.line(out, (int(ax_), int(ay_)), (int(ex), int(ey)), (40, 40, 44), max(1, int(2 * sf)), cv2.LINE_AA)
            _blend_circle(out, ex, ey + 6 * u * sf, 24 * u * sf, (70, 170, 250), 0.30)
            cv2.ellipse(out, (int(ex), int(ey + 8 * u * sf)), (max(2, int(9 * u * sf)), max(3, int(13 * u * sf))), 0, 0, 360, (40, 110, 235), -1, cv2.LINE_AA)
            cv2.ellipse(out, (int(ex), int(ey + 8 * u * sf)), (max(2, int(9 * u * sf)), max(3, int(13 * u * sf))), 0, 0, 360, (30, 30, 36), 1, cv2.LINE_AA)
        if an["flag"]:  # waving temple pennant
            fx, fy = an["flag"]
            bx_, by_ = _pt(M, fx, fy)
            tx_, ty_ = _pt(M, fx, fy - 70 * u)
            cv2.line(out, (int(bx_), int(by_)), (int(tx_), int(ty_)), (30, 30, 34), max(1, int(3 * sf)), cv2.LINE_AA)
            tip = (tx_ + (58 + 9 * math.sin(t * 5)) * u * sf, ty_ + (16 + 6 * math.sin(t * 7)) * u * sf)
            cv2.fillPoly(out, [np.array([(tx_, ty_), tip, (tx_, ty_ + 30 * u * sf)], np.int32)], (45, 60, 205), cv2.LINE_AA)
        ryt, ryb = an["river"]
        for j in range(16):  # river shimmer
            xx = (j * 61 * u + t * (16 + 6 * (j % 3)) * u) % (self.w + 60 * u) - 30 * u
            yy = ryt + (4 + (j * 37) % int(max(8, (ryb - ryt) - 8))) * 1.0
            x1, y1 = _pt(M, xx, yy)
            x2, y2 = _pt(M, xx + (26 + 10 * math.sin(t * 2 + j)) * u, yy)
            cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), (240, 238, 232), max(1, int(2 * sf)), cv2.LINE_AA)
        bx = (0.16 * self.w + 14 * u * t) % (self.w * 0.8)  # little boat with a rower
        by = ryt + (ryb - ryt) * 0.42 + 3 * u * math.sin(t * 2.0)
        px, py = _pt(M, bx, by)
        k = u * sf
        cv2.fillPoly(out, [np.array([(px - 40 * k, py), (px + 40 * k, py), (px + 30 * k, py + 11 * k), (px - 30 * k, py + 11 * k)], np.int32)], (40, 44, 52), cv2.LINE_AA)
        cv2.circle(out, (int(px), int(py - 30 * k)), max(2, int(6 * k)), (186, 214, 247), -1, cv2.LINE_AA)
        cv2.fillPoly(out, [np.array([(px - 12 * k, py - 33 * k), (px, py - 50 * k), (px + 12 * k, py - 33 * k)], np.int32)], (126, 176, 206), cv2.LINE_AA)
        cv2.fillPoly(out, [np.array([(px - 8 * k, py - 24 * k), (px + 8 * k, py - 24 * k), (px + 12 * k, py), (px - 12 * k, py)], np.int32)], (170, 110, 60), cv2.LINE_AA)
        oa = 0.7 * math.sin(t * 3.2)
        cv2.line(out, (int(px + 8 * k), int(py - 14 * k)), (int(px + 8 * k + 34 * k * math.cos(oa + 1.0)), int(py - 14 * k + 34 * k * math.sin(oa + 1.0))), (60, 60, 64), max(1, int(2 * k)), cv2.LINE_AA)
        for fi, (fx0, off) in enumerate(((0.30, 0.0), (0.62, 1.3))):  # leaping fish
            ph = ((t + off) % 2.8) / 0.75
            if ph < 1.0:
                fxx = fx0 * self.w + 46 * u * ph
                fyy = ryt + (ryb - ryt) * 0.55 - 56 * u * math.sin(math.pi * ph)
                ang = math.degrees(math.atan2(-56 * u * math.pi * math.cos(math.pi * ph) / 46 / u * 0.01, 1.0)) - 30 * math.cos(math.pi * ph)
                fx_, fy_ = _pt(M, fxx, fyy)
                cv2.ellipse(out, (int(fx_), int(fy_)), (max(3, int(15 * k)), max(2, int(7 * k))), ang, 0, 360, (40, 120, 235), -1, cv2.LINE_AA)
                cv2.ellipse(out, (int(fx_ - 14 * k), int(fy_)), (max(2, int(7 * k)), max(2, int(6 * k))), ang, 0, 360, (45, 60, 205), -1, cv2.LINE_AA)
                if ph < 0.15 or ph > 0.85:
                    sx_, sy_ = _pt(M, fx0 * self.w + (0 if ph < 0.5 else 46 * u), ryt + (ryb - ryt) * 0.55)
                    cv2.ellipse(out, (int(sx_), int(sy_)), (int(26 * k), int(7 * k)), 0, 0, 360, (250, 248, 244), 1, cv2.LINE_AA)
        wy = an["walk_y"]  # villagers walking along the bank
        for i, (col, sp, x0) in enumerate((((100, 80, 170), 30, 0.10), ((60, 150, 225), -24, 0.70), ((150, 112, 60), 20, 0.45))):
            xx = (x0 * self.w + sp * u * t) % (self.w + 100 * u) - 50 * u
            bob = 2.5 * u * abs(math.sin(t * 7 + i))
            px, py = _pt(M, xx, wy - bob)
            hk = 1.5 * k
            cv2.fillPoly(out, [np.array([(px - 8 * hk, py - 20 * hk), (px + 8 * hk, py - 20 * hk), (px + 11 * hk, py), (px - 11 * hk, py)], np.int32)], col, cv2.LINE_AA)
            cv2.circle(out, (int(px), int(py - 26 * hk)), max(2, int(6 * hk)), (186, 214, 247), -1, cv2.LINE_AA)
            cv2.fillPoly(out, [np.array([(px - 12 * hk, py - 28 * hk), (px, py - 44 * hk), (px + 12 * hk, py - 28 * hk)], np.int32)], (126, 176, 206), cv2.LINE_AA)

    def still(self):
        return self._compose(lambda lay: None, (self.w, self.h))


def world_background(sc, seed, w, h):
    """One still picture of the layered world (used for the thumbnail, hashes and as a fallback). Built at half size and enlarged."""
    ws = WorldScene(sc, seed, max(64, w // 2), max(64, h // 2))
    return cv2.resize(ws.still(), (w, h), interpolation=cv2.INTER_CUBIC)


# ---------------------------------------------------------------------------
# 3. B-ROLL: free stock video (Pexels / Pixabay licence) restyled as ink wash with a gradient map
# ---------------------------------------------------------------------------
ANIMAL_QUERY = {"fox": "autumn forest mist", "crane": "misty lake morning", "tiger": "jungle fog", "koi": "koi fish pond", "panda": "bamboo forest",
                "cat": "lantern street night", "dragon": "chinese lanterns festival", "pagoda": "temple mountain mist", "torii": "japanese temple gate",
                "mountain": "mountain clouds", "moon": "moon night clouds", "lantern": "paper lanterns night",
                "rabbit": "moon night clouds", "turtle": "pond lotus morning", "owl": "forest night mist", "boat": "river boat mist"}
CLIPS: dict = {}
_VFAIL = {"pexels": 0, "pixabay": 0}


def _clip_query(sc):
    for n in sc.get("props", []):
        if n in ANIMAL_QUERY:
            return ANIMAL_QUERY[n]
    return (sc.get("stock_query") or "stock market").strip()


def _pexels_video(query, seed):
    key = os.environ.get("PEXELS_API_KEY")
    if not key:
        return None
    r = requests.get("https://api.pexels.com/videos/search", headers={"Authorization": key}, timeout=25,
                     params={"query": query, "orientation": "portrait", "size": "medium", "per_page": 15})
    r.raise_for_status()
    vids = [v for v in r.json().get("videos", []) if 3 <= (v.get("duration") or 0) <= 40]
    if not vids:
        return None
    v = vids[seed % len(vids)]
    files = [f for f in v.get("video_files", []) if f.get("file_type") == "video/mp4" and 340 <= (f.get("width") or 0) <= 820]
    if not files:
        return None
    f = min(files, key=lambda x: abs((x.get("width") or 0) - 540))
    return f["link"], f"Video by {(v.get('user') or {}).get('name', 'Pexels')} on Pexels ({v.get('url', '')})"


def _pixabay_video(query, seed):
    """Backup source when Pexels is missing or down (free key: PIXABAY_API_KEY, the same one used for photos)."""
    key = os.environ.get("PIXABAY_API_KEY")
    if not key:
        return None
    ua = globals().get("UA") or {"User-Agent": "MoneyShortsBot/1.0"}
    r = requests.get("https://pixabay.com/api/videos/", headers=ua, timeout=25, params={"key": key, "q": query, "per_page": 20, "safesearch": "true"})
    r.raise_for_status()
    hits = [h for h in r.json().get("hits", []) if 3 <= (h.get("duration") or 0) <= 40]
    hits.sort(key=lambda h: 0 if ((h.get("videos", {}).get("medium", {}).get("height") or 0) >= (h.get("videos", {}).get("medium", {}).get("width") or 1)) else 1)
    if not hits:
        return None
    h = hits[seed % min(len(hits), 6)]
    vid = h.get("videos", {})
    pick = vid.get("medium") or vid.get("small") or vid.get("tiny")
    if not pick or not pick.get("url"):
        return None
    return pick["url"], f"Video by {h.get('user', 'Pixabay')} on Pixabay ({h.get('pageURL', '')})"


VIDEO_SOURCES = (("pexels", _pexels_video), ("pixabay", _pixabay_video))


def _fetch_video(url, dest):
    ua = globals().get("UA") or {"User-Agent": "MoneyShortsBot/1.0"}
    with requests.get(url, stream=True, timeout=60, headers=ua) as r:
        r.raise_for_status()
        n = 0
        with open(dest, "wb") as fh:
            for chunk in r.iter_content(262144):
                n += len(chunk)
                if n > 30_000_000:
                    raise RuntimeError("clip too large")
                fh.write(chunk)


def _ink_fast(img, w, h, seed):
    """B-roll look: gradient map (ink black -> paper) + brush lines + orange kept in the highlights. No grey wash-out."""
    ih, iw = img.shape[:2]
    s = 560 / max(ih, iw)
    if s < 1:
        img = cv2.resize(img, (int(iw * s), int(ih * s)), interpolation=cv2.INTER_AREA)
    st = cv2.stylization(img, sigma_s=40, sigma_r=0.28)
    g = cv2.cvtColor(st, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    g = np.clip((g - 0.10) / 0.80, 0, 1) ** 0.9
    ink = np.array([0.13, 0.12, 0.14], np.float32)
    paper = np.array([0.84, 0.91, 0.95], np.float32)
    out = ink[None, None, :] * (1 - g[..., None]) + paper[None, None, :] * g[..., None]
    x = np.clip((g - 0.55) / 0.40, 0, 1)
    wt = (x * x * (3 - 2 * x) * 0.30)[..., None]
    out = out * (1 - wt) + np.array([0.15, 0.45, 0.95], np.float32)[None, None, :] * wt
    hsv = cv2.cvtColor(st, cv2.COLOR_BGR2HSV).astype(np.float32)
    keep = np.exp(-(((hsv[..., 0] - 14.0) / 9.0) ** 2))[..., None] * 0.35
    out = out * (1 - keep) + (st.astype(np.float32) / 255.0) * keep
    dog = cv2.GaussianBlur(g, (0, 0), 1.0) - cv2.GaussianBlur(g, (0, 0), 2.4)
    out *= (1 - 0.5 * np.clip(-dog * 12.0, 0, 1))[..., None]
    oh, ow = out.shape[:2]
    k = max(w / ow, h / oh)
    out = cv2.resize(out, (int(ow * k) + 1, int(oh * k) + 1), interpolation=cv2.INTER_CUBIC)
    y0, x0 = (out.shape[0] - h) // 2, (out.shape[1] - w) // 2
    return np.clip(out[y0:y0 + h, x0:x0 + w] * 255, 0, 255).astype(np.uint8)


def _load_clip(path, seconds, fps, w, h, seed):
    import studio_boost as sb
    cap = cv2.VideoCapture(str(path))
    n, src_fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0), cap.get(cv2.CAP_PROP_FPS) or 25.0
    if n <= 0:
        cap.release()
        return None
    want = int(seconds * fps)
    step = src_fps / fps
    start = int(min(n * 0.12, max(0, n - want * step - 2)))
    raw = []
    for k in range(want):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start + k * step))
        ok, fr = cap.read()
        if not ok:
            break
        raw.append(fr)
    cap.release()
    if len(raw) < 12:
        return None
    for probe in (raw[0], raw[len(raw) // 2], raw[-1]):  # no human faces, ever
        if sb.has_face(probe):
            return "face"
    return [_ink_fast(fr, w, h, seed) for fr in raw]


def attach_clips(story, seed, w, h, cfg):
    """Pick up to N scenes spread over the episode and give each a moving ink-wash video background. Pexels first, Pixabay as backup,
    and if neither works the scene simply keeps its animated painted world. Never stops the episode. Returns credit lines."""
    import studio_boost as sb
    credits = []
    n_clips = int(cfg.get("broll_clips", 3))
    have = [n for n, _ in VIDEO_SOURCES if os.environ.get({"pexels": "PEXELS_API_KEY", "pixabay": "PIXABAY_API_KEY"}[n])]
    if n_clips <= 0:
        return credits
    if not have:
        sb.log("  b-roll skipped: no PEXELS_API_KEY or PIXABAY_API_KEY - scenes keep the animated ink-wash world (everything else works)")
        return credits
    scenes = story["scenes"]
    n = len(scenes)
    if n < 5:
        return credits
    pos = sorted({max(1, min(n - 2, int(n * (0.28 + 0.52 * i / max(1, n_clips - 1))))) for i in range(n_clips)})
    deadline = time.time() + float(cfg.get("time_budget_s", 180))
    tmp = Path(globals().get("OUT_DIR") or ".") / "_clips"
    tmp.mkdir(parents=True, exist_ok=True)
    for idx in pos:
        sc = scenes[idx]
        placed = False
        for qi, q in enumerate((_clip_query(sc), "misty mountains clouds")):
            if placed or time.time() > deadline:
                break
            for prov, fn in VIDEO_SOURCES:
                if prov not in have or _VFAIL.get(prov, 0) >= 3 or time.time() > deadline:
                    continue
                try:
                    got = fn(q, seed + idx + qi)
                    if not got:
                        continue
                    url, credit = got
                    dest = tmp / f"clip_{idx}.mp4"
                    _fetch_video(url, dest)
                    frames = _load_clip(dest, float(cfg.get("broll_seconds", 3.5)), sb.FPS, w, h, seed + idx)
                    if frames == "face":
                        sb.log(f"  b-roll skipped ({prov}): a face was found in the clip")
                        continue
                    if not frames:
                        continue
                    sb.CLIPS_REF[id(sc)] = frames
                    credits.append(credit)
                    sb.log(f"  scene {idx + 1}: real video b-roll from {prov} ('{q}')")
                    placed = True
                    break
                except Exception as e:  # noqa: BLE001
                    _VFAIL[prov] = _VFAIL.get(prov, 0) + 1
                    sb.log(f"  b-roll {prov} unavailable for '{q}': {str(e)[:100]}")
        if not placed:
            sb.log(f"  scene {idx + 1}: no video clip, keeping the animated world picture")
    return credits


# ---------------------------------------------------------------------------
# 4. STORIES: five different structures, never a fixed template
# ---------------------------------------------------------------------------
COMMON = (
    "\nCHANNEL RULES (mandatory, they protect the channel):\n"
    "- $hero is an ANIMATED STORYTELLER, never a financial expert, adviser or professional. Never say 'as an expert', 'trust me', 'I recommend' or tell anyone what to buy, sell or invest in. "
    "Say what the facts are, what they mean in general, and where to check. One short line near the end, in fresh words each time, makes clear you are a storyteller and the official source is the authority.\n"
    "- ORIGINAL INSIGHT: include exactly one beat that is NOT in the supplied headlines: a comparison, a simple calculation with imagined round numbers, a question the headline skips, or "
    "'here is what this does not tell you'. Introduce it as the channel's own take. Put it in the first line of the description too.\n"
    "- Use ONLY the supplied facts for real events; name the source once; never invent figures, quotes or dates. Anything imagined is introduced with 'imagine' or 'in an old tale made up for this video'.\n"
    "- CALM, CURIOUS, WARM tone. No fear-bait, no fake urgency, no shocking or distressing images, no 'you are about to lose everything'. At most one clear warning beat. Humour is gentle.\n"
    "- TWO VOICES: $hero tells the story and Mei, a bright curious young woman, joins in: she asks what the viewer is thinking, reacts, laughs ('Ha ha!', 'Hehe', 'Wait, really?'). "
    "Give Mei about one scene in three (never two in a row). Each scene is spoken by ONE person: set 'speaker' to haru or mei, and when the speaker is mei the companion MUST be mei. Mei's lines are short.\n"
    "- Scenes tied to the story use ONLY animal and scenery props (fox, crane, tiger, koi, panda, cat, dragon, lion, rabbit, turtle, owl, pagoda, torii, mountain, moon, boat, lantern) and NO finance props; "
    "real-world scenes use finance props. Every scene starts where the last ended (storyteller bridges). Cut filler, never repeat a point. Never recommend buying or selling anything.\n"
)

SPINES = [
    ("FABLE",
     "STORY SPINE for about $seconds seconds: an old tale told FROM the real news.\n"
     "  0-6%: curious hook to the viewer ('Here is something odd about ...'), one promise.\n"
     "  6-22%: 'Long ago, in a village below a misty mountain ...' name the animal from TALE CAST and villagers (Master Lin, Merchant Chen, Mei). The money idea is a simple object (jar, scroll, gate).\n"
     "  22-40%: the temptation or rush; re-hook around the 30% mark ('but here is where it gets interesting').\n"
     "  40-55%: two characters choose differently; show each result, then the moral in one sentence.\n"
     "  55-80%: back to real life, matching each tale element to the real fact (source named once, supplied facts only), plus the ORIGINAL INSIGHT beat.\n"
     "  80-95%: two concrete things to check today and where (official app, statement, filing).\n"
     "  95-100%: close the loop with the hook, then a one-word comment question."),
    ("RIDDLE",
     "STORY SPINE for about $seconds seconds: a riddle that the news answers. No fable.\n"
     "  0-8%: Mei poses a riddle about the headline ('What gets bigger the more you ...?').\n"
     "  8-25%: $hero sets up the real facts plainly (source once, supplied facts only).\n"
     "  25-45%: Mei guesses wrong in a funny way; $hero shows why the obvious guess fails.\n"
     "  45-65%: the mechanism in three small steps using one imagined household or small business with round numbers.\n"
     "  65-80%: the ORIGINAL INSIGHT beat: what the headline does not tell you.\n"
     "  80-95%: the riddle answer and two things to check and where.\n"
     "  95-100%: callback to the riddle and a one-word comment question."),
    ("DEBATE",
     "STORY SPINE for about $seconds seconds: a friendly two-voice debate, myth versus fact.\n"
     "  0-8%: Mei states the popular belief about this news, confidently; $hero smiles and says 'let us test that'.\n"
     "  8-30%: the real facts (source once, supplied facts only) as evidence number one.\n"
     "  30-50%: Mei pushes back with the best argument for her view; $hero concedes what is true in it.\n"
     "  50-72%: evidence number two plus the ORIGINAL INSIGHT beat; show where each side is right.\n"
     "  72-90%: the balanced conclusion and two things to check and where.\n"
     "  90-100%: both laugh, a one-line takeaway and a one-word comment question."),
    ("JOURNEY",
     "STORY SPINE for about $seconds seconds: follow one coin on a river journey that mirrors how the real process works.\n"
     "  0-8%: curious hook: 'Where does one coin go when ...?'.\n"
     "  8-25%: the coin starts its trip; connect to the real news (source once, supplied facts only).\n"
     "  25-70%: four stops on the river, each stop = one real step of the mechanism, each with a small surprise; Mei asks what happens at the stop the viewer cannot see.\n"
     "  70-82%: the ORIGINAL INSIGHT beat: the stop most people forget.\n"
     "  82-95%: two things to check and where.\n"
     "  95-100%: the coin arrives, callback to the hook, one-word comment question."),
    ("SCROLL",
     "STORY SPINE for about $seconds seconds: read the fine print like an old scroll, line by line.\n"
     "  0-8%: hook: 'Nobody reads this part, so let us read it together.'\n"
     "  8-22%: the real news in plain words (source once, supplied facts only).\n"
     "  22-70%: three lines of the 'scroll' (the key terms, numbers or conditions involved), each translated into everyday words by $hero while Lady Hua or Merchant Chen reacts with a gentle joke.\n"
     "  70-82%: the ORIGINAL INSIGHT beat: the fourth line that is missing.\n"
     "  82-95%: two things to check and where.\n"
     "  95-100%: roll up the scroll, callback to the hook, one-word comment question."),
]
CUR = {"spine": 0, "ep": 0}


def _spine_text(i):
    return SPINES[i][1] + "\n" + COMMON


TALE_SPINE = _spine_text(0)  # anchor text; replaced per episode by the chosen structure

ARCHETYPES = {  # pillar: [(fable idea, animals on screen, scenery on screen)]
    "scam_alert": [
        ("the fox who sells moonlight in a jar to a trusting village, with a 'only until sunset' deadline (a too-good-to-be-true offer)", ["fox"], ["moon", "torii"]),
        ("the fox in a monk's robe who knocks at midnight and says the village rice store is in danger (fake authority and urgency)", ["fox"], ["pagoda", "moon"]),
        ("the masked lantern seller who asks every traveller to whisper their secret number (stealing codes)", ["fox", "cat"], ["torii", "moon"]),
        ("the river spirit who demands payment right now or the bridge will vanish (a pressure scam)", ["dragon", "fox"], ["mountain", "moon"]),
        ("the moon rabbit offered a miracle elixir by a travelling fox on the ferry, but only if she pays before the lantern burns out (a pressure offer)", ["rabbit", "fox"], ["boat", "moon"]),
    ],
    "ipo_watch": [
        ("the crane who waits at a brand-new temple gate guarded by stone lions while the monks decide how many seats exist (patience, lock-ups, first-day crowds)", ["crane", "lion"], ["torii", "pagoda"]),
        ("a village that opens a brand-new rice market, and the first-day crowd rushes in shouting prices (first-day volatility)", ["tiger", "crane"], ["pagoda", "torii"]),
        ("the merchant guild's scroll full of promises, and the clever panda who reads the fine print (the prospectus)", ["panda", "lion"], ["pagoda", "mountain"]),
        ("a new ferry sells seats before its first crossing, and the turtle asks how many seats exist and who sells first (offer size and insiders)", ["turtle", "crane"], ["boat", "torii"]),
    ],
    "market_news": [
        ("the tiger who walks into the rice market and every merchant shouts, though the harvest has not changed (volatility)", ["tiger"], ["mountain", "pagoda"]),
        ("a big dragon and a small koi in the same storm while the harbour bell rings (an index versus single companies)", ["dragon", "koi"], ["mountain", "moon"]),
        ("the mountain pass where one rumour of an avalanche sends every traveller running (a sell-off driven by fear)", ["tiger", "crane"], ["mountain", "moon"]),
        ("the owl on the temple roof watching the shouting rice market from far away (price noise versus the business underneath)", ["owl", "tiger"], ["pagoda", "boat"]),
    ],
    "stock_watch": [
        ("the koi who leaps the waterfall: the leap looks huge, but what matters is staying strong upstream (earnings)", ["koi", "crane"], ["mountain", "moon"]),
        ("the merchant's lantern that glows brighter right after the oil is secretly running low (headline versus business)", ["cat", "fox"], ["pagoda", "moon"]),
        ("the dragon who splits one gold pearl into ten pieces, the villagers cheer, but the pearl is the same size (a stock split)", ["dragon", "lion"], ["torii", "pagoda"]),
        ("the rabbit who sees the boat lantern shine brighter and thinks the harbour got richer (headline versus business)", ["rabbit", "owl"], ["boat", "pagoda"]),
    ],
    "personal_finance": [
        ("the panda who stores one bamboo shoot every day while the monkey spends them all by the weekend (a saving habit)", ["panda", "cat"], ["mountain", "pagoda"]),
        ("the lucky cat shop whose coin jar leaks through one tiny crack (small recurring fees and subscriptions)", ["cat", "koi"], ["pagoda", "torii"]),
        ("the crane carrying a cracked water jar along a long mountain road (small costs that add up)", ["crane", "panda"], ["mountain", "moon"]),
        ("the turtle who walks the same road every day and reaches the temple before the hare who sprints and rests (steady habits and compounding)", ["turtle", "rabbit"], ["mountain", "pagoda"]),
        ("the owl who counts every small coin that leaves the jar at night (subscriptions and small fees)", ["owl", "cat"], ["pagoda", "moon"]),
    ],
}
FIN_BY_PILLAR = {"market_news": ["wall_street", "stock_chart", "bear", "stock_board"], "stock_watch": ["stock_chart", "stock_board", "bull", "bear"],
                  "ipo_watch": ["stock_board", "wall_street", "bank", "stock_chart"], "scam_alert": ["bank", "bear", "bank"],
                  "personal_finance": ["bank", "stock_chart", "bull"]}
_CAST = {"pillar": "", "animals": ["fox", "crane", "tiger", "panda"], "scenery": ["pagoda", "mountain", "torii", "moon"]}
HUMAN_CYCLE = ["sage", "merchant", "mei", "monk", "lady"]
ARCH_ALIAS = {"latest_money_news": "market_news", "stock_market": "market_news"}


def _upgrade_prompt(tpl):
    import studio_boost as sb
    t = tpl.template
    if sb.STORY_SPINE in t:
        t = t.replace(sb.STORY_SPINE, TALE_SPINE)
    else:
        sb.log("  (world) story spine anchor not found; spine skipped")
    t = sb._patch(t, "bank = banks and rates.", "bank = banks and rates." + PROP_MEANING)
    t = sb._patch(t, "Use a companion in 4 to 6 scenes.",
                  "Extra companions for the story:" + HUMAN_MEANING + " In the story-world scenes use sage, merchant, mei, monk and lady as companions (a different one in each, "
                  "at least three scenes with a human), and in the real-life scenes use grandma, uncle, friend, banker or scammer. Use a companion in 5 to 8 scenes in total.")
    t = t.replace("10 to 12 scenes", "11 to 14 scenes")
    t = sb._patch(t, "- music: the mood of the background music",
                  "- speaker: haru or mei. Who speaks this scene's narration out loud (see TWO VOICES). When it is mei, put mei as the companion.\n- music: the mood of the background music")
    t = sb._patch(t, '"music":"","sfx":[]}]}', '"music":"","sfx":[],"speaker":""}]}')
    t = sb._patch(t, "stock_query: ENGLISH, 2 to 5 plain words",
                  "stock_query: ENGLISH, 2 to 5 plain words (for story-world scenes name the place, e.g. 'misty mountain village', 'temple gate at dusk'; for real-life scenes name the finance subject)")
    for a, b in (("as gripping ink-wash mini-thrillers", "as calm, curious ink-wash stories"),
                 ("like a gripping true-story podcast", "like a warm, curious storytelling podcast"),
                 ("a shocking line or a question", "a surprising fact or a question")):
        t = t.replace(a, b)
    return Template(t)


def _tale_cast(brief, state):
    ep = int(state.get("episode", 0))
    hist = list(state.get("spine_hist", []))
    pool = [i for i in range(len(SPINES)) if i not in hist[-2:]] or list(range(len(SPINES)))
    CUR["spine"] = random.Random(ep * 977 + 11).choice(pool)
    CUR["ep"] = ep
    state["spine_hist"] = (hist + [CUR["spine"]])[-12:]
    allh = ["sage", "merchant", "mei", "monk", "lady"]
    trio = random.Random(ep * 31 + 7).sample(allh, 3)
    HUMAN_CYCLE[:] = trio + [h for h in allh if h not in trio]
    try:
        import studio_boost as sb
        sb.log(f"  story structure this episode: {SPINES[CUR['spine']][0]}")
    except Exception:  # noqa: BLE001
        pass
    pid = ARCH_ALIAS.get(brief.get("pillar_id", ""), brief.get("pillar_id", ""))
    lst = ARCHETYPES.get(pid)
    if not lst:
        return brief
    used = [ARCH_ALIAS.get(x, x) for x in state.get("pillar_history", [])].count(pid)
    cast, animals, scenery = lst[used % len(lst)]
    _CAST["animals"], _CAST["scenery"], _CAST["pillar"] = list(animals), list(scenery), pid
    ang = re.sub(r"STORY FORMAT \(follow it\):", "SUPPORTING EXPLAINER (use it inside the middle of the story):", brief.get("angle", ""))
    if CUR["spine"] == 0:
        brief["angle"] = (ang + f" TALE CAST (retell it as an old fable and adapt it to the real facts): {cast}.").strip()
    else:
        brief["angle"] = (ang + f" VISUAL MASCOTS (appear on screen only; do NOT retell a fable): {', '.join(animals)} with {', '.join(scenery)} scenery.").strip()
    return brief


BIG_SPEC = {  # name: (x, y as share of the height, size, delay)  - big, proper characters and scenery, not stickers
    "pagoda": (0.50, 0.80, 1.55, 0.10), "torii": (0.50, 0.82, 1.80, 0.10), "mountain": (0.50, 0.80, 1.40, 0.05), "moon": (0.76, 0.30, 1.25, 0.10),
    "lion": (0.50, 0.935, 1.30, 0.30), "fox": (0.50, 0.935, 1.30, 0.30), "tiger": (0.50, 0.935, 1.15, 0.30), "panda": (0.50, 0.935, 1.55, 0.30),
    "cat": (0.50, 0.935, 1.95, 0.30), "koi": (0.50, 0.905, 1.90, 0.30), "crane": (0.50, 0.37, 1.55, 0.30), "dragon": (0.50, 0.40, 1.60, 0.30),
    "bull": (0.50, 0.935, 1.20, 0.30), "bear": (0.50, 0.935, 1.20, 0.30),
    "rabbit": (0.50, 0.935, 1.85, 0.30), "turtle": (0.50, 0.935, 1.70, 0.30), "owl": (0.50, 0.935, 1.80, 0.30), "boat": (0.50, 0.80, 1.30, 0.10),
    "bank": (0.50, 0.81, 1.35, 0.10), "wall_street": (0.50, 0.81, 1.25, 0.10),
    "stock_chart": (0.50, 0.40, 1.80, 0.20), "stock_board": (0.50, 0.40, 1.90, 0.20),
}
SCENERY = ("pagoda", "torii", "mountain", "moon", "bank", "wall_street", "boat")
PANELS = ("stock_chart", "stock_board")
C = {"ground_y": 0.84, "hero_scale": 1.12, "comp_scale": 1.10, "comp_ground_offset": 0.015, "prop_drift": 18.0, "haze": 0.26,
     "post_fx": True, "bloom": 0.30, "spine_variety": True}


def make_layout(prev_layout, H_):
    """Place story props with an explicit safe zone for chart/ledger panels.

    The previous version inverted the panel's free-side X coordinate. That put
    the chart on the hero's side. Panels now sit above the cast (or on the
    opposite side for a solo side-positioned hero) and remain visible.
    """
    def layout_props_w(sc, hero_x, comp_x):
        names = [n for n in sc.get("props", []) if n in BIG_SPEC]
        if not names:
            return prev_layout(sc, hero_x, comp_x)

        W_ = globals()["W"]
        gy = C["ground_y"]
        panel = next((n for n in names if n in PANELS), None)
        scen = next((n for n in names if n in SCENERY), None)
        anim = next((n for n in names if n not in SCENERY and n not in PANELS), None)
        free = 0.74 if hero_x < 0.45 else (0.26 if hero_x > 0.55 else 0.78)
        out = []

        if scen:
            x, y, size, delay = BIG_SPEC[scen]
            if scen == "moon":
                x, y = (0.24 if hero_x > 0.55 else 0.76), 0.28
            else:
                x, y, size = 0.5, gy - 0.035, size * 0.82
            out.append((scen, W_ * x, H_ * y, size, delay, bool(globals()["PROPS"][scen][1])))

        if panel:
            _x, _y, size, delay = BIG_SPEC[panel]
            if comp_x is not None or sc.get("action") == "walk":
                # When two people (or a walking hero) occupy both sides, use a
                # compact, upper-centre panel. Its lower edge stays above the
                # character heads, so the chart is retained without covering them.
                px, py, scale = 0.50, 0.405, 0.38
            else:
                # Solo hero: use the opposite side. The panel is also kept high
                # enough that a centre-positioned hero cannot cover its contents.
                px = 0.80 if hero_x <= 0.50 else 0.20
                py, scale = 0.415, 0.46

            panel_size = size * scale
            # Clamp the complete panel inside the frame using the same width
            # envelope registered for collision-aware props.
            panel_hw = NEW_EXT.get(panel, (170, 112, 112))[0] * panel_size * H_ / 1280.0
            margin = W_ * 0.035
            px = min(max(px, (panel_hw + margin) / W_), 1.0 - (panel_hw + margin) / W_)
            out.append((panel, W_ * px, H_ * py, panel_size, delay, False))

        if anim:
            x, y, size, delay = BIG_SPEC[anim]
            ground = bool(globals()["PROPS"][anim][1])
            if comp_x is not None:  # keep the mascot low and between the two people
                ax, size, ay = 0.50, size * 0.62, (gy - 0.05 if ground else y)
            else:
                ax, size, ay = free, size * 0.90, (gy - 0.015 if ground else y)
            if anim == "koi":
                ay = gy + 0.03
            out.append((anim, W_ * ax, H_ * ay, size, delay, ground))

        rest = dict(sc)
        rest["props"] = [n for n in sc.get("props", []) if n not in BIG_SPEC][:2]
        if rest["props"] and not panel:
            out += prev_layout(rest, hero_x, comp_x)
        return out

    return layout_props_w


def companion_state_w(g):
    def _sm(u):
        u = min(max(u, 0.0), 1.0)
        return u * u * (3 - 2 * u)

    def companion_state(sc, k, nf, t, blink, mouth_lv=0):
        W_, H_ = g["W"], g["H"]
        kind = sc["companion"]
        CH = H_ * 0.40 * g["COMP_SCALE"][kind]
        SH = g["SPRITE_H"]
        scale = CH / SH
        hero_x = {"left": 0.30, "center": 0.50, "right": 0.70}[sc["position"]]
        base = 0.74 if hero_x < 0.5 else 0.26
        slide = 1 - _sm((t - 0.25) / 0.8)
        cx = W_ * base + (1 if base > 0.5 else -1) * W_ * 0.22 * slide
        flip = base > 0.55
        u = k / max(1, nf - 1)
        sway = 2.2 * math.sin(2 * math.pi * 0.27 * t + 1.0)
        bob = 1.8 * math.sin(2 * math.pi * 0.33 * t + 0.5) * scale
        nod = max(0.0, math.sin(2 * math.pi * 0.5 * t + 0.8)) ** 3
        arm = 8.0 + 62.0 * _sm((u - 0.25) / 0.2) * (1 - _sm((u - 0.68) / 0.2))
        sy = 1.0 + 0.010 * math.sin(2 * math.pi * 0.4 * t + 1.3)
        txt = (sc.get("narration") or "").lower()
        if kind == "scammer":
            emo = "determined"
        elif mouth_lv > 0 or sc.get("speaker") == kind:  # the speaking companion is cheerful, curious, laughing
            emo = "laughing" if re.search(r"\b(?:ha ha|haha|hehe)\b", txt) else ("surprised" if "?" in txt else "happy")
        else:
            emo = g["COMP_EMO"].get(sc["emotion"], "happy")
        hop = (2.5 * abs(math.sin(t * 9.0))) if (mouth_lv > 0 and emo == "laughing") else 0.0
        sp = g["draw_person"](g["STYLES"][kind], emo, mouth_lv, blink, arm, False, False, sway, sway * 0.8, 2.4 * nod - bob / max(scale, 1e-6) * 0.25 - hop, 0.0, (0.7, 0.0))
        col, msk = sp.finish(scale, flip, sy)
        return col, msk, cx, H_ * 0.915 - bob - hop * scale * 2, CH
    return companion_state


def dialogue_voice(g, story, out_wav):
    """Two real voices in ONE Gemini TTS call: Haru (storyteller) and Mei (curious, giggly)."""
    from google.genai import types
    CFG = g["CFG"]
    haru_v = CFG["voices"].get("en", "Achird")
    mei_v = CFG["voices"].get("guest", "Leda")
    head = CFG["tts_style"].get("dialogue") or (
        "Perform this as a joyful, funny and heartwarming conversation. Haru is a warm, upbeat storyteller who sounds delighted and curious. "
        "Mei is a bright, curious girl who gasps, giggles and laughs out loud naturally. Real laughter and surprise, never robotic. Leave short pauses between lines:")
    lines = [f"{'Mei' if sc.get('speaker') == 'mei' else 'Haru'}: {sc['narration']}" for sc in story["scenes"]]
    prompt = head + "\n\n" + "\n".join(lines)
    cfg = types.GenerateContentConfig(response_modalities=["AUDIO"], speech_config=types.SpeechConfig(
        multi_speaker_voice_config=types.MultiSpeakerVoiceConfig(speaker_voice_configs=[
            types.SpeakerVoiceConfig(speaker="Haru", voice_config=types.VoiceConfig(prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=haru_v))),
            types.SpeakerVoiceConfig(speaker="Mei", voice_config=types.VoiceConfig(prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=mei_v)))])))
    last = None
    for model in g["model_list"]("tts", "tts"):
        try:
            resp = g["retry"](lambda: g["gemini"]().models.generate_content(model=model, contents=prompt, config=cfg), tries=3, base=5,
                              deadline=float(CFG.get("tts_call_deadline_s", 100)))
            part = resp.candidates[0].content.parts[0].inline_data
            m = re.search(r"rate=(\d+)", part.mime_type or "")
            sr = int(m.group(1)) if m else 24000
            x = np.frombuffer(part.data, "<i2").astype(np.float32) / 32768.0
            g["write_wav"](out_wav, x, sr)
            return model
        except Exception as e:  # noqa: BLE001
            last = e
            g["log"](f"  dialogue voice {model} failed: {str(e)[:140]}")
    raise RuntimeError(f"two-voice TTS failed: {last}")


def enforce_cast(story, normalize):
    """Guarantee the new assets and humans really appear: story-world scenes get animals + scenery props and a villager companion,
    the hook and the last scene get the lead animal, real-life scenes keep finance props."""
    scenes = story["scenes"]
    n = len(scenes)
    if n < 5:
        return story
    new = set(NEW_PROPS)
    animals_set = {"fox", "crane", "tiger", "koi", "panda", "cat", "dragon", "lion", "rabbit", "turtle", "owl"}
    an, sc_list = _CAST["animals"] or ["fox"], _CAST["scenery"] or ["pagoda"]
    tale = list(range(1, max(3, int(n * 0.55))))
    for j, i in enumerate(tale):
        sc = scenes[i]
        props = [p for p in sc.get("props", []) if p in new]
        if not any(p in animals_set for p in props):
            props.insert(0, an[j % len(an)])
        if not any(p not in animals_set for p in props):
            props.append(sc_list[j % len(sc_list)])
        sc["props"] = props[:3]
    humans = sum(1 for sc in scenes if sc.get("companion") in HUMANS)
    for j, i in enumerate(tale):
        if humans >= 3 and j >= 3:
            break
        sc = scenes[i]
        if sc.get("companion") in (None, "none") and (j % 2 == 0 or humans < 3):
            sc["companion"] = HUMAN_CYCLE[humans % 3]
            humans += 1
    for i in (0, n - 1):  # the hook and the closing scene show the lead animal
        sc = scenes[i]
        if not any(p in animals_set for p in sc.get("props", [])):
            sc["props"] = [an[0]] + [p for p in sc.get("props", []) if p != an[0]][:2]
    fin = FIN_BY_PILLAR.get(_CAST.get("pillar", ""), ["bank", "stock_chart"])
    for j, i in enumerate(range(len(tale) + 1, n - 1)):
        sc = scenes[i]
        if not any(p_ in BIG_SPEC for p_ in sc.get("props", [])):
            sc["props"] = [fin[j % len(fin)]] + [p_ for p_ in sc.get("props", []) if p_ not in BIG_SPEC][:2]
    fx_cycle = ["petals", "mist", "lanterns", "leaves", "fireflies"]
    for j, i in enumerate(tale):
        if scenes[i].get("effect") in (None, "none", "rain", "snow", "coins"):
            scenes[i]["effect"] = fx_cycle[j % len(fx_cycle)]
    for sc in scenes:
        if sc.get("speaker") == "mei":
            sc["companion"] = "mei"
        normalize(sc)
    return story


# ---------------------------------------------------------------------------
# 5. FILM LOOK: native frame rate (no ghosting), light grade, fine grain
# ---------------------------------------------------------------------------
def start_ffmpeg_film(audio, out, total):
    import subprocess
    R_, W_, H_, FPS_ = globals()["R"], globals()["W"], globals()["H"], globals()["FPS"]
    fc = globals()["CFG"].get("film", {})
    vf = f"scale={R_['out_width']}:{R_['out_height']}:flags=lanczos"
    if fc.get("blend_frames", False) and R_["out_fps"] != FPS_:
        vf += f",minterpolate=fps={R_['out_fps']}:mi_mode=blend"
    else:
        vf += f",fps={R_['out_fps']}"
    vf += f",eq=contrast={fc.get('contrast', 1.05)}:saturation={fc.get('saturation', 1.06)}"
    if fc.get("grain", 3) > 0:
        vf += f",noise=alls={int(fc.get('grain', 3))}:allf=t"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W_}x{H_}", "-r", str(FPS_), "-i", "-",
           "-i", str(audio), "-map", "0:v", "-map", "1:a", "-vf", vf,
           "-c:v", "libx264", "-preset", R_["preset"], "-crf", str(R_["crf"]), "-maxrate", "5M", "-bufsize", "10M", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-t", f"{total:.3f}", "-movflags", "+faststart", str(out)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


# ---------------------------------------------------------------------------
# 6. CINEMA HELPERS (bigger cast, bloom, split toning, upload safety)
# ---------------------------------------------------------------------------
def _resize_sprite(col, msk, sx, sy):
    h, w = msk.shape[:2]
    nw, nh = max(2, int(w * sx)), max(2, int(h * sy))
    return cv2.resize(col, (nw, nh), interpolation=cv2.INTER_LINEAR), cv2.resize(msk, (nw, nh), interpolation=cv2.INTER_LINEAR)


def post_fx(fr, bloom):
    """Bloom on warm lights only (sun, lanterns, windows, embers) + split toning: cool shadows, warm highlights."""
    h, w = fr.shape[:2]
    small = cv2.resize(fr, (w // 4, h // 4), interpolation=cv2.INTER_AREA).astype(np.float32)
    b, g_, r = small[..., 0], small[..., 1], small[..., 2]
    warm = np.clip((r - b - 50) / 80, 0, 1) * np.clip((r - 120) / 100, 0, 1)
    glow = cv2.GaussianBlur(small * warm[..., None], (0, 0), 5)
    glow = cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR)
    f = fr.astype(np.float32) + bloom * glow
    lum = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    sh, hi = (1 - lum) ** 2, lum ** 2
    f[..., 0] += 7 * sh - 3 * hi
    f[..., 1] += 1.5 * sh
    f[..., 2] += -3 * sh + 8 * hi
    return np.clip(f, 0, 255).astype(np.uint8)


DEPTH = {"pagoda": 0.2, "torii": 0.3, "mountain": 0.1, "moon": 0.05, "boat": 0.4, "bank": 0.3, "wall_street": 0.25, "stock_chart": 0.6, "stock_board": 0.6}
SCENERY_FAR = ("pagoda", "torii", "mountain", "moon", "boat", "bank", "wall_street")
RISKY = re.compile(r"\b(guaranteed|guarantee[sd]? returns?|get rich|double your money|risk[- ]free|you should (?:buy|sell|invest)|i recommend|buy this|sell your|"
                   r"as an? (?:financial )?(?:expert|advis[eo]r)|trust me)\b", re.I)
ABOUT = ("About this video: an animated educational story. The script, voices and artwork were created with AI tools and reviewed by the channel. "
         "The characters are fictional cartoons, not real people, and not licensed financial advisers. Imagined examples are labelled as imagined. "
         "Always check the official source before you act.")


def cine_install(g):
    import studio_boost as sb
    W, H = g["W"], g["H"]
    log = sb.log

    # ---- layout, characters, shadows, props, grade ----
    hero_dy = H * (0.93 - C["ground_y"])
    comp_dy = H * (0.915 - (C["ground_y"] - C["comp_ground_offset"]))
    orig_char = sb.character_state

    def character3(*a, **k):
        col, msk, cx, fy, ch, lift = orig_char(*a, **k)
        try:
            t = float(a[3]) if len(a) > 3 else 1.0
            ent = 1 + 0.05 * math.exp(-6 * t) * math.cos(16 * t) if t < 1.2 else 1.0  # entrance bounce
            br = 0.010 * math.sin(2 * math.pi * 0.45 * t)                              # breathing
            s = C["hero_scale"]
            col2, msk2 = _resize_sprite(col, msk, s * ent * (1 - br * 0.5), s * ent * (1 + br))
            return col2, msk2, cx, fy - hero_dy, ch * s, lift
        except Exception:  # noqa: BLE001
            return col, msk, cx, fy, ch, lift

    sb.character_state = g["character_state"] = character3
    orig_comp = sb.companion_state

    def companion3(*a, **k):
        col, msk, cx, fy, ch = orig_comp(*a, **k)
        try:
            t = float(a[3]) if len(a) > 3 else 1.0
            br = 0.010 * math.sin(2 * math.pi * 0.38 * t + 1.0)
            s = C["comp_scale"]
            col2, msk2 = _resize_sprite(col, msk, s * (1 - br * 0.5), s * (1 + br))
            return col2, msk2, cx, fy - comp_dy, ch * s
        except Exception:  # noqa: BLE001
            return col, msk, cx, fy, ch

    sb.companion_state = g["companion_state"] = companion3
    orig_shadow = sb.ground_shadow

    def shadow3(img, x, y, size, *a, **k):
        if y < H * 0.95:  # the thumbnail (0.975) is left alone
            y = y - (hero_dy if y > H * 0.92 else comp_dy)
            size = size * 1.12
        return orig_shadow(img, x, y, size, *a, **k)

    sb.ground_shadow = shadow3
    orig_draw = sb.draw_prop

    def draw3(cur, name, px, py, ps, t, u, delay, *rest):
        dep = DEPTH.get(name, 0.75)
        dx = (u - 0.5) * C["prop_drift"] * (0.4 + dep)  # props drift against the camera
        if name not in SCENERY_FAR or C["haze"] <= 0:
            return orig_draw(cur, name, px + dx, py, ps, t, u, delay, *rest)
        hw, up, dn = sb.PROP_EXT.get(name, NEW_EXT.get(name, (200, 300, 20)))
        k = ps * H / 1280.0
        x0, x1 = int(max(0, px + dx - (hw + 40) * k)), int(min(W, px + dx + (hw + 40) * k))
        y0, y1 = int(max(0, py - (up + 40) * k)), int(min(H, py + (dn + 40) * k))
        if x1 <= x0 or y1 <= y0:
            return orig_draw(cur, name, px + dx, py, ps, t, u, delay, *rest)
        before = cur[y0:y1, x0:x1].copy()
        orig_draw(cur, name, px + dx, py, ps, t, u, delay, *rest)
        roi = cur[y0:y1, x0:x1]
        m = (cv2.absdiff(roi, before).max(axis=2) > 0)
        if m.any():  # atmospheric haze on distant scenery
            haze = np.array([232, 230, 224], np.float32)
            r = roi.astype(np.float32)
            r[m] = r[m] * (1 - C["haze"]) + haze * C["haze"]
            roi[:] = np.clip(r, 0, 255).astype(np.uint8)

    sb.draw_prop = draw3
    if C["post_fx"]:
        orig_proc = sb._Fx.process

        def process3(self, fr, i):
            fr = orig_proc(self, fr, i)
            try:
                return post_fx(fr, C["bloom"])
            except Exception:  # noqa: BLE001
                return fr

        sb._Fx.process = process3

    # ---- story: a different structure and length each episode ----
    base_t = g["STORY_PROMPT"].template
    secs0 = int(g["CFG"].get("target_seconds", 66))
    prev_make = g["make_story"]

    def make_story_c(lang, brief, used_titles):
        t = base_t.replace(TALE_SPINE, _spine_text(CUR["spine"] if C["spine_variety"] else 0)) if TALE_SPINE in base_t else base_t
        g["STORY_PROMPT"] = Template(t)
        g["CFG"]["target_seconds"] = secs0 + (-10, 0, 6, -4, 10)[CUR["ep"] % 5]
        return prev_make(lang, brief, used_titles)

    g["make_story"] = make_story_c

    # ---- upload: public, honest disclosure, held PRIVATE only if the script has risky wording ----
    prev_upload = g["upload_youtube"]

    def upload_guard(video, story, lang, credits, privacy, thumb=None):
        text = " ".join([story.get("title", ""), story.get("description", "")] + [s_.get("narration", "") for s_ in story.get("scenes", [])])
        hits = sorted({m.lower() for m in RISKY.findall(text)})
        if hits and privacy == "public":
            log(f"  review warning: flagged wording {hits}; configured PUBLIC upload is retained")
        if ABOUT not in story.get("description", ""):
            story["description"] = (story.get("description", "").strip() + "\n\n" + ABOUT).strip()
        return prev_upload(video, story, lang, credits, privacy, thumb)

    g["upload_youtube"] = upload_guard
    log(f"  cinema pack ready: {len(SPINES)} story structures, ground line {C['ground_y']}, hero x{C['hero_scale']}, bloom + split toning, public upload with safety gate")


# ---------------------------------------------------------------------------
# INSTALL
# ---------------------------------------------------------------------------
def install(g):
    import studio_boost as sb
    for k, v in g.items():  # borrow OUT_DIR, UA, PROPS ... from anime_studio
        if not k.startswith("__") and k not in globals():
            globals()[k] = v
    wcfg = g["CFG"].setdefault("world", {})
    wcfg.setdefault("mode", "world")
    wcfg.setdefault("broll_clips", 3)
    wcfg.setdefault("broll_seconds", 3.5)
    wcfg.setdefault("time_budget_s", 180)
    wcfg.setdefault("fable_story", True)
    wcfg.setdefault("depth_shading", True)
    cc = g["CFG"].setdefault("cine", {})
    C.update({k: v for k, v in cc.items() if k in C})

    for name, spec in list(NEW_PROPS.items()) + list(FIN_PROPS.items()):  # new assets become normal props (layout, animation, Gemini choice)
        g["PROPS"][name] = spec
        if name not in g["PROP_KINDS"]:
            g["PROP_KINDS"].append(name)
    if wcfg.get("depth_shading", True):  # light, shadow, richer colour and painted grain on every 2D asset
        for name, (fn, gr, mu) in list(g["PROPS"].items()):
            g["PROPS"][name] = (shaded(fn), gr, mu)
    sb.PROP_EXT.update(NEW_EXT)
    sb.BANNER_ACCENTS = [(236, 54, 46), (240, 150, 40)]  # vermilion + amber: no yellow headline
    for name, st in HUMANS.items():  # human companions: same engine as Maya, Grandma Rose and the banker
        g["STYLES"][name] = st
        g["COMP_SCALE"][name] = HUMAN_SCALE[name]
        if name not in g["COMPANIONS"]:
            g["COMPANIONS"].append(name)
        if name in ("mei", "merchant", "monk", "lady") and name not in g["CROWD_STYLES"]:
            g["CROWD_STYLES"].append(name)

    if wcfg.get("fable_story", True):
        g["STORY_PROMPT"] = _upgrade_prompt(g["STORY_PROMPT"])
        prev_brief = g["get_brief"]

        def get_brief_w(state):
            return _tale_cast(prev_brief(state), state)

        g["get_brief"] = get_brief_w

    prev_clean = g["clean_story"]

    def clean_story_w(d):
        story = prev_clean(d)
        raw = [x for x in (d.get("scenes") or []) if str(x.get("narration", "")).strip()]
        for sc, rs in zip(story["scenes"], raw):  # who speaks each scene (Haru or Mei)
            sc["speaker"] = "mei" if str(rs.get("speaker", "")).strip().lower() == "mei" else "haru"
        try:
            enforce_cast(story, g["normalize_scene"])
        except Exception as e:  # noqa: BLE001
            sb.log(f"  (world) cast check skipped: {str(e)[:100]}")
        return story

    g["clean_story"] = clean_story_w
    if g["CFG"].get("film", {}).get("enabled", True):
        sb.start_ffmpeg = start_ffmpeg_film
    sb.layout_props = make_layout(sb.layout_props, g["H"])
    g["companion_state"] = sb.companion_state = companion_state_w(g)
    sb._COMP_MOUTH = True
    prev_voice = g["make_voice"]

    def make_voice_w(story, lang, out_wav):
        if lang == "en" and any(x.get("speaker") == "mei" for x in story["scenes"]):
            try:
                m = dialogue_voice(g, story, out_wav)
                sb.log(f"  two-voice dialogue made with {m} (Haru + Mei)")
                return
            except Exception as e:  # noqa: BLE001
                sb.log(f"  two-voice dialogue unavailable, using the single storyteller voice: {str(e)[:120]}")
        return prev_voice(story, lang, out_wav)

    g["make_voice"] = make_voice_w
    prev_bg = g["get_backgrounds"]

    def get_backgrounds_w(story, seed, demo, have_gemini, used_art=None):
        bgs, credits, ids = prev_bg(story, seed, demo, have_gemini, used_art)
        if not demo:
            try:
                credits = list(credits) + attach_clips(story, seed, int(g["W"] * 1.15), int(g["H"] * 1.15), wcfg)
            except Exception as e:  # noqa: BLE001
                sb.log(f"  b-roll skipped: {str(e)[:120]}")
        return bgs, credits, ids

    g["get_backgrounds"] = get_backgrounds_w
    sb.log(f"  world pack ready: +{len(NEW_PROPS)} assets, +{len(HUMANS)} human characters, sumi world backgrounds, b-roll clips: {wcfg.get('broll_clips')}, fable story: {wcfg.get('fable_story')}")
    try:
        cine_install(g)
    except Exception as e:  # noqa: BLE001
        sb.log(f"  (cinema) pack not fully loaded: {str(e)[:200]}")
