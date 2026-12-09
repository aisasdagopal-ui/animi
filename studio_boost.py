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
 11. UPLOAD: tags, thumbnail with retries, SRT captions, and (v3) PLAYLISTS: every video goes into its
     content-pillar playlist + an All Episodes playlist. Playlists are created automatically the first time.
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
