# -*- coding: utf-8 -*-
"""
studio_cine.py  -  FINAL CINEMATIC + YOUTUBE-POLICY PACK for Money Plot Twist
Loaded automatically at the end of studio_world.install (apply_patch.py adds that one call). Nothing else to wire.

WHAT IT DOES
  POLICY    5 different story structures (fable, riddle, debate, journey, scroll) chosen so no two episodes in a row share a template,
            an "original insight" beat in every video, a calm curious tone (no fear-bait), the narrator is an ANIMATED STORYTELLER that never
            presents itself as an expert or gives advice, tale is labelled as made up.
  LOOK      depth tiers (hazy back scenery, mid animals, front cast), props drift against the camera, bloom on warm lights, split toning,
            bigger hero and companion, ground line raised out of the Shorts UI zone, breathing + entrance overshoot on characters.
  CAST      new animals (rabbit, turtle, owl), new scenery (river boat), new humans (Brother Wen the monk, Lady Hua the tea-house owner).
  CLEAN     navy/yellow stock panels replaced by sumi-e ink scroll chart + ink ledger board (only ink, paper, one vermilion accent).
  B-ROLL    gradient-map ink look (no more grey wash-out), 3 clips spread through the episode.
"""
from __future__ import annotations

import math
import random
import re
import time
from pathlib import Path
from string import Template

import cv2
import numpy as np

INK = (32, 30, 34)
VERM = (45, 60, 205)
CREAM = (214, 232, 242)
WHITE = (246, 246, 246)
OR = (38, 118, 232)
GOLD = (60, 178, 232)
GREY = (150, 150, 154)
DARK = (44, 40, 48)

DEFAULTS = {
    "ground_y": 0.84,        # hero feet line (was 0.93): keeps feet out of the Shorts UI zone
    "hero_scale": 1.12,      # hero size multiplier
    "comp_scale": 1.10,      # companion size multiplier
    "comp_ground_offset": 0.015,  # companion stands slightly behind the hero (depth)
    "prop_drift": 18.0,      # px a prop drifts during a scene (parallax feel)
    "haze": 0.26,            # atmospheric haze on distant scenery
    "post_fx": True,         # bloom + split toning
    "bloom": 0.30,
    "spine_variety": True,
}


# ---------------------------------------------------------------------------
# 1. NEW ASSETS (Pen API: p.poly / p.ell / p.line, (0,0) = base centre, up = negative y)
# ---------------------------------------------------------------------------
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


def prop_ink_chart(p, t, u):
    """Replaces the navy/yellow candlestick panel: an ink scroll with one brush line and a vermilion dot."""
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
    """Replaces the navy price table: a paper ledger with ink bars and up/down marks (ink = up, vermilion = down)."""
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


NEW_ASSETS = {"rabbit": (prop_rabbit, True, 1.0), "turtle": (prop_turtle, True, 1.0), "owl": (prop_owl, True, 1.0), "boat": (prop_boat, True, 1.0)}
NEW_EXT = {"rabbit": (100, 200, 4), "turtle": (110, 100, 4), "owl": (96, 160, 4), "boat": (150, 200, 10)}
NEW_BIG = {"rabbit": (0.50, 0.935, 1.85, 0.30), "turtle": (0.50, 0.935, 1.70, 0.30), "owl": (0.50, 0.935, 1.80, 0.30), "boat": (0.50, 0.80, 1.30, 0.10)}
DEPTH = {"pagoda": 0.2, "torii": 0.3, "mountain": 0.1, "moon": 0.05, "boat": 0.4, "bank": 0.3, "wall_street": 0.25, "stock_chart": 0.6, "stock_board": 0.6}
SCENERY_FAR = ("pagoda", "torii", "mountain", "moon", "boat", "bank", "wall_street")

PROP_MEANING_NEW = (" rabbit = a gentle moon rabbit who asks questions or stands for a lucky saver; turtle = slow, steady compounding and patience; "
                    "owl = a night watcher who spots small details and fine print; boat = a ferry or a journey (a payment or a deal crossing the river);")
HUMAN_MEANING_OLD = (" sage = Master Lin, an old wise storyteller who warns and explains; merchant = Merchant Chen, a village rice trader (prices, fees, deals); "
                     "mei = Mei, a curious village girl who asks the question the viewer is thinking.")
HUMAN_MEANING_NEW = (" sage = Master Lin, an old storyteller who tells tales and never gives advice; merchant = Merchant Chen, a village rice trader (prices, fees, deals); "
                     "mei = Mei, a curious village girl who asks the question the viewer is thinking; monk = Brother Wen, a calm young monk who counts and checks things; "
                     "lady = Lady Hua, a sharp tea-house owner who reads the fine print.")

EXTRA_ARCH = {
    "scam_alert": [("the moon rabbit offered a miracle elixir by a travelling fox on the ferry, but only if she pays before the lantern burns out (a pressure offer)", ["rabbit", "fox"], ["boat", "moon"])],
    "personal_finance": [
        ("the turtle who walks the same road every day and reaches the temple before the hare who sprints and rests (steady habits and compounding)", ["turtle", "rabbit"], ["mountain", "pagoda"]),
        ("the owl who counts every small coin that leaves the jar at night (subscriptions and small fees)", ["owl", "cat"], ["pagoda", "moon"])],
    "market_news": [("the owl on the temple roof watching the shouting rice market from far away (price noise versus the business underneath)", ["owl", "tiger"], ["pagoda", "boat"])],
    "ipo_watch": [("a new ferry sells seats before its first crossing, and the turtle asks how many seats exist and who sells first (offer size and insiders)", ["turtle", "crane"], ["boat", "torii"])],
    "stock_watch": [("the rabbit who sees the boat lantern shine brighter and thinks the harbour got richer (headline versus business)", ["rabbit", "owl"], ["boat", "pagoda"])],
}


# ---------------------------------------------------------------------------
# 2. STORY STRUCTURES  (policy: no single template; calm tone; original insight; never an expert persona)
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

CUR = {"spine": 0, "names": []}


def _spine_text(i):
    return SPINES[i][1] + "\n" + COMMON


# ---------------------------------------------------------------------------
# 3. LOOK HELPERS
# ---------------------------------------------------------------------------
def _resize_sprite(col, msk, sx, sy):
    h, w = msk.shape[:2]
    nw, nh = max(2, int(w * sx)), max(2, int(h * sy))
    return cv2.resize(col, (nw, nh), interpolation=cv2.INTER_LINEAR), cv2.resize(msk, (nw, nh), interpolation=cv2.INTER_LINEAR)


def post_fx(fr, bloom):
    """Bloom on warm lights only (sun, lanterns, windows, embers) + split toning: cool shadows, warm highlights."""
    h, w = fr.shape[:2]
    small = cv2.resize(fr, (w // 4, h // 4), interpolation=cv2.INTER_AREA).astype(np.float32)
    b, g, r = small[..., 0], small[..., 1], small[..., 2]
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


def ink_grad(img, w, h, seed):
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


# ---------------------------------------------------------------------------
# 4. INSTALL
# ---------------------------------------------------------------------------
def install(g):
    import studio_boost as sb
    import studio_world as sw

    W, H = g["W"], g["H"]
    C = dict(DEFAULTS)
    cc = g["CFG"].setdefault("cine", {})
    C.update({k: v for k, v in cc.items() if k in DEFAULTS})
    log = sb.log

    # ---- new / replaced assets ----
    shade = sw.shaded if g["CFG"].get("world", {}).get("depth_shading", True) else (lambda f: f)
    for name, (fn, gr, mu) in NEW_ASSETS.items():
        g["PROPS"][name] = (shade(fn), gr, mu)
        sw.NEW_PROPS[name] = (fn, gr, mu)
        if name not in g["PROP_KINDS"]:
            g["PROP_KINDS"].append(name)
        sb.PROP_EXT[name] = NEW_EXT[name]
        sw.BIG_SPEC[name] = NEW_BIG[name]
    sw.SCENERY = tuple(sw.SCENERY) + ("boat",)
    for name, fn in (("stock_chart", prop_ink_chart), ("stock_board", prop_ink_board)):  # remove navy / yellow panels
        g["PROPS"][name] = (shade(fn), False, 1.0)
        sw.FIN_PROPS[name] = (fn, False, 1.0)
    sw.ANIMAL_QUERY.update({"rabbit": "moon night clouds", "turtle": "pond lotus morning", "owl": "forest night mist", "boat": "river boat mist"})
    sb.BANNER_ACCENTS = [(236, 54, 46), (240, 150, 40)]  # vermilion + amber, no yellow

    # ---- new humans ----
    monk = dict(sw.HUMANS["merchant"])
    monk.pop("cap", None)
    monk.update(robe=(52, 120, 196), robe_d=(36, 86, 150), sash=(40, 40, 150), sash2=(30, 30, 110), hair=(40, 34, 36), mustache=False)
    lady = dict(sw.HUMANS["mei"])
    lady.update(robe=(45, 60, 205), robe_d=(32, 42, 150), sash=(30, 30, 36), sash2=(20, 20, 26), braid=False, bun=True)
    for name, st, scl in (("monk", monk, 0.98), ("lady", lady, 0.95)):
        sw.HUMANS[name] = st
        sw.HUMAN_SCALE[name] = scl
        g["STYLES"][name] = st
        g["COMP_SCALE"][name] = scl
        if name not in g["COMPANIONS"]:
            g["COMPANIONS"].append(name)
        if name not in g["CROWD_STYLES"]:
            g["CROWD_STYLES"].append(name)
    for pid, extra in EXTRA_ARCH.items():
        sw.ARCHETYPES.setdefault(pid, []).extend(extra)

    # ---- prompt: new props/humans in the vocabulary, variable length ----
    base = g["STORY_PROMPT"].template
    base = base.replace(sw.PROP_MEANING, sw.PROP_MEANING + PROP_MEANING_NEW) if sw.PROP_MEANING in base else base
    base = base.replace(sw.HUMAN_MEANING, HUMAN_MEANING_NEW) if sw.HUMAN_MEANING in base else base
    base = base.replace("13 to 15 scenes", "11 to 14 scenes")
    for a, b in (("as gripping ink-wash mini-thrillers", "as calm, curious ink-wash stories"),
                 ("like a gripping true-story podcast", "like a warm, curious storytelling podcast"),
                 ("a shocking line or a question", "a surprising fact or a question")):
        base = base.replace(a, b)
    g["STORY_PROMPT"] = Template(base)

    # ---- story structure chosen per episode (never the same as the last two) ----
    prev_cast = sw._tale_cast

    def tale_cast2(brief, state):
        ep = int(state.get("episode", 0))
        hist = list(state.get("spine_hist", []))
        if C["spine_variety"]:
            pool = [i for i in range(len(SPINES)) if i not in hist[-2:]] or list(range(len(SPINES)))
            CUR["spine"] = random.Random(ep * 977 + 11).choice(pool)
        else:
            CUR["spine"] = 0
        state["spine_hist"] = (hist + [CUR["spine"]])[-12:]
        trio = random.Random(ep * 31 + 7).sample(["sage", "merchant", "mei", "monk", "lady"], 3)
        sw.HUMAN_CYCLE[:] = trio + [h for h in ["sage", "merchant", "mei", "monk", "lady"] if h not in trio]
        brief = prev_cast(brief, state)
        if CUR["spine"] != 0:
            brief["angle"] = brief.get("angle", "").replace("TALE CAST (retell it as an old fable and adapt it to the real facts)",
                                                           "VISUAL MASCOTS (appear on screen only; do NOT retell a fable)")
        log(f"  (cine) story structure this episode: {SPINES[CUR['spine']][0]}")
        return brief

    sw._tale_cast = tale_cast2
    prev_make = g["make_story"]

    def make_story_c(lang, brief, used_titles):
        t = base.replace(sw.TALE_SPINE, _spine_text(CUR["spine"])) if sw.TALE_SPINE in base else base
        g["STORY_PROMPT"] = Template(t)
        return prev_make(lang, brief, used_titles)

    g["make_story"] = make_story_c

    # ---- b-roll: better look, three clips spread over the episode ----
    sw._ink_fast = ink_grad

    def attach_clips2(story, seed, w, h, cfg):
        credits = []
        n_clips = int(cfg.get("broll_clips", 3))
        have = [n for n, _ in sw.VIDEO_SOURCES if __import__("os").environ.get({"pexels": "PEXELS_API_KEY", "pixabay": "PIXABAY_API_KEY"}[n])]
        if n_clips <= 0:
            return credits
        if not have:
            log("  b-roll skipped: no PEXELS_API_KEY or PIXABAY_API_KEY")
            return credits
        scenes = story["scenes"]
        n = len(scenes)
        if n < 5:
            return credits
        pos = sorted({max(1, min(n - 2, int(n * (0.28 + 0.52 * i / max(1, n_clips - 1))))) for i in range(n_clips)})
        deadline = time.time() + float(cfg.get("time_budget_s", 180))
        tmp = Path(g.get("OUT_DIR") or ".") / "_clips"
        tmp.mkdir(parents=True, exist_ok=True)
        cw, ch = int(W * 1.15), int(H * 1.15)  # smaller than the world pictures: keeps memory in check
        for idx in pos:
            sc = scenes[idx]
            placed = False
            for qi, q in enumerate((sw._clip_query(sc), "misty mountains clouds")):
                if placed or time.time() > deadline:
                    break
                for prov, fn in sw.VIDEO_SOURCES:
                    if prov not in have or sw._VFAIL.get(prov, 0) >= 3:
                        continue
                    try:
                        got = fn(q, seed + idx + qi)
                        if not got:
                            continue
                        url, credit = got
                        dest = tmp / f"clip_{idx}.mp4"
                        sw._fetch_video(url, dest)
                        frames = sw._load_clip(dest, float(cfg.get("broll_seconds", 3.5)), sb.FPS, cw, ch, seed + idx)
                        if frames == "face" or not frames:
                            continue
                        sb.CLIPS_REF[id(sc)] = frames
                        credits.append(credit)
                        log(f"  scene {idx + 1}: video b-roll from {prov} ('{q}')")
                        placed = True
                        break
                    except Exception as e:  # noqa: BLE001
                        sw._VFAIL[prov] = sw._VFAIL.get(prov, 0) + 1
                        log(f"  b-roll {prov} unavailable for '{q}': {str(e)[:100]}")
        return credits

    sw.attach_clips = attach_clips2

    # ---- layout: depth tiers, no overlap, free side for the animal ----
    prev_layout = sb.layout_props

    def layout3(sc, hero_x, comp_x):
        names = [n for n in sc.get("props", []) if n in sw.BIG_SPEC]
        if not names:
            return prev_layout(sc, hero_x, comp_x)
        gy = C["ground_y"]
        panel = next((n for n in names if n in sw.PANELS), None)
        scen = next((n for n in names if n in sw.SCENERY), None)
        anim = next((n for n in names if n not in sw.SCENERY and n not in sw.PANELS), None)
        free = 0.74 if hero_x < 0.45 else (0.26 if hero_x > 0.55 else 0.78)
        out = []
        if scen:  # far tier: smaller, higher, hazed by the draw wrapper
            x, y, size, delay = sw.BIG_SPEC[scen]
            if scen == "moon":
                x, y = (0.24 if hero_x > 0.55 else 0.76), 0.28
            else:
                x, y, size = 0.5, gy - 0.035, size * 0.82
            out.append((scen, W * x, H * y, size, delay, bool(g["PROPS"][scen][1])))
        if panel:  # sits to the free side, high, never behind the hero
            x, y, size, delay = sw.BIG_SPEC[panel]
            out.append((panel, W * (0.27 if free > 0.5 else 0.73), H * 0.43, size * 0.62, delay, False))
        if anim:  # mid tier
            x, y, size, delay = sw.BIG_SPEC[anim]
            ground = bool(g["PROPS"][anim][1])
            if comp_x is not None:  # cast occupies both sides: animal stands between them, smaller and behind
                ax, size, ay = 0.50, size * 0.62, (gy - 0.05 if ground else y)
            else:
                ax, size, ay = free, size * 0.90, (gy - 0.015 if ground else y)
            if anim == "koi":
                ay = gy + 0.03
            out.append((anim, W * ax, H * ay, size, delay, ground))
        rest = dict(sc)
        rest["props"] = [n for n in sc.get("props", []) if n not in sw.BIG_SPEC][:2]
        if rest["props"] and not panel:
            out += prev_layout(rest, hero_x, comp_x)
        return out

    sb.layout_props = layout3

    # ---- characters: bigger, raised ground line, breathing, entrance overshoot ----
    hero_dy = H * (0.93 - C["ground_y"])
    comp_dy = H * (0.915 - (C["ground_y"] - C["comp_ground_offset"]))
    orig_char = sb.character_state

    def character3(*a, **k):
        col, msk, cx, fy, ch, lift = orig_char(*a, **k)
        try:
            t = float(a[3]) if len(a) > 3 else 1.0
            ent = 1 + 0.05 * math.exp(-6 * t) * math.cos(16 * t) if t < 1.2 else 1.0
            br = 0.010 * math.sin(2 * math.pi * 0.45 * t)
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

    # ---- props: drift against the camera, atmospheric haze on distant scenery ----
    orig_draw = sb.draw_prop

    def draw3(cur, name, px, py, ps, t, u, delay, *rest):
        dep = DEPTH.get(name, 0.75)
        dx = (u - 0.5) * C["prop_drift"] * (0.4 + dep)
        far = name in SCENERY_FAR
        if not far or C["haze"] <= 0:
            return orig_draw(cur, name, px + dx, py, ps, t, u, delay, *rest)
        hw, up, dn = sb.PROP_EXT.get(name, sw.NEW_EXT.get(name, (200, 300, 20)))
        k = ps * H / 1280.0
        x0, x1 = int(max(0, px + dx - (hw + 40) * k)), int(min(W, px + dx + (hw + 40) * k))
        y0, y1 = int(max(0, py - (up + 40) * k)), int(min(H, py + (dn + 40) * k))
        if x1 <= x0 or y1 <= y0:
            return orig_draw(cur, name, px + dx, py, ps, t, u, delay, *rest)
        before = cur[y0:y1, x0:x1].copy()
        orig_draw(cur, name, px + dx, py, ps, t, u, delay, *rest)
        roi = cur[y0:y1, x0:x1]
        m = (cv2.absdiff(roi, before).max(axis=2) > 0)
        if m.any():
            haze = np.array([232, 230, 224], np.float32)
            r = roi.astype(np.float32)
            r[m] = r[m] * (1 - C["haze"]) + haze * C["haze"]
            roi[:] = np.clip(r, 0, 255).astype(np.uint8)

    sb.draw_prop = draw3

    # ---- final grade on every frame ----
    if C["post_fx"]:
        orig_proc = sb._Fx.process

        def process3(self, fr, i):
            fr = orig_proc(self, fr, i)
            try:
                return post_fx(fr, C["bloom"])
            except Exception:  # noqa: BLE001
                return fr

        sb._Fx.process = process3

    # ---- automatic safety gate: upload stays public, unless the script trips a risky-wording filter ----
    risky = re.compile(r"\b(guaranteed|guarantee[sd]? returns?|get rich|double your money|risk[- ]free|you should (?:buy|sell|invest)|i recommend|buy this|sell your|"
                       r"as an? (?:financial )?(?:expert|advis[eo]r)|trust me)\b", re.I)
    prev_upload = g["upload_youtube"]

    def upload_guard(video, story, lang, credits, privacy, thumb=None):
        text = " ".join([story.get("title", ""), story.get("description", "")] + [s_.get("narration", "") for s_ in story.get("scenes", [])])
        hits = sorted({m.lower() for m in risky.findall(text)})
        if hits and privacy == "public":
            log(f"  (cine) risky wording found {hits}: this video is uploaded PRIVATE for you to check")
            privacy = "private"
        return prev_upload(video, story, lang, credits, privacy, thumb)

    g["upload_youtube"] = upload_guard

    log(f"  cine pack ready: {len(SPINES)} story structures, +{len(NEW_ASSETS)} props, +2 humans, ground line {C['ground_y']}, hero x{C['hero_scale']}, bloom + split toning")
