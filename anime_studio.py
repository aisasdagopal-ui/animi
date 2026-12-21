#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
INK-WASH ANIME STUDIO  -  one-file production controller

Pipeline (all CPU, all free tiers):
  1. Gemini writes an original short story + scene plan (JSON).
  2. Gemini TTS reads the whole story in ONE call (saves free quota).
  3. Scene timing is found from the audio itself (quiet gaps).
  4. Each scene gets a relevant visual: your own asset > optional Pexels/Wikimedia
     stock photo (turned into an ink painting) > finance-specific procedural art
     or a local ink-wash fallback (always works, no image API key needed).
  5. A light numpy/OpenCV renderer animates every scene at 12 fps:
     camera moves, ink-bleed paint-in transitions, mist, petals, rain, snow,
     animated brush line, captions, paper grain.  Frames are piped straight
     into FFmpeg (no PNG files on disk).
  6. Optional upload to YouTube (OAuth refresh token).

Run locally or in GitHub Actions:
  python anime_studio.py --demo            # no API keys needed, tests the renderer
  python anime_studio.py --no-upload       # real story + voice, no upload
  python anime_studio.py                   # full run, uploads if secrets exist
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import re
import subprocess
import shutil
import sys
import shutil
import time
import wave
from pathlib import Path
from string import Template

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont, features

ROOT = Path(__file__).resolve().parent
CFG = json.loads(Path(os.environ.get("STUDIO_CONFIG", ROOT / "config" / "studio.json")).read_text(encoding="utf-8"))
R = CFG["render"]
W, H, FPS = int(R["width"]), int(R["height"]), int(R["fps"])
OUT_DIR = ROOT / "output"
CACHE_DIR = ROOT / "cache" / "images"
STATE_FILE = ROOT / "data" / "state.json"

CAMERAS = ["zoom_in", "zoom_out", "pan_up", "pan_down", "drift_left", "drift_right"]
EFFECTS = ["none", "mist", "petals", "rain", "snow", "coins", "fireflies", "lanterns", "leaves"]
LANG_NAME = {"en": "English", "hi": "Hindi (Devanagari script)"}
PAPER = np.array([0.86, 0.93, 0.97], np.float32)  # warm rice-paper colour, BGR 0..1
VERMILION = (45, 60, 205)  # BGR


_T0 = time.time()


def log(*a):
    m, sec = divmod(int(time.time() - _T0), 60)
    print(f"[{m:02d}:{sec:02d}]", *a, flush=True)


def env(*names):
    """First non-empty environment variable among several accepted names."""
    for n in names:
        v = os.environ.get(n)
        if v:
            return v
    return None


def with_deadline(seconds: float, fn):
    """Run fn() but raise TimeoutError if it takes longer than `seconds`: a stuck network call can never block the whole run."""
    import signal

    if not hasattr(signal, "SIGALRM"):
        return fn()

    def _boom(signum, frame):
        raise TimeoutError(f"timed out after {int(seconds)}s")

    old = signal.signal(signal.SIGALRM, _boom)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def retry(fn, tries=None, base=None, deadline=None):
    """Retry only transient API/network failures, including Gemini 503/504 overloads."""
    attempts = max(1, int(tries or CFG.get("retry_attempts", 3)))
    base_wait = max(1, int(base or CFG.get("retry_base_seconds", 5)))
    hard_deadline = deadline or float(CFG.get("call_deadline_s", 65))
    last_error = None
    for i in range(attempts):
        try:
            return with_deadline(hard_deadline, fn)
        except Exception as e:  # noqa: BLE001
            last_error = e
            msg = (type(e).__name__ + " " + str(e)).lower()
            permanent = any(token in msg for token in (
                "400 bad request", "401 unauthorized", "403 forbidden", "404 not found",
                "permission_denied", "not_found", "invalid_argument", "invalid_arg",
                "api key not valid", "billing not enabled",
            ))
            transient = any(token in msg for token in (
                "429", "500", "502", "503", "504", "resource_exhausted", "unavailable",
                "internal", "deadline_exceeded", "timed out", "timeout", "readerror",
                "connectionerror", "connection reset", "temporarily unavailable", "service unavailable",
                "remote end closed", "bad gateway", "gateway timeout",
            ))
            if permanent or not transient or i >= attempts - 1:
                if i < attempts - 1 and permanent:
                    log(f"  ! permanent API error; moving to next model: {str(e)[:160]}")
                raise
            wait = min(float(CFG.get("retry_max_seconds", 25)), base_wait * (2 ** i))
            if "429" in msg or "resource_exhausted" in msg:
                wait = max(wait, float(CFG.get("retry_429_seconds", 20)))
            log(f"  ! transient API error ({i + 1}/{attempts - 1}); retrying in {wait:.0f}s: {str(e)[:150]}")
            time.sleep(wait)
    raise last_error  # defensive: the loop normally returns or raises above


# ----------------------------------------------------------------------------
# 1. STORY (Gemini)
# ----------------------------------------------------------------------------
_client = None


def gemini():
    global _client
    if _client is None:
        from google import genai

        from google.genai import types

        _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options=types.HttpOptions(timeout=int(CFG.get("gemini_timeout_s", 90)) * 1000))
    return _client


STORY_PROMPT = Template(
    """You are the head writer of "$channel", a YouTube Shorts channel for adults in the United States. Cover consumer scams, practical personal finance, broad stock-market education, IPO developments, and important money news as gripping ink-wash mini-thrillers. The host is $hero, a calm traveller who investigates money stories and explains what matters, speaking in the first person to the viewer.
Current content pillar: $pillar. Stay focused on this pillar for this episode.
Language of narration, captions, title and description: $lang_name
$currency_note

TODAY'S ASSIGNMENT
Topic: $topic
Story type: $story_type
The angle nobody talks about: $angle
Suggested opening line (improve it if you can): $hook
Facts you may state (use ONLY these for specific claims; never invent numbers, names, dates or statistics): $facts
Where the facts come from: $sources
Protective or useful step to give viewers: $action

HOW TO WRITE IT (about $words words, spoken in about $seconds seconds)
1. HOOK, first 3 seconds: a shocking line or a question that opens a curiosity gap. Never start with "Hi", "Today", "Welcome", "Let me tell you" or the host's name.
2. STAKES: show what a real-feeling person could lose or gain, with a concrete dollar figure when it is an imagined example (say "imagine" for made-up examples).
3. SUSPENSE: build tension. Use turns such as "but here is the part nobody mentions". Reveal how the trick or the news really works, step by step, in plain words: name the psychological levers (urgency, fear, authority, secrecy, greed). Describe red flags and mechanisms only. Never give instructions that would help someone commit fraud.
4. TWIST: one surprising truth most people do not know.
5. WHAT TO DO: one clear, specific step the viewer can take today.
6. LOOP ENDING: the last line connects back to the hook or asks a question that makes people comment (for example "Would you have caught it?"), then a short invitation to follow for the next one.
Style: short punchy spoken sentences, varied rhythm, vivid and concrete, like a gripping true-story podcast. No lecturing. Do not use stock phrases such as "pay yourself first", "start early" or "compound interest" unless that is exactly today's topic. For US viewers write dollars ($), and mention US agencies (FTC, IRS, CFPB, SEC, FBI) only if they appear in the facts. Cite the source naturally once ("according to the FTC ...") when facts come from a source.
Rules: this is education, not financial, legal or tax advice. Never recommend buying or selling an investment, give price targets, or predict returns. A company or security name may appear only when it is explicitly present in the supplied source facts and is essential to explain the news. Never promise returns. No get-rich-quick language. No real private people. Keep every claim conservative and correct.

SCENES: split the story into $n_min to $n_max scenes (the first scene is the hook and should be short). For every scene give:
- narration: the spoken text.
- caption: 3 to 7 words shown on screen (punchy, curiosity or warning).
- image_prompt: ENGLISH, one rich sentence of 35 to 60 words for an AI painter. Name the exact place, the time of day, the weather and the light, then three concrete objects: one in the foreground, one in the middle ground, one far away, and a mood colour. Keep a flat open ground area across the lower third where the characters will stand. Settings to choose from: small-town main street, suburban driveway at night, bank lobby, diner, apartment living room with a glowing laptop, highway gas station, subway platform, shopping mall, office cubicles, rainy window, city rooftop. Change the setting between scenes. The scene must match what the narration says. No people, no text or letters.
- stock_query: ENGLISH, 2 to 5 plain words naming the most relevant FINANCE-RELATED physical subject to photograph for this exact scene, used to search free stock libraries. Examples: "credit card closeup", "bank branch exterior", "stock exchange floor", "trading desk monitors", "IPO prospectus desk", "kitchen bills calculator", "phone banking app", "small business checkout", "paycheck budget notebook". Avoid unrelated landscapes, generic mountains, or vague abstract terms. No logos, text, people, or brands.
- keywords: 1 to 3 ENGLISH lowercase words.
- camera: one of $cams
- effect: one of $effs
- emotion of $hero in this scene: one of $emos
- gesture of $hero: one of $gests
- action of $hero: one of $acts
- position of $hero on screen: one of $poss
- companion standing next to $hero in this scene: one of $comps. grandma = Grandma Rose, wise and calm; uncle = Mr. Park, a local shopkeeper (prices, fees, interest); friend = Maya, a young friend who asks questions or falls for the trick; scammer = a sly hooded figure in sunglasses (use only in scenes that show the trick); banker = a banker in glasses and a red tie. Use a companion in 4 to 6 scenes. When one is present, bring them into the narration (for example: "Maya got a text ...").
- props: 2 to 4 objects that visibly act out the financial idea, chosen ONLY from: $props. Prefer specific objects that match this scene, and vary the combination across scenes. Meanings: coin_jar = savings, coin_stack = an amount growing, piggy_bank = a saving habit, tea_stall = a coffee cart or small daily spends, shop = buying and prices, wallet = cash, phone = digital payments, calls or texts, calendar = due dates or paydays, sapling = slow growth, graph_up = rising numbers, graph_down = falling numbers or losses, umbrella = protection, lantern = hope or goals, clock = time pressure, shield = safety or insurance, money_coin = money or a price, house = a big goal, warning_sign = danger or a red flag, envelope = a suspicious email or letter, credit_card = cards, debt or fraud, lock = security, magnifier = checking details, bank = banks and rates. Pick the props that match the narration of that scene.
- crowd: true when the place is busy with people (street, market, bank, mall, subway), otherwise false.
- art_queries: 3 museum search terms, 1 to 3 plain English words each, for a picture of classical East Asian art (Japanese woodblock prints, Chinese ink paintings) that fits this scene. The pictures come from museum collections, so name CLASSICAL subjects, never modern objects. Translate the idea into a classical motif: bank or vault = castle gate, storehouse, merchant house; scam or trick = fox, mask, night, mist, shadow; panic or time pressure = storm, rain, waves, fire, bridge in rain; money = merchant, rice, market, boats, coins; loss or falling = waterfall, autumn leaves, snow, sinking boat; hope = sunrise, cherry blossom, spring, mountain; crowd = festival, street, ferry; a secret = moon, lantern, mist; a warning = tiger, dragon, thunder. Useful subjects: storm, rain, snow, moon, night, bridge, boat, waves, mountain, river, waterfall, village, market, merchant, castle, gate, temple, teahouse, festival, fox, crane, carp, tiger, dragon, bamboo, pine, plum blossom, cherry blossom, sunrise, harbor, ferry, scroll, lantern, fireworks, road. Make the 3 terms different and ordered from best match to safest.
- art_style: japanese (woodblock print) or chinese (ink painting) or any. Mix them across the story, and use the style that suits the mood (storms and night scenes: japanese; calm mountains and rivers: chinese).
- music: the mood of the background music for this scene, one of $moods. Let it change with the story (for example tense, then mystery, then hopeful at the solution).
- sfx: 0 to 2 sound effects for this scene, only when they add to the moment, from: $sfxs. coin = money moment, gong = big reveal or shock, taiko = drum hit for danger or a decision, whoosh = fast change, heartbeat = fear or suspense, tick = clock or time pressure, bell = calm insight.
Acting: change $hero's emotion from scene to scene to match the moment and use at least six different emotions across the story. Use the stronger ones (shocked, scared, angry, laughing, sad) at the real turning points. Use gestures that fit: think (hand on chin) when working something out, facepalm for a mistake, cheek (hands on cheeks) for shock, cheer for the happy ending, shrug, wave, stop (palm out) for a warning. Do not repeat the same emotion in two scenes in a row.
Also give: title (max 60 characters, curiosity-driven, no clickbait lies), description (2 sentences that tease the story), tags (12 to 15 short tags about personal finance, scams, money news and this topic, no # sign).
Titles already used, do not repeat or imitate: $used
Return ONLY valid JSON in this shape:
{"title":"","description":"","tags":[],"scenes":[{"narration":"","caption":"","image_prompt":"","stock_query":"","keywords":[],"camera":"","effect":"","emotion":"","gesture":"","action":"","position":"","companion":"","props":[],"crowd":false,"art_queries":["","",""],"art_style":"","music":"","sfx":[]}]}"""
)

REVIEW_PROMPT = Template(
    """You are a careful financial-education editor. Below is a short-video story as JSON.
Check it for factual mistakes, misleading or risky claims (guaranteed returns, specific products or stocks, tax or legal advice, get-rich-quick wording, invented statistics or names).
Specific claims must be supported by these allowed facts, or be clearly framed as an imagined example:
$facts
Fix problems by editing the text only. Keep the same JSON structure, the same language ($lang_name), the same number of scenes and the same non-text fields. Keep each narration about the same length and keep the suspense and the hook.
If nothing needs fixing, return the JSON unchanged. Return ONLY the JSON.

$story"""
)

EMOTIONS = ["neutral", "happy", "worried", "surprised", "determined", "shocked", "sad", "angry", "suspicious", "laughing", "scared", "thinking"]
MUSIC_MOODS = ["tense", "mystery", "sad", "hopeful", "upbeat", "triumphant", "calm"]
SFX_KINDS = ["coin", "gong", "taiko", "whoosh", "heartbeat", "tick", "bell"]
ART_STYLES = ["japanese", "chinese", "any"]
GESTURES = ["none", "point", "coin", "open", "think", "facepalm", "cheek", "cheer", "shrug", "wave", "stop"]
ACTIONS = ["stand", "walk", "jump"]
COMPANIONS = ["none", "grandma", "uncle", "friend", "scammer", "banker"]
COMP_EMO = {"neutral": "neutral", "happy": "happy", "worried": "determined", "surprised": "happy", "determined": "happy", "shocked": "scared", "sad": "sad", "angry": "worried", "suspicious": "suspicious", "laughing": "happy", "scared": "determined", "thinking": "thinking"}
POSITIONS = ["left", "center", "right"]


def parse_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.M).strip()
    return json.loads(text)


def clean_story(d: dict) -> dict:
    scenes = []
    for s in d.get("scenes", []):
        nar = str(s.get("narration", "")).strip()
        if not nar:
            continue
        cam = s.get("camera")
        eff = s.get("effect")
        scenes.append(
            {
                "narration": nar,
                "caption": str(s.get("caption", "")).strip()[:90],
                "image_prompt": str(s.get("image_prompt") or "misty ink-wash mountains at dawn"),
                "stock_query": str(s.get("stock_query") or "misty mountains"),
                "keywords": [str(k).lower() for k in (s.get("keywords") or [])][:3],
                "camera": cam if cam in CAMERAS else random.choice(CAMERAS),
                "effect": eff if eff in EFFECTS else "mist",
                "emotion": s.get("emotion") if s.get("emotion") in EMOTIONS else "neutral",
                "gesture": s.get("gesture") if s.get("gesture") in GESTURES else "none",
                "action": s.get("action") if s.get("action") in ACTIONS else "stand",
                "position": s.get("position") if s.get("position") in POSITIONS else random.choice(["left", "right"]),
                "companion": s.get("companion"),
                "props": s.get("props") or [],
                "crowd": bool(s.get("crowd")),
                "art_queries": [str(q).strip().lower()[:40] for q in (s.get("art_queries") or []) if str(q).strip()][:3],
                "art_style": s.get("art_style") if s.get("art_style") in ART_STYLES else "any",
                "music": s.get("music") if s.get("music") in MUSIC_MOODS else None,
                "sfx": [x for x in (s.get("sfx") or []) if x in SFX_KINDS][:2],
            }
        )
        normalize_scene(scenes[-1])
    if len(scenes) < 3:
        raise ValueError("story has fewer than 3 scenes")
    return {
        "title": str(d.get("title") or "Ink Story")[:95],
        "description": str(d.get("description") or "").strip(),
        "tags": [str(t).lstrip("#") for t in (d.get("tags") or [])][:15],
        "scenes": scenes,
    }


# ----------------------------------------------------------------------------
# 0. NEWS  ->  TODAY'S STORY BRIEF  (what is happening in money right now?)
# ----------------------------------------------------------------------------
EDITOR_PROMPT = Template(
    """You are the head editor of "$channel", a fast-growing YouTube Shorts channel that tells money news and scam-awareness stories to adults in the United States as gripping 50-second mini-thrillers.
Today is $today. Below are real headlines collected in the last few days. Pick the ONE item (or two closely related items) that can become the most gripping, useful and shareable short story for ordinary Americans right now.
Prefer the assigned content pillar: consumer scams and fraud prevention; practical personal finance (credit, debt, saving, retirement, household costs); stock-market education and verified market developments (indexes, earnings, volatility, diversification); IPO filings and listing developments; or current money/economic news (rates, prices, jobs, banking, benefits). Select only a topic supported by the supplied headlines.
Avoid: celebrity gossip, politics without a money angle, unsupported market forecasts, buy/sell tips, anything you cannot explain safely, and topics too close to these recent ones: $used
HEADLINES:
$items
Return ONLY valid JSON:
{"topic":"one plain sentence on what happened","story_type":"scam | warning | news | secret","angle":"the surprising thing nobody is telling people about this (one sentence)","hook":"an opening line under 14 words that makes people stop scrolling","facts":["3 to 5 short facts that are stated or clearly implied by the headlines above, nothing else"],"source_ids":[0],"action":"one simple protective or useful step for viewers"}"""
)


def _parse_date(txt: str):
    from datetime import datetime, timezone
    from email.utils import parsedate_to_datetime

    if not txt:
        return None
    try:
        d = parsedate_to_datetime(txt)
    except Exception:  # noqa: BLE001
        try:
            d = datetime.fromisoformat(txt.replace("Z", "+00:00"))
        except Exception:  # noqa: BLE001
            return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def fetch_feed(name: str, url: str) -> list[dict]:
    import xml.etree.ElementTree as ET

    r = requests.get(url, timeout=12, headers={"User-Agent": "Mozilla/5.0 (compatible; MoneyShortsBot/1.0)"})
    r.raise_for_status()
    root = ET.fromstring(r.content)
    out = []
    for it in root.iter():
        if it.tag.split("}")[-1] not in ("item", "entry"):
            continue
        title = link = date = summ = ""
        for ch in it:
            tg = ch.tag.split("}")[-1]
            if tg == "title":
                title = (ch.text or "").strip()
            elif tg == "link":
                link = (ch.text or ch.attrib.get("href") or "").strip()
            elif tg in ("pubDate", "published", "updated"):
                date = (ch.text or "").strip()
            elif tg in ("description", "summary"):
                summ = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", ch.text or "")).strip()[:220]
        if title:
            out.append({"title": title, "url": link, "publisher": name, "date": date, "summary": summ})
    return out


def gather_news() -> list[dict]:
    from datetime import datetime, timedelta, timezone

    cfg = CFG.get("news", {})
    cutoff = datetime.now(timezone.utc) - timedelta(days=int(cfg.get("max_age_days", 4)))
    items, seen = [], set()
    for name, url in cfg.get("feeds", []):
        try:
            got = retry(lambda: fetch_feed(name, url), tries=2, base=3, deadline=25)
        except Exception as e:  # noqa: BLE001
            log(f"  feed {name} failed: {str(e)[:90]}")
            continue
        n = 0
        for it in got[:25]:
            d = _parse_date(it["date"])
            key = re.sub(r"\W+", "", it["title"].lower())[:60]
            if key in seen or (d is not None and d < cutoff):
                continue
            seen.add(key)
            it["_d"] = d
            items.append(it)
            n += 1
        log(f"  feed {name}: {n} fresh headlines")
    items.sort(key=lambda x: x["_d"] or datetime(2000, 1, 1, tzinfo=timezone.utc), reverse=True)
    return items[: int(cfg.get("max_headlines", 40))]


def grounded_news() -> list[dict]:
    """Fallback: ask Gemini with Google Search for the latest US money/fraud stories."""
    from google.genai import types

    prompt = (
        "Use Google Search. List the 12 most important and attention-grabbing US personal-finance, consumer-fraud and money news stories "
        "from the last 3 days (scams, banks, taxes, credit, prices, jobs, benefits, markets, crypto). Return ONLY a JSON array of objects "
        '{"title":"","publisher":"","url":"","date":"","summary":""}.'
    )
    for model in CFG["models"]["text"]:
        try:
            r = retry(
                lambda: gemini().models.generate_content(model=model, contents=prompt, config=types.GenerateContentConfig(tools=[types.Tool(google_search=types.GoogleSearch())], temperature=0.3)),
                tries=2, base=8,
            )
            data = json.loads(re.search(r"\[.*\]", r.text, re.S).group(0))
            return [{"title": str(d.get("title", "")), "url": str(d.get("url", "")), "publisher": str(d.get("publisher", "web")), "date": str(d.get("date", "")), "summary": str(d.get("summary", ""))[:220]} for d in data if d.get("title")]
        except Exception as e:  # noqa: BLE001
            log(f"  grounded news via {model} failed: {str(e)[:120]}")
    return []


def _active_pillar(state: dict) -> dict:
    rotation = CFG.get("content_rotation") or []
    if not rotation:
        return {"id": "personal_finance", "label": "Personal finance", "keywords": [], "fallback_topics": CFG.get("topics", [])}
    episode = int(state.get("episode", 0))
    return rotation[episode % len(rotation)]


def _headline_score(item: dict, keywords: list[str]) -> int:
    blob = (str(item.get("title", "")) + " " + str(item.get("summary", ""))).lower()
    return sum(1 for keyword in keywords if keyword.lower() in blob)


def _brief_from_headline(item: dict, pillar: dict) -> dict:
    title = str(item.get("title", "Money news update")).strip()
    summary = str(item.get("summary", "")).strip()
    facts = [title]
    if summary:
        facts.append(summary)
    pillar_id = pillar.get("id", "latest_money_news")
    story_type = "scam" if pillar_id == "scam_alert" else ("secret" if pillar_id == "personal_finance" else "news")
    return {
        "topic": title,
        "story_type": story_type,
        "angle": f"Explain the confirmed details and practical implications for ordinary people, specifically through the {pillar.get('label', 'finance')} lens.",
        "hook": "This money headline has a detail worth checking.",
        "facts": facts,
        "action": "Check the original source and understand the details before making a financial decision.",
        "sources": [{"publisher": item.get("publisher", "RSS source"), "title": title, "url": item.get("url", "")}],
        "pillar_id": pillar_id,
        "pillar_label": pillar.get("label", "Finance"),
    }


def get_brief(state: dict) -> dict:
    """Choose an RSS-backed story from the episode's rotating finance pillar."""
    from datetime import date

    pillar = _active_pillar(state)
    pillar_id = pillar.get("id", "personal_finance")
    pillar_label = pillar.get("label", pillar_id.replace("_", " ").title())
    log(f"  content rotation: {pillar_label}")
    items = gather_news()
    if CFG.get("news", {}).get("use_gemini_search_fallback", False) and len(items) < 8:
        log("  few RSS headlines; using optional Gemini Search fallback")
        items += grounded_news()

    keywords = pillar.get("keywords", [])
    if pillar_id == "latest_money_news":
        selected = list(items)
    else:
        selected = [it for it in items if _headline_score(it, keywords) > 0]
    from datetime import datetime, timezone
    selected.sort(key=lambda x: (x.get("_d") or _parse_date(x.get("date", "")) or datetime(2000, 1, 1, tzinfo=timezone.utc)).timestamp(), reverse=True)
    selected = selected[:40]

    used = "; ".join((state.get("topics", []) + state.get("titles", []))[-25:]) or "none"
    if selected:
        try:
            from google.genai import types
        except Exception as e:  # noqa: BLE001
            log(f"  Gemini SDK unavailable; using the selected RSS headline: {str(e)[:120]}")
            return _brief_from_headline(selected[0], pillar)
        listing = "\n".join(
            f"[{i}] {it['publisher']} | {str(it.get('date', ''))[:16]} | {it['title']}" + (f" - {it['summary']}" if it.get("summary") else "")
            for i, it in enumerate(selected)
        )
        prompt = EDITOR_PROMPT.safe_substitute(channel=CFG["channel_name"], today=date.today().isoformat(), used=used, items=listing)
        prompt += (
            f"\n\nMANDATORY PILLAR: {pillar_label}. Select only a headline that fits this pillar. "
            "Use only facts stated in the listed headlines/summaries. Do not invent figures, dates, company details, IPO terms, market moves, or policy changes. "
            "If none of the listed items truly fits, choose the closest relevant item or return a cautious general topic."
        )
        t_start = time.time()
        for model in CFG["models"]["text"]:
            if time.time() - t_start > float(CFG.get("editor_step_budget_s", 300)):
                log("  editor step budget used; using the best matching RSS headline")
                break
            try:
                r = retry(lambda: gemini().models.generate_content(
                    model=model, contents=prompt,
                    config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.55),
                ))
                d = parse_json(r.text)
                if not d.get("topic"):
                    continue
                ids = [int(i) for i in (d.get("source_ids") or []) if str(i).isdigit() and int(i) < len(selected)][:3]
                brief = {
                    "topic": str(d["topic"]),
                    "story_type": "scam" if pillar_id == "scam_alert" else ("secret" if pillar_id == "personal_finance" else "news"),
                    "angle": str(d.get("angle", "")),
                    "hook": str(d.get("hook", "")),
                    "facts": [str(f) for f in (d.get("facts") or [])][:5],
                    "action": str(d.get("action", "")),
                    "sources": [{"publisher": selected[i]["publisher"], "title": selected[i]["title"], "url": selected[i]["url"]} for i in ids],
                    "pillar_id": pillar_id, "pillar_label": pillar_label,
                }
                log(f"  selected {brief['story_type']} topic: {brief['topic'][:110]}")
                return brief
            except Exception as e:  # noqa: BLE001
                log(f"  editor model {model} failed: {str(e)[:140]}")
        log("  editor models unavailable; deriving a brief from the RSS headline without inventing details")
        brief = _brief_from_headline(selected[0], pillar)
        brief["pillar_id"] = pillar_id
        brief["pillar_label"] = pillar_label
        return brief

    fallback_topics = pillar.get("fallback_topics") or CFG.get("topics", [])
    rotation = CFG.get("content_rotation", [])
    episode = int(state.get("episode", 0))
    occurrence = sum(1 for offset in range(episode) if rotation and rotation[offset % len(rotation)].get("id") == pillar_id)
    topic_index = occurrence % max(1, len(fallback_topics))
    topic = fallback_topics[topic_index] if fallback_topics else "A practical money lesson"
    log(f"  no recent RSS headline matched {pillar_label}; using safe evergreen topic: {topic[:100]}")
    story_type = "scam" if pillar_id == "scam_alert" else ("secret" if pillar_id == "personal_finance" else "news")
    return {
        "topic": topic, "story_type": story_type, "angle": "Explain the overlooked detail in a practical, balanced way.",
        "hook": "The detail most people miss can change the whole decision.",
        "facts": [], "action": "Check the relevant official source and your own circumstances before acting.",
        "sources": [], "pillar_id": pillar_id, "pillar_label": pillar_label,
    }


def fallback_story(brief: dict, lang: str) -> dict:
    """Create a conservative offline story if every text model is temporarily unavailable."""
    pillar = brief.get("pillar_id", "personal_finance")
    topic = str(brief.get("topic") or "a money decision")
    common = {
        "scam_alert": [
            ("One ordinary message can turn a normal day into a money emergency.", "The message feels urgent", "phone banking app", ["phone", "warning_sign"], ["phone", "warning_sign", "credit_card"]),
            ("The trick is designed to make you react before you stop and check.", "Pressure is the weapon", "credit card closeup", ["credit", "scam"], ["credit_card", "clock"]),
            ("A convincing screen or caller is not proof that the request is genuine.", "Looks real is not proof", "home desk laptop", ["phone", "fraud"], ["phone", "magnifier", "lock"]),
            ("A small pause gives you time to verify the message through a trusted channel.", "Pause and verify", "bank branch exterior", ["bank", "security"], ["bank", "shield"]),
            ("Never use the contact details or links supplied in a suspicious message.", "Do not use its link", "smartphone on desk", ["phone", "security"], ["phone", "lock", "magnifier"]),
            ("Check the account using the official app or the number printed on your card.", "Use a trusted route", "credit card and phone", ["credit", "phone"], ["credit_card", "phone", "shield"]),
            ("If you already shared information, contact the provider quickly and secure your access.", "Act quickly to protect access", "bank desk documents", ["bank", "protection"], ["bank", "lock", "calendar"]),
            ("Would you have noticed the warning sign? Follow for another money story.", "Would you spot it?", "financial district skyline", ["money", "warning"], ["warning_sign", "magnifier"]),
        ],
        "stock_market": [
            ("A market headline can sound dramatic, but one move never tells the whole story.", "One market move is not everything", "stock exchange floor", ["market", "stock"], ["graph_down", "magnifier"]),
            ("Prices can react to earnings, interest rates, expectations, and unexpected news.", "Many forces move prices", "trading desk monitors", ["stock", "market"], ["graph_up", "calendar"]),
            ("A rising chart does not mean every company is doing well.", "A green chart is not a guarantee", "market chart monitor", ["chart", "stocks"], ["graph_up", "magnifier"]),
            ("A falling chart does not explain the reason by itself either.", "A drop needs context", "financial district skyline", ["market", "city"], ["graph_down", "magnifier"]),
            ("Look at the time period, the source, and what actually changed.", "Check the context", "financial report desk", ["report", "market"], ["calendar", "magnifier", "graph_down"]),
            ("Avoid making a rushed decision from a short clip or a single headline.", "Do not chase the headline", "home laptop finance desk", ["finance", "laptop"], ["phone", "clock", "shield"]),
            ("Understand risk, diversification, and your own time horizon before investing.", "Know the risk first", "investment notebook desk", ["investing", "notebook"], ["wallet", "calendar", "shield"]),
            ("The useful question is not just what moved, but why. Follow for more.", "Ask why it moved", "stock exchange building", ["market", "exchange"], ["magnifier", "graph_up"]),
        ],
        "ipo_watch": [
            ("A new stock-market listing can attract attention before investors understand the details.", "A new listing draws attention", "stock exchange bell", ["ipo", "exchange"], ["bank", "magnifier"]),
            ("An IPO is when a company offers shares to public-market investors for the first time.", "What an IPO actually means", "IPO prospectus desk", ["ipo", "prospectus"], ["envelope", "magnifier", "money_coin"]),
            ("The headline price is only one part of the offering documents.", "The headline is only one part", "financial documents desk", ["ipo", "documents"], ["calendar", "magnifier"]),
            ("Investors should understand the business, risks, use of proceeds, and share structure.", "Read beyond the price", "investment prospectus closeup", ["prospectus", "finance"], ["magnifier", "wallet", "bank"]),
            ("Early trading can be volatile, and the first price is not a promise.", "Early trading can swing", "trading floor monitors", ["trading", "market"], ["graph_up", "graph_down"]),
            ("Restrictions and lock-up terms can affect when some shares may be sold.", "Check the lock-up terms", "stock certificate desk", ["shares", "documents"], ["lock", "calendar", "magnifier"]),
            ("Compare the official filing with the marketing language before drawing conclusions.", "Use the official filing", "SEC filing laptop", ["filing", "laptop"], ["phone", "magnifier", "shield"]),
            ("An IPO is a business event, not an automatic investment opportunity. Follow for more.", "A listing is not a guarantee", "financial district skyline", ["ipo", "city"], ["shield", "graph_down"]),
        ],
        "latest_money_news": [
            ("A money headline can affect your household even when markets feel far away.", "This headline can reach your wallet", "financial news desk", ["news", "finance"], ["newspaper", "wallet"]),
            ("The first question is what changed, and who is directly affected.", "What actually changed?", "financial report desk", ["report", "finance"], ["magnifier", "calendar"]),
            ("A headline may describe a proposal, a decision, or a rule already in force.", "Proposal or final rule?", "office documents desk", ["policy", "documents"], ["envelope", "magnifier"]),
            ("Those are different stages, so check the date and the original source.", "Check the date and source", "laptop finance desk", ["laptop", "news"], ["phone", "calendar", "magnifier"]),
            ("Do not confuse a market reaction with a change to your personal finances.", "Market reaction versus real life", "city finance district", ["market", "city"], ["graph_down", "wallet"]),
            ("Look for the practical effect on borrowing, saving, prices, or paychecks.", "Find the household impact", "kitchen bills calculator", ["budget", "bills"], ["wallet", "calendar", "money_coin"]),
            ("Wait for reliable details before changing an important financial decision.", "Do not rush a decision", "home desk documents", ["finance", "documents"], ["clock", "shield", "magnifier"]),
            ("The details matter more than the loudest headline. Follow for the next update.", "Details beat the noise", "financial district skyline", ["news", "finance"], ["magnifier", "shield"]),
        ],
        "personal_finance": [
            ("A small money habit can quietly shape how much room you have each month.", "Small habits add up", "kitchen bills calculator", ["budget", "bills"], ["wallet", "calendar", "money_coin"]),
            ("Start by looking at what comes in and what must go out.", "Know what comes in and out", "paycheck budget notebook", ["paycheck", "budget"], ["wallet", "calendar"]),
            ("Recurring charges and interest can hide inside payments that look manageable.", "Small payments can hide costs", "credit card statement desk", ["credit", "statement"], ["credit_card", "magnifier", "calendar"]),
            ("The full cost matters more than the amount shown for one week.", "Look at the full cost", "calculator bills desk", ["calculator", "bills"], ["money_coin", "wallet", "magnifier"]),
            ("A simple written plan helps separate essentials from optional spending.", "Give every dollar a job", "home kitchen budget desk", ["budget", "notebook"], ["calendar", "wallet", "piggy_bank"]),
            ("Keep a small buffer for surprises before taking on another payment.", "Leave room for surprises", "savings jar desk", ["savings", "coins"], ["coin_jar", "shield", "calendar"]),
            ("Review the plan after a bill changes, income changes, or a goal changes.", "Review when life changes", "desk calendar calculator", ["calendar", "finance"], ["calendar", "magnifier", "wallet"]),
            ("The goal is clarity, not perfection. Follow for practical money stories.", "Clarity beats perfection", "home finance desk", ["finance", "home"], ["magnifier", "shield", "wallet"]),
        ],
    }
    # Fallback category for any configured pillar not listed above.
    records = common.get(pillar, common["personal_finance"])
    scenes = []
    emotions = ["shocked", "worried", "suspicious", "thinking", "scared", "determined", "happy", "laughing"]
    gestures = ["cheek", "none", "think", "point", "stop", "open", "cheer", "wave"]
    cameras = CAMERAS
    effects = ["mist", "rain", "none", "leaves", "coins", "mist", "petals", "none"]
    moods = ["tense", "mystery", "mystery", "sad", "tense", "calm", "hopeful", "upbeat"]
    for i, (narration, caption, stock, keywords, props) in enumerate(records):
        scenes.append({
            "narration": narration, "caption": caption,
            "image_prompt": f"A carefully composed modern American financial setting related to {stock}, cinematic ink-wash watercolor on rice paper, soft atmospheric light, muted blue and warm gold palette, three relevant objects, clear open foreground, no readable text, no logos.",
            "stock_query": stock, "keywords": keywords[:3], "camera": cameras[i % len(cameras)],
            "effect": effects[i], "emotion": emotions[i], "gesture": gestures[i],
            "action": "stand", "position": "left" if i % 2 == 0 else "right",
            "companion": "none", "props": props[:4], "crowd": False,
            "art_queries": [], "art_style": "any", "music": moods[i], "sfx": [],
        })
    story = clean_story({
        "title": ("Money story: " + topic)[:60],
        "description": f"A practical look at {topic}. Understand the details, avoid rushed decisions, and check reliable sources before acting.",
        "tags": ["personal finance", "money news", "financial education", pillar.replace("_", " ")],
        "scenes": scenes,
    })
    story["story_type"] = "scam" if pillar == "scam_alert" else "news"
    story["sources"] = brief.get("sources", [])
    story["topic"] = topic
    story["pillar_id"] = pillar
    return story


def make_story(lang: str, brief: dict, used_titles: list[str]) -> dict:
    wps = CFG["words_per_second"][lang]
    secs = CFG["target_seconds"]
    facts = "\n".join(f"- {f}" for f in brief["facts"]) or "- (none: use only general, well-known, conservative knowledge and imagined examples)"
    srcs = "; ".join(f"{x['publisher']}: {x['title']}" for x in brief["sources"]) or "general knowledge"
    prompt = STORY_PROMPT.safe_substitute(
        channel=CFG["channel_name"],
        pillar=brief.get("pillar_label", brief.get("pillar_id", "personal finance").replace("_", " ")),
        hero=CFG["character_name"],
        lang_name=LANG_NAME[lang],
        currency_note=CFG["currency_note"],
        topic=brief["topic"],
        story_type=brief["story_type"],
        angle=brief["angle"] or "what most people get wrong about this",
        hook=brief["hook"] or "(write your own)",
        facts=facts,
        sources=srcs,
        action=brief["action"] or "one simple, safe step",
        words=int(secs * wps),
        seconds=secs,
        n_min=8,
        n_max=11,
        cams=", ".join(CAMERAS),
        effs=", ".join(EFFECTS),
        emos=", ".join(EMOTIONS),
        gests=", ".join(GESTURES),
        acts=", ".join(ACTIONS),
        poss=", ".join(POSITIONS),
        comps=", ".join(COMPANIONS),
        props=", ".join(PROP_KINDS),
        moods=", ".join(MUSIC_MOODS),
        sfxs=", ".join(SFX_KINDS),
        used="; ".join(used_titles[-30:]) or "none yet",
    )
    try:
        from google.genai import types
    except Exception as e:  # noqa: BLE001
        log(f"  Gemini SDK unavailable; using local story template: {str(e)[:120]}")
        return fallback_story(brief, lang)

    def ask(model, text, temp):
        return retry(
            lambda: gemini().models.generate_content(
                model=model,
                contents=text,
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=temp),
            ),
            tries=3,
        )

    last = None
    t_start = time.time()
    for model in CFG["models"]["text"]:
        if time.time() - t_start > float(CFG.get("step_budget_s", 420)):
            log("  story step used its time budget")
            break
        try:
            story = clean_story(parse_json(ask(model, prompt, 0.95).text))
        except Exception as e:  # noqa: BLE001
            last = e
            log(f"  story model {model} failed: {str(e)[:150]}")
            continue
        if CFG.get("review_pass"):
            try:
                rp = REVIEW_PROMPT.safe_substitute(lang_name=LANG_NAME[lang], facts=facts, story=json.dumps(story, ensure_ascii=False))
                fixed = clean_story(parse_json(ask(model, rp, 0.2).text))
                if len(fixed["scenes"]) == len(story["scenes"]):
                    for old_s, new_s in zip(story["scenes"], fixed["scenes"]):  # keep the visual plan, take reviewed text
                        for k in ("narration", "caption"):
                            old_s[k] = new_s[k]
                    story["title"], story["description"] = fixed["title"], fixed["description"]
                    log("  fact-check pass done")
            except Exception as e:  # noqa: BLE001
                log(f"  fact-check pass skipped: {str(e)[:120]}")
        story["story_type"] = brief["story_type"]
        story["sources"] = brief["sources"]
        story["topic"] = brief["topic"]
        story["pillar_id"] = brief.get("pillar_id", "personal_finance")
        return story
    log(f"  all text models unavailable; using offline story template: {last}")
    return fallback_story(brief, lang)


# ----------------------------------------------------------------------------
# 2. VOICE (Gemini TTS, one call per episode)
# ----------------------------------------------------------------------------
def write_wav(path: Path, samples: np.ndarray, sr: int):
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def read_wav(path: Path):
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
        ch = w.getnchannels()
    x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(1)
    return x, sr


def _find_audio(obj):
    """Walk an API response and return (bytes, mime) of the first base64 audio blob."""
    import base64
    if isinstance(obj, dict):
        d = obj.get("data")
        if isinstance(d, str) and len(d) > 200:
            mime = str(obj.get("mime_type") or obj.get("mimeType") or "")
            if not mime or "audio" in mime or "wav" in mime or "pcm" in mime or "L16" in mime:
                try:
                    return base64.b64decode(d), mime
                except Exception:  # noqa: BLE001
                    pass
        for v in obj.values():
            r = _find_audio(v)
            if r:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _find_audio(v)
            if r:
                return r
    return None


def _decode_audio(raw: bytes, mime: str):
    import io
    if raw[:4] == b"RIFF":
        with wave.open(io.BytesIO(raw), "rb") as w:
            sr, ch = w.getframerate(), w.getnchannels()
            pcm = w.readframes(w.getnframes())
        x = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768.0
        if ch > 1:
            x = x.reshape(-1, ch).mean(1)
        return x, sr
    m = re.search(r"rate=(\d+)", mime or "")
    sr = int(m.group(1)) if m else 24000
    return np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0, sr


def tts_interactions(model: str, text: str, style: str, voice: str):
    """Gemini 3.8 TTS: Interactions REST API (verbatim text + style annotation + voice)."""
    body = {
        "model": model,
        "input": [{"type": "user_input", "content": [{
            "type": "text", "text": text,
            "annotations": [{"type": "speech_metadata", "style": style}],
        }]}],
        "response_format": {"type": "audio"},
        "generation_config": {"speech_config": [{"voice": voice}]},
    }
    r = requests.post(
        "https://generativelanguage.googleapis.com/v1beta/interactions",
        headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"], "Content-Type": "application/json"},
        json=body, timeout=int(CFG.get("tts_timeout_s", 120)),
    )
    if r.status_code != 200:
        raise RuntimeError(f"{r.status_code} {r.text[:300]}")
    found = _find_audio(r.json())
    if not found:
        raise RuntimeError("no audio in response: " + r.text[:300])
    return _decode_audio(*found)


def make_voice(story: dict, lang: str, out_wav: Path):
    try:
        from google.genai import types
    except Exception as e:  # noqa: BLE001
        types = None
        log(f"  Gemini SDK unavailable; trying TTS REST and local voice fallback: {str(e)[:120]}")

    text = "\n\n".join(s["narration"] for s in story["scenes"])
    prompt = CFG["tts_style"][lang] + "\n\n" + text
    voice = CFG["voices"][lang]
    last = None
    style = CFG["tts_style"][lang].rstrip(": ")
    for model in model_list("tts", "tts"):
        try:
            x, sr = retry(lambda: tts_interactions(model, text, style, voice), tries=3, base=5, deadline=float(CFG.get("tts_call_deadline_s", 100)))
            write_wav(out_wav, x, sr)
            return
        except Exception as e:  # noqa: BLE001
            last = e
            log(f"  tts (interactions) {model} failed: {str(e)[:200]}")
        if types is None:
            last = RuntimeError("Gemini SDK unavailable for the alternate TTS client")
            continue
        try:
            resp = retry(
                lambda: gemini().models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_modalities=["AUDIO"],
                        speech_config=types.SpeechConfig(
                            voice_config=types.VoiceConfig(
                                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
                            )
                        ),
                    ),
                ),
                tries=3,
                base=5,
                deadline=float(CFG.get("tts_call_deadline_s", 100)),
            )
            part = resp.candidates[0].content.parts[0].inline_data
            m = re.search(r"rate=(\d+)", part.mime_type or "")
            sr = int(m.group(1)) if m else 24000
            x = np.frombuffer(part.data, "<i2").astype(np.float32) / 32768.0
            write_wav(out_wav, x, sr)
            return
        except Exception as e:  # noqa: BLE001
            last = e
            log(f"  tts model {model} failed: {str(e)[:150]}")
    if CFG.get("allow_offline_tts_fallback", False):
        exe = shutil.which("espeak-ng") or shutil.which("espeak")
        if exe:
            log("  ! Gemini TTS unavailable; using emergency local eSpeak voice. This is not the usual Haru/Charon voice.")
            clips = []
            sample_rate = 22050
            tmp_dir = OUT_DIR / "_offline_tts"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            for i, scene in enumerate(story["scenes"]):
                wav_part = tmp_dir / f"scene_{i:02d}.wav"
                subprocess.run([
                    exe, "-v", str(CFG.get("offline_tts_voice", "en-us")),
                    "-s", str(CFG.get("offline_tts_rate", 150)), "-a", str(CFG.get("offline_tts_amplitude", 145)),
                    "-w", str(wav_part), scene["narration"],
                ], check=True, timeout=60)
                part, sample_rate = read_wav(wav_part)
                clips.append(part)
                clips.append(np.zeros(int(0.22 * sample_rate), np.float32))
            write_wav(out_wav, np.concatenate(clips), sample_rate)
            return
        log("  ! offline eSpeak fallback requested but espeak-ng/espeak is not installed")
    raise RuntimeError(f"Gemini TTS failed and no usable offline voice fallback is available: {last}")


def fit_audio_length(wav: Path, max_s: float):
    x, sr = read_wav(wav)
    dur = len(x) / sr
    if dur <= max_s:
        return
    ratio = min(dur / max_s, 1.25)
    log(f"  voice is {dur:.1f}s, speeding up x{ratio:.2f} to fit {max_s}s")
    tmp = wav.with_suffix(".fast.wav")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-filter:a", f"atempo={ratio:.4f}", str(tmp)], check=True)
    tmp.replace(wav)


def pad_audio(wav: Path, lead: float, tail: float):
    x, sr = read_wav(wav)
    x = np.concatenate([np.zeros(int(lead * sr), np.float32), x, np.zeros(int(tail * sr), np.float32)])
    write_wav(wav, x, sr)


def scene_bounds(wav: Path, texts: list[str], lead: float, tail: float):
    """Split the audio into scenes. Estimate by text length, then snap each
    boundary to the quietest moment nearby (the natural pause)."""
    x, sr = read_wav(wav)
    total = len(x) / sr
    n = len(texts)
    speech = max(total - lead - tail, 1.0)
    wts = np.array([max(1, len(re.sub(r"\s+", "", t))) for t in texts], float)
    cum = np.cumsum(wts) / wts.sum() * speech + lead
    hop = 0.02
    k = int(sr * hop)
    frames = len(x) // k
    e = np.sqrt((x[: frames * k].reshape(frames, k) ** 2).mean(1))
    e = np.convolve(e, np.ones(5) / 5, mode="same")
    bounds = [0.0]
    min_scene = min(1.5, total / (n + 1))
    for i in range(n - 1):
        est = cum[i]
        span = min(1.2, 0.4 * speech / n)
        lo = max(bounds[-1] + min_scene, est - span)
        hi = min(total - min_scene * (n - 1 - i), est + span)
        if hi <= lo:
            t = min(max(est, bounds[-1] + min_scene), total - min_scene)
        else:
            a, b = int(lo / hop), int(hi / hop) + 1
            seg = e[a:b]
            idx = np.where(seg <= seg.min() + 1e-4)[0]
            t = (a + int(np.median(idx))) * hop
        bounds.append(float(t))
    bounds.append(total)
    return [(bounds[i], bounds[i + 1]) for i in range(n)], total


# ----------------------------------------------------------------------------
# 2b. BACKGROUND MUSIC (made by code: soft Japanese-scale koto-like plucks + pad)
# ----------------------------------------------------------------------------
def make_music(duration: float, seed: int, sr: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(duration * sr)
    out = np.zeros(n + sr * 4, np.float32)
    scale = [0, 2, 3, 7, 8]  # Hirajoshi pentatonic
    root = 146.83 * 2

    def pluck(freq, dur=2.6):
        t = np.arange(int(dur * sr), dtype=np.float32) / sr
        sig = np.zeros_like(t)
        for h, amp in enumerate((1.0, 0.55, 0.32, 0.18, 0.10), start=1):
            sig += amp * np.sin(2 * np.pi * freq * h * t * (1 + 0.0006 * h * h)) * np.exp(-t * (2.2 + 1.6 * h))
        return sig * (1 - np.exp(-t * 600))

    t, idx = 0.3, 2
    while t < duration:
        idx = int(np.clip(idx + rng.choice([-2, -1, -1, 1, 1, 2]), -2, 8))
        f = root * 2 ** ((scale[idx % 5] + 12 * (idx // 5)) / 12)
        i = int(t * sr)
        note = pluck(f) * rng.uniform(0.5, 1.0)
        out[i : i + len(note)] += note
        if rng.random() < 0.18:
            n2 = pluck(f * 2 ** (7 / 12), 2.0) * 0.5
            out[i : i + len(n2)] += n2
        t += float(rng.choice([0.75, 0.75, 1.5, 0.375, 1.125]))
    tt = np.arange(len(out), dtype=np.float32) / sr
    lfo = 0.5 + 0.5 * np.sin(2 * np.pi * 0.08 * tt)
    pad = (np.sin(2 * np.pi * root / 2 * tt) + 0.6 * np.sin(2 * np.pi * root / 2 * 1.4983 * tt) + 0.4 * np.sin(2 * np.pi * root * 1.0015 * tt)) * 0.05 * (0.6 + 0.4 * lfo)
    out += pad.astype(np.float32)
    ir_len = int(1.6 * sr)
    ir = rng.normal(0, 1, ir_len).astype(np.float32) * np.exp(-np.arange(ir_len) / sr * 3.2)
    size = 1 << int(np.ceil(np.log2(len(out) + ir_len)))
    wet = np.fft.irfft(np.fft.rfft(out, size) * np.fft.rfft(ir, size), size)[: len(out)].astype(np.float32)
    wet *= (np.abs(out).max() + 1e-9) / (np.abs(wet).max() + 1e-9)
    out = (out * 0.65 + wet * 0.45)[:n]
    fade = int(min(2.0, duration / 4) * sr)
    out[:fade] *= np.linspace(0, 1, fade)
    out[-fade:] *= np.linspace(1, 0, fade)
    return (out / (np.abs(out).max() + 1e-9) * 0.9).astype(np.float32)


# ----------------------------------------------------------------------------
# 2c. STORY SCORE: mood-driven music + sound effects, all synthesised by code
#     instruments: koto, shamisen, shakuhachi-style flute, taiko, gong, temple bell, pad
# ----------------------------------------------------------------------------
SCALES = {"hirajoshi": [0, 2, 3, 7, 8], "in": [0, 1, 5, 7, 8], "yo": [0, 2, 5, 7, 9]}
MOODS = {  # bpm, root Hz, scale, pad intervals, koto prob, step (beats), octave, shamisen, heartbeat, taiko(bar), taiko on beats, flute, bell, riser
    "tense": dict(bpm=80, root=110.0, scale="in", pad=[0, 1, 7], koto=0.34, step=0.5, oct=1, sham=0.0, heart=True, taiko=0.45, beats=False, flute=0.0, bell=0.0, riser=True, padv=0.11),
    "mystery": dict(bpm=58, root=146.8, scale="in", pad=[0, 7, 10], koto=0.26, step=1.0, oct=1, sham=0.0, heart=False, taiko=0.0, beats=False, flute=0.55, bell=0.3, riser=False, padv=0.09),
    "sad": dict(bpm=54, root=130.8, scale="hirajoshi", pad=[0, 3, 7], koto=0.24, step=1.0, oct=1, sham=0.0, heart=False, taiko=0.0, beats=False, flute=0.75, bell=0.15, riser=False, padv=0.09),
    "hopeful": dict(bpm=84, root=196.0, scale="yo", pad=[0, 7, 12], koto=0.62, step=0.5, oct=1, sham=0.0, heart=False, taiko=0.0, beats=False, flute=0.35, bell=0.2, riser=False, padv=0.08),
    "upbeat": dict(bpm=112, root=220.0, scale="yo", pad=[0, 7], koto=0.7, step=0.5, oct=1, sham=0.55, heart=False, taiko=0.0, beats=True, flute=0.12, bell=0.0, riser=False, padv=0.06),
    "triumphant": dict(bpm=96, root=196.0, scale="yo", pad=[0, 7, 12, 16], koto=0.55, step=0.5, oct=1, sham=0.25, heart=False, taiko=0.85, beats=False, flute=0.4, bell=0.1, riser=False, padv=0.10),
    "calm": dict(bpm=60, root=146.8, scale="hirajoshi", pad=[0, 7], koto=0.3, step=1.0, oct=1, sham=0.0, heart=False, taiko=0.0, beats=False, flute=0.2, bell=0.1, riser=False, padv=0.07),
}


def _tt(dur: float, sr: int) -> np.ndarray:
    return np.arange(int(dur * sr), dtype=np.float32) / sr


def _lowpass(x: np.ndarray, k: int) -> np.ndarray:
    return np.convolve(x, np.ones(k, np.float32) / k, mode="same")


def i_koto(f, sr, dur=2.4, bright=1.0):
    t = _tt(dur, sr)
    sig = np.zeros_like(t)
    for h, amp in enumerate((1.0, 0.55, 0.32, 0.18, 0.10), start=1):
        sig += amp * np.sin(2 * np.pi * f * h * t * (1 + 0.0006 * h * h)) * np.exp(-t * (2.2 + 1.6 * h / bright))
    click = np.random.default_rng(int(f * 10)).normal(0, 1, len(t)).astype(np.float32) * np.exp(-t * 90) * 0.12 * bright
    return (sig + click) * (1 - np.exp(-t * 600))


def i_shamisen(f, sr, dur=1.1):
    t = _tt(dur, sr)
    sig = sum(a * np.sin(2 * np.pi * f * h * t) * np.exp(-t * (4.5 + 0.7 * h)) for h, a in enumerate((1.0, 0.8, 0.6, 0.5, 0.35, 0.25, 0.15), start=1))
    twang = np.random.default_rng(int(f)).normal(0, 1, len(t)).astype(np.float32) * np.exp(-t * 60) * 0.3
    return (sig + twang) * (1 - np.exp(-t * 800))


def i_flute(f, sr, dur=3.0):
    t = _tt(dur, sr)
    vib = 1 + 0.006 * np.sin(2 * np.pi * 5.2 * t) * np.clip(t / 0.8, 0, 1)
    ph = 2 * np.pi * f * np.cumsum(vib) / sr
    tone = np.sin(ph) + 0.25 * np.sin(2 * ph) + 0.08 * np.sin(3 * ph)
    breath = _lowpass(np.random.default_rng(int(f * 3)).normal(0, 1, len(t)).astype(np.float32), 10) * 0.9
    env = np.clip(t / 0.18, 0, 1) * np.clip((dur - t) / 0.45, 0, 1) * (0.85 + 0.15 * np.sin(2 * np.pi * 4.1 * t))
    return (tone * 0.7 + breath * 0.35) * env


def i_taiko(sr, dur=1.5, lo=50.0):
    t = _tt(dur, sr)
    ph = 2 * np.pi * np.cumsum(lo + 75 * np.exp(-t * 13)) / sr
    slap = _lowpass(np.random.default_rng(7).normal(0, 1, len(t)).astype(np.float32), 3) * np.exp(-t * 38) * 0.5
    return np.sin(ph) * np.exp(-t * 4.6) + slap


def i_gong(sr, dur=5.0, f=98.0):
    t = _tt(dur, sr)
    sig = sum(a * np.sin(2 * np.pi * f * r * t + k) * np.exp(-t * d) for k, (r, a, d) in enumerate(((1, 1, 0.9), (1.47, 0.7, 1.1), (2.09, 0.55, 1.4), (2.57, 0.4, 1.8), (3.31, 0.3, 2.2), (4.15, 0.2, 2.8))))
    return sig * (1 - np.exp(-t * 14)) * 0.6


def i_bell(f, sr, dur=3.5):
    t = _tt(dur, sr)
    return sum(a * np.sin(2 * np.pi * f * r * t) * np.exp(-t * d) for r, a, d in ((1, 1, 1.2), (2.76, 0.6, 1.7), (5.4, 0.35, 2.4), (8.93, 0.2, 3.2))) * (1 - np.exp(-t * 900)) * 0.7


def i_heart(sr):
    out = np.zeros(int(0.7 * sr), np.float32)
    for off, amp in ((0.0, 1.0), (0.27, 0.7)):
        t = _tt(0.2, sr)
        th = np.sin(2 * np.pi * (58 - 20 * t) * t) * np.exp(-t * 20) * amp
        a = int(off * sr)
        out[a : a + len(th)] += th
    return out


def i_tick(sr):
    t = _tt(0.06, sr)
    return np.sin(2 * np.pi * 2300 * t) * np.exp(-t * 130) * 0.7 + np.random.default_rng(3).normal(0, 1, len(t)).astype(np.float32) * np.exp(-t * 300) * 0.2


def i_coin(sr):
    out = np.zeros(int(0.9 * sr), np.float32)
    for off, amp in ((0.0, 1.0), (0.13, 0.7)):
        t = _tt(0.55, sr)
        c = sum(a * np.sin(2 * np.pi * f * t) * np.exp(-t * d) for f, a, d in ((2093, 1.0, 6.0), (3136, 0.7, 8.0), (4186, 0.45, 11.0))) * amp * 0.5
        a = int(off * sr)
        out[a : a + len(c)] += c
    return out


def _sweep_noise(sr, dur, rising=True, seed=1):
    n = int(dur * sr)
    x = np.random.default_rng(seed).normal(0, 1, n).astype(np.float32)
    a = np.linspace(0.02, 0.55, n) if rising else np.linspace(0.55, 0.02, n)
    y = np.empty(n, np.float32)
    v = 0.0
    for i in range(n):
        v += a[i] * (x[i] - v)
        y[i] = v
    env = np.sin(np.linspace(0, np.pi, n)) ** 2
    return y * env * 3.0


def render_mood(mood: str, dur: float, sr: int, rng, change: bool, first: bool) -> np.ndarray:
    c = MOODS[mood]
    out = np.zeros(int((dur + 1.0) * sr) + sr * 4, np.float32)
    beat = 60.0 / c["bpm"]
    root, scale = c["root"], SCALES[c["scale"]]

    def deg(i, o=0):
        return root * 2 ** ((scale[i % 5] + 12 * (i // 5) + 12 * o) / 12)

    def put(sig, t, g=1.0):
        a = int(t * sr)
        if 0 <= a < len(out):
            sig = sig[: len(out) - a]
            out[a : a + len(sig)] += sig * g

    tt = _tt(dur + 1.0, sr)  # pad: a slow chord
    lfo = 0.65 + 0.35 * np.sin(2 * np.pi * 0.11 * tt + rng.uniform(0, 6))
    for k, iv in enumerate(c["pad"]):
        f = root / 2 * 2 ** (iv / 12)
        pad = (np.sin(2 * np.pi * f * tt) + 0.5 * np.sin(2 * np.pi * f * 2.004 * tt) + 0.3 * np.sin(2 * np.pi * f * 0.996 * tt)) * lfo
        out[: len(pad)] += pad * c["padv"] / (1 + 0.3 * k)
    idx, t, n_step = int(rng.integers(0, 5)), 0.2, 0
    while t < dur:
        accent = 1.0 if n_step % int(max(1, round(1 / c["step"]))) == 0 else 0.72
        if rng.random() < c["koto"]:
            idx = int(np.clip(idx + rng.choice([-2, -1, -1, 1, 1, 2]), -2, 9))
            put(i_koto(deg(idx, c["oct"]), sr), t, 0.5 * accent * rng.uniform(0.7, 1.0))
        if c["sham"] and rng.random() < c["sham"]:
            put(i_shamisen(deg(idx + int(rng.choice([0, 2])), c["oct"]), sr), t, 0.28 * accent)
        if c["beats"] and n_step % 2 == 0 and rng.random() < 0.7:
            put(i_taiko(sr, 0.7, 62.0), t, 0.45 if n_step % 4 == 0 else 0.25)
        t += beat * c["step"]
        n_step += 1
    if c["heart"]:
        t = 0.0
        while t < dur:
            put(i_heart(sr), t, 0.55)
            t += beat * 1.5
    bar = beat * 4
    t = 0.0
    while t < dur and c["taiko"]:
        if rng.random() < c["taiko"]:
            put(i_taiko(sr), t, 0.6)
            if mood == "triumphant" and rng.random() < 0.5:
                put(i_taiko(sr, 0.9, 58.0), t + beat * 0.5, 0.35)
        t += bar
    t = beat
    while t < dur - 1.0 and c["flute"]:
        if rng.random() < c["flute"] * 0.6:
            put(i_flute(deg(int(rng.integers(0, 6)), 1 if mood in ("sad", "mystery") else 2), sr, float(rng.uniform(2.2, 3.6))), t, 0.34)
            t += beat * 3
        t += beat * 2
    t = beat * 2
    while t < dur - 1.0 and c["bell"]:
        if rng.random() < c["bell"]:
            put(i_bell(deg(int(rng.integers(0, 5)), 2), sr), t, 0.18)
        t += beat * 4
    if mood in ("triumphant", "hopeful") and (change or first):  # guzheng-style rising run
        for k in range(8):
            put(i_koto(deg(k, 1), sr, 1.8, 1.2), 0.05 + 0.07 * k, 0.4)
    if c["riser"] and dur > 2.5:  # tension swell into the next scene
        r = _sweep_noise(sr, 1.4, True, int(rng.integers(1, 99))) * 0.06
        put(r, dur - 1.3)
    return out


def _reverb(x: np.ndarray, sr: int, seed: int) -> np.ndarray:
    ir_len = int(1.6 * sr)
    ir = np.random.default_rng(seed).normal(0, 1, ir_len).astype(np.float32) * np.exp(-np.arange(ir_len) / sr * 3.2)
    size = 1 << int(np.ceil(np.log2(len(x) + ir_len)))
    wet = np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(ir, size), size)[: len(x)].astype(np.float32)
    wet *= (np.abs(x).max() + 1e-9) / (np.abs(wet).max() + 1e-9)
    return x * 0.68 + wet * 0.42


def make_score(story: dict, bounds: list, n_total: int, sr: int, seed: int) -> np.ndarray:
    """One continuous score: each scene gets the mood Gemini chose; moods crossfade at the scene changes."""
    rng = np.random.default_rng(seed)
    out = np.zeros(n_total + sr * 4, np.float32)
    prev = None
    for i, sc in enumerate(story["scenes"]):
        s0, e0 = bounds[i]
        mood = sc.get("music") if sc.get("music") in MOODS else "calm"
        seg = render_mood(mood, e0 - s0, sr, rng, prev is not None and mood != prev, i == 0)
        L = int((e0 - s0) * sr) + sr
        seg = seg[:L].copy()
        fi, fo = (int(0.6 * sr) if i else int(0.05 * sr)), int(0.9 * sr)
        seg[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)
        seg[-fo:] *= np.linspace(1, 0, fo, dtype=np.float32)
        a = int(s0 * sr)
        out[a : a + len(seg)] += seg[: len(out) - a]
        prev = mood
    out = _reverb(out, sr, seed)[:n_total]
    fade = int(min(2.0, len(out) / sr / 4) * sr)
    out[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
    out[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return (out / (np.abs(out).max() + 1e-9) * 0.9).astype(np.float32)


def make_sfx(story: dict, bounds: list, n_total: int, sr: int) -> np.ndarray:
    """Build restrained scene SFX; transition and final-scene effects have separate reductions."""
    out = np.zeros(n_total + sr * 6, np.float32)
    transition_scale = float(CFG.get("music", {}).get("transition_sfx_scale", 0.20))
    ending_scale = float(CFG.get("music", {}).get("ending_sfx_scale", 0.22))

    def put(sig, t, g=1.0):
        a = max(0, int(t * sr))
        if a < len(out):
            sig = sig[: len(out) - a]
            out[a : a + len(sig)] += sig * g

    prev = None
    scenes = story["scenes"]
    for i, sc in enumerate(scenes):
        t0 = bounds[i][0]
        mood = sc.get("music")
        wanted = list(sc.get("sfx") or [])
        scene_scale = ending_scale if i == len(scenes) - 1 else 1.0
        if i == 0 and not wanted:
            wanted = ["gong"] if mood not in ("upbeat", "hopeful") else ["bell"]
        if i > 0 and prev is not None and mood != prev and "whoosh" not in wanted:
            put(_sweep_noise(sr, 0.9, True, 10 + i), t0 - 0.55, 0.35 * transition_scale * scene_scale)
        for kind in wanted:
            if kind == "coin":
                put(i_coin(sr), t0 + 0.3, 0.9 * scene_scale)
            elif kind == "gong":
                put(i_gong(sr), t0 + 0.05, 0.9 * scene_scale)
            elif kind == "taiko":
                put(i_taiko(sr), t0 + 0.05, 1.0 * scene_scale)
            elif kind == "whoosh":
                put(_sweep_noise(sr, 0.9, True, 20 + i), t0 - 0.55, 0.6 * transition_scale * scene_scale)
            elif kind == "heartbeat":
                for k in range(3):
                    put(i_heart(sr), t0 + 0.3 + k * 0.85, 0.9 * scene_scale)
            elif kind == "tick":
                for k in range(5):
                    put(i_tick(sr), t0 + 0.4 + k * 0.5, 0.8 * scene_scale)
            elif kind == "bell":
                put(i_bell(880.0, sr), t0 + 0.15, 0.7 * scene_scale)
        prev = mood
    out = out[:n_total]
    # Do not normalize quiet effects upward; that would undo the requested low volume.
    return np.clip(out, -1.0, 1.0)


def load_music_file(path: str, duration: float, sr: int) -> np.ndarray:
    tmp = OUT_DIR / "_music_tmp.wav"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-stream_loop", "-1", "-i", path, "-t", f"{duration:.2f}", "-ac", "1", "-ar", str(sr), str(tmp)], check=True)
    x, _ = read_wav(tmp)
    tmp.unlink()
    return x


def _voice_loudness_normalize(voice_wav: Path, sr: int) -> np.ndarray:
    """Use FFmpeg loudnorm for consistent, clearly audible narration; fall back to safe peak normalization."""
    audio_cfg = CFG.get("audio", {})
    if audio_cfg.get("voice_loudnorm", True):
        tmp = voice_wav.with_name(voice_wav.stem + "_loudnorm.wav")
        try:
            target = float(audio_cfg.get("voice_lufs", -16))
            true_peak = float(audio_cfg.get("voice_true_peak_db", -2.0))
            subprocess.run([
                "ffmpeg", "-y", "-loglevel", "error", "-i", str(voice_wav),
                "-af", f"loudnorm=I={target}:TP={true_peak}:LRA=7",
                "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", str(tmp),
            ], check=True, timeout=90)
            x, _ = read_wav(tmp)
            tmp.unlink(missing_ok=True)
            return x
        except Exception as e:  # noqa: BLE001
            tmp.unlink(missing_ok=True)
            log(f"  voice loudness normalization unavailable; using peak fallback: {str(e)[:120]}")
    x, _ = read_wav(voice_wav)
    peak = float(np.abs(x).max())
    if peak > 1e-5:
        x = x / peak * float(audio_cfg.get("fallback_voice_peak", 0.86))
    return x.astype(np.float32)


def make_mix(voice_wav: Path, out_wav: Path, seed: int, story: dict | None = None, bounds: list | None = None):
    """Narration-first mix: loudness-normalized voice, very quiet music, and ducked sound effects."""
    _, sr = read_wav(voice_wav)
    x = _voice_loudness_normalize(voice_wav, sr).astype(np.float32)
    mc = CFG["music"]
    if not mc.get("enabled"):
        write_wav(out_wav, x, sr)
        return

    dur = len(x) / sr
    files = [p for ext in ("mp3", "wav", "m4a", "ogg") for p in glob.glob(str(ROOT / "assets" / "music" / f"*.{ext}"))]
    if files:
        m = load_music_file(random.Random(seed).choice(files), dur, sr)
    elif story is not None and bounds is not None:
        m = make_score(story, bounds, len(x), sr, seed)
    else:
        m = make_music(dur, seed, sr)
    m = np.pad(m, (0, max(0, len(x) - len(m))))[: len(x)].astype(np.float32)
    mp = float(np.abs(m).max())
    if mp > 1e-6:
        m = m / mp * 0.9

    win = max(1, int(sr * 0.05))
    k = len(x) // win
    if k:
        env = np.sqrt((x[: k * win].reshape(k, win) ** 2).mean(1))
        env = np.clip(env / (np.percentile(env, 95) + 1e-9), 0, 1)
        env = np.convolve(env, np.ones(8, np.float32) / 8, mode="same")
        env_full = np.interp(np.arange(len(x)) / sr, (np.arange(k) + 0.5) * 0.05, env)
    else:
        env_full = np.zeros(len(x), np.float32)
    voice_presence = np.clip(env_full * 1.5, 0, 1).astype(np.float32)

    music_gain = float(mc.get("volume", 0.06)) * (1.0 - float(mc.get("duck", 0.92)) * voice_presence)
    background = m * music_gain
    if story is not None and bounds is not None and mc.get("sfx", True):
        sfx = make_sfx(story, bounds, len(x), sr)
        sfx_gain = float(mc.get("sfx_volume", 0.02)) * (1.0 - float(mc.get("sfx_duck", 0.92)) * voice_presence)
        background = background + sfx * sfx_gain

    # Keep Haru's normalized narration intact. Attenuate only background audio if it would clip.
    voice_peak = float(np.abs(x).max())
    background_peak = float(np.abs(background).max())
    headroom = max(0.0, float(mc.get("mix_headroom", 0.96)) - voice_peak)
    if background_peak > headroom and background_peak > 1e-8:
        background *= headroom / background_peak
        log("  background automatically reduced to preserve narration headroom")
    mix = np.clip(x + background, -0.999, 0.999)
    write_wav(out_wav, mix.astype(np.float32), sr)


# ----------------------------------------------------------------------------
# 3. PICTURES  (asset > AI > stock > classic art > procedural)
# ----------------------------------------------------------------------------
def decode(data: bytes):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def cache_path(kind: str, key: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{kind}_{hashlib.sha1(key.encode()).hexdigest()[:16]}.jpg"


_DISCOVERED: dict = {}
AI_QUOTA_DEAD = False


def discover_models(word: str) -> list[str]:
    """Ask the Gemini API which models this key can really use (names change often)."""
    if word not in _DISCOVERED:
        found = []
        try:
            for m in gemini().models.list():
                name = (getattr(m, "name", "") or "").replace("models/", "")
                acts = getattr(m, "supported_actions", None) or []
                if word in name and "imagen" not in name and (not acts or "generateContent" in acts):
                    found.append(name)
        except Exception as e:  # noqa: BLE001
            log(f"  could not list models: {str(e)[:100]}")
        _DISCOVERED[word] = sorted(found, reverse=True)
        log(f"  available '{word}' models: {', '.join(_DISCOVERED[word][:8]) or 'none found'}")
    return _DISCOVERED[word]


def model_list(kind: str, word: str) -> list[str]:
    # Use the operator's tested fallback order by default; model discovery itself
    # costs an extra API request and is unnecessary when models are configured.
    base = list(CFG["models"][kind])
    if CFG.get("discover_additional_models", False):
        return base + [m for m in discover_models(word) if m not in base]
    return base


def fetch_ai(prompt: str):
    global AI_QUOTA_DEAD
    from google.genai import types

    if AI_QUOTA_DEAD:
        return None

    full = f"{CFG['style_prompt']} {prompt}. Vertical 9:16 composition, no text, no letters, no watermark."
    for model in model_list("image", "image"):
        for mods in (["IMAGE"], ["TEXT", "IMAGE"]):
            try:
                try:
                    conf = types.GenerateContentConfig(response_modalities=mods, image_config=types.ImageConfig(aspect_ratio="9:16"))
                except Exception:  # noqa: BLE001
                    conf = types.GenerateContentConfig(response_modalities=mods)
                resp = gemini().models.generate_content(model=model, contents=full, config=conf)
                for part in resp.candidates[0].content.parts:
                    inl = getattr(part, "inline_data", None)
                    if inl and inl.data:
                        return inl.data
            except Exception as e:  # noqa: BLE001
                log(f"  image model {model} ({'+'.join(mods)}) failed: {str(e)[:120]}")
                if "429" in str(e)[:12] or "RESOURCE_EXHAUSTED" in str(e)[:40]:
                    AI_QUOTA_DEAD = True  # free tier has no image quota: stop asking, use photos and paintings instead
                    log("  Gemini image quota is exhausted for this key: using free photo and museum sources for all scenes")
                    return None
    return None


def fetch_pexels(query: str, seed: int):
    key = os.environ.get("PEXELS_API_KEY")
    if not key:
        return None
    r = requests.get(
        "https://api.pexels.com/v1/search",
        headers={"Authorization": key},
        params={"query": query, "orientation": "portrait", "per_page": 8},
        timeout=30,
    )
    r.raise_for_status()
    photos = r.json().get("photos", [])
    if not photos:
        return None
    p = photos[seed % len(photos)]
    img = requests.get(p["src"].get("large2x") or p["src"]["large"], timeout=60)
    img.raise_for_status()
    return img.content, f"Photo by {p.get('photographer', 'Pexels')} on Pexels ({p.get('url', '')})"


MET_SEARCH = "https://collectionapi.metmuseum.org/public/collection/v1.1/search"  # v1/search was retired on 2026-10-01 (HTTP 410)
MET_OBJECT = ["https://collectionapi.metmuseum.org/public/collection/v1/objects", "https://collectionapi.metmuseum.org/public/collection/v1.1/objects"]
MET_GENERIC = ["landscape mountains", "river landscape", "bamboo", "pine trees", "village landscape", "waterfall"]


def _met_ids(query: str) -> list:
    r = requests.get(MET_SEARCH, params={"q": query, "hasImages": "true", "isPublicDomain": "true", "departmentId": 6, "limit": 20, "offset": 0}, timeout=30)
    r.raise_for_status()
    j = r.json()
    ids = j.get("objectIDs") or []
    if not ids:  # tolerate a paged response shape
        for key in ("results", "items", "objects"):
            if j.get(key):
                ids = [x if isinstance(x, int) else (x or {}).get("objectID") for x in j[key]]
                break
    return [i for i in ids if i][:12]


def _met_object(oid) -> dict:
    last = None
    for base in MET_OBJECT:
        try:
            r = requests.get(f"{base}/{oid}", timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # noqa: BLE001
            last = e
    raise last


def fetch_met(query: str, seed: int):
    """Public-domain ink / landscape art from the Met (an art museum: only suits nature scenes)."""
    ids = _met_ids(query)
    if not ids:
        ids = _met_ids(MET_GENERIC[seed % len(MET_GENERIC)])
    if not ids:
        return None
    order = ids[seed % len(ids):] + ids[: seed % len(ids)]
    for oid in order[:6]:
        o = _met_object(oid)
        url = o.get("primaryImage")
        if not url or not o.get("isPublicDomain"):
            continue
        head = requests.head(url, timeout=30, allow_redirects=True)
        if int(head.headers.get("content-length", 0) or 0) > 15_000_000:
            url = o.get("primaryImageSmall") or url
        img = requests.get(url, timeout=90)
        img.raise_for_status()
        return img.content, f"{o.get('title', 'Artwork')} - {o.get('artistDisplayName') or 'Unknown artist'}, The Metropolitan Museum of Art (public domain)"
    return None


UA = {"User-Agent": "MoneyShortsBot/1.0 (educational video project; contact via GitHub)"}


def fetch_aic(query: str, seed: int):
    """Art Institute of Chicago: public-domain (CC0) paintings, no key needed."""
    j = None
    for q in (query, MET_GENERIC[seed % len(MET_GENERIC)]):
        r = requests.get("https://api.artic.edu/api/v1/artworks/search", headers=UA, timeout=30,
                         params={"q": q, "query[term][is_public_domain]": "true", "fields": "id,title,image_id,artist_display", "limit": 20})
        r.raise_for_status()
        data = [d for d in r.json().get("data", []) if d.get("image_id")]
        if data:
            j = data
            break
    if not j:
        return None
    d = j[seed % len(j)]
    img = requests.get(f"https://www.artic.edu/iiif/2/{d['image_id']}/full/843,/0/default.jpg", headers=UA, timeout=60)
    img.raise_for_status()
    who = (d.get("artist_display") or "Unknown artist").split("\n")[0]
    return img.content, f"{d.get('title', 'Artwork')} - {who}, Art Institute of Chicago (public domain)"


def fetch_cleveland(query: str, seed: int):
    """Cleveland Museum of Art open access: CC0 images, no key needed."""
    data = []
    for q in (query, MET_GENERIC[seed % len(MET_GENERIC)]):
        r = requests.get("https://openaccess-api.clevelandart.org/api/artworks/", headers=UA, timeout=30,
                         params={"q": q, "has_image": 1, "cc0": 1, "limit": 20})
        r.raise_for_status()
        data = [d for d in r.json().get("data", []) if ((d.get("images") or {}).get("web") or {}).get("url")]
        if data:
            break
    if not data:
        return None
    d = data[seed % len(data)]
    img = requests.get(d["images"]["web"]["url"], headers=UA, timeout=60)
    img.raise_for_status()
    who = ((d.get("creators") or [{}])[0].get("description") or "Unknown artist").split("(")[0].strip()
    return img.content, f"{d.get('title', 'Artwork')} - {who}, Cleveland Museum of Art (CC0)"


def fetch_commons(query: str, seed: int):
    """Wikimedia Commons photos with a free licence (public domain, CC0 or CC BY). Share-alike licences are skipped."""
    r = requests.get("https://commons.wikimedia.org/w/api.php", headers=UA, timeout=30, params={
        "action": "query", "format": "json", "generator": "search", "gsrnamespace": 6, "gsrlimit": 30,
        "gsrsearch": f"{query} filetype:bitmap", "prop": "imageinfo", "iiprop": "url|extmetadata|size|mime", "iiurlwidth": 1400})
    r.raise_for_status()
    pages = sorted((r.json().get("query") or {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
    good = []
    tokens = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 3]
    for pg in pages:
        ii = (pg.get("imageinfo") or [{}])[0]
        md = ii.get("extmetadata") or {}
        lic = ((md.get("LicenseShortName") or {}).get("value") or "").lower()
        free = ("public domain" in lic or "cc0" in lic or lic.startswith("pd") or (lic.startswith("cc by") and "sa" not in lic and "nc" not in lic and "nd" not in lic))
        if ii.get("mime") == "image/jpeg" and (ii.get("width") or 0) >= 900 and ii.get("thumburl") and free:
            desc = (pg.get("title", "") + " " + ((md.get("ImageDescription") or {}).get("value") or "")).lower()
            score = sum(1 for token in tokens if token in desc)
            good.append((score, pg, ii, md, lic))
    if not good:
        return None
    good.sort(key=lambda row: row[0], reverse=True)
    best_score = good[0][0]
    # Finance scenes must not silently receive an unrelated stock photo.
    # If metadata cannot confirm a query match, let the local finance illustration render.
    if tokens and best_score == 0:
        return None
    shortlist = [row for row in good if row[0] == best_score] if best_score else good
    _, pg, ii, md, lic = shortlist[seed % min(len(shortlist), 6)]
    img = requests.get(ii["thumburl"], headers=UA, timeout=60)
    img.raise_for_status()
    who = re.sub(r"<[^>]+>", "", (md.get("Artist") or {}).get("value", "") or "Unknown author").strip()[:60]
    title = re.sub(r"^File:|\.\w+$", "", pg.get("title", "photo"))[:70]
    return img.content, f"{title} - {who}, Wikimedia Commons ({lic.upper() if lic else 'free licence'}) {ii.get('descriptionurl', '')}"


PROVIDERS = {"pexels": fetch_pexels, "commons": fetch_commons, "met": fetch_met, "aic": fetch_aic, "cleveland": fetch_cleveland}
ART_PROVIDERS = ("met", "aic", "cleveland")  # museums: paintings only suit nature scenes


# ---- ART DIRECTION: Gemini names classical motifs, we find matching museum paintings (no repeats) ----
ART_SOURCES = ["aic", "cleveland", "met", "commons"]
STYLE_WORD = {"japanese": "Japan", "chinese": "China", "any": ""}
MOOD_MOTIFS = {
    "tense": ["storm", "night bridge", "fox"], "mystery": ["moon night", "mist mountain", "lantern"], "sad": ["winter snow", "autumn river", "rain"],
    "hopeful": ["sunrise", "cherry blossom", "spring river"], "upbeat": ["festival", "market street", "harbor boats"],
    "triumphant": ["sunrise mountain", "crane", "waves"], "calm": ["pine river", "bamboo", "village"],
}
SRC_FAILS: dict = {}
ART_DEADLINE = 0.0


def _dl(url: str) -> bytes:
    for i in range(4):
        r = requests.get(url, headers=UA, timeout=40)
        if r.status_code == 429:  # rate limited: wait politely and try again
            try:
                wait = min(20.0, float(r.headers.get("Retry-After", 4 * (i + 1))))
            except ValueError:
                wait = 4.0 * (i + 1)
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.content
    raise RuntimeError("429 Too Many Requests (rate limited)")


def _cands_aic(q: str, style: str) -> list[dict]:
    r = requests.get("https://api.artic.edu/api/v1/artworks/search", headers=UA, timeout=15,
                     params={"q": f"{STYLE_WORD[style]} {q}".strip(), "query[term][is_public_domain]": "true", "fields": "id,title,image_id,artist_display,thumbnail", "limit": 20})
    r.raise_for_status()
    out = []
    for d in r.json().get("data", []):
        if d.get("image_id"):
            th = d.get("thumbnail") or {}
            who = (d.get("artist_display") or "Unknown artist").split("\n")[0]
            out.append({"uid": f"aic:{d['id']}", "url": f"https://www.artic.edu/iiif/2/{d['image_id']}/full/843,/0/default.jpg", "w": th.get("width") or 0, "h": th.get("height") or 0,
                        "credit": f"{d.get('title', 'Artwork')} - {who}, Art Institute of Chicago (public domain)"})
    return out


def _cands_cleveland(q: str, style: str) -> list[dict]:
    r = requests.get("https://openaccess-api.clevelandart.org/api/artworks/", headers=UA, timeout=15,
                     params={"q": f"{q} {STYLE_WORD[style]}".strip(), "has_image": 1, "cc0": 1, "limit": 20})
    r.raise_for_status()
    out = []
    for d in r.json().get("data", []):
        web = (d.get("images") or {}).get("web") or {}
        if web.get("url"):
            who = ((d.get("creators") or [{}])[0].get("description") or "Unknown artist").split("(")[0].strip()
            to_i = lambda v: int(float(v)) if str(v).replace(".", "", 1).isdigit() else 0  # noqa: E731
            out.append({"uid": f"cma:{d.get('id')}", "url": web["url"], "w": to_i(web.get("width")), "h": to_i(web.get("height")),
                        "credit": f"{d.get('title', 'Artwork')} - {who}, Cleveland Museum of Art (CC0)"})
    return out


def _cands_met(q: str, style: str) -> list[dict]:
    return [{"uid": f"met:{i}", "oid": i, "url": None, "w": 0, "h": 0, "credit": None} for i in _met_ids(q)]


def _cands_commons(q: str, style: str) -> list[dict]:
    kw = {"japanese": "ukiyo-e", "chinese": "Chinese ink painting", "any": "painting"}[style]
    r = requests.get("https://commons.wikimedia.org/w/api.php", headers=UA, timeout=15, params={
        "action": "query", "format": "json", "generator": "search", "gsrnamespace": 6, "gsrlimit": 30, "gsrsearch": f"{kw} {q} filetype:bitmap",
        "prop": "imageinfo", "iiprop": "url|extmetadata|size|mime", "iiurlwidth": 1200})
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


CAND_FUNCS = {"aic": _cands_aic, "cleveland": _cands_cleveland, "met": _cands_met, "commons": _cands_commons}


def _art_download(c: dict):
    if c.get("oid"):  # Met: look up the object to get its image
        o = _met_object(c["oid"])
        url = o.get("primaryImage")
        if not url or not o.get("isPublicDomain"):
            raise RuntimeError("no public-domain image")
        try:
            if int(requests.head(url, headers=UA, timeout=15, allow_redirects=True).headers.get("content-length", 0) or 0) > 8_000_000:
                url = o.get("primaryImageSmall") or url
        except Exception:  # noqa: BLE001
            url = o.get("primaryImageSmall") or url
        c["credit"] = f"{o.get('title', 'Artwork')} - {o.get('artistDisplayName') or 'Unknown artist'}, The Metropolitan Museum of Art (public domain)"
    else:
        url = c["url"]
    data = _dl(url)
    time.sleep(0.4)
    return data, c["credit"]


def pick_art(si: int, sc: dict, used: set, seed: int):
    """Find a painting for this scene: Gemini's motifs first, then mood motifs; rotate museums; never reuse a picture."""
    style = sc.get("art_style") if sc.get("art_style") in STYLE_WORD else "any"
    queries = list(sc.get("art_queries") or []) + MOOD_MOTIFS.get(sc.get("music", "calm"), []) + [MET_GENERIC[(seed + si) % len(MET_GENERIC)]]
    queries = list(dict.fromkeys(q for q in queries if q))
    for qi, q in enumerate(queries[:6]):
        if time.time() > ART_DEADLINE:
            log("  museum search time budget used up: drawn background for this scene")
            return None
        k = (seed + si + qi) % len(ART_SOURCES)
        for src in ART_SOURCES[k:] + ART_SOURCES[:k]:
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
            cands.sort(key=lambda c: 0 if (c["h"] and c["w"] and c["h"] >= c["w"] * 0.95) else 1)  # tall pictures fit a phone screen best
            top = cands[:5]
            c = top[(seed + si) % len(top)]
            try:
                data, credit = _art_download(c)
            except Exception as e:  # noqa: BLE001
                log(f"  {src} download failed: {str(e)[:90]}")
                continue
            return data, credit, c["uid"], src, q
    return None


def art_grade(img: np.ndarray, seed: int) -> np.ndarray:
    """Make museum art feel like one series: soft rice-paper tint and grain, no heavy filtering of the painting itself."""
    h, w = img.shape[:2]
    if max(h, w) > 2600:
        k = 2600 / max(h, w)
        img = cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
    f = img.astype(np.float32)
    f = f * 0.90 + (PAPER * 255) * 0.10
    return np.clip(f * paper_texture(w, h, seed) * 1.02, 0, 255).astype(np.uint8)


def _best_window(energy: np.ndarray, win: int) -> int:
    """Start index of the window with the most detail, gently biased toward the centre."""
    n = len(energy)
    if win >= n:
        return 0
    cs = np.concatenate([[0.0], np.cumsum(energy)])
    sums = cs[win:] - cs[:-win]
    centre = np.exp(-(((np.arange(len(sums)) - (n - win) / 2) / (0.45 * n)) ** 2))
    return int(np.argmax(sums * (0.6 + 0.4 * centre)))


def smart_cover(img: np.ndarray, min_w: int, min_h: int) -> np.ndarray:
    """Fill the frame (cover) and crop to the most interesting part of the painting instead of always the middle."""
    h, w = img.shape[:2]
    s = max(min_w / w, min_h / h)
    nw, nh = round(w * s), round(h * s)
    big = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    if nw == min_w and nh == min_h:
        return big
    small = cv2.cvtColor(cv2.resize(big, (max(8, nw // 6), max(8, nh // 6)), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx, gy = cv2.Sobel(small, cv2.CV_32F, 1, 0), cv2.Sobel(small, cv2.CV_32F, 0, 1)
    mag = np.sqrt(gx * gx + gy * gy)
    x0 = _best_window(mag.sum(0), max(1, round(min_w / 6))) * 6 if nw > min_w else 0
    y0 = _best_window(mag.sum(1), max(1, round(min_h / 6))) * 6 if nh > min_h else 0
    x0, y0 = min(x0, nw - min_w), min(y0, nh - min_h)
    return big[y0 : y0 + min_h, x0 : x0 + min_w]


def find_asset(keywords: list[str]):
    files = [p for ext in ("jpg", "jpeg", "png", "webp") for p in glob.glob(str(ROOT / "assets" / "backgrounds" / f"*.{ext}"))]
    for f in files:
        name = Path(f).stem.lower()
        if any(k and k in name for k in keywords):
            return Path(f)
    return None


def any_asset(rng: random.Random):
    files = [p for ext in ("jpg", "jpeg", "png", "webp") for p in glob.glob(str(ROOT / "assets" / "backgrounds" / f"*.{ext}"))]
    return Path(rng.choice(files)) if files else None


def paper_texture(w: int, h: int, seed=7) -> np.ndarray:
    r = np.random.default_rng(seed)
    t = np.zeros((h, w), np.float32)
    for scale, amp in ((4, 0.5), (16, 0.3), (64, 0.2)):
        lr = r.random((h // scale + 2, w // scale + 2)).astype(np.float32)
        t += amp * cv2.resize(lr, (w, h), interpolation=cv2.INTER_CUBIC)
    t = (t - t.min()) / (t.max() - t.min() + 1e-6)
    return (0.93 + 0.07 * t)[..., None]


def ink_paint(img: np.ndarray) -> np.ndarray:
    """Turn a photograph into an ink-and-wash looking painting."""
    h, w = img.shape[:2]
    s = 1100 / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
    img = cv2.stylization(img, sigma_s=45, sigma_r=0.35)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dog = cv2.GaussianBlur(g, (0, 0), 1.0) - cv2.GaussianBlur(g, (0, 0), 2.4)
    lines = np.clip(np.abs(dog) * 7.0 / 255.0 * 10.0, 0, 1)[..., None]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= 0.45
    soft = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32) / 255.0
    gray3 = (g / 255.0)[..., None] * np.array([0.95, 0.97, 1.0], np.float32)
    out = 0.65 * soft + 0.35 * gray3
    out = out * (1 - 0.45 * lines)
    out = 0.12 + 0.88 * out  # lift blacks like diluted ink
    out *= PAPER
    out *= paper_texture(w, h, 11)
    return np.clip(out * 255, 0, 255).astype(np.uint8)


def procedural_landscape(seed: int, w: int, h: int) -> np.ndarray:
    """Always-available fallback: layered ink mountains, mist, red sun, birds."""
    r = np.random.default_rng(seed)
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    top = np.array([0.78, 0.87, 0.92], np.float32)
    bot = np.array([0.89, 0.95, 0.98], np.float32)
    img = (top * (1 - yy) + bot * yy)[:, None, :] * np.ones((1, w, 1), np.float32)
    img = img.reshape(h, w, 3)
    # red sun / moon
    sx, sy, sr = r.uniform(0.25, 0.75) * w, r.uniform(0.18, 0.34) * h, 0.085 * w
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt((X - sx) ** 2 + (Y - sy) ** 2)
    a = np.clip((sr - d) / 3.0 + 0.5, 0, 1)[..., None]
    img = img * (1 - 0.9 * a) + np.array([0.28, 0.30, 0.80], np.float32) * 0.9 * a
    xs = np.arange(w, dtype=np.float32)
    layers = 5
    for k in range(layers):
        base = h * (0.42 + 0.115 * k)
        ridge = np.zeros(w, np.float32)
        for octave in range(5):
            f = 2 ** octave
            pts = r.normal(0, 1, 6 * f + 2).astype(np.float32)
            ridge += np.interp(xs, np.linspace(0, w, len(pts)), pts) * (h * 0.075) / (1.9 ** octave)
        ridge = base - np.abs(ridge) - h * 0.03 * (layers - k) * 0.4
        shade = 0.72 - 0.12 * k
        col = np.array([shade * 0.98, shade, shade * 0.97], np.float32)
        alpha = np.clip((np.arange(h, dtype=np.float32)[:, None] - ridge[None, :]) / 2.5 + 0.5, 0, 1)[..., None]
        img = img * (1 - alpha) + col * alpha
        mist_y = base + h * 0.07
        mist = np.exp(-(((np.arange(h, dtype=np.float32) - mist_y) / (h * 0.055)) ** 2))[:, None, None] * 0.75
        img = img * (1 - mist) + bot * mist
    out = np.clip(img * 255, 0, 255).astype(np.uint8)
    for _ in range(int(r.integers(3, 7))):  # birds
        bx, by, bs = int(r.uniform(0.1, 0.9) * w), int(r.uniform(0.1, 0.3) * h), int(r.uniform(8, 18))
        cv2.polylines(out, [np.array([[bx - bs, by + bs // 3], [bx, by], [bx + bs, by + bs // 3]], np.int32)], False, (40, 40, 40), 2, cv2.LINE_AA)
    out = cv2.GaussianBlur(out, (0, 0), 1.1)
    return (out.astype(np.float32) * paper_texture(w, h, seed) * PAPER * 1.04).clip(0, 255).astype(np.uint8)


URBAN_WORDS = ("city", "street", "bank", "office", "plaza", "mall", "subway", "rooftop", "pharmacy", "downtown", "station", "gas", "highway", "store", "shop", "market", "lobby", "cubicle", "diner", "bus", "airport", "parking")
HOME_WORDS = ("suburb", "house", "porch", "driveway", "home", "living", "apartment", "kitchen", "room", "neighborhood", "neighbourhood", "yard", "garage", "bedroom")


def scene_kind(sc: dict) -> str:
    txt = (sc.get("stock_query", "") + " " + " ".join(sc.get("keywords", [])) + " " + sc.get("caption", "") + " " + sc.get("narration", "")).lower()
    finance_words = (
        "finance", "money", "bank", "credit", "card", "loan", "debt", "paycheck", "budget", "bill", "tax", "retire",
        "401k", "invest", "stock", "market", "ipo", "share", "trading", "exchange", "earnings", "saving", "savings",
        "scam", "fraud", "identity", "security", "phone", "financial", "wallet", "mortgage", "subscription", "interest", "inflation", "crypto", "prospectus",
    )
    if any(w in txt for w in finance_words):
        return "finance"
    if any(w in txt for w in HOME_WORDS):
        return "suburb"
    if any(w in txt for w in URBAN_WORDS):
        return "city"
    return "nature"



def procedural_finance_scene(sc: dict, seed: int, w: int, h: int) -> np.ndarray:
    """Create topic-relevant finance imagery locally when no suitable stock photo is available."""
    rng = np.random.default_rng(seed)
    text_blob = (sc.get("stock_query", "") + " " + " ".join(sc.get("keywords", [])) + " " + sc.get("caption", "") + " " + sc.get("narration", "")).lower()
    if any(k in text_blob for k in ("ipo", "prospectus", "listing", "exchange")):
        theme = "ipo"
    elif any(k in text_blob for k in ("stock", "market", "trading", "share", "earnings", "index")):
        theme = "market"
    elif any(k in text_blob for k in ("scam", "fraud", "identity", "phishing", "security", "account")):
        theme = "security"
    else:
        theme = "personal"

    top = np.array([224, 232, 239], np.float32)
    bottom = np.array([241, 240, 230], np.float32)
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    img = ((top * (1 - yy) + bottom * yy)[:, None, :] * np.ones((1, w, 1), np.float32)).reshape(h, w, 3).astype(np.uint8)

    # Soft city / financial-district silhouettes in the distance.
    horizon = int(h * 0.72)
    x = -int(w * 0.02)
    while x < w:
        bw = int(rng.uniform(0.07, 0.15) * w)
        bh = int(rng.uniform(0.16, 0.34) * h)
        y0 = horizon - bh
        col = (int(rng.integers(145, 185)), int(rng.integers(155, 195)), int(rng.integers(165, 205)))
        cv2.rectangle(img, (x, y0), (x + bw, horizon), col, -1, cv2.LINE_AA)
        for wy in range(y0 + 18, horizon - 10, max(22, int(h * 0.025))):
            for wx in range(x + 12, x + bw - 8, max(18, int(w * 0.025))):
                cv2.rectangle(img, (wx, wy), (wx + 8, wy + 10), (204, 211, 213), -1, cv2.LINE_AA)
        x += bw + int(rng.integers(4, 20))

    panel = (int(w * 0.10), int(h * 0.16), int(w * 0.90), int(h * 0.62))
    cv2.rectangle(img, (panel[0], panel[1]), (panel[2], panel[3]), (216, 224, 224), -1, cv2.LINE_AA)
    cv2.rectangle(img, (panel[0], panel[1]), (panel[2], panel[3]), (86, 101, 111), max(2, int(w * 0.004)), cv2.LINE_AA)

    if theme == "market":
        # Large monitor with a chart and candlesticks.
        for gx in np.linspace(panel[0] + 25, panel[2] - 25, 6).astype(int):
            cv2.line(img, (gx, panel[1] + 24), (gx, panel[3] - 24), (188, 198, 199), 1, cv2.LINE_AA)
        for gy in np.linspace(panel[1] + 24, panel[3] - 24, 5).astype(int):
            cv2.line(img, (panel[0] + 24, gy), (panel[2] - 24, gy), (188, 198, 199), 1, cv2.LINE_AA)
        pts = []
        for j in range(30):
            xx = int(panel[0] + 35 + j * (panel[2] - panel[0] - 70) / 29)
            yy2 = int(panel[1] + (0.56 + 0.20 * np.sin(j * 0.48) + 0.08 * np.sin(j * 1.4)) * (panel[3] - panel[1]))
            pts.append((xx, yy2))
        cv2.polylines(img, [np.array(pts, np.int32)], False, (82, 94, 178), max(3, int(w * 0.006)), cv2.LINE_AA)
        for j in range(8):
            xx = int(panel[0] + 65 + j * (panel[2] - panel[0] - 130) / 8)
            cy = int(panel[1] + rng.uniform(0.35, 0.68) * (panel[3] - panel[1]))
            hh = int(h * rng.uniform(0.05, 0.11))
            cv2.line(img, (xx, cy - hh), (xx, cy + hh), (78, 134, 110), max(3, int(w * 0.006)), cv2.LINE_AA)
            cv2.rectangle(img, (xx - 7, cy - hh // 2), (xx + 7, cy + hh // 2), (88, 158, 126), -1, cv2.LINE_AA)
    elif theme == "ipo":
        # Document / prospectus silhouette plus a listing bell shape.
        page = (int(w * 0.22), int(h * 0.23), int(w * 0.62), int(h * 0.56))
        cv2.rectangle(img, (page[0], page[1]), (page[2], page[3]), (238, 238, 224), -1, cv2.LINE_AA)
        cv2.rectangle(img, (page[0], page[1]), (page[2], page[3]), (80, 95, 108), 3, cv2.LINE_AA)
        for j in range(6):
            yline = page[1] + 28 + j * int(h * 0.035)
            cv2.line(img, (page[0] + 22, yline), (page[2] - 20 - (j % 3) * 25, yline), (148, 158, 160), 3, cv2.LINE_AA)
        bx, by = int(w * 0.75), int(h * 0.36)
        cv2.ellipse(img, (bx, by), (int(w * 0.08), int(h * 0.07)), 0, 180, 360, (72, 92, 120), -1, cv2.LINE_AA)
        cv2.rectangle(img, (bx - int(w * 0.08), by), (bx + int(w * 0.08), by + int(h * 0.09)), (72, 92, 120), -1, cv2.LINE_AA)
        cv2.line(img, (bx, by - int(h * 0.13)), (bx, by - int(h * 0.07)), (72, 92, 120), 5, cv2.LINE_AA)
        cv2.circle(img, (bx, by - int(h * 0.15)), max(7, int(w * 0.012)), (68, 150, 174), -1, cv2.LINE_AA)
    elif theme == "security":
        # Phone, card, and protective shield shapes without logos or readable text.
        px, py = int(w * 0.31), int(h * 0.20)
        pw, ph = int(w * 0.24), int(h * 0.40)
        cv2.rectangle(img, (px, py), (px + pw, py + ph), (59, 64, 72), -1, cv2.LINE_AA)
        cv2.rectangle(img, (px + 9, py + 12), (px + pw - 9, py + ph - 16), (224, 232, 224), -1, cv2.LINE_AA)
        cv2.circle(img, (px + pw // 2, py + ph - 7), 4, (60, 60, 60), -1, cv2.LINE_AA)
        # Alert triangle
        tri = np.array([[px + pw // 2, py + 45], [px + 38, py + 120], [px + pw - 38, py + 120]], np.int32)
        cv2.fillPoly(img, [tri], (78, 94, 190), cv2.LINE_AA)
        cv2.line(img, (px + pw // 2, py + 68), (px + pw // 2, py + 98), (245, 240, 226), 5, cv2.LINE_AA)
        cv2.circle(img, (px + pw // 2, py + 109), 3, (245, 240, 226), -1, cv2.LINE_AA)
        # Credit card
        cx, cy = int(w * 0.64), int(h * 0.35)
        cv2.rectangle(img, (cx, cy), (cx + int(w * 0.22), cy + int(h * 0.14)), (90, 113, 144), -1, cv2.LINE_AA)
        cv2.line(img, (cx, cy + int(h * 0.045)), (cx + int(w * 0.22), cy + int(h * 0.045)), (192, 196, 185), max(4, int(h * 0.006)), cv2.LINE_AA)
        cv2.rectangle(img, (cx + 18, cy + int(h * 0.085)), (cx + int(w * 0.07), cy + int(h * 0.11)), (208, 190, 124), -1, cv2.LINE_AA)
    else:
        # Personal-finance desk: ledger, calculator and coin-like shapes.
        bx, by = int(w * 0.20), int(h * 0.24)
        bw, bh = int(w * 0.43), int(h * 0.29)
        cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (235, 234, 220), -1, cv2.LINE_AA)
        cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (85, 99, 110), 3, cv2.LINE_AA)
        for j in range(5):
            yline = by + 28 + j * int(h * 0.038)
            cv2.line(img, (bx + 22, yline), (bx + bw - 20, yline), (150, 157, 158), 3, cv2.LINE_AA)
        cx, cy = int(w * 0.70), int(h * 0.39)
        cv2.rectangle(img, (cx - int(w * 0.07), cy - int(h * 0.10)), (cx + int(w * 0.07), cy + int(h * 0.10)), (78, 87, 98), -1, cv2.LINE_AA)
        for rr in range(3):
            for cc in range(3):
                xx = cx - int(w * 0.045) + cc * int(w * 0.045)
                yv = cy - int(h * 0.055) + rr * int(h * 0.05)
                cv2.circle(img, (xx, yv), max(3, int(w * 0.008)), (216, 220, 214), -1, cv2.LINE_AA)
        for j in range(3):
            cv2.circle(img, (int(w * (0.69 + j * 0.045)), int(h * 0.60)), int(w * 0.025), (82, 156, 170), -1, cv2.LINE_AA)
            cv2.circle(img, (int(w * (0.69 + j * 0.045)), int(h * 0.60)), int(w * 0.025), (65, 92, 105), 2, cv2.LINE_AA)

    # Keep the lower third open for Haru and foreground props.
    ground = int(h * 0.80)
    cv2.rectangle(img, (0, ground), (w, h), (202, 210, 210), -1)
    cv2.line(img, (0, ground), (w, ground), (105, 112, 119), max(2, int(w * 0.004)), cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (0, 0), 1.5)
    img = (img.astype(np.float32) * paper_texture(w, h, seed) * PAPER * 1.05).clip(0, 255).astype(np.uint8)
    return img


def procedural_town(kind: str, seed: int, w: int, h: int, night: bool = False) -> np.ndarray:
    """Offline fallback for modern scenes: ink-wash city skyline or suburban street at dusk."""
    r = np.random.default_rng(seed)
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    top = np.array([0.66, 0.72, 0.80], np.float32) if r.random() < 0.5 else np.array([0.52, 0.56, 0.70], np.float32)
    bot = np.array([0.80, 0.90, 0.96], np.float32)
    if night:
        top, bot = np.array([0.34, 0.26, 0.20], np.float32), np.array([0.56, 0.48, 0.40], np.float32)
    img = ((top * (1 - yy) + bot * yy)[:, None, :] * np.ones((1, w, 1), np.float32)).reshape(h, w, 3)
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
    sx, sy, sr = r.uniform(0.2, 0.8) * w, r.uniform(0.15, 0.3) * h, 0.08 * w
    a = np.clip((sr - np.sqrt((X - sx) ** 2 + (Y - sy) ** 2)) / 3.0 + 0.5, 0, 1)[..., None]
    img = img * (1 - 0.9 * a) + np.array([0.28, 0.30, 0.80], np.float32) * 0.9 * a
    out = np.clip(img * 255, 0, 255).astype(np.uint8)
    ground = h * 0.80
    for k in range(3):
        base = int(h * (0.62 + 0.065 * k))
        shade = int(150 - 38 * k) - (60 if night else 0)
        x = -int(r.integers(0, 60))
        while x < w:
            if kind == "city":
                bw = int(r.uniform(0.06, 0.14) * w)
                bh = int(r.uniform(0.10, 0.34 - 0.06 * k) * h)
                cv2.rectangle(out, (x, base - bh), (x + bw, base + 4), (shade, shade + 2, shade - 4), -1)
                cv2.rectangle(out, (x, base - bh), (x + bw, base + 4), (60, 60, 64), 2, cv2.LINE_AA)
                if k == 2 or r.random() < 0.4:
                    for wy in range(base - bh + 14, base - 12, 26):
                        for wx in range(x + 10, x + bw - 14, 22):
                            if r.random() < (0.62 if night else 0.38):
                                cv2.rectangle(out, (wx, wy), (wx + 9, wy + 13), (110, 200, 245), -1)
            else:
                bw = int(r.uniform(0.14, 0.24) * w)
                bh = int(r.uniform(0.05, 0.09) * h)
                roof = int(bh * 0.7)
                cv2.rectangle(out, (x, base - bh), (x + bw, base + 4), (min(255, shade + 40), min(255, shade + 46), min(255, shade + 50)), -1)
                cv2.polylines(out, [np.array([(x - 10, base - bh), (x + bw // 2, base - bh - roof), (x + bw + 10, base - bh)], np.int32)], True, (60, 60, 64), 2, cv2.LINE_AA)
                cv2.fillPoly(out, [np.array([(x - 10, base - bh), (x + bw // 2, base - bh - roof), (x + bw + 10, base - bh)], np.int32)], (74 + 10 * k, 84 + 10 * k, 150 + 10 * k))
                cv2.rectangle(out, (x, base - bh), (x + bw, base + 4), (60, 60, 64), 2, cv2.LINE_AA)
                for wx in (x + bw // 5, x + bw * 3 // 5):
                    cv2.rectangle(out, (wx, base - bh + 14), (wx + bw // 5, base - bh + 14 + bh // 3), (110, 200, 245) if r.random() < 0.6 else (190, 200, 205), -1)
                if r.random() < 0.5:  # tree
                    tx = x + bw + int(r.integers(10, 30))
                    cv2.line(out, (tx, base), (tx, base - 36), (50, 60, 70), 4, cv2.LINE_AA)
                    cv2.circle(out, (tx, base - 52), int(r.integers(22, 34)), (84, 130, 96), -1, cv2.LINE_AA)
            x += bw + int(r.integers(2, 26))
        mist_y = base + h * 0.03
        m = np.exp(-(((np.arange(h, dtype=np.float32) - mist_y) / (h * 0.05)) ** 2))[:, None, None] * 0.6
        out = np.clip(out.astype(np.float32) * (1 - m) + bot * 255 * m, 0, 255).astype(np.uint8)
    cv2.rectangle(out, (0, int(ground)), (w, h), (118, 124, 128), -1)  # road
    cv2.rectangle(out, (0, int(ground)), (w, int(ground) + 6), (70, 72, 76), -1)
    for lx in range(int(w * 0.12), w, int(w * 0.34)):  # street lamps with glow
        cv2.line(out, (lx, int(ground)), (lx, int(h * 0.60)), (50, 52, 56), 6, cv2.LINE_AA)
        ov = out.copy()
        cv2.circle(ov, (lx, int(h * 0.60)), 70, (130, 210, 250), -1, cv2.LINE_AA)
        out = cv2.addWeighted(ov, 0.28, out, 0.72, 0)
        cv2.circle(out, (lx, int(h * 0.60)), 11, (190, 235, 255), -1, cv2.LINE_AA)
    out = cv2.GaussianBlur(out, (0, 0), 1.3)
    return (out.astype(np.float32) * paper_texture(w, h, seed) * PAPER * 1.04).clip(0, 255).astype(np.uint8)


def fit_cover(img: np.ndarray, min_w: int, min_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max(min_w / w, min_h / h)
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)


def get_backgrounds(story: dict, seed: int, demo: bool, have_gemini: bool, used_art: set | None = None):
    global ART_DEADLINE
    ART_DEADLINE = time.time() + float(CFG.get("art_time_budget_s", 240))
    scenes = story["scenes"]
    n = len(scenes)
    rng = random.Random(seed)
    have_gemini = have_gemini and bool(CFG.get("use_gemini_images", False))  # off by default: the free tier has no image quota
    ai_idx = set(np.linspace(0, n - 1, min(CFG["max_ai_images"], n)).round().astype(int).tolist()) if have_gemini else set()
    ai_ok = have_gemini
    used = set(used_art or set())
    new_ids: list[str] = []
    ai_fails = 0
    credits: list[str] = []
    bgs = []
    for i, sc in enumerate(scenes):
        img = None
        src = "procedural"
        kind = scene_kind(sc)
        if not demo:
            a = find_asset(sc["keywords"])
            if a is not None:
                img, src = cv2.imread(str(a)), "asset"
            if img is None and ai_ok and i in ai_idx:
                cp = cache_path("ai", sc["image_prompt"])
                if cp.exists():
                    img, src = cv2.imread(str(cp)), "ai"
                else:
                    data = fetch_ai(sc["image_prompt"])
                    if data:
                        img, src = decode(data), "ai"
                        if img is not None:
                            cv2.imwrite(str(cp), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    else:
                        ai_fails += 1
                        if ai_fails >= 2:
                            ai_ok = False  # quota or model problem: stop wasting calls
            if img is None and kind == "nature" and CFG["image_sources"].get("art", False):
                got = pick_art(i, sc, used, seed)
                if got:
                    data, credit, uid, srcname, q = got
                    dec = decode(data)
                    if dec is not None:
                        img, src = smart_cover(art_grade(dec, seed + i), int(W * 1.3), int(H * 1.3)), f"art {srcname} '{q}'"
                        used.add(uid)
                        new_ids.append(uid)
                        credits.append(credit)
            for provider in ("pexels", "commons", "met", "aic", "cleveland"):
                if img is not None or not CFG["image_sources"].get(provider):
                    continue
                if provider in ART_PROVIDERS and kind != "nature":
                    continue  # an art museum has no American streets: use the drawn town instead
                cp = cache_path(provider, sc["stock_query"] + str(seed % 5))
                meta_p = cp.with_suffix(".txt")
                try:
                    if cp.exists():
                        img, src = cv2.imread(str(cp)), provider
                        credits.append(meta_p.read_text(encoding="utf-8") if meta_p.exists() else "")
                    else:
                        got = PROVIDERS[provider](sc["stock_query"], seed + i)
                        if got:
                            data, credit = got
                            img, src = decode(data), provider
                            if img is not None:
                                img = ink_paint(img)
                                cv2.imwrite(str(cp), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                                meta_p.write_text(credit, encoding="utf-8")
                                credits.append(credit)
                except Exception as e:  # noqa: BLE001
                    log(f"  {provider} failed for '{sc['stock_query']}': {str(e)[:100]}")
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


# ----------------------------------------------------------------------------
# 4. RENDERER
# ----------------------------------------------------------------------------
def font_for(lang: str, size: int):
    cands = [ROOT / "assets" / "fonts" / f"{lang}.ttf", ROOT / "assets" / "fonts" / f"{lang}.otf"]
    if lang == "hi":
        cands += sorted(glob.glob("/usr/share/fonts/**/NotoSansDevanagari-Regular.*", recursive=True))
        cands += [
            "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansDevanagari-Regular.otf",
            "/usr/share/fonts/truetype/noto/NotoSerifDevanagari-Regular.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
        ]
    else:
        cands += [
            "/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    engine = ImageFont.Layout.RAQM if features.check("raqm") else ImageFont.Layout.BASIC
    for c in cands:
        if Path(c).exists():
            return ImageFont.truetype(str(c), size, layout_engine=engine)
    log("  ! no suitable font found, using default (Hindi will not display correctly)")
    return ImageFont.load_default()


# ----------------------------------------------------------------------------
# 4a. THE CHARACTER  (drawn by code, no art files needed)
# ----------------------------------------------------------------------------
INK = (32, 30, 34)
SKIN = (186, 214, 247)
SKIN_SHADE = (158, 190, 230)
INDIGO = (112, 66, 44)
INDIGO_DARK = (84, 48, 30)
CREAM = (214, 232, 242)
STRAW = (126, 176, 206)
STRAW_DARK = (88, 138, 170)
HAIR = (38, 32, 32)
GOLD = (60, 178, 232)
BLUSH = (160, 160, 240)
MOUTH_IN = (46, 52, 140)
SPRITE_W, SPRITE_H, SPRITE_OX = 460, 600, 50


class Sprite:
    """Tiny vector canvas: draws colour + coverage at 2x size, then shrinks (clean anti-aliased edges)."""

    def __init__(self, ss=2):
        self.ss = ss
        self.col = np.zeros((SPRITE_H * ss, SPRITE_W * ss, 3), np.uint8)
        self.msk = np.zeros((SPRITE_H * ss, SPRITE_W * ss), np.uint8)

    def _pt(self, p):
        return (int(round((p[0] + SPRITE_OX) * self.ss)), int(round(p[1] * self.ss)))

    def _pts(self, pts):
        return np.array([self._pt(p) for p in pts], np.int32)

    def poly(self, pts, color, outline=True, width=2.5):
        p = self._pts(pts)
        cv2.fillPoly(self.col, [p], color, cv2.LINE_AA)
        cv2.fillPoly(self.msk, [p], 255, cv2.LINE_AA)
        if outline:
            self.line(pts, INK, width, closed=True)

    def line(self, pts, color=INK, width=2.5, closed=False):
        t = max(1, int(round(width * self.ss)))
        p = self._pts(pts)
        cv2.polylines(self.col, [p], closed, color, t, cv2.LINE_AA)
        cv2.polylines(self.msk, [p], closed, 255, t, cv2.LINE_AA)

    def ellipse(self, c, ax, color, outline=True, width=2.5, angle=0.0):
        cc, aa = self._pt(c), (max(1, int(ax[0] * self.ss)), max(1, int(ax[1] * self.ss)))
        cv2.ellipse(self.col, cc, aa, angle, 0, 360, color, -1, cv2.LINE_AA)
        cv2.ellipse(self.msk, cc, aa, angle, 0, 360, 255, -1, cv2.LINE_AA)
        if outline:
            self.arc(c, ax, 0, 360, INK, width, angle)

    def arc(self, c, ax, a0, a1, color=INK, width=3.0, angle=0.0):
        t = max(1, int(round(width * self.ss)))
        cc, aa = self._pt(c), (max(1, int(ax[0] * self.ss)), max(1, int(ax[1] * self.ss)))
        cv2.ellipse(self.col, cc, aa, angle, a0, a1, color, t, cv2.LINE_AA)
        cv2.ellipse(self.msk, cc, aa, angle, a0, a1, 255, t, cv2.LINE_AA)

    def finish(self, scale: float, flip: bool, sy: float = 1.0):
        w, h = int(SPRITE_W * scale), int(SPRITE_H * scale * sy)
        col = cv2.resize(self.col, (w, h), interpolation=cv2.INTER_AREA)
        msk = cv2.resize(self.msk, (w, h), interpolation=cv2.INTER_AREA)
        if flip:
            col, msk = cv2.flip(col, 1), cv2.flip(msk, 1)
        return col, msk


def _eye(sp, cx, cy, state, look, side):
    if state == "closed":
        sp.arc((cx, cy - 2), (18, 9), 15, 165, INK, 3.5)
        return
    if state == "happy":
        sp.arc((cx, cy + 4), (18, 12), 195, 345, INK, 4.0)
        return
    if state == "shock":
        sp.ellipse((cx, cy), (22, 25), (250, 250, 250), True, 2.2)
        sp.ellipse((cx + look[0] * 3, cy + 2 + look[1] * 3), (5.5, 7.5), INK, False)
        sp.ellipse((cx - 2, cy - 3), (2.4, 2.4), (255, 255, 255), False)
        return
    big = 1.15 if state == "wide" else 1.0
    squint = 0.78 if state == "narrow" else 1.0
    sp.ellipse((cx, cy), (18 * big, 21 * big * squint), (250, 250, 250), True, 1.8)
    ix = cx + look[0] * 4
    iy = cy + 2 + look[1] * 3
    iris = 12 if state != "wide" else 10.5
    sp.ellipse((ix, iy), (iris, 17 * big * squint), (60, 78, 128), False)
    sp.ellipse((ix, iy + 1), (6.5, 9.5 * squint), INK, False)
    sp.ellipse((ix - 4, iy - 6), (3.8, 3.8), (255, 255, 255), False)
    sp.ellipse((ix + 4, iy + 7), (2.0, 2.0), (255, 255, 255), False)
    sp.arc((cx, cy), (19 * big, 22 * big * squint), 192, 348, INK, 4.2)
    if state == "narrow":
        sp.line([(cx - 20, cy - 12), (cx + 20, cy - 7 if side == 0 else cy - 17)], INK, 3.2)


def _brows(sp, hx, hy, emotion):
    by = 164 + hy - 32
    for side, cx in ((0, 140 + hx), (1, 200 + hx)):
        s = -1 if side == 0 else 1  # inner end is toward the middle
        if emotion == "worried":
            a, b = (cx - 20 * s * -1, by + 8), (cx + 18 * s * -1, by - 8)
            pts = [(cx - 18, by + 8), (cx + 18, by - 6)] if side == 0 else [(cx - 18, by - 6), (cx + 18, by + 8)]
        elif emotion == "determined":
            pts = [(cx - 18, by - 6), (cx + 18, by + 5)] if side == 0 else [(cx - 18, by + 5), (cx + 18, by - 6)]
        elif emotion in ("surprised", "shocked"):
            lift = 14 if emotion == "shocked" else 6
            pts = [(cx - 18, by - 6 - lift * 0.5), (cx, by - 14 - lift), (cx + 18, by - 6 - lift * 0.5)]
        elif emotion == "scared":
            pts = [(cx - 18, by + 2), (cx + 18, by - 14)] if side == 0 else [(cx - 18, by - 14), (cx + 18, by + 2)]
        elif emotion == "sad":
            pts = [(cx - 18, by + 10), (cx + 18, by - 4)] if side == 0 else [(cx - 18, by - 4), (cx + 18, by + 10)]
        elif emotion == "angry":
            pts = [(cx - 20, by - 12), (cx + 18, by + 10)] if side == 0 else [(cx - 18, by + 10), (cx + 20, by - 12)]
        elif emotion == "suspicious":
            pts = [(cx - 18, by - 2), (cx, by - 12), (cx + 18, by - 2)] if side == 0 else [(cx - 18, by + 4), (cx + 18, by - 2)]
        elif emotion == "thinking":
            pts = [(cx - 18, by - 2), (cx, by - 13), (cx + 18, by - 3)] if side == 1 else [(cx - 18, by + 1), (cx + 18, by - 3)]
        elif emotion == "laughing":
            pts = [(cx - 18, by - 2), (cx, by - 11), (cx + 18, by - 2)]
        elif emotion == "happy":
            pts = [(cx - 18, by + 2), (cx, by - 6), (cx + 18, by + 2)]
        else:
            pts = [(cx - 18, by), (cx, by - 3), (cx + 18, by)]
        sp.line(pts, HAIR, 4.0)


def _mouth(sp, hx, hy, emotion, level):
    mx, my = 170 + hx, 216 + hy
    if level == 0:
        if emotion == "happy":
            sp.arc((mx, my - 8), (22, 14), 25, 155, INK, 3.2)
        elif emotion == "worried":
            sp.line([(mx - 14, my + 4), (mx - 5, my), (mx + 5, my + 4), (mx + 14, my)], INK, 3.0)
        elif emotion == "surprised":
            sp.ellipse((mx, my + 2), (7, 9), MOUTH_IN, True, 2.5)
        elif emotion == "shocked":
            sp.ellipse((mx, my + 6), (13, 17), MOUTH_IN, True, 2.8)
        elif emotion == "scared":
            sp.line([(mx - 16, my + 3), (mx - 8, my - 2), (mx, my + 4), (mx + 8, my - 2), (mx + 16, my + 3)], INK, 3.0)
        elif emotion == "sad":
            sp.arc((mx, my + 9), (16, 9), 210, 330, INK, 3.4)
        elif emotion == "angry":
            sp.line([(mx - 15, my + 5), (mx - 4, my - 1), (mx + 4, my - 1), (mx + 15, my + 5)], INK, 3.6)
        elif emotion == "suspicious":
            sp.line([(mx - 13, my + 1), (mx + 4, my + 1), (mx + 15, my - 5)], INK, 3.2)
        elif emotion == "laughing":
            sp.ellipse((mx, my + 4), (18, 14), MOUTH_IN, True, 2.8)
            sp.ellipse((mx, my + 11), (10, 5), (120, 130, 228), False)
        elif emotion == "thinking":
            sp.ellipse((mx + 6, my + 2), (5, 6), MOUTH_IN, True, 2.3)
        elif emotion == "determined":
            sp.line([(mx - 14, my), (mx + 14, my)], INK, 3.4)
        else:
            sp.arc((mx, my - 5), (14, 8), 30, 150, INK, 3.0)
        return
    wide = 1.25 if emotion in ("happy", "laughing") else 1.0
    rx, ry = [(10, 5), (12, 9), (14, 14)][level - 1]
    sp.ellipse((mx, my + ry * 0.4), (rx * wide, ry), MOUTH_IN, True, 2.6)
    if level >= 2:
        sp.ellipse((mx, my + ry * 0.4 + ry * 0.45), (rx * 0.6, ry * 0.4), (120, 130, 228), False)


REST_R, REST_L = (250.0, 424.0), (86.0, 456.0)
IK_GESTURES = {"think", "facepalm", "cheek", "cheer", "shrug", "wave", "stop"}


def _ik_arm(sp, P, T, L1, L2, bend, st, big_hand=False):
    P, T = np.array(P, float), np.array(T, float)
    d = T - P
    ln = float(np.hypot(*d)) + 1e-6
    dist = max(12.0, min(ln, L1 + L2 - 2.0))
    u = d / ln
    a = (L1 * L1 - L2 * L2 + dist * dist) / (2 * dist)
    h = float(np.sqrt(max(L1 * L1 - a * a, 0.0)))
    n = np.array([-u[1], u[0]])
    E = P + u * a + n * h * bend
    Hd = P + u * dist
    for A, B, wa, wb in ((P, E, 24, 22), (E, Hd, 22, 19)):
        dd = (B - A) / (float(np.hypot(*(B - A))) + 1e-6)
        nn = np.array([-dd[1], dd[0]])
        sp.poly([tuple(A + nn * wa), tuple(A - nn * wa), tuple(B - nn * wb), tuple(B + nn * wb)], st["robe"], True, 2.8)
    sp.ellipse(tuple(E), (21, 21), st["robe"], False)
    r = 21 if big_hand else 16
    sp.ellipse(tuple(Hd + dd * 6), (r, r), SKIN, True, 2.2)
    if big_hand:
        for k in (-1, 0, 1):
            sp.line([tuple(Hd + dd * 6 + nn * k * 9 - dd * 2), tuple(Hd + dd * 6 + nn * k * 9 + dd * 14)], (150, 170, 200), 1.6)


def pose_for(gesture: str, amt: float, t: float, hx: float, hy: float):
    """Hand targets (sprite coordinates) for the acting gestures, eased from the resting hands by amt (0..1)."""
    R = L = None
    if gesture == "think":
        R = (212 + hx, 232 + hy)
    elif gesture == "facepalm":
        R = (172 + hx, 170 + hy)
    elif gesture == "cheek":
        R, L = (240 + hx, 204 + hy), (100 + hx, 204 + hy)
    elif gesture == "cheer":
        R, L = (272 + 7 * np.sin(t * 9), 30), (68 - 7 * np.sin(t * 9 + 1), 30)
    elif gesture == "shrug":
        R, L = (300, 338 - 7 * np.sin(t * 6)), (40, 338 - 7 * np.sin(t * 6))
    elif gesture == "wave":
        R = (286 + 15 * np.sin(t * 10), 148)
    elif gesture == "stop":
        R = (270, 208)
    else:
        return None

    def mix(rest, T):
        return None if T is None else tuple(np.array(rest) + (np.array(T) - np.array(rest)) * amt)

    return {"R": mix(REST_R, R), "L": mix(REST_L, L), "kind": gesture}


def reaction(emotion: str, t: float, pos_x: float):
    """Small body reactions that make feelings visible: recoil, hop, tremble, slump, laugh-bounce."""
    away = -1.0 if pos_x < 0.5 else 1.0
    dx = lift = sw = hy = 0.0
    sy = 1.0
    if emotion in ("shocked", "surprised"):
        k = 1.0 if emotion == "shocked" else 0.55
        dx = away * 16 * k * np.exp(-t * 3.0)
        lift = H * 0.030 * k * max(0.0, np.sin(t * 9)) * np.exp(-t * 3.2)
        sy = 1 + 0.04 * k * np.exp(-t * 6) * np.sin(t * 20)
    elif emotion == "scared":
        sw, hy = 3.2 * np.sin(t * 38), 1.6 * np.sin(t * 41)
        dx = away * 10 * np.exp(-t * 2.0)
    elif emotion == "angry":
        sw, hy = 1.8 * np.sin(t * 29), 0.8 * np.sin(t * 33)
    elif emotion == "laughing":
        hy, sy = 3.0 * abs(np.sin(t * 12)), 1 + 0.012 * np.sin(t * 12)
    elif emotion == "sad":
        hy = 6.0 * smooth(t / 0.8)
    return dx, lift, sw, hy, sy


def emotion_look(emotion: str, t: float):
    return {"suspicious": (1.0, 0.0), "thinking": (-0.9, -1.0), "sad": (0.0, 1.0), "scared": (np.sin(t * 6), 0.0)}.get(emotion, (np.sin(t * 0.5) * 0.5, 0.0))


def draw_person(st, emotion="neutral", mouth=0, blink=False, arm_deg=8.0, coin=False, point=False, sway=0.0, hx=0.0, hy=0.0, step=0.0, look=(0.0, 0.0), pose=None):
    sp = Sprite()
    ts = sway
    if st["hat"]:
        # straw hat hanging on the back
        sp.ellipse((170 + ts * 0.5, 238), (120, 112), STRAW, True, 3.0)
        for k in range(10):
            ang = k * 36
            sp.line([(170 + ts * 0.5, 238), (170 + ts * 0.5 + 118 * np.cos(np.radians(ang)), 238 + 110 * np.sin(np.radians(ang)))], STRAW_DARK, 1.6)
        sp.ellipse((170 + ts * 0.5, 238), (46, 43), STRAW_DARK, True, 2.0)
    # feet
    sp.ellipse((128 + step, 594 - max(0, step) * 0.6), (32, 11), INK, False)
    sp.ellipse((212 + step * -1, 594 - max(0, -step) * 0.6), (32, 11), INK, False)
    # neck
    sp.poly([(156 + hx * 0.4, 205), (184 + hx * 0.4, 205), (186 + ts, 264), (154 + ts, 264)], SKIN_SHADE, True, 2.2)
    # robe
    sp.poly([(116 + ts, 254), (224 + ts, 254), (248 + ts * 0.5, 340), (258, 590), (82, 590), (92 + ts * 0.5, 340)], st["robe"], True, 3.0)
    sp.poly([(84, 556), (256, 556), (258, 590), (82, 590)], st["robe_d"], False)
    # folds
    for x0, x1 in ((128, 120), (170, 170), (212, 222)):
        sp.line([(x0, 440), (x1, 582)], st["robe_d"], 1.8)
    # collar
    sp.poly([(146 + ts, 254), (194 + ts, 254), (170 + ts * 0.9, 336)], st["collar"], True, 2.4)
    sp.line([(154 + ts, 256), (170 + ts * 0.9, 322)], (180, 200, 214), 1.6)
    if st.get("pallu"):
        sp.poly([(124 + ts, 258), (164 + ts, 254), (236, 434), (186, 446)], st["pallu"], True, 2.2)
        sp.line([(142 + ts, 262), (206, 438)], st["robe_d"], 1.6)
    if st.get("tie"):
        sp.poly([(160 + ts, 258), (180 + ts, 258), (184 + ts, 322), (170 + ts, 348), (156 + ts, 322)], st["tie"], True, 2.0)
    # sash and knot
    sp.poly([(94 + ts * 0.5, 392), (246 + ts * 0.5, 392), (250 + ts * 0.4, 426), (90 + ts * 0.4, 426)], st["sash"], True, 2.6)
    sp.poly([(212, 396), (264, 406), (252, 458), (210, 426)], st["sash2"], True, 2.4)
    # resting arm (viewer's left)
    if not (pose and pose.get("L") is not None):
        sp.poly([(120 + ts, 258), (138 + ts, 302), (112, 452), (60, 438), (78, 330)], st["robe"], True, 2.8)
        sp.ellipse((86, 456), (15, 15), SKIN, True, 2.2)
    # working arm (viewer's right)
    if not (pose and pose.get("R") is not None):
        a = np.radians(arm_deg)
        d = np.array([np.sin(a), np.cos(a)])
        n = np.array([-d[1], d[0]])
        P = np.array([224 + ts, 268])
        L = 132
        E = P + d * L
        sp.poly([tuple(P + n * 25), tuple(P - n * 25), tuple(E - n * 31), tuple(E + n * 31)], st["robe"], True, 2.8)
        sp.line([tuple(E - n * 31 + d * 10), tuple(E + n * 31 + d * 10)], st["robe_d"], 2.2)
        hand = E + d * 20
        sp.ellipse(tuple(hand), (16, 16), SKIN, True, 2.2)
        if point:
            sp.ellipse(tuple(hand + d * 24), (17, 6.5), SKIN, True, 2.0, float(np.degrees(np.arctan2(d[1], d[0]))))
        if coin:
            cpos = hand + d * 30 + np.array([0, -10])
            sp.ellipse(tuple(cpos), (24, 24), GOLD, True, 2.8)
            sp.ellipse(tuple(cpos), (17, 17), (40, 150, 210), False)
            sp.poly([(cpos[0] - 7, cpos[1] - 7), (cpos[0] + 7, cpos[1] - 7), (cpos[0] + 7, cpos[1] + 7), (cpos[0] - 7, cpos[1] + 7)], st["robe_d"], True, 1.8)
    # head
    if st["knot"]:
        sp.ellipse((170 + hx, 54 + hy), (20, 16), st["hair"], True, 2.4)  # top-knot
        sp.poly([(158 + hx, 66 + hy), (182 + hx, 66 + hy), (180 + hx, 74 + hy), (160 + hx, 74 + hy)], st["sash"], True, 2.0)
    if st["bun"]:
        sp.ellipse((170 + hx, 52 + hy), (34, 30), st["hair"], True, 2.6)
        sp.arc((170 + hx, 52 + hy), (22, 18), 200, 330, (170, 170, 175), 2.0)
    sp.ellipse((170 + hx, 122 + hy), (82, 80), st["hair"], True, 2.8)  # back hair
    sp.ellipse((100 + hx, 164 + hy), (11, 17), SKIN, True, 2.2)  # ears
    sp.ellipse((240 + hx, 164 + hy), (11, 17), SKIN, True, 2.2)
    sp.ellipse((170 + hx, 160 + hy), (70, 78), SKIN, True, 3.0)  # face
    blush = {"happy": 1.0, "surprised": 1.0, "laughing": 1.0, "shocked": 0.25, "scared": 0.2, "angry": 1.2}.get(emotion, 0.7)
    sp.ellipse((124 + hx, 192 + hy), (16 * blush, 8 * blush), BLUSH, False)
    sp.ellipse((216 + hx, 192 + hy), (16 * blush, 8 * blush), BLUSH, False)
    # bangs + side locks
    sp.poly(
        [(98 + hx, 134 + hy), (102 + hx, 100 + hy), (122 + hx, 84 + hy), (170 + hx, 76 + hy), (218 + hx, 84 + hy), (238 + hx, 100 + hy), (242 + hx, 134 + hy),
         (226 + hx, 120 + hy), (214 + hx, 144 + hy), (198 + hx, 114 + hy), (184 + hx, 140 + hy), (168 + hx, 110 + hy), (152 + hx, 138 + hy), (138 + hx, 112 + hy), (124 + hx, 142 + hy), (112 + hx, 120 + hy)],
        st["hair"], True, 2.4)
    sp.poly([(96 + hx, 132 + hy), (114 + hx, 128 + hy), (110 + hx, 206 + hy), (94 + hx, 192 + hy)], st["hair"], True, 2.2)
    sp.poly([(244 + hx, 132 + hy), (226 + hx, 128 + hy), (230 + hx, 206 + hy), (246 + hx, 192 + hy)], st["hair"], True, 2.2)
    # eyes, brows, nose, mouth
    if blink:
        es = "closed"
    elif emotion in ("happy", "laughing"):
        es = "happy"
    elif emotion == "surprised":
        es = "wide"
    elif emotion in ("shocked", "scared"):
        es = "shock"
    elif emotion in ("determined", "angry", "suspicious"):
        es = "narrow"
    else:
        es = "open"
    _eye(sp, 140 + hx, 166 + hy, es, look, 0)
    _eye(sp, 200 + hx, 166 + hy, es, look, 1)
    _brows(sp, hx, hy, emotion)
    sp.line([(170 + hx, 188 + hy), (166 + hx, 197 + hy), (173 + hx, 199 + hy)], (110, 140, 190), 1.8)
    _mouth(sp, hx, hy, emotion, mouth)
    # accessories
    if st.get("sunglasses"):
        for gx in (140, 200):
            sp.ellipse((gx + hx, 168 + hy), (27, 20), (30, 28, 30), True, 2.4)
            sp.line([(gx - 14 + hx, 160 + hy), (gx - 4 + hx, 156 + hy)], (210, 210, 210), 2.0)
        sp.line([(167 + hx, 164 + hy), (173 + hx, 164 + hy)], (30, 28, 30), 4.0)
    if st.get("grin"):
        sp.arc((170 + hx, 206 + hy), (26, 14), 15, 165, INK, 4.0)
        sp.line([(150 + hx, 214 + hy), (190 + hx, 214 + hy)], (246, 246, 246), 3.0)
    if st.get("cap"):
        sp.poly([(102 + hx, 116 + hy), (238 + hx, 116 + hy), (232 + hx, 84 + hy), (170 + hx, 62 + hy), (108 + hx, 84 + hy)], st["cap"], True, 2.6)
        sp.line([(108 + hx, 106 + hy), (232 + hx, 106 + hy)], (150, 170, 184), 2.0)
    if st.get("braid"):
        for j in range(5):
            sp.ellipse((100 + hx * 0.5 - j * 1.5, 214 + j * 26 + hy * 0.4), (13, 17), st["hair"], True, 2.0)
        sp.ellipse((95 + hx * 0.4, 346 + hy * 0.3), (9, 9), st["sash"], True, 1.8)
    if st.get("bindi"):
        sp.ellipse((170 + hx, 138 + hy), (4.5, 4.5), (40, 40, 205), False)
    if st.get("glasses"):
        for gx in (140, 200):
            sp.arc((gx + hx, 168 + hy), (27, 25), 0, 360, (70, 80, 95), 3.0)
        sp.line([(167 + hx, 166 + hy), (173 + hx, 166 + hy)], (70, 80, 95), 3.0)
    if st.get("wrinkles"):
        for gx, sg in ((112, 1), (228, -1)):
            sp.line([(gx + hx, 186 + hy), (gx + sg * 8 + hx, 192 + hy)], (120, 140, 170), 1.6)
            sp.line([(gx + hx, 194 + hy), (gx + sg * 8 + hx, 200 + hy)], (120, 140, 170), 1.6)
    if st.get("mustache"):
        sp.poly([(172 + hx, 203 + hy), (150 + hx, 199 + hy), (134 + hx, 208 + hy), (152 + hx, 209 + hy)], st["hair"], False)
        sp.poly([(168 + hx, 203 + hy), (190 + hx, 199 + hy), (206 + hx, 208 + hy), (188 + hx, 209 + hy)], st["hair"], False)
    # manga-style emotion marks
    if emotion == "shocked":
        for ang in (-55, -72, -90, -108, -125):
            r_ = np.radians(ang)
            sp.line([(170 + hx + np.cos(r_) * 94, 122 + hy + np.sin(r_) * 94), (170 + hx + np.cos(r_) * 120, 122 + hy + np.sin(r_) * 120)], INK, 3.2)
    elif emotion == "scared":
        for gx in (126, 150, 190, 214):
            sp.line([(gx + hx, 92 + hy), (gx + hx, 120 + hy)], (150, 112, 146), 3.0)
    elif emotion == "angry":
        c_ = (40, 40, 214)
        sp.line([(222 + hx, 96 + hy), (230 + hx, 96 + hy), (230 + hx, 88 + hy)], c_, 3.4)
        sp.line([(246 + hx, 96 + hy), (238 + hx, 96 + hy), (238 + hx, 88 + hy)], c_, 3.4)
        sp.line([(222 + hx, 110 + hy), (230 + hx, 110 + hy), (230 + hx, 118 + hy)], c_, 3.4)
        sp.line([(246 + hx, 110 + hy), (238 + hx, 110 + hy), (238 + hx, 118 + hy)], c_, 3.4)
    elif emotion == "sad":
        sp.line([(124 + hx, 188 + hy), (121 + hx, 214 + hy)], (236, 220, 172), 4.0)
        sp.ellipse((121 + hx, 218 + hy), (5, 6), (236, 220, 172), True, 1.4)
    elif emotion == "laughing":
        for sx in (-1, 1):
            tx = 170 + sx * 76 + hx
            sp.ellipse((tx + sx * 8, 150 + hy), (5, 7), (236, 220, 172), True, 1.4)
            sp.ellipse((tx + sx * 18, 142 + hy), (4, 6), (236, 220, 172), True, 1.4)
    elif emotion == "thinking":
        sp.arc((252 + hx, 66 + hy), (14, 14), 175, 335, INK, 4.0)
        sp.line([(264 + hx, 72 + hy), (252 + hx, 86 + hy), (252 + hx, 94 + hy)], INK, 4.0)
        sp.ellipse((252 + hx, 106 + hy), (3.4, 3.4), INK, False)
    if emotion in ("worried", "scared", "shocked"):  # sweat drop
        sp.poly([(246 + hx, 110 + hy), (236 + hx, 130 + hy), (256 + hx, 130 + hy)], (240, 222, 176), True, 1.8)
        sp.ellipse((246 + hx, 131 + hy), (10, 10), (240, 222, 176), True, 1.8)
    if pose:  # two-bone arms for the acting gestures (drawn over the face when the hand reaches it)
        if pose.get("L") is not None:
            _ik_arm(sp, (116 + ts, 268), pose["L"], 70, 70, -1, st)
        if pose.get("R") is not None:
            _ik_arm(sp, (224 + ts, 268), pose["R"], 70, 70, 1, st, pose.get("kind") == "facepalm")
    return sp



HARU = dict(robe=INDIGO, robe_d=INDIGO_DARK, sash=VERMILION, sash2=(36, 46, 170), hair=HAIR, collar=CREAM, hat=True, knot=True, bun=False)
DADI = dict(robe=(104, 112, 30), robe_d=(76, 82, 18), sash=(30, 150, 232), sash2=(24, 110, 190), hair=(214, 214, 218), collar=(205, 228, 240),
            hat=False, knot=False, bun=True, pallu=(36, 140, 236), glasses=True, wrinkles=True, bindi=True)
UNCLE = dict(robe=(226, 236, 242), robe_d=(176, 190, 204), sash=(46, 86, 150), sash2=(34, 62, 112), hair=(40, 36, 36), collar=(186, 204, 220),
             hat=False, knot=False, bun=False, cap=(246, 248, 250), mustache=True)
FRIEND = dict(robe=(70, 44, 150), robe_d=(48, 30, 110), sash=(52, 168, 232), sash2=(36, 120, 190), hair=(36, 30, 34), collar=(200, 220, 236),
              hat=False, knot=False, bun=False, braid=True, bindi=True)
SCAMMER = dict(robe=(66, 62, 60), robe_d=(44, 40, 40), sash=(36, 36, 190), sash2=(30, 30, 140), hair=(46, 44, 44), collar=(90, 86, 84),
               hat=False, knot=False, bun=False, cap=(64, 60, 58), sunglasses=True, grin=True)
BANKER = dict(robe=(92, 52, 30), robe_d=(64, 36, 20), sash=(46, 40, 36), sash2=(36, 32, 30), hair=(168, 166, 162), collar=(246, 246, 246),
              hat=False, knot=False, bun=False, glasses=True, tie=(48, 48, 200))
PERSON1 = dict(robe=(44, 124, 232), robe_d=(32, 92, 184), sash=(44, 44, 48), sash2=(34, 34, 38), hair=(52, 40, 40), collar=(226, 236, 244), hat=False, knot=False, bun=False)
PERSON2 = dict(robe=(96, 156, 74), robe_d=(66, 112, 50), sash=(60, 60, 66), sash2=(40, 40, 46), hair=(120, 150, 190), collar=(226, 236, 244), hat=False, knot=False, bun=False, cap=(46, 44, 44))
STYLES = {"grandma": DADI, "uncle": UNCLE, "friend": FRIEND, "scammer": SCAMMER, "banker": BANKER, "p1": PERSON1, "p2": PERSON2}
COMP_SCALE = {"grandma": 0.86, "uncle": 1.0, "friend": 0.94, "scammer": 1.03, "banker": 1.0}


def draw_haru(*a, **k):
    return draw_person(HARU, *a, **k)


GESTURE_ANGLE = {"none": 8.0, "point": 100.0, "coin": 150.0, "open": 72.0}


def mouth_levels(voice_wav: Path, n_frames: int) -> np.ndarray:
    """Mouth opening 0..3 for each video frame, from the loudness of the voice."""
    x, sr = read_wav(voice_wav)
    win = max(1, int(sr / FPS))
    k = len(x) // win
    rms = np.sqrt((x[: k * win].reshape(k, win) ** 2).mean(1)) if k else np.zeros(1)
    ref = np.percentile(rms[rms > 1e-4], 90) if (rms > 1e-4).any() else 1.0
    r = rms / (ref + 1e-9)
    r = np.pad(r, (0, max(0, n_frames - len(r))))[:n_frames]
    sm = r.copy()
    sm[1:-1] = 0.5 * r[1:-1] + 0.25 * (r[:-2] + r[2:])
    return np.digitize(sm, [0.10, 0.38, 0.68]).astype(np.int32)


def paste_sprite(frame, col, msk, cx, foot_y):
    sh, sw = msk.shape
    x0, y0 = int(cx - sw / 2), int(foot_y - sh)
    fx0, fy0, fx1, fy1 = max(0, x0), max(0, y0), min(W, x0 + sw), min(H, y0 + sh)
    if fx1 <= fx0 or fy1 <= fy0:
        return
    c = col[fy0 - y0 : fy1 - y0, fx0 - x0 : fx1 - x0]
    m = msk[fy0 - y0 : fy1 - y0, fx0 - x0 : fx1 - x0]
    m3 = cv2.merge([m, m, m])
    roi = frame[fy0:fy1, fx0:fx1]
    frame[fy0:fy1, fx0:fx1] = cv2.add(cv2.multiply(roi, cv2.bitwise_not(m3), scale=1 / 255.0), c)


def ground_shadow(frame, cx, foot_y, width):
    sw, sh = int(width), int(width * 0.14)
    Y, X = np.mgrid[0:sh, 0:sw].astype(np.float32)
    blob = np.clip(1 - (((X - sw / 2) / (sw / 2)) ** 2 + ((Y - sh / 2) / (sh / 2)) ** 2), 0, 1)[..., None] ** 0.8
    x0, y0 = int(cx - sw / 2), int(foot_y - sh / 2)
    fx0, fy0, fx1, fy1 = max(0, x0), max(0, y0), min(W, x0 + sw), min(H, y0 + sh)
    if fx1 <= fx0 or fy1 <= fy0:
        return
    b = blob[fy0 - y0 : fy1 - y0, fx0 - x0 : fx1 - x0]
    roi = frame[fy0:fy1, fx0:fx1].astype(np.float32)
    frame[fy0:fy1, fx0:fx1] = np.clip(roi * (1 - 0.38 * b), 0, 255).astype(np.uint8)


def character_state(sc: dict, k: int, nf: int, t: float, mouth_lv: int, blink: bool):
    """Where is the hero and what does he look like at scene-frame k?"""
    CH = H * 0.40
    scale = CH / SPRITE_H
    foot_y = H * 0.93
    pos_x = {"left": 0.30, "center": 0.50, "right": 0.70}[sc["position"]]
    u = k / max(1, nf - 1)
    act = sc["action"]
    lift, sy = 0.0, 1.0 + 0.010 * np.sin(2 * np.pi * 0.45 * t)  # breathing
    if act == "walk":
        going_right = sc["position"] != "right"
        xa, xb = (0.25, 0.75) if going_right else (0.75, 0.25)
        cx = W * (xa + (xb - xa) * smooth(u))
        flip = not going_right
        ph = 2 * np.pi * 1.5 * t
        bob = 7 * abs(np.sin(ph)) * scale
        step = 15 * np.sin(ph)
        sway = 4 * np.sin(ph)
    else:
        slide = 1 - smooth(t / 0.8)  # walks in from the side of the picture
        cx = W * pos_x + (-1 if pos_x < 0.5 else 1) * W * 0.22 * slide
        flip = pos_x > 0.55  # face toward the middle of the picture
        bob = 2.0 * np.sin(2 * np.pi * 0.35 * t) * scale
        step = 14 * np.sin(2 * np.pi * 1.5 * t) * slide
        sway = 2.5 * np.sin(2 * np.pi * 0.3 * t)
        if act == "jump":
            s_ = np.sin(2 * np.pi * 0.85 * t)
            lift = max(0.0, s_) ** 0.85 * H * 0.06
            sy = 1.04 if lift > 0 else (0.94 if s_ > -0.35 else sy)
    dx, lift2, sw2, hy2, sy2 = reaction(sc["emotion"], t, pos_x)
    cx += dx
    lift += lift2
    sway += sw2
    sy *= sy2
    target = 168.0 if act == "jump" else GESTURE_ANGLE.get(sc["gesture"], 8.0)
    ramp = smooth(t / 0.7)
    arm = 8.0 + (target - 8.0) * ramp
    if (sc["gesture"] in ("point", "open") or act == "jump") and mouth_lv > 0:
        arm += 5 * np.sin(2 * np.pi * 2.2 * t)
    hx = sway * 0.8 + 2.0 * np.sin(t * 0.9)
    hy = -bob / max(scale, 1e-6) * 0.25 + 1.5 * np.sin(t * 1.1) + 0.8 * mouth_lv + hy2
    look = emotion_look(sc["emotion"], t)
    pose = pose_for(sc["gesture"], ramp, t, hx, hy) if (sc["gesture"] in IK_GESTURES and act != "jump") else None
    sp = draw_haru(sc["emotion"], mouth_lv, blink, arm, sc["gesture"] == "coin" and ramp > 0.3, sc["gesture"] == "point", sway, hx, hy, step, look, pose)
    col, msk = sp.finish(scale, flip, sy)
    return col, msk, cx, foot_y - bob - lift, CH, lift


def companion_state(sc: dict, k: int, nf: int, t: float, blink: bool):
    kind = sc["companion"]
    CH = H * 0.40 * COMP_SCALE[kind]
    scale = CH / SPRITE_H
    hero_x = {"left": 0.30, "center": 0.50, "right": 0.70}[sc["position"]]
    base = 0.74 if hero_x < 0.5 else 0.26
    slide = 1 - smooth((t - 0.25) / 0.8)
    cx = W * base + (1 if base > 0.5 else -1) * W * 0.22 * slide
    flip = base > 0.55
    u = k / max(1, nf - 1)
    sway = 2.2 * np.sin(2 * np.pi * 0.27 * t + 1.0)
    bob = 1.8 * np.sin(2 * np.pi * 0.33 * t + 0.5) * scale
    nod = max(0.0, np.sin(2 * np.pi * 0.5 * t + 0.8)) ** 3
    arm = 8.0 + 62.0 * smooth((u - 0.25) / 0.2) * (1 - smooth((u - 0.68) / 0.2))
    sy = 1.0 + 0.010 * np.sin(2 * np.pi * 0.4 * t + 1.3)
    sp = draw_person(STYLES[kind], ("determined" if kind == "scammer" else COMP_EMO.get(sc["emotion"], "neutral")), 0, blink, arm, False, False, sway, sway * 0.8, 2.4 * nod - bob / max(scale, 1e-6) * 0.25, 0.0, (0.7, 0.0))
    col, msk = sp.finish(scale, flip, sy)
    return col, msk, cx, H * 0.915 - bob, CH


def make_caption(text: str, lang: str):
    if not text:
        return None
    font = font_for(lang, 46)
    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    max_w = int(W * 0.84)
    lines, cur = [], ""
    for word in text.split():
        t = (cur + " " + word).strip()
        if probe.textlength(t, font=font) <= max_w or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = word
    lines.append(cur)
    lh = int(46 * 1.55)
    tw = int(max(probe.textlength(l, font=font) for l in lines))
    pad = 26
    bw, bh = tw + pad * 2, lh * len(lines) + pad * 2
    img = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, bw - 1, bh - 1), radius=22, fill=(22, 20, 18, 150))
    for i, l in enumerate(lines):
        lw = probe.textlength(l, font=font)
        d.text(((bw - lw) / 2, pad + i * lh), l, font=font, fill=(246, 240, 228, 255))
    arr = np.asarray(img).astype(np.float32) / 255.0
    return {"rgb": arr[..., 2::-1].copy(), "a": arr[..., 3:4].copy(), "w": bw, "h": bh, "x": (W - bw) // 2, "y": int(H * 0.10)}


def smooth(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


CAM = {  # (scale0, fx0, fy0) -> (scale1, fx1, fy1); fx/fy = position inside the allowed range
    "zoom_in": ((1.22, 0.5, 0.5), (1.0, 0.5, 0.45)),
    "zoom_out": ((1.0, 0.5, 0.5), (1.22, 0.5, 0.55)),
    "pan_up": ((1.1, 0.5, 1.0), (1.1, 0.5, 0.0)),
    "pan_down": ((1.1, 0.5, 0.0), (1.1, 0.5, 1.0)),
    "drift_left": ((1.1, 1.0, 0.5), (1.1, 0.0, 0.5)),
    "drift_right": ((1.1, 0.0, 0.5), (1.1, 1.0, 0.5)),
}


def camera_frame(bg: np.ndarray, move: str, u: float, t: float) -> np.ndarray:
    Hb, Wb = bg.shape[:2]
    (s0, x0, y0), (s1, x1, y1) = CAM[move]
    e = smooth(u)
    s = s0 + (s1 - s0) * e
    fx = x0 + (x1 - x0) * e
    fy = y0 + (y1 - y0) * e
    vw, vh = W * s, H * s
    vw, vh = min(vw, Wb), min(vh, Hb)
    cx = vw / 2 + fx * (Wb - vw) + 2.5 * np.sin(t * 0.9)  # tiny hand-held breathing
    cy = vh / 2 + fy * (Hb - vh) + 2.5 * np.cos(t * 0.7)
    k = W / vw
    M = np.array([[k, 0, -(cx - vw / 2) * k], [0, H / vh, -(cy - vh / 2) * (H / vh)]], np.float32)
    return cv2.warpAffine(bg, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class Mist:
    def __init__(self, seed):
        r = np.random.default_rng(seed)
        self.layers = []
        for scale, speed, gain in ((90, 7.0, 0.30), (45, 16.0, 0.22)):
            lr = r.random((H // scale + 2, W // scale + 1)).astype(np.float32)
            big = cv2.resize(np.tile(lr, (1, 3)), (W * 3, H), interpolation=cv2.INTER_CUBIC)[:, W : W * 3]
            big = np.clip((big - 0.42) * 2.4, 0, 1)
            big = cv2.GaussianBlur(big, (0, 0), 6)
            self.layers.append((np.ascontiguousarray(big), speed, gain))
        self.paper_img = np.full((H, W, 3), (PAPER * 255 * 1.03).clip(0, 255).astype(np.uint8), np.uint8)

    def apply(self, frame: np.ndarray, t: float) -> np.ndarray:
        a = None
        for big, speed, gain in self.layers:
            off = int(t * speed) % W
            layer = big[:, off : off + W] * gain
            a = layer if a is None else a + layer - a * layer
        a8 = (a * 255).astype(np.uint8)
        a3 = cv2.merge([a8, a8, a8])
        return cv2.add(cv2.multiply(frame, cv2.bitwise_not(a3), scale=1 / 255.0), cv2.multiply(self.paper_img, a3, scale=1 / 255.0))


class Particles:
    def __init__(self, kind: str, seed: int):
        self.kind = kind
        n = {"petals": 48, "snow": 110, "rain": 150, "coins": 26, "fireflies": 40, "lanterns": 7, "leaves": 36}.get(kind, 0)
        self.n = n
        r = np.random.default_rng(seed)
        self.x, self.y = r.random(n) * W, r.random(n) * H
        self.s, self.ph = r.uniform(0.6, 1.4, n), r.random(n) * 6.28

    def draw(self, frame: np.ndarray, t: float):
        if not self.n:
            return
        ov = frame.copy()
        for i in range(self.n):
            s, ph = self.s[i], self.ph[i]
            if self.kind == "petals":
                x = (self.x[i] + 26 * t + 34 * np.sin(t * 1.3 + ph)) % W
                y = (self.y[i] + 44 * s * t) % H
                cv2.ellipse(ov, (int(x), int(y)), (int(10 * s), int(5 * s)), float(np.degrees(ph + t * 1.6)), 0, 360, (206, 186, 246), -1, cv2.LINE_AA)
            elif self.kind == "snow":
                x = (self.x[i] + 16 * np.sin(t * 0.8 + ph)) % W
                y = (self.y[i] + 58 * s * t) % H
                cv2.circle(ov, (int(x), int(y)), max(1, int(3 * s)), (255, 255, 255), -1, cv2.LINE_AA)
            elif self.kind == "coins":
                x = (self.x[i] + 20 * np.sin(t * 0.9 + ph)) % W
                y = (self.y[i] + 95 * s * t) % H
                rx = max(1.5, 9 * s * abs(np.cos(ph + t * 4.2)))
                cv2.ellipse(ov, (int(x), int(y)), (int(rx), int(9 * s)), 0, 0, 360, GOLD, -1, cv2.LINE_AA)
                cv2.ellipse(ov, (int(x), int(y)), (int(rx), int(9 * s)), 0, 0, 360, (30, 90, 140), 1, cv2.LINE_AA)
            elif self.kind == "fireflies":
                x = (self.x[i] + 34 * np.sin(t * 0.7 + ph)) % W
                y = (self.y[i] + 26 * np.cos(t * 0.9 + ph * 1.3)) % H
                br = 0.5 + 0.5 * np.sin(t * 2.4 + ph * 3)
                cv2.circle(ov, (int(x), int(y)), int(2 + 2 * br * s), (int(150 + 100 * br), 240, 255), -1, cv2.LINE_AA)
                cv2.circle(ov, (int(x), int(y)), int(7 + 5 * br), (110, 200, 240), 1, cv2.LINE_AA)
            elif self.kind == "lanterns":
                x = (self.x[i] + 22 * np.sin(t * 0.5 + ph)) % W
                y = (self.y[i] - 46 * s * t) % (H + 160) - 80
                r0 = int(16 * s + 6)
                cv2.circle(ov, (int(x), int(y)), int(r0 * 1.5), (150, 215, 250), -1, cv2.LINE_AA)
                cv2.ellipse(ov, (int(x), int(y)), (r0, int(r0 * 1.3)), 0, 0, 360, (56, 66, 222), -1, cv2.LINE_AA)
                cv2.ellipse(ov, (int(x), int(y)), (r0, int(r0 * 1.3)), 0, 0, 360, INK, 1, cv2.LINE_AA)
            elif self.kind == "leaves":
                x = (self.x[i] + 40 * t + 46 * np.sin(t * 1.1 + ph)) % W
                y = (self.y[i] + 38 * s * t + 14 * np.sin(t * 2 + ph)) % H
                colr = ((72, 150, 84), (52, 140, 200), (60, 170, 220))[i % 3]
                cv2.ellipse(ov, (int(x), int(y)), (int(11 * s), int(5 * s)), float(np.degrees(ph + t * 2.2)), 0, 360, colr, -1, cv2.LINE_AA)
            else:
                x = (self.x[i] - 120 * t) % W
                y = (self.y[i] + 900 * s * t) % H
                cv2.line(ov, (int(x), int(y)), (int(x - 15), int(y + 34 * s)), (214, 214, 214), 1, cv2.LINE_AA)
        a = {"petals": 0.92, "snow": 0.85, "rain": 0.45, "coins": 0.95, "fireflies": 0.85, "lanterns": 0.62, "leaves": 0.92}[self.kind]

        cv2.addWeighted(ov, a, frame, 1 - a, 0, frame)


def reveal_field(rng: np.random.Generator) -> np.ndarray:
    cy, cx = rng.uniform(0.3, 0.7) * H, rng.uniform(0.3, 0.7) * W
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt((Y - cy) ** 2 + (X - cx) ** 2)
    d /= d.max()
    n = cv2.resize(rng.random((H // 28 + 2, W // 28 + 2)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    n = (n - n.min()) / (n.max() - n.min() + 1e-6)
    return 0.55 * d + 0.45 * n


# ----------------------------------------------------------------------------
# 4b. STORY PROPS, DEPTH LAYERS AND EXTRA LIFE  (all drawn by code)
# ----------------------------------------------------------------------------
class Pen:
    """Draws with local coordinates: x right, y up is negative, (0,0) = prop centre/base, k = size factor."""

    def __init__(self, fr, cx, cy, k):
        self.fr, self.cx, self.cy, self.k = fr, cx, cy, k

    def p(self, x, y):
        return (int(round(self.cx + x * self.k)), int(round(self.cy + y * self.k)))

    def _w(self, w):
        return max(1, int(round(w * max(0.6, self.k))))

    def poly(self, pts, col, ol=2.6):
        a = np.array([self.p(*q) for q in pts], np.int32)
        cv2.fillPoly(self.fr, [a], col, cv2.LINE_AA)
        if ol:
            cv2.polylines(self.fr, [a], True, INK, self._w(ol), cv2.LINE_AA)

    def ell(self, c, ax, col, ol=2.6, ang=0.0, a0=0, a1=360):
        cc = self.p(*c)
        aa = (max(1, int(abs(ax[0]) * self.k)), max(1, int(abs(ax[1]) * self.k)))
        if col is not None:
            cv2.ellipse(self.fr, cc, aa, ang, a0, a1, col, -1, cv2.LINE_AA)
        if ol:
            cv2.ellipse(self.fr, cc, aa, ang, a0, a1, INK, self._w(ol), cv2.LINE_AA)

    def line(self, pts, col=INK, w=2.6):
        a = np.array([self.p(*q) for q in pts], np.int32)
        cv2.polylines(self.fr, [a], False, col, self._w(w), cv2.LINE_AA)


def _coin(p, x, y, rx, ry=None):
    ry = ry or rx
    p.ell((x, y), (max(1.5, rx), ry), GOLD, 2.2)
    if rx > 6:
        p.ell((x, y), (rx * 0.66, ry * 0.66), (96, 206, 244), 0)


def _rupee(p, x, y, s, col=INK, w=3.0):
    p.line([(x - 0.36 * s, y - 0.56 * s), (x + 0.38 * s, y - 0.56 * s)], col, w)
    p.line([(x - 0.36 * s, y - 0.38 * s), (x + 0.38 * s, y - 0.38 * s)], col, w)
    arc = [(x - 0.30 * s, y - 0.56 * s)] + [(x - 0.10 * s + 0.20 * s * np.cos(np.radians(a)), y - 0.38 * s + 0.18 * s * np.sin(np.radians(a))) for a in range(-90, 91, 30)] + [(x - 0.30 * s, y - 0.20 * s)]
    p.line(arc, col, w)
    p.line([(x - 0.30 * s, y - 0.20 * s), (x + 0.12 * s, y + 0.42 * s)], col, w)


def prop_coin_jar(p, t, u):
    p.poly([(-70, -200), (70, -200), (82, -170), (82, -12), (60, 0), (-60, 0), (-82, -12), (-82, -170)], (234, 240, 228), 2.6)
    lvl = 0.10 + 0.80 * u
    for r in range(int(lvl * 150 / 15)):
        for i, x in enumerate((-50, -17, 17, 50)):
            _coin(p, x + (7 if r % 2 else -3), -22 - r * 15, 15, 7)
    p.line([(-64, -172), (-64, -46)], (252, 252, 252), 3)
    p.poly([(-78, -216), (78, -216), (78, -198), (-78, -198)], (66, 76, 176), 2.4)
    cyc = (t % 1.7) / 1.7
    if cyc < 0.92:
        _coin(p, 0, -440 + 218 * cyc ** 1.5, 15 * max(0.15, abs(np.cos(t * 8))), 15)


def prop_coin_stack(p, t, u):
    n = 2 + int(8 * u)
    for i in range(n):
        y = -i * 14 - 6
        x = 2.5 * np.sin(i * 1.7 + t * 1.5) * (i / 9.0)
        p.poly([(x - 32, y), (x + 32, y), (x + 32, y + 14), (x - 32, y + 14)], (44, 150, 206), 1.8)
        p.ell((x, y), (32, 10), GOLD, 2.0)
    top = -n * 14 - 6
    _coin(p, 0, top - 34 - 6 * abs(np.sin(t * 3)), 17 * max(0.2, abs(np.cos(t * 4))), 17)


def prop_piggy_bank(p, t, u):
    pink, pink2 = (194, 176, 246), (170, 150, 232)
    cyc = (t % 2.0) / 2.0
    if cyc > 0.74 and cyc < 0.86:
        p.cy -= 6 * np.sin((cyc - 0.74) / 0.12 * np.pi)
    for x in (-58, -24, 34, 66):
        p.poly([(x - 13, -30), (x + 13, -30), (x + 11, 0), (x - 11, 0)], pink2, 2.2)
    p.line([(-92, -78), (-110, -92), (-104, -70), (-118, -66)], INK, 3.0)
    p.ell((0, -78), (96, 68), pink, 2.8)
    p.poly([(-34, -132), (-8, -168), (10, -128)], pink2, 2.4)
    p.ell((90, -70), (22, 27), pink2, 2.4)
    p.ell((97, -78), (3, 5), INK, 0)
    p.ell((97, -60), (3, 5), INK, 0)
    p.ell((52, -100), (6, 8), INK, 0)
    p.line([(-24, -142), (24, -142)], INK, 5.0)
    if cyc < 0.74:
        _coin(p, 0, -430 + (-146 + 430) * smooth(cyc / 0.74) ** 1.2, 15 * max(0.15, abs(np.cos(t * 9))), 15)


def prop_tea_stall(p, t, u):
    wood, red, cream = (62, 110, 170), (66, 66, 204), (214, 232, 242)
    for x in (-124, 124):
        p.poly([(x - 6, -270), (x + 6, -270), (x + 6, -90), (x - 6, -90)], (40, 70, 110), 2.0)
    p.poly([(-136, -92), (136, -92), (136, 0), (-136, 0)], wood, 2.8)
    p.line([(-136, -46), (136, -46)], (40, 70, 110), 2.0)
    for i in range(8):
        x0 = -140 + i * 35
        p.poly([(x0, -272), (x0 + 35, -272), (x0 + 41, -226), (x0 - 6, -226)], red if i % 2 == 0 else cream, 2.2)
    p.poly([(-60, -92), (-8, -92), (-14, -140), (-54, -140)], (150, 150, 160), 2.4)
    p.line([(-10, -126), (22, -148)], INK, 3.0)
    p.line([(-54, -134), (-72, -118), (-56, -102)], INK, 3.0)
    for x in (48, 80):
        p.poly([(x - 10, -92), (x + 10, -92), (x + 12, -128), (x - 12, -128)], (190, 220, 238), 2.0)
        p.poly([(x - 9, -92), (x + 9, -92), (x + 10, -114), (x - 10, -114)], (52, 100, 156), 0)
    for j in range(3):  # steam
        ph = t * 1.2 + j * 2.1
        pts = [(-34 + 10 * np.sin(ph + q * 0.9) + 8 * j, -146 - q * 22) for q in range(5)]
        p.line(pts, (236, 236, 236), 2.4)


def prop_shop(p, t, u):
    p.poly([(-144, -190), (144, -190), (144, 0), (-144, 0)], (204, 228, 242), 2.8)
    p.poly([(-170, -190), (170, -190), (132, -262), (-132, -262)], (72, 82, 176), 2.8)
    for x in range(-120, 121, 40):
        p.line([(x, -190), (x * 0.8, -262)], (50, 56, 130), 1.8)
    p.poly([(-104, -184), (104, -184), (104, -146), (-104, -146)], (74, 124, 62), 2.4)
    _money(p, 0, -150, 34, (214, 232, 242), 3.0)
    p.poly([(-36, -126), (36, -126), (36, 0), (-36, 0)], (46, 70, 108), 2.4)
    p.poly([(62, -130), (126, -130), (126, -52), (62, -52)], (232, 240, 244), 2.2)
    for r in range(2):
        for c in range(3):
            p.poly([(68 + c * 19, -124 + r * 36), (82 + c * 19, -124 + r * 36), (82 + c * 19, -104 + r * 36), (68 + c * 19, -104 + r * 36)],
                   [(60, 90, 220), (80, 180, 230), (200, 140, 70)][(r + c) % 3], 1.4)


def prop_wallet(p, t, u):
    brown = (54, 92, 150)
    d = 8 * np.sin(t * 3)
    for i in range(3):
        p.poly([(-44 + i * 22, -66 - 26 - d), (-20 + i * 22, -66 - 26 - d), (-20 + i * 22, -50), (-44 + i * 22, -50)], (96, 180, 110), 1.8)
    p.poly([(-62, -72), (62, -72), (62, 0), (-62, 0)], brown, 2.8)
    p.poly([(-62, -72), (62, -72), (62, -44), (-62, -44)], (44, 76, 126), 2.4)
    p.ell((40, -52), (9, 9), GOLD, 2.2)


def prop_phone(p, t, u):
    p.cy += 8 * np.sin(t * 1.6)
    p.poly([(-50, -92), (50, -92), (50, 92), (-50, 92)], (60, 56, 56), 3.0)
    p.poly([(-42, -78), (42, -78), (42, 78), (-42, 78)], (240, 226, 190), 1.6)
    _coin(p, 0, -30, 22)
    _money(p, 0, -30, 24, INK, 2.4)
    pulse = 1 + 0.12 * np.sin(t * 5)
    p.poly([(-34, 14), (34, 14), (34, 46 * pulse), (-34, 46 * pulse)], (110, 190, 120), 1.8)
    p.line([(-24, 30), (14, 30)], (255, 255, 255), 3.0)


def prop_calendar(p, t, u):
    p.poly([(-84, -92), (84, -92), (84, 92), (-84, 92)], (216, 234, 244), 2.8)
    p.poly([(-84, -92), (84, -92), (84, -52), (-84, -52)], (60, 60, 200), 2.6)
    for x in (-44, 44):
        p.ell((x, -92), (7, 11), (240, 240, 240), 2.2)
    idx = int(3 + u * 14) % 20
    for r in range(4):
        for c in range(5):
            x, y = -60 + c * 30, -26 + r * 30
            if r * 5 + c == idx:
                p.ell((x, y), (15 + 2 * np.sin(t * 6), 15 + 2 * np.sin(t * 6)), GOLD, 2.4)
            else:
                p.poly([(x - 8, y - 8), (x + 8, y - 8), (x + 8, y + 8), (x - 8, y + 8)], (190, 200, 210), 1.2)


def prop_sapling(p, t, u):
    green = (84, 176, 92)
    p.poly([(-52, -62), (52, -62), (38, 0), (-38, 0)], (80, 112, 192), 2.6)
    p.line([(-52, -62), (52, -62)], (60, 90, 150), 5.0)
    h = 24 + 190 * u
    sway = 9 * np.sin(t * 1.4)
    stem = [(sway * (q / 6.0) ** 2 * (h / 200.0), -62 - h * q / 6.0) for q in range(7)]
    p.line(stem, (50, 98, 64), 5.0)
    n = 1 + int(7 * u)
    for i in range(n):
        q = (i + 1) / (n + 1)
        sx, sy = stem[min(6, int(q * 6))]
        side = 1 if i % 2 == 0 else -1
        sz = 16 + 22 * min(1, 0.4 + u)
        p.ell((sx + side * sz * 0.8, sy - 4), (sz, sz * 0.5), green, 2.0, ang=-side * 28)
    tx, ty = stem[-1]
    p.ell((tx, ty - 10), (20, 26), green, 2.2, ang=sway)
    if u > 0.72:
        for side in (-1, 1):
            _coin(p, tx + side * 30, ty + 22 + 3 * np.sin(t * 2 + side), 11)


def prop_graph_up(p, t, u):
    p.poly([(-112, -88), (112, -88), (112, 88), (-112, 88)], (216, 234, 244), 2.8)
    p.line([(-90, 66), (-90, -66)], INK, 3.0)
    p.line([(-90, 66), (92, 66)], INK, 3.0)
    prog = min(1.0, 0.12 + 0.9 * u)
    pts = []
    for q in np.linspace(0, prog, 24):
        pts.append((-84 + 176 * q, 62 - 118 * (np.exp(3.0 * q) - 1) / (np.exp(3.0) - 1)))
    p.line(pts, (60, 60, 200), 4.0)
    _coin(p, pts[-1][0], pts[-1][1] - 2, 11 + 2 * np.sin(t * 6))


def prop_umbrella(p, t, u):
    p.line([(0, 0), (0, -172), (14, -184), (24, -174)], INK, 4.0)
    ang = np.radians(np.linspace(180, 360, 19))
    canopy = [(120 * np.cos(a), -170 + 74 * np.sin(a)) for a in ang]
    p.poly(canopy, (66, 66, 204), 2.8)
    for i in range(0, 18, 2):
        p.poly([(0, -170), canopy[i], canopy[i + 1]], (214, 232, 242), 0)
    p.line(canopy + [canopy[0]], INK, 2.8)
    for x in (-60, 0, 60):
        p.line([(0, -170), (x * 1.9, -170)], INK, 1.2)
    for j in range(9):  # rain that bounces off
        x = -150 + j * 38
        y = -330 + ((t * 420 + j * 71) % 330)
        if y < -200 + 0 or abs(x) > 130:
            p.line([(x, y), (x - 6, y + 26)], (190, 190, 190), 2.0)
    for i in range(5):
        _coin(p, -40 + i * 20, -8, 14, 8)


def prop_lantern(p, t, u):
    sw = 7 * np.sin(t * 1.3)
    p.cx += sw
    p.cy += 6 * np.sin(t * 1.9)
    ov = p.fr.copy()
    for rr, c in ((120, (120, 190, 250)), (86, (90, 170, 250))):
        cv2.circle(ov, p.p(0, 0), int(rr * p.k), c, -1, cv2.LINE_AA)
    cv2.addWeighted(ov, 0.22, p.fr, 0.78, 0, p.fr)
    p.line([(0, -140), (0, -62)], INK, 2.4)
    p.poly([(-26, -62), (26, -62), (22, -48), (-22, -48)], GOLD, 2.2)
    p.ell((0, 0), (48, 62), (56, 58, 214), 2.6)
    for r in (20, 38):
        p.ell((0, 0), (r, 62), None, 1.4)
    p.poly([(-26, 48), (26, 48), (22, 62), (-22, 62)], GOLD, 2.2)
    p.line([(0, 62), (0, 100)], (44, 150, 220), 3.0)
    p.ell((0, 104), (7, 12), (44, 150, 220), 1.6)


def prop_clock(p, t, u):
    p.ell((0, 0), (76, 76), (232, 240, 244), 4.0)
    for i in range(12):
        a = np.radians(i * 30)
        p.line([(62 * np.sin(a), -62 * np.cos(a)), (70 * np.sin(a), -70 * np.cos(a))], INK, 2.4)
    ang_m = t * 1.6 + u * 14
    ang_h = ang_m / 12
    p.line([(0, 0), (46 * np.sin(ang_m), -46 * np.cos(ang_m))], INK, 3.0)
    p.line([(0, 0), (32 * np.sin(ang_h), -32 * np.cos(ang_h))], (60, 60, 200), 5.0)
    p.ell((0, 0), (6, 6), INK, 0)


def prop_shield(p, t, u):
    k0 = p.k
    p.k = k0 * (1 + 0.05 * np.sin(t * 3))
    pts = [(0, -96), (74, -70), (70, 10), (0, 100), (-70, 10), (-74, -70)]
    p.poly(pts, (112, 66, 44), 3.0)
    p.poly([(0, -80), (60, -58), (57, 6), (0, 84), (-57, 6), (-60, -58)], (150, 100, 66), 2.0)
    p.line([(-30, 0), (-6, 28), (36, -30)], (232, 248, 252), 9.0)
    p.k = k0


def prop_rupee_sign(p, t, u):
    p.cy += 9 * np.sin(t * 2.0)
    p.ell((0, 0), (62, 62), GOLD, 3.4)
    p.ell((0, 0), (48, 48), (96, 206, 244), 2.0)
    _money(p, 0, 0, 58, INK, 5.0)
    for i in range(4):
        ph = t * 2.2 + i * 1.6
        s = max(0.0, np.sin(ph))
        ang = i * 1.57 + 0.6
        sx, sy = 84 * np.cos(ang), 84 * np.sin(ang)
        p.line([(sx - 11 * s, sy), (sx + 11 * s, sy)], (250, 250, 250), 3.0)
        p.line([(sx, sy - 11 * s), (sx, sy + 11 * s)], (250, 250, 250), 3.0)


def prop_house(p, t, u):
    p.poly([(-92, -112), (92, -112), (92, 0), (-92, 0)], (204, 228, 242), 2.8)
    p.poly([(-116, -112), (0, -196), (116, -112)], (72, 82, 176), 2.8)
    p.poly([(52, -178), (74, -178), (74, -140), (52, -152)], (120, 120, 130), 2.2)
    p.poly([(-26, -72), (26, -72), (26, 0), (-26, 0)], (46, 70, 108), 2.4)
    glow = 0.5 + 0.5 * np.sin(t * 2.4)
    p.poly([(-78, -92), (-44, -92), (-44, -52), (-78, -52)], (int(120 + 60 * glow), int(200 + 40 * glow), 250), 2.2)
    p.poly([(44, -92), (78, -92), (78, -52), (44, -52)], (int(120 + 60 * glow), int(200 + 40 * glow), 250), 2.2)


def _dollar(p, x, y, s, col=INK, w=3.0):
    up = [(x + 0.22 * s * np.cos(np.radians(a)), y - 0.22 * s + 0.21 * s * np.sin(np.radians(a))) for a in range(-30, -271, -30)]
    lo = [(x + 0.22 * s * np.cos(np.radians(a)), y + 0.20 * s + 0.21 * s * np.sin(np.radians(a))) for a in range(-90, 151, 30)]
    p.line(up + lo, col, w)
    p.line([(x, y - 0.54 * s), (x, y + 0.54 * s)], col, w)


def _money(p, x, y, s, col=INK, w=3.0):
    (_dollar if CFG.get("currency", "usd") == "usd" else _rupee)(p, x, y, s, col, w)


def _rot(pts, deg):
    a = np.radians(deg)
    c, s_ = np.cos(a), np.sin(a)
    return [(x * c - y * s_, x * s_ + y * c) for x, y in pts]


def prop_warning_sign(p, t, u):
    k0 = p.k
    p.k = k0 * (1 + 0.06 * np.sin(t * 6))
    flash = 0.5 + 0.5 * np.sin(t * 7)
    p.poly([(0, -96), (92, 66), (-92, 66)], (int(40 + 20 * flash), int(190 + 30 * flash), 250), 4.0)
    p.line([(0, -42), (0, 20)], INK, 11.0)
    p.ell((0, 44), (7, 7), INK, 0)
    p.k = k0


def prop_envelope(p, t, u):
    p.cy += 8 * np.sin(t * 1.7)
    p.poly([(-96, -62), (96, -62), (96, 62), (-96, 62)], (228, 238, 244), 3.0)
    p.line([(-96, -62), (0, 8), (96, -62)], INK, 2.8)
    p.line([(-96, 62), (-30, 6)], INK, 2.0)
    p.line([(96, 62), (30, 6)], INK, 2.0)
    pulse = 1 + 0.12 * np.sin(t * 6)
    p.ell((90, -60), (22 * pulse, 22 * pulse), (50, 50, 214), 2.6)
    p.line([(90, -70), (90, -56)], (255, 255, 255), 4.0)
    p.line([(0, 62), (0, 104)], INK, 2.6)  # phishing hook
    p.ell((9, 112), (11, 11), None, 3.0, 0.0, 100, 330)


def prop_credit_card(p, t, u):
    p.cy += 7 * np.sin(t * 1.5)
    deg = 7 * np.sin(t * 1.1)
    p.poly(_rot([(-98, -62), (98, -62), (98, 62), (-98, 62)], deg), (156, 96, 44), 3.0)
    p.poly(_rot([(-98, -40), (98, -40), (98, -16), (-98, -16)], deg), (50, 46, 46), 0)
    p.poly(_rot([(-76, 2), (-36, 2), (-36, 32), (-76, 32)], deg), GOLD, 2.2)
    for i in range(4):
        p.poly(_rot([(-76 + i * 44, 46), (-48 + i * 44, 46), (-48 + i * 44, 54), (-76 + i * 44, 54)], deg), (236, 236, 236), 0)


def prop_lock(p, t, u):
    k = 14 * (0.5 + 0.5 * np.sin(t * 1.6))
    p.line([(-30, -4), (-30, -44 - k), (30, -44 - k), (30, -4)], (190, 190, 196), 11.0)
    p.line([(-30, -4), (-30, -44 - k), (30, -44 - k), (30, -4)], INK, 3.0)
    p.poly([(-56, -8), (56, -8), (56, 76), (-56, 76)], GOLD, 3.2)
    p.ell((0, 28), (9, 9), INK, 0)
    p.line([(0, 30), (0, 54)], INK, 5.0)


def prop_magnifier(p, t, u):
    p.cx += 16 * np.sin(t * 1.8)
    p.cy += 9 * np.cos(t * 2.3)
    p.line([(34, 34), (92, 92)], (60, 90, 140), 15.0)
    p.line([(34, 34), (92, 92)], INK, 3.0)
    p.ell((0, 0), (54, 54), (244, 238, 214), 6.0)
    p.line([(-30, -22), (-16, -38)], (255, 255, 255), 5.0)


def prop_bank(p, t, u):
    stone = (214, 226, 232)
    p.poly([(-150, -20), (150, -20), (150, 0), (-150, 0)], (176, 188, 194), 2.8)
    for x in (-110, -55, 0, 55, 110):
        p.poly([(x - 14, -170), (x + 14, -170), (x + 14, -22), (x - 14, -22)], stone, 2.4)
    p.poly([(-160, -170), (160, -170), (160, -190), (-160, -190)], (176, 188, 194), 2.6)
    p.poly([(-160, -190), (0, -270), (160, -190)], stone, 3.0)
    p.ell((0, -218), (24, 24), GOLD, 2.6)
    _money(p, 0, -218, 30, INK, 2.6)


def prop_graph_down(p, t, u):
    p.poly([(-112, -88), (112, -88), (112, 88), (-112, 88)], (216, 234, 244), 2.8)
    p.line([(-90, 66), (-90, -66)], INK, 3.0)
    p.line([(-90, 66), (92, 66)], INK, 3.0)
    prog = min(1.0, 0.12 + 0.9 * u)
    pts = [(-84 + 176 * q, -52 + 108 * q ** 2.2) for q in np.linspace(0, prog, 24)]
    p.line(pts, (50, 50, 210), 4.0)
    p.ell(pts[-1], (9 + 2 * np.sin(t * 7), 9 + 2 * np.sin(t * 7)), (50, 50, 210), 2.0)


PROPS = {
    "coin_jar": (prop_coin_jar, True, 1.0), "coin_stack": (prop_coin_stack, True, 1.0), "piggy_bank": (prop_piggy_bank, True, 1.0),
    "tea_stall": (prop_tea_stall, True, 1.05), "shop": (prop_shop, True, 1.0), "wallet": (prop_wallet, True, 1.0),
    "sapling": (prop_sapling, True, 1.0), "umbrella": (prop_umbrella, True, 1.0), "house": (prop_house, True, 1.0),
    "phone": (prop_phone, False, 1.0), "calendar": (prop_calendar, False, 1.0), "graph_up": (prop_graph_up, False, 1.0),
    "lantern": (prop_lantern, False, 1.0), "clock": (prop_clock, False, 1.0), "shield": (prop_shield, False, 1.0),
    "money_coin": (prop_rupee_sign, False, 1.0), "rupee_sign": (prop_rupee_sign, False, 1.0),
    "warning_sign": (prop_warning_sign, False, 1.0), "envelope": (prop_envelope, False, 1.0), "credit_card": (prop_credit_card, False, 1.0),
    "lock": (prop_lock, False, 1.0), "magnifier": (prop_magnifier, False, 1.0), "graph_down": (prop_graph_down, False, 1.0),
    "bank": (prop_bank, True, 1.0),
}
PROP_KINDS = [k for k in PROPS if k != "rupee_sign"]


def _ease_back(x):
    x = min(max(x, 0.0), 1.0)
    c1 = 1.70158
    return 1 + (c1 + 1) * (x - 1) ** 3 + c1 * (x - 1) ** 2


def draw_prop(frame, name, cx, cy, size, t, u, delay):
    fn, ground, mult = PROPS[name]
    e = _ease_back((t - delay) / 0.6)
    if e <= 0.02:
        return
    k = size * mult * e * (H / 1280.0)
    ground_shadow(frame, cx, cy, 170 * k) if ground else None
    fn(Pen(frame, cx, cy, k), t, u)


def layout_props(sc, hero_x, comp_x):
    """Return [(name, cx, cy, size, delay, is_ground)] so props sit where the characters are not."""
    names = [n for n in sc.get("props", []) if n in PROPS]
    ground = [n for n in names if PROPS[n][1]]
    floating = [n for n in names if not PROPS[n][1]]
    free = 0.5 if comp_x is not None else (0.74 if hero_x < 0.55 else 0.26)
    out = []
    if comp_x is not None:
        ground = ground[:1]
        slots = [(0.5, 0.925, 0.82)]
    else:
        slots = [(free, 0.925, 1.30), (free + (0.20 if free > 0.5 else -0.20), 0.89, 0.8)]
    for i, n in enumerate(ground[: len(slots)]):
        x, y, s = slots[i]
        if n in ("tea_stall", "shop", "bank"):
            s *= 0.62 if comp_x is not None else 0.8
        out.append((n, W * x, H * y, s, 0.25 + 0.3 * i, True))
    fl_slots = [(free, 0.37), (0.5 + (0.5 - free) * 0.6, 0.30)] if len(floating) > 1 else [(0.5 if comp_x is not None else free, 0.36)]
    for i, n in enumerate(floating[:2]):
        x, y = fl_slots[i]
        out.append((n, W * x, H * y, 0.78 if len(floating) > 1 else 0.9, 0.4 + 0.3 * i, False))
    return out


# ---- foreground depth layers (big, dark, slightly blurred, moving faster than the background) ----
def make_foreground(kind: str, seed: int):
    r = np.random.default_rng(seed)
    FW = int(W * 1.3)
    img = np.zeros((H, FW, 4), np.uint8)
    dark = (40, 38, 36, 255)
    if kind == "bamboo":
        for side in (0, 1):
            for j in range(2):
                x = int(FW * 0.035 + j * 46 + r.integers(-8, 8)) if side == 0 else int(FW * 0.965 - j * 46 + r.integers(-8, 8))
                w = int(r.integers(20, 32))
                cv2.rectangle(img, (x - w // 2, -10), (x + w // 2, H + 10), dark, -1, cv2.LINE_AA)
                for yy in range(int(r.integers(60, 200)), H, int(r.integers(190, 250))):
                    cv2.rectangle(img, (x - w // 2 - 3, yy), (x + w // 2 + 3, yy + 7), (70, 66, 62, 255), -1, cv2.LINE_AA)
                    for sgn in (-1, 1):
                        L = int(r.integers(90, 150))
                        tip = (x + sgn * L * (1.0 if side == 0 else -1.0), yy - int(r.integers(10, 50)))
                        pts = np.array([(x, yy), (x + sgn * L * 0.5 * (1.0 if side == 0 else -1.0), yy - 22), tip, (x + sgn * L * 0.5 * (1.0 if side == 0 else -1.0), yy + 2)], np.int32)
                        cv2.fillPoly(img, [pts], (54, 70, 50, 255), cv2.LINE_AA)
    elif kind == "branch":
        pts = np.array([(FW + 20, -20), (int(FW * 0.88), 90), (int(FW * 0.76), 150), (int(FW * 0.64), 250), (int(FW * 0.56), 270)], np.int32)
        cv2.polylines(img, [pts], False, dark, 16, cv2.LINE_AA)
        for _ in range(7):
            q = pts[int(r.integers(1, 4))]
            e = (int(q[0] - r.integers(40, 150)), int(q[1] + r.integers(-60, 110)))
            cv2.line(img, tuple(q), e, dark, 6, cv2.LINE_AA)
            for _ in range(5):
                bx, by = int(e[0] + r.integers(-34, 34)), int(e[1] + r.integers(-34, 34))
                for a in range(0, 360, 72):
                    cv2.circle(img, (int(bx + 9 * np.cos(np.radians(a))), int(by + 9 * np.sin(np.radians(a)))), 8, (196, 184, 246, 255), -1, cv2.LINE_AA)
                cv2.circle(img, (bx, by), 4, (60, 170, 230, 255), -1, cv2.LINE_AA)
    elif kind == "grass":
        for _ in range(150):
            x = int(r.integers(0, FW))
            hgt = int(r.integers(60, 200))
            bend = int(r.integers(-40, 40))
            cv2.polylines(img, [np.array([(x, H + 5), (x + bend // 2, H - hgt // 2), (x + bend, H - hgt)], np.int32)], False, (46, 62, 44, 255), int(r.integers(3, 7)), cv2.LINE_AA)
    elif kind == "lanterns":
        cv2.polylines(img, [np.array([(-10, 40), (FW // 2, 120), (FW + 10, 30)], np.int32)], False, dark, 4, cv2.LINE_AA)
        for i in range(4):
            x = int(FW * (0.15 + 0.23 * i))
            y = int(40 + 80 * (1 - abs(x / FW - 0.5) * 2) + 38)
            cv2.line(img, (x, y), (x, y + 44), dark, 3, cv2.LINE_AA)
            cv2.ellipse(img, (x, y + 90), (34, 46), 0, 0, 360, (54, 56, 214, 255), -1, cv2.LINE_AA)
            cv2.ellipse(img, (x, y + 90), (34, 46), 0, 0, 360, dark, 3, cv2.LINE_AA)
            cv2.rectangle(img, (x - 17, y + 40), (x + 17, y + 48), (60, 176, 232, 255), -1)
    if kind != "none":
        img = cv2.GaussianBlur(img, (0, 0), 2.4)
    col = np.ascontiguousarray(img[..., :3])
    a = img[..., 3]
    return col, np.ascontiguousarray(cv2.merge([a, a, a]))


def apply_foreground(frame, fg, u, t, direction):
    col, a3 = fg
    FW = col.shape[1]
    off = (FW - W) * (0.5 + direction * (u - 0.5) * 0.9) + 8 * np.sin(t * 0.8)
    o = int(np.clip(off, 0, FW - W))
    c, m = col[:, o : o + W], a3[:, o : o + W]
    return cv2.add(cv2.multiply(frame, cv2.bitwise_not(m), scale=1 / 255.0), c)


def make_rays():
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    ray = np.zeros((H, W), np.float32)
    for i, (x0, wd, amp) in enumerate(((0.15, 0.10, 1.0), (0.42, 0.07, 0.7), (0.70, 0.12, 0.9))):
        d = (X + Y * 0.42) / W - x0 - 0.2
        ray += amp * np.exp(-(d / wd) ** 2) * (1 - Y / H * 0.8)
    ray = cv2.GaussianBlur(np.clip(ray, 0, 1), (0, 0), 14)
    img = np.stack([ray * 0.55, ray * 0.80, ray * 1.0], axis=2)
    return (img * 255).astype(np.uint8)


def draw_birds(frame, t, seed):
    r = np.random.default_rng(seed)
    for i in range(5):
        sp = 0.045 + 0.01 * r.random()
        x = W * (1.25 * ((t * sp + i * 0.065 + r.random() * 0.2) % 1.0) - 0.12)
        y = H * (0.17 + 0.035 * i) + 12 * np.sin(t * 1.3 + i)
        w = 11 + 7 * np.sin(t * 7 + i * 1.9)
        cv2.polylines(frame, [np.array([(x - 16, y - w * 0.3), (x - 7, y - w), (x, y), (x + 7, y - w), (x + 16, y - w * 0.3)], np.int32)], False, (46, 44, 44), 2, cv2.LINE_AA)


CROWD_STYLES = ["grandma", "uncle", "friend", "banker", "p1", "p2"]
_CROWD_CACHE: dict = {}


def _crowd_sprite(name: str, phase: int):
    key = (name, phase)
    if key not in _CROWD_CACHE:
        a = 2 * np.pi * phase / 8
        sp = draw_person(STYLES[name], "neutral", 0, False, 8.0, False, False, 3 * np.sin(a), 0, 0, 15 * np.sin(a), (0, 0))
        col, msk = sp.finish(H * 0.20 / SPRITE_H, False)
        a3 = cv2.merge([msk, msk, msk]).astype(np.float32) / 255.0  # sprite colour is pre-multiplied by its mask
        col = np.clip(col.astype(np.float32) * 0.78 + np.array((206, 222, 228), np.float32) * 0.22 * a3, 0, 255).astype(np.uint8)  # distance haze
        _CROWD_CACHE[key] = (col, msk, cv2.flip(col, 1), cv2.flip(msk, 1))
    return _CROWD_CACHE[key]


class Crowd:
    """A few tiny people strolling along the far street: more life and a sense of place."""

    def __init__(self, seed: int, n: int = 4):
        r = random.Random(seed)
        self.w = []
        for i, nm in enumerate(r.sample(CROWD_STYLES, n)):
            self.w.append(dict(name=nm, x0=r.uniform(0, W + 240), v=r.choice([-1, 1]) * r.uniform(24, 44), y=H * (0.795 + 0.011 * i), ph=r.random() * 8))

    def draw(self, frame, t):
        for w in self.w:
            x = (w["x0"] + w["v"] * t) % (W + 240) - 120
            phase = int((t * 5.2 + w["ph"]) % 8)
            col, msk, fc, fm = _crowd_sprite(w["name"], phase)
            if w["v"] < 0:
                col, msk = fc, fm
            paste_sprite(frame, col, msk, x, w["y"] - 2.5 * abs(np.sin(t * 5.2 * np.pi / 8 * 2 + w["ph"])))


def make_badge(text: str, lang: str):
    font = font_for(lang, 38)
    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    tw = int(probe.textlength(text, font=font))
    bw, bh = tw + 92, 70
    img = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, bw - 1, bh - 1), radius=16, fill=(196, 36, 44, 242))
    d.ellipse((14, 14, 54, 54), fill=(255, 255, 255, 255))
    d.rectangle((32, 20, 36, 38), fill=(196, 36, 44, 255))
    d.ellipse((31, 42, 37, 48), fill=(196, 36, 44, 255))
    d.text((66, 14), text, font=font, fill=(255, 255, 255, 255))
    arr = np.asarray(img).astype(np.float32) / 255.0
    return {"rgb": arr[..., 2::-1].copy(), "a": arr[..., 3:4].copy(), "w": bw, "h": bh}


BADGES = {"scam": "SCAM ALERT", "warning": "WARNING", "news": "MONEY NEWS", "secret": "NOBODY TELLS YOU THIS"}


def make_danger_vig():
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    v = np.clip((((X - W / 2) / (W / 2)) ** 2 + ((Y - H / 2) / (H / 2)) ** 2) ** 1.1 - 0.35, 0, 1)
    return np.stack([v * 0.0, v * 0.1, v * 1.0], axis=2).__mul__(190).astype(np.uint8)


def normalize_scene(sc: dict) -> dict:
    if sc.get("companion") not in COMPANIONS:
        sc["companion"] = "none"
    props = [x for x in (sc.get("props") or []) if x in PROPS][:4]
    scene_text = (sc.get("stock_query", "") + " " + " ".join(sc.get("keywords", [])) + " " + sc.get("caption", "") + " " + sc.get("narration", "")).lower()
    if any(k in scene_text for k in ("scam", "fraud", "identity", "phishing", "security", "bank")):
        defaults = ["phone", "warning_sign", "credit_card", "lock", "magnifier"]
    elif any(k in scene_text for k in ("ipo", "prospectus", "listing", "stock", "market", "trading", "share", "earnings")):
        defaults = ["graph_up", "graph_down", "magnifier", "calendar", "bank"]
    else:
        defaults = ["wallet", "calendar", "money_coin", "coin_jar", "magnifier"]
    for name in defaults:
        if len(props) >= 2:
            break
        if name in PROPS and name not in props:
            props.append(name)
    sc["props"] = props[:4]
    sc["crowd"] = bool(sc.get("crowd"))
    if sc.get("music") not in MUSIC_MOODS:
        sc["music"] = {"worried": "tense", "surprised": "tense", "scared": "tense", "shocked": "tense", "angry": "tense", "suspicious": "mystery", "thinking": "mystery", "sad": "sad", "happy": "hopeful", "laughing": "upbeat"}.get(sc.get("emotion"), "calm")
    if sc["companion"] != "none":
        if sc["position"] == "center":
            sc["position"] = "left"
        if sc["action"] == "walk":
            sc["action"] = "stand"
    return sc


def start_ffmpeg(audio: Path, out: Path, total: float):
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(audio),
        "-map", "0:v", "-map", "1:a",
        "-vf", f"scale={R['out_width']}:{R['out_height']}:flags=lanczos,fps={R['out_fps']}",
        "-c:v", "libx264", "-preset", R["preset"], "-crf", str(R["crf"]), "-maxrate", "4M", "-bufsize", "8M", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k", "-ar", "44100",
        "-t", f"{total:.3f}", "-movflags", "+faststart", str(out),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def render(story: dict, lang: str, bgs: list, bounds: list, total: float, audio: Path, out_mp4: Path, thumb: Path, seed: int, voice_wav: Path):
    proc = start_ffmpeg(audio, out_mp4, total)

    rng = np.random.default_rng(seed)
    tex = paper_texture(W, H, 3)
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    vig = 1.0 - 0.22 * (((X - W / 2) / (W / 2)) ** 2 + ((Y - H / 2) / (H / 2)) ** 2) ** 1.2
    base_tex = (tex * vig[..., None]).astype(np.float32)
    combos = []  # paper texture + vignette + a little film grain, pre-multiplied once (uint8)
    for _ in range(4):
        g = 1 + cv2.GaussianBlur(rng.normal(0, 0.018, (H, W)).astype(np.float32), (0, 0), 0.8)
        c = np.clip(base_tex * g[..., None] * 1.02, 0, 1)
        combos.append(np.ascontiguousarray(np.repeat((c * 255).astype(np.uint8), 3, axis=2)))
    mist = Mist(seed)
    rays = make_rays()
    dvig = make_danger_vig()
    badge = make_badge(BADGES.get(story.get("story_type", ""), ""), lang) if story.get("story_type") in BADGES else None
    fg_kinds = ["bamboo", "branch", "grass", "lanterns"]
    prev = (np.ones((H, W, 3), np.float32) * PAPER * 255).astype(np.uint8)
    total_frames = int(round(total * FPS))
    mouth = mouth_levels(voice_wav, total_frames)
    blink_frames: set[int] = set()
    rb, bf = random.Random(seed), int(FPS * 2.0)
    while bf < total_frames:
        blink_frames.update({bf, bf + 1})
        bf += int(FPS * rb.uniform(2.5, 5.0))
    written = 0
    thumb_done = False
    t_start = time.time()

    for si, sc in enumerate(story["scenes"]):
        f0 = int(round(bounds[si][0] * FPS))
        f1 = total_frames if si == len(story["scenes"]) - 1 else int(round(bounds[si][1] * FPS))
        nf = max(1, f1 - f0)
        dur = nf / FPS
        cap = make_caption(sc["caption"], lang)
        parts = Particles(sc["effect"], seed + si)
        field = reveal_field(rng)
        comp = sc.get("companion", "none")
        hero_x = {"left": 0.30, "center": 0.50, "right": 0.70}[sc["position"]]
        comp_x = (0.74 if hero_x < 0.5 else 0.26) if comp != "none" else None
        props = layout_props(sc, hero_x, comp_x)
        fg = make_foreground(fg_kinds[(si + seed) % len(fg_kinds)], seed + si * 17)
        fg_dir = 1 if si % 2 == 0 else -1
        bg = cv2.GaussianBlur(bgs[si], (0, 0), 1.3)  # soft focus: the world sits behind the cast
        birds = si % 2 == 0 and sc["effect"] in ("mist", "none", "petals", "leaves") and not sc.get("crowd")
        crowd = Crowd(seed + si * 7) if sc.get("crowd") else None
        danger = comp == "scammer" or sc["emotion"] in ("worried", "scared", "shocked", "angry")
        rev_frames = max(2, min(int(1.1 * FPS), nf // 2))
        last = prev
        for k in range(nf):
            t = k / FPS
            u = k / max(1, nf - 1)
            cur = camera_frame(bg, sc["camera"], u, t)
            cur = cv2.add(cur, cv2.convertScaleAbs(rays, alpha=0.20 + 0.14 * np.sin(t * 0.55 + si)))  # soft light shafts
            if danger:  # darker, tenser world behind the cast
                cur = cv2.convertScaleAbs(cur, alpha=0.80, beta=-6)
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
            if k < rev_frames:  # ink-bleed paint-in over the previous scene
                p = (k + 1) / rev_frames
                m = np.clip((p * 1.35 - field) / 0.30, 0, 1)[..., None]
                fr = last.astype(np.float32) * (1 - m) + fr * m
                fr *= 1 - 0.28 * 4 * m * (1 - m)
            out_u8 = np.clip(fr, 0, 255).astype(np.uint8)
            if k == nf - 1:
                prev = out_u8.copy()
            # caption with fade + animated brush line
            if cap is not None:
                a_in = smooth((t - 0.45) / 0.5)
                a_out = smooth((dur - t) / 0.4)
                fa = min(a_in, a_out)
                if fa > 0.01:
                    x, y, cw, ch = cap["x"], cap["y"], cap["w"], cap["h"]
                    roi = out_u8[y : y + ch, x : x + cw].astype(np.float32)
                    al = cap["a"] * fa
                    out_u8[y : y + ch, x : x + cw] = np.clip(roi * (1 - al) + cap["rgb"] * 255 * al, 0, 255).astype(np.uint8)
                    grow = smooth((t - 0.6) / 0.7) * fa
                    if grow > 0.02:
                        ly = y + ch + 16
                        half = int(cw * 0.5 * grow)
                        cv2.line(out_u8, (W // 2 - half, ly), (W // 2 + half, ly), VERMILION, 4, cv2.LINE_AA)
            if badge is not None and si == 0 and t < 3.8:  # SCAM ALERT / MONEY NEWS tag, first seconds only
                ba = smooth(t / 0.25) * smooth((3.8 - t) / 0.4)
                bx, by = 36, int(H * 0.045)
                roi = out_u8[by : by + badge["h"], bx : bx + badge["w"]].astype(np.float32)
                al = badge["a"] * ba
                out_u8[by : by + badge["h"], bx : bx + badge["w"]] = np.clip(roi * (1 - al) + badge["rgb"] * 255 * al, 0, 255).astype(np.uint8)
            if comp == "scammer":
                out_u8 = cv2.add(out_u8, cv2.convertScaleAbs(dvig, alpha=0.35 + 0.30 * np.sin(t * 5)))
            final = cv2.multiply(out_u8, combos[written % 4], scale=1 / 255.0)
            if not thumb_done and si == min(1, len(story["scenes"]) - 1) and k >= nf * 0.6:
                cv2.imwrite(str(thumb), cv2.resize(final, (R["out_width"], R["out_height"]), interpolation=cv2.INTER_CUBIC), [cv2.IMWRITE_JPEG_QUALITY, 90])
                thumb_done = True
            proc.stdin.write(final.tobytes())
            written += 1
    # pad if rounding left us short
    while written < total_frames:
        proc.stdin.write(final.tobytes())
        written += 1
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with code {rc}")
    log(f"  rendered {written} frames in {time.time() - t_start:.1f}s")


# ----------------------------------------------------------------------------
# 5. YOUTUBE
# ----------------------------------------------------------------------------
def upload_youtube(video: Path, story: dict, lang: str, credits: list[str], privacy: str, thumb: Path | None = None):
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    creds = Credentials(
        None,
        refresh_token=env("YOUTUBE_REFRESH_TOKEN", "YT_REFRESH_TOKEN"),
        client_id=env("YOUTUBE_CLIENT_ID", "YT_CLIENT_ID"),
        client_secret=env("YOUTUBE_CLIENT_SECRET", "YT_CLIENT_SECRET"),
        token_uri="https://oauth2.googleapis.com/token",
        scopes=["https://www.googleapis.com/auth/youtube.upload"],
    )
    yt = build("youtube", "v3", credentials=creds, cache_discovery=False)
    yc = CFG["youtube"]
    tags = []
    for t in story["tags"] + yc["extra_tags"]:  # YouTube allows about 500 characters of tags in total
        t = str(t).strip()
        if t and t.lower() not in [x.lower() for x in tags] and sum(len(x) + 1 for x in tags) + len(t) < 480:
            tags.append(t)
    hashtags = " ".join("#" + re.sub(r"\W+", "", t.title()) for t in (yc["hashtags"] if yc.get("hashtags") else tags[:3])[:5])
    desc = story["description"].strip()
    if story.get("sources"):
        desc += "\n\nSources:\n" + "\n".join(f"- {x['publisher']}: {x['title']}" + (f" {x['url']}" if x.get("url") else "") for x in story["sources"][:4])
    desc += "\n\n" + hashtags
    if credits:
        desc += "\n\nImage credits:\n" + "\n".join(credits)
    desc += "\n\nEducational content only, not financial, legal or tax advice. Story, images and voice created with AI. Characters and examples are fictional."
    title = story["title"][:100]
    body = {
        "snippet": {
            "title": title,
            "description": desc[:4900],
            "tags": tags,
            "categoryId": yc["category_id"],
            "defaultLanguage": lang,
            "defaultAudioLanguage": lang,
        },
        "status": {
            "privacyStatus": privacy,
            "selfDeclaredMadeForKids": bool(yc["made_for_kids"]),
            "containsSyntheticMedia": bool(yc["contains_synthetic_media"]),
        },
    }
    media = MediaFileUpload(str(video), mimetype="video/mp4", resumable=True, chunksize=8 * 1024 * 1024)
    req = yt.videos().insert(part="snippet,status", body=body, media_body=media)
    resp = None
    while resp is None:
        status, resp = req.next_chunk(num_retries=5)
        if status:
            log(f"  upload {int(status.progress() * 100)}%")
    log(f"  uploaded: https://youtu.be/{resp['id']}  (privacy: {privacy})")
    
    if thumb is not None:
        try:
            import time

            thumb_path = Path(thumb)
            video_id = resp["id"]

            if not thumb_path.is_file():
                log(f"  thumbnail file missing: {thumb_path}")
            else:
                log("  waiting for YouTube video processing...")

                processing_status = None

                for attempt in range(60):
                    check = yt.videos().list(
                        part="processingDetails",
                        id=video_id
                    ).execute()

                    items = check.get("items", [])

                    if not items:
                        raise RuntimeError("Uploaded video not found")

                    processing_status = items[0].get(
                        "processingDetails", {}
                    ).get("processingStatus")

                    log(f"  video processing: {processing_status}")

                    if processing_status == "succeeded":
                        break

                    if processing_status in ("failed", "terminated"):
                        raise RuntimeError(
                            f"Video processing ended: {processing_status}"
                        )

                    time.sleep(10)

                if processing_status != "succeeded":
                    log("  thumbnail skipped: processing timeout")
                else:
                    mime_type = (
                        "image/png"
                        if thumb_path.suffix.lower() == ".png"
                        else "image/jpeg"
                    )

                    result = yt.thumbnails().set(
                        videoId=video_id,
                        media_body=MediaFileUpload(
                            str(thumb_path),
                            mimetype=mime_type
                        )
                    ).execute()

                    log("  SUCCESS: YouTube thumbnail uploaded!")
                    log(f"  thumbnail response: {result}")

        except Exception as e:
            log(f"  THUMBNAIL ERROR: {str(e)[:300]}")



# ----------------------------------------------------------------------------
# 6. DEMO MATERIAL (no API keys needed)
# ----------------------------------------------------------------------------
DEMO = {
    "en": {
        "title": "The Text That Emptied Maya's Account",
        "description": "A tiny demo story rendered without any API.",
        "tags": ["demo"],
        "scenes": [
            ("Maya lost four thousand dollars in eleven minutes.", "$4,000 gone in 11 minutes", "zoom_in", "rain", "surprised", "point", "stand", "left"),
            ("It began with one text. Your bank account has been locked. Tap here.", "One text. One link.", "drift_left", "fireflies", "worried", "none", "stand", "right"),
            ("The page looked perfect. Same colors. Same logo. Even the same fonts.", "It looked perfect", "pan_up", "mist", "worried", "open", "stand", "left"),
            ("Then a calm voice called. Same bank, same urgency. Do it now, or lose everything.", "Then the phone rang", "drift_right", "rain", "worried", "point", "stand", "left"),
            ("The trick is not technology. It is panic. Fear makes smart people hurry.", "The real weapon: panic", "zoom_out", "snow", "determined", "open", "stand", "right"),
            ("According to the FTC, scammers love urgency. A real bank never rushes you.", "Real banks never rush you", "pan_down", "leaves", "neutral", "open", "stand", "left"),
            ("So here is the rule. Hang up. Call the number on the back of your card.", "Hang up. Call back.", "drift_left", "mist", "determined", "coin", "stand", "right"),
            ("Would you have caught it? Follow for tomorrow's money trap.", "Would you catch it?", "zoom_in", "coins", "happy", "open", "stand", "left"),
        ],
    },
    "hi": {
        "title": "गुल्लक का राज़",
        "description": "बिना किसी API के बना छोटा डेमो।",
        "tags": ["demo"],
        "scenes": [
            ("नमस्ते, मैं हारू हूँ। आज मैं आपको गुल्लक का राज़ बताता हूँ।", "गुल्लक का राज़", "zoom_in", "mist", "happy", "open", "stand", "left"),
            ("ज़्यादातर लोग महीने के अंत में बचा हुआ पैसा बचाते हैं।", "बचा हुआ पैसा?", "drift_left", "petals", "worried", "none", "stand", "right"),
            ("पर अक्सर कुछ बचता ही नहीं। इसलिए मैं उल्टा करता हूँ।", "कुछ बचता ही नहीं", "pan_up", "rain", "surprised", "point", "stand", "left"),
            ("सैलरी आते ही मैं सबसे पहले गुल्लक में एक सिक्का डालता हूँ।", "पहले खुद को दें", "drift_right", "mist", "determined", "coin", "walk", "left"),
            ("हर महीने के छोटे सिक्के उम्मीद से जल्दी बढ़ते हैं।", "छोटे कदम, बड़ा फ़र्क", "zoom_out", "snow", "happy", "open", "stand", "right"),
            ("पहले बचाइए, फिर खर्च कीजिए। इस महीने आज़माइए।", "पहले बचत, फिर खर्च", "pan_down", "petals", "happy", "coin", "stand", "left"),
        ],
    },
}


DEMO_EXTRA = {  # companion, props, action override, effect, crowd
    "en": [
        ("none", ["warning_sign", "phone"], None, "rain", False),
        ("friend", ["envelope"], None, "fireflies", True),
        ("none", ["credit_card", "magnifier"], None, "mist", False),
        ("scammer", ["clock"], None, "rain", False),
        ("none", ["clock", "lock"], None, "snow", False),
        ("banker", ["bank"], None, "leaves", True),
        ("grandma", ["lock", "shield"], None, "mist", False),
        ("friend", ["magnifier", "money_coin"], "jump", "coins", False),
    ],
    "hi": [
        ("none", ["coin_jar"], None, "fireflies", False),
        ("grandma", ["wallet", "calendar"], None, "leaves", False),
        ("none", ["clock", "phone"], None, "rain", False),
        ("uncle", ["tea_stall", "lantern"], None, "lanterns", False),
        ("friend", ["sapling", "graph_up"], None, "coins", False),
        ("grandma", ["piggy_bank", "money_coin"], "jump", "petals", False),
    ],
}


DEMO_ACT = [("shocked", "cheek"), ("worried", "none"), ("suspicious", "open"), ("scared", "stop"), ("thinking", "think"), ("determined", "open"), ("determined", "point"), ("laughing", "cheer")]
DEMO_MUSIC = [("tense", ["gong"]), ("tense", []), ("mystery", ["tick"]), ("tense", ["heartbeat", "taiko"]), ("mystery", []), ("calm", ["bell"]), ("hopeful", []), ("triumphant", ["coin"])]


def demo_story(lang: str) -> dict:
    story = _demo_story(lang)
    for sc, (cp, pr, act, eff, cr) in zip(story["scenes"], DEMO_EXTRA[lang]):
        sc["companion"], sc["props"], sc["effect"], sc["crowd"] = cp, pr, eff, cr
        if act:
            sc["action"] = act
        normalize_scene(sc)
    if lang == "en":
        for sc, (emo, ges), (mood, fx) in zip(story["scenes"], DEMO_ACT, DEMO_MUSIC):
            sc["emotion"], sc["gesture"], sc["music"], sc["sfx"] = emo, ges, mood, fx
    story["story_type"] = "scam" if lang == "en" else "secret"
    story["sources"] = []
    return story


def _demo_story(lang: str) -> dict:
    d = DEMO[lang]
    return {

        "title": d["title"], "description": d["description"], "tags": d["tags"],
        "scenes": [
            {"narration": n, "caption": c, "image_prompt": "", "stock_query": "", "keywords": [], "camera": cam, "effect": eff,
             "emotion": emo, "gesture": ges, "action": act, "position": pos}
            for n, c, cam, eff, emo, ges, act, pos in d["scenes"]
        ],
    }


def demo_voice(story: dict, out_wav: Path, sr=24000):
    """Speech-like synthetic audio (NOT a real voice) so timing code can be tested offline."""
    rng = np.random.default_rng(1)
    chunks = []
    for s in story["scenes"]:
        dur = max(1.5, len(s["narration"]) / 15.0)
        t = np.arange(int(dur * sr)) / sr
        env = (0.5 + 0.5 * np.sin(2 * np.pi * 4.2 * t + rng.random() * 6)) ** 1.5
        f0 = 130 + 25 * np.sin(2 * np.pi * 0.7 * t)
        ph = 2 * np.pi * np.cumsum(f0) / sr
        sig = sum(np.sin(ph * h) / h for h in range(1, 6)) * env * 0.25
        chunks += [sig.astype(np.float32), np.zeros(int(0.7 * sr), np.float32)]
    write_wav(out_wav, np.concatenate(chunks), sr)


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="offline test: sample story, synthetic audio, procedural art")
    ap.add_argument("--lang", choices=list(LANG_NAME), help="force a language")
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--privacy", choices=["private", "unlisted", "public"], help="override YouTube privacy")
    args = ap.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    state = json.loads(STATE_FILE.read_text(encoding="utf-8")) if STATE_FILE.exists() else {"episode": 0, "titles": []}
    ep = int(state["episode"])
    langs = CFG["languages"]
    lang = args.lang or langs[ep % len(langs)]
    tag = f"demo_{lang}" if args.demo else f"episode_{ep + 1:03d}"
    log(f"== {tag}  language={lang}")

    have_gemini = bool(os.environ.get("GEMINI_API_KEY")) and not args.demo
    if not args.demo and not have_gemini:
        sys.exit("GEMINI_API_KEY is missing. Add it as a GitHub secret (or use --demo).")

    wav = OUT_DIR / f"{tag}.wav"
    if args.demo:
        story = demo_story(lang)
        demo_voice(story, wav)
    else:
        log("0) news")
        brief = get_brief(state)
        log("1) story"); story = make_story(lang, brief, state.get("titles", []))
        log(f"   title: {story['title']}  ({len(story['scenes'])} scenes)")
        log("2) voice"); make_voice(story, lang, wav)
        fit_audio_length(wav, CFG["max_seconds"] - CFG["lead_seconds"] - CFG["tail_seconds"])
    pad_audio(wav, CFG["lead_seconds"], CFG["tail_seconds"])
    bounds, total = scene_bounds(wav, [s["narration"] for s in story["scenes"]], CFG["lead_seconds"], CFG["tail_seconds"])
    log(f"   video length {total:.1f}s; scene starts: " + ", ".join(f"{b[0]:.1f}" for b in bounds))
    if total > 60:
        log("   ! warning: longer than 60s, YouTube may not treat it as a Short")

    mix = OUT_DIR / f"{tag}_mix.wav"
    make_mix(wav, mix, (ep + 1) * 104729, story, bounds)

    log("3) pictures")
    seed = (ep + 1) * 7919
    bgs, credits, new_art = get_backgrounds(story, seed, args.demo, have_gemini, set(state.get("art_used", [])))

    log("4) render")
    mp4, thumb = OUT_DIR / f"{tag}.mp4", OUT_DIR / f"{tag}_thumb.jpg"
    render(story, lang, bgs, bounds, total, mix, mp4, thumb, seed, wav)
    (OUT_DIR / f"{tag}.json").write_text(json.dumps({"story": story, "credits": credits, "lang": lang}, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"   saved {mp4}  ({mp4.stat().st_size / 1e6:.1f} MB)")

    if args.demo:
        return
    privacy = args.privacy or os.environ.get("YT_PRIVACY") or CFG["youtube"]["privacy"]
    have_yt = all([env("YOUTUBE_CLIENT_ID", "YT_CLIENT_ID"), env("YOUTUBE_CLIENT_SECRET", "YT_CLIENT_SECRET"), env("YOUTUBE_REFRESH_TOKEN", "YT_REFRESH_TOKEN")])
    if args.no_upload or not have_yt:
        log("5) upload skipped" + ("" if args.no_upload else " (YouTube secrets not set)"))
        log("   episode counter NOT advanced (nothing was published)")
        return
    log("5) upload"); upload_youtube(mp4, story, lang, credits, privacy, thumb)
    state["episode"] = ep + 1
    state["titles"] = (state.get("titles", []) + [story["title"]])[-60:]
    state["topics"] = (state.get("topics", []) + [story.get("topic", "")])[-60:]
    state["pillar_history"] = (state.get("pillar_history", []) + [story.get("pillar_id", "personal_finance")])[-60:]
    state["art_used"] = (state.get("art_used", []) + new_art)[-400:]
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp_state = STATE_FILE.with_suffix(".json.tmp")
    tmp_state.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_state.replace(STATE_FILE)
    log("done")


import studio_boost
studio_boost.install(globals())
import studio_fix
studio_fix.install(globals())
import studio_upgrade
studio_upgrade.install(globals())
import studio_cinema
studio_cinema.install(globals())

if __name__ == "__main__":
    main()
