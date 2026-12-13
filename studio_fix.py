# -*- coding: utf-8 -*-
"""
studio_fix.py - add-on for Money Plot Twist. Put it next to anime_studio.py.

In anime_studio.py, change the lines near the bottom to:

    import studio_boost
    studio_boost.install(globals())
    import studio_fix
    studio_fix.install(globals())

It does:
  1. Two-voice TTS through the Interactions REST API (fixes the speechConfig 400 error).
  2. Variety: rotating ending, voice mode (solo / duo), mid-video sticker and seal.
  3. Your own opinion from data/my_take.txt goes into the script.
  4. Safety gate: upload PRIVATE if there is no new take or the script is too similar to an old one.
  5. Higher quality 1080x1920 encode with a target file size (default about 30 MB).
"""
from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

import requests

DEFAULTS = {
    "target_mb": 30,          # aimed file size of the final video
    "require_my_take": True,  # no new data/my_take.txt -> upload private for review
    "max_similarity": 0.12,   # share of repeated 4-word phrases against any recent episode
}

ENDINGS = [
    "end on a single practical takeaway sentence; no question and no request to follow",
    "end by answering the opening question in one surprising sentence",
    "end with a specific open question about the viewer's own experience (not a one-word comment bait)",
    "end by saying what is still unknown about this story and where an update would appear",
    "end with a short callback joke to the first line",
    "end by comparing this to one everyday situation, then stop",
]
STICKERS = ["THE TWIST", "WAIT", "LOOK CLOSER", "THE CATCH", "FINE PRINT", None]


# ------------------------------------------------------------------ 1. TTS
def tts_body(model, scenes, voices):
    """Build the Interactions API request for a two-speaker dialogue."""
    names = {"haru": "Haru", "mei": "Mei"}
    styles = {"Haru": "warm, curious storyteller", "Mei": "bright, curious, cheerful"}
    preview = "3.1" in model  # older preview model: 'Name: text' and a list config
    content = []
    for sc in scenes:
        who = names["mei" if sc.get("speaker") == "mei" else "haru"]
        text = sc["narration"].strip()
        if preview:
            content.append({"type": "text", "text": f"{who}: {text}"})
        else:
            text = re.sub(r"\b(?:ha[ -]?ha|hehe)\b[!,.]*", "<laugh>", text, flags=re.I)
            content.append({"type": "text", "text": text, "annotations": [
                {"type": "speech_metadata", "speaker": who, "style": styles[who]}]})
    speakers = [{"speaker": "Haru", "voice": voices.get("en", "Achird")},
                {"speaker": "Mei", "voice": voices.get("guest", "Leda")}]
    return {
        "model": model,
        "input": [{"type": "user_input", "content": content}],
        "response_format": {"type": "audio"},
        "generation_config": {"speech_config": speakers if preview else {"speakers": speakers}},
    }


def make_dialogue(g, story, out_wav):
    cfg = g["CFG"]

    def call(model):
        r = requests.post(
            "https://generativelanguage.googleapis.com/v1beta/interactions",
            headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"], "Content-Type": "application/json"},
            json=tts_body(model, story["scenes"], cfg["voices"]),
            timeout=int(cfg.get("tts_timeout_s", 90)),
        )
        if r.status_code != 200:
            raise RuntimeError(f"{r.status_code} {r.text[:300]}")
        found = g["_find_audio"](r.json())
        if not found:
            raise RuntimeError("no audio in response: " + r.text[:300])
        return g["_decode_audio"](*found)

    last = None
    for model in g["model_list"]("tts", "tts"):
        try:
            x, sr = g["retry"](lambda: call(model), tries=3, base=5,
                               deadline=float(cfg.get("tts_call_deadline_s", 100)))
            g["write_wav"](out_wav, x, sr)
            return model
        except Exception as e:  # noqa: BLE001
            last = e
            g["log"](f"  dialogue voice {model} failed: {str(e)[:200]}")
    raise RuntimeError(f"two-voice TTS failed: {last}")


# ------------------------------------------------------------------ 4. similarity
def fingerprints(text, n=4):
    w = re.findall(r"[a-z0-9]+", text.lower())
    return sorted({hashlib.sha1(" ".join(w[i:i + n]).encode()).hexdigest()[:8] for i in range(len(w) - n + 1)})


def similarity(new, old_list):
    s = set(new)
    if not s:
        return 0.0
    return max((len(s & set(o)) / len(s) for o in old_list), default=0.0)


# ------------------------------------------------------------------ install
def install(g):
    cfg = g["CFG"]
    fx = dict(DEFAULTS, **cfg.get("fix", {}))
    log, root = g["log"], g["ROOT"]
    run = {"state": None, "take": "", "new_take": False, "solo": False}
    cfg["allow_offline_tts_fallback"] = False  # never publish the robot voice

    world = sys.modules.get("studio_world")
    if world is not None:
        world.dialogue_voice = make_dialogue

    # ---- variety + your own opinion
    prev_brief = g["get_brief"]

    def get_brief(state):
        brief = prev_brief(state)
        run["state"] = state
        ep = int(state.get("episode", 0))
        run["solo"] = ep % 3 == 2
        extra = [f"ENDING for this episode (this overrides the story spine): {ENDINGS[ep % len(ENDINGS)]}."]
        if run["solo"]:
            extra.append("SOLO EPISODE: Haru narrates everything, every speaker is haru, Mei does not talk.")
        path = root / "data" / "my_take.txt"
        take = path.read_text(encoding="utf-8").strip()[:600] if path.exists() else ""
        digest = hashlib.sha1(take.encode()).hexdigest()
        run["take"] = take
        run["new_take"] = len(take) >= 60 and digest not in state.get("take_hashes", [])
        if run["new_take"]:
            state["take_hashes"] = (state.get("take_hashes", []) + [digest])[-200:]
            brief["facts"] = list(brief.get("facts", [])) + [
                "Channel owner's own opinion (present it clearly as an opinion, not as news): " + take]
            extra.append("Build the episode around the channel owner's opinion listed in the facts.")
        else:
            log("  no new data/my_take.txt: this video will be uploaded PRIVATE for review")
        brief["angle"] = (brief.get("angle", "") + " " + " ".join(extra)).strip()

        boost = cfg.setdefault("boost", {})
        sticker = STICKERS[(ep * 5 + 1) % len(STICKERS)]
        boost["rehook"] = sticker is not None
        boost["rehook_text"] = sticker or ""
        boost["seal"] = ep % 2 == 0
        return brief

    g["get_brief"] = get_brief

    prev_clean = g["clean_story"]

    def clean_story(d):
        story = prev_clean(d)
        if run["solo"]:
            for sc in story["scenes"]:
                sc["speaker"] = "haru"
                if sc.get("companion") == "mei":
                    sc["companion"] = "none"
        return story

    g["clean_story"] = clean_story

    # ---- review gate before upload
    prev_upload = g["upload_youtube"]

    def upload(video, story, lang, credits, privacy, thumb=None):
        state = run["state"] if run["state"] is not None else {}
        fp = fingerprints(" ".join(s.get("narration", "") for s in story["scenes"]))
        score = similarity(fp, state.get("script_fps", []))
        reasons = []
        if fx["require_my_take"] and not run["new_take"]:
            reasons.append("no new personal take")
        if score > float(fx["max_similarity"]):
            reasons.append(f"script {score:.0%} similar to an older one")
        if reasons:
            log("  held PRIVATE for your review: " + ", ".join(reasons))
            privacy = "private"
        result = prev_upload(video, story, lang, credits, privacy, thumb)
        state["script_fps"] = (state.get("script_fps", []) + [fp])[-30:]
        return result

    g["upload_youtube"] = upload

    # ---- better encode
    def start_ffmpeg(audio, out, total):
        r, w, h, fps = g["R"], g["W"], g["H"], g["FPS"]
        kbps = int(max(2500, min(10000, fx["target_mb"] * 8192 / max(total, 1) - 192)))
        vf = (f"scale={r['out_width']}:{r['out_height']}:flags=lanczos,fps={r['out_fps']},"
              "eq=contrast=1.04:saturation=1.06,unsharp=5:5:0.6:5:5:0.0")
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-i", str(audio), "-map", "0:v", "-map", "1:a",
               "-vf", vf, "-c:v", "libx264", "-preset", "medium", "-profile:v", "high",
               "-b:v", f"{kbps}k", "-maxrate", f"{int(kbps * 1.6)}k", "-bufsize", f"{kbps * 3}k",
               "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
               "-t", f"{total:.3f}", "-movflags", "+faststart", str(out)]
        return subprocess.Popen(cmd, stdin=subprocess.PIPE)

    boost_mod = sys.modules.get("studio_boost")
    if boost_mod is not None:
        boost_mod.start_ffmpeg = start_ffmpeg
    g["start_ffmpeg"] = start_ffmpeg
    log("studio_fix installed: TTS fix, variety, review gate, high-quality encode")
