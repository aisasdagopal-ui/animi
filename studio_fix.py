# -*- coding: utf-8 -*-
"""
studio_fix.py - add-on for Money Plot Twist. Put it next to anime_studio.py.

anime_studio.py should end with:
    import studio_boost
    studio_boost.install(globals())
    import studio_fix
    studio_fix.install(globals())

Features:
  1. Two-voice TTS through the Interactions REST API.
  2. Rotating endings, solo/duo voice mode, mid-video sticker and seal.
  3. Optional channel-owner opinion from data/my_take.txt.
  4. Similarity and missing-opinion review warnings (non-blocking).
  5. 1080x1920 encode with a target file size.
  6. Public YouTube upload for the automated publishing workflow.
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
    "target_mb": 30,
    "require_my_take": True,
    "max_similarity": 0.12,
    "force_public_upload": True,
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


def tts_body(model, scenes, voices):
    """Build an Interactions API request for a two-speaker dialogue."""
    names = {"haru": "Haru", "mei": "Mei"}
    styles = {"Haru": "warm, curious storyteller", "Mei": "bright, curious, cheerful"}
    preview = "3.1" in model
    content = []
    for scene in scenes:
        who = names["mei" if scene.get("speaker") == "mei" else "haru"]
        narration = str(scene.get("narration", "")).strip()
        if preview:
            content.append({"type": "text", "text": f"{who}: {narration}"})
        else:
            narration = re.sub(r"\b(?:ha[ -]?ha|hehe)\b[!,.]*", "<laugh>", narration, flags=re.I)
            content.append({
                "type": "text",
                "text": narration,
                "annotations": [{"type": "speech_metadata", "speaker": who, "style": styles[who]}],
            })
    speakers = [
        {"speaker": "Haru", "voice": voices.get("en", "Achird")},
        {"speaker": "Mei", "voice": voices.get("guest", "Leda")},
    ]
    return {
        "model": model,
        "input": [{"type": "user_input", "content": content}],
        "response_format": {"type": "audio"},
        "generation_config": {
            "speech_config": speakers if preview else {"speakers": speakers},
        },
    }


def make_dialogue(g, story, out_wav):
    cfg = g["CFG"]

    def call(model):
        response = requests.post(
            "https://generativelanguage.googleapis.com/v1beta/interactions",
            headers={
                "x-goog-api-key": os.environ["GEMINI_API_KEY"],
                "Content-Type": "application/json",
            },
            json=tts_body(model, story["scenes"], cfg["voices"]),
            timeout=int(cfg.get("tts_timeout_s", 90)),
        )
        if response.status_code != 200:
            raise RuntimeError(f"{response.status_code} {response.text[:300]}")
        found = g["_find_audio"](response.json())
        if not found:
            raise RuntimeError("no audio in response: " + response.text[:300])
        return g["_decode_audio"](*found)

    last_error = None
    for model in g["model_list"]("tts", "tts"):
        try:
            audio, sample_rate = g["retry"](
                lambda: call(model),
                tries=3,
                base=5,
                deadline=float(cfg.get("tts_call_deadline_s", 100)),
            )
            g["write_wav"](out_wav, audio, sample_rate)
            return model
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            g["log"](f"  dialogue voice {model} failed: {str(exc)[:200]}")
    raise RuntimeError(f"two-voice TTS failed: {last_error}")


def fingerprints(text, n=4):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return sorted({
        hashlib.sha1(" ".join(words[i:i + n]).encode()).hexdigest()[:8]
        for i in range(len(words) - n + 1)
    })


def similarity(new, old_list):
    current = set(new)
    if not current:
        return 0.0
    return max((len(current & set(old)) / len(current) for old in old_list), default=0.0)


def install(g):
    cfg = g["CFG"]
    fx = dict(DEFAULTS, **cfg.get("fix", {}))
    log, root = g["log"], g["ROOT"]
    run = {"state": None, "take": "", "new_take": False, "solo": False}
    cfg["allow_offline_tts_fallback"] = False  # do not publish the robotic fallback voice

    world = sys.modules.get("studio_world")
    if world is not None:
        world.dialogue_voice = make_dialogue

    # ---- story variety and channel-owner insight
    prev_brief = g["get_brief"]

    def get_brief(state):
        brief = prev_brief(state)
        run["state"] = state
        episode = int(state.get("episode", 0))
        run["solo"] = episode % 3 == 2
        extra = [f"ENDING for this episode (overrides the story spine): {ENDINGS[episode % len(ENDINGS)]}."]
        if run["solo"]:
            extra.append("SOLO EPISODE: Haru narrates everything; every speaker is haru; Mei does not talk.")

        take_path = root / "data" / "my_take.txt"
        take = take_path.read_text(encoding="utf-8").strip()[:600] if take_path.exists() else ""
        digest = hashlib.sha1(take.encode()).hexdigest()
        run["take"] = take
        run["new_take"] = len(take) >= 60 and digest not in state.get("take_hashes", [])
        if run["new_take"]:
            state["take_hashes"] = (state.get("take_hashes", []) + [digest])[-200:]
            brief["facts"] = list(brief.get("facts", [])) + [
                "Channel owner's own opinion (present it clearly as an opinion, not as news): " + take
            ]
            extra.append("Build the episode around the channel owner's opinion listed in the facts.")
        else:
            log("  no new data/my_take.txt: review warning only; automatic PUBLIC upload remains enabled")
        brief["angle"] = (brief.get("angle", "") + " " + " ".join(extra)).strip()

        boost = cfg.setdefault("boost", {})
        sticker = STICKERS[(episode * 5 + 1) % len(STICKERS)]
        boost["rehook"] = sticker is not None
        boost["rehook_text"] = sticker or ""
        boost["seal"] = episode % 2 == 0
        return brief

    g["get_brief"] = get_brief

    prev_clean = g["clean_story"]

    def clean_story(d):
        story = prev_clean(d)
        if run["solo"]:
            for scene in story["scenes"]:
                scene["speaker"] = "haru"
                if scene.get("companion") == "mei":
                    scene["companion"] = "none"
        return story

    g["clean_story"] = clean_story

    # ---- review gate: warnings are logged, but do not block automatic public publishing
    prev_upload = g["upload_youtube"]

    def upload(video, story, lang, credits, privacy, thumb=None):
        state = run["state"] if run["state"] is not None else {}
        script_text = " ".join(scene.get("narration", "") for scene in story.get("scenes", []))
        fp = fingerprints(script_text)
        score = similarity(fp, state.get("script_fps", []))
        reasons = []
        if fx["require_my_take"] and not run["new_take"]:
            reasons.append("no new personal take")
        if score > float(fx["max_similarity"]):
            reasons.append(f"script {score:.0%} similar to an older one")
        if reasons:
            log("  review warning (non-blocking): " + ", ".join(reasons))

        if fx.get("force_public_upload", True):
            if privacy != "public":
                log(f"  overriding requested privacy={privacy!r}; automatic publishing is set to PUBLIC")
            privacy = "public"

        result = prev_upload(video, story, lang, credits, privacy, thumb)
        state["script_fps"] = (state.get("script_fps", []) + [fp])[-30:]
        return result

    g["upload_youtube"] = upload

    # ---- higher-quality file-size-targeted encode
    def start_ffmpeg(audio, out, total):
        render_cfg = g["R"]
        width, height, fps = g["W"], g["H"], g["FPS"]
        kbps = int(max(2500, min(10000, fx["target_mb"] * 8192 / max(total, 1) - 192)))
        vf = (
            f"scale={render_cfg['out_width']}:{render_cfg['out_height']}:flags=lanczos,"
            f"fps={render_cfg['out_fps']},eq=contrast=1.04:saturation=1.06,"
            "unsharp=5:5:0.6:5:5:0.0"
        )
        command = [
            "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-i", str(audio),
            "-map", "0:v", "-map", "1:a", "-vf", vf, "-c:v", "libx264", "-preset", "medium",
            "-profile:v", "high", "-b:v", f"{kbps}k", "-maxrate", f"{int(kbps * 1.6)}k",
            "-bufsize", f"{kbps * 3}k", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
            "-ar", "48000", "-t", f"{total:.3f}", "-movflags", "+faststart", str(out),
        ]
        return subprocess.Popen(command, stdin=subprocess.PIPE)

    boost_mod = sys.modules.get("studio_boost")
    if boost_mod is not None:
        boost_mod.start_ffmpeg = start_ffmpeg
    g["start_ffmpeg"] = start_ffmpeg
    log("studio_fix installed: two-voice TTS, episode variety, non-blocking review warnings, PUBLIC upload, high-quality encode")
