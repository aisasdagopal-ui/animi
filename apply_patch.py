# -*- coding: utf-8 -*-
"""
apply_patch.py  -  run ONCE in the folder that holds studio.json, studio_world.py, studio_boost.py and studio_cine.py:

    python apply_patch.py

It makes a .bak copy of every file it touches, is safe to run twice, and prints what it changed.
"""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def backup(p):
    b = p.with_suffix(p.suffix + ".bak")
    if not b.exists():
        shutil.copy2(p, b)


def patch_text(path, old, new, label):
    p = ROOT / path
    if not p.exists():
        print(f"  !! {path} not found")
        return
    s = p.read_text(encoding="utf-8")
    if new in s:
        print(f"  = {label}: already applied")
        return
    if old not in s:
        print(f"  !! {label}: anchor not found in {path} (edit by hand, see the note in the chat)")
        return
    backup(p)
    p.write_text(s.replace(old, new, 1), encoding="utf-8")
    print(f"  + {label}")


# ---------------------------------------------------------------- python files
CALL = '''
    try:  # final cinematic + policy pack
        import studio_cine
        studio_cine.install(g)
    except Exception as e:  # noqa: BLE001
        sb.log(f"  (cine) pack not loaded: {str(e)[:200]}")
'''
p = ROOT / "studio_world.py"
if p.exists():
    s = p.read_text(encoding="utf-8")
    if "studio_cine" in s:
        print("  = studio_cine call: already applied")
    else:
        backup(p)
        p.write_text(s.rstrip() + "\n" + CALL, encoding="utf-8")
        print("  + studio_world.install now loads studio_cine at the end")
else:
    print("  !! studio_world.py not found")

patch_text("studio_world.py", 'r"ha ha|haha|hehe|ha!"', 'r"\\b(?:ha ha|haha|hehe)\\b"', "laugh regex no longer matches 'aha!'")

patch_text(
    "studio_boost.py",
    r'\n\nEducational content only, not financial, legal or tax advice. Story, images and voice created with AI. Characters and examples are fictional.',
    r'\n\nAbout this video: an animated educational story. The script, voices and artwork were created with AI tools and reviewed by the channel. '
    r'The characters are fictional cartoons, not real people, and not licensed financial advisers. Imagined examples are labelled as imagined. '
    r'Educational content only, not financial, legal or tax advice. Always check the official source before you act.',
    "honest AI / not-advice description",
)

# ---------------------------------------------------------------- studio.json
jp = ROOT / "config" / "studio.json"
if not jp.exists():
    jp = ROOT / "studio.json"
if jp.exists():
    backup(jp)
    cfg = json.loads(jp.read_text(encoding="utf-8"))

    r = cfg.setdefault("render", {})
    r.update(fps=24, out_fps=24)                         # real 24 fps, no more 16 -> 24 blending
    cfg.setdefault("film", {}).update(enabled=True, blend_frames=False, contrast=1.05, saturation=1.06, grain=3)

    w = cfg.setdefault("world", {})
    w.update(mode="world", fable_story=True, broll_clips=3, broll_seconds=3.5, time_budget_s=180)   # one consistent sumi-e look everywhere

    b = cfg.setdefault("boost", {})
    b.update(subject_painting=False, painting_max_images=0, speed_lines=False, flash=False, progress_bar=False, rehook_text="THE TWIST")

    d = cfg.setdefault("drama", {})
    d.update(max_fear_scenes=2, min_happy_scenes=5, tension_effects=False, pop_words=False, thumb_speech_bubble=False)

    y = cfg.setdefault("youtube", {})
    y["privacy"] = "public"                               # fully automatic; studio_cine holds a video private only if it finds risky wording
    y["contains_synthetic_media"] = True                  # conservative, honest label
    y["extra_tags"] = ["Shorts", "personal finance", "money tips", "financial literacy", "finance explained", "money plot twist"]

    # balanced rotation: each pillar once (was: IPO, market, stock twice)
    seen, rot = {}, []
    for item in cfg.get("content_rotation", []):
        seen.setdefault(item["id"], item)
    order = ["scam_alert", "market_news", "personal_finance", "ipo_watch", "stock_watch"]
    rot = [seen[i] for i in order if i in seen]
    if rot:
        cfg["content_rotation"] = rot

    cfg["tts_style"]["en"] = ("Speak like a warm, curious young storyteller with a friendly smiling voice, natural breaths and real emotion. "
                              "Laugh naturally when something is funny. Calm and clear for the facts, never dramatic or alarming, never robotic, never a news announcer. "
                              "Leave a short pause between paragraphs:")

    cfg["cine"] = {"ground_y": 0.84, "hero_scale": 1.12, "comp_scale": 1.10, "haze": 0.26, "bloom": 0.30, "post_fx": True, "spine_variety": True}
    jp.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    print("  + studio.json updated (24 fps, world mode, calmer drama, PUBLIC upload, balanced rotation, honest labels)")
else:
    print("  !! studio.json not found")

print("done")
