# -*- coding: utf-8 -*-
"""
apply_updates.py - one command updates studio.json for the cinema upgrade (a backup studio.json.bak is written first).

    python apply_updates.py            # HD 1080x1920, 78 s story, single thriller voice, own music + effects, director on
    python apply_updates.py --fast     # same, but draws at 720x1280 (about half the render time; the output file is still 1080x1920)
    python apply_updates.py --test     # TEST MODE: private uploads, studio_fix may not force public. Use for the first video.
    python apply_updates.py --live     # LIVE MODE: public uploads again
Options can be combined, for example:  python apply_updates.py --fast --test
"""
import json
import shutil
import sys
from pathlib import Path

VOICE_STYLE = ("Narrate like a thriller-documentary voice that is also a trusted money educator. Low, warm, smooth and controlled, with calm intensity. "
               "Speak slightly slower than normal conversation. Let a short silence hang before every reveal, and let the voice drop and soften on the key line. "
               "Emotional and human, never shouting, never robotic, never a news-anchor tone, never salesy. Facts are steady and clear, the twist is quiet and strong. "
               "Natural breaths. Leave a short pause between paragraphs:")


def main():
    path = Path("studio.json")
    args = set(sys.argv[1:])
    if not path.exists():
        sys.exit("studio.json not found: run this next to studio.json")
    shutil.copy(path, "studio.json.bak")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if not (args & {"--test", "--live"}) or "--fast" in args or True:
        r = cfg.setdefault("render", {})
        r.update(width=720 if "--fast" in args else 1080, height=1280 if "--fast" in args else 1920, fps=24, out_width=1080, out_height=1920, out_fps=24)
        r.setdefault("crf", 21)
        r.setdefault("preset", "veryfast")
        cfg["target_seconds"] = 78
        cfg["max_seconds"] = 96
        cfg.setdefault("voices", {})["en"] = "Algieba"
        cfg["voice_candidates"] = {**cfg.get("voice_candidates", {}), "en": ["Charon", "Gacrux", "Orus", "Sadaltager"]}
        cfg.setdefault("tts_style", {})["en"] = VOICE_STYLE
        cfg["music"] = {**cfg.get("music", {}), "enabled": True, "volume": 0.0, "sfx": False}
        cfg.setdefault("world", {})["broll_clips"] = 0
        cfg["cinema"] = {**{"mode": "auto", "min3d": 4, "director": True, "render_budget_min": 22, "voice": "Algieba", "music_mode": "own",
                            "music_volume": 0.55, "sfx_volume": 0.5, "captions": False}, **cfg.get("cinema", {})}
        cfg.setdefault("fix", {})["target_mb"] = 45
    if "--test" in args:
        cfg.setdefault("youtube", {})["privacy"] = "private"
        cfg.setdefault("fix", {})["force_public_upload"] = False
        print("TEST MODE: uploads are private")
    if "--live" in args:
        cfg.setdefault("youtube", {})["privacy"] = "public"
        cfg.setdefault("fix", {})["force_public_upload"] = True
        print("LIVE MODE: uploads are public")
    path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    print("studio.json updated (backup: studio.json.bak)")
    r = cfg["render"]
    print(f"  draws at {r['width']}x{r['height']}, writes {r['out_width']}x{r['out_height']}; story {cfg['target_seconds']} s; voice {cfg['voices']['en']}")


if __name__ == "__main__":
    main()
