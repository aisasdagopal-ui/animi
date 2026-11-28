{
  "channel_name": "Finance from Day One",
  "character_name": "Haru",
  "languages": ["en", "hi"],
  "currency_note": "Use Indian rupees (₹) and everyday Indian situations (chai stall, kirana shop, salary day, festival spending, monthly saving).",
  "topics": [
    "pay yourself first: save before you spend",
    "emergency fund: why 3 to 6 months of expenses matters",
    "compound growth: small amounts growing slowly over many years",
    "inflation: why money sitting idle loses buying power",
    "needs versus wants and the 50/30/20 budget idea",
    "lifestyle creep: when income grows but savings do not",
    "good debt versus bad debt, and how interest grows against you",
    "credit card minimum payment trap",
    "do not put all eggs in one basket: diversification",
    "investing regularly every month instead of waiting for the perfect time",
    "scams and get-rich-quick promises: how to stay safe",
    "insurance: protecting savings from one bad event",
    "the rule of 72: how long money takes to double",
    "start early: why time matters more than amount",
    "tracking spending: small leaks sink big ships",
    "setting a money goal and a deadline"
  ],
  "target_seconds": 45,
  "max_seconds": 58,
  "words_per_second": { "en": 2.4, "hi": 2.2 },
  "lead_seconds": 0.4,
  "tail_seconds": 0.8,
  "review_pass": true,
  "render": {
    "width": 720,
    "height": 1280,
    "fps": 12,
    "out_width": 1080,
    "out_height": 1920,
    "out_fps": 24,
    "crf": 22,
    "preset": "veryfast"
  },
  "models": {
    "text": ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"],
    "image": ["gemini-nano-banana-2.1", "gemini-3.1-flash-image", "gemini-3.1-flash-lite-image"],
    "tts": ["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts", "gemini-3.1-flash-tts-preview"]
  },
  "voices": { "en": "Charon", "hi": "Kore" },
  "tts_style": {
    "en": "Read this as a calm, friendly young storyteller. Leave a clear pause between paragraphs:",
    "hi": "Read this in Hindi as a calm, friendly young storyteller. Leave a clear pause between paragraphs:"
  },
  "style_prompt": "Traditional East Asian ink-wash painting (sumi-e and Chinese shan shui), soft watercolor washes on rice paper, delicate brush lines, generous empty space, muted palette with one small vermilion red accent, misty atmosphere, hand-painted look, no people.",
  "max_ai_images": 3,
  "image_sources": { "pexels": true, "met": true },
  "music": { "enabled": true, "volume": 0.2, "duck": 0.6 },
  "youtube": {
    "privacy": "private",
    "category_id": "27",
    "made_for_kids": false,
    "contains_synthetic_media": false,
    "extra_tags": ["Shorts", "finance", "moneytips"]
  }
}
