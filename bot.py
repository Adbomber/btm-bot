import asyncio
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
import wave
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")
GITHUB_REPO = os.environ.get("GITHUB_REPO", "")

client = genai.Client(
    api_key=GEMINI_API_KEY,
    http_options={"api_version": "v1beta"},
)

DRAFT_SCRIPTS = {}
AWAITING_FEEDBACK = {}  # chat_id -> topic
LEARNED_STYLE = {}      # chat_id -> list of learned style notes from references/feedback

SYSTEM_PROMPT = (
    "You write gripping, high-retention, second-person comic lore scripts for the "
    "YouTube channel 'Behind the Mask' (style: 'Your Life as Spider-Man', 'Your Life as The Flash'). "
    "Target 1,500 to 1,700 words (about 9 to 10 minutes spoken). "
    "Structure it with a brutal hook, escalating acts, dark or surprising canon details, "
    "and a punchy ending. "
    "Output ONLY the raw spoken narration in clean paragraphs—no stage directions, "
    "no timestamps, no section headers, no markdown, and no titles."
)

VOICE_NAME = "Charon"  # Options: Charon, Puck, Fenrir, Kore, Aoede, Orus


def call_with_retry(fn, max_retries: int = 4):
    delays = [5, 10, 20, 30]
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except genai_errors.APIError as e:
            if e.code in (429, 500, 503, 504) and attempt < max_retries:
                time.sleep(delays[attempt])
                continue
            raise


def build_combined_feedback(chat_id: int, extra_feedback: str = "") -> str:
    notes = list(LEARNED_STYLE.get(chat_id, []))
    if extra_feedback.strip():
        notes.append(f"Latest user tweak: {extra_feedback.strip()}")
    return " | ".join(notes)[-900:]


def analyze_reference_image_sync(img_bytes: bytes, caption: str) -> str:
    def _call():
        prompt = (
            "Analyze this Story Arcade / 2.5D comic video reference screenshot. "
            "Extract a concise, actionable visual style guide (max 60 words) covering: "
            "exact color palette (hex codes), lighting/mood, HUD style/placement, and character framing. "
            f"User note: {caption or 'Match this visual style closely.'}"
        )
        resp = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                prompt,
            ],
        )
        return resp.text.strip()

    return call_with_retry(_call, max_retries=2)


def trigger_github_render_sync(chat_id: int, topic: str, feedback: str = ""):
    if not GITHUB_TOKEN or not GITHUB_REPO:
        raise RuntimeError("Missing GITHUB_TOKEN or GITHUB_REPO in Railway Variables.")

    url = (
        f"https://api.github.com/repos/{GITHUB_REPO}"
        "/actions/workflows/render_test.yml/dispatches"
    )
    payload = json.dumps(
        {
            "ref": "main",
            "inputs": {
                "chat_id": str(chat_id),
                "topic": topic,
                "feedback": feedback,
            },
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={
            "Authorization": f"Bearer {GITHUB_TOKEN}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
            "User-Agent": "btm-bot",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"GitHub API {e.code}: {detail}")


def chunk_script(text: str, max_chars: int = 900) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) + 1 <= max_chars:
            current = f"{current}\n{para}".strip()
        else:
            if current:
                chunks.append(current)
            if len(para) <= max_chars:
                current = para
            else:
                sentences = re.split(r"(?<=[.!?])\s+", para)
                current = ""
                for s in sentences:
                    if len(current) + len(s) + 1 <= max_chars:
                        current = f"{current} {s}".strip()
                    else:
                        if current:
                            chunks.append(current)
                        current = s
    if current:
        chunks.append(current)
    return chunks


def pcm_to_wav_bytes(pcm_data: bytes, filename: str, sample_rate: int = 24000) -> io.BytesIO:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_data)
    buf.seek(0)
    buf.name = filename
    return buf


def generate_script_sync(topic: str) -> str:
    models_to_try = ["gemini-helium", "gemini-3.5-flash-lite"]
    last_error = None

    for model_name in models_to_try:
        try:
            def _call():
                response = client.models.generate_content(
                    model=model_name,
                    contents=(
                        f"Write a complete 10-minute (1,500-1,700 word) Behind the Mask script about: {topic}"
                    ),
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        max_output_tokens=4096,
                    ),
                )
                return response.text.strip()

            return call_with_retry(_call, max_retries=2)
        except Exception as e:
            last_error = e
            continue

    raise last_error


def generate_tts_chunk_sync(text_chunk: str) -> bytes:
    def _call():
        tts_response = client.models.generate_content(
            model="gemini-3.8-flash-tts",
            contents=text_chunk,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name=VOICE_NAME
                        )
                    )
                ),
            ),
        )
        return tts_response.candidates[0].content.parts[0].inline_data.data

    return call_with_retry(_call)


async def handle_quick_visual(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Usage: /v Batman  -> skips script and renders 10s visual test immediately."""
    chat_id = update.effective_chat.id
    topic = " ".join(context.args).strip()
    if not topic:
        await update.message.reply_text("Send a character after /v, like:\n/v Batman\n/v Venom")
        return

    DRAFT_SCRIPTS[chat_id] = {"topic": topic, "safe_name": topic[:40], "script": ""}
    combined = build_combined_feedback(chat_id)
    status = await update.message.reply_text(
        f"Skipping script—rendering 10s 2.5D visual test for '{topic}' now (~1 min)..."
    )
    try:
        await asyncio.to_thread(trigger_github_render_sync, chat_id, topic, combined)
    except Exception as e:
        await status.edit_text(f"Failed to start render: {e}")


async def handle_clear_style(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Usage: /resetstyle -> clears learned reference styles."""
    LEARNED_STYLE.pop(update.effective_chat.id, None)
    await update.message.reply_text("Cleared all learned reference styles.")


async def handle_reference_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Send any Story Arcade screenshot to teach the bot that visual style."""
    chat_id = update.effective_chat.id
    caption = (update.message.caption or "").strip()
    status = await update.message.reply_text("Studying your reference screenshot...")

    try:
        photo_file = await update.message.photo[-1].get_file()
        img_bytes = bytes(await photo_file.download_as_bytearray())
        style_note = await asyncio.to_thread(analyze_reference_image_sync, img_bytes, caption)

        LEARNED_STYLE.setdefault(chat_id, []).append(style_note)
        # Keep the 3 most recent style learnings
        LEARNED_STYLE[chat_id] = LEARNED_STYLE[chat_id][-3:]

        await status.edit_text(
            f"Learned from your reference:\n\n{style_note}\n\n"
            "Now send /v Batman (or any character) to test it right away, or /resetstyle to clear."
        )
    except Exception as e:
        await status.edit_text(f"Error learning from reference: {e}")


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text.strip()
    chat_id = update.effective_chat.id

    if chat_id in AWAITING_FEEDBACK:
        topic = AWAITING_FEEDBACK.pop(chat_id)
        LEARNED_STYLE.setdefault(chat_id, []).append(text)
        LEARNED_STYLE[chat_id] = LEARNED_STYLE[chat_id][-3:]
        combined = build_combined_feedback(chat_id)

        status = await update.message.reply_text(
            f"Saved your feedback and re-rendering 10s visual test for '{topic}' (~1 min)..."
        )
        try:
            await asyncio.to_thread(trigger_github_render_sync, chat_id, topic, combined)
        except Exception as e:
            await status.edit_text(f"Failed to start render: {e}")
        return

    topic = text
    status = await update.message.reply_text(
        f"Writing full 10-minute script for: {topic}...\n(Tip: use /v {topic} to skip the script and test visuals only)"
    )

    try:
        script = await asyncio.to_thread(generate_script_sync, topic)
    except Exception as e:
        await status.edit_text(
            f"Error generating script: {e}\n\nTry sending the topic again in a minute."
        )
        return

    word_count = len(script.split())
    est_minutes = round(word_count / 155, 1)

    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", topic).strip("_")[:40] or "script"
    DRAFT_SCRIPTS[chat_id] = {
        "topic": topic,
        "safe_name": safe_name,
        "script": script,
    }

    txt_file = io.BytesIO(script.encode("utf-8"))
    txt_file.name = f"{safe_name}_script.txt"

    buttons = [
        [
            InlineKeyboardButton("Make Full Voiceover", callback_data="approve"),
            InlineKeyboardButton("Redo Script", callback_data="redo"),
        ],
        [
            InlineKeyboardButton("Render 10s Visual Test", callback_data="render_test"),
        ],
    ]

    await status.delete()
    await context.bot.send_document(
        chat_id=chat_id,
        document=txt_file,
        caption=f"{topic}\n{word_count} words (~{est_minutes} min)",
        reply_markup=InlineKeyboardMarkup(buttons),
    )


async def handle_button(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    chat_id = query.message.chat_id

    if query.data == "redo":
        await query.message.reply_text("Send the topic again with any tweaks you want.")
        return

    if query.data == "render_test":
        draft = DRAFT_SCRIPTS.get(chat_id)
        if not draft:
            await query.message.reply_text("No active topic found—send /v Batman to render right away.")
            return

        combined = build_combined_feedback(chat_id)
        status = await query.message.reply_text(
            f"Starting 10s Story Arcade visual test for '{draft['topic']}' (~1 min)..."
        )
        try:
            await asyncio.to_thread(trigger_github_render_sync, chat_id, draft["topic"], combined)
        except Exception as e:
            await status.edit_text(f"Failed to start render: {e}")
        return

    if query.data == "approve_visuals":
        await query.message.reply_text(
            "Visual style locked in! Ready to wire this into the full-length video render next."
        )
        return

    if query.data == "visual_feedback":
        draft = DRAFT_SCRIPTS.get(chat_id)
        topic = draft["topic"] if draft else "Batman"
        AWAITING_FEEDBACK[chat_id] = topic
        await query.message.reply_text(
            "Reply with what you want changed (or send a reference screenshot!) and I'll learn it and re-render."
        )
        return

    if query.data == "approve":
        draft = DRAFT_SCRIPTS.get(chat_id)
        if not draft or not draft.get("script"):
            await query.message.reply_text("No script found—send a topic (without /v) first.")
            return

        script = draft["script"]
        topic = draft["topic"]
        safe_name = draft["safe_name"]
        chunks = chunk_script(script)

        status = await query.message.reply_text(
            f"Generating voiceover (0/{len(chunks)} chunks)..."
        )

        all_pcm = bytearray()
        silence_gap = b"\x00" * int(24000 * 2 * 0.35)

        try:
            for i, chunk in enumerate(chunks, start=1):
                pcm_bytes = await asyncio.to_thread(generate_tts_chunk_sync, chunk)
                all_pcm.extend(pcm_bytes)
                if i < len(chunks):
                    all_pcm.extend(silence_gap)

                if i % 2 == 0 or i == len(chunks):
                    await status.edit_text(
                        f"Generating voiceover ({i}/{len(chunks)} chunks)..."
                    )

            await status.edit_text("Stitching & uploading full audio file...")
            wav_file = pcm_to_wav_bytes(bytes(all_pcm), f"{safe_name}_voiceover.wav")

            await context.bot.send_audio(
                chat_id=chat_id,
                audio=wav_file,
                title=f"Behind The Mask - {topic}",
                reply_markup=InlineKeyboardMarkup(
                    [[InlineKeyboardButton("Render 10s Visual Test", callback_data="render_test")]]
                ),
                write_timeout=180,
                read_timeout=180,
            )
            await status.delete()
        except Exception as e:
            await status.edit_text(
                f"Error generating voiceover: {e}\n\nTap Make Full Voiceover again in a minute to retry."
            )


def main():
    app = Application.builder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("v", handle_quick_visual))
    app.add_handler(CommandHandler("resetstyle", handle_clear_style))
    app.add_handler(MessageHandler(filters.PHOTO, handle_reference_photo))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_handler(CallbackQueryHandler(handle_button))
    print("Bot is running...")
    app.run_polling()


if __name__ == "__main__":
    main()