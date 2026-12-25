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
AWAITING_FEEDBACK = {}
LEARNED_STYLE = {}

SYSTEM_PROMPT = (
    "You write high-retention, fast-paced, second-person comic lore scripts for the "
    "YouTube channel 'Behind the Mask' (Story Arcade style: 'Your Life as Batman'). "
    "Target 1,450 to 1,650 words (about 9 to 10 minutes spoken). "
    "CRITICAL HOOK RULE: Sentence 1 MUST drop the viewer straight into immediate danger, pain, "
    "or an iconic moment in under 15 words—NO slow weather or scenery descriptions. "
    "Use punchy, conversational, energetic sentences with personality, dark humor, and brutal canon facts. "
    "Output ONLY the raw spoken narration in clean paragraphs—no stage directions, "
    "no timestamps, no section headers, no markdown, and no titles."
)

GEMINI_TTS_MODEL = "gemini-3.8-flash-tts"
VOICE_NAME = "Charon"
TTS_DIRECTOR_CUE = (
    "Dark comic-book narrator, tight tension, crisp pauses, subtle smirk on irony, "
    "natural breath, no rush, no flat newsreader tone."
)


def call_with_retry(fn, delays=None):
    if delays is None:
        delays = [15, 30, 60, 90]
    for attempt in range(len(delays) + 1):
        try:
            return fn()
        except genai_errors.APIError as e:
            if e.code in (429, 500, 503, 504) and attempt < len(delays):
                time.sleep(delays[attempt])
                continue
            raise


def build_combined_feedback(chat_id: int, extra_feedback: str = "") -> str:
    notes = list(LEARNED_STYLE.get(chat_id, []))
    if extra_feedback.strip():
        notes.append(extra_feedback.strip())
    return " | ".join(notes)[-900:]


def analyze_reference_image_sync(img_bytes: bytes, caption: str) -> str:
    def _call():
        prompt = (
            "Analyze this Story Arcade / 2.5D comic video reference screenshot. "
            "Extract a concise, actionable visual style guide (max 60 words) covering: "
            "exact color palette (hex codes), lighting/mood, HUD style, and character framing. "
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

    return call_with_retry(_call, delays=[5, 10, 20])


def trigger_github_workflow_sync(workflow_file: str, inputs: dict):
    if not GITHUB_TOKEN or not GITHUB_REPO:
        raise RuntimeError("Missing GITHUB_TOKEN or GITHUB_REPO in Railway Variables.")

    url = (
        f"https://api.github.com/repos/{GITHUB_REPO}"
        f"/actions/workflows/{workflow_file}/dispatches"
    )
    payload = json.dumps({"ref": "main", "inputs": inputs}).encode("utf-8")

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


def trigger_github_render_sync(chat_id: int, topic: str, feedback: str = "", mode: str = "storyboard"):
    return trigger_github_workflow_sync(
        "render_test.yml",
        {"chat_id": str(chat_id), "topic": topic, "feedback": feedback, "mode": mode},
    )


def trigger_full_render_sync(chat_id: int, topic: str, script_text: str, feedback: str = ""):
    return trigger_github_workflow_sync(
        "render_full.yml",
        {
            "chat_id": str(chat_id),
            "topic": topic,
            "feedback": feedback,
            "script_text": script_text[:45000],
        },
    )


def chunk_script_for_tts(text: str, max_chars: int = 750) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks, current = [], ""
    for para in paragraphs:
        if len(current) + len(para) + 1 <= max_chars:
            current = f"{current}\n{para}".strip()
        else:
            if current:
                chunks.append(current)
            if len(para) <= max_chars:
                current = para
            else:
                current = ""
                for s in re.split(r"(?<=[.!?])\s+", para):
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
                    contents=f"Write a complete 10-minute (1,450-1,650 word) Behind the Mask script about: {topic}",
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        max_output_tokens=4096,
                    ),
                )
                return response.text.strip()
            return call_with_retry(_call, delays=[5, 10, 20])
        except Exception as e:
            last_error = e
            continue
    raise last_error


def generate_gemini_tts_chunk_sync(text_chunk: str) -> bytes:
    prompt = f"Performance direction: {TTS_DIRECTOR_CUE}\n\nRead this narration:\n{text_chunk}"

    def _call():
        tts_response = client.models.generate_content(
            model=GEMINI_TTS_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICE_NAME)
                    )
                ),
            ),
        )
        return tts_response.candidates[0].content.parts[0].inline_data.data

    return call_with_retry(_call)


async def handle_storyboard_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    topic = " ".join(context.args).strip()
    if not topic:
        await update.message.reply_text("Send a character after /sb, like:\n/sb Batman\n/sb Venom")
        return

    DRAFT_SCRIPTS[chat_id] = {"topic": topic, "safe_name": topic[:40], "script": ""}
    combined = build_combined_feedback(chat_id)
    status = await update.message.reply_text(
        f"Building 6-panel Storyboard for '{topic}' (~25 sec)..."
    )
    try:
        await asyncio.to_thread(trigger_github_render_sync, chat_id, topic, combined, "storyboard")
    except Exception as e:
        await status.edit_text(f"Failed to start storyboard: {e}")


async def handle_quick_visual(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    topic = " ".join(context.args).strip()
    if not topic:
        await update.message.reply_text("Send a character after /v, like:\n/v Batman\n/v Venom")
        return

    DRAFT_SCRIPTS[chat_id] = {"topic": topic, "safe_name": topic[:40], "script": ""}
    combined = build_combined_feedback(chat_id)
    status = await update.message.reply_text(
        f"Rendering 10s motion test for '{topic}' (~45 sec)..."
    )
    try:
        await asyncio.to_thread(trigger_github_render_sync, chat_id, topic, combined, "video")
    except Exception as e:
        await status.edit_text(f"Failed to start render: {e}")


async def handle_clear_style(update: Update, context: ContextTypes.DEFAULT_TYPE):
    LEARNED_STYLE.pop(update.effective_chat.id, None)
    await update.message.reply_text("Cleared all learned reference styles.")


async def handle_reference_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    caption = (update.message.caption or "").strip()
    status = await update.message.reply_text("Studying your reference screenshot...")
    try:
        photo_file = await update.message.photo[-1].get_file()
        img_bytes = bytes(await photo_file.download_as_bytearray())
        style_note = await asyncio.to_thread(analyze_reference_image_sync, img_bytes, caption)
        LEARNED_STYLE.setdefault(chat_id, []).append(style_note)
        LEARNED_STYLE[chat_id] = LEARNED_STYLE[chat_id][-3:]
        await status.edit_text(
            f"Learned from your reference:\n\n{style_note}\n\n"
            "Now send /sb Batman to see the 6-panel storyboard, or /resetstyle to clear."
        )
    except Exception as e:
        await status.edit_text(f"Error learning from reference: {e}")


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text.strip()
    chat_id = update.effective_chat.id

    if chat_id in AWAITING_FEEDBACK:
        fb_ctx = AWAITING_FEEDBACK.pop(chat_id)
        topic = fb_ctx["topic"]
        mode = fb_ctx["mode"]
        LEARNED_STYLE.setdefault(chat_id, []).append(text)
        LEARNED_STYLE[chat_id] = LEARNED_STYLE[chat_id][-4:]
        combined = build_combined_feedback(chat_id)

        label = "6-panel Storyboard" if mode == "storyboard" else "10s Motion Test"
        status = await update.message.reply_text(
            f"Got it! Updating {label} for '{topic}' with your changes..."
        )
        try:
            await asyncio.to_thread(trigger_github_render_sync, chat_id, topic, combined, mode)
        except Exception as e:
            await status.edit_text(f"Failed to start render: {e}")
        return

    topic = text
    status = await update.message.reply_text(
        f"Writing full 10-minute script for: {topic}...\n(Tip: use /sb {topic} for storyboard only, or /v {topic} for 10s test)"
    )

    try:
        script = await asyncio.to_thread(generate_script_sync, topic)
    except Exception as e:
        await status.edit_text(f"Error generating script: {e}\n\nTry sending the topic again in a minute.")
        return

    word_count = len(script.split())
    est_minutes = round(word_count / 155, 1)
    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", topic).strip("_")[:40] or "script"
    DRAFT_SCRIPTS[chat_id] = {"topic": topic, "safe_name": safe_name, "script": script}

    txt_file = io.BytesIO(script.encode("utf-8"))
    txt_file.name = f"{safe_name}_script.txt"

    buttons = [
        [
            InlineKeyboardButton("Render Full 10-Min Video", callback_data="render_full"),
        ],
        [
            InlineKeyboardButton("Generate Storyboard", callback_data="render_storyboard"),
            InlineKeyboardButton("Render 10s Motion", callback_data="render_test"),
        ],
        [
            InlineKeyboardButton("Voiceover Only", callback_data="approve"),
            InlineKeyboardButton("Redo Script", callback_data="redo"),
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

    if query.data == "render_full":
        draft = DRAFT_SCRIPTS.get(chat_id)
        if not draft or not draft.get("script"):
            await query.message.reply_text("No script found—send a character/topic (without /v or /sb) first.")
            return
        combined = build_combined_feedback(chat_id)
        status = await query.message.reply_text(
            f"Starting FULL 10-minute render for '{draft['topic']}' on GitHub Actions!\n"
            "I'll text you progress updates and drop the MP4 download link here when it's done."
        )
        try:
            await asyncio.to_thread(
                trigger_full_render_sync, chat_id, draft["topic"], draft["script"], combined
            )
        except Exception as e:
            await status.edit_text(f"Failed to start full render: {e}")
        return

    if query.data in ("render_storyboard", "render_test"):
        draft = DRAFT_SCRIPTS.get(chat_id)
        if not draft:
            await query.message.reply_text("No active topic found—send /sb Batman to build a storyboard right away.")
            return
        mode = "storyboard" if query.data == "render_storyboard" else "video"
        label = "6-panel Storyboard (~25 sec)" if mode == "storyboard" else "10s Motion Test (~45 sec)"
        combined = build_combined_feedback(chat_id)
        status = await query.message.reply_text(f"Building {label} for '{draft['topic']}'...")
        try:
            await asyncio.to_thread(trigger_github_render_sync, chat_id, draft["topic"], combined, mode)
        except Exception as e:
            await status.edit_text(f"Failed to start render: {e}")
        return

    if query.data == "approve_visuals":
        await query.message.reply_text(
            "Visuals locked in! Send your character/topic (without /v or /sb) and tap 'Render Full 10-Min Video'."
        )
        return

    if query.data in ("storyboard_feedback", "visual_feedback"):
        draft = DRAFT_SCRIPTS.get(chat_id)
        topic = draft["topic"] if draft else "Batman"
        mode = "storyboard" if query.data == "storyboard_feedback" else "video"
        AWAITING_FEEDBACK[chat_id] = {"topic": topic, "mode": mode}
        await query.message.reply_text(
            "Reply with what you want changed (e.g., 'panel 2 villain should be Bane, panel 4 should be an alley') and I'll update it right away."
        )
        return

    if query.data == "approve":
        draft = DRAFT_SCRIPTS.get(chat_id)
        if not draft or not draft.get("script"):
            await query.message.reply_text("No script found—send a topic (without /sb or /v) first.")
            return

        script, topic, safe_name = draft["script"], draft["topic"], draft["safe_name"]
        chunks = chunk_script_for_tts(script)
        status = await query.message.reply_text(f"Generating Gemini voiceover (0/{len(chunks)} chunks)...")

        all_pcm = bytearray()
        silence_gap = b"\x00" * int(24000 * 2 * 0.25)
        try:
            for i, chunk in enumerate(chunks, start=1):
                pcm_bytes = await asyncio.to_thread(generate_gemini_tts_chunk_sync, chunk)
                all_pcm.extend(pcm_bytes)
                if i < len(chunks):
                    all_pcm.extend(silence_gap)
                    await asyncio.sleep(2.0)
                if i % 2 == 0 or i == len(chunks):
                    await status.edit_text(f"Generating Gemini voiceover ({i}/{len(chunks)} chunks)...")

            wav_file = pcm_to_wav_bytes(bytes(all_pcm), f"{safe_name}_voiceover.wav")
            await context.bot.send_audio(
                chat_id=chat_id,
                audio=wav_file,
                title=f"Behind The Mask - {topic}",
                reply_markup=InlineKeyboardMarkup(
                    [[InlineKeyboardButton("Render Full 10-Min Video", callback_data="render_full")]]
                ),
                write_timeout=180,
                read_timeout=180,
            )
            await status.delete()
        except Exception as e:
            await status.edit_text(f"Error generating voiceover: {e}")


def main():
    app = Application.builder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("sb", handle_storyboard_cmd))
    app.add_handler(CommandHandler("v", handle_quick_visual))
    app.add_handler(CommandHandler("resetstyle", handle_clear_style))
    app.add_handler(MessageHandler(filters.PHOTO, handle_reference_photo))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_handler(CallbackQueryHandler(handle_button))
    print("Bot is running...")
    app.run_polling()


if __name__ == "__main__":
    main()