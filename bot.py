import io
import os
import wave
from google import genai
from google.genai import types
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

# Set these as environment variables (never hardcode them in public repos)
TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

client = genai.Client(api_key=GEMINI_API_KEY)

# Stores the latest draft script per chat
DRAFT_SCRIPTS = {}

SYSTEM_PROMPT = (
    "You write gripping, second-person comic lore scripts for the YouTube channel "
    "'Behind the Mask' (style: 'Your Life as Spider-Man'). "
    "Output ONLY the raw spoken narration—no stage directions, no timestamps, no titles."
)


def pcm_to_wav_bytes(pcm_data: bytes, sample_rate: int = 24000) -> io.BytesIO:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_data)
    buf.seek(0)
    buf.name = "voiceover.wav"
    return buf


async def handle_topic(update: Update, context: ContextTypes.DEFAULT_TYPE):
    topic = update.message.text.strip()
    chat_id = update.effective_chat.id
    await update.message.reply_text(f"Writing script for: {topic}...")

    response = client.models.generate_content(
        model="gemini-helium",
        contents=f"Write a tight, high-retention intro and Act 1 script about: {topic}",
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
    )

    script = response.text.strip()
    DRAFT_SCRIPTS[chat_id] = script

    buttons = [
        [
            InlineKeyboardButton("Approve & Make Voiceover", callback_data="approve"),
            InlineKeyboardButton("Redo Script", callback_data="redo"),
        ]
    ]
    await update.message.reply_text(
        script[:4000],  # Telegram message limit
        reply_markup=InlineKeyboardMarkup(buttons),
    )


async def handle_button(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    chat_id = query.message.chat_id

    if query.data == "redo":
        await query.message.reply_text("Send the topic again with any tweaks you want.")
        return

    if query.data == "approve":
        script = DRAFT_SCRIPTS.get(chat_id)
        if not script:
            await query.message.reply_text("No script found—send a topic first.")
            return

        await query.message.reply_text("Generating Gemini voiceover...")

        tts_response = client.models.generate_content(
            model="gemini-3.8-flash-tts",
            contents=script,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name="Charon"  # Swap for Puck, Fenrir, Kore, etc.
                        )
                    )
                ),
            ),
        )

        pcm_bytes = tts_response.candidates[0].content.parts[0].inline_data.data
        wav_file = pcm_to_wav_bytes(pcm_bytes)

        await context.bot.send_audio(
            chat_id=chat_id,
            audio=wav_file,
            title="Behind The Mask - Voiceover",
        )


def main():
    app = Application.builder().token(TELEGRAM_TOKEN).build()
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_topic))
    app.add_handler(CallbackQueryHandler(handle_button))
    print("Bot is running...")
    app.run_polling()


if __name__ == "__main__":
    main()