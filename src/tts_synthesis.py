"""Shared length-aware synthesis for conversation and queued announcements."""
import logging
import os
import tempfile

import aiohttp

from .response_metadata import strip_service_metadata
from .speech_markup import normalize_pause_markup, render_pause_markup, strip_pause_markup
from .tools import combine_audio_files, split_long_sentence
from .tts_engine import Language, Tone, TTSEngine

logger = logging.getLogger(__name__)


async def _synthesize_with_length_limit(
    session: aiohttp.ClientSession,
    engine: TTSEngine,
    text: str,
    filename: str,
    tone: Tone,
    lang: Language,
) -> bool:
    """Respect each engine's request limit and combine successful chunks in order."""
    # Each attempt renders from canonical text; fallback must not inherit the
    # first provider's SSML/audio tags. Limits apply to the rendered request.
    text = render_pause_markup(text, getattr(engine, "pause_format", "plain"))
    if not text.strip():
        return False
    max_length = engine.max_text_length()
    if max_length <= 0 or len(text) <= max_length:
        return await engine.synthesize_async(session, text, filename, tone, lang)

    chunks = split_long_sentence(text, max_length)
    logger.info(
        "Splitting %s characters into %s TTS requests (limit %s)",
        len(text), len(chunks), max_length,
    )
    with tempfile.TemporaryDirectory() as directory:
        chunk_files = []
        for index, chunk in enumerate(chunks):
            chunk_file = os.path.join(directory, f"chunk_{index}.wav")
            if not await engine.synthesize_async(session, chunk, chunk_file, tone, lang):
                return False
            chunk_files.append(chunk_file)
        combine_audio_files(chunk_files, filename)
    return True


async def synthesize_with_fallback(
    session: aiohttp.ClientSession,
    tts_engine: TTSEngine,
    fallback_tts_engine: TTSEngine,
    response_text: str,
    audio_file_name: str,
    tone: Tone,
    lang: Language,
) -> bool:
    """
    Attempt to synthesize speech, falling back to a secondary engine if necessary.

    Args:
        session (aiohttp.ClientSession): The aiohttp session for making requests.
        tts_engine (TTSEngine): The primary TTS engine to use.
        fallback_tts_engine (TTSEngine): The fallback TTS engine to use if the primary fails.
        response_text (str): The text to synthesize.
        audio_file_name (str): The name of the audio file to save the synthesized speech.
        tone (Tone): The tone to use for speech synthesis.
        lang (Language): The language to use for speech synthesis.

    Returns:
        bool: True if synthesis was successful, False otherwise.
    """
    response_text = normalize_pause_markup(strip_service_metadata(response_text))
    if not strip_pause_markup(response_text, log_errors=False).strip():
        return False
    logger.debug(
        f"synthesize_with_fallback. text: {response_text}, file: {audio_file_name}, tone: {tone}, lang: {lang}"
    )
    try:
        if await _synthesize_with_length_limit(
            session, tts_engine, response_text, audio_file_name, tone, lang
        ):
            logger.debug(f"Synthesis {audio_file_name} completed")
            return True
        logger.warning(
            f"Primary TTS engine failed for file: {audio_file_name}. Trying fallback engine."
        )
    except Exception as e:
        logger.error(f"Error synthesizing speech for file {audio_file_name}: {str(e)}")
        logger.warning("Primary TTS raised exception, trying fallback engine.")

    try:
        if await _synthesize_with_length_limit(
            session, fallback_tts_engine, response_text, audio_file_name, tone, lang
        ):
            logger.info(f"Fallback TTS engine succeeded for file: {audio_file_name}")
            return True
    except Exception as e:
        logger.error(f"Fallback TTS also failed for file {audio_file_name}: {str(e)}")

    logger.error(f"Speech synthesis failed for file: {audio_file_name}")
    return False
