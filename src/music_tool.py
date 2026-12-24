import asyncio
import base64
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import uuid
import time
from abc import ABC, abstractmethod
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Optional
from urllib.parse import urlparse

import aiohttp
import requests

if __name__ == "__main__":
    import sys

    sys.path.append(os.getcwd())

from src.config import Config
from src.music_light_design import prepare_light_design
from src.music_lights import (
    MusicAudioAnalysis,
    analyze_music_audio,
    load_cached_light_track,
    load_or_generate_light_track,
)
from src.server_utils import get_server_url
from src.tools import NonRetryableError, retry_async

if TYPE_CHECKING:
    from src.ai_models_with_tools import Tool

logger = logging.getLogger(__name__)
_DEFER_MUSIC_PLAYBACK = ContextVar("defer_music_playback", default=False)


def _music_success_prefix():
    return ("Music generated and saved (not playing)."
            if _DEFER_MUSIC_PLAYBACK.get() else "Music generated and playing.")

try:
    from pydub import AudioSegment

    HAS_PYDUB = True
except ImportError:
    HAS_PYDUB = False
    AudioSegment = None
    logger.info("pydub not installed, audio conversion disabled")

try:
    from mutagen.id3 import COMM, ID3, TALB, TCOM, TCON, TDRC, TENC, TIT2, TLEN, TPE1, TPE2, USLT
    from mutagen.mp3 import MP3

    HAS_MUTAGEN = True
except ImportError:
    HAS_MUTAGEN = False
    logger.info("mutagen not installed, MP3 metadata tagging disabled")


class MusicTool(ABC):
    def __init__(self, config: Config, response_player):
        self.config = config
        self.response_player = response_player
        self._cleanup_files = []

        self.music_dir = self._discover_music_folder()
        if self.music_dir:
            logger.info("Using music folder from cubie-server: %s", self.music_dir)
        else:
            self.music_dir = Path("/tmp/generated_music")
            logger.warning("cubie-server not found, using fallback: %s", self.music_dir)
            self.music_dir.mkdir(parents=True, exist_ok=True)

    @property
    @abstractmethod
    def provider_display_name(self) -> str:
        """Human-readable provider name for logs and tool descriptions."""

    @property
    @abstractmethod
    def required_api_key_env_var(self) -> str:
        """Environment variable name required by this provider."""

    @property
    @abstractmethod
    def filename_prefix(self) -> str:
        """Filename prefix used for generated MP3 files."""

    @property
    @abstractmethod
    def metadata_artist_name(self) -> str:
        """Artist string used for generated MP3 metadata."""

    @property
    def metadata_composer_name(self) -> str:
        return self.metadata_artist_name

    @property
    def metadata_genre(self) -> str:
        return "AI Generated"

    def _discover_music_folder(self) -> Optional[Path]:
        """Discover cubie-server and use its shared music folder when available."""
        server_url = get_server_url()

        try:
            logger.info("Discovering cubie-server at %s", server_url)
            response = requests.get(f"{server_url}/api/config/folders", timeout=5)

            if response.status_code != 200:
                logger.warning("cubie-server returned status %s", response.status_code)
                return None

            config = response.json()
            music_folder = config.get("music")
            if music_folder and os.path.exists(music_folder):
                logger.info("Server discovered. Music folder: %s", music_folder)
                return Path(music_folder)

            logger.warning(
                "cubie-server returned config but music folder is unavailable: %s",
                music_folder,
            )
        except requests.exceptions.RequestException:
            pass
        except Exception as exc:
            logger.warning("Error discovering music folder: %s", exc)

        return None

    def _refresh_music_library(self) -> bool:
        """Tell cubie-server to refresh its music library."""
        server_url = get_server_url()

        try:
            response = requests.post(f"{server_url}/api/refresh", timeout=5)
            if response.status_code == 200:
                result = response.json()
                logger.info("Music library refreshed (%s tracks)", result.get("count", "N/A"))
                return True

            logger.warning("Refresh returned status %s", response.status_code)
        except Exception as exc:
            logger.warning("Could not refresh library: %s", exc)

        return False

    def tool_definition(self) -> "Tool":
        from src.ai_models_with_tools import Tool, ToolParameter

        return Tool(
            name="generate_music",
            description=(
                f"Generate songs, melodies, instrumentals, and music using "
                f"{self.provider_display_name}. Before calling, ensure prompt describes only "
                "musical characteristics, with no artist or band names, even when the user "
                "explicitly requests their style. Translate artist references into musical "
                "traits before the first call. Put song lyrics only in the lyrics parameter."
            ),
            iterative=True,
            parameters=[
                ToolParameter(
                    name="prompt",
                    type="string",
                    description=(
                        "A detailed description of the music to generate. Prefer: genre or style, "
                        "tempo or BPM, mood, key or scale, instruments, structure, and production "
                        "details. Do not include artist or band names in the style description. "
                        "This applies even to names copied from the user's request or "
                        "generate_lyrics intent, including aliases, transliterations, and "
                        "artist-derived style labels. Replace those references with musical "
                        "characteristics (genre, instrumentation, vocals, mood, and production). "
                        "Check this before the first call; do not wait for a provider rejection. "
                        "Do not embed lyrics here; use the separate lyrics parameter. "
                        "Example: 'Lo-fi hip hop, 85 BPM, in C minor, Fender Rhodes piano "
                        "and vinyl crackle, nostalgic and dreamy. [Intro] mellow chords [Verse] "
                        "soft beat enters [Chorus] fuller sound.'"
                    ),
                ),
                ToolParameter(
                    name="lyrics",
                    type="string",
                    description=(
                        "Optional song lyrics. Use \\n for line breaks. You may add structure tags "
                        "like [Intro], [Verse], [Chorus], [Bridge], and [Outro]. Leave empty for "
                        "instrumental music. Preserve stress capitalization in lyrics returned "
                        "by generate_lyrics: Russian stressed syllables use uppercase letters "
                        "(for example, поДАрок). Do not lowercase them or replace them with +."
                    ),
                ),
                ToolParameter(
                    name="title",
                    type="string",
                    description="A short song title for the MP3 metadata. Supply a title, not a style description.",
                ),
                ToolParameter(
                    name="model",
                    type="string",
                    description="Optional provider-specific model override.",
                ),
                ToolParameter(
                    name="emotion",
                    type="object",
                    description=(
                        "Optional emotion dictionary with format: {'light': {'color': [R,G,B], "
                        "'behavior': 'continuous/blinking/breathing', 'brightness': "
                        "'dark/medium/bright', 'period': seconds}, 'voice': {'tone': 'plain/happy'}}"
                    ),
                ),
            ],
            required=["prompt"],
            processor=self.generate_music_async,
            rule_instructions={
                "russian": (
                    "Когда пользователь просит спеть, сыграть, создать, сгенерировать, сочинить "
                    "или написать музыку, используй инструмент generate_music. Триггеры: "
                    "'создай музыку', 'сгенерируй песню', 'сочини мелодию', 'сделай трек', "
                    "'создай музыку gemini', 'lyria'. Всегда уточни жанр, настроение, описание "
                    "или характеристики желаемой музыки перед генерацией. Не включай имена "
                    "исполнителей и названия групп в описание стиля в prompt. Если пользователь "
                    "ссылается на исполнителя, опиши вместо имени музыкальные характеристики: "
                    "жанр, инструменты, вокал, настроение и продакшен. Это правило действует, "
                    "даже если имя явно указано пользователем или сохранено в intent инструмента "
                    "generate_lyrics. Не копируй intent в prompt: исключи также псевдонимы, "
                    "транслитерации и прилагательные от имён исполнителей. Например, запрос "
                    "'в стиле Цоя (Кино)' передай как 'русский постпанк, минорная тональность, "
                    "ровный рок-бит, лаконичные электрогитары, низкий сдержанный мужской вокал'. "
                    "Перед самым первым вызовом проверь prompt на отсутствие имён и названий "
                    "групп; не жди отказа провайдера. Текст песни передавай только в lyrics, "
                    "не добавляй его в prompt. Если не попросили иначе "
                    "и нужна песня с текстом, добавь в prompt 'Мужской голос среднего возраста, "
                    "глубокий и теплый тембр'. После получения ответа обязательно сохрани текст "
                    "песни и локальный путь к файлу в память, используя формат: $remember: "
                    "Сгенерированная музыка: <описание из prompt>, текст: <lyrics>, файл: <путь>. "
                    "Удали из памяти через 24 часа.$."
                ),
                "english": (
                    "When user asks to sing, play, create, generate, compose, or write music, use "
                    "generate_music tool. Triggers: 'create music', 'generate song', 'compose "
                    "melody', 'make a track', 'create music with gemini', 'lyria'. Always ask for "
                    "genre, mood, description, or characteristics of the desired music before "
                    "generation. Do not include artist or band names in the style description in "
                    "prompt. If the user references an artist, describe the musical characteristics "
                    "instead: genre, instrumentation, vocals, mood, and production. This applies "
                    "even when explicitly requested by the user or preserved in generate_lyrics "
                    "intent. Do not copy intent into prompt; exclude aliases, transliterations, "
                    "and artist-derived style labels too. For example, translate 'in the style "
                    "of Tsoi (Kino)' into 'Russian post-punk, minor key, steady rock beat, sparse "
                    "electric guitars, low restrained male vocals'. Before the very first call, "
                    "check prompt for artist and band names; do not wait for a provider rejection. "
                    "Put song lyrics only in lyrics, never in prompt. "
                    "After receiving the tool response, save the lyrics and local file "
                    "path to memory using format: $remember: Generated music: <description from "
                    "prompt>, lyrics: <lyrics>, file: <path> Remove from memory in 24 hours$."
                ),
            },
        )

    def library_tool_definition(self) -> "Tool":
        from src.ai_models_with_tools import Tool, ToolParameter

        return Tool(
            name="play_music",
            description=(
                "Browse and play songs already saved in the local music library. Use this instead "
                "of generating new music when the user asks for an old, previous, saved, or "
                "existing song."
            ),
            iterative=True,
            parameters=[
                ToolParameter(
                    name="query",
                    type="string",
                    description=(
                        "Optional words from the title, description, lyrics, or filename. Leave "
                        "empty for requests like 'play the old song' to play the newest saved song."
                    ),
                ),
                ToolParameter(
                    name="action",
                    type="string",
                    description="Use 'play' to play a match or 'list' to browse matching songs.",
                ),
                ToolParameter(
                    name="emotion",
                    type="object",
                    description="Optional light/voice emotion dictionary for playback.",
                ),
            ],
            required=[],
            processor=self.play_music_async,
            rule_instructions={
                "russian": (
                    "Когда пользователь просит найти, перечислить или включить ранее созданную, "
                    "старую либо сохраненную песню, используй play_music, а не generate_music. "
                    "Для просьбы вроде 'включи старую' оставь query пустым."
                ),
                "english": (
                    "When the user asks to find, list, or play an old, previous, or saved song, "
                    "use play_music rather than generate_music. Leave query empty for requests "
                    "like 'play the old one'."
                ),
            },
        )

    def tool_definitions(self) -> list["Tool"]:
        return [self.tool_definition(), self.library_tool_definition()]

    @staticmethod
    def _music_files(music_dir: Path) -> list[Path]:
        extensions = {".mp3", ".wav", ".m4a", ".ogg", ".flac"}
        try:
            files = [
                path
                for path in music_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in extensions
            ]
        except OSError as exc:
            logger.warning("Could not browse music folder %s: %s", music_dir, exc)
            return []
        return sorted(files, key=lambda path: path.stat().st_mtime, reverse=True)

    @staticmethod
    def _searchable_music_text(path: Path) -> str:
        parts = [path.stem.replace("_", " ")]
        if HAS_MUTAGEN and path.suffix.lower() == ".mp3":
            try:
                tags = ID3(path)
                parts.extend(str(frame) for frame in tags.values())
            except Exception:
                pass
        return " ".join(parts).casefold()

    def _find_music(self, query: str) -> list[Path]:
        files = self._music_files(self.music_dir)
        words = [word for word in query.casefold().split() if word]
        if not words:
            return files

        scored = []
        for path in files:
            text = self._searchable_music_text(path)
            score = sum(1 for word in words if word in text)
            if score:
                scored.append((score, path.stat().st_mtime, path))
        scored.sort(reverse=True)
        return [path for _score, _mtime, path in scored]

    def _decode_mp3_to_wav(self, source: Path, target: Path) -> None:
        """Decode straight to disk, without allocating the full PCM in Python."""
        started_at = time.monotonic()
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            try:
                subprocess.run(
                    [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                     "-i", str(source), "-map", "0:a:0", "-vn", "-c:a", "pcm_s16le", str(target)],
                    check=True, capture_output=True, timeout=300,
                )
            except Exception:
                target.unlink(missing_ok=True)
                raise
            decoder = "ffmpeg"
        elif HAS_PYDUB:
            AudioSegment.from_mp3(source).export(target, format="wav")
            decoder = "pydub"
        else:
            raise RuntimeError("Neither ffmpeg nor pydub is installed")
        logger.info("Music PCM decoded: decoder=%s elapsed_sec=%.2f", decoder,
                    time.monotonic() - started_at)

    def _decode_existing_audio(self, path: Path) -> Path:
        playback_path = path
        if path.suffix.lower() != ".wav":
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                playback_path = Path(temp_file.name)
            try:
                if path.suffix.lower() == ".mp3":
                    self._decode_mp3_to_wav(path, playback_path)
                else:
                    if not HAS_PYDUB:
                        raise RuntimeError("pydub is not installed")
                    AudioSegment.from_file(path).export(playback_path, format="wav")
            except Exception:
                playback_path.unlink(missing_ok=True)
                raise
            self._cleanup_files.append(str(playback_path))

        return playback_path

    def _queue_existing_audio(self, path: Path, emotion) -> None:
        playback_path = self._decode_existing_audio(path)
        emotion = self._music_light_emotion(playback_path, path, emotion)
        self.response_player.add_music((emotion, str(playback_path), f"saved music: {path.stem}"))
        logger.info("Added saved music to playback queue: %s", path)

    async def play_music_async(self, parameters: dict) -> str:
        """Browse or play music already present in the shared library."""
        query = str(parameters.get("query", "") or "").strip()
        action = str(parameters.get("action", "play") or "play").strip().lower()
        matches = self._find_music(query)
        if not matches:
            return f"No saved music found matching: {query}" if query else "No saved music found"

        if action == "list":
            names = ", ".join(path.stem for path in matches[:10])
            return f"Saved music ({min(len(matches), 10)} shown): {names}"
        if action != "play":
            return "Error: action must be 'play' or 'list'"

        selected = matches[0]
        try:
            playback_path, analysis = await self._prepare_music_audio(
                selected, self._decode_existing_audio
            )
            emotion = await asyncio.to_thread(
                self._music_light_emotion, playback_path, selected, parameters.get("emotion"),
                analysis,
            )
            self.response_player.add_music(
                (emotion, str(playback_path), f"saved music: {selected.stem}")
            )
            logger.info("Added saved music to playback queue: %s", selected)
        except Exception as exc:
            logger.error("Could not play saved music %s: %s", selected, exc, exc_info=True)
            return f"Error playing saved music: {exc}"
        return f"Saved music queued after your spoken response: {selected.stem}"

    @staticmethod
    def _prompt_from_parameters(parameters: dict) -> str:
        prompt = parameters.get("prompt", "")
        return str(prompt).strip()

    @staticmethod
    def _safe_prompt_fragment(prompt: str) -> str:
        safe_prompt = "".join(c if c.isalnum() or c.isspace() else "_" for c in prompt[:30])
        return "_".join(safe_prompt.split()) or "generated_music"

    def _save_generated_audio(self, audio_data: bytes, prompt: str) -> Path:
        timestamp = int(time.time())
        safe_prompt = self._safe_prompt_fragment(prompt)
        mp3_path = self.music_dir / f"{self.filename_prefix}_{timestamp}_{uuid.uuid4().hex[:8]}_{safe_prompt}.mp3"

        with open(mp3_path, "wb") as handle:
            handle.write(audio_data)

        self._cleanup_files.append(str(mp3_path))
        logger.info("Saved MP3 file: %s", mp3_path)
        return mp3_path

    @staticmethod
    def _readable_lyrics(lyrics: str) -> str:
        """Remove structure tags and stress capitals for readable lyric metadata."""

        lines = []
        for line in lyrics.splitlines():
            line = re.sub(r"\[[^]\n]*\]", "", line).strip()
            if not line:
                if lines and lines[-1]:
                    lines.append("")
                continue
            line = re.sub(r"[А-Яа-яЁё]+", lambda m: m.group().lower(), line)
            line = re.sub(
                r"(^\s*|[.!?]\s+|[«\"])([а-яё])",
                lambda m: m[1] + m[2].upper(), line,
            )
            lines.append(line)
        return "\n".join(lines).strip()

    def _add_mp3_metadata(
        self,
        mp3_path: Path,
        prompt: str,
        lyrics: str = "",
        comment_lines: Optional[list[str]] = None,
        title: str = "",
    ) -> None:
        if not HAS_MUTAGEN:
            logger.info("Skipping metadata tags (mutagen not available)")
            return

        try:
            lyrics = self._readable_lyrics(lyrics)
            title = str(title or "").strip()
            if not title:
                lyric_lines = [
                    line.strip() for line in lyrics.splitlines()
                    if line.strip() and not line.strip().startswith("[")
                ]
                title = lyric_lines[0] if lyric_lines else "Generated instrumental"
            language = "und"
            if re.search(r"[А-Яа-яЁё]", lyrics):
                language = "rus"
            elif re.search(r"[A-Za-z]", re.sub(r"\[[^]]*\]", "", lyrics)):
                language_code = str(self.config.get("language_code", "en")).split("-")[0]
                language = {"en": "eng", "de": "deu", "pt": "por", "es": "spa", "fr": "fra"}.get(language_code, "und")
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
            comments = list(comment_lines or [])
            comments.extend([f"Prompt: {prompt}", f"Timestamp: {timestamp}"])

            audio_tag = ID3()
            audio_tag.add(TIT2(encoding=3, text=title))
            audio_tag.add(TPE1(encoding=3, text=[self.metadata_artist_name]))
            audio_tag.add(TPE2(encoding=3, text=[self.metadata_artist_name]))
            audio_tag.add(TCOM(encoding=3, text=[self.metadata_composer_name]))
            audio_tag.add(TALB(encoding=3, text=["Generated Music"]))
            audio_tag.add(TCON(encoding=3, text=[self.metadata_genre]))
            audio_tag.add(TDRC(encoding=3, text=[time.strftime("%Y")]))
            try:
                # Read the MPEG frame headers instead of decoding the whole track
                # once for metadata and then again for actual playback.
                duration_ms = round(MP3(mp3_path).info.length * 1000)
                audio_tag.add(TLEN(encoding=3, text=[str(duration_ms)]))
            except Exception as exc:
                logger.warning("Could not read MP3 duration for metadata: %s", exc)
            audio_tag.add(TENC(encoding=3, text=["Cubic"]))
            if lyrics:
                audio_tag.add(USLT(encoding=3, lang=language, desc="AI-generated lyrics", text=lyrics))
            audio_tag.add(COMM(encoding=3, desc="Comments", text=["\n".join(comments)]))
            audio_tag.save(mp3_path)
            logger.info("Added metadata tags to %s", mp3_path)
        except Exception as exc:
            logger.warning("Failed to add metadata tags: %s", exc)

    async def _prepare_music_audio(self, source_path: Path, decode):
        """Overlap decoding and local analysis with the artistic model request."""
        def decode_and_analyze():
            wav_path = decode(source_path)
            analysis = None
            if self.config.get("music_lights_enabled", True):
                try:
                    # Recheck after design finishes; a changed plan invalidates this cache.
                    if load_cached_light_track(source_path) is None:
                        started_at = time.monotonic()
                        analysis = analyze_music_audio(wav_path)
                        logger.info("Music light audio analysis elapsed_sec=%.2f",
                                    time.monotonic() - started_at)
                except Exception as exc:
                    logger.warning("Cannot analyze music lights for %s: %s", source_path, exc)
                    # Preserve ordinary playback without repeating a failed analysis.
                    analysis = MusicAudioAnalysis([], 0, 1, 1, 0, 0)
            return wav_path, analysis

        results = await asyncio.gather(
            prepare_light_design(source_path, self.config),
            asyncio.to_thread(decode_and_analyze),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result
        return results[1]

    def _music_light_emotion(self, wav_path: Path, source_path: Path, emotion, analysis=None):
        """Attach an automatic timeline, preserving ordinary playback on analysis failure."""
        if not self.config.get("music_lights_enabled", True):
            return emotion
        try:
            frames = load_or_generate_light_track(wav_path, source_path, analysis=analysis)
            if frames:
                result = dict(emotion or {})
                result["light_track"] = frames
                return result
        except Exception as exc:
            logger.warning("Cannot analyze music lights for %s: %s", source_path, exc)
        return emotion

    def _decode_generated_audio(self, mp3_path: Path) -> Path:
        logger.info("Decoding MP3 to WAV for playback")
        wav_path = mp3_path.with_suffix(".wav")
        self._decode_mp3_to_wav(mp3_path, wav_path)

        self._cleanup_files.append(str(wav_path))
        return wav_path

    def _queue_generated_audio(self, mp3_path: Path, emotion) -> None:
        wav_path = self._decode_generated_audio(mp3_path)
        emotion = self._music_light_emotion(wav_path, mp3_path, emotion)
        self.response_player.add_music((emotion, str(wav_path), "generated music"))
        logger.info("Added to playback queue: %s", wav_path)

    def _process_generated_audio(
        self,
        audio_data: bytes,
        prompt: str,
        lyrics: str = "",
        emotion=None,
        comment_lines: Optional[list[str]] = None,
        title: str = "",
        queue_audio: bool = True,
    ) -> Path:
        self._cleanup_temp_files()
        mp3_path = self._save_generated_audio(audio_data, prompt)
        self._add_mp3_metadata(
            mp3_path, prompt=prompt, lyrics=lyrics, comment_lines=comment_lines, title=title
        )
        self._refresh_music_library()
        if queue_audio and not _DEFER_MUSIC_PLAYBACK.get():
            self._queue_generated_audio(mp3_path, emotion)
        return mp3_path

    async def _process_generated_audio_async(self, **kwargs) -> Path:
        """Prepare design and audio concurrently, then queue the completed light score."""
        path = await asyncio.to_thread(self._process_generated_audio, **kwargs, queue_audio=False)
        if _DEFER_MUSIC_PLAYBACK.get():
            # Background work saves the existing provider result; never seize
            # the speaker or spend CPU decoding/analysing before playback.
            return path
        wav_path, analysis = await self._prepare_music_audio(path, self._decode_generated_audio)
        emotion = await asyncio.to_thread(
            self._music_light_emotion, wav_path, path, kwargs.get("emotion"), analysis
        )
        self.response_player.add_music((emotion, str(wav_path), "generated music"))
        logger.info("Added to playback queue: %s", wav_path)
        return path

    async def generate_music_background_async(self, parameters: dict) -> str:
        """Use the selected provider, saving its result without starting playback."""
        token = _DEFER_MUSIC_PLAYBACK.set(True)
        try:
            result = await self.generate_music_async(parameters)
            if not isinstance(result, str) or not result.startswith(_music_success_prefix()):
                return json.dumps({"ok": False})
            match = re.search(r"Local MP3: ([^\n]+)", result)
            if match is None:
                return json.dumps({"ok": False})
            path = Path(match.group(1)).resolve()
            if not path.is_file() or not path.is_relative_to(self.music_dir.resolve()):
                return json.dumps({"ok": False})
            return json.dumps({"ok": True, "saved_name": path.stem}, ensure_ascii=False)
        finally:
            _DEFER_MUSIC_PLAYBACK.reset(token)

    def _cleanup_temp_files(self) -> None:
        """Keep only the most recent 50 temp files."""
        if len(self._cleanup_files) <= 50:
            return

        files_to_remove = self._cleanup_files[:-50]
        for filepath in files_to_remove:
            try:
                if os.path.exists(filepath):
                    os.remove(filepath)
            except Exception as exc:
                logger.warning("Failed to remove temp file %s: %s", filepath, exc)

        self._cleanup_files = self._cleanup_files[-50:]

    def close(self) -> None:
        """Clean up resources."""

    @abstractmethod
    async def generate_music_async(self, parameters: dict) -> str:
        """Generate music and return a user-facing status string."""


class MiniMaxMusicTool(MusicTool):
    def __init__(self, config: Config, response_player):
        super().__init__(config, response_player)
        self.api_key = os.environ.get("MINIMAX_API_KEY")
        self.base_url = config.get("minimax_base_url", "https://api.minimax.io")

    @property
    def provider_display_name(self) -> str:
        return "MiniMax"

    @property
    def required_api_key_env_var(self) -> str:
        return "MINIMAX_API_KEY"

    @property
    def filename_prefix(self) -> str:
        return "music"

    @property
    def metadata_artist_name(self) -> str:
        return "MiniMax AI"

    @property
    def metadata_genre(self) -> str:
        return "Electronic"

    async def generate_music_async(self, parameters: dict) -> str:
        prompt = self._prompt_from_parameters(parameters)
        if not prompt:
            logger.error("Missing 'prompt' parameter")
            return "Error: 'prompt' is required"

        lyrics = str(parameters.get("lyrics", "") or "")
        emotion = parameters.get("emotion")
        if len(prompt) < 10:
            return "Error: 'prompt' should be at least 10 characters"
        if lyrics and len(lyrics) < 10:
            return "Error: 'lyrics' should be at least 10 characters"
        if not self.api_key:
            return "Error: MINIMAX_API_KEY environment variable is not set"

        model = str(
            parameters.get("model")
            or self.config.get("minimax_music_model", "music-2.6-free")
        ).strip()

        logger.info("Generating music with MiniMax: prompt=%r model=%s", prompt, model)

        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "output_format": "url",
            "audio_setting": {
                "sample_rate": 16000,
                "bitrate": 32000,
                "format": "mp3",
            },
        }
        if lyrics:
            payload["lyrics"] = lyrics
        else:
            payload["is_instrumental"] = True

        timeout = self.config.get("minimax_music_timeout", 600)

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.base_url.rstrip('/')}/v1/music_generation",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=timeout),
                ) as response:
                    response.raise_for_status()
                    response_text = await response.text()

                if not response_text.strip():
                    logger.error("MiniMax returned an empty response body")
                    return "Error: Music service returned an empty response"

                try:
                    result = json.loads(response_text)
                except json.JSONDecodeError:
                    logger.error("MiniMax returned non-JSON response: %s", response_text[:500])
                    return "Error: Music service returned an invalid response"

                if result is None:
                    logger.error("MiniMax returned JSON null response")
                    return "Error: Music service returned an empty JSON response"

                if "error" in result:
                    error_msg = result["error"]
                    logger.error("MiniMax API error: %s", error_msg)
                    return f"Error generating music: {error_msg}"

                base_resp = result.get("base_resp")
                if isinstance(base_resp, dict) and base_resp.get("status_code") not in (None, 0):
                    status_msg = base_resp.get("status_msg", "unknown error")
                    logger.error(
                        "MiniMax API returned error status %s: %s",
                        base_resp.get("status_code"),
                        status_msg,
                    )
                    return f"Error generating music: {status_msg}"

                audio_url = ((result.get("data") or {}).get("audio"))
                if not audio_url:
                    logger.error("No audio URL in MiniMax response: %s", response_text[:500])
                    return "Error: No audio URL received from API"

                logger.info("Received audio URL: %s", audio_url)
                async with session.get(audio_url) as download_response:
                    download_response.raise_for_status()
                    mp3_audio_data = await download_response.read()

                if not mp3_audio_data:
                    return "Error: No audio data received from API"

            mp3_path = await self._process_generated_audio_async(
                title=parameters.get("title", ""),
                audio_data=mp3_audio_data,
                prompt=prompt,
                lyrics=lyrics,
                emotion=emotion,
                comment_lines=[
                    "Generated by MiniMax AI",
                    f"Model: {model}",
                ],
            )
            return (
                f"{_music_success_prefix()} "
                f"Download URL (valid 24h): {audio_url}\nLocal MP3: {mp3_path}"
            )
        except aiohttp.ClientResponseError as exc:
            logger.error("MiniMax API returned HTTP %s: %s", exc.status, exc.message)
            return f"Error: MiniMax API returned HTTP {exc.status}: {exc.message}"
        except aiohttp.ClientError as exc:
            logger.error("HTTP request failed: %s", exc)
            return f"Error: Failed to connect to music generation API: {exc}"
        except Exception as exc:
            logger.error("Music generation failed: %s", exc, exc_info=True)
            return f"Error generating music: {exc}"


class GeminiMusicTool(MusicTool):
    def __init__(self, config: Config, response_player):
        super().__init__(config, response_player)
        self.api_key = os.environ.get("GEMINI_API_KEY")
        self.base_url = config.get(
            "gemini_base_url", "https://generativelanguage.googleapis.com"
        )

    @property
    def provider_display_name(self) -> str:
        return "Gemini"

    @property
    def required_api_key_env_var(self) -> str:
        return "GEMINI_API_KEY"

    @property
    def filename_prefix(self) -> str:
        return "gemini_music"

    @property
    def metadata_artist_name(self) -> str:
        return "Gemini Lyria"

    @property
    def metadata_composer_name(self) -> str:
        return "Google Gemini"

    async def generate_music_async(self, parameters: dict) -> str:
        prompt = self._prompt_from_parameters(parameters)
        if not prompt:
            return "Error: 'prompt' is required"
        if len(prompt) < 10:
            return "Error: 'prompt' should be at least 10 characters"
        if not self.api_key:
            return "Error: GEMINI_API_KEY environment variable is not set"

        lyrics = str(parameters.get("lyrics", "") or "")
        if lyrics:
            prompt = f"{prompt}\n\nLyrics:\n{lyrics}"

        model = str(
            parameters.get("model")
            or self.config.get("gemini_music_model", "lyria-3-pro-preview")
        ).strip()
        emotion = parameters.get("emotion")
        timeout = self.config.get("gemini_music_timeout", 600)

        logger.info("Generating music with Gemini: prompt=%r model=%s", prompt, model)

        try:
            async with aiohttp.ClientSession() as session:
                url = f"{self.base_url.rstrip('/')}/v1beta/models/{model}:generateContent"
                payload = {
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {
                        "responseModalities": ["AUDIO", "TEXT"],
                    },
                }

                async with session.post(
                    url,
                    headers={
                        "x-goog-api-key": self.api_key,
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=timeout),
                ) as response:
                    response.raise_for_status()
                    response_text = await response.text()

            if not response_text.strip():
                logger.error("Gemini returned an empty response body")
                return "Error: Music service returned an empty response"

            try:
                result = json.loads(response_text)
            except json.JSONDecodeError:
                logger.error("Gemini returned non-JSON: %s", response_text[:500])
                return "Error: Music service returned an invalid response"

            if "error" in result:
                error_msg = result["error"].get("message", str(result["error"]))
                logger.error("Gemini API error: %s", error_msg)
                return f"Error generating music: {error_msg}"

            audio_data = None
            lyrics_text = ""
            candidates = result.get("candidates", [])
            if not candidates:
                logger.error("No candidates in Gemini response: %s", response_text[:500])
                return "Error: No audio candidates in API response"

            parts = candidates[0].get("content", {}).get("parts", [])
            for part in parts:
                inline_data = part.get("inlineData") or part.get("inline_data")
                if inline_data and inline_data.get("data"):
                    audio_data = base64.b64decode(inline_data["data"])
                elif "text" in part:
                    lyrics_text = part["text"]

            if not audio_data:
                logger.error("No inlineData audio found in Gemini response: %s", response_text[:500])
                return "Error: No audio data received from API"

            mp3_path = await self._process_generated_audio_async(
                title=parameters.get("title", ""),
                audio_data=audio_data,
                prompt=prompt,
                lyrics=lyrics_text,
                emotion=emotion,
                comment_lines=[
                    "Generated by Google Gemini Lyria",
                    f"Model: {model}",
                ],
            )

            result_msg = f"{_music_success_prefix()} Local MP3: {mp3_path}"
            if lyrics_text:
                result_msg += f"\nGenerated lyrics/description:\n{lyrics_text}"
            return result_msg
        except aiohttp.ClientResponseError as exc:
            logger.error("HTTP error from Gemini API: %s %s", exc.status, exc.message)
            return f"Error: Gemini API returned HTTP {exc.status}: {exc.message}"
        except aiohttp.ClientError as exc:
            logger.error("HTTP request failed: %s", exc)
            return f"Error: Failed to connect to Gemini music API: {exc}"
        except Exception as exc:
            logger.error("Music generation failed: %s", exc, exc_info=True)
            return f"Error generating music: {exc}"


class ElevenLabsMusicTool(MusicTool):
    def __init__(self, config: Config, response_player):
        super().__init__(config, response_player)
        self.api_key = os.environ.get("ELEVENLABS_API_KEY")
        self.base_url = config.get("elevenlabs_music_base_url", "https://api.elevenlabs.io")

    @property
    def provider_display_name(self) -> str:
        return "ElevenLabs"

    @property
    def required_api_key_env_var(self) -> str:
        return "ELEVENLABS_API_KEY"

    @property
    def filename_prefix(self) -> str:
        return "elevenlabs_music"

    @property
    def metadata_artist_name(self) -> str:
        return "ElevenLabs Music"

    async def generate_music_async(self, parameters: dict) -> str:
        prompt = self._prompt_from_parameters(parameters)
        if not prompt:
            return "Error: 'prompt' is required"
        if len(prompt) < 10:
            return "Error: 'prompt' should be at least 10 characters"
        if not self.api_key:
            return "Error: ELEVENLABS_API_KEY environment variable is not set"

        lyrics = str(parameters.get("lyrics", "") or "")
        # ElevenLabs accepts lyrics inside its prompt, rather than as a separate field.
        api_prompt = f"{prompt}\n\nSing these lyrics:\n{lyrics}" if lyrics else prompt
        if len(api_prompt) > 4100:
            return "Error: ElevenLabs prompt including lyrics must not exceed 4100 characters"

        model = str(
            parameters.get("model") or self.config.get("elevenlabs_music_model", "music_v1")
        ).strip()
        logger.info("Generating music: provider=ElevenLabs model=%s", model)
        logger.info("Music style prompt:\n%s", prompt)
        payload = {"prompt": api_prompt, "model_id": model, "force_instrumental": not bool(lyrics)}
        music_length_ms = self.config.get("elevenlabs_music_length_ms")
        if music_length_ms is not None:
            if (
                isinstance(music_length_ms, bool)
                or not isinstance(music_length_ms, int)
                or not 3000 <= music_length_ms <= 600000
            ):
                return "Error: elevenlabs_music_length_ms must be an integer between 3000 and 600000"
            payload["music_length_ms"] = music_length_ms

        timeout = self.config.get("elevenlabs_music_timeout", 600)

        @retry_async(max_retries=3, initial_retry_delay=2)
        async def request_audio(session):
            try:
                async with session.post(
                    f"{self.base_url.rstrip('/')}/v1/music",
                    headers={"xi-api-key": self.api_key, "Content-Type": "application/json"},
                    params={"output_format": "mp3_44100_128"},
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=timeout),
                ) as response:
                    if response.status >= 400:
                        error_text = await response.text()
                        try:
                            error = json.loads(error_text)
                            detail = error.get("detail", error) if isinstance(error, dict) else error
                            if isinstance(detail, dict):
                                code = detail.get("status") or detail.get("code") or detail.get("type")
                                message = detail.get("message", str(detail))
                                error_text = f"{code}: {message}" if code else str(message)
                            else:
                                error_text = str(detail)
                        except json.JSONDecodeError:
                            pass
                        message = f"ElevenLabs API returned HTTP {response.status}: {error_text[:1000]}"
                        retry_after = response.headers.get("Retry-After")
                        if retry_after:
                            message += f" (Retry-After: {retry_after})"
                        logger.error("%s", message)
                        if response.status in {429, 500, 502, 503, 504}:
                            raise aiohttp.ClientResponseError(
                                response.request_info, response.history,
                                status=response.status, message=message.split(": ", 1)[1],
                                headers=response.headers,
                            )
                        raise NonRetryableError(message)
                    response.raise_for_status()
                    return await response.read()

            except aiohttp.ClientResponseError as exc:
                if exc.status in {429, 500, 502, 503, 504}:
                    raise
                raise NonRetryableError(
                    f"ElevenLabs API returned HTTP {exc.status}: {exc.message}"
                ) from exc
            except NonRetryableError:
                raise
            except Exception as exc:
                # A timeout or broken response may follow a successful paid generation.
                raise NonRetryableError(f"Failed to connect to ElevenLabs music API: {exc}") from exc

        try:
            async with aiohttp.ClientSession() as session:
                audio_data = await request_audio(session)

            if not audio_data:
                return "Error: No audio data received from API"

            mp3_path = await self._process_generated_audio_async(
                title=parameters.get("title", ""),
                audio_data=audio_data,
                prompt=prompt,
                lyrics=lyrics,
                emotion=parameters.get("emotion"),
                comment_lines=["Generated by ElevenLabs Music", f"Model: {model}"],
            )
            return f"{_music_success_prefix()} Local MP3: {mp3_path}"
        except NonRetryableError as exc:
            logger.error("%s", exc)
            return f"Error: {exc}"
        except aiohttp.ClientResponseError as exc:
            logger.error("ElevenLabs API returned HTTP %s: %s", exc.status, exc.message)
            return f"Error: ElevenLabs API returned HTTP {exc.status}: {exc.message}"
        except aiohttp.ClientError as exc:
            logger.error("ElevenLabs music request failed: %s", exc)
            return f"Error: Failed to connect to ElevenLabs music API: {exc}"
        except Exception as exc:
            logger.error("ElevenLabs music generation failed: %s", exc, exc_info=True)
            return f"Error generating music: {exc}"



class MurekaMusicTool(MusicTool):
    """Mureka 9.5 through fal's durable queue, with a single paid submission."""

    SONG_ENDPOINT = "mureka/v9.5/generate/song"
    INSTRUMENTAL_ENDPOINT = "mureka/v9.5/generate/instrumental"
    QUEUE_URL = "https://queue.fal.run"
    ESTIMATED_PRICE_USD = 0.15  # supplied lyrics or dedicated instrumental endpoint

    def __init__(self, config: Config, response_player):
        super().__init__(config, response_player)
        self.api_key = (os.environ.get("FAL_KEY") or "").strip() or None

    @property
    def provider_display_name(self) -> str:
        return "Mureka 9.5 (fal), with ElevenLabs fallback"

    @property
    def required_api_key_env_var(self) -> str:
        return "FAL_KEY"

    @property
    def filename_prefix(self) -> str:
        return "mureka_music"

    @property
    def metadata_artist_name(self) -> str:
        return "Mureka 9.5"

    def tool_definition(self) -> "Tool":
        from src.ai_models_with_tools import ToolParameter

        definition = super().tool_definition()
        definition.parameters.append(ToolParameter(
            name="gender", type="string",
            description="Optional preferred vocal gender, male or female; omit for instrumentals.",
        ))
        definition.rule_instructions["english"] += (
            " Keep the style prompt under 1024 characters and pass the complete lyrics separately "
            "(up to 5000 characters); omit lyrics only for instrumentals. If a Mureka result says "
            "a paid generation may already exist, do not call generate_music again automatically. "
            "Explain the uncertainty and wait for the user's explicit new-generation request."
        )
        definition.rule_instructions["russian"] += (
            " Описание стиля — до 1024 знаков, полный текст отдельно — до 5000 знаков; "
            "оставь lyrics пустым только для инструментальной музыки. Если результат Mureka "
            "говорит, что платный запрос мог быть принят, не повторяй generate_music автоматически. "
            "Объясни неопределённость и дождись явной просьбы пользователя о новой генерации."
        )
        return definition

    async def _fallback(self, parameters: dict, reason: str) -> str:
        # Never run a second paid provider if fal may already have accepted a job.
        logger.warning("Mureka unavailable before acceptance (%s); using ElevenLabs fallback", reason)
        fallback = ElevenLabsMusicTool(self.config, self.response_player)
        fallback.music_dir = self.music_dir
        params = dict(parameters)
        params.pop("model", None)
        result = await fallback.generate_music_async(params)
        return result if result.startswith("Error:") else f"{result} (ElevenLabs fallback: {reason})"

    @staticmethod
    def _queue_url_is_trusted(url: str) -> bool:
        parsed = urlparse(url)
        return parsed.scheme == "https" and parsed.netloc == "queue.fal.run"

    @staticmethod
    def _media_url_is_trusted(url: str) -> bool:
        parsed = urlparse(url)
        host = parsed.hostname or ""
        return (
            parsed.scheme == "https" and not parsed.username and not parsed.password
            and (host == "fal.media" or host.endswith(".fal.media"))
        )

    async def generate_music_async(self, parameters: dict) -> str:
        prompt = self._prompt_from_parameters(parameters)
        lyrics = str(parameters.get("lyrics", "") or "")
        has_lyrics = bool(lyrics.strip())
        if not prompt or len(prompt) > 1024:
            return "Error: Mureka requires a style prompt of 1–1024 characters"
        if len(lyrics) > 5000:
            return "Error: Mureka lyrics must not exceed 5000 characters"
        model = str(parameters.get("model") or "mureka-9.5").strip().lower()
        if model not in ("mureka-9.5", "mureka/v9.5", "mureka", "fal"):
            return "Error: configured Mureka model is 9.5; use it or change the provider in config"

        endpoint = self.SONG_ENDPOINT if has_lyrics else self.INSTRUMENTAL_ENDPOINT
        # Using a separate instrumental endpoint avoids prompt-to-song automatic lyrics
        # ($0.50/song) and keeps the $0.15 per-track estimate.
        payload = {"prompt": prompt, "num_outputs": 1, "output_format": "mp3"}
        if has_lyrics:
            payload["lyrics"] = lyrics
            duration = self.config.get("mureka_music_duration")
            if duration is not None:
                if isinstance(duration, bool) or not isinstance(duration, int) or not 120 <= duration <= 300:
                    return "Error: mureka_music_duration must be an integer between 120 and 300 seconds"
                payload["duration"] = duration
            gender = parameters.get("gender") or self.config.get("mureka_music_gender")
            if gender is not None:
                if gender not in ("male", "female"):
                    return "Error: Mureka vocal gender must be male or female"
                payload["gender"] = gender

        if not self.api_key:
            return await self._fallback(parameters, "FAL_KEY missing")
        timeout = self.config.get("mureka_music_timeout", 600)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            return "Error: mureka_music_timeout must be positive"

        started = time.monotonic()
        request_id = None
        headers = {"Authorization": f"Key {self.api_key}", "Content-Type": "application/json"}
        logger.info("Generating music: provider=Mureka 9.5 model=%s estimated_cost_usd=%.2f",
                    endpoint, self.ESTIMATED_PRICE_USD)
        logger.info("Music style prompt:\n%s", prompt)
        try:
            async with aiohttp.ClientSession() as session:
                # No POST retries: a transport failure can mean a paid job was accepted.
                async with session.post(
                    f"{self.QUEUE_URL}/{endpoint}", headers=headers, json=payload,
                    timeout=aiohttp.ClientTimeout(total=min(timeout, 30)), allow_redirects=False,
                ) as response:
                    if response.status in (401, 402, 403, 429):
                        return await self._fallback(parameters, f"fal rejected submission (HTTP {response.status})")
                    if not 200 <= response.status < 300:
                        return f"Error: fal submission returned HTTP {response.status}; no automatic retry"
                    job = await response.json()
                request_id = str(job["request_id"])
                if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", request_id):
                    raise ValueError("Invalid fal request ID")
                status_url = str(job["status_url"])
                result_url = str(job["response_url"])
                if not self._queue_url_is_trusted(status_url) or not self._queue_url_is_trusted(result_url):
                    raise ValueError("Untrusted fal queue URL")
                logger.info("Mureka queued: request_id=%s", request_id)

                async def fetch_json(url):
                    async with session.get(url, headers=headers, allow_redirects=False,
                                           timeout=aiohttp.ClientTimeout(total=30)) as resp:
                        if not 200 <= resp.status < 300:
                            raise NonRetryableError(f"fal job lookup HTTP {resp.status}")
                        return await resp.json()

                async def wait_result():
                    while True:
                        status = (await fetch_json(status_url)).get("status")
                        if status == "COMPLETED":
                            return await fetch_json(result_url)
                        if status not in ("IN_QUEUE", "IN_PROGRESS"):
                            raise NonRetryableError("fal job did not complete successfully")
                        await asyncio.sleep(2)

                output = await asyncio.wait_for(wait_result(), timeout=timeout)
                audio = output.get("audio") or {}
                media_url = str(audio.get("url") or "")
                if not self._media_url_is_trusted(media_url):
                    raise ValueError("No trusted fal audio URL returned")
                # Download public CDN media without ever forwarding FAL_KEY.
                async with session.get(media_url, allow_redirects=False,
                                       timeout=aiohttp.ClientTimeout(total=60)) as response:
                    if not 200 <= response.status < 300:
                        raise NonRetryableError(f"fal audio download HTTP {response.status}")
                    audio_data = await response.read()
                if not audio_data:
                    raise ValueError("No audio data received from fal")

            elapsed = time.monotonic() - started
            logger.info("Mureka music received: request_id=%s elapsed_s=%.2f estimated_cost_usd=%.2f",
                        request_id, elapsed, self.ESTIMATED_PRICE_USD)
            mp3_path = await self._process_generated_audio_async(
                title=parameters.get("title", ""), audio_data=audio_data, prompt=prompt,
                lyrics=lyrics, emotion=parameters.get("emotion"),
                comment_lines=["Generated by Mureka 9.5 via fal", f"Model: {endpoint}",
                               f"Request ID: {request_id}", f"Generation time: {elapsed:.2f} seconds",
                               f"Estimated cost: USD {self.ESTIMATED_PRICE_USD:.2f}"],
            )
            return f"{_music_success_prefix()} Local MP3: {mp3_path}"
        except Exception as exc:
            # Do not log URLs, response bodies, headers or credentials from provider errors.
            logger.error("Mureka generation failed: request_id=%s error_type=%s",
                         request_id or "unknown", type(exc).__name__)
            return (
                "Error: Mureka generation could not be confirmed or retrieved. "
                f"Request ID: {request_id or 'unknown'}. "
                "No automatic fallback or retry because a paid generation may already exist."
            )


def normalize_music_provider(provider: Optional[str]) -> str:
    normalized = str(provider or "minimax").strip().lower()
    if normalized in {"minimax", "mini max"}:
        return "minimax"
    if normalized in {"gemini", "google", "lyria"}:
        return "gemini"
    if normalized in {"elevenlabs", "eleven labs", "eleven_labs"}:
        return "elevenlabs"
    if normalized in {"mureka", "mureka-9.5", "fal"}:
        return "mureka"
    raise ValueError(
        f"Unsupported music_tool_provider: {provider}. Expected 'gemini', 'minimax', 'elevenlabs', or 'mureka'."
    )


def create_music_tool(config: Config, response_player) -> MusicTool:
    provider = normalize_music_provider(config.get("music_tool_provider", "minimax"))
    if provider == "gemini":
        return GeminiMusicTool(config, response_player)
    if provider == "elevenlabs":
        return ElevenLabsMusicTool(config, response_player)
    if provider == "mureka":
        if not (os.environ.get("FAL_KEY") or "").strip():
            logger.warning("FAL_KEY missing at startup; selecting ElevenLabs without initializing Mureka")
            return ElevenLabsMusicTool(config, response_player)
        logger.info("Music provider selected at startup: Mureka 9.5 (fal)")
        return MurekaMusicTool(config, response_player)
    return MiniMaxMusicTool(config, response_player)


class MockResponsePlayer:
    """Mock ResponsePlayer for testing."""

    def __init__(self):
        self.queue = []

    def add(self, item):
        self.queue.append(item)
        logger.info("Added to playback queue: %s", item[2] if len(item) > 2 else "audio")

    def add_music(self, item):
        self.add(item)


async def main():
    logger.info("Starting music tool test...")

    config = Config()
    response_player = MockResponsePlayer()
    tool = create_music_tool(config, response_player=response_player)

    required_env_var = tool.required_api_key_env_var
    if not os.environ.get(required_env_var):
        print(f"Error: {required_env_var} environment variable not set")
        print(f"Please set it with: export {required_env_var}=your_api_key")
        return

    try:
        result = await tool.generate_music_async(
            {
                "prompt": "русский постпанк",
                "lyrics": """[Verse 1]
СЕрый асФАЛЬТ у паНЕЛЬных доМОВ,
ВЕтер каЧАет пуСТУю каЧЕЛЬ.
ЩЁЛкают КОГти по МЁРЗлой земЛЕ,
ПУдель уПРЯмо ИХ ТЯнет впеРЁД.
ДЕвочка МОЛча за НИМ поспеШИТ,
МАма с паКЕТом иДЁТ позаДИ.

[Chorus]
ЖЁЛтая ЛЕНта руЛЕТки хруСТИТ,
СЛОВно наТЯнутый ПРОвод.
ПУдель — как МАленький ВЕЧный моТОР,
ОН ТАЩит ИХ ЧЕрез ГОрод.
ЖЁЛтая ЛЕНта руЛЕТки хруСТИТ,
СЛОВно наТЯнутый ПРОвод.
ПУдель — как МАленький ВЕЧный моТОР,
ОН ТАЩит ИХ ЧЕрез ГОрод.

[Verse 2]
МАма неСЁТ из киОСка баТОН,
СМОТрит на СТРЕЛки наРУЧных чаСОВ.
ДЕвочка ХОЧет пойТИ в НОвый ДВОР,
ТЯнет за КУРТку, уСКОрив СВОЙ ШАГ.
ПУдель обНЮхал беТОНный заБОР,
ЖДЁТ, ЧТОбы СНОва ПРОДОЛжить СВОЙ ПУТЬ.

[Chorus]
ЖЁЛтая ЛЕНта руЛЕТки хруСТИТ,
СЛОВно наТЯнутый ПРОвод.
ПУдель — как МАленький ВЕЧный моТОР,
ОН ТАЩит ИХ ЧЕрез ГОрод.
ЖЁЛтая ЛЕНта руЛЕТки хруСТИТ,
СЛОВно наТЯнутый ПРОвод.
ПУдель — как МАленький ВЕЧный моТОР,
ОН ТАЩит ИХ ЧЕрез ГОрод.

[Verse 3]
загоРЯТся ФАры проЕЗжих маШИН,
ВЕчер лоЖИТся на МАленький СКВЕР.
ТРОе шаГАют в СВОЙ ПЯтый подъЕЗД,
МАма отКРОет тяЖЁлую ДВЕРЬ.
КРАСная КУРТка, паКЕТ и клюЧИ,
ГРОМко заЩЁЛКнулся НОвый заМОК.

[Outro]
ПУдель уЛЁГся в ТЁМном уГЛУ.
ЛЕНта руЛЕТки сверНУлась в клуБОК.
ЗАВтра ИМ СНОва ИДТИ В ЭТОТ ДВОР.
ЗАВтра ЗаПУСтится ВЕЧный моТОР.""",
            }
        )
        print(f"\n{'=' * 60}")
        print(f"Result: {result}")
        print(f"{'=' * 60}\n")
        if result.startswith("Error"):
            raise SystemExit(1)
    except Exception as exc:
        logger.error("Music tool test failed: %s", exc, exc_info=True)
        print(f"\nError: {exc}\n")


if __name__ == "__main__":
    import asyncio

    from dotenv import load_dotenv

    load_dotenv()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    asyncio.run(main())
