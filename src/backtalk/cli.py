import argparse
import asyncio
import os
import shlex
import signal
import sys
from pathlib import Path
from typing import Protocol

from backtalk import kokoro, models
from backtalk.server import PATH, listening
from backtalk.session import Voice
from backtalk.speak import SpeakError, SpeakWorker, Speech

HOST = "0.0.0.0"  # noqa: S104 — it runs in a container; the host publishes it on one address
PORT = 8765


class _ClosableSpeaker(Protocol):
    async def speak(self, text: str) -> Speech: ...

    async def close(self) -> None: ...


def _build_speaker(cache: Path, execution_providers: list[str]) -> _ClosableSpeaker:
    speak = os.environ.get("BACKTALK_SPEAK")
    voice_env = os.environ.get("BACKTALK_VOICE")
    if speak and voice_env:
        raise SystemExit("set either BACKTALK_VOICE (Kokoro) or BACKTALK_SPEAK (Chimera), not both")
    if speak:
        if not Path(speak).is_file():
            raise SystemExit(f"BACKTALK_SPEAK is {speak!r}, which isn't a file")
        try:
            flags = shlex.split(os.environ.get("BACKTALK_SPEAK_FLAGS", ""))
        except ValueError as error:
            raise SystemExit(f"BACKTALK_SPEAK_FLAGS can't be read as flags: {error}") from None
        # The speak build checks its own flags, so a wrong one stops the worker's first word below.
        return SpeakWorker(["node", speak, *flags, "--serve"])
    voice = voice_env if voice_env is not None else kokoro.DEFAULT_VOICE
    speed_text = os.environ.get("BACKTALK_SPEED", "1.0")
    try:
        speed = float(speed_text)
    except ValueError:
        raise SystemExit(f"BACKTALK_SPEED is {speed_text!r}, which isn't a number") from None
    try:
        return kokoro.Kokoro(cache, voice=voice, speed=speed, execution_providers=execution_providers)
    except ValueError as error:
        raise SystemExit(f"invalid Kokoro settings: {error}") from None


def main() -> None:
    argparse.ArgumentParser(
        description=f"Serves the OpenAI Realtime protocol on ws://{HOST}:{PORT}{PATH}: it transcribes speech "
        "and reads text back with Kokoro (default) or Chimera. Set BACKTALK_CACHE, BACKTALK_API_KEY to require "
        "a key, BACKTALK_VOICE / BACKTALK_SPEED for Kokoro, or BACKTALK_SPEAK / BACKTALK_SPEAK_FLAGS for "
        "Chimera's speak worker."
    ).parse_args()
    cache = os.environ.get("BACKTALK_CACHE")
    if not cache:
        raise SystemExit("BACKTALK_CACHE is not set: it's the directory the models download into")
    key = os.environ.get("BACKTALK_API_KEY")
    if key is not None and not key.strip():
        raise SystemExit("BACKTALK_API_KEY is empty: set a key, or unset it to take connections without one")
    cache_path = Path(cache)
    execution_providers = models.providers(cache_path)
    speaker = _build_speaker(cache_path, execution_providers)
    voice = Voice(
        model=models.MODEL,
        transcriber=models.Parakeet(cache_path, execution_providers=execution_providers),
        detector=models.Silero(cache_path),
        speaker=speaker,
    )
    asyncio.run(_serve(voice, speaker, key))


async def _serve(voice: Voice, speaker: _ClosableSpeaker, key: str | None) -> None:
    try:
        # Starts the speaker and loads its voice before the first reply needs it.
        await speaker.speak("Ready.")
    except SpeakError as error:
        raise SystemExit(f"the speak worker doesn't work: {error}") from None
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signum, stop.set)
    async with listening(voice, HOST, PORT, key):
        print(f"listening on ws://{HOST}:{PORT}{PATH}, {'with' if key else 'without'} a key", file=sys.stderr)
        await stop.wait()
    await speaker.close()
