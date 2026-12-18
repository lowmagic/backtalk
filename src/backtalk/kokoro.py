"""Kokoro-82M ONNX speaker: crisp local speech synthesis on CUDA or CPU.

Uses `onnx-community/Kokoro-82M-v1.0-ONNX` (Apache 2.0), pinned to a Hugging Face
commit and verified by sha256, driven directly through `onnxruntime` and
`phonemizer` (`espeak-ng`) so it runs on Python 3.14 without `kokoro-onnx`'s
`<3.14` upper bound. Never logs spoken text or phonemes.
"""

import asyncio
import json
import math
import re
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
import onnxruntime

from backtalk import models
from backtalk.speak import SpeakError, Speech

KOKORO_REPO = "onnx-community/Kokoro-82M-v1.0-ONNX"
KOKORO_REVISION = "1939ad2a8e416c0acfeecc08a694d14ef25f2231"
KOKORO_RATE = 24_000
# voices/*.bin has 510 rows of shape (1, 256); input_ids wraps tokens with leading/trailing 0.
MAX_TOKENS = 509
DEFAULT_VOICE = "af_heart"
MIN_SPEED = 0.5
MAX_SPEED = 2.0
SENTENCE_PAUSE_S = 0.25
CLAUSE_PAUSE_S = 0.10

_CORE_FILES: dict[str, str] = {
    "onnx/model.onnx": "8fbea51ea711f2af382e88c833d9e288c6dc82ce5e98421ea61c058ce21a34cb",
    "tokenizer.json": "77a02c8e164413299b4b4c403b14f8e0e1c1b727db4d46a09d6327b861060a34",
}

VOICES: dict[str, str] = {
    "af_alloy": "c4a6b876047fd7fb472edf4ebd63cfac7c3b958a7cae7c106e8f038ca6308c45",
    "af_aoede": "4a004c33430762e2461eedb2013fad808ef4ab3121f5300f554476caf58d8361",
    "af_bella": "f69d836209b78eb8c66e75e3cda491e26ea838a3674257e9d4e5703cbaf55c8b",
    "af_heart": "d583ccff3cdca2f7fae535cb998ac07e9fcb90f09737b9a41fa2734ec44a8f0b",
    "af_jessica": "a240a5e3c15b43563d6e923bdca8ef5613a23471d9b77653694012435df23bd8",
    "af_kore": "9be5221b6a941c04b561959b8ff0b06e809444dcc4ab7e75a7b23606f691819e",
    "af_nicole": "cd2191ab31b914ed7b318416b0e4440fdf392ddad9106a060819aa600a64f59a",
    "af_nova": "18778272caa0d0eebaea251c35fd635f038434f9eee5e691d02a174bd328414f",
    "af_river": "00a2bcf82b1d86e8f19902ede58c65ccf6c0e43b44b7d74fad54e5d8933c9c30",
    "af_sarah": "4409fbc125afabacc615d94db5398d847006a737b0247d6892b7a9a0007a2f0a",
    "af_sky": "4435255c9744f3f31659e0d714ab7689bf65d9e77ec1cce060f083912614f0b9",
    "am_adam": "162b035ed91cfc48b6046982184c645f72edcdd1b82843347f605d7bf7b15716",
    "am_echo": "3968b92c3c4cd1c4416dbded36c13eaa388a90d5788d02a13e4d781f5f8cf3c3",
    "am_eric": "e8b5be17edd1e3636901ce7598baafe2dc8dd8ff707a0c23bf9e461add7e2832",
    "am_fenrir": "c27989f741f7ee34d273a39d8a595cc0837d35f5ced9a29b7cc162614616df43",
    "am_liam": "52403be32fd047c6a44517cb0bcd6b134f2a18baa73e70ef41651e0eab921ade",
    "am_michael": "1d1f21dd8da39c30705cd4c75d039d265e9bc4a2a93ed09bc9e1b1225eb95ba1",
    "am_onyx": "da5d135b424164916d75a68ffb4c2abce3d7d5ccc82dd1ee6cf447ce286145e6",
    "am_puck": "fcf73c989033e9233e0b98713eca600c8c74dcc1614b37009d5450ff4a2274a0",
    "am_santa": "61150cf726ab6c5ed7a99f90a304f91f5a72c00c592e89ec94e5df11c319227a",
    "bf_alice": "08afa6ba24da61ea5e8efa139e5aadc938d83f0a6da5a900adaf763ac1da5573",
    "bf_emma": "669fe0647f9dd04fcab92f1439a40eeb4c8b4ab1f82e4996fe3d918ce4a63b73",
    "bf_isabella": "3754352c4aaa46d17f27654ab7518d65b62ad6163a0f55a5f4330c2da2c4e94f",
    "bf_lily": "5e0ee32ebe64a467124976b14e69590746f1c4ce41a12b587a50c862edfea335",
    "bm_daniel": "6b3194bbceffb746733cbc22c8f593dd44e401a71d53895a2dca891bc595a1e8",
    "bm_fable": "f889083196807b4adb15e9204252165f503b8d33d3982e681c52443c49d798f1",
    "bm_george": "c4b235a4c1f2cd3b939fed08b899ce9385638b763f7b73a59616c4fc9bd6c9bc",
    "bm_lewis": "b8f671cef828c30e66fdf0b0756a76bba58f6bb3398cbbf27058642acbcedb97",
}

_SENTENCE_MARKS = ".!?…"
_CLAUSE_MARKS = ",;:"
_BOUNDARIES = (
    re.compile(rf"(?<=[{re.escape(_SENTENCE_MARKS)}])\s+"),
    re.compile(rf"(?<=[{re.escape(_CLAUSE_MARKS)}])\s+"),
    re.compile(r"\s+"),
)
_FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
_RULE_RE = re.compile(r"^\s{0,3}(?:([-*_])(?:\s*\1){2,}|=+)\s*$")
_DEFINITION_RE = re.compile(r"^\s{0,3}\[[^\]]+\]:\s")
_HEADING_RE = re.compile(r"^#{1,6}\s+")
_BLOCKQUOTE_RE = re.compile(r"^>+\s*")
_LIST_MARKER_RE = re.compile(r"^(?:[-*+]|\d+[.)])\s+(?:\[[ xX]\]\s+)?")
_REF_LINK_RE = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")
_INLINE_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_BARE_URL_RE = re.compile(r"https?://\S+")
_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9-]*(?:\s[^<>\n]*)?/?>")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_STRIKE_RE = re.compile(r"~~(.+?)~~")
_BOLD_STAR_RE = re.compile(r"\*\*(.+?)\*\*")
_BOLD_UNDER_RE = re.compile(r"(?<!\w)__(.+?)__(?!\w)")
_ITALIC_STAR_RE = re.compile(r"\*([^*\n]+)\*")
_ITALIC_UNDER_RE = re.compile(r"(?<!\w)_([^_\n]+)_(?!\w)")
_FOOTNOTE_RE = re.compile(r"\[\^[^\]]+\]")
_SPACE_RE = re.compile(r"\s+")

_espeak_lock = threading.Lock()


class Phonemizer(Protocol):
    def phonemize(self, text: str) -> str: ...


class Session(Protocol):
    def run(self, output_names: Sequence[str] | None, input_feed: dict[str, Any]) -> list[Any]: ...


class EspeakPhonemizer:
    """Thread-safe wrapper around `espeak-ng`, which holds process-global state."""

    def __init__(self, lang: str) -> None:
        from phonemizer.backend import EspeakBackend

        with _espeak_lock:
            self._backend = EspeakBackend(language=lang, preserve_punctuation=True, with_stress=True)

    def phonemize(self, text: str) -> str:
        with _espeak_lock:
            result: list[str] = self._backend.phonemize([text], strip=True)
        return result[0] if result else ""


def pinned_for(voices: Sequence[str]) -> models.Pinned:
    files = dict(_CORE_FILES)
    for name in voices:
        if name not in VOICES:
            raise ValueError(f"unknown kokoro voice {name!r}")
        files[f"voices/{name}.bin"] = VOICES[name]
    return models.Pinned(repo=KOKORO_REPO, revision=KOKORO_REVISION, files=files)


def parse_voice(spec: str) -> tuple[list[tuple[str, float]], str]:
    """Parse a single voice name or comma-separated `name:weight` blend into normalized weights and language."""
    raw = spec.strip()
    if not raw:
        raise ValueError("voice name must not be empty")
    entries: list[tuple[str, float]] = []
    for part in raw.split(","):
        item = part.strip()
        if not item:
            raise ValueError(f"invalid voice specification {spec!r}: empty entry")
        if ":" in item:
            name, weight_text = item.split(":", 1)
            name = name.strip()
            try:
                weight = float(weight_text.strip())
            except ValueError:
                raise ValueError(f"invalid weight {weight_text!r} for voice {name!r}") from None
            if not math.isfinite(weight) or weight <= 0.0:
                raise ValueError(f"weight for voice {name!r} must be finite and positive, got {weight!r}")
        else:
            name = item
            weight = 1.0
        if name not in VOICES:
            valid = ", ".join(sorted(VOICES))
            raise ValueError(f"unknown kokoro voice {name!r}; valid voices: {valid}")
        entries.append((name, weight))
    prefixes = {name[0] for name, _ in entries}
    if len(prefixes) != 1:
        raise ValueError(f"cannot blend voices from different accents in {spec!r}")
    prefix = next(iter(prefixes))
    lang = "en-us" if prefix == "a" else "en-gb"
    total = sum(weight for _, weight in entries)
    normalized = [(name, weight / total) for name, weight in entries]
    return normalized, lang


def load_style(directory: Path, weights: Sequence[tuple[str, float]]) -> npt.NDArray[np.float32]:
    """Load and blend voice style tensors from `voices/<name>.bin`."""
    blended: npt.NDArray[np.float32] | None = None
    for name, weight in weights:
        path = directory / "voices" / f"{name}.bin"
        array = np.fromfile(path, dtype=np.float32).reshape(-1, 1, 256)
        if len(array) == 0:
            raise ValueError(f"voice file for {name!r} is empty")
        term = array * np.float32(weight)
        if blended is None:
            blended = term
        else:
            if blended.shape != term.shape:
                raise ValueError(f"voice {name!r} has shape {term.shape}, expected {blended.shape}")
            blended = blended + term
    if blended is None:
        raise ValueError("at least one voice is required")
    return blended


def clean_text(text: str) -> str:
    """Turn Markdown agent replies into clean plain text suitable for speech."""
    out: list[str] = []
    fence: str | None = None
    for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        match = _FENCE_RE.match(raw_line)
        if fence is not None:
            if match is not None:
                marker = match.group(1)
                if marker[0] == fence[0] and len(marker) >= len(fence) and raw_line.strip() == marker:
                    fence = None
            continue
        if match is not None:
            fence = match.group(1)
            out.append("Code block.")
            continue
        if _RULE_RE.match(raw_line) or _DEFINITION_RE.match(raw_line):
            continue
        line = raw_line.strip()
        line = _BLOCKQUOTE_RE.sub("", line)
        line = _HEADING_RE.sub("", line)
        line = _LIST_MARKER_RE.sub("", line)
        line = _FOOTNOTE_RE.sub("", line)
        line = _INLINE_LINK_RE.sub(r"\1", line)
        line = _REF_LINK_RE.sub(r"\1", line)
        line = _BARE_URL_RE.sub("", line)
        line = _HTML_TAG_RE.sub(" ", line)
        line = _INLINE_CODE_RE.sub(r"\1", line)
        line = _STRIKE_RE.sub(r"\1", line)
        line = _BOLD_STAR_RE.sub(r"\1", line)
        line = _BOLD_UNDER_RE.sub(r"\1", line)
        line = _ITALIC_STAR_RE.sub(r"\1", line)
        line = _ITALIC_UNDER_RE.sub(r"\1", line)
        if line:
            out.append(line)
    return _SPACE_RE.sub(" ", " ".join(out)).strip()


def _atoms(phonemes: str, limit: int, level: int = 0) -> Iterator[str]:
    if len(phonemes) <= limit:
        if phonemes:
            yield phonemes
        return
    for index in range(level, len(_BOUNDARIES)):
        pieces = _BOUNDARIES[index].split(phonemes)
        if len(pieces) > 1:
            for piece in pieces:
                yield from _atoms(piece.strip(), limit, index + 1)
            return
    for start in range(0, len(phonemes), limit):
        yield phonemes[start : start + limit]


def _pack(lengths: Sequence[int], limit: int) -> list[tuple[int, int]]:
    batches: list[tuple[int, int]] = []
    start, size = 0, 0
    for index, length in enumerate(lengths):
        candidate = length if index == start else size + 1 + length
        if candidate > limit and index > start:
            batches.append((start, index))
            start, size = index, length
        else:
            size = candidate
    if lengths:
        batches.append((start, len(lengths)))
    return batches


def split_phonemes(phonemes: str, limit: int = MAX_TOKENS) -> list[str]:
    """Split phonemes into evenly sized batches no longer than `limit`."""
    if limit < 1:
        raise ValueError(f"limit must be positive, got {limit}")
    atoms = list(_atoms(phonemes.strip(), limit))
    if not atoms:
        return []
    lengths = [len(atom) for atom in atoms]
    fewest = len(_pack(lengths, limit))
    low, high = max(lengths), limit
    while low < high:
        middle = (low + high) // 2
        if len(_pack(lengths, middle)) <= fewest:
            high = middle
        else:
            low = middle + 1
    return [" ".join(atoms[start:end]) for start, end in _pack(lengths, low)]


def pause_after(chunk: str) -> float:
    """Seconds of silence to insert after a chunk ending in punctuation."""
    mark = chunk.rstrip()[-1:]
    if mark in _SENTENCE_MARKS:
        return SENTENCE_PAUSE_S
    if mark in _CLAUSE_MARKS:
        return CLAUSE_PAUSE_S
    return 0.0


def trim_silence(
    wave: npt.NDArray[np.float32], threshold: float = 0.005, pad_samples: int = 480
) -> npt.NDArray[np.float32]:
    """Trim leading and trailing near-silence while keeping a short pad at both edges."""
    nonzero = np.flatnonzero(np.abs(wave) > threshold)
    if len(nonzero) == 0:
        return wave[:0]
    start = max(0, int(nonzero[0]) - pad_samples)
    end = min(len(wave), int(nonzero[-1]) + 1 + pad_samples)
    return wave[start:end]


class Kokoro:
    """In-process Kokoro-82M ONNX speaker satisfying `session.Speaker`."""

    def __init__(
        self,
        cache: Path,
        voice: str = DEFAULT_VOICE,
        speed: float = 1.0,
        execution_providers: list[str] | None = None,
    ) -> None:
        if not math.isfinite(speed) or not (MIN_SPEED <= speed <= MAX_SPEED):
            raise ValueError(f"speed must be between {MIN_SPEED} and {MAX_SPEED}, got {speed!r}")
        weights, lang = parse_voice(voice)
        chosen = models.providers(cache) if execution_providers is None else execution_providers
        started = time.monotonic()
        directory = models.fetch(pinned_for([name for name, _ in weights]), cache)
        tokenizer_data = json.loads((directory / "tokenizer.json").read_text(encoding="utf-8"))
        vocab: dict[str, int] = {
            str(token): int(token_id) for token, token_id in tokenizer_data["model"]["vocab"].items()
        }
        style = load_style(directory, weights)
        onnx_session = onnxruntime.InferenceSession(str(directory / "onnx/model.onnx"), providers=chosen)
        phonemizer = EspeakPhonemizer(lang)
        self._setup(onnx_session, vocab, style, phonemizer, speed)
        active = onnx_session.get_providers()[0]
        print(f"loaded kokoro ({voice}) on {active} in {time.monotonic() - started:.1f} s", file=sys.stderr)

    @classmethod
    def from_components(
        cls,
        session: Session,
        vocab: dict[str, int],
        style: npt.NDArray[np.float32],
        phonemizer: Phonemizer,
        speed: float = 1.0,
    ) -> Kokoro:
        """Build a Kokoro speaker from already-loaded components (used in offline tests)."""
        if not math.isfinite(speed) or not (MIN_SPEED <= speed <= MAX_SPEED):
            raise ValueError(f"speed must be between {MIN_SPEED} and {MAX_SPEED}, got {speed!r}")
        instance = cls.__new__(cls)
        instance._setup(session, vocab, style, phonemizer, speed)  # noqa: SLF001 — classmethod factory
        return instance

    def _setup(
        self,
        session: Session,
        vocab: dict[str, int],
        style: npt.NDArray[np.float32],
        phonemizer: Phonemizer,
        speed: float,
    ) -> None:
        self._session = session
        self._vocab = vocab
        self._style = style
        self._phonemizer = phonemizer
        self._speed = speed
        self._lock = threading.Lock()

    async def speak(self, text: str) -> Speech:
        """Synthesize `text` into 24 kHz mono PCM16 speech off the event loop."""
        return await asyncio.to_thread(self._synthesize, text)

    async def close(self) -> None:
        """Nothing to shut down: the ONNX session lives with the process."""

    def _synthesize(self, text: str) -> Speech:
        cleaned = clean_text(text)
        if not cleaned:
            raise SpeakError("there is nothing speakable in the text")
        with self._lock:
            try:
                raw_phonemes = self._phonemizer.phonemize(cleaned)
            except (RuntimeError, ValueError) as error:
                raise SpeakError(f"phonemization failed: {error}") from None
            filtered = "".join(ch for ch in raw_phonemes if ch in self._vocab).strip()
            chunks = split_phonemes(filtered, MAX_TOKENS)
            if not chunks:
                raise SpeakError("there is nothing speakable in the text")
            speed_arr = np.array([self._speed], dtype=np.float32)
            parts: list[npt.NDArray[np.float32]] = []
            for index, chunk in enumerate(chunks):
                tokens = [self._vocab[ch] for ch in chunk]
                if not tokens:
                    continue
                input_ids = np.array([[0, *tokens, 0]], dtype=np.int64)
                style = self._style[min(len(tokens), len(self._style) - 1)]
                try:
                    outputs = self._session.run(
                        None,
                        {"input_ids": input_ids, "style": style, "speed": speed_arr},
                    )
                except (RuntimeError, ValueError) as error:
                    raise SpeakError(f"kokoro synthesis failed: {error}") from None
                wave = trim_silence(np.asarray(outputs[0], dtype=np.float32).reshape(-1))
                if len(wave) == 0:
                    continue
                parts.append(wave)
                if index + 1 < len(chunks):
                    pause_s = pause_after(chunk)
                    if pause_s > 0.0:
                        parts.append(np.zeros(int(KOKORO_RATE * pause_s), dtype=np.float32))
        if not parts:
            raise SpeakError("kokoro produced no audio")
        joined = np.clip(np.concatenate(parts), -1.0, 1.0)
        pcm = (joined * 32767.0).astype(np.int16)
        return Speech(KOKORO_RATE, pcm)
