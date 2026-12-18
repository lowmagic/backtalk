"""Offline tests for the Kokoro-82M ONNX speaker module."""

import asyncio
import base64
import math

import numpy as np
import pytest
from conftest import FakeTranscriber, LoudnessDetector, read_back, send, session, until

from backtalk import kokoro
from backtalk.server import listening
from backtalk.session import Voice
from backtalk.speak import SpeakError

VOCAB = {ch: index + 1 for index, ch in enumerate("abcdefghijklmnopqrstuvwxyz .,!?;:")}


class FakePhonemizer:
    def __init__(self, output):
        self.output = output
        self.seen = []

    def phonemize(self, text):
        self.seen.append(text)
        return self.output


class FakeSession:
    """Produces a 0.1 s 440 Hz sine wave at 24 kHz per call and records every feed."""

    def __init__(self, samples=2400):
        self.samples = samples
        self.calls = []

    def run(self, output_names, input_feed):
        self.calls.append(input_feed)
        t = np.arange(self.samples, dtype=np.float32) / kokoro.KOKORO_RATE
        wave = (0.5 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
        return [wave[np.newaxis, :]]


def _style():
    return np.arange(510 * 256, dtype=np.float32).reshape(510, 1, 256) / 1000.0


def test_parse_voice_single_and_blend():
    weights, lang = kokoro.parse_voice("af_heart")
    assert weights == [("af_heart", 1.0)]
    assert lang == "en-us"

    weights, lang = kokoro.parse_voice("bm_george:2, bf_emma:2")
    assert weights == [("bm_george", 0.5), ("bf_emma", 0.5)]
    assert lang == "en-gb"


@pytest.mark.parametrize(
    ("spec", "match"),
    [
        ("", "must not be empty"),
        ("   ", "must not be empty"),
        ("no_such_voice", "unknown kokoro voice"),
        ("af_heart:0", "finite and positive"),
        ("af_heart:-1", "finite and positive"),
        ("af_heart:nan", "finite and positive"),
        ("af_heart:inf", "finite and positive"),
        ("af_heart:abc", "invalid weight"),
        ("af_heart,bm_george", "different accents"),
        ("af_heart,", "empty entry"),
    ],
)
def test_parse_voice_rejects_invalid_specs(spec, match):
    with pytest.raises(ValueError, match=match):
        kokoro.parse_voice(spec)


def test_clean_text_strips_markdown_and_urls():
    raw = (
        "# Pool Status\n\n"
        "> Check [the docs](https://example.com/docs) and [ref][1] or https://example.com/raw.\n\n"
        "- [x] Run `zpool status` with **zero** *errors* and ~~old~~ _notes_.\n"
        "See `snake_case_name` <br> now.\n\n"
        "```sh\n"
        "echo hidden\n"
        "```\n\n"
        "---\n"
        "[1]: https://example.com/ref\n"
    )
    cleaned = kokoro.clean_text(raw)
    assert "Code block." in cleaned
    assert "https://" not in cleaned
    assert "echo hidden" not in cleaned
    assert "the docs" in cleaned
    assert "ref" in cleaned
    assert "snake_case_name" in cleaned
    assert "<br>" not in cleaned
    assert "Pool Status" in cleaned
    assert "zero" in cleaned
    assert "errors" in cleaned
    assert "old" in cleaned
    assert "notes" in cleaned


def test_split_phonemes_balances_and_respects_limit():
    assert kokoro.split_phonemes("   ") == []
    assert kokoro.split_phonemes("hello.", limit=20) == ["hello."]

    text = "first sentence. second sentence. third sentence."
    chunks = kokoro.split_phonemes(text, limit=32)
    assert len(chunks) == 2
    assert all(len(chunk) <= 32 for chunk in chunks)
    assert " ".join(chunks) == text

    clauses = "alpha beta, gamma delta; epsilon zeta: eta theta"
    clause_chunks = kokoro.split_phonemes(clauses, limit=25)
    assert all(len(chunk) <= 25 for chunk in clause_chunks)

    long_word = "a" * 50
    sliced = kokoro.split_phonemes(long_word, limit=15)
    assert [len(chunk) for chunk in sliced] == [15, 15, 15, 5]


def test_pause_after():
    assert kokoro.pause_after("done.") == kokoro.SENTENCE_PAUSE_S
    assert kokoro.pause_after("ready? ") == kokoro.SENTENCE_PAUSE_S
    assert kokoro.pause_after("wait,") == kokoro.CLAUSE_PAUSE_S
    assert kokoro.pause_after("plain words") == 0.0


def test_kokoro_speak_formats_inputs_and_joins_chunks():
    fake_session = FakeSession(samples=2400)
    fake_phonemizer = FakePhonemizer("hello world. goodbye world.")
    style = _style()
    speaker = kokoro.Kokoro.from_components(fake_session, VOCAB, style, fake_phonemizer, speed=1.25)

    speech = asyncio.run(speaker.speak("Hello world. Goodbye world."))
    assert speech.rate == kokoro.KOKORO_RATE
    assert speech.pcm.dtype == np.int16
    assert len(speech.pcm) > 0
    assert fake_phonemizer.seen == ["Hello world. Goodbye world."]
    assert len(fake_session.calls) == 1

    feed = fake_session.calls[0]
    ids = feed["input_ids"]
    expected_tokens = [VOCAB[ch] for ch in "hello world. goodbye world."]
    assert ids.dtype == np.int64
    assert ids.shape == (1, len(expected_tokens) + 2)
    assert ids[0, 0] == 0
    assert ids[0, -1] == 0
    assert ids[0, 1:-1].tolist() == expected_tokens
    np.testing.assert_array_equal(feed["style"], style[len(expected_tokens)])
    assert feed["speed"].dtype == np.float32
    assert float(feed["speed"][0]) == pytest.approx(1.25)


def test_kokoro_speak_inserts_pause_between_multiple_chunks(monkeypatch):
    monkeypatch.setattr(kokoro, "MAX_TOKENS", 15)
    fake_session = FakeSession(samples=2400)
    fake_phonemizer = FakePhonemizer("first part. second part.")
    speaker = kokoro.Kokoro.from_components(fake_session, VOCAB, _style(), fake_phonemizer)

    speech = asyncio.run(speaker.speak("First part. Second part."))
    assert len(fake_session.calls) == 2
    expected_pause = int(kokoro.KOKORO_RATE * kokoro.SENTENCE_PAUSE_S)
    assert len(speech.pcm) == 2 * 2400 + expected_pause


@pytest.mark.parametrize(("text", "phonemes"), [("   ", "hello."), ("```sh\n```", "###")])
def test_kokoro_speak_refuses_unspeakable_text(text, phonemes):
    speaker = kokoro.Kokoro.from_components(FakeSession(), VOCAB, _style(), FakePhonemizer(phonemes))
    with pytest.raises(SpeakError):
        asyncio.run(speaker.speak(text))


def test_kokoro_speak_refuses_empty_filtered_phonemes():
    speaker = kokoro.Kokoro.from_components(FakeSession(), VOCAB, _style(), FakePhonemizer("@@@###"))
    with pytest.raises(SpeakError):
        asyncio.run(speaker.speak("Hello."))


def test_load_style_blends_voice_files(tmp_path):
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()
    a = np.full((510, 1, 256), 2.0, dtype=np.float32)
    b = np.full((510, 1, 256), 6.0, dtype=np.float32)
    a.tofile(voices_dir / "af_heart.bin")
    b.tofile(voices_dir / "af_bella.bin")
    blended = kokoro.load_style(tmp_path, [("af_heart", 0.25), ("af_bella", 0.75)])
    assert blended.shape == (510, 1, 256)
    assert blended.dtype == np.float32
    assert float(blended[0, 0, 0]) == pytest.approx(5.0)


@pytest.mark.parametrize("rate", [24000, 16000])
def test_kokoro_works_over_realtime_websocket(rate):
    speaker = kokoro.Kokoro.from_components(
        FakeSession(samples=4800), VOCAB, _style(), FakePhonemizer("ready.")
    )
    voice = Voice("fake", FakeTranscriber(), LoudnessDetector(), speaker)
    update = {
        "type": "session.update",
        "session": {
            "type": "realtime",
            "output_modalities": ["audio"],
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "turn_detection": {
                        "type": "server_vad",
                        "create_response": False,
                        "interrupt_response": False,
                    },
                },
                "output": {"format": {"type": "audio/pcm", "rate": rate}},
            },
        },
    }

    async def scenario():
        async with listening(voice, "127.0.0.1", 0, None) as server:
            port = next(iter(server.sockets)).getsockname()[1]
            url = f"ws://127.0.0.1:{port}/v1/realtime"
            async with session(url, update) as ws:
                await send(ws, read_back("Ready."))
                return await until(ws, "response.done")

    seen = asyncio.run(scenario())
    assert seen[-1]["response"]["status"] == "completed"
    assert seen[-2]["transcript"] == "Ready."
    samples = sum(
        len(base64.b64decode(e["delta"])) // 2 for e in seen if e["type"] == "response.output_audio.delta"
    )
    assert samples == pytest.approx(0.2 * rate, rel=0.01)
