"""Tests for sentence-by-sentence speech in wyoming_openrouter.tts_handler."""

import asyncio
from unittest.mock import AsyncMock, patch

from wyoming.audio import AudioChunk
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
)
from wyoming_openrouter.tts_handler import split_sentences

from .test_tts_handler import _fake_meta, _RecordingHandler


def test_split_keeps_unfinished_sentence_in_buffer():
    ready, rest = split_sentences(
        "La capital de Francia es París, claro. Tiene unos dos mill"
    )
    assert ready == ["La capital de Francia es París, claro."]
    assert rest == "Tiene unos dos mill"


def test_split_joins_short_sentences():
    ready, rest = split_sentences("Sí. Claro. La respuesta corta es que depende. ")
    assert ready == ["Sí. Claro. La respuesta corta es que depende."]
    assert rest == ""


def test_split_does_not_cut_decimals():
    ready, rest = split_sentences("El valor es 3.5 por ciento y sigue subiendo. Y", True)
    assert ready == ["El valor es 3.5 por ciento y sigue subiendo.", "Y"]
    assert rest == ""


def test_split_cuts_long_text_without_boundary_at_a_comma():
    text = ("palabra " * 20 + ", ") + "otra " * 60
    ready, rest = split_sentences(text)
    assert ready and all(len(r) <= 250 for r in ready)
    assert ready[0].endswith(",")


def test_split_final_flushes_everything():
    assert split_sentences("  hola  ", final=True) == (["hola"], "")
    assert split_sentences("", final=True) == ([], "")


def _patches(requests):
    def fake_stream(api_key, model, text, voice, *args):
        requests.append(text)
        return _fake_meta(), iter([text.encode()])

    return (
        patch(
            "wyoming_openrouter.tts_handler.openrouter.synthesize_stream",
            side_effect=fake_stream,
        ),
        patch(
            "wyoming_openrouter.tts_handler.openrouter.get_generation_cost",
            return_value=0.0001,
        ),
        patch("wyoming_openrouter.tts_handler.push_to_supervisor", new=AsyncMock()),
    )


def _audio(handler):
    return [
        AudioChunk.from_event(e).audio
        for e in handler.written
        if AudioChunk.is_type(e.type)
    ]


def test_streaming_speaks_each_sentence_once_in_order_and_ignores_full_synthesize():
    first = "Primero te cuento lo más importante de todo."
    second = "Después viene el detalle que pediste, completo."
    requests: list = []
    handler = _RecordingHandler()

    async def scenario():
        await handler.handle_event(SynthesizeStart().event())
        for piece in (first[:10], first[10:] + " Desp", second[4:]):
            await handler.handle_event(SynthesizeChunk(text=piece).event())
        # Home Assistant also sends the whole text for older servers.
        await handler.handle_event(Synthesize(text=first + " " + second).event())
        await handler.handle_event(SynthesizeStop().event())

    p1, p2, p3 = _patches(requests)
    with p1, p2, p3:
        asyncio.run(scenario())

    assert requests == [first, second]
    assert _audio(handler) == [first.encode(), second.encode()]
    types = [e.type for e in handler.written]
    assert types[0] == "audio-start"
    assert types.count("audio-start") == 1
    assert types[-2:] == ["audio-stop", "synthesize-stopped"]


def test_first_sentence_is_requested_before_the_answer_is_complete():
    requests: list = []
    handler = _RecordingHandler()

    async def scenario():
        await handler.handle_event(SynthesizeStart().event())
        await handler.handle_event(
            SynthesizeChunk(text="Esta es la primera frase de la respuesta. Y la").event()
        )
        for _ in range(20):
            await asyncio.sleep(0.01)
        seen_before_stop = list(requests)
        await handler.handle_event(SynthesizeChunk(text=" segunda.").event())
        await handler.handle_event(SynthesizeStop().event())
        return seen_before_stop

    p1, p2, p3 = _patches(requests)
    with p1, p2, p3:
        seen = asyncio.run(scenario())

    assert seen == ["Esta es la primera frase de la respuesta."]
    assert requests == ["Esta es la primera frase de la respuesta.", "Y la segunda."]


def test_plain_synthesize_is_split_into_sentences():
    text = "Una respuesta larga empieza por acá. Y sigue con una segunda frase."
    requests: list = []
    handler = _RecordingHandler()
    p1, p2, p3 = _patches(requests)
    with p1, p2, p3:
        asyncio.run(handler.handle_event(Synthesize(text=text).event()))
    assert requests == [
        "Una respuesta larga empieza por acá.",
        "Y sigue con una segunda frase.",
    ]


def test_failed_sentence_is_skipped_and_the_rest_still_plays():
    calls = {"n": 0}

    def flaky(api_key, model, text, voice, *args):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return _fake_meta(), iter([text.encode()])

    handler = _RecordingHandler()
    text = "Esta primera frase va a fallar seguro. Esta segunda frase sí tiene que sonar."
    with (
        patch(
            "wyoming_openrouter.tts_handler.openrouter.synthesize_stream",
            side_effect=flaky,
        ),
        patch(
            "wyoming_openrouter.tts_handler.openrouter.get_generation_cost",
            return_value=None,
        ),
        patch("wyoming_openrouter.tts_handler.push_to_supervisor", new=AsyncMock()),
    ):
        asyncio.run(handler.handle_event(Synthesize(text=text).event()))
    assert _audio(handler) == [b"Esta segunda frase s\xc3\xad tiene que sonar."]
    assert [e.type for e in handler.written][-2:] == ["audio-stop", "synthesize-stopped"]


def test_is_speakable():
    from wyoming_openrouter.tts_handler import is_speakable
    assert not is_speakable("✓")
    assert not is_speakable(" . ")
    assert is_speakable("Son las cinco.")
    assert is_speakable("20")


def test_reply_with_check_mark_is_not_spoken():
    requests: list = []
    handler = _RecordingHandler()
    p1, p2, p3 = _patches(requests)
    with p1, p2, p3:
        asyncio.run(
            handler.handle_event(
                Synthesize(text="✓ Puse Freddie Mercury en el Echo.").event()
            )
        )
    assert requests == []
    # Only a short silence, so Home Assistant gets a valid audio file.
    assert all(not any(a) for a in _audio(handler))
    assert len(_audio(handler)) == 1
    assert [e.type for e in handler.written][-1] == "synthesize-stopped"


def test_check_mark_silences_only_its_sentence():
    from wyoming_openrouter.tts_handler import strip_silenced
    assert strip_silenced("✓") == ""
    assert strip_silenced("✓ Puse Freddie Mercury de Spotify en el Echo.") == ""
    assert (
        strip_silenced("✓ Activé el modo blanco.\n\nHace veintiséis grados.")
        == "Hace veintiséis grados."
    )
    assert (
        strip_silenced("✓ Activé el modo blanco. Hace veintiséis grados.")
        == "Hace veintiséis grados."
    )
    assert strip_silenced("No pude prender la luz.") == "No pude prender la luz."


def test_reply_with_action_and_answer_speaks_only_the_answer():
    requests: list = []
    handler = _RecordingHandler()
    p1, p2, p3 = _patches(requests)
    with p1, p2, p3:
        asyncio.run(
            handler.handle_event(
                Synthesize(text="✓ Activé el modo blanco. Hace veintiséis grados.").event()
            )
        )
    assert requests == ["Hace veintiséis grados."]


def test_streamed_reply_drops_only_the_check_marked_sentence():
    requests: list = []
    handler = _RecordingHandler()
    p1, p2, p3 = _patches(requests)

    async def run():
        await handler.handle_event(SynthesizeStart().event())
        await handler.handle_event(SynthesizeChunk(text="✓ Activé el modo").event())
        await handler.handle_event(SynthesizeChunk(text=" blanco. Y otra frase larga para cerrar.").event())
        await handler.handle_event(SynthesizeStop().event())

    with p1, p2, p3:
        asyncio.run(run())
    assert requests == ["Y otra frase larga para cerrar."]
