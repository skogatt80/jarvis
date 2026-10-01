import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import voice_in
import voice_loop

ROOT = Path(__file__).parent.parent


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("# Titre\n- **gras** et `code`", "Titre gras et code"),
        (
            "voir [[P7-02 pgvector|la fiche]] et [site](http://x)",
            "voir la fiche et site",
        ),
        ("Voir [[P9-02 Synthèse vocale]].", "Voir P9-02 Synthèse vocale."),
        ("[[P7-02 pgvector#Résultats]]", "P7-02 pgvector"),
        ("[[Note|]] et ![[img.png]]", "Note et img.png"),
        ("[wiki](https://x/Foo_(bar)) fin", "wiki fin"),
        ("- [ ] tâche\n- [x] faite", "tâche faite"),
        ("> citation", "citation"),
        ("table vault_bge_m3_local", "table vault_bge_m3_local"),
        ("2*3 = 6 et a > b", "2*3 = 6 et a > b"),
        ("42. C'est le score", "42. C'est le score"),
        ("*un* et __deux__", "un et deux"),
    ],
)
def test_speakable(text, expected):
    assert voice_loop.speakable(text) == expected


def test_speakable_respells_jarvis_as_a_whole_word():
    assert voice_loop.speakable("jarvis répond, pas jarvisX") == (
        "Djarvisse répond, pas jarvisX"
    )


def hit(path: str):
    return SimpleNamespace(node=SimpleNamespace(metadata={"path": path}), score=0.5)


class FakeResponse(SimpleNamespace):
    def __str__(self):
        return self.response


class FakeEngine:
    def __init__(self, hits):
        self.hits = hits
        self.synthesized = False

    def retrieve(self, bundle):
        self.question = bundle.query_str
        return self.hits

    def synthesize(self, bundle, nodes):
        self.synthesized = True
        return FakeResponse(response="**Oui.**", source_nodes=nodes)


def test_answer_returns_text_distinct_sources_and_timings():
    pytest.importorskip("llama_index.core")
    engine = FakeEngine([hit("a.md"), hit("b.md"), hit("a.md")])
    text, sources, timings = voice_loop.answer(engine, "Quel score ?")
    assert engine.question == "Quel score ?"
    assert text == "**Oui.**"
    assert sources == ["a.md", "b.md"]
    assert set(timings) == {"retrieve", "llm"}
    assert all(t >= 0 for t in timings.values())


def test_answer_without_notes_skips_the_llm():
    pytest.importorskip("llama_index.core")
    engine = FakeEngine([])
    text, sources, _ = voice_loop.answer(engine, "Quel score ?")
    assert (text, sources) == (voice_loop.NOTHING_FOUND, [])
    assert not engine.synthesized


class FakeVoice:
    def __init__(self):
        self.said = []

    def synthesize(self, text):
        for sentence in text.split(". "):
            self.said.append(sentence)
            yield SimpleNamespace(audio_int16_array=None, sample_rate=22_050)


def test_speak_without_playback_synthesizes_every_sentence():
    voice = FakeVoice()
    first = voice_loop.speak(voice, "Une. Deux. Trois", play=False)
    assert voice.said == ["Une", "Deux", "Trois"]
    assert first >= 0


@pytest.fixture
def loop(monkeypatch, tmp_path):
    """main() with fake models: records what load() saw and what was spoken."""
    t = np.linspace(0, 1, 16_000, dtype=np.float32)
    wav = tmp_path / "q.wav"
    voice_in.save_wav(wav, 0.3 * np.sin(2 * np.pi * 220 * t))
    state = SimpleNamespace(wav=str(wav), voice=FakeVoice(), seen={})

    def fake_load(args):
        state.seen = {"offline": voice_loop.os.environ.get("HF_HUB_OFFLINE")}
        state.seen["local"] = args.local
        return "whisper", state.voice, "engine"

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(voice_loop, "load", fake_load)
    monkeypatch.setattr(voice_in, "transcribe", lambda *a: "Quelle note ?")
    monkeypatch.setattr(
        voice_loop,
        "answer",
        lambda e, q: ("Réponse privée.", ["5 Local/x.md"], {"retrieve": 0, "llm": 0}),
    )
    return state


def test_main_goes_offline_before_loading_and_passes_local(loop):
    assert voice_loop.main(["--wav", loop.wav, "--local", "--no-play"]) == 0
    assert loop.seen == {"offline": "1", "local": True}
    assert loop.voice.said == ["Réponse privée."]


def test_main_hides_private_lines_outside_a_terminal(loop, capsys):
    voice_loop.main(["--wav", loop.wav, "--local", "--no-play"])
    out = capsys.readouterr().out
    assert "privée" not in out and "5 Local" not in out
    assert "[time]" in out


def test_main_prints_lines_for_the_public_index(loop, capsys):
    voice_loop.main(["--wav", loop.wav, "--no-play"])
    out = capsys.readouterr().out
    assert "[q] 'Quelle note ?'" in out and "[src] 5 Local/x.md" in out


def test_main_skips_empty_transcription(loop, monkeypatch, capsys):
    monkeypatch.setattr(voice_in, "transcribe", lambda *a: "  ")
    voice_loop.main(["--wav", loop.wav, "--no-play"])
    assert "[skip] no speech" in capsys.readouterr().out
    assert loop.voice.said == []


def test_main_survives_a_failing_turn(loop, monkeypatch, capsys):
    def boom(engine, question):
        raise TimeoutError("ollama")

    monkeypatch.setattr(voice_loop, "answer", boom)
    assert voice_loop.main(["--wav", loop.wav, loop.wav, "--no-play"]) == 0
    assert capsys.readouterr().out.count("[error] TimeoutError: ollama") == 2


def test_import_loads_no_heavy_module():
    heavy = {
        "rag",
        "llama_index",
        "huggingface_hub",
        "transformers",
        "torch",
        "piper",
        "faster_whisper",
    }
    code = (
        "import sys, voice_loop; "
        f"print(sorted({{m.split('.')[0] for m in sys.modules}} & {heavy!r}))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "[]"
