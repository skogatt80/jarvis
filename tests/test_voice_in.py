from types import SimpleNamespace

import numpy as np

import voice_in


def test_rms_of_silence_is_zero():
    assert voice_in.rms(np.zeros(1600, dtype=np.float32)) == 0.0


def test_rms_of_empty_is_zero():
    assert voice_in.rms(np.array([], dtype=np.float32)) == 0.0


def test_rms_of_full_scale_square_wave_is_one():
    assert voice_in.rms(np.array([1.0, -1.0] * 800, dtype=np.float32)) == 1.0


def test_is_loud_enough_rejects_faint_noise():
    rng = np.random.default_rng(0)
    faint = (rng.standard_normal(16_000) * 0.001).astype(np.float32)
    assert not voice_in.is_loud_enough(faint, threshold=0.01)


def test_is_loud_enough_accepts_speech_level_signal():
    t = np.linspace(0, 1, 16_000, dtype=np.float32)
    tone = 0.1 * np.sin(2 * np.pi * 220 * t)
    assert voice_in.is_loud_enough(tone, threshold=0.01)


def test_add_nvidia_dll_dirs_finds_bin_folders(tmp_path, monkeypatch):
    monkeypatch.setattr(voice_in.sys, "platform", "linux")
    (tmp_path / "nvidia" / "cublas" / "bin").mkdir(parents=True)
    (tmp_path / "nvidia" / "cudnn" / "bin").mkdir(parents=True)
    (tmp_path / "nvidia" / "cublas" / "include").mkdir()
    dirs = voice_in.add_nvidia_dll_dirs(tmp_path)
    assert [d.parent.name for d in dirs] == ["cublas", "cudnn"]


def test_add_nvidia_dll_dirs_prepends_path_on_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(voice_in.sys, "platform", "win32")
    added = []
    monkeypatch.setattr(voice_in.os, "add_dll_directory", added.append, raising=False)
    monkeypatch.setenv("PATH", "C:\\existing")
    bin_dir = tmp_path / "nvidia" / "cublas" / "bin"
    bin_dir.mkdir(parents=True)
    voice_in.add_nvidia_dll_dirs(tmp_path)
    assert added == [str(bin_dir)]
    assert voice_in.os.environ["PATH"].split(voice_in.os.pathsep)[0] == str(bin_dir)


def test_add_nvidia_dll_dirs_without_nvidia_folder(tmp_path):
    assert voice_in.add_nvidia_dll_dirs(tmp_path) == []


def test_transcribe_passes_hotwords_and_joins_segments():
    class FakeModel:
        def transcribe(self, audio, **kwargs):
            self.kwargs = kwargs
            segments = [
                SimpleNamespace(text=" Le RAG "),
                SimpleNamespace(text="marche."),
            ]
            return iter(segments), None

    model = FakeModel()
    text = voice_in.transcribe(model, np.zeros(16), beam_size=1, hotwords="RAG")
    assert text == "Le RAG marche."
    assert model.kwargs["hotwords"] == "RAG"
    assert model.kwargs["beam_size"] == 1


def test_wav_roundtrip(tmp_path):
    t = np.linspace(0, 1, 16_000, dtype=np.float32)
    tone = 0.5 * np.sin(2 * np.pi * 440 * t)
    path = tmp_path / "tone.wav"
    voice_in.save_wav(path, tone)
    loaded = voice_in.load_wav(path)
    assert loaded.dtype == np.float32
    assert np.allclose(loaded, tone, atol=1e-3)
