"""Speech-to-text for Jarvis: record from the microphone and transcribe French with faster-whisper."""

import argparse
import os
import sys
import sysconfig
import time
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000
DEFAULT_MODEL = "large-v3-turbo"
DEFAULT_RMS_THRESHOLD = 0.01


def add_nvidia_dll_dirs(site_packages: Path | None = None) -> list[Path]:
    """Register the CUDA DLL folders shipped by the nvidia-* wheels (Windows only).

    Windows does not search site-packages/nvidia/*/bin, so ctranslate2 fails with
    "cublas64_12.dll not found" at the first encode. ctranslate2 loads cuBLAS lazily with a
    plain LoadLibrary, which ignores os.add_dll_directory: the folders must also be on PATH.
    """
    if site_packages is None:
        site_packages = Path(sysconfig.get_paths()["purelib"])
    dirs = sorted(p for p in (site_packages / "nvidia").glob("*/bin") if p.is_dir())
    if sys.platform == "win32" and dirs:
        for d in dirs:
            os.add_dll_directory(str(d))
        os.environ["PATH"] = os.pathsep.join(
            [*map(str, dirs), os.environ.get("PATH", "")]
        )
    return dirs


def rms(audio: np.ndarray) -> float:
    """Root mean square level of a float audio signal in [-1, 1]."""
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


def is_loud_enough(audio: np.ndarray, threshold: float = DEFAULT_RMS_THRESHOLD) -> bool:
    """Cheap pre-filter: Whisper hallucinates text on silence, so skip near-silent clips."""
    return rms(audio) >= threshold


def record(seconds: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Record mono float32 audio from the default microphone."""
    import sounddevice as sd

    audio = sd.rec(
        int(seconds * sample_rate), samplerate=sample_rate, channels=1, dtype="float32"
    )
    sd.wait()
    return audio[:, 0]


def load_wav(path: Path) -> np.ndarray:
    """Load a 16 kHz mono WAV file as float32 in [-1, 1]."""
    from scipy.io import wavfile

    rate, data = wavfile.read(path)
    if rate != SAMPLE_RATE:
        raise ValueError(f"{path}: expected {SAMPLE_RATE} Hz, got {rate} Hz")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        data = data / np.iinfo(data.dtype).max
    return data.astype(np.float32)


def save_wav(path: Path, audio: np.ndarray) -> None:
    from scipy.io import wavfile

    wavfile.write(path, SAMPLE_RATE, (np.clip(audio, -1, 1) * 32767).astype(np.int16))


def load_model(
    name: str = DEFAULT_MODEL, device: str = "cuda", compute_type: str = "int8_float16"
):
    if device == "cuda":
        add_nvidia_dll_dirs()
    from faster_whisper import WhisperModel

    return WhisperModel(name, device=device, compute_type=compute_type)


def transcribe(
    model, audio: np.ndarray, beam_size: int = 5, hotwords: str | None = None
) -> str:
    """hotwords: space-separated jargon Whisper should favour (e.g. "RAG reranker")."""
    segments, _ = model.transcribe(
        audio,
        language="fr",
        beam_size=beam_size,
        vad_filter=True,
        condition_on_previous_text=False,
        word_timestamps=True,
        hallucination_silence_threshold=2.0,
        hotwords=hotwords,
    )
    return " ".join(s.text.strip() for s in segments).strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--compute-type", default="int8_float16")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--threshold", type=float, default=DEFAULT_RMS_THRESHOLD)
    parser.add_argument(
        "--repeat", type=int, default=1, help="number of utterances to record"
    )
    parser.add_argument(
        "--wav", type=Path, help="transcribe this 16 kHz WAV instead of the microphone"
    )
    parser.add_argument(
        "--save", type=Path, help="folder where recorded clips are saved as WAV"
    )
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    model = load_model(args.model, args.device, args.compute_type)
    print(
        f"[load] {args.model} {args.device}/{args.compute_type} in {time.perf_counter() - t0:.1f} s"
    )

    for i in range(1 if args.wav else args.repeat):
        if args.wav:
            audio = load_wav(args.wav)
        else:
            input(f"[{i + 1}/{args.repeat}] Entrée puis parle {args.seconds:.0f} s...")
            audio = record(args.seconds)
            if args.save:
                args.save.mkdir(parents=True, exist_ok=True)
                save_wav(args.save / f"clip_{i + 1:02d}.wav", audio)
        level = rms(audio)
        if not is_loud_enough(audio, args.threshold):
            print(f"[skip] rms={level:.4f} < {args.threshold}: silence")
            continue
        t1 = time.perf_counter()
        text = transcribe(model, audio, args.beam_size)
        print(f"[stt] {time.perf_counter() - t1:.2f} s | rms={level:.4f} | {text!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
