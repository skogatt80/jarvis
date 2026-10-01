"""Voice loop for Jarvis: spoken question -> faster-whisper -> RAG over the vault -> Piper.

Everything stays on this machine: Ollama, Postgres (pg-rag container) and cached models.
Run with `uv run --env-file C:/dev/rag-vault/.env voice_loop.py` (pgvector password).
"""

import argparse
import os
import re
import sys
import time
from pathlib import Path

import voice_in

VOICE = Path(__file__).parent / "voices" / "fr_FR-siwis-medium.onnx"
QA_TEMPLATE = (
    "Extraits des notes de l'utilisateur :\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Tu es Jarvis, un assistant vocal. En t'appuyant uniquement sur ces extraits, "
    "réponds en français, en trois phrases courtes au plus, sans liste, titre ni mise "
    "en forme. La question porte sur le contenu des notes, jamais sur toi. Si une "
    "information n'est pas dans les extraits, ne l'invente pas et dis-le simplement.\n"
    "Question : {query_str}\n"
    "Réponse : "
)
NOTHING_FOUND = "Je n'ai rien trouvé dans les notes à ce sujet."
# Vault jargon Whisper mishears in French ("vrager" for RAG, "Jarvie").
HOTWORDS = "Jarvis RAG reranker embedding pgvector bge-m3 Piper Ollama Obsidian"
# Respelled so the French voice says them the English way.
PRONUNCIATIONS = {"Jarvis": "Djarvisse"}

# Wikilink or embed: the alias if any, else the note name without #heading or ^block.
WIKILINK_RE = re.compile(r"!?\[\[([^\]|#^]*)(?:[#^][^\]|]*)?(?:\|([^\]]*))?\]\]")
# Link or image, with one level of parentheses allowed in the URL.
MD_LINK_RE = re.compile(r"!?\[([^\]]*)\]\((?:[^()\s]|\([^()]*\))*\)")
BULLET_RE = re.compile(r"^\s*[-*+]\s+(?:\[[ xX]\]\s+)?", re.MULTILINE)
HEADING_QUOTE_RE = re.compile(r"^\s{0,3}(?:#{1,6}|>)\s*", re.MULTILINE)
# Emphasis only around words, so snake_case names and 2*3 stay intact.
EMPHASIS_RE = re.compile(r"(?<!\w)(\*\*|__|\*|_)(?=\S)(.+?)(?<=\S)\1(?!\w)")


def speakable(text: str) -> str:
    """Plain sentences for Piper: no Markdown, some words respelled for the French voice."""
    text = WIKILINK_RE.sub(lambda m: (m.group(2) or m.group(1)).strip(), text)
    text = MD_LINK_RE.sub(r"\1", text)
    text = BULLET_RE.sub("", text)
    text = HEADING_QUOTE_RE.sub("", text)
    text = EMPHASIS_RE.sub(r"\2", text)
    text = text.replace("`", "")
    for word, spoken in PRONUNCIATIONS.items():
        pattern = rf"(?<!\w){re.escape(word)}(?!\w)"
        text = re.sub(pattern, lambda _, s=spoken: s, text, flags=re.IGNORECASE)
    return " ".join(text.split())


def answer(engine, question: str) -> tuple[str, list[str], dict[str, float]]:
    """Answer, source paths and stage timings; same work as engine.query, split in two."""
    from llama_index.core import QueryBundle

    bundle = QueryBundle(question)
    t0 = time.perf_counter()
    nodes = engine.retrieve(bundle)
    t1 = time.perf_counter()
    if not nodes:
        return NOTHING_FOUND, [], {"retrieve": t1 - t0, "llm": 0.0}
    response = engine.synthesize(bundle, nodes)
    t2 = time.perf_counter()
    sources = list(
        dict.fromkeys(n.node.metadata["path"] for n in response.source_nodes)
    )
    return str(response), sources, {"retrieve": t1 - t0, "llm": t2 - t1}


def speak(voice, text: str, play: bool = True) -> float:
    """Synthesize sentence by sentence, playing each one as soon as it is ready.

    Returns the seconds until the first sentence was ready to play.
    """
    t0 = time.perf_counter()
    first = 0.0
    for i, chunk in enumerate(voice.synthesize(text)):
        if i == 0:
            first = time.perf_counter() - t0
        if play:
            import sounddevice as sd

            sd.play(chunk.audio_int16_array, chunk.sample_rate)
            sd.wait()
    return first


def load(args):
    """Load every model once: Whisper, Piper, the index and the LLM (warmed up)."""
    import rag
    from llama_index.core import PromptTemplate, QueryBundle
    from piper import PiperVoice

    whisper = voice_in.load_model(args.whisper_model)
    voice = PiperVoice.load(args.voice)
    llm = rag.ollama_llm(thinking=False)
    index = rag.load_index(rag.DEFAULT_EMBED, args.backend, include_local=args.local)
    engine = rag.query_engine(
        index,
        args.backend,
        args.rerank,
        llm=llm,
        text_qa_template=PromptTemplate(QA_TEMPLATE),
    )
    # First calls load bge-m3 and qwen3 into Ollama: pay for it before the first question.
    engine.retrieve(QueryBundle("amorçage"))
    llm.complete("Réponds OK.")
    return whisper, voice, engine


def turn(whisper, voice, engine, audio, args, show: bool) -> None:
    """One question: transcribe, answer from the notes, speak, print stage timings."""
    if not voice_in.is_loud_enough(audio, args.threshold):
        print("[skip] silence")
        return
    t0 = time.perf_counter()
    question = voice_in.transcribe(whisper, audio, args.beam_size, HOTWORDS)
    stt = time.perf_counter() - t0
    if not question.strip():
        print("[skip] no speech")
        return
    text, sources, timings = answer(engine, question)
    if show:
        print(f"[q] {question!r}\n[a] {text!r}\n[src] {', '.join(sources)}")
    tts_first = speak(voice, speakable(text), play=not args.no_play)
    total = stt + timings["retrieve"] + timings["llm"] + tts_first
    print(
        f"[time] stt {stt:.2f} s | retrieve {timings['retrieve']:.2f} s | "
        f"llm {timings['llm']:.2f} s | tts 1st sentence {tts_first:.2f} s | "
        f"total to first audio {total:.2f} s"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wav", type=Path, nargs="+", help="16 kHz WAV questions instead of the mic"
    )
    parser.add_argument("--repeat", type=int, default=1, help="rounds of questions")
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument(
        "--threshold", type=float, default=voice_in.DEFAULT_RMS_THRESHOLD
    )
    parser.add_argument("--whisper-model", default=voice_in.DEFAULT_MODEL)
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--voice", type=Path, default=VOICE)
    parser.add_argument("--backend", choices=["chroma", "pg"], default="pg")
    parser.add_argument("--rerank", action="store_true", help="CPU reranker (slow)")
    parser.add_argument(
        "--local", action="store_true", help="index that includes the private zone"
    )
    parser.add_argument("--no-play", action="store_true")
    args = parser.parse_args(argv)

    # Never download a model: the loop must work with the network cut.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    # Private answers print to a real terminal only, never to a pipe an agent reads.
    show = not args.local or sys.stdout.isatty()
    if not show:
        print("[private] not a terminal: questions, answers and sources are hidden")

    t0 = time.perf_counter()
    whisper, voice, engine = load(args)
    print(f"[load] {time.perf_counter() - t0:.1f} s")

    clips = (args.wav or [None]) * args.repeat
    for i, clip in enumerate(clips):
        if clip:
            audio = voice_in.load_wav(clip)
        else:
            input(f"[{i + 1}/{len(clips)}] Entrée puis parle {args.seconds:.0f} s...")
            audio = voice_in.record(args.seconds)
        try:
            turn(whisper, voice, engine, audio, args, show)
        # Any failure (Ollama, Postgres, Piper) ends the turn, never the session.
        except Exception as exc:  # noqa: BLE001
            print(f"[error] {type(exc).__name__}" + (f": {exc}" if show else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
