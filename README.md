# Jarvis

[![ci](https://github.com/skogatt80/jarvis/actions/workflows/ci.yml/badge.svg)](https://github.com/skogatt80/jarvis/actions/workflows/ci.yml)
[![licence: MIT](https://img.shields.io/badge/licence-MIT-blue)](LICENSE)

**FR.** Assistant vocal local, en français, sur un vault Obsidian : reconnaissance vocale
(faster-whisper), recherche dans les notes ([rag-vault](https://github.com/skogatt80/rag-vault) :
pgvector hybride, `qwen3:8b` via Ollama), synthèse vocale (Piper). Rien ne quitte la machine, et
l'assistant fonctionne Wi-Fi coupé. Latences mesurées sur un GPU portable de 8 Go : 1,4 à 5,5 s
entre la fin de la question et le premier son. Une mémoire entre les sessions existe pour l'instant
dans un chat texte séparé, pas encore dans la boucle vocale.

---

Local French voice assistant over an Obsidian vault: speech-to-text (faster-whisper), RAG
([rag-vault](https://github.com/skogatt80/rag-vault): pgvector hybrid search, Ollama `qwen3:8b`),
text-to-speech (Piper). Nothing leaves the machine; models are loaded from the local cache
(`HF_HUB_OFFLINE=1`).

## Status

| Part | State |
|---|---|
| Spoken question → answer from the notes → French voice | Works, offline once the models are cached |
| Sources of each answer | Printed in the terminal, not spoken |
| Memory across sessions | Works in a separate text chat (`memory.py`), not in the voice loop |
| End-of-speech detection | To do: the recording window is fixed (6 s) |
| Wake word, interrupting an answer | To do: press Enter to ask, answers play to the end |
| Actions (timers, creating notes) | To do: Jarvis only answers |

## Architecture

```
microphone ─▶ faster-whisper (GPU) ─▶ rag-vault: bge-m3 + pgvector hybrid ─▶ qwen3:8b (Ollama, streamed)
                                                                                   │ sentence by sentence
                                                                     speaker ◀─ Piper (CPU)
```

The text chat (`memory.py`) is a second program: it recalls facts from Postgres, answers with
`qwen3:8b`, then stores what is worth keeping. It does not read the notes.

## Hardware

Measured on Windows 11 with an RTX 4070 Laptop (8 GB): `qwen3:8b` and bge-m3 take 6.3 GB of VRAM in
Ollama, and Whisper runs on the same GPU. The voice loop loads Whisper on CUDA; only `voice_in.py` has a
`--device cpu` option. A microphone and a speaker are needed.

## Setup

- [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com) with `bge-m3` and `qwen3:8b`.
- [rag-vault](https://github.com/skogatt80/rag-vault) cloned **next to this folder** (editable
  dependency, group `rag`, installed by `uv sync`), its Postgres container running
  (`docker start pg-rag`) and its index built.
- The Piper voice `fr_FR-siwis-medium` (`.onnx` and `.onnx.json`) in `voices/`, or another one with
  `--voice`.
- Whisper `large-v3-turbo` already in the Hugging Face cache: the loop never downloads a model. Running
  `uv run voice_in.py --wav question.wav` once, online, fetches it.
- For the memory: a `jarvis` database in the same Postgres container.

## Run

```powershell
uv sync
uv run --env-file ../rag-vault/.env voice_loop.py            # Enter, then speak 6 s
uv run --env-file ../rag-vault/.env voice_loop.py --local    # index with the private zone
```

`--local` reads rag-vault's private index (a Postgres schema the MCP server's role cannot read),
built on the machine only with `rag.py index --backend pg --include-local`. Outside a real terminal
(output piped, e.g. run by an AI agent), `--local` hides the question, answer and source lines and
prints timings only.

## Memory (text chat for now)

```powershell
uv run --env-file ../rag-vault/.env memory.py               # new session, type messages
uv run --env-file ../rag-vault/.env memory.py --thread <id> # resume a session
uv run --env-file ../rag-vault/.env memory.py --user demo --say "..."  # sandbox user
uv run --env-file ../rag-vault/.env memory.py --memories    # list facts, delete one
```

A LangGraph graph `recall` → `respond` → `retain` in the `jarvis` database of `pg-rag`
(`REVOKE CONNECT ... FROM PUBLIC`: the Postgres MCP role cannot connect).
`PostgresSaver` keeps each session (one `thread_id`); `PostgresStore` keeps facts across
sessions under `("memories", user)`, searched with bge-m3. After each message, `qwen3:8b`
extracts one durable fact, or none. Tables are created on first run. LangSmith tracing is
forced off. The default user's messages, replies and facts print to a real terminal only;
any other `--user` is a sandbox that prints everywhere.

`--memories` lists every fact, newest first, and deletes one after confirmation. Only the fact
goes: the original conversation stays in its session, and `--thread` still resumes it.

CI does not check out [rag-vault](https://github.com/skogatt80/rag-vault), which is public but expected in a
sibling folder: it installs `uv sync --frozen --no-group rag`, and the tests that need llama-index are
skipped. The lock is checked by the `uv-lock-check` pre-commit hook instead.

## Latency (2026-09-30, RTX 4070 Laptop 8 GB)

Measured with `--wav` over 4 runs (13 questions, spoken by Piper and resampled to 16 kHz),
from the end of the recording to the first sentence ready to play. Whisper
`large-v3-turbo` (GPU, beam 1), bge-m3 and `qwen3:8b` without thinking (Ollama, GPU),
Piper on CPU, no reranker. One question asked twice in a row (0.96 s the second time,
probably Ollama's prompt cache) is left out.

| Stage | Next questions | First question after start |
|---|---|---|
| Speech-to-text | 0.25–0.32 s | 0.5–3.5 s |
| Retrieval (pgvector hybrid, 5 dense + 5 full-text, up to 10 excerpts) | 0.04–0.09 s (2.2 s once) | 0.05–4.6 s |
| LLM answer | 0.9–3.1 s | 1.0–12 s |
| Piper, first sentence | 0.10–0.40 s | 0.2–0.4 s |
| **Total to first audio** | **1.4–5.5 s** | **1.9–16 s** |

- Live test, Wi-Fi off, microphone, `--local` index: 7.6–8.6 s to first audio
  (speech-to-text 0.6–0.9 s, retrieval 2.1 s, LLM 4.6–5.3 s, Piper 0.2–0.3 s).
- Loading everything once: 14–16 s (38 s on the very first run).
- With the CPU reranker (`--rerank`): 42–112 s per question and 109 s to load, so it stays off for voice.
- The fixed 6 s recording window comes on top: the loop does not detect the end of speech yet.
- VRAM: `qwen3:8b` + bge-m3 stay loaded in Ollama, 6.3 GB of the 8 GB.
- Rechecked on 2026-12-31 with Piper questions: 7.4 s for the first one, then 5.6 and 2.0 s. One question
  asked three times in a row: 17.9 s, then 3.4 and 2.7 s. With a third model loaded in Ollama and other
  work running: 7.4–11.2 s.

## Known limits

- Technical words are sometimes misheard, and the answer can then be made up despite the prompt: on
  2026-12-31, "reranker" was heard as "RIRAC" and `qwen3:8b` invented a meaning for it, three times out
  of three. Check the question and the sources printed in the terminal.
- The latency figures come from synthetic voices; only one live microphone session has been timed.
- Another model loaded in Ollama slows the answers down: 8 GB of VRAM only fits `qwen3:8b`, bge-m3 and
  Whisper.

## Next

- Detect the end of speech instead of a fixed 6 s window.
- Bring the memory (LangGraph + Postgres) into the voice loop.

## Development

```powershell
uv run pytest -q
uv run ruff check . ; uv run ruff format --check .
```

Licence: [MIT](LICENSE).
