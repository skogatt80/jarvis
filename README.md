# Jarvis

Local French voice assistant over my Obsidian vault: speech-to-text (faster-whisper),
RAG (rag-vault: pgvector hybrid search, Ollama `qwen3:8b`), text-to-speech (Piper).
Nothing leaves the machine; models are loaded from the local cache (`HF_HUB_OFFLINE=1`).

## Run

Needs Ollama running, the `pg-rag` container started (`docker start pg-rag`) and
`rag-vault` next to this folder (editable dependency, group `rag`, installed by `uv sync`).

```powershell
uv run --env-file C:/dev/rag-vault/.env voice_loop.py            # Enter, then speak 6 s
uv run --env-file C:/dev/rag-vault/.env voice_loop.py --local    # index with the private zone
```

`--local` reads `private.data_vault_bge_m3` (a schema the Postgres MCP role cannot read),
built from the machine only with
`uv run --env-file .env rag.py index --backend pg --include-local` in `rag-vault`.
Outside a real terminal (output piped, e.g. run by an AI agent), `--local` hides the
question, answer and source lines and prints timings only. Run `--local` yourself, never
through an agent.

## Memory (text chat for now)

```powershell
uv run --env-file C:/dev/rag-vault/.env memory.py               # new session, type messages
uv run --env-file C:/dev/rag-vault/.env memory.py --thread <id> # resume a session
uv run --env-file C:/dev/rag-vault/.env memory.py --user demo --say "..."  # sandbox user
```

A LangGraph graph `recall` → `respond` → `retain` in the `jarvis` database of `pg-rag`
(`REVOKE CONNECT ... FROM PUBLIC`: the Postgres MCP role cannot connect).
`PostgresSaver` keeps each session (one `thread_id`); `PostgresStore` keeps facts across
sessions under `("memories", user)`, searched with bge-m3. After each message, `qwen3:8b`
extracts one durable fact, or none. Tables are created on first run. LangSmith tracing is
forced off. The default user's messages, replies and facts print to a real terminal only;
any other `--user` is a sandbox that prints everywhere.

CI has no access to `rag-vault`: it installs `uv sync --frozen --no-group rag`, and the
tests that need llama-index are skipped. The lock is checked by the `uv-lock-check`
pre-commit hook instead.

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
