# jarvis

## Mission
Assistant vocal local en français sur un vault Obsidian : faster-whisper, rag-vault (dépendance
éditable `../rag-vault`), `qwen3:8b` via Ollama, Piper. Rien ne quitte la machine.

## Commandes
- Installation : `uv sync` (groupe `rag` inclus) ; CI : `uv sync --frozen --no-group rag`
- Tests : `uv run pytest -q` ; lint : `uv run ruff check . ; uv run ruff format --check .`
- Boucle vocale : `uv run --env-file ../rag-vault/.env voice_loop.py`
- Mémoire (chat texte) : `uv run --env-file ../rag-vault/.env memory.py` ; un agent utilise toujours
  `--user demo`, jamais l'utilisateur par défaut (mémoire personnelle)

## Confidentialité (non négociable)
- Un agent ne lance **jamais** `--local` (index privé) : sa sortie partirait dans le contexte d'un
  LLM cloud. Hors d'un vrai terminal, `--local` n'affiche que les temps, et un test le vérifie.
- Ne jamais afficher le contenu de `.env` ni des enregistrements (`clips/`, `*.wav`).

## Après chaque modification de code
Lancer `uv run pytest -q` puis `uv run ruff check .` sans attendre qu'on le demande, et donner le
résultat réel.

## Conventions
- Dépendances via `uv add` (jamais `pip`) ; `uv.lock` versionné, vérifié par le hook `uv-lock-check`.
- Une issue = une branche `feat/<issue>` = une PR. Actions GitHub épinglées par SHA.
