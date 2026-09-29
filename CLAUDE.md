# python-starter

## Mission
Dépôt modèle (template GitHub) pour démarrer un projet Python : uv, Ruff, pre-commit, pytest, CI GitHub Actions et Dependabot.

## Commandes
- Installation : `uv sync`
- Tests : `uv run pytest -q`
- Lint/format : `uv run ruff check --fix . ; uv run ruff format .`
- Même vérification que la CI : `uv sync --locked ; uv run ruff check . ; uv run ruff format --check . ; uv run pytest -q`
- Hooks : `uv run pre-commit run --all-files`

## Après chaque modification de code
Lancer `uv run pytest -q` puis `uv run ruff check .` sans attendre qu'on le demande, et donner le résultat réel.

## Structure
- `main.py` à la racine (point d'entrée), tests dans `tests/` (`test_*.py`).
- CI : `.github/workflows/ci.yml` (actions épinglées par SHA) ; Dependabot : `.github/dependabot.yml`.
- Pas de `src/` ni de `docs/` pour l'instant : les créer seulement si le projet dérivé en a besoin.

## Conventions
- Pas de nouvelle dépendance sans justification ; ajout via `uv add` (ou `uv add --dev`), jamais `pip`.
- `uv.lock` est versionné et doit rester à jour (la CI utilise `--locked`).
- Une issue = une branche `feat/<issue>` = une PR.

## À ne jamais faire
- Committer `.env` ou des données réelles.
- Désactiver un hook pre-commit ou une étape de CI pour faire passer un changement.
