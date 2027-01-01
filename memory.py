"""Memory for Jarvis: a LangGraph graph recall -> respond -> retain, kept in Postgres.

Short term: PostgresSaver keeps each session (one thread_id) in the `jarvis` database.
Long term: PostgresStore keeps facts across sessions, searched with bge-m3 embeddings.
Everything stays on this machine: Ollama and the pg-rag container.
Run with `uv run --env-file ../rag-vault/.env memory.py` (pgvector password).
"""

import argparse
import os
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.runtime import Runtime

MODEL = "qwen3:8b"
EMBED_MODEL = "bge-m3"
EMBED_DIM = 1024
PG_PARAMS = {
    "host": "127.0.0.1",
    "port": "5432",
    "dbname": "jarvis",
    "user": "postgres",
}
# The owner's real memory; any other user is a sandbox (tests, demos).
DEFAULT_USER = "default"
RECALL_LIMIT = 5
SYSTEM = (
    "Tu es Jarvis, l'assistant personnel de l'utilisateur. Réponds en français, "
    "en trois phrases courtes au plus, sans liste ni mise en forme."
)
MEMORY_HEADER = (
    "Ce que tu sais de l'utilisateur, appris lors de conversations passées :"
)
NO_FACT = "AUCUN"
EXTRACT_PROMPT = (
    "Voici un message de l'utilisateur à son assistant.\n"
    "S'il contient un fait durable sur l'utilisateur (préférence, projet, information "
    "personnelle, rendez-vous) ou une consigne à retenir pour plus tard, réécris-le en "
    "une phrase autonome qui commence par « L'utilisateur ». Sinon, réponds exactement "
    f"{NO_FACT}. Une question n'est pas un fait.\n"
    "Message : {message}\n"
    "Fait :"
)


@dataclass
class Context:
    user_id: str = DEFAULT_USER


class State(MessagesState):
    recalled: list[str]
    retained: str | None


def namespace(user_id: str) -> tuple[str, ...]:
    return ("memories", user_id)


def extract_fact(llm, message: str) -> str | None:
    """One durable fact from the user's message, or None."""
    fact = llm.invoke(EXTRACT_PROMPT.format(message=message)).text.strip()
    if not fact or fact.upper().startswith(NO_FACT):
        return None
    return fact


def build_graph(llm, checkpointer=None, store=None):
    """recall (search the store) -> respond (LLM) -> retain (store a new fact)."""

    def recall(state: State, runtime: Runtime[Context]) -> dict:
        query = state["messages"][-1].text
        items = runtime.store.search(
            namespace(runtime.context.user_id), query=query, limit=RECALL_LIMIT
        )
        return {"recalled": [item.value["text"] for item in items]}

    def respond(state: State) -> dict:
        system = SYSTEM
        if state.get("recalled"):
            facts = "\n".join(f"- {fact}" for fact in state["recalled"])
            system = f"{SYSTEM}\n{MEMORY_HEADER}\n{facts}"
        reply = llm.invoke([SystemMessage(system), *state["messages"]])
        return {"messages": [reply]}

    def retain(state: State, runtime: Runtime[Context]) -> dict:
        said = next(m for m in reversed(state["messages"]) if m.type == "human")
        fact = extract_fact(llm, said.text)
        # Already known (recalled this turn): do not store it twice.
        if fact and fact not in state.get("recalled", []):
            runtime.store.put(
                namespace(runtime.context.user_id), str(uuid.uuid4()), {"text": fact}
            )
        return {"retained": fact}

    builder = StateGraph(State, context_schema=Context)
    builder.add_node("recall", recall)
    builder.add_node("respond", respond)
    builder.add_node("retain", retain)
    builder.add_edge(START, "recall")
    builder.add_edge("recall", "respond")
    builder.add_edge("respond", "retain")
    builder.add_edge("retain", END)
    return builder.compile(checkpointer=checkpointer, store=store)


def chat(graph, text: str, thread_id: str, user_id: str) -> dict:
    """One turn of one session; returns the final state."""
    return graph.invoke(
        {"messages": [HumanMessage(text)]},
        {"configurable": {"thread_id": thread_id}},
        context=Context(user_id=user_id),
    )


def conninfo() -> str:
    """Read from the environment only (uv run --env-file), never from the code."""
    from psycopg.conninfo import make_conninfo

    password = os.environ.get("PG_RAG_PASSWORD")
    if not password:
        raise SystemExit(
            "PG_RAG_PASSWORD is not set: run with "
            "`uv run --env-file ../rag-vault/.env memory.py`"
        )
    return make_conninfo(**PG_PARAMS, password=password)


def disable_cloud_tracing() -> None:
    """LangSmith comes with langchain-core: never send a trace of the memory out."""
    from langsmith import utils

    for var in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2"):
        os.environ[var] = "false"
    # LangSmith caches environment variables on first read.
    utils.get_env_var.cache_clear()


@contextmanager
def open_memory(conn: str):
    """Checkpointer and store on the `jarvis` database, tables created if missing."""
    from langchain_ollama import OllamaEmbeddings
    from langgraph.checkpoint.postgres import PostgresSaver
    from langgraph.store.postgres import PostgresStore

    index = {
        "dims": EMBED_DIM,
        "embed": OllamaEmbeddings(model=EMBED_MODEL),
        "fields": ["text"],
    }
    with (
        PostgresSaver.from_conn_string(conn) as saver,
        PostgresStore.from_conn_string(conn, index=index) as store,
    ):
        saver.setup()
        store.setup()
        yield saver, store


def prompts():
    """Typed messages until an empty line or end of input."""
    while True:
        try:
            text = input("> ")
        except EOFError:
            return
        if not text.strip():
            return
        yield text


def list_memories(store, user_id: str, page_size: int = 100) -> list:
    """Every memory of one user, newest first (a search returns one page only)."""
    items = []
    while page := store.search(namespace(user_id), limit=page_size, offset=len(items)):
        items.extend(page)
    return sorted(items, key=lambda item: item.updated_at, reverse=True)


def ask(question: str) -> str:
    """One typed answer; empty at the end of input, clean exit on Ctrl+C."""
    try:
        return input(question).strip()
    except EOFError:
        print()
        return ""
    except KeyboardInterrupt:
        print("\nAnnulé, rien n'a été supprimé.")
        raise SystemExit(130) from None


def manage_memories(store, user_id: str) -> None:
    """Print the user's memories, then delete one if they pick and confirm it."""
    items = list_memories(store, user_id)
    if not items:
        print("Aucun souvenir.")
        return
    for number, item in enumerate(items, 1):
        day = item.updated_at.astimezone().date()
        print(f"{number}. [{day}] {item.value['text']}")
    choice = ask("Numéro à supprimer (Entrée pour quitter) : ")
    if not choice:
        return
    if not choice.isdecimal() or not 1 <= int(choice) <= len(items):
        print("Numéro invalide, rien n'a été supprimé.")
        return
    item = items[int(choice) - 1]
    if ask(f"Supprimer « {item.value['text']} » ? [o/N] ").lower() not in ("o", "oui"):
        print("Rien n'a été supprimé.")
        return
    store.delete(namespace(user_id), item.key)
    print("Souvenir supprimé. La conversation d'origine reste enregistrée.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--say",
        action="append",
        help="message to send instead of a prompt (repeatable)",
    )
    parser.add_argument("--thread", help="session to resume; a new one by default")
    parser.add_argument("--user", default=DEFAULT_USER)
    parser.add_argument(
        "--memories",
        action="store_true",
        help="list the user's memories and optionally delete one, without chatting",
    )
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args(argv)
    if "." in args.user:
        parser.error("--user cannot contain a dot: the memory store refuses it")
    if args.memories and (args.say or args.thread):
        parser.error("--memories cannot be used with --say or --thread")

    disable_cloud_tracing()
    # The owner's memory prints to a real terminal only, never to a pipe an agent reads.
    show = args.user != DEFAULT_USER or sys.stdout.isatty()
    if args.memories:
        if not show:
            raise SystemExit("[private] --memories needs a real terminal")
        with open_memory(conninfo()) as (_, store):
            manage_memories(store, args.user)
        return 0
    if not show:
        print("[private] not a terminal: messages, replies and facts are hidden")

    from langchain_ollama import ChatOllama

    llm = ChatOllama(model=args.model, reasoning=False)
    thread_id = args.thread or str(uuid.uuid4())
    print(f"[session] thread {thread_id} | user {args.user}")
    with open_memory(conninfo()) as (saver, store):
        graph = build_graph(llm, checkpointer=saver, store=store)
        for text in args.say or prompts():
            t0 = time.perf_counter()
            state = chat(graph, text, thread_id, args.user)
            seconds = time.perf_counter() - t0
            if show:
                if args.say:
                    print(f"> {text}")
                print(f"[jarvis] {state['messages'][-1].text}")
                print(f"[recalled] {state['recalled']}")
                print(f"[retained] {state['retained']}")
            print(f"[time] {seconds:.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
