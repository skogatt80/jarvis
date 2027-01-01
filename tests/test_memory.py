import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

import memory

FACT = "L'utilisateur aime le vert."


class ScriptedLLM:
    """Stands in for ChatOllama: canned replies in order, every prompt recorded."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return AIMessage(self.replies.pop(0))


def new_store():
    embed = DeterministicFakeEmbedding(size=16)
    return InMemoryStore(index={"dims": 16, "embed": embed, "fields": ["text"]})


def graph_with(llm, store, saver=None):
    return memory.build_graph(llm, checkpointer=saver or InMemorySaver(), store=store)


def system_prompt(llm, call):
    return llm.prompts[call][0].content


def stored(store, user="u"):
    return [item.value["text"] for item in store.search(memory.namespace(user))]


def test_fact_from_one_session_is_recalled_in_a_new_one():
    store, saver = new_store(), InMemorySaver()
    # Each turn calls the LLM twice: the reply, then the fact extraction.
    llm = ScriptedLLM("Noté.", FACT, "Le vert.", memory.NO_FACT)
    graph = graph_with(llm, store, saver)

    memory.chat(graph, "J'aime le vert.", "session-1", "u")
    state = memory.chat(graph, "Quelle est ma couleur préférée ?", "session-2", "u")

    assert stored(store) == [FACT]
    assert memory.MEMORY_HEADER not in system_prompt(llm, 0)
    assert FACT in system_prompt(llm, 2)
    # A new session starts without the previous conversation.
    assert [m.text for m in state["messages"]] == [
        "Quelle est ma couleur préférée ?",
        "Le vert.",
    ]
    assert state["recalled"] == [FACT]
    assert state["retained"] is None


def test_no_fact_stores_nothing():
    store = new_store()
    graph = graph_with(ScriptedLLM("Bonjour.", memory.NO_FACT), store)

    state = memory.chat(graph, "Salut", "s", "u")

    assert stored(store) == []
    assert state["retained"] is None


def test_history_is_kept_within_a_session():
    llm = ScriptedLLM("Bonjour.", memory.NO_FACT, "Tu as dit salut.", memory.NO_FACT)
    graph = graph_with(llm, new_store())

    memory.chat(graph, "Salut", "s", "u")
    state = memory.chat(graph, "Qu'ai-je dit ?", "s", "u")

    assert len(state["messages"]) == 4
    assert [m.text for m in llm.prompts[2][1:]] == [
        "Salut",
        "Bonjour.",
        "Qu'ai-je dit ?",
    ]


def test_known_fact_is_not_stored_twice():
    store = new_store()
    llm = ScriptedLLM("Noté.", FACT, "Je sais.", FACT)
    graph = graph_with(llm, store)

    memory.chat(graph, "J'aime le vert.", "s1", "u")
    memory.chat(graph, "J'aime toujours le vert.", "s2", "u")

    assert stored(store) == [FACT]


def test_users_do_not_share_memories():
    store = new_store()
    llm = ScriptedLLM("Noté.", FACT, "Je ne sais pas.", memory.NO_FACT)
    graph = graph_with(llm, store)

    memory.chat(graph, "J'aime le vert.", "s1", "alice")
    state = memory.chat(graph, "Quelle est ma couleur préférée ?", "s2", "bob")

    assert state["recalled"] == []
    assert stored(store, "bob") == []


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (memory.NO_FACT, None),
        (f" {memory.NO_FACT}.", None),
        ("aucun", None),
        ("", None),
        (f"  {FACT}\n", FACT),
    ],
)
def test_extract_fact(reply, expected):
    assert memory.extract_fact(ScriptedLLM(reply), "message") == expected


def test_extract_fact_puts_the_message_in_the_prompt():
    llm = ScriptedLLM(memory.NO_FACT)
    memory.extract_fact(llm, "J'aime le vert.")
    assert "Message : J'aime le vert." in llm.prompts[0]


def test_conninfo_requires_the_password(monkeypatch):
    monkeypatch.delenv("PG_RAG_PASSWORD", raising=False)
    with pytest.raises(SystemExit, match="PG_RAG_PASSWORD"):
        memory.conninfo()


def test_conninfo_targets_the_jarvis_database(monkeypatch):
    from psycopg.conninfo import conninfo_to_dict

    monkeypatch.setenv("PG_RAG_PASSWORD", "p@ss word")
    params = conninfo_to_dict(memory.conninfo())
    assert params["dbname"] == "jarvis"
    assert params["password"] == "p@ss word"


@pytest.fixture
def offline_main(monkeypatch):
    """main() with a scripted LLM and in-memory saver and store."""
    import contextlib

    import langchain_ollama

    monkeypatch.setenv("PG_RAG_PASSWORD", "x")
    monkeypatch.setattr(
        langchain_ollama, "ChatOllama", lambda **_: ScriptedLLM("Le 417.", FACT)
    )
    monkeypatch.setattr(
        memory,
        "open_memory",
        lambda _: contextlib.nullcontext((InMemorySaver(), new_store())),
    )
    monkeypatch.setattr(memory, "disable_cloud_tracing", lambda: None)
    return memory.main


def test_owner_memory_is_hidden_outside_a_terminal(offline_main, capsys):
    assert offline_main(["--say", "Mon casier est le 417."]) == 0
    out = capsys.readouterr().out
    assert "[private]" in out
    assert "417" not in out
    assert "[time]" in out


def test_sandbox_user_prints_everything(offline_main, capsys):
    offline_main(["--user", "demo", "--say", "Mon casier est le 417."])
    out = capsys.readouterr().out
    assert "[private]" not in out
    assert "[jarvis] Le 417." in out
    assert f"[retained] {FACT}" in out


def test_user_with_a_dot_is_refused_up_front(offline_main, capsys):
    with pytest.raises(SystemExit):
        offline_main(["--user", "first.last", "--say", "Bonjour."])
    assert "--user cannot contain a dot" in capsys.readouterr().err


def test_cloud_tracing_stays_off_even_if_enabled(monkeypatch):
    from langsmith import utils

    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    # Recorded so monkeypatch restores it after disable_cloud_tracing sets it.
    monkeypatch.delenv("LANGSMITH_TRACING_V2", raising=False)
    utils.get_env_var.cache_clear()
    assert utils.tracing_is_enabled() is True

    memory.disable_cloud_tracing()
    assert utils.tracing_is_enabled() is False
    utils.get_env_var.cache_clear()
