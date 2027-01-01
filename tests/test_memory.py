from datetime import UTC, datetime, timedelta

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
    # A fixed session id: a random one may contain "417" itself.
    assert offline_main(["--thread", "t", "--say", "Mon casier est le 417."]) == 0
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


def remember(store, *facts, user="u"):
    """Store facts dated one day apart, oldest first."""
    for day, fact in enumerate(facts):
        store.put(memory.namespace(user), fact, {"text": fact})
        item = store._data[memory.namespace(user)][fact]
        item.updated_at = datetime(2027, 1, 1, 12, tzinfo=UTC) + timedelta(days=day)


@pytest.fixture
def answers(monkeypatch):
    """Scripted answers to input(); the end of input once they run out."""
    asked = []

    def script(*replies):
        left = list(replies)

        def fake_input(prompt=""):
            asked.append(prompt)
            if not left:
                raise EOFError
            return left.pop(0)

        monkeypatch.setattr("builtins.input", fake_input)
        return asked

    return script


def test_list_memories_returns_every_page_newest_first():
    store = new_store()
    facts = [f"Fait {n}." for n in range(25)]
    remember(store, *facts)

    items = memory.list_memories(store, "u", page_size=10)

    assert [item.value["text"] for item in items] == facts[::-1]


def test_list_memories_ignores_other_users():
    store = new_store()
    remember(store, "Fait de bob.", user="bob")
    assert memory.list_memories(store, "alice") == []


@pytest.mark.parametrize("yes", ["o", "O", " o ", "oui", "OUI", " Oui "])
def test_confirmed_deletion_removes_only_the_chosen_memory(answers, capsys, yes):
    store = new_store()
    remember(store, "Ancien.", "Milieu.", "Récent.")
    remember(store, "Milieu.", user="bob")
    asked = answers("2", yes)

    memory.manage_memories(store, "u")

    assert sorted(stored(store)) == ["Ancien.", "Récent."]
    assert stored(store, "bob") == ["Milieu."]
    assert asked == [
        "Numéro à supprimer (Entrée pour quitter) : ",
        "Supprimer « Milieu. » ? [o/N] ",
    ]
    assert capsys.readouterr().out.splitlines() == [
        "1. [2027-01-03] Récent.",
        "2. [2027-01-02] Milieu.",
        "3. [2027-01-01] Ancien.",
        "Souvenir supprimé. La conversation d'origine reste enregistrée.",
    ]


INVALID = "Numéro invalide, rien n'a été supprimé."
KEPT = "Rien n'a été supprimé."


@pytest.mark.parametrize(
    ("replies", "message"),
    [
        ([], None),
        ([""], None),
        (["0"], INVALID),
        (["-1"], INVALID),
        (["99"], INVALID),
        (["abc"], INVALID),
        (["²"], INVALID),
        (["1"], KEPT),
        (["1", ""], KEPT),
        (["1", "n"], KEPT),
        (["1", "ou"], KEPT),
        (["1", "oui oui"], KEPT),
    ],
)
def test_anything_but_a_confirmed_number_deletes_nothing(
    answers, capsys, replies, message
):
    store = new_store()
    remember(store, "Ancien.", "Récent.")
    answers(*replies)

    memory.manage_memories(store, "u")

    assert sorted(stored(store)) == ["Ancien.", "Récent."]
    printed = capsys.readouterr().out.splitlines()[2:]
    assert [line for line in printed if line] == ([message] if message else [])


@pytest.mark.parametrize("before", [[], ["1"]], ids=["number", "confirmation"])
def test_ctrl_c_deletes_nothing_and_exits_cleanly(monkeypatch, capsys, before):
    store = new_store()
    remember(store, "Ancien.", "Récent.")
    left = list(before)

    def fake_input(prompt=""):
        if left:
            return left.pop(0)
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", fake_input)

    with pytest.raises(SystemExit) as stop:
        memory.manage_memories(store, "u")

    assert stop.value.code == 130
    assert sorted(stored(store)) == ["Ancien.", "Récent."]
    assert capsys.readouterr().out.endswith("Annulé, rien n'a été supprimé.\n")


def test_no_memory_asks_nothing(answers, capsys):
    asked = answers()
    memory.manage_memories(new_store(), "u")
    assert capsys.readouterr().out == "Aucun souvenir.\n"
    assert asked == []


def test_memories_option_lists_without_the_llm(
    offline_main, answers, capsys, monkeypatch
):
    import contextlib

    import langchain_ollama

    store = new_store()
    remember(store, FACT, user="demo")
    monkeypatch.setattr(
        memory,
        "open_memory",
        lambda _: contextlib.nullcontext((InMemorySaver(), store)),
    )
    monkeypatch.setattr(
        langchain_ollama, "ChatOllama", lambda **_: pytest.fail("LLM created")
    )
    answers("")

    assert offline_main(["--user", "demo", "--memories"]) == 0
    assert capsys.readouterr().out == f"1. [2027-01-01] {FACT}\n"


def test_owner_memories_are_refused_outside_a_terminal(offline_main, monkeypatch):
    monkeypatch.setattr(memory, "open_memory", lambda _: pytest.fail("database opened"))
    with pytest.raises(SystemExit, match="terminal"):
        offline_main(["--memories"])


@pytest.mark.parametrize("extra", [["--say", "Bonjour."], ["--thread", "t"]])
def test_memories_option_refuses_chat_options(offline_main, capsys, extra):
    with pytest.raises(SystemExit):
        offline_main(["--user", "demo", "--memories", *extra])
    assert "--memories cannot be used with" in capsys.readouterr().err
