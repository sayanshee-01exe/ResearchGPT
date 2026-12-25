"""The checkpoint write guard (backend/checkpointer.py guard_writes) on a
real LangGraph graph and SqliteSaver: writes only from a running turn that
holds its chat's lock, and the lease that proves it is never stored, traced
or logged."""

import copy
import logging
import sqlite3
from typing import Annotated, TypedDict

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from backend.checkpointer import LEASE_KEY, LockLost, guard_writes
from backend.deadlines import Stopped, Work
from backend.recovery import recover_thread
from backend.thread_lock import InProcessThreadLock, LockLease


class State(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    answer: str | None


class Recorder:
    """Wraps the saver's put/put_writes (under the guard) to see what reaches it."""

    def __init__(self, saver):
        self.configs = []
        for name in ("put", "put_writes"):
            inner = getattr(saver, name)

            def record(config, *args, _inner=inner, **kwargs):
                self.configs.append(config)
                return _inner(config, *args, **kwargs)

            import functools

            setattr(saver, name, functools.wraps(inner)(record))


@pytest.fixture
def setup(tmp_path):
    conn = sqlite3.connect(tmp_path / "cp.db", check_same_thread=False)
    saver = SqliteSaver(conn)
    recorder = Recorder(saver)
    lock = InProcessThreadLock()
    guard_writes(saver, lock)
    behaviour = {"fail": False}

    def router(state):
        if behaviour["fail"]:
            raise RuntimeError("interrupted")
        return {}

    def generate_answer(state):
        return {"messages": [AIMessage(content="An answer.")], "answer": "An answer."}

    builder = StateGraph(State)
    builder.add_node("router", router)
    builder.add_node("generate_answer", generate_answer)
    builder.add_node("prune_history", lambda state: {})
    builder.add_edge(START, "router")
    builder.add_edge("router", "generate_answer")
    builder.add_edge("generate_answer", "prune_history")
    builder.add_edge("prune_history", END)
    graph = builder.compile(checkpointer=saver)
    yield type("Setup", (), dict(graph=graph, lock=lock, recorder=recorder, behaviour=behaviour,
                                 db=tmp_path / "cp.db", saver=saver))
    conn.close()


def turn(lock, sid="chat-1"):
    token = lock.acquire(sid)
    execution = lock.execution(sid, token)
    assert lock.begin(execution)
    lease = LockLease(sid, token)
    return token, execution, {"configurable": {"thread_id": sid, LEASE_KEY: lease}}


def run(graph, config, text="hello"):
    return list(graph.stream({"messages": [HumanMessage(content=text)]}, config))


def test_a_running_turn_writes_and_every_write_carries_its_lease(setup):
    token, _, config = turn(setup.lock)
    run(setup.graph, config)
    assert setup.recorder.configs
    for seen in setup.recorder.configs:
        assert seen["configurable"][LEASE_KEY].token == token
        # No subgraphs: every write is in the root namespace.
        assert seen["configurable"].get("checkpoint_ns", "") == ""
    assert setup.graph.get_state(config).values["answer"] == "An answer."


def test_recovery_writes_through_the_guard_with_the_same_lease(setup):
    token, _, config = turn(setup.lock)
    setup.behaviour["fail"] = True
    with pytest.raises(RuntimeError, match="interrupted"):
        run(setup.graph, config)
    setup.behaviour["fail"] = False
    before = len(setup.recorder.configs)
    assert recover_thread(setup.graph, config)
    assert len(setup.recorder.configs) > before
    assert all(c["configurable"][LEASE_KEY].token == token for c in setup.recorder.configs[before:])


def test_a_write_outside_a_chat_turn_fails_loudly(setup):
    with pytest.raises(LockLost, match="outside a chat turn"):
        run(setup.graph, {"configurable": {"thread_id": "chat-1"}})
    assert setup.recorder.configs == []


def test_a_lease_for_another_chat_is_refused(setup):
    _, _, config = turn(setup.lock, "chat-1")
    config["configurable"]["thread_id"] = "chat-2"
    with pytest.raises(LockLost, match="another chat"):
        run(setup.graph, config)


def test_an_old_execution_cannot_write_after_a_new_token_holds_the_chat(setup):
    old_token, _, old_config = turn(setup.lock)
    with setup.lock._mutex:
        # The old turn's lock is lost and the chat moves on to a new holder
        # while the old turn is still running (with Postgres: its connection
        # dropped and another worker took the chat). A running execution is
        # never released (A1), so the registry entry is dropped directly.
        holder = setup.lock._holders.pop("chat-1")
        setup.lock._mark_lost(holder, "test")
    new_token, _, new_config = turn(setup.lock)
    with pytest.raises(LockLost):
        run(setup.graph, old_config)
    run(setup.graph, new_config)  # the new holder writes fine
    assert all(c["configurable"][LEASE_KEY].token == new_token for c in setup.recorder.configs)


def test_no_new_write_after_the_execution_is_done(setup):
    token, execution, config = turn(setup.lock)
    setup.lock.end(execution)
    with pytest.raises(LockLost):
        run(setup.graph, config)


def test_the_closed_flag_refuses_writes(setup):
    _, _, config = turn(setup.lock)
    setup.lock.close_writes()
    with pytest.raises(LockLost, match="closing"):
        run(setup.graph, config)


def test_a_deep_copied_config_keeps_working(setup):
    token, _, config = turn(setup.lock)
    run(setup.graph, copy.deepcopy(config))
    assert setup.graph.get_state(config).values["answer"] == "An answer."


def test_the_lease_is_never_stored_traced_or_logged(setup, caplog):
    token, _, config = turn(setup.lock)
    seen = []

    class Tracer(BaseCallbackHandler):
        def _record(self, *args, **kwargs):
            seen.append(repr(args) + repr(kwargs))

        on_chain_start = on_chain_end = on_chain_error = _record

    config = {**config, "callbacks": [Tracer()]}
    with caplog.at_level(logging.DEBUG):
        run(setup.graph, config)
    assert seen
    assert not any(token in entry for entry in seen)
    assert not any(LEASE_KEY in entry for entry in seen)  # not copied into run metadata either
    assert token not in caplog.text
    for checkpoint in setup.saver.list({"configurable": {"thread_id": "chat-1"}}):
        assert LEASE_KEY not in checkpoint.metadata
        assert token not in repr(checkpoint.metadata) and token not in repr(checkpoint.config)
    setup.saver.conn.commit()
    assert token.encode() not in setup.db.read_bytes()


def test_an_answer_that_is_over_writes_nothing_more(setup):
    """Its lock is still held: a step that could not be interrupted runs on."""
    token, _, _ = turn(setup.lock)
    over, complete = Work(0), Work(30)
    complete.complete_answer()
    complete.cancel()  # the client left after the answer was finished

    def config(work):
        return {"configurable": {"thread_id": "chat-1", LEASE_KEY: LockLease("chat-1", token, work)}}

    with pytest.raises(Stopped, match="timed out"):
        run(setup.graph, config(over))
    assert setup.recorder.configs == []
    run(setup.graph, config(complete))
    assert setup.graph.get_state(config(complete)).values["answer"] == "An answer."
