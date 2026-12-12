"""Repair a thread whose last turn never finished.

prune_history runs last, so a turn that dies midway (a stream error, a client
disconnect, a restart) leaves its question plus whatever the graph had
written: an agent message with tool calls and no results, partial results, a
rewrite. Older turns are sent to the model as stored, and OpenAI rejects a
tool call without its results (400) on every later turn, so the chat is stuck.

The repair is deterministic, with no model call: everything after the
interrupted question goes, and a marked note answers it, so the thread is
again [question, answer] pairs. If the answer step had finished (only the
clean-up was lost), that answer is kept instead of the note.
"""

import logging
import uuid
from dataclasses import dataclass

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, RemoveMessage, ToolMessage

from backend.context import (
    INTERRUPTED_ID_PREFIX,
    _is_answer,
    _is_marked_rewrite,
    prune_removals,
)

logger = logging.getLogger(__name__)

INTERRUPTED_TEXT = "That request was interrupted before I could answer. Please ask it again."


def interrupted_marker() -> AIMessage:
    return AIMessage(content=INTERRUPTED_TEXT, id=f"{INTERRUPTED_ID_PREFIX}{uuid.uuid4().hex}")


@dataclass
class Repair:
    removals: list[RemoveMessage]
    add_note: bool  # False when the finished answer is kept


def _unanswered_tool_calls(messages: list[BaseMessage]) -> bool:
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    return any(
        call.get("id") not in answered
        for m in messages if isinstance(m, AIMessage)
        for call in (m.tool_calls or [])
    )


def plan_repair(messages: list[BaseMessage], recorded_answer: str | None = None) -> Repair | None:
    """None for a clean thread. recorded_answer: state["answer"], which the
    chat input resets every turn and only generate_answer sets, so it names
    the last turn's finished answer, if there is one."""
    start = next(
        (i for i in range(len(messages) - 1, -1, -1)
         if isinstance(messages[i], HumanMessage) and not _is_marked_rewrite(messages[i])),
        None,
    )
    if start is None:
        return None
    tail = messages[start + 1:]
    clean_tail = len(tail) == 1 and _is_answer(tail[0])
    if clean_tail and not _unanswered_tool_calls(messages):
        return None

    last = messages[-1]
    keep = (
        bool(tail) and _is_answer(last) and bool(recorded_answer)
        and isinstance(last.content, str) and last.content == recorded_answer
    )
    gone = [m for m in (tail[:-1] if keep else tail) if m.id]
    removals = prune_removals(messages[:start], None) + [RemoveMessage(id=m.id) for m in gone]
    return Repair(removals=removals, add_note=not keep)


def recover_thread(graph, config: dict) -> bool:
    """Repair the thread's checkpoint if its last turn was interrupted.
    Call it holding the thread's lock: a live turn looks interrupted too."""
    values = graph.get_state(config).values or {}
    repair = plan_repair(values.get("messages") or [], values.get("answer"))
    if repair is None:
        return False
    update = list(repair.removals) + ([interrupted_marker()] if repair.add_note else [])
    # As the last node, so the checkpoint has no pending task left and the
    # next run starts clean at the router.
    graph.update_state(config, {"messages": update}, as_node="prune_history")
    logger.warning(
        "thread %s: repaired an interrupted turn (%d message(s) removed, %s)",
        config["configurable"]["thread_id"], len(repair.removals),
        "note added" if repair.add_note else "finished answer kept",
    )
    return True


def repaired_view(messages: list[BaseMessage], recorded_answer: str | None = None) -> list[BaseMessage]:
    """The messages as recover_thread would leave them, without writing: what
    GET /messages shows for an interrupted thread before the next request
    repairs it. Only for a thread that is not locked (a live turn looks
    interrupted too)."""
    repair = plan_repair(messages, recorded_answer)
    if repair is None:
        return messages
    gone = {r.id for r in repair.removals}
    kept = [m for m in messages if m.id not in gone]
    return kept + ([interrupted_marker()] if repair.add_note else [])
