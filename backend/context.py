"""Working memory: what a thread stores, and what of it is sent to a model.

Stored: per turn, only the user's own message and the final answer. Every
intermediate message (tool calls, tool results, rewritten queries, discarded
drafts) is removed once the turn has its answer.
"""

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, RemoveMessage, ToolMessage

# query_rewrite_node gives its "user" message an id with this prefix, so it is
# known to be a rewrite without guessing.
REWRITE_ID_PREFIX = "rewrite-"


def _is_tool_message(message: BaseMessage) -> bool:
    return isinstance(message, ToolMessage) or bool(getattr(message, "tool_calls", None))


def _is_answer(message: BaseMessage) -> bool:
    return isinstance(message, AIMessage) and not message.tool_calls and bool(message.content)


def _is_marked_rewrite(message: BaseMessage) -> bool:
    return isinstance(message, HumanMessage) and (message.id or "").startswith(REWRITE_ID_PREFIX)


def prune_removals(messages: list[BaseMessage], turn_start_id: str | None) -> list[RemoveMessage]:
    """RemoveMessages that leave each turn as [user message, final answer].

    Runs over the whole thread, so threads stored before pruning existed are
    cleaned on their next turn, and it is idempotent: a second pass removes
    nothing. Rules:
    - Tool calls, tool results, empty AI messages and marked rewrites go.
    - An unmarked HumanMessage (older threads) is a rewrite if its turn has
      already seen a tool message and the final answer has not come yet: at
      most one AI message since the turn's last tool message (the agent's
      reply; generate_answer's answer comes after it). This turn's own start
      is never a rewrite. Human-Human with no tool message between them is
      two turns (list_papers turns used to store no answer).
    - Each turn keeps its opening HumanMessage and its last answer.
    """
    remove: list[str] = []
    turn: list[BaseMessage] = []

    def close_turn() -> None:
        answers = [m for m in turn[1:] if _is_answer(m)]
        remove.extend(m.id for m in answers[:-1] if m.id)

    seen_tool = False
    ai_since_tool = 0
    for message in messages:
        if _is_tool_message(message) or _is_marked_rewrite(message) or (
            isinstance(message, AIMessage) and not message.content
        ):
            if message.id:
                remove.append(message.id)
            if _is_tool_message(message):
                seen_tool, ai_since_tool = True, 0
            elif isinstance(message, AIMessage):
                ai_since_tool += 1
            continue
        if isinstance(message, HumanMessage):
            is_rewrite = (
                turn and message.id != turn_start_id and seen_tool and ai_since_tool <= 1
            )
            if is_rewrite:
                if message.id:
                    remove.append(message.id)
                continue
            close_turn()
            turn, seen_tool, ai_since_tool = [message], False, 0
            continue
        turn.append(message)
        if isinstance(message, AIMessage):
            ai_since_tool += 1
    close_turn()
    return [RemoveMessage(id=i) for i in remove]
