import type { ChatMessage, ChatStreamEvent } from "./types";

export const STOPPED_EARLY = "This answer stopped before it was finished. Please ask again.";
export const CONNECTION_LOST =
  "The connection was lost before this answer finished. Please ask again.";
export const CANCELLED = "Stopped.";

export type DoneEvent = Extract<ChatStreamEvent, { type: "done" }>;
type Change = (m: ChatMessage) => Partial<ChatMessage>;

/** The list with one request's answer changed, and no other message. */
export function updateAnswer(list: ChatMessage[], requestId: number, change: Change): ChatMessage[] {
  return list.map((m) =>
    m.role === "assistant" && m.requestId === requestId ? { ...m, ...change(m) } : m
  );
}

/**
 * Reads one answer to its end. It ends exactly once: done, refused (blocked),
 * failed on the server, cut off (no done event), connection lost, or cancelled.
 * Only done and blocked leave their text standing as the answer; whatever
 * comes after the end is ignored. Never retries. An error before the first
 * event is thrown (unless that event was unreadable): nothing was answered,
 * and the caller knows why.
 */
export async function readAnswer(
  events: AsyncIterable<ChatStreamEvent>,
  update: (change: Change) => void,
  onDone: (event: DoneEvent) => void = () => {}
): Promise<void> {
  let started = false;
  let blocked = false;
  let finished = false;
  const finish = (change: Change) => {
    finished = true;
    update((m) => ({ pending: false, stage: undefined, ...change(m) }));
  };
  const cutOff = (content: string) => finish(() => (blocked ? {} : { content }));

  try {
    for await (const event of events) {
      // Still read to the close: only then has the server freed the chat.
      if (finished) continue;
      started = true;
      if (event.type === "stage") {
        update(() => ({ stage: event.label }));
      } else if (event.type === "token") {
        update((m) => ({ content: m.content + event.content, stage: undefined }));
      } else if (event.type === "blocked") {
        blocked = true;
        update(() => ({ content: event.message, stage: undefined }));
      } else if (event.type === "error") {
        // The turn failed on the server; the next message repairs the thread.
        finish(() => ({ content: event.message }));
      } else if (event.type === "done") {
        finish((m) => ({ content: event.answer ?? m.content }));
        onDone(event);
      }
    }
  } catch (e) {
    if (finished) return;
    if ((e as Error).name === "AbortError") {
      finish((m) => ({ content: m.content ? `${m.content}\n\n*${CANCELLED}*` : CANCELLED }));
      return;
    }
    if (e instanceof SyntaxError) return cutOff(STOPPED_EARLY); // an event that is not JSON
    if (!started) throw e;
    cutOff(CONNECTION_LOST);
    return;
  }
  if (!finished) cutOff(STOPPED_EARLY);
}
