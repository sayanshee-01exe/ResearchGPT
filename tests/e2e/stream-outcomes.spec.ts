import { expect, test } from "@playwright/test";
import {
  CANCELLED,
  CONNECTION_LOST,
  STOPPED_EARLY,
  readAnswer,
  updateAnswer,
} from "../../frontend/src/answerStream";

const FAILED = "Something went wrong while answering. Please ask again.";
const token = (content: string) => ({ type: "token", content });

// ── One answer's lifecycle, without a browser ────────────────────────────────

/** Two questions in one thread; the events (an Error is thrown) go to the second. */
async function answer(steps: unknown[]) {
  let list: any[] = [
    { role: "user", content: "one", requestId: 1 },
    { role: "assistant", content: "First answer.", requestId: 1 },
    { role: "user", content: "two", requestId: 2 },
    { role: "assistant", content: "", pending: true, requestId: 2 },
    { role: "user", content: "three", requestId: 3 },
    { role: "assistant", content: "Third answer.", requestId: 3 },
  ];
  const others = JSON.stringify(list.filter((m) => m.requestId !== 2));
  let read = 0;
  let done = 0;
  async function* events() {
    for (const step of steps) {
      if (step instanceof Error) throw step;
      read += 1;
      yield step as any;
    }
  }
  await readAnswer(events(), (change) => (list = updateAnswer(list, 2, change)), () => (done += 1));
  expect(JSON.stringify(list.filter((m) => m.requestId !== 2))).toBe(others); // never another request's
  expect(list[2].content).toBe("two");
  return { content: list[3].content, pending: list[3].pending, read, done };
}

const closed = () => new TypeError("network error");
const aborted = () => new DOMException("aborted", "AbortError") as unknown as Error;
const DONE = { type: "done", answer: "The answer." };

for (const [name, steps, content, done] of [
  ["done", [token("The "), DONE], "The answer.", 1],
  ["done without a text of its own (/btw)", [token("Side."), { type: "done" }], "Side.", 1],
  ["done, then the connection breaks", [token("The "), DONE, closed()], "The answer.", 1],
  ["done, then cancelled", [DONE, aborted()], "The answer.", 1],
  ["done, then late events", [DONE, { type: "error", message: FAILED }, token("x"), DONE], "The answer.", 1],
  ["an error event", [token("Half"), { type: "error", message: FAILED }], FAILED, 0],
  ["an error event, then a done", [{ type: "error", message: FAILED }, DONE], FAILED, 0],
  ["the stream ends without done", [token("Half")], STOPPED_EARLY, 0],
  ["the stream is empty", [], STOPPED_EARLY, 0],
  ["the connection breaks midway", [token("Half"), closed()], CONNECTION_LOST, 0],
  ["cancelled midway", [token("Half"), aborted()], `Half\n\n*${CANCELLED}*`, 0],
  ["cancelled before any text", [aborted()], CANCELLED, 0],
  ["refused, and closed without done", [{ type: "blocked", message: "No." }], "No.", 0],
  ["unreadable data midway", [token("Half"), new SyntaxError("Unexpected token s")], STOPPED_EARLY, 0],
  ["unreadable data at the start", [new SyntaxError("Unexpected token s")], STOPPED_EARLY, 0],
  ["unreadable data after done", [DONE, new SyntaxError("Unexpected token s")], "The answer.", 1],
  ["an event this page does not know", [{ type: "new" }, DONE], "The answer.", 1],
] as [string, unknown[], string, number][]) {
  test(`answer ends once: ${name}`, async () => {
    const result = await answer(steps);
    expect(result).toEqual({
      content,
      pending: false,
      done,
      read: steps.filter((s) => !(s instanceof Error) && !(s instanceof DOMException)).length, // to its close
    });
  });
}

test("a failure before the first event is the caller's to explain", async () => {
  await expect(answer([new Error("busy")])).rejects.toThrow("busy");
});

test("two answers at once never touch each other", async () => {
  let list: any[] = [1, 2].map((id) => ({ role: "assistant", content: "", pending: true, requestId: id }));
  const turn = () => new Promise((r) => setTimeout(r, 1));
  async function* slowly(steps: unknown[]) {
    for (const step of steps) {
      await turn();
      if (step instanceof Error) throw step;
      yield step as any;
    }
  }
  const run = (id: number, steps: unknown[]) =>
    readAnswer(slowly(steps), (change) => (list = updateAnswer(list, id, change)));
  await Promise.all([
    run(1, [token("One "), token("half"), { type: "error", message: FAILED }]),
    run(2, [token("Two "), token("half"), token(" more"), { type: "done", answer: "Two." }, closed()]),
  ]);
  expect(list.map((m) => [m.content, m.pending])).toEqual([[FAILED, false], ["Two.", false]]);
});

// ── In the page ──────────────────────────────────────────────────────────────

/** Answers the n-th chat request with the n-th script; "break" drops the connection. */
async function scriptChats(page, scripts: unknown[][]) {
  await page.evaluate((scripts) => {
    const real = window.fetch;
    let sent = 0;
    (window as any).chatRequests = () => sent;
    window.fetch = async (url, init) => {
      if (!/\/(chat|btw)$/.test(String(url))) return real(url, init);
      const script = scripts[sent++] ?? [];
      const stream = new ReadableStream({
        async start(controller) {
          for (const step of script) {
            await new Promise((r) => setTimeout(r, 60));
            if (step === "break") return controller.error(new TypeError("network error"));
            controller.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(step)}\n\n`));
          }
          controller.close();
        },
      });
      return new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } });
    };
  }, scripts);
}

async function ask(page, text: string) {
  await page.getByTestId("composer-input").fill(text);
  await page.getByTestId("composer-send").click();
}

test.describe("in the page", () => {
  test.beforeEach(async ({ page }) => {
    const email = `outcomes-${Date.now()}-${Math.floor(Math.random() * 1e4)}@example.com`;
    await page.goto("/signup");
    await page.getByTestId("signup-name").fill("Sayan");
    await page.getByTestId("signup-email").fill(email);
    await page.getByTestId("signup-password").fill("hunter2-password");
    await page.getByTestId("signup-submit").click();
    await expect(page.getByTestId("app-shell")).toBeVisible();
  });

  test("a cut-off answer says so, is not retried, and the next one works", async ({ page }) => {
    await scriptChats(page, [
      [token("Half an answer")],
      [token("Another half"), "break"],
      [token("Whole"), { type: "done", answer: "Whole answer.", graph_state: {} }, "break"],
    ]);
    await ask(page, "first question");
    await expect(page.getByText(STOPPED_EARLY)).toBeVisible();
    await expect(page.getByText("Half an answer")).toHaveCount(0);

    await ask(page, "second question");
    await expect(page.getByText(CONNECTION_LOST)).toBeVisible();
    await expect(page.getByText("Another half")).toHaveCount(0);

    await ask(page, "third question");
    await expect(page.getByText("Whole answer.")).toBeVisible();
    await page.waitForTimeout(200); // the connection breaks after it: nothing changes
    await expect(page.getByText("Whole answer.")).toBeVisible();
    await expect(page.getByText(STOPPED_EARLY)).toHaveCount(1);
    await expect(page.getByText(CONNECTION_LOST)).toHaveCount(1);
    expect(await page.evaluate(() => (window as any).chatRequests())).toBe(3);
  });

  test("a /btw error is shown as the error", async ({ page }) => {
    await scriptChats(page, [[token("Side half"), { type: "error", message: FAILED }]]);
    await ask(page, "/btw what is attention?");
    await expect(page.getByText(FAILED)).toBeVisible();
    await expect(page.getByText("Side half")).toHaveCount(0);
  });
});
