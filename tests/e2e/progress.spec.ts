import { expect, test } from "@playwright/test";

const SHOTS = "tests/screenshots";

/** Serve a scripted SSE stream so the UI can be tested without paying for LLM calls. */
async function stubChat(page, events: object[], delayMs = 150) {
  await page.route("**/chat", async (route) => {
    const body = events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join("");
    await new Promise((r) => setTimeout(r, delayMs));
    await route.fulfill({
      status: 200,
      headers: { "Content-Type": "text/event-stream" },
      body,
    });
  });
}

test.beforeEach(async ({ page }) => {
  const email = `progress-${Date.now()}-${Math.floor(Math.random() * 1e4)}@example.com`;
  await page.goto("/signup");
  await page.getByTestId("signup-name").fill("Sayan");
  await page.getByTestId("signup-email").fill(email);
  await page.getByTestId("signup-password").fill("hunter2-password");
  await page.getByTestId("signup-submit").click();
  await expect(page.getByTestId("app-shell")).toBeVisible();
});

test("a slow answer shows what the system is doing, not a bare spinner", async ({ page }) => {
  // The stream stays open: one that ends here would be a cut-off answer.
  await page.evaluate(() => {
    const real = window.fetch;
    window.fetch = async (url, init) => {
      if (!String(url).endsWith("/chat")) return real(url, init);
      const events = [
        { type: "stage", node: "router", label: "Understanding your question" },
        { type: "stage", node: "retrieval", label: "Searching your papers" },
      ];
      const body = new ReadableStream({
        start: (controller) =>
          controller.enqueue(
            new TextEncoder().encode(events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join(""))
          ),
      });
      return new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } });
    };
  });

  await page.getByTestId("composer-input").fill("what is this paper about?");
  await page.getByTestId("composer-send").click();

  await expect(page.getByTestId("stage-label")).toBeVisible();
  await expect(page.getByTestId("stage-label")).toContainText(/searching your papers/i);
  await page.screenshot({ path: `${SHOTS}/task13-01-progress.png` });
});

test("the stage label is replaced by the answer once tokens arrive", async ({ page }) => {
  await stubChat(page, [
    { type: "stage", node: "retrieval", label: "Searching your papers" },
    { type: "token", content: "The paper is about " },
    { type: "token", content: "federated learning." },
    { type: "done", answer: "The paper is about federated learning.", graph_state: {} },
  ]);

  await page.getByTestId("composer-input").fill("what is this paper about?");
  await page.getByTestId("composer-send").click();

  await expect(page.getByText(/federated learning\./)).toBeVisible();
  await expect(page.getByTestId("stage-label")).toHaveCount(0);
  await page.screenshot({ path: `${SHOTS}/task13-02-answered.png` });
});

test("the pending indicator still appears before any stage event", async ({ page }) => {
  await stubChat(page, [{ type: "done", answer: "done", graph_state: {} }], 400);

  await page.getByTestId("composer-input").fill("hello");
  await page.getByTestId("composer-send").click();
  await expect(page.getByTestId("pending-indicator")).toBeVisible();
});
