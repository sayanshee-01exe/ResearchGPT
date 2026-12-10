import { expect, test } from "@playwright/test";

const SHOTS = "tests/screenshots";

/** Scripted SSE so a thread can be populated without paying for LLM calls. */
async function stubChat(page) {
  await page.route("**/chat", async (route) => {
    const body =
      `data: ${JSON.stringify({ type: "token", content: "Answer text. " })}\n\n` +
      `data: ${JSON.stringify({ type: "done", answer: "Answer text.", graph_state: {} })}\n\n`;
    await route.fulfill({ status: 200, headers: { "Content-Type": "text/event-stream" }, body });
  });
  await page.route("**/api/btw", async (route) => {
    const body =
      `data: ${JSON.stringify({ type: "token", content: "Side answer." })}\n\n` +
      `data: ${JSON.stringify({ type: "done" })}\n\n`;
    await route.fulfill({ status: 200, headers: { "Content-Type": "text/event-stream" }, body });
  });
}

async function ask(page, text: string) {
  await page.getByTestId("composer-input").fill(text);
  await page.getByTestId("composer-send").click();
  await expect(page.getByTestId("composer-input")).toHaveValue("");
}

test.beforeEach(async ({ page }) => {
  const email = `nav-${Date.now()}-${Math.floor(Math.random() * 1e4)}@example.com`;
  await stubChat(page);
  await page.goto("/signup");
  await page.getByTestId("signup-name").fill("Sayan");
  await page.getByTestId("signup-email").fill(email);
  await page.getByTestId("signup-password").fill("hunter2-password");
  await page.getByTestId("signup-submit").click();
  await expect(page.getByTestId("app-shell")).toBeVisible();
});

test("no navigator on an empty thread", async ({ page }) => {
  await expect(page.getByTestId("thread-navigator")).toHaveCount(0);
});

test("the navigator appears once the thread has questions", async ({ page }) => {
  await ask(page, "What is attention?");
  await expect(page.getByTestId("thread-navigator")).toBeVisible();
  await page.screenshot({ path: `${SHOTS}/task15-01-navigator-collapsed.png` });
});

test("hovering the navigator reveals the question titles", async ({ page }) => {
  await ask(page, "What is attention?");
  await ask(page, "How does the encoder work?");

  await expect(page.getByTestId("navigator-panel")).toBeHidden();
  await page.getByTestId("thread-navigator").hover();

  const panel = page.getByTestId("navigator-panel");
  await expect(panel).toBeVisible();
  await expect(panel).toContainText("What is attention?");
  await expect(panel).toContainText("How does the encoder work?");
  await page.screenshot({ path: `${SHOTS}/task15-02-navigator-expanded.png` });
});

test("one entry per question, in order", async ({ page }) => {
  await ask(page, "First question");
  await ask(page, "Second question");
  await ask(page, "Third question");

  await page.getByTestId("thread-navigator").hover();
  const items = page.getByTestId("navigator-item");
  await expect(items).toHaveCount(3);
  await expect(items.nth(0)).toContainText("First question");
  await expect(items.nth(2)).toContainText("Third question");
});

test("/btw questions are left out of the navigator", async ({ page }) => {
  await ask(page, "A real question");
  await ask(page, "/btw what is RLHF?");
  await ask(page, "Another real question");

  await page.getByTestId("thread-navigator").hover();
  const items = page.getByTestId("navigator-item");
  await expect(items).toHaveCount(2);
  await expect(page.getByTestId("navigator-panel")).not.toContainText("RLHF");
  await page.screenshot({ path: `${SHOTS}/task15-03-btw-excluded.png` });
});

test("a thread of only /btw questions shows no navigator", async ({ page }) => {
  await ask(page, "/btw what is RLHF?");
  await expect(page.getByTestId("thread-navigator")).toHaveCount(0);
});

test("clicking an entry jumps to that question", async ({ page }) => {
  await ask(page, "The very first question");
  for (let i = 0; i < 8; i++) await ask(page, `Filler question number ${i}`);

  const firstMessage = page.locator("#thread-message-0");
  await expect(firstMessage).not.toBeInViewport();

  await page.getByTestId("thread-navigator").hover();
  await page.getByTestId("navigator-item").first().click();

  await expect(firstMessage).toBeInViewport();
  await expect(firstMessage).toContainText("The very first question");
  await page.screenshot({ path: `${SHOTS}/task15-04-jumped.png` });
});

test("long questions are truncated to a single line", async ({ page }) => {
  const long = "Why " + "very ".repeat(60) + "long question?";
  await ask(page, long);

  await page.getByTestId("thread-navigator").hover();
  const box = await page.getByTestId("navigator-item").first().boundingBox();
  expect(box!.height).toBeLessThan(60);
});

test("the navigator resets when switching threads", async ({ page }) => {
  await ask(page, "Question in thread one");
  await expect(page.getByTestId("thread-navigator")).toBeVisible();

  await page.getByTestId("nav-new-thread").click();
  await expect(page.getByTestId("thread-navigator")).toHaveCount(0);
});
