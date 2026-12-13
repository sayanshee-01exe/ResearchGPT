import { expect, test } from "@playwright/test";

const MESSAGE = "The service is temporarily unavailable. Please try again in a moment.";

test.beforeEach(async ({ page }) => {
  const email = `unavailable-${Date.now()}-${Math.floor(Math.random() * 1e4)}@example.com`;
  await page.goto("/signup");
  await page.getByTestId("signup-name").fill("Sayan");
  await page.getByTestId("signup-email").fill(email);
  await page.getByTestId("signup-password").fill("hunter2-password");
  await page.getByTestId("signup-submit").click();
  await expect(page.getByTestId("app-shell")).toBeVisible();
});

test("a 503 from chat is shown to the user as its message", async ({ page }) => {
  await page.route("**/chat", async (route) => {
    await route.fulfill({
      status: 503,
      headers: { "Content-Type": "application/json", "Retry-After": "5" },
      body: JSON.stringify({ code: "service_unavailable", message: MESSAGE }),
    });
  });

  await page.getByTestId("composer-input").fill("what is this paper about?");
  await page.getByTestId("composer-send").click();

  await expect(page.getByText(MESSAGE, { exact: true })).toBeVisible();
  await expect(page.getByText(/Something went wrong/)).toHaveCount(0);
});

test("a 503 from a full chat-lock pool is shown as its message", async ({ page }) => {
  // The backend answers lock_capacity (every chat-lock connection in use) with the same body.
  await page.route("**/chat", async (route) => {
    await route.fulfill({
      status: 503,
      headers: { "Content-Type": "application/json", "Retry-After": "5" },
      body: JSON.stringify({ code: "service_unavailable", message: MESSAGE }),
    });
  });

  await page.getByTestId("composer-input").fill("compare the two methods");
  await page.getByTestId("composer-send").click();

  await expect(page.getByText(MESSAGE, { exact: true })).toBeVisible();
  await expect(page.getByText(/Something went wrong/)).toHaveCount(0);
});

test("a lock_lost error event is shown as plain text", async ({ page }) => {
  const lost = "This answer was interrupted. Please ask again.";
  await page.route("**/chat", async (route) => {
    const events = [
      { type: "stage", node: "router", label: "Understanding your question" },
      { type: "error", code: "lock_lost", message: lost },
    ];
    await route.fulfill({
      status: 200,
      headers: { "Content-Type": "text/event-stream" },
      body: events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join(""),
    });
  });

  await page.getByTestId("composer-input").fill("what is this paper about?");
  await page.getByTestId("composer-send").click();

  await expect(page.getByText(lost, { exact: true })).toBeVisible();
  await expect(page.getByText("Understanding your question")).toHaveCount(0);
});
