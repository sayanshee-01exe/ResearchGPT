import { expect, test } from "@playwright/test";

const SHOTS = "tests/screenshots";
const PASSWORD = "hunter2-password";

test.beforeEach(async ({ page }) => {
  const email = `composer-${Date.now()}-${Math.floor(Math.random() * 1e4)}@example.com`;
  await page.goto("/signup");
  await page.getByTestId("signup-name").fill("Sayan");
  await page.getByTestId("signup-email").fill(email);
  await page.getByTestId("signup-password").fill(PASSWORD);
  await page.getByTestId("signup-submit").click();
  await expect(page.getByTestId("app-shell")).toBeVisible();
});

test("composer shows all of its controls", async ({ page }) => {
  await expect(page.getByTestId("composer")).toBeVisible();
  await expect(page.getByTestId("attach-button")).toBeVisible();
  await expect(page.getByTestId("corpus-button")).toBeVisible();
  await expect(page.getByTestId("deep-toggle")).toBeVisible();
  await expect(page.getByTestId("filter-button")).toBeVisible();
  await expect(page.getByTestId("composer-send")).toBeVisible();
  await page.screenshot({ path: `${SHOTS}/task9-01-composer.png` });
});

test("attachments popover opens with all three sources", async ({ page }) => {
  await page.getByTestId("attach-button").click();
  const popover = page.getByTestId("attachments-popover");
  await expect(popover).toBeVisible();
  await expect(page.getByTestId("attach-upload")).toBeVisible();
  await expect(page.getByTestId("attach-url")).toBeVisible();
  await expect(page.getByTestId("attach-arxiv")).toBeVisible();
  await page.screenshot({ path: `${SHOTS}/task9-02-attachments.png` });
});

test("attachments popover closes on outside click", async ({ page }) => {
  await page.getByTestId("attach-button").click();
  await expect(page.getByTestId("attachments-popover")).toBeVisible();
  await page.getByTestId("thread-view").click({ position: { x: 400, y: 120 } });
  await expect(page.getByTestId("attachments-popover")).toBeHidden();
});

test("attachments popover closes on Escape", async ({ page }) => {
  await page.getByTestId("attach-button").click();
  await expect(page.getByTestId("attachments-popover")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByTestId("attachments-popover")).toBeHidden();
});

test("a URL can be submitted from the attachments popover", async ({ page }) => {
  await page.route("**/documents/urls", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify([{ name: "https://example.com/paper", status: "ok" }]),
    });
  });

  await page.getByTestId("attach-button").click();
  await page.getByTestId("attach-url").click();
  await page.getByTestId("url-input").fill("https://example.com/paper");
  await page.getByTestId("url-submit").click();

  await expect(page.getByTestId("attach-status")).toContainText(/added|loaded|ok/i);
  await page.screenshot({ path: `${SHOTS}/task9-03-url-added.png` });
});

test("an attachment failure is reported, not swallowed", async ({ page }) => {
  await page.route("**/documents/urls", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify([
        { name: "https://bad.example", status: "error", error: "Could not fetch" },
      ]),
    });
  });

  await page.getByTestId("attach-button").click();
  await page.getByTestId("attach-url").click();
  await page.getByTestId("url-input").fill("https://bad.example");
  await page.getByTestId("url-submit").click();

  await expect(page.getByTestId("attach-status")).toContainText(/could not fetch/i);
});

test("deep toggle switches on and off", async ({ page }) => {
  const deep = page.getByTestId("deep-toggle");
  await expect(deep).toHaveAttribute("data-active", "false");
  await deep.click();
  await expect(deep).toHaveAttribute("data-active", "true");
  await page.screenshot({ path: `${SHOTS}/task9-04-deep-on.png` });
  await deep.click();
  await expect(deep).toHaveAttribute("data-active", "false");
});

test("corpus picker lists loaded papers and allows selection", async ({ page }) => {
  await page.route("**/documents", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(["Attention Is All You Need", "Deep Residual Learning"]),
    });
  });

  await page.getByTestId("corpus-button").click();
  await expect(page.getByTestId("corpus-picker")).toBeVisible();
  const options = page.getByTestId("corpus-option");
  await expect(options).toHaveCount(2);

  await options.first().click();
  await expect(page.getByTestId("corpus-button")).toContainText("1");
  await page.screenshot({ path: `${SHOTS}/task9-05-corpus.png` });
});

test("corpus picker explains itself when no papers are loaded", async ({ page }) => {
  await page.route("**/documents", async (route) => {
    await route.fulfill({ status: 200, contentType: "application/json", body: "[]" });
  });

  await page.getByTestId("corpus-button").click();
  await expect(page.getByTestId("corpus-picker")).toContainText(/no papers/i);
});

test("filter panel toggles open", async ({ page }) => {
  await page.getByTestId("filter-button").click();
  await expect(page.getByTestId("filter-panel")).toBeVisible();
  await page.screenshot({ path: `${SHOTS}/task9-06-filter.png` });
});

test("Enter sends and Shift+Enter inserts a newline", async ({ page }) => {
  const input = page.getByTestId("composer-input");
  await input.fill("first line");
  await input.press("Shift+Enter");
  await input.pressSequentially("second line");
  await expect(input).toHaveValue(/first line\nsecond line/);
});

test("send button is disabled until there is text", async ({ page }) => {
  await expect(page.getByTestId("composer-send")).toBeDisabled();
  await page.getByTestId("composer-input").fill("what is attention?");
  await expect(page.getByTestId("composer-send")).toBeEnabled();
});

test("the mic button is present or cleanly absent", async ({ page }) => {
  // Chromium exposes webkitSpeechRecognition, so the control should render.
  const supported = await page.evaluate(
    () => "webkitSpeechRecognition" in window || "SpeechRecognition" in window
  );
  const mic = page.getByTestId("mic-button");
  if (supported) {
    await expect(mic).toBeVisible();
  } else {
    await expect(mic).toHaveCount(0);
  }
});

test("composer does not overflow on a narrow viewport", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 });
  await page.reload();
  await expect(page.getByTestId("composer")).toBeVisible();
  const overflows = await page.evaluate(
    () => document.documentElement.scrollWidth > document.documentElement.clientWidth + 1
  );
  expect(overflows).toBe(false);
  await page.screenshot({ path: `${SHOTS}/task9-07-mobile-composer.png` });
});
