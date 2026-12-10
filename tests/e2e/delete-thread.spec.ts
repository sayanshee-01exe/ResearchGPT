import { expect, test } from "@playwright/test";

const SHOTS = "tests/screenshots";
const PASSWORD = "hunter2-password";

test.beforeEach(async ({ page }) => {
  const email = `delete-${Date.now()}-${Math.floor(Math.random() * 1e4)}@example.com`;
  await page.goto("/signup");
  await page.getByTestId("signup-name").fill("Sayan");
  await page.getByTestId("signup-email").fill(email);
  await page.getByTestId("signup-password").fill(PASSWORD);
  await page.getByTestId("signup-submit").click();
  await expect(page.getByTestId("app-shell")).toBeVisible();
});

test("a thread can be deleted from the sidebar", async ({ page }) => {
  await page.getByTestId("nav-new-thread").click();
  await expect(page.getByTestId("thread-item")).toHaveCount(2);
  await page.screenshot({ path: `${SHOTS}/task14-01-two-threads.png` });

  await page.getByTestId("thread-row").first().hover();
  await page.getByTestId("thread-delete").first().click();

  await expect(page.getByTestId("delete-dialog")).toBeVisible();
  await page.screenshot({ path: `${SHOTS}/task14-02-confirm.png` });
  await page.getByTestId("delete-confirm").click();

  await expect(page.getByTestId("thread-item")).toHaveCount(1);
  await page.screenshot({ path: `${SHOTS}/task14-03-deleted.png` });
});

test("the dialog warns that papers are deleted too", async ({ page }) => {
  await page.getByTestId("thread-row").first().hover();
  await page.getByTestId("thread-delete").first().click();
  await expect(page.getByTestId("delete-dialog")).toContainText(/paper|embedding/i);
  await expect(page.getByTestId("delete-dialog")).toContainText(/permanent|cannot be undone|can't be undone/i);
});

test("cancelling keeps the thread", async ({ page }) => {
  const before = await page.getByTestId("thread-item").count();
  await page.getByTestId("thread-row").first().hover();
  await page.getByTestId("thread-delete").first().click();
  await page.getByTestId("delete-cancel").click();

  await expect(page.getByTestId("delete-dialog")).toBeHidden();
  await expect(page.getByTestId("thread-item")).toHaveCount(before);
});

test("Escape dismisses the dialog without deleting", async ({ page }) => {
  const before = await page.getByTestId("thread-item").count();
  await page.getByTestId("thread-row").first().hover();
  await page.getByTestId("thread-delete").first().click();
  await page.keyboard.press("Escape");

  await expect(page.getByTestId("delete-dialog")).toBeHidden();
  await expect(page.getByTestId("thread-item")).toHaveCount(before);
});

test("deleting the active thread switches to another one", async ({ page }) => {
  await page.getByTestId("nav-new-thread").click();
  await expect(page.getByTestId("thread-item")).toHaveCount(2);

  // The newest thread is active; delete it.
  await page.getByTestId("thread-row").first().hover();
  await page.getByTestId("thread-delete").first().click();
  await page.getByTestId("delete-confirm").click();

  await expect(page.getByTestId("thread-item")).toHaveCount(1);
  await expect(page.getByTestId("thread-view")).toBeVisible();
});

test("deleting the last thread leaves a usable empty app", async ({ page }) => {
  await page.getByTestId("thread-row").first().hover();
  await page.getByTestId("thread-delete").first().click();
  await page.getByTestId("delete-confirm").click();

  await expect(page.getByTestId("thread-view")).toBeVisible();
  await expect(page.getByTestId("composer")).toBeVisible();
  await page.screenshot({ path: `${SHOTS}/task14-04-last-deleted.png` });
});

test("a deleted thread stays gone after reload", async ({ page }) => {
  await page.getByTestId("nav-new-thread").click();
  await expect(page.getByTestId("thread-item")).toHaveCount(2);

  await page.getByTestId("thread-row").first().hover();
  await page.getByTestId("thread-delete").first().click();
  await page.getByTestId("delete-confirm").click();
  await expect(page.getByTestId("thread-item")).toHaveCount(1);

  await page.reload();
  await expect(page.getByTestId("app-shell")).toBeVisible();
  await expect(page.getByTestId("thread-item")).toHaveCount(1);
});

test("a thread can be deleted from the History view", async ({ page }) => {
  await page.getByTestId("nav-new-thread").click();
  await page.getByTestId("nav-history").click();
  await expect(page.getByTestId("history-item")).toHaveCount(2);
  await page.screenshot({ path: `${SHOTS}/task14-05-history-delete.png` });

  // Delete the older, non-active thread so we stay on the History view.
  await page.getByTestId("history-delete").last().click();
  await page.getByTestId("delete-confirm").click();

  await expect(page.getByTestId("history-item")).toHaveCount(1);
  await expect(page.getByTestId("history-view")).toBeVisible();
});

test("deleting the active thread from History returns to the thread view", async ({ page }) => {
  await page.getByTestId("nav-new-thread").click();
  await page.getByTestId("nav-history").click();

  await page.getByTestId("history-delete").first().click();
  await page.getByTestId("delete-confirm").click();

  await expect(page.getByTestId("thread-view")).toBeVisible();
  await expect(page.getByTestId("thread-item")).toHaveCount(1);
});

test("signing up creates exactly one thread", async ({ page }) => {
  const count = await page.evaluate(async () => {
    const res = await fetch("/api/sessions", {
      headers: { Authorization: `Bearer ${localStorage.getItem("papeer-token")}` },
    });
    return (await res.json()).length;
  });
  expect(count, "a duplicate empty thread was created on the server").toBe(1);
});

test("a failed delete surfaces an error and keeps the thread", async ({ page }) => {
  await page.route("**/api/sessions/*", async (route) => {
    if (route.request().method() !== "DELETE") return route.continue();
    await route.fulfill({
      status: 502,
      contentType: "application/json",
      body: JSON.stringify({ detail: "Could not delete this thread's paper embeddings" }),
    });
  });

  const before = await page.getByTestId("thread-item").count();
  await page.getByTestId("thread-row").first().hover();
  await page.getByTestId("thread-delete").first().click();
  await page.getByTestId("delete-confirm").click();

  await expect(page.getByTestId("delete-error")).toContainText(/embedding/i);
  await expect(page.getByTestId("thread-item")).toHaveCount(before);
  await page.screenshot({ path: `${SHOTS}/task14-06-delete-error.png` });
});
