import { expect, test } from "@playwright/test";

const SHOTS = "tests/screenshots";
const PASSWORD = "hunter2-password";

async function signUpAndOpenApp(page, tag: string, name = "Sayan") {
  const email = `${tag}-${Date.now()}-${Math.floor(Math.random() * 1e4)}@example.com`;
  await page.goto("/signup");
  await page.getByTestId("signup-name").fill(name);
  await page.getByTestId("signup-email").fill(email);
  await page.getByTestId("signup-password").fill(PASSWORD);
  await page.getByTestId("signup-submit").click();
  await expect(page.getByTestId("app-shell")).toBeVisible();
  return email;
}

test.beforeEach(async ({ page }) => {
  await signUpAndOpenApp(page, "shell");
});

test("nav rail shows the primary navigation", async ({ page }) => {
  await expect(page.getByTestId("nav-new-thread")).toBeVisible();
  await expect(page.getByTestId("nav-home")).toBeVisible();
  await expect(page.getByTestId("nav-library")).toBeVisible();
  await expect(page.getByTestId("nav-history")).toBeVisible();
  await page.screenshot({ path: `${SHOTS}/task8-01-app-shell.png` });
});

test("tools group is present", async ({ page }) => {
  await expect(page.getByTestId("tools-group")).toBeVisible();
  await expect(page.getByTestId("tool-citation-graph")).toBeVisible();
  await expect(page.getByTestId("tool-paper-search")).toHaveCount(0);
});

test("account row shows the signed-in user's name", async ({ page }) => {
  await expect(page.getByTestId("account-row")).toContainText("Sayan");
});

test("account row opens a menu with theme and logout", async ({ page }) => {
  await page.getByTestId("account-row").click();
  await expect(page.getByTestId("account-menu")).toBeVisible();
  await expect(page.getByTestId("theme-toggle")).toBeVisible();
  await expect(page.getByTestId("logout-button")).toBeVisible();
});

test("logout clears the session and returns to login", async ({ page }) => {
  await page.getByTestId("account-row").click();
  await page.getByTestId("logout-button").click();

  await expect(page).toHaveURL(/\/login$/);
  const token = await page.evaluate(() => localStorage.getItem("papeer-token"));
  expect(token).toBeNull();
  await page.screenshot({ path: `${SHOTS}/task8-05-after-logout.png` });
});

test("sidebar collapses to icons and expands again", async ({ page }) => {
  const sidebar = page.getByTestId("sidebar");
  await expect(sidebar).toHaveAttribute("data-collapsed", "false");

  await page.getByTestId("sidebar-toggle").click();
  await expect(sidebar).toHaveAttribute("data-collapsed", "true");
  await page.screenshot({ path: `${SHOTS}/task8-02-collapsed.png` });

  await page.getByTestId("sidebar-toggle").click();
  await expect(sidebar).toHaveAttribute("data-collapsed", "false");
});

test("a new user sees the empty state", async ({ page }) => {
  await expect(page.getByTestId("empty-state")).toContainText(/no threads yet/i);
  await page.screenshot({ path: `${SHOTS}/task8-03-empty-state.png` });
});

test("new thread adds a thread to the list", async ({ page }) => {
  const threads = page.getByTestId("thread-item");
  const before = await threads.count();
  await page.getByTestId("nav-new-thread").click();
  await expect(threads).toHaveCount(before + 1);
});

test("history view lists the user's threads", async ({ page }) => {
  await page.getByTestId("nav-history").click();
  await expect(page.getByTestId("history-view")).toBeVisible();
  await expect(page.getByTestId("history-item").first()).toBeVisible();
  await page.screenshot({ path: `${SHOTS}/task8-04-history.png` });
});

test("library shows a placeholder rather than a broken page", async ({ page }) => {
  await page.getByTestId("nav-library").click();
  await expect(page.getByTestId("placeholder-view")).toContainText(/coming/i);
});

test("tools show placeholders", async ({ page }) => {
  await page.getByTestId("tool-citation-graph").click();
  await expect(page.getByTestId("placeholder-view")).toBeVisible();
});

test("home returns to the thread view", async ({ page }) => {
  await page.getByTestId("nav-history").click();
  await expect(page.getByTestId("history-view")).toBeVisible();
  await page.getByTestId("nav-home").click();
  await expect(page.getByTestId("thread-view")).toBeVisible();
});
